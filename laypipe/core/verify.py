"""LayPipe Module 4 Independent Static Semantic Verifier (`verify.py`).

Zero dependence on `propagate.py` internal state: validates a whole-graph `LayoutPlan` directly against
the original `Graph` and `ArchSpec` across 6 independent invariants:
1. Edge coverage & port storage-domain legality (including Hopper WGMMA.B in {"shared"} & FP8 MN-major ban)
2. Invertibility of all node affine permutations & contraction-K rewrite legality
3. HBM boundary safety (`static_weight` gate, `can_fold_to_f2()`, tail-box `B_valid` preservation)
4. Public Store output closure (no un-inverted permutation left on public HBM outputs)
5. Resource contract consistency (non-negative counters, Mech 3 `new_buf`/`in_place` sync & SMEM invariants)
6. Cross-architecture 2D warp-policy legality (`warp_policies` empty on 1D arches, valid `(m_warp, n_warp)` tiling)
"""

from __future__ import annotations

from laypipe.core.f2_core import check_affine_preserves_box, invert_f2
from laypipe.core.infer import _port_scopes
from laypipe.core.ir import ArchSpec, F2Matrix, Graph, H100_SPEC, LayoutPlan


def verify_plan(
    orig_graph: Graph,
    plan: LayoutPlan,
    arch: ArchSpec = H100_SPEC,
) -> tuple[bool, list[str]]:
    """Independently verify `plan` against `orig_graph` and `arch`. Returns `(ok, errors)`."""
    errors: list[str] = []

    # Collect dual-rewritten WGMMA ops (which legally swap lhs<->rhs so original rhs moves to lhs!)
    dual_ops = {
        rw["op_id"]
        for rw in plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }

    # --- 1. Edge coverage & port storage-domain legality ---
    for eid, edge in orig_graph.edges.items():
        if eid not in plan.contracts:
            errors.append(f"E{eid}: missing CarrierContract")
            continue
        c = plan.contracts[eid]
        if c.scope not in ("reg", "shared"):
            errors.append(f"E{eid}: invalid scope '{c.scope}'")
            continue

        src_n = orig_graph.nodes[edge.src_op]
        dst_n = orig_graph.nodes[edge.dst_op]
        src_sc = _port_scopes(arch, src_n.kind, "out")
        dst_sc = _port_scopes(arch, dst_n.kind, edge.dst_port)

        # If WGMMA bilinear / GEMM transpose dual swapped lhs<->rhs, swap effective dst port symmetrically!
        if dst_n.id in dual_ops:
            if edge.dst_port == "rhs":
                dst_sc = _port_scopes(arch, dst_n.kind, "lhs")
            elif edge.dst_port == "lhs":
                dst_sc = _port_scopes(arch, dst_n.kind, "rhs")

        if c.scope == "reg":
            if "reg" not in dst_sc:
                errors.append(f"E{eid}: scope='reg' illegal for {dst_n.name}.{edge.dst_port} (allowed={set(dst_sc)})")
            if "reg" not in src_sc:
                errors.append(f"E{eid}: scope='reg' illegal for {src_n.name}.out (allowed={set(src_sc)})")
        else:  # scope == "shared"
            # Shared carrier is legal if:
            # - shared is in src & dst (direct SMEM), OR
            # - explicit SMEM bridge/transfer action bridges between reg and shared!
            direct_ok = ("shared" in src_sc and "shared" in dst_sc)
            bridge_ok = any(
                tok in c.call_action
                for tok in ("mech2_g2s", "mech2_s2r", "mech2_stmatrix", "mech2_smem", "mech2_prepack",
                            "mech3_smem", "dual_g2s", "dual_r2s", "fork_base_shared")
            )
            if not (direct_ok or bridge_ok):
                errors.append(
                    f"E{eid}: scope='shared' lacks bridge between {src_n.name}({set(src_sc)}) "
                    f"and {dst_n.name}.{edge.dst_port}({set(dst_sc)}) [action={c.call_action}]"
                )
            # Hardware silicon check: Hopper FP8 WGMMA does NOT support MN-major SMEM descriptors!
            if "mn_major" in c.call_action and edge.elem_bits not in arch.wgmma_mn_major_bits:
                errors.append(
                    f"E{eid}: WGMMA MN-major illegal for {edge.elem_bits}-bit dtype on {arch.name}"
                )

        # --- 3a. HBM F2-folding guard on TMA/SMEM Load & Store boundaries ---
        if c.scope == "shared" and src_n.kind == "load" and src_n.hbm_boundary is not None:
            if not src_n.hbm_boundary.can_tile_g2s_tma():
                errors.append(f"E{eid}: Load '{src_n.name}' uses shared/TMA despite can_tile_g2s_tma() == False")
        if c.scope == "shared" and dst_n.kind == "store" and dst_n.hbm_boundary is not None:
            if not dst_n.hbm_boundary.can_tile_g2s_tma():
                errors.append(f"E{eid}: Store '{dst_n.name}' uses shared/TMA despite can_tile_g2s_tma() == False")

        # --- 5. Resource ledger sanity ---
        if c.extra_smem_bytes < 0 or c.shfl_words < 0 or c.bar_ops < 0 or c.gmem_sectors_32b < 0:
            errors.append(f"E{eid}: negative hardware resource count in {c}")
        if c.bank_conflict_way < 1:
            errors.append(f"E{eid}: bank_conflict_way={c.bank_conflict_way} < 1")
        if "mech3_smem_in_place" in c.call_action and c.bar_ops < 2:
            errors.append(f"E{eid}: in_place SMEM overwrite requires bar_ops >= 2, got {c.bar_ops}")
        if "mech3_smem_new_buf" in c.call_action and (c.extra_smem_bytes <= 0 or c.bar_ops < 1):
            errors.append(f"E{eid}: new_buf SMEM bridge requires extra_smem_bytes > 0 and bar_ops >= 1")

    # --- 2. Invertibility of all node affine maps & rewrite legality ---
    for nid, (P, c_off) in plan.node_pis.items():
        if nid not in orig_graph.nodes:
            errors.append(f"node_pis references unknown node N{nid}")
            continue
        if invert_f2(P) is None:
            errors.append(f"N{nid}: non-invertible left-propagation matrix P")

    for rw in plan.rewrites:
        if rw.get("kind") == "paired_contraction_k":
            op_id = rw.get("op_id")
            if op_id not in orig_graph.nodes:
                errors.append(f"paired_contraction_k references unknown op {op_id}")
            else:
                op = orig_graph.nodes[op_id]
                if not op.allow_reduce_reorder:
                    errors.append(f"N{op_id}: paired_contraction_k illegal when allow_reduce_reorder=False")
                if rw.get("lhs_edge") not in orig_graph.edges or rw.get("rhs_edge") not in orig_graph.edges:
                    errors.append(f"N{op_id}: paired_contraction_k missing lhs/rhs edge")

    # --- 3b. PrepackHBM static_weight + tail-box B_valid + single-repack-per-tensor consistency ---
    seen_repack_by_load: dict[int, tuple[tuple[int, ...], int]] = {}
    for rp in plan.repacks:
        ld_id = rp.get("load_node")
        if ld_id not in orig_graph.nodes:
            errors.append(f"repack references unknown load_node {ld_id}")
            continue
        ld_node = orig_graph.nodes[ld_id]
        hb = ld_node.hbm_boundary
        if hb is None or hb.mutability != "static_weight":
            errors.append(f"N{ld_id}({ld_node.name}): PrepackHBM illegal on mutability={getattr(hb, 'mutability', None)}")
            continue
        p_rows = rp.get("P_rows")
        c_off = int(rp.get("c_off", 0))
        sig = (tuple(p_rows or ()), c_off)
        if ld_id in seen_repack_by_load and seen_repack_by_load[ld_id] != sig:
            errors.append(f"N{ld_id}({ld_node.name}): conflicting multiple PrepackHBM transforms on same tensor")
        seen_repack_by_load[ld_id] = sig
        if p_rows is not None:
            P = F2Matrix(rows=tuple(p_rows), n_cols=len(p_rows))
            if invert_f2(P) is None or not check_affine_preserves_box(P, c_off, hb.valid_shape):
                errors.append(f"N{ld_id}({ld_node.name}): PrepackHBM violates B_valid={hb.valid_shape}")

    # --- 4. Public Store output closure ---
    for nid, node in orig_graph.nodes.items():
        if node.kind == "store" and nid in plan.node_pis:
            P, c_off = plan.node_pis[nid]
            if not P.is_identity() or c_off != 0:
                errors.append(f"Store N{nid}({node.name}): public output left permuted (not closed!)")

    # --- 6. Cross-architecture 2D warp-policy legality ---
    if plan.warp_policies:
        if not arch.supports_2d_warp_grid:
            errors.append(
                f"warp_policies must be empty on 1D warpgroup arch {arch.name} (got {len(plan.warp_policies)} entries)"
            )
        else:
            num_warps = int(orig_graph.attrs.get("num_warps", 4))
            k_m = max(1, int(arch.mma_atom.m_atom))
            k_n = max(1, int(arch.mma_atom.n_atom))
            for gn_id, entry in plan.warp_policies.items():
                gn = orig_graph.nodes.get(gn_id)
                if gn is None or gn.kind not in ("mma", "wgmma"):
                    errors.append(f"warp_policies references non-GEMM/unknown node N{gn_id}")
                    continue
                if not (isinstance(entry, tuple) and len(entry) == 3):
                    errors.append(f"N{gn_id}: malformed warp_policies entry {entry!r}")
                    continue
                pol_id, mw, nw = int(entry[0]), int(entry[1]), int(entry[2])
                if pol_id not in (0, 1, 2):
                    errors.append(f"N{gn_id}: invalid warp policy id {pol_id}")
                if mw <= 0 or nw <= 0 or mw * nw != num_warps:
                    errors.append(f"N{gn_id}: warp partition ({mw}, {nw}) does not match num_warps={num_warps}")
                elif len(gn.shape) == 2:
                    m_dim, n_dim = int(gn.shape[0]), int(gn.shape[1])
                    if m_dim % (mw * k_m) != 0 or n_dim % (nw * k_n) != 0:
                        errors.append(
                            f"N{gn_id}: warp partition ({mw}, {nw}) incompatible with tile ({m_dim}, {n_dim}) "
                            f"and atom ({k_m}, {k_n}) on {arch.name}"
                        )

    return (len(errors) == 0), errors
