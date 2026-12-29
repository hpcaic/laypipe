"""LayPipe Module 3 Absorption & Propagation Kernel (`propagate.py`): Closed Mech 0–3 + Direction-Controlled BFS.

Implements:
- Closed 4-tier absorption (`Mech 0` zero-cost, `Mech 1` Reg/Law 2, `Mech 2` SMEM/HBM decoupling + joint Swizzle +
  PrepackHBM, `Mech 3` explicit SMEM scratch `new_buf` vs `in_place`);
- Direction-controlled unified propagation (`propagate_edge` + `solve_and_subgoals`);
- Unified conflict solver (`solve_conflict`) covering `fwd_bwd`, `bwd_bwd` (fork base selection + joint Swizzle),
  and `fwd_fwd` (join base selection).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import itertools
from typing import Any

from laypipe.core.axis_rules import (
    PropStep,
    apply_axis_equivariance,
    axis_bit_slices,
    try_wgmma_bilinear_dual,
)
from laypipe.core.f2_core import (
    apply_view_backward,
    apply_view_forward,
    check_affine_preserves_box,
    classify_right_T,
    extract_bfly_shfl_rounds,
    factorize_filtration,
    solve_left_pi,
    solve_left_pi_mod_reg,
    solve_right_T,
    synthesize_swizzle,
)
from laypipe.core.infer import Conflict, _port_scopes
from laypipe.core.ir import (
    ArchSpec,
    CarrierContract,
    Edge,
    F2Matrix,
    Graph,
    H100_SPEC,
    Layout,
    Node,
    axis_perm_view_matrix,
    capability_group,
    dominates,
    eye_f2,
    pareto_resource_key,
    resource_key,
)


# ---------------------------------------------------------------------------
# 1. Flat candidate plan container (per-conflict / per-subgoal)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidatePlan:
    """Single candidate resolution for one conflict (or AND subgoal)."""

    tag: str
    contracts: dict[int, CarrierContract] = field(default_factory=dict)
    mutated_layouts: dict[int, Layout] = field(default_factory=dict)
    node_pis: dict[int, tuple[F2Matrix, int]] = field(default_factory=dict)
    footprint_nodes: frozenset[int] = frozenset()
    footprint_edges: frozenset[int] = frozenset()
    repacks: tuple[dict[str, Any], ...] = ()
    rewrites: tuple[dict[str, Any], ...] = ()


# ---------------------------------------------------------------------------
# 2. Exact hardware resource helpers (zero magic weights!)
# ---------------------------------------------------------------------------

def _tile_bytes(shape: tuple[int, ...], elem_bits: int) -> int:
    numel = 1
    for d in shape:
        numel *= max(1, d)
    return max(1, (numel * elem_bits) // 8)


def _node_loop_meta(graph: Graph, node: Node) -> tuple[int | None, int, str]:
    lid = node.loop_id
    depth = graph.loops[lid].depth if (lid is not None and lid in graph.loops) else 0
    return lid, depth, node.phase


def _edge_loop_meta(graph: Graph, edge: Edge) -> tuple[int | None, int, str]:
    """An edge runs at the deeper loop depth of its endpoints (e.g. prologue Q -> in_loop QK uses Q's load phase for G2S,
    while in-loop compute edges run at in_loop depth). For load edges, use the load node's loop_id."""
    src_n = graph.nodes[edge.src_op]
    dst_n = graph.nodes[edge.dst_op]
    if src_n.kind == "load":
        return _node_loop_meta(graph, src_n)
    if dst_n.kind == "store":
        return _node_loop_meta(graph, dst_n)
    _, d_s, _ = _node_loop_meta(graph, src_n)
    _, d_d, _ = _node_loop_meta(graph, dst_n)
    return _node_loop_meta(graph, dst_n if d_d >= d_s else src_n)


def _regs_per_thread(lay: Layout) -> int:
    """Exact 32-bit register count per thread for `lay` (V_slot packs sub-32b into 1 reg)."""
    rep_mul = 1
    for r in lay.repeat:
        rep_mul *= max(1, r)
    return max(1, (1 << lay.dims[1]) * rep_mul)


def _ideal_32b_sectors(shape: tuple[int, ...], elem_bits: int) -> int:
    return max(1, (_tile_bytes(shape, elem_bits) + 31) // 32)


def _hbm_vec_logic_bits(node: Node) -> tuple[int, ...]:
    """Return the logical bit indices in `node`'s own coordinate space forming a 128-bit contiguous HBM atom."""
    vec_n = max(1, (128 // max(1, node.elem_bits)).bit_length() - 1)
    hb = node.hbm_boundary
    if hb is not None and hb.bit_strides:
        # Pick the lowest `vec_n` bit indices ordered by ascending positive byte stride
        ranked = sorted(
            ((st, idx) for idx, st in enumerate(hb.bit_strides) if st > 0),
            key=lambda x: (x[0], x[1]),
        )
        bits = tuple(idx for _, idx in ranked[:vec_n])
        if bits:
            return bits
    slices = axis_bit_slices(node.shape)
    total = sum(nb for _, nb in slices)
    return tuple(range(min(vec_n, total)))


def _uncoalesced_32b_sectors(node: Node, lay_in_node_space: Layout) -> int:
    """Estimate exact 32B sectors touched by uncoalesced G2R/R2G direct access."""
    ideal = _ideal_32b_sectors(node.shape, node.elem_bits)
    vec_bits = _hbm_vec_logic_bits(node)
    n_f0 = lay_in_node_space.dims[0] + lay_in_node_space.dims[1]
    n_lane = lay_in_node_space.dims[2]
    # Check how many low contiguous bits land inside F0+lane (coalesced within warp)
    f1_cols = [lay_in_node_space.M.col(c) for c in range(n_f0 + n_lane)]
    covered = sum(1 for b in vec_bits if (1 << b) in f1_cols)
    miss = max(0, len(vec_bits) - covered)
    # Each missing low contiguous bit doubles sector waste (up to 8x = 4B/32B scalar penalty)
    return ideal * min(8, 1 << (miss + 1))


def _is_pure_2d_transpose_mismatch(L_a: Layout, L_b: Layout, shape: tuple[int, ...]) -> bool:
    """Check whether L_a and L_b differ purely by a 2D (1, 0) transpose (for Hopper WGMMA MN-major check)."""
    if len(shape) != 2:
        return False
    pi = solve_left_pi(L_a, L_b)
    if pi is None or pi[1] != 0:
        return False
    return pi[0] == axis_perm_view_matrix(shape, (1, 0))


def _smem_read_port_phi(lay_in_smem_space: Layout, smem_num_bits: int) -> tuple[F2Matrix, tuple[int, int, int, int]]:
    """Build SMEM element-address map Phi = I @ M_read for `synthesize_swizzle`."""
    if lay_in_smem_space.M.n_rows == smem_num_bits:
        return lay_in_smem_space.M, lay_in_smem_space.dims
    # Fallback identity if dimensions differ
    return eye_f2(smem_num_bits), lay_in_smem_space.dims


def _edge_scopes_compatible(
    graph: Graph,
    edge: Edge,
    arch: ArchSpec,
    s_sc: str | None = None,
    t_sc: str | None = None,
) -> bool:
    src_sc = frozenset({s_sc}) if s_sc else _port_scopes(arch, graph.nodes[edge.src_op].kind, "out")
    dst_sc = frozenset({t_sc}) if t_sc else _port_scopes(arch, graph.nodes[edge.dst_op].kind, edge.dst_port)
    return len(src_sc & dst_sc) > 0


def _is_zero_cost_reg_rename(L_s: Layout, L_d: Layout) -> bool:
    if L_s == L_d:
        return True
    rt = solve_right_T(L_s, L_d)
    return rt is not None and classify_right_T(rt[0], rt[1], L_s.dims) in ("identity", "zero_reg_rename")


def _build_single_plan(
    graph: Graph,
    tag: str,
    edge: Edge,
    contract: CarrierContract,
    final_layout: Layout,
    fp_steps: tuple[PropStep, ...],
    extra_repacks: tuple[dict[str, Any], ...] = (),
    extra_rewrites: tuple[dict[str, Any], ...] = (),
) -> CandidatePlan:
    node_pis: dict[int, tuple[F2Matrix, int]] = {}
    fp_nodes: set[int] = {edge.src_op, edge.dst_op}
    fp_edges: set[int] = {edge.id}
    rewrites = list(extra_rewrites)
    mut_layouts: dict[int, Layout] = {edge.id: final_layout}
    for st in fp_steps:
        fp_nodes.add(st.mutated_node_id)
        fp_edges.add(st.edge_id)
        if not st.node_pi[0].is_identity() or st.node_pi[1] != 0:
            node_pis[st.mutated_node_id] = st.node_pi
        mut_layouts[st.edge_id] = st.L_d
        if st.rewrite is not None and st.rewrite not in rewrites:
            rewrites.append(st.rewrite)
    contracts_map: dict[int, CarrierContract] = {edge.id: contract}
    has_dual = any(rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") for rw in rewrites)
    if has_dual:
        # Mark intermediate edges traversed & resolved by the dual rewrite as 0-cost reg pass-throughs
        # so Rule B1 in compose.py cleanly supersedes obsolete pre-dual local conflicts on those edges!
        for st in fp_steps:
            if st.edge_id not in contracts_map and st.edge_id in graph.edges:
                se = graph.edges[st.edge_id]
                slid, sdepth, sphase = _edge_loop_meta(graph, se)
                contracts_map[st.edge_id] = CarrierContract(
                    edge_id=st.edge_id, scope="reg", loop_id=slid,
                    loop_depth=sdepth, phase=sphase,
                    tile_bytes=_tile_bytes(se.shape, se.elem_bits),
                    extra_smem_bytes=0, bar_ops=0, call_action="mech0_dual_subsumed",
                )
    return CandidatePlan(
        tag=tag,
        contracts=contracts_map,
        mutated_layouts=mut_layouts,
        node_pis=node_pis,
        footprint_nodes=frozenset(fp_nodes),
        footprint_edges=frozenset(fp_edges),
        repacks=extra_repacks,
        rewrites=tuple(rewrites),
    )


# ---------------------------------------------------------------------------
# 3. Closed 4-tier Absorption Mechanisms (Mech 0 / 1 / 2 / 3)
# ---------------------------------------------------------------------------

def _feeds_scalar_dequant_mma(graph: Graph, load_node: Node, edge: Edge, arch: ArchSpec) -> bool:
    """Return True iff a sub-16-bit Load feeds dequant (`elem`/`cast`) into an MMA port with no hardware ldmatrix.

    - On Hopper (`wgmma`): always False (WGMMA RS uses `ldmatrix` on LHS, SMEM descriptor on RHS).
    - On Ampere (`mma.sync`, `supports_ldmatrix=True`): True for `mma.rhs` (SR weight dequant has no ldmatrix).
    - On non-ldmatrix arches (AMD CDNA `mfma`, `supports_ldmatrix=False`): True for both `mma.lhs` and `mma.rhs`.
    """
    if arch.mma_isa == "wgmma" or load_node.elem_bits >= 16:
        return False
    dst_n = graph.nodes[edge.dst_op]
    if dst_n.kind not in ("elem", "cast"):
        return False
    target_ports = ("rhs",) if arch.supports_ldmatrix else ("lhs", "rhs")
    stack = [dst_n.id]
    seen: set[int] = set()
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        for oe in graph.out_edges(u):
            dn = graph.nodes[oe.dst_op]
            if dn.kind in ("mma", "wgmma") and oe.dst_port in target_ports and oe.elem_bits > load_node.elem_bits:
                return True
            if dn.kind in ("elem", "cast"):
                stack.append(dn.id)
    return False


def emit_load_mechanisms(
    graph: Graph,
    load_node: Node,
    edge: Edge,
    L_s_dst: Layout,
    L_d_dst: Layout,
    fp_steps: tuple[PropStep, ...],
    arch: ArchSpec,
    target_scope: str | None = None,
) -> list[CandidatePlan]:
    """Emit all legal Mech 0–3 mechanisms at an HBM Load boundary (`load_node -> edge.dst_op`)."""
    plans: list[CandidatePlan] = []
    dst_node = graph.nodes[edge.dst_op]
    src_scopes = _port_scopes(arch, load_node.kind, "out")
    dst_scopes = frozenset({target_scope}) if target_scope else _port_scopes(arch, dst_node.kind, edge.dst_port)
    lid, depth, phase = _node_loop_meta(graph, load_node)
    tbytes = _tile_bytes(load_node.shape, load_node.elem_bits)
    ideal_sec = _ideal_32b_sectors(load_node.shape, load_node.elem_bits)
    hb = load_node.hbm_boundary
    can_f2 = (len(load_node.shape) >= 2) and (True if hb is None else hb.can_tile_g2s_tma())

    # Pull both layouts into load_node's own pre-view coordinate space!
    L_s_ld = apply_view_backward(L_s_dst, edge.view_matrix, edge.view_perm)
    L_d_ld = apply_view_backward(L_d_dst, edge.view_matrix, edge.view_perm)
    smem_bits = L_s_ld.M.n_rows
    vec_bits = _hbm_vec_logic_bits(load_node)

    allow_reg = "reg" in dst_scopes
    allow_shared = "shared" in dst_scopes

    # --- Mech 0: Zero-cost direct match (still emit BOTH reg(G2R) & shared(G2S+TMA) to keep pipeline options!) ---
    if _is_zero_cost_reg_rename(L_s_ld, L_d_ld):
        if allow_reg:
            c = CarrierContract(
                edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                tile_bytes=tbytes, extra_smem_bytes=0, can_async_copy=False,
                last_use_op=edge.dst_op, gmem_sectors_32b=ideal_sec, call_action="mech0_ldg128",
            )
            plans.append(_build_single_plan(graph, "mech0_g2r", edge, c, L_d_dst, fp_steps))
        if allow_shared and can_f2:
            sw, bc = synthesize_swizzle(
                [_smem_read_port_phi(L_d_ld, smem_bits)], smem_bits, load_node.elem_bits,
                tma_restricted=arch.supports_tma, access_bytes=16,
            )
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
                can_async_copy=True, last_use_op=edge.dst_op, gmem_sectors_32b=ideal_sec,
                bank_conflict_way=bc, call_action="mech2_g2s_direct",
            )
            plans.append(_build_single_plan(graph, "mech2_g2s_direct", edge, c, L_d_dst, fp_steps))

    # --- Mech 1 (Law 2 HBM->Reg): 128-bit coalesced LDG + min-round Warp-SHFL (0 SMEM!) ---
    if allow_reg and not _is_zero_cost_reg_rename(L_s_ld, L_d_ld):
        f_res = factorize_filtration(
            L_d_ld, load_node.elem_bits, vec_bits, arch.max_shfl_rounds, direction="load"
        )
        if f_res is not None:
            shfl_w = f_res.rounds * _regs_per_thread(L_d_ld)
            c = CarrierContract(
                edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                tile_bytes=tbytes, extra_smem_bytes=0, can_async_copy=False,
                last_use_op=edge.dst_op, gmem_sectors_32b=ideal_sec, shfl_words=shfl_w,
                call_action=f"mech1_ldg128_shfl_{f_res.rounds}r",
            )
            plans.append(_build_single_plan(graph, f"mech1_ldg_shfl_{f_res.rounds}r", edge, c, L_d_dst, fp_steps))

    # --- Mech 2a (Law 1 HBM->SMEM->Reg): TMA/cp.async into SMEM(Swizzle) + LDSM(.T) / LDS into Reg! ---
    if "shared" in src_scopes and allow_reg and can_f2:
        is_trans = edge.view_perm == (1, 0) or _is_pure_2d_transpose_mismatch(L_s_ld, L_d_ld, load_node.shape)
        sw, bc = synthesize_swizzle(
            [_smem_read_port_phi(L_d_ld, smem_bits)], smem_bits, load_node.elem_bits,
            tma_restricted=arch.supports_tma, access_bytes=16, smem_banks=arch.smem_banks,
        )
        if not is_trans or (load_node.elem_bits in arch.ldsm_trans_bits):
            action = "mech2_g2s_ldsm_trans" if is_trans else "mech2_g2s_ldsm"
            bc_eff = bc
            if _feeds_scalar_dequant_mma(graph, load_node, edge, arch):
                # Without intra-tile 128-bit PrepackHBM, sub-16-bit non-ldmatrix dequant falls back
                # to narrow scalar SMEM/LDS loads (4x-8x issue/bank penalty).
                bc_eff = max(bc, 32 // max(1, load_node.elem_bits))
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=tbytes,
                can_async_copy=True, last_use_op=edge.dst_op, early_release=True,
                gmem_sectors_32b=ideal_sec, shfl_words=0, bar_ops=0, bank_conflict_way=bc_eff, call_action=action,
            )
            plans.append(_build_single_plan(graph, action, edge, c, L_d_dst, fp_steps))
        else:
            # No hardware ldsm.trans for this dtype (e.g. FP8 or AMD CDNA): try SMEM Law 2 LDS.128 + SHFL!
            f_smem = factorize_filtration(
                L_d_ld, load_node.elem_bits, vec_bits, arch.max_smem_shfl_rounds,
                direction="load", smem_addr_mat=eye_f2(smem_bits), access_bytes=16, smem_banks=arch.smem_banks,
            )
            shfl_w = f_smem.rounds * _regs_per_thread(L_d_ld) if f_smem is not None else 0
            bc_s = f_smem.bank_conflict_way if f_smem is not None else bc
            action = f"mech2_g2s_lds_shfl_{f_smem.rounds}r" if f_smem is not None else "mech2_g2s_scalar_lds"
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=tbytes,
                can_async_copy=True, last_use_op=edge.dst_op, early_release=True,
                gmem_sectors_32b=ideal_sec, shfl_words=shfl_w, bar_ops=0, bank_conflict_way=bc_s, call_action=action,
            )
            plans.append(_build_single_plan(graph, action, edge, c, L_d_dst, fp_steps))

    # --- Mech 2b (Law 1 HBM->SMEM direct to WGMMA SS operand): K-major or FP16 MN-major descriptor! ---
    if allow_shared and can_f2 and not _is_zero_cost_reg_rename(L_s_ld, L_d_ld):
        is_wgmma_lhs_ss = (dst_node.kind == "wgmma" and edge.dst_port == "lhs")
        is_wgmma_dual_t = any(
            st.rewrite is not None and st.rewrite.get("kind") == "gemm_transpose_dual"
            for st in fp_steps
        )
        is_wgmma_rhs_mn = (
            dst_node.kind == "wgmma"
            and edge.dst_port == "rhs"
            and load_node.elem_bits in arch.wgmma_mn_major_bits
            and (_is_pure_2d_transpose_mismatch(L_s_ld, L_d_ld, load_node.shape) or is_wgmma_dual_t)
        )
        if is_wgmma_lhs_ss or is_wgmma_rhs_mn or (is_wgmma_dual_t and dst_node.kind == "wgmma"):
            action = "mech2_g2s_wgmma_ss_kmajor" if (is_wgmma_lhs_ss or is_wgmma_dual_t) else "mech2_g2s_wgmma_mn_major"
            sw, bc = synthesize_swizzle(
                [_smem_read_port_phi(L_s_ld, smem_bits)], smem_bits, load_node.elem_bits,
                tma_restricted=arch.supports_tma, access_bytes=16,
            )
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
                can_async_copy=True, last_use_op=edge.dst_op, gmem_sectors_32b=ideal_sec,
                bank_conflict_way=bc, call_action=action,
            )
            plans.append(_build_single_plan(graph, action, edge, c, L_d_dst, fp_steps))

    # --- Mech 2c (HBM Direct G2R fallback): handles non-pow2 strides (can_fold_to_f2 == False) ---
    if allow_reg and (not can_f2 or not plans):
        uncoal_sec = _uncoalesced_32b_sectors(load_node, L_d_ld)
        c = CarrierContract(
            edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
            tile_bytes=tbytes, extra_smem_bytes=0, can_async_copy=False,
            last_use_op=edge.dst_op, gmem_sectors_32b=uncoal_sec, call_action="mech2_g2r_direct",
        )
        plans.append(_build_single_plan(graph, "mech2_g2r_direct", edge, c, L_d_dst, fp_steps))

    # --- Mech 2d (PrepackHBM): offline static_weight repack (strict mutability + B_valid guard!) ---
    if hb is not None and hb.mutability == "static_weight" and not _is_zero_cost_reg_rename(L_s_ld, L_d_ld):
        pi_hbm = solve_left_pi_mod_reg(L_d_ld, L_s_ld)
        if pi_hbm is not None and check_affine_preserves_box(pi_hbm[0], pi_hbm[1], hb.valid_shape):
            prep_tag = f"prepack_{hb.tensor_name}"
            repack_meta = ({
                "tensor_name": hb.tensor_name,
                "param_name": hb.tensor_name,
                "load_node": load_node.id,
                "P_rows": pi_hbm[0].rows,
                "c_off": pi_hbm[1],
                "linked_meta": load_node.linked_meta,
            },)
            # Emit BOTH `shared` (128-bit TMA/cp.async pipelined!) and `reg` (0 SMEM G2R!) when legal!
            prepack_scopes: list[str] = []
            if (allow_shared or "shared" in src_scopes) and can_f2:
                prepack_scopes.append("shared")
            if allow_reg:
                prepack_scopes.append("reg")
            for sc_use in prepack_scopes:
                sw = None
                if sc_use == "shared":
                    sw, bc = synthesize_swizzle(
                        [_smem_read_port_phi(L_d_ld, smem_bits)], smem_bits, load_node.elem_bits,
                        tma_restricted=arch.supports_tma, access_bytes=16,
                    )
                else:
                    bc = 1
                extra_sm = 0 if (sc_use == "reg" or allow_shared) else tbytes
                c = CarrierContract(
                    edge_id=edge.id, scope=sc_use, loop_id=lid, loop_depth=depth, phase=phase,
                    smem_map=(eye_f2(smem_bits) if sc_use == "shared" else None),
                    swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=extra_sm,
                    can_async_copy=(sc_use == "shared"), last_use_op=edge.dst_op,
                    early_release=(sc_use == "shared" and allow_reg),
                    gmem_sectors_32b=ideal_sec, bank_conflict_way=bc,
                    prep_action=prep_tag, call_action=f"mech2_prepack_hbm_{sc_use}",
                )
                plans.append(_build_single_plan(graph, f"mech2_prepack_hbm_{sc_use}", edge, c, L_d_dst, fp_steps, extra_repacks=repack_meta))

    # --- Mech 3 fallback when allow_shared is required and no on-chip (0-prep) shared plan exists (e.g. FP8 transpose) ---
    # Also emit on non-TMA MMA arches (e.g. A100 SM80) for 8-bit N-major dynamic R=1 `mma.rhs` where
    # hardware `ldmatrix.trans` is unavailable (so F0 bilateral SMEM transpose avoids 512x scalar `ld.shared.b8`).
    dst_n_m3 = graph.nodes[edge.dst_op]
    need_8b_mma_rhs_m3 = (
        (not arch.supports_tma)
        and dst_n_m3.kind in ("wgmma", "mma")
        and edge.dst_port == "rhs"
        and int(load_node.elem_bits) not in arch.ldsm_trans_bits
        and not any(
            p.contracts[edge.id].call_action in ("mech2_g2s_ldsm", "mech2_g2s_ldsm_trans")
            for p in plans
        )
    )
    if (
        allow_shared
        and not any(
            p.contracts[edge.id].scope == "shared" and p.contracts[edge.id].prep_action is None
            for p in plans
        )
    ) or need_8b_mma_rhs_m3:
        sw, bc = synthesize_swizzle(
            [_smem_read_port_phi(L_d_ld, smem_bits)], smem_bits, load_node.elem_bits,
            tma_restricted=arch.supports_tma, access_bytes=16,
        )
        # F0 bilateral-vectorized 2D micro-tile `(vec_out_elems, vec_in_elems)`:
        # 128-bit contiguous write along transposed axis (also spans 16-token paired_k in V_reg)
        # x 32-bit contiguous read along source axis (enables ldmatrix + prmt.b32 + st.shared.v4, 0 scalar b8!).
        eb = max(1, int(load_node.elem_bits))
        vec_out = max(1, 128 // eb)
        vec_in = max(1, 32 // eb)
        if len(load_node.shape) >= 2:
            vec_out = min(vec_out, int(load_node.shape[0]))
            vec_in = min(vec_in, int(load_node.shape[1]))
        dst_n = graph.nodes[edge.dst_op]
        m_indep = (dst_n.kind in ("wgmma", "mma") and edge.dst_port == "rhs")
        c_new = CarrierContract(
            edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
            smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=tbytes,
            can_async_copy=True, last_use_op=edge.dst_op, early_release=False,
            gmem_sectors_32b=ideal_sec, bar_ops=1, bank_conflict_way=bc,
            call_action="mech3_smem_transpose_new_buf",
            transpose_microtile=(vec_out, vec_in),
            is_m_independent_bridge=m_indep,
        )
        plans.append(_build_single_plan(graph, "mech3_smem_new_buf", edge, c_new, L_d_dst, fp_steps))

    return plans


def emit_store_mechanisms(
    graph: Graph,
    store_node: Node,
    edge: Edge,
    L_s: Layout,
    L_d: Layout,
    fp_steps: tuple[PropStep, ...],
    arch: ArchSpec,
    src_scope: str | None = None,
) -> list[CandidatePlan]:
    """Emit all legal Mech 0–3 mechanisms at an HBM Store boundary (`edge.src_op -> store_node`)."""
    plans: list[CandidatePlan] = []
    lid, depth, phase = _node_loop_meta(graph, store_node)
    tbytes = _tile_bytes(store_node.shape, store_node.elem_bits)
    ideal_sec = _ideal_32b_sectors(store_node.shape, store_node.elem_bits)
    vec_bits = _hbm_vec_logic_bits(store_node)
    smem_bits = L_d.M.n_rows
    hb = store_node.hbm_boundary
    can_f2 = True if hb is None else hb.can_tile_g2s_tma()

    # Mech 0: already matches Store layout
    if _is_zero_cost_reg_rename(L_s, L_d):
        c = CarrierContract(
            edge_id=edge.id, scope=(src_scope or "reg"), loop_id=lid, loop_depth=depth, phase=phase,
            tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=store_node.id,
            gmem_sectors_32b=ideal_sec, call_action="mech0_stg128",
        )
        plans.append(_build_single_plan(graph, "mech0_stg128", edge, c, L_d, fp_steps))
        return plans

    # Mech 1 (Law 2 Reg->HBM): min-round Warp-SHFL + STG.128 (0 SMEM!)
    f_res = factorize_filtration(
        L_s, store_node.elem_bits, vec_bits, arch.max_shfl_rounds, direction="store"
    )
    if f_res is not None:
        shfl_w = f_res.rounds * _regs_per_thread(L_s)
        c = CarrierContract(
            edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
            tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=store_node.id,
            gmem_sectors_32b=ideal_sec, shfl_words=shfl_w,
            call_action=f"mech1_shfl_{f_res.rounds}r_stg128",
        )
        plans.append(_build_single_plan(graph, f"mech1_shfl_{f_res.rounds}r_stg128", edge, c, L_d, fp_steps))

    # Mech 2 (Law 1 Reg->SMEM->HBM): STS/stmatrix -> SMEM(Swizzle) -> TMA/STG.128!
    if can_f2:
        sw, bc = synthesize_swizzle(
            [_smem_read_port_phi(L_d, smem_bits)], smem_bits, store_node.elem_bits,
            tma_restricted=arch.supports_tma, access_bytes=16,
        )
        c = CarrierContract(
            edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
            smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=tbytes,
            can_async_copy=arch.supports_tma, last_use_op=store_node.id,
            gmem_sectors_32b=ideal_sec, bar_ops=1, bank_conflict_way=bc,
            call_action="mech2_stmatrix_smem_store",
        )
        plans.append(_build_single_plan(graph, "mech2_smem_store", edge, c, L_d, fp_steps))

    # Mech 2 fallback (Direct uncoalesced STG when can_fold_to_f2 == False or no other plan)
    if not can_f2 or not plans:
        uncoal_sec = _uncoalesced_32b_sectors(store_node, L_s)
        c = CarrierContract(
            edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
            tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=store_node.id,
            gmem_sectors_32b=uncoal_sec, call_action="mech2_r2g_direct",
        )
        plans.append(_build_single_plan(graph, "mech2_r2g_direct", edge, c, L_d, fp_steps))

    return plans


def emit_edge_mechanisms(
    graph: Graph,
    edge: Edge,
    L_s: Layout,
    L_d: Layout,
    fp_steps: tuple[PropStep, ...],
    arch: ArchSpec,
    s_sc: str | None = None,
    t_sc: str | None = None,
) -> list[CandidatePlan]:
    """Emit all legal Mech 0–3 local absorptions right on `edge` (0-hop superset of Triton convert_layout)."""
    src_n = graph.nodes[edge.src_op]
    dst_n = graph.nodes[edge.dst_op]

    # Delegate directly to HBM boundary emitters when edge touches Load or Store
    if src_n.kind == "load" and s_sc is None:
        return emit_load_mechanisms(graph, src_n, edge, L_s, L_d, fp_steps, arch, target_scope=t_sc)
    if dst_n.kind == "store" and t_sc is None:
        return emit_store_mechanisms(graph, dst_n, edge, L_s, L_d, fp_steps, arch, src_scope=s_sc)

    plans: list[CandidatePlan] = []
    lid, depth, phase = _edge_loop_meta(graph, edge)
    tbytes = _tile_bytes(edge.shape, edge.elem_bits)
    src_scopes = frozenset({s_sc}) if s_sc else _port_scopes(arch, src_n.kind, "out")
    dst_scopes = frozenset({t_sc}) if t_sc else _port_scopes(arch, dst_n.kind, edge.dst_port)
    common = src_scopes & dst_scopes
    smem_bits = L_d.M.n_rows

    # --- Mech 0: Zero-cost direct match (identity / zero_reg_rename) with compatible scope ---
    if _is_zero_cost_reg_rename(L_s, L_d) and common:
        sc = "reg" if "reg" in common else "shared"
        c = CarrierContract(
            edge_id=edge.id, scope=sc, loop_id=lid, loop_depth=depth, phase=phase,
            tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=edge.dst_op,
            call_action="mech0_direct",
        )
        plans.append(_build_single_plan(graph, "mech0_direct", edge, c, L_d, fp_steps))
        return plans

    # --- Mech 1 (Reg layer): solve_right_T intra-thread / intra-warp SHFL (0 SMEM!) ---
    if "reg" in common:
        rt = solve_right_T(L_s, L_d)
        if rt is not None:
            T_mat, t_vec = rt
            cls = classify_right_T(T_mat, t_vec, L_s.dims)
            if cls in ("intra_thread_slot", "intra_thread_select"):
                c = CarrierContract(
                    edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                    tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=edge.dst_op,
                    shfl_words=0, call_action=f"mech1_{cls}",
                )
                plans.append(_build_single_plan(graph, f"mech1_{cls}", edge, c, L_d, fp_steps))
            elif cls == "intra_warp_shfl":
                rounds, _ = extract_bfly_shfl_rounds(T_mat, L_s.dims, t_vec)
                if rounds <= arch.max_shfl_rounds:
                    shfl_w = rounds * _regs_per_thread(L_s)
                    c = CarrierContract(
                        edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                        tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=edge.dst_op,
                        shfl_words=shfl_w, call_action=f"mech1_shfl_{rounds}r",
                    )
                    plans.append(_build_single_plan(graph, f"mech1_shfl_{rounds}r", edge, c, L_d, fp_steps))

    # --- Mech 2 (Existing SMEM decoupling when src is already pinned in SMEM `s_sc == "shared"`) ---
    if s_sc == "shared":
        # 2a. Hopper WGMMA MN-major dual-view read on existing SMEM (FP16/BF16 only, 0 extra SMEM!)
        if (
            "shared" in dst_scopes
            and dst_n.kind == "wgmma"
            and edge.dst_port in ("lhs", "rhs")
            and edge.elem_bits in arch.wgmma_mn_major_bits
            and _is_pure_2d_transpose_mismatch(L_s, L_d, edge.shape)
        ):
            sw, total_bc = synthesize_swizzle(
                [_smem_read_port_phi(L_s, smem_bits), _smem_read_port_phi(L_d, smem_bits)],
                smem_bits, edge.elem_bits, tma_restricted=arch.supports_tma, access_bytes=16,
            )
            per_port_bc = max(1, (total_bc + 1) // 2)
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
                can_async_copy=True, last_use_op=edge.dst_op, bank_conflict_way=per_port_bc,
                call_action="mech2_smem_wgmma_mn_major",
            )
            plans.append(_build_single_plan(graph, "mech2_smem_mn_major", edge, c, L_d, fp_steps))
        # 2b. Existing SMEM -> Reg consumer (`elem{"reg"}` reading from shared-pinned fork!): 0 extra SMEM!
        if "reg" in dst_scopes:
            is_trans = edge.view_perm == (1, 0) or _is_pure_2d_transpose_mismatch(L_s, L_d, edge.shape)
            sw, bc = synthesize_swizzle(
                [_smem_read_port_phi(L_d, smem_bits)], smem_bits, edge.elem_bits,
                tma_restricted=arch.supports_tma, access_bytes=16,
            )
            action = "mech2_s2r_ldsm_trans" if (is_trans and edge.elem_bits in arch.ldsm_trans_bits) else "mech2_s2r_ldsm"
            c = CarrierContract(
                edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
                can_async_copy=False, last_use_op=edge.dst_op, bank_conflict_way=bc,
                call_action=action,
            )
            plans.append(_build_single_plan(graph, action, edge, c, L_d, fp_steps))

    # --- Mech 3 (Explicit SMEM scratch bridge — guaranteed fallback, never empty!) ---
    sw, bc = synthesize_swizzle(
        [_smem_read_port_phi(L_d, smem_bits)], smem_bits, edge.elem_bits,
        tma_restricted=arch.supports_tma, access_bytes=16,
    )
    is_fork_consumer = len(graph.out_edges(edge.src_op)) >= 2
    # 3a. `reuse="new_buf"`: +extra_smem, enables Early_Release on multi-consumer main buffer!
    c_new = CarrierContract(
        edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
        smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=tbytes,
        can_async_copy=False, last_use_op=edge.dst_op, early_release=is_fork_consumer,
        bar_ops=1, bank_conflict_way=bc, call_action="mech3_smem_new_buf",
    )
    plans.append(_build_single_plan(graph, "mech3_smem_new_buf", edge, c_new, L_d, fp_steps))

    # 3b. `reuse="in_place"` (0 extra SMEM, +2 bar_ops, early_release=False):
    #     Only legal when src is already in SMEM (`s_sc == "shared"`), so in-place overwrite reuses src's buffer!
    if s_sc == "shared":
        c_inp = CarrierContract(
            edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
            smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
            can_async_copy=False, last_use_op=edge.dst_op, early_release=False,
            bar_ops=2, bank_conflict_way=bc, call_action="mech3_smem_in_place",
        )
        plans.append(_build_single_plan(graph, "mech3_smem_in_place", edge, c_inp, L_d, fp_steps))

    return plans


# ---------------------------------------------------------------------------
# 4. Plan merging & lightweight per-conflict Pareto pruning
# ---------------------------------------------------------------------------

def merge_subplans(
    subplans: list[CandidatePlan],
    tag_prefix: str,
) -> CandidatePlan | None:
    """Merge AND-subgoal / fork-branch CandidatePlans; reject immediately on Rule A node_pi contradiction!"""
    contracts: dict[int, CarrierContract] = {}
    mut_layouts: dict[int, Layout] = {}
    node_pis: dict[int, tuple[F2Matrix, int]] = {}
    fp_nodes: set[int] = set()
    fp_edges: set[int] = set()
    repacks: list[dict[str, Any]] = []
    rewrites: list[dict[str, Any]] = []
    tags: list[str] = []

    for sp in subplans:
        # Rule A: same intermediate node assigned two distinct left affine permutations -> algebraic contradiction!
        for nid, pi in sp.node_pis.items():
            if nid in node_pis and node_pis[nid] != pi:
                return None
            node_pis[nid] = pi
        for eid, c in sp.contracts.items():
            if eid in contracts and contracts[eid] != c:
                # Allow a real endpoint contract to override a placeholder `mech0_dual_subsumed` marker on the same edge
                if contracts[eid].call_action == "mech0_dual_subsumed":
                    contracts[eid] = c
                elif c.call_action == "mech0_dual_subsumed":
                    pass
                else:
                    return None
            else:
                contracts[eid] = c
        mut_layouts.update(sp.mutated_layouts)
        fp_nodes.update(sp.footprint_nodes)
        fp_edges.update(sp.footprint_edges)
        for rp in sp.repacks:
            if rp not in repacks:
                repacks.append(rp)
        for rw in sp.rewrites:
            if rw not in rewrites:
                rewrites.append(rw)
        tags.append(sp.tag)

    return CandidatePlan(
        tag=f"{tag_prefix}[{'+'.join(tags)}]",
        contracts=contracts,
        mutated_layouts=mut_layouts,
        node_pis=node_pis,
        footprint_nodes=frozenset(fp_nodes),
        footprint_edges=frozenset(fp_edges),
        repacks=tuple(repacks),
        rewrites=tuple(rewrites),
    )


def _passes_loop_hoist_guard(plan: CandidatePlan, origin_depth: int) -> bool:
    """Guard 1b: never push an outside-loop (depth=0) conflict INTO a loop (depth>0) with non-zero in-loop runtime cost!"""
    if origin_depth > 0:
        return True
    for c in plan.contracts.values():
        if c.loop_depth > 0:
            if c.extra_smem_bytes > 0 or c.shfl_words > 0 or c.bar_ops > 0 or c.bank_conflict_way > 1:
                return False
    return True


def pareto_prune_candidates(plans: list[CandidatePlan], *, max_keep: int = 24) -> list[CandidatePlan]:
    """Prune strictly dominated CandidatePlans WITHIN identical (footprint_nodes, capability, node_pis) groups."""
    groups: dict[tuple, list[CandidatePlan]] = {}
    for p in plans:
        gkey = (p.footprint_nodes, capability_group(p), tuple(sorted(p.node_pis.keys())))
        groups.setdefault(gkey, []).append(p)

    kept: list[CandidatePlan] = []
    for grp in groups.values():
        uniq_by_vec: dict[tuple, CandidatePlan] = {}
        for p in grp:
            uniq_by_vec.setdefault(pareto_resource_key(p), p)
        items = list(uniq_by_vec.items())
        for vec_i, pi in items:
            if not any(dominates(vec_j, vec_i) for vec_j, _ in items if vec_j != vec_i):
                kept.append(pi)

    kept.sort(key=resource_key)
    return kept[:max_keep]


# ---------------------------------------------------------------------------
# 5. Direction-Controlled Unified Propagation Kernel (`propagate_edge`)
# ---------------------------------------------------------------------------

def _is_multi_consumer_fork(graph: Graph, node_id: int) -> bool:
    return len(graph.out_edges(node_id)) >= 2


def _effective_depth(graph: Graph, fp: tuple[PropStep, ...]) -> int:
    """Count non-trivial propagation hops; zero-branching pure elem/cast pass-throughs do not starve
    multi-op fused activations (e.g. Triton TTIR `sigmoid = subf->exp->addf->divf->mulf`)."""
    return sum(
        0 if (st.rewrite is None and st.mutated_node_id is not None and graph.nodes[st.mutated_node_id].kind in ("elem", "cast"))
        else 1
        for st in fp
    )


def _solve_and_subgoals(
    graph: Graph,
    and_steps: list[PropStep],
    fp_prefix: tuple[PropStep, ...],
    last_op: int,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    arch: ArchSpec,
    max_depth: int,
    origin_depth: int,
) -> list[CandidatePlan]:
    if _effective_depth(graph, fp_prefix) >= max_depth or len(fp_prefix) >= max(max_depth * 3, 14):
        return []
    per_branch: list[list[CandidatePlan]] = []
    for st in and_steps:
        sub = propagate_edge(
            graph, st.edge_id, st.L_s, st.L_d, st.dirs, fwd, bwd, arch,
            target_scope=st.target_scope,
            max_depth=max_depth,
            _fp_init=fp_prefix + (st,),
            _last_op=last_op,
            _origin_depth=origin_depth,
        )
        if not sub:
            return []
        per_branch.append(sub[:8])
    out: list[CandidatePlan] = []
    for combo in itertools.product(*per_branch):
        merged = merge_subplans(list(combo), "and")
        if merged is not None and _passes_loop_hoist_guard(merged, origin_depth):
            out.append(merged)
    return pareto_prune_candidates(out)


def propagate_edge(
    graph: Graph,
    edge_id: int,
    L_s: Layout,
    L_d: Layout,
    init_dirs: frozenset[str],
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    arch: ArchSpec = H100_SPEC,
    *,
    src_scope: str | None = None,
    target_scope: str | None = None,
    max_depth: int = 4,
    _fp_init: tuple[PropStep, ...] = (),
    _last_op: int = -1,
    _origin_depth: int | None = None,
) -> list[CandidatePlan]:
    """Direction-controlled BFS propagation calling closed Mech 0–3 + 1 Einsum axis-equivariance law."""
    origin_depth = _origin_depth if _origin_depth is not None else _edge_loop_meta(graph, graph.edges[edge_id])[1]
    queue: deque[tuple[int, Layout, Layout, frozenset[str], str | None, str | None, tuple[PropStep, ...], int]] = deque(
        [(edge_id, L_s, L_d, init_dirs, src_scope, target_scope, _fp_init, _last_op)]
    )
    visited: set[tuple] = set()
    plans: list[CandidatePlan] = []

    while queue:
        eid, cur_Ls, cur_Ld, dirs, s_sc, t_sc, fp, last_op = queue.popleft()
        key = (eid, cur_Ls, cur_Ld, dirs, s_sc, t_sc)
        if key in visited or _effective_depth(graph, fp) > max_depth or len(fp) > max(max_depth * 3, 14):
            continue
        visited.add(key)
        edge = graph.edges[eid]

        # 1. Local absorption at `edge` (0-hop strictly covers Triton convert_layout superset!)
        #    Guard: on a multi-consumer Load fork reached by single-edge walk (`s_sc is None`),
        #    do NOT unilaterally emit single-edge PrepackHBM without coordinating sibling consumers
        #    (coordinated fork-Load PrepackHBM is handled cleanly in Step 2 below!).
        src_is_load_fork = (
            graph.nodes[edge.src_op].kind == "load"
            and _is_multi_consumer_fork(graph, edge.src_op)
            and s_sc is None
        )
        local = emit_edge_mechanisms(graph, edge, cur_Ls, cur_Ld, fp, arch, s_sc, t_sc)
        local_prep_for_fork: list[CandidatePlan] = []
        for p in local:
            if not _passes_loop_hoist_guard(p, origin_depth):
                continue
            if src_is_load_fork and p.repacks:
                local_prep_for_fork.append(p)
            else:
                plans.append(p)

        scopes_ok = _edge_scopes_compatible(graph, edge, arch, s_sc, t_sc)
        if _is_zero_cost_reg_rename(cur_Ls, cur_Ld) and scopes_ok:
            continue

        # 2. Expand ONLY along currently permitted directions
        for op_id, d in ((edge.src_op, "up"), (edge.dst_op, "down")):
            if d not in dirs or op_id == last_op:
                continue
            op = graph.nodes[op_id]

            # Coordinated upward propagation across unconflicted multi-consumer forks (Blind Spot 3.2):
            # Never unilaterally mutate a fork; instead emit AND subgoals that jointly propagate `pi`
            # UP through `op` (or offline-prepack a static_weight Load) AND DOWN into EVERY sibling
            # outgoing consumer edge `sib_e != edge` (strictly checked by Rule A + verify_plan!).
            if d == "up" and _is_multi_consumer_fork(graph, op.id):
                out_es = graph.out_edges(op.id)
                if len(out_es) <= 4 and not any(st.mutated_node_id == op.id for st in fp):
                    L_d_op = apply_view_backward(cur_Ld, edge.view_matrix, edge.view_perm)
                    L_s_op = apply_view_backward(cur_Ls, edge.view_matrix, edge.view_perm)
                    pi_op = solve_left_pi_mod_reg(L_d_op, L_s_op)

                    def _make_sib_down_steps(node_pi_use: tuple[F2Matrix, int], step_tag: str) -> list[PropStep]:
                        steps: list[PropStep] = []
                        for sib_e in out_es:
                            if sib_e.id == edge.id:
                                continue
                            sib_ls_new = apply_view_forward(L_d_op, sib_e.view_matrix, sib_e.view_perm)
                            sib_ld = bwd.get(sib_e.id)
                            if sib_ld is None:
                                sib_ld = (
                                    apply_view_forward(fwd[sib_e.id], sib_e.view_matrix, sib_e.view_perm)
                                    if sib_e.id in fwd
                                    else sib_ls_new
                                )
                            steps.append(
                                PropStep(
                                    edge_id=sib_e.id, L_s=sib_ls_new, L_d=sib_ld,
                                    dirs=frozenset({"down"}), mutated_node_id=op.id,
                                    node_pi=node_pi_use, tag=step_tag,
                                )
                            )
                        return steps

                    if op.kind == "load" and local_prep_for_fork and pi_op is not None:
                        # Static-weight Load fork: coordinate HBM prepack across ALL sibling consumers!
                        sib_down_steps = _make_sib_down_steps(pi_op, "fork_load_sibling_down")
                        if sib_down_steps:
                            sib_plans = _solve_and_subgoals(
                                graph, sib_down_steps, fp, op.id, fwd, bwd, arch,
                                max_depth, origin_depth,
                            )
                            for p_prep in local_prep_for_fork[:4]:
                                prep_c = p_prep.contracts[edge.id]
                                prep_act = prep_c.prep_action
                                for p_sib in sib_plans[:6]:
                                    # Tag EVERY sibling load-edge contract with matching `prep_action`
                                    # (including siblings whose conflict was pushed further downstream!)
                                    # so Rule A verifies all consumers consistently read prepacked HBM.
                                    adj_contracts = dict(p_sib.contracts)
                                    for se in out_es:
                                        if se.id == edge.id:
                                            continue
                                        if se.id in adj_contracts:
                                            sc_c = adj_contracts[se.id]
                                            if sc_c.prep_action is None:
                                                adj_contracts[se.id] = replace(sc_c, prep_action=prep_act)
                                        else:
                                            adj_contracts[se.id] = replace(
                                                prep_c,
                                                edge_id=se.id,
                                                extra_smem_bytes=0,
                                                last_use_op=se.dst_op,
                                            )
                                    p_sib_adj = replace(p_sib, contracts=adj_contracts)
                                    merged = merge_subplans([p_prep, p_sib_adj], "fork_prep")
                                    if merged is not None and _passes_loop_hoist_guard(merged, origin_depth):
                                        plans.append(merged)

                    elif op.kind in ("elem", "cast", "phi", "wgmma", "mma", "reduce") and scopes_ok:
                        _, fork_or_branches = apply_axis_equivariance(
                            graph, op, edge, "up", cur_Ls, cur_Ld, fwd, bwd, arch
                        )
                        for up_steps in fork_or_branches:
                            op_pi_use = next(
                                (st.node_pi for st in up_steps if st.mutated_node_id == op.id),
                                pi_op if pi_op is not None else (eye_f2(L_d_op.M.n_rows), 0),
                            )
                            sib_down_steps = _make_sib_down_steps(op_pi_use, "fork_sibling_down")
                            if sib_down_steps:
                                plans.extend(
                                    _solve_and_subgoals(
                                        graph, up_steps + sib_down_steps, fp, op.id, fwd, bwd, arch,
                                        max_depth, origin_depth,
                                    )
                                )
                continue

            # HBM boundaries already emitted by emit_edge_mechanisms above (stop walking past Load/Store)
            if (op.kind == "load" and d == "up") or (op.kind == "store" and d == "down"):
                continue

            # Pure scope conflict gate: left-multiplication MUST NOT skip S2R/R2S — only try WGMMA bilinear dual!
            # Also try WGMMA bilinear dual on Hopper FP8 non-K-major `load -> wgmma.rhs` (no MN-major SMEM support).
            is_fp8_rhs_dual = (
                scopes_ok
                and d == "down"
                and op.kind == "wgmma"
                and edge.dst_port == "rhs"
                and edge.elem_bits not in arch.wgmma_mn_major_bits
            )
            if (not scopes_ok) or is_fp8_rhs_dual:
                if d == "down" and op.kind in ("wgmma", "mma"):
                    dual_branches = try_wgmma_bilinear_dual(graph, op, edge, cur_Ls, cur_Ld, fwd, bwd, arch)
                    for and_steps in dual_branches:
                        if len(and_steps) == 1 and and_steps[0].dirs == frozenset():
                            # Self-absorbed dual (no downstream edge)
                            st = and_steps[0]
                            lid, depth, phase = _edge_loop_meta(graph, edge)
                            c = CarrierContract(
                                edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                                tile_bytes=_tile_bytes(edge.shape, edge.elem_bits), extra_smem_bytes=0,
                                last_use_op=op.id, call_action="mech0_wgmma_dual",
                            )
                            plans.append(_build_single_plan(graph, "mech0_wgmma_dual", edge, c, cur_Ls, fp + (st,)))
                        else:
                            plans.extend(
                                _solve_and_subgoals(
                                    graph, and_steps, fp, op.id, fwd, bwd, arch,
                                    max_depth, origin_depth,
                                )
                            )
                if not scopes_ok:
                    continue

            # Intermediate op: apply unified 1-law axis equivariance
            mech0_hits, or_branches = apply_axis_equivariance(
                graph, op, edge, d, cur_Ls, cur_Ld, fwd, bwd, arch
            )
            for hit in mech0_hits:
                lid, depth, phase = _edge_loop_meta(graph, edge)
                c = CarrierContract(
                    edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
                    tile_bytes=_tile_bytes(edge.shape, edge.elem_bits), extra_smem_bytes=0,
                    last_use_op=op.id, call_action=f"mech0_{hit.reason}",
                )
                p = _build_single_plan(graph, f"mech0_{hit.reason}", edge, c, hit.mutated_layout, fp)
                if _passes_loop_hoist_guard(p, origin_depth):
                    plans.append(p)

            for and_steps in or_branches:
                if len(and_steps) == 1:
                    st = and_steps[0]
                    queue.append((st.edge_id, st.L_s, st.L_d, st.dirs, None, st.target_scope, fp + (st,), op.id))
                else:
                    plans.extend(
                        _solve_and_subgoals(
                            graph, and_steps, fp, op.id, fwd, bwd, arch,
                            max_depth, origin_depth,
                        )
                    )

    return pareto_prune_candidates(plans)


# ---------------------------------------------------------------------------
# 6. Unified Entry: `solve_conflict(graph, conflict, fwd, bwd, arch)`
# ---------------------------------------------------------------------------

def _candidate_bases(conflict: Conflict, arch: ArchSpec) -> list[tuple[Layout, str]]:
    """Enumerate deduplicated (r0, s0) candidate bases for bwd_bwd fork or fwd_fwd join."""
    layouts: list[Layout] = []
    if conflict.L_fwd is not None:
        layouts.append(conflict.L_fwd)
    if conflict.kind == "bwd_bwd":
        for _, lay, _ in conflict.consumer_edges:
            if lay is not None and lay not in layouts:
                layouts.append(lay)
    else:
        for _, lay, _ in conflict.producer_edges:
            if lay is not None and lay not in layouts:
                layouts.append(lay)
    scopes = sorted(conflict.up_allowed_scopes) if conflict.up_allowed_scopes else ["reg"]
    return [(r0, s0) for r0 in layouts for s0 in scopes]


def _combine_fork_shared_swizzle(
    graph: Graph,
    fork_node: Node,
    merged: CandidatePlan,
    r0: Layout,
    arch: ArchSpec,
) -> CandidatePlan:
    """When a bwd_bwd fork selects s0='shared' and multiple consumers share its SMEM buffer,
    jointly re-synthesize Swizzle across ALL shared read ports simultaneously!"""
    read_ports: list[tuple[F2Matrix, tuple[int, int, int, int]]] = []
    smem_bits = r0.M.n_rows
    shared_eids: list[int] = []
    for oe in graph.out_edges(fork_node.id):
        c = merged.contracts.get(oe.id)
        if c is not None and c.scope == "shared" and c.extra_smem_bytes == 0:
            shared_eids.append(oe.id)
            lay = merged.mutated_layouts.get(oe.id, r0)
            read_ports.append(_smem_read_port_phi(apply_view_backward(lay, oe.view_matrix, oe.view_perm), smem_bits))
    if len(read_ports) < 2:
        return merged

    sw, total_bc = synthesize_swizzle(
        read_ports, smem_bits, fork_node.elem_bits,
        tma_restricted=arch.supports_tma, access_bytes=16,
    )
    avg_bc = max(1, (total_bc + len(read_ports) - 1) // len(read_ports))
    new_contracts = dict(merged.contracts)
    for eid in shared_eids:
        new_contracts[eid] = replace(new_contracts[eid], swizzle=sw, bank_conflict_way=avg_bc)
    return replace(merged, contracts=new_contracts)


def solve_conflict(
    graph: Graph,
    conflict: Conflict,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    arch: ArchSpec = H100_SPEC,
    *,
    max_depth: int = 4,
) -> list[CandidatePlan]:
    """Unified solver for fwd_bwd, bwd_bwd (fork), and fwd_fwd (join) across GEOM & SCOPE conflicts."""
    if conflict.kind == "fwd_bwd":
        assert conflict.edge_id is not None
        e = graph.edges[conflict.edge_id]
        l_s = conflict.L_src or (apply_view_forward(fwd[e.id], e.view_matrix, e.view_perm) if e.id in fwd else bwd[e.id])
        l_d = conflict.L_dst or bwd.get(e.id, l_s)
        return propagate_edge(
            graph, e.id, l_s, l_d, frozenset({"up", "down"}), fwd, bwd, arch, max_depth=max_depth
        )

    assert conflict.node_id is not None
    node = graph.nodes[conflict.node_id]
    all_plans: list[CandidatePlan] = []

    if conflict.kind == "bwd_bwd":
        # Check if Load-rooted fork can also issue independent dual loads from HBM (e.g. Triton MODE="xpose")!
        if node.kind == "load":
            dual_lists: list[list[CandidatePlan]] = []
            for eid, l_cons, _ in conflict.consumer_edges:
                e_out = graph.edges[eid]
                l_s_e = apply_view_forward(conflict.L_fwd, e_out.view_matrix, e_out.view_perm) if conflict.L_fwd else l_cons
                l_d_e = apply_view_forward(l_cons, e_out.view_matrix, e_out.view_perm) if l_cons else l_s_e
                sub = emit_load_mechanisms(graph, node, e_out, l_s_e, l_d_e, (), arch)
                if sub:
                    dual_lists.append(sub[:4])
            if len(dual_lists) == len(conflict.consumer_edges):
                for combo in itertools.product(*dual_lists):
                    # Dual-load pays independent HBM sectors for each consumer (no shared SMEM contention)
                    m = merge_subplans(list(combo), "fork_dual_load")
                    if m is not None:
                        all_plans.append(m)

        # Standard fork base selection (r0, s0): upstream anchor + per-consumer "down" branches!
        for r0, s0 in _candidate_bases(conflict, arch):
            if (
                s0 == "shared"
                and node.kind == "load"
                and node.hbm_boundary is not None
                and not node.hbm_boundary.can_tile_g2s_tma()
            ):
                continue
            branch_lists: list[list[CandidatePlan]] = []
            lid, depth, phase = _node_loop_meta(graph, node)
            tbytes = _tile_bytes(node.shape, node.elem_bits)
            ideal_sec = _ideal_32b_sectors(node.shape, node.elem_bits)
            valid_base = True

            # 1) Upstream anchoring for non-Load fork nodes when r0 != L_fwd
            if node.kind != "load" and conflict.L_fwd is not None and r0 != conflict.L_fwd:
                mech0, or_up = apply_axis_equivariance(
                    graph, node, None, "up", conflict.L_fwd, r0, fwd, bwd, arch
                )
                up_plans: list[CandidatePlan] = []
                for and_steps in or_up:
                    up_plans.extend(
                        _solve_and_subgoals(graph, and_steps, (), node.id, fwd, bwd, arch, max_depth - 1, depth)
                    )
                if not up_plans and not mech0:
                    continue
                if up_plans:
                    branch_lists.append(up_plans[:6])

            # 2) Consumer branches: matched consumers get direct 0-cost contract on (r0, s0);
            #    mismatched consumers propagate ONLY "down" with src_scope=s0!
            for eid, l_cons_pulled, cons_scopes in conflict.consumer_edges:
                e_out = graph.edges[eid]
                r0_v = apply_view_forward(r0, e_out.view_matrix, e_out.view_perm)
                l_cons_v = apply_view_forward(l_cons_pulled, e_out.view_matrix, e_out.view_perm) if l_cons_pulled is not None else r0_v
                if (l_cons_pulled is None or _is_zero_cost_reg_rename(r0, l_cons_pulled)) and (s0 in cons_scopes):
                    if node.kind == "load" and conflict.L_fwd is not None and r0 != conflict.L_fwd:
                        # Upstream load needs Prepack / Law 2 to produce r0!
                        sub = emit_load_mechanisms(
                            graph, node, e_out,
                            apply_view_forward(conflict.L_fwd, e_out.view_matrix, e_out.view_perm), r0_v, (), arch,
                            target_scope=s0,
                        )
                        if not sub:
                            valid_base = False
                            break
                        branch_lists.append(sub[:4])
                    else:
                        sw = None
                        bc = 1
                        if s0 == "shared":
                            sw, bc = synthesize_swizzle(
                                [_smem_read_port_phi(r0, r0.M.n_rows)], r0.M.n_rows, node.elem_bits,
                                tma_restricted=arch.supports_tma, access_bytes=16,
                            )
                        c = CarrierContract(
                            edge_id=eid, scope=s0, loop_id=lid, loop_depth=depth, phase=phase,
                            smem_map=(eye_f2(r0.M.n_rows) if s0 == "shared" else None),
                            swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
                            can_async_copy=(node.kind == "load" and s0 == "shared"),
                            last_use_op=e_out.dst_op,
                            gmem_sectors_32b=(ideal_sec if node.kind == "load" else 0),
                            bank_conflict_way=bc, call_action=f"fork_base_{s0}",
                        )
                        branch_lists.append([_build_single_plan(graph, f"fork_match_{s0}", e_out, c, r0_v, ())])
                else:
                    sub = propagate_edge(
                        graph, eid, r0_v, l_cons_v, frozenset({"down"}), fwd, bwd, arch,
                        src_scope=s0, max_depth=max_depth,
                    )
                    if not sub:
                        valid_base = False
                        break
                    branch_lists.append(sub[:6])

            if not valid_base or not branch_lists:
                continue
            for combo in itertools.product(*branch_lists):
                m = merge_subplans(list(combo), f"fork_{s0}")
                if m is None:
                    continue
                if s0 == "shared":
                    m = _combine_fork_shared_swizzle(graph, node, m, r0, arch)
                # Ensure Load fork charges its single shared HBM read exactly once (neither 0 nor double-counted!)
                if node.kind == "load":
                    new_c = dict(m.contracts)
                    cons_eids = [eid for eid, _, _ in conflict.consumer_edges if eid in new_c]
                    if cons_eids:
                        total_sec = sum(new_c[eid].gmem_sectors_32b for eid in cons_eids)
                        if total_sec == 0:
                            new_c[cons_eids[0]] = replace(new_c[cons_eids[0]], gmem_sectors_32b=ideal_sec)
                        elif s0 == "shared":
                            seen_load = False
                            for eid in cons_eids:
                                if new_c[eid].gmem_sectors_32b > 0:
                                    if seen_load:
                                        new_c[eid] = replace(new_c[eid], gmem_sectors_32b=0)
                                    seen_load = True
                    m = replace(m, contracts=new_c)
                all_plans.append(m)

    else:  # fwd_fwd (join): mirror-symmetric — pick base (r0, s0), push mismatched producers ONLY "up"!
        for r0, s0 in _candidate_bases(conflict, arch):
            branch_lists = []
            valid_base = True
            for eid, l_prod, prod_scopes in conflict.producer_edges:
                e_in = graph.edges[eid]
                if (l_prod is None or _is_zero_cost_reg_rename(l_prod, r0)) and (s0 in prod_scopes):
                    lid, depth, phase = _edge_loop_meta(graph, e_in)
                    tbytes = _tile_bytes(e_in.shape, e_in.elem_bits)
                    c = CarrierContract(
                        edge_id=eid, scope=s0, loop_id=lid, loop_depth=depth, phase=phase,
                        tile_bytes=tbytes, extra_smem_bytes=0, last_use_op=e_in.dst_op,
                        call_action=f"join_match_{s0}",
                    )
                    branch_lists.append([_build_single_plan(graph, f"join_match_{s0}", e_in, c, r0, ())])
                else:
                    sub = propagate_edge(
                        graph, eid, l_prod or r0, r0, frozenset({"up"}), fwd, bwd, arch,
                        target_scope=s0, max_depth=max_depth,
                    )
                    if not sub:
                        valid_base = False
                        break
                    branch_lists.append(sub[:6])
            if not valid_base or not branch_lists:
                continue
            for combo in itertools.product(*branch_lists):
                m = merge_subplans(list(combo), f"join_{s0}")
                if m is not None:
                    all_plans.append(m)

    return pareto_prune_candidates(all_plans)
