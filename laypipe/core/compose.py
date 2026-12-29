"""LayPipe Module 4 Multi-Conflict Composition & Pareto Frontier (`compose.py`).

Solves coupled conflicts cleanly without Cartesian explosion:
1. Footprint connected-component decomposition (`find_footprint_components`)
2. Intra-component Rule A (contradiction pruning) + Rule B1/B2 (cascading endpoint recomputation & shared-cost dedup)
3. Loop-aware zero-magic-number 9D Pareto pruning (`resource_key` grouped by `capability_group`)
4. Unconflicted edge dual-domain materialization (`materialize_unconflicted_edges`) + independent `verify_plan()`
"""

from __future__ import annotations

from dataclasses import replace
import itertools
from typing import Any

from laypipe.core.f2_core import apply_view_backward, synthesize_swizzle
from laypipe.core.infer import (
    Conflict,
    _port_scopes,
    enumerate_graph_warp_policy_candidates,
    infer_conflicts,
)
from laypipe.core.ir import (
    ArchSpec,
    CarrierContract,
    Edge,
    F2Matrix,
    Graph,
    H100_SPEC,
    Layout,
    LayoutPlan,
    capability_group,
    dominates,
    eye_f2,
    pareto_resource_key,
    resource_key,
)
from laypipe.core.propagate import (
    CandidatePlan,
    _edge_loop_meta,
    _ideal_32b_sectors,
    _smem_read_port_phi,
    _tile_bytes,
    solve_conflict,
)
from laypipe.core.verify import verify_plan


# ---------------------------------------------------------------------------
# 1. Exact Loop-Separated Pareto Pruning (reuses core.ir resource_key / capability_group)
# ---------------------------------------------------------------------------

def _is_ws_ready_plan(plan: Any, graph: Graph | None = None) -> bool:
    """Return True iff `plan` has NO 2D+ in-loop G2R load (preserves full-G2S/TMA WS-ready capability)."""
    for eid, c in plan.contracts.items():
        if c.loop_depth <= 0 or c.scope != "reg":
            continue
        if (
            "prepack_hbm_reg" in c.call_action
            or (("g2r" in c.call_action or "ldg" in c.call_action) and c.tile_bytes >= 1024)
        ):
            return False
        if graph is not None and eid in graph.edges:
            sn = graph.nodes[graph.edges[eid].src_op]
            if sn.kind == "load" and len(sn.shape) >= 2:
                return False
    return True


def _has_opt_rewrite_or_prepack(plan: Any) -> bool:
    """Return True iff `plan` uses an algebraic rewrite or offline PrepackHBM."""
    return bool(
        getattr(plan, "rewrites", ())
        or getattr(plan, "repacks", ())
        or any(c.prep_action for c in plan.contracts.values())
    )


def _balanced_cap(plans: list[Any], max_keep: int, graph: Graph | None = None) -> list[Any]:
    """Cap sorted Pareto plans without starving WS-ready algebraic/PrepackHBM plans behind G2R or local SHFL."""
    if len(plans) <= max_keep:
        return plans
    buckets = [
        [p for p in plans if _is_ws_ready_plan(p, graph) and _has_opt_rewrite_or_prepack(p)],
        [p for p in plans if _is_ws_ready_plan(p, graph) and not _has_opt_rewrite_or_prepack(p)],
        [p for p in plans if not _is_ws_ready_plan(p, graph)],
    ]
    non_empty = [b for b in buckets if b]
    if len(non_empty) <= 1:
        return plans[:max_keep]
    picked: list[Any] = []
    idxs = [0] * len(non_empty)
    while len(picked) < max_keep:
        progressed = False
        for bi, b in enumerate(non_empty):
            if idxs[bi] < len(b) and len(picked) < max_keep:
                picked.append(b[idxs[bi]])
                idxs[bi] += 1
                progressed = True
        if not progressed:
            break
    picked.sort(key=resource_key)
    return picked


def pareto_prune_by_capability(
    plans: list[Any],
    *,
    max_keep: int = 32,
    graph: Graph | None = None,
) -> list[Any]:
    """Lossless Pareto pruning inside each `capability_group` using 10D `pareto_resource_key`."""
    groups: dict[tuple, list[Any]] = {}
    for p in plans:
        groups.setdefault(capability_group(p), []).append(p)

    kept: list[Any] = []
    for grp in groups.values():
        uniq: dict[tuple, Any] = {}
        for p in grp:
            uniq.setdefault(pareto_resource_key(p), p)
        items = list(uniq.items())
        for vec_i, pi in items:
            if not any(dominates(vec_j, vec_i) for vec_j, _ in items if vec_j != vec_i):
                kept.append(pi)
    kept.sort(key=resource_key)
    return _balanced_cap(kept, max_keep, graph=graph)


# ---------------------------------------------------------------------------
# 2. Footprint Connected-Component Decomposition
# ---------------------------------------------------------------------------

def find_footprint_components(
    graph: Graph,
    conflicts: list[Conflict],
    per_conflict_plans: dict[int, list[CandidatePlan]],
) -> list[list[int]]:
    """Partition conflict IDs into independent connected components based on real coupling footprints.

    Two conflicts couple iff:
    - They share any edge in their candidate footprints (e.g. FP8 PV.lhs PairedK reaching load_KV -> PV.rhs!), OR
    - One conflict mutates a node (`node_pis`) that appears in the other's footprint, OR
    - They share a non-MMA compute/memory node (load, store, elem, cast, phi) whose layout/buffer is shared.
    """
    cids = [c.id for c in conflicts]
    fp_edges: dict[int, set[int]] = {}
    fp_nodes: dict[int, set[int]] = {}
    mut_nodes: dict[int, set[int]] = {}
    shared_op_nodes: dict[int, set[int]] = {}

    for c in conflicts:
        es: set[int] = set()
        ns: set[int] = set()
        ms: set[int] = set()
        if c.edge_id is not None:
            es.add(c.edge_id)
            e = graph.edges[c.edge_id]
            ns.update((e.src_op, e.dst_op))
        if c.node_id is not None:
            ns.add(c.node_id)
        for p in per_conflict_plans.get(c.id, ()):
            es.update(p.footprint_edges)
            ns.update(p.footprint_nodes)
            ms.update(p.node_pis.keys())
        fp_edges[c.id] = es
        fp_nodes[c.id] = ns
        mut_nodes[c.id] = ms
        shared_op_nodes[c.id] = {
            nid for nid in ns
            if graph.nodes[nid].kind in ("load", "store", "elem", "cast", "phi")
        }

    adj: dict[int, set[int]] = {cid: set() for cid in cids}
    for i, c1 in enumerate(cids):
        for c2 in cids[i + 1:]:
            coupled = bool(
                (fp_edges[c1] & fp_edges[c2])
                or (mut_nodes[c1] & fp_nodes[c2])
                or (mut_nodes[c2] & fp_nodes[c1])
                or (shared_op_nodes[c1] & shared_op_nodes[c2])
            )
            if coupled:
                adj[c1].add(c2)
                adj[c2].add(c1)

    visited: set[int] = set()
    comps: list[list[int]] = []
    for cid in cids:
        if cid in visited:
            continue
        comp: list[int] = []
        stack = [cid]
        visited.add(cid)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


# ---------------------------------------------------------------------------
# 3. Rule A (Contradiction) + Rule B1/B2 (Cascading Endpoint & Shared-Boundary Dedup)
# ---------------------------------------------------------------------------

def _reconcile_overlapping_edge(
    graph: Graph,
    eid: int,
    c1: CarrierContract,
    c2: CarrierContract,
    p1: CandidatePlan,
    p2: CandidatePlan,
) -> tuple[CarrierContract, bool] | None:
    """Rule B1/B2 reconciliation when two coupled conflicts land on the same edge `eid`.

    Returns `(reconciled_contract, owner_is_p1)` where `owner_is_p1=True` means `p1` owns the
    surviving contract (superseding `p2` on `eid`) and `False` means `p2` supersedes `p1`.

    - Identical contracts -> share once (Rule B2).
    - One plan carries a contraction-K / sibling rewrite (e.g. FP8 MLA PairedK landing on PV.rhs) while
      the other already has an SMEM bridge (`mech3_smem_new_buf` / `mech3_smem_in_place`) or dual-load
      on that edge -> absorb the permutation inside the existing SMEM repack at 0 extra SMEM & 0 extra bar!
    - Two static-weight PrepackHBM on the same edge -> merge into a single PrepackHBM!
    - Otherwise incompatible scopes/actions -> reject cleanly.
    """
    if c1 == c2:
        return c1, True

    p1_has_pair = any(rw.get("kind") == "paired_contraction_k" for rw in p1.rewrites)
    p2_has_pair = any(rw.get("kind") == "paired_contraction_k" for rw in p2.rewrites)
    p1_has_dual = any(rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") for rw in p1.rewrites)
    p2_has_dual = any(rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") for rw in p2.rewrites)

    # Rule B1 for WGMMA bilinear dual / GEMM transpose dual: the rewrite plan already recomputed the
    # post-dual target layout & absorption on this edge, superseding the obsolete pre-dual local conflict!
    if p1_has_dual ^ p2_has_dual:
        return (c1, True) if p1_has_dual else (c2, False)

    # Two sibling dual GEMMs sharing a downstream epilogue (e.g., SwiGLU `ag * sigmoid(ag) * au`):
    # once both agree on `node_pis` (checked by Rule A), the sibling's `mech0_dual_subsumed` cancels
    # the other plan's speculative `mech3_smem_new_buf` bridge on that sibling output edge!
    if p1_has_dual and p2_has_dual:
        c1_sub = c1.call_action == "mech0_dual_subsumed"
        c2_sub = c2.call_action == "mech0_dual_subsumed"
        if c1_sub ^ c2_sub:
            return (c1, True) if c1_sub else (c2, False)

    # Paired-K sibling landing on an edge already handled by a fork SMEM bridge or Prepack/Load!
    if p1_has_pair ^ p2_has_pair:
        base_c, pair_c = (c2, c1) if p1_has_pair else (c1, c2)
        base_is_p1 = not p1_has_pair
        if base_c.scope == "shared":
            # Existing SMEM transpose bridge (new_buf / in_place) absorbs the 16-token K perm for free!
            # Note: do NOT adopt pair_c.prep_action here — the SMEM bridge already performs the repack on-chip!
            if "mech3_smem" in base_c.call_action:
                return replace(base_c, shfl_words=0, call_action=f"{base_c.call_action}_paired_k"), base_is_p1
            # If pair_c solved via PrepackHBM or SMEM on a dual-load edge (supersedes pre-pair transpose/load!)
            if pair_c.prep_action is not None or "mech3" in pair_c.call_action:
                return pair_c, p1_has_pair
            if pair_c.scope == "shared":
                return pair_c, p1_has_pair
        return None

    # Rule B2: two PrepackHBM actions on the exact same edge -> keep the lower-cost one
    if c1.prep_action is not None and c2.prep_action is not None and c1.scope == c2.scope:
        if (c1.extra_smem_bytes, c1.bar_ops) <= (c2.extra_smem_bytes, c2.bar_ops):
            return c1, True
        return c2, False

    return None


def apply_rule_a_b(
    graph: Graph,
    combo: tuple[CandidatePlan, ...],
) -> CandidatePlan | None:
    """Combine candidate plans within one connected component using Rule A (contradiction) + Rule B1/B2."""
    contracts: dict[int, CarrierContract] = {}
    contract_owner: dict[int, CandidatePlan] = {}
    mut_layouts: dict[int, Layout] = {}
    node_pis: dict[int, tuple[F2Matrix, int]] = {}
    fp_nodes: set[int] = set()
    fp_edges: set[int] = set()
    rewrites: list[dict[str, Any]] = []
    tags: list[str] = []

    for plan in combo:
        # Rule A: same intermediate node assigned two distinct affine permutations -> reject!
        for nid, pi in plan.node_pis.items():
            if nid in node_pis and node_pis[nid] != pi:
                return None
            node_pis[nid] = pi

        # Rule B1/B2: reconcile overlapping edges and track exact winning owner per edge
        superseded_edges: set[int] = set()
        for eid, c in plan.contracts.items():
            if eid in contracts:
                owner = contract_owner[eid]
                rec_pair = _reconcile_overlapping_edge(graph, eid, contracts[eid], c, owner, plan)
                if rec_pair is None:
                    return None
                rec, owner_wins = rec_pair
                contracts[eid] = rec
                if owner_wins:
                    superseded_edges.add(eid)
                else:
                    contract_owner[eid] = plan
            else:
                contracts[eid] = c
                contract_owner[eid] = plan

        for eid, lay in plan.mutated_layouts.items():
            if eid not in superseded_edges:
                mut_layouts[eid] = lay
        fp_nodes.update(plan.footprint_nodes)
        fp_edges.update(plan.footprint_edges)
        for rw in plan.rewrites:
            if rw not in rewrites:
                rewrites.append(rw)
        tags.append(plan.tag)

    # Collect repacks strictly from the winning owner of each active `prep_action` contract,
    # and enforce Rule A: one HBM load_node can have AT MOST ONE unique offline repack `(P_rows, c_off)`!
    filtered_repacks: list[dict[str, Any]] = []
    repack_by_load: dict[int, tuple[tuple[int, ...], int]] = {}
    for eid, c in contracts.items():
        if c.prep_action is None:
            continue
        owner = contract_owner[eid]
        for rp in owner.repacks:
            tname = rp.get("tensor_name", "")
            if f"prepack_{tname}" != c.prep_action:
                continue
            ld_id = rp.get("load_node")
            sig = (tuple(rp.get("P_rows", ())), int(rp.get("c_off", 0)))
            if ld_id in repack_by_load:
                if repack_by_load[ld_id] != sig:
                    return None  # Rule A HBM contradiction: two distinct offline prepacks on the same tensor!
                continue
            repack_by_load[ld_id] = sig
            filtered_repacks.append(rp)

    # Also reject if a load_node is prepacked in HBM while another consumer edge of the SAME load_node
    # still expects raw un-prepacked HBM layout (`fork_base_shared` / `mech2_g2s_direct` / `default_*`)!
    for ld_id in repack_by_load:
        for oe in graph.out_edges(ld_id):
            oc = contracts.get(oe.id)
            if oc is not None and oc.prep_action is None and oc.call_action in (
                "fork_base_shared", "mech2_g2s_direct", "default_shared", "default_reg",
            ):
                return None

    return CandidatePlan(
        tag="+".join(tags),
        contracts=contracts,
        mutated_layouts=mut_layouts,
        node_pis=node_pis,
        footprint_nodes=frozenset(fp_nodes),
        footprint_edges=frozenset(fp_edges),
        repacks=tuple(filtered_repacks),
        rewrites=tuple(rewrites),
    )


# ---------------------------------------------------------------------------
# 4. Stage 2 Closing: Materialize Unconflicted Edges (RS/SS + In-Loop G2S/G2R)
# ---------------------------------------------------------------------------

def _effective_dst_port(edge: Edge, dual_ops: set[int]) -> str:
    """Account for WGMMA bilinear / GEMM transpose dual swapping `lhs <-> rhs` ports."""
    if edge.dst_op in dual_ops:
        if edge.dst_port == "lhs":
            return "rhs"
        if edge.dst_port == "rhs":
            return "lhs"
    return edge.dst_port


def _make_default_carrier(
    graph: Graph,
    edge: Edge,
    lay: Layout | None,
    arch: ArchSpec,
    dual_ops: set[int] | None = None,
) -> CarrierContract:
    src_n, dst_n = graph.nodes[edge.src_op], graph.nodes[edge.dst_op]
    eff_port = _effective_dst_port(edge, dual_ops or set())
    src_sc = _port_scopes(arch, src_n.kind, "out")
    dst_sc = _port_scopes(arch, dst_n.kind, eff_port)
    common = src_sc & dst_sc
    lid, depth, phase = _edge_loop_meta(graph, edge)
    tbytes = _tile_bytes(edge.shape, edge.elem_bits)

    if "shared" in common and "reg" not in common:
        # Mandatory SMEM edge (e.g. unconflicted load_K_pe -> wgmma_QKpe.rhs!)
        smem_bits = lay.M.n_rows if lay is not None else 12
        sw, bc = (
            synthesize_swizzle(
                [_smem_read_port_phi(apply_view_backward(lay, edge.view_matrix, edge.view_perm), smem_bits)],
                smem_bits, edge.elem_bits, tma_restricted=arch.supports_tma, access_bytes=16,
            )
            if lay is not None
            else (None, 1)
        )
        return CarrierContract(
            edge_id=edge.id, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
            smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes, extra_smem_bytes=0,
            can_async_copy=(src_n.kind == "load"), last_use_op=edge.dst_op,
            gmem_sectors_32b=(_ideal_32b_sectors(src_n.shape, src_n.elem_bits) if src_n.kind == "load" else 0),
            bank_conflict_way=bc, call_action="default_shared",
        )

    gmem_sec = 0
    if src_n.kind == "load":
        gmem_sec = _ideal_32b_sectors(src_n.shape, src_n.elem_bits)
    elif dst_n.kind == "store":
        gmem_sec = _ideal_32b_sectors(dst_n.shape, dst_n.elem_bits)
    return CarrierContract(
        edge_id=edge.id, scope="reg", loop_id=lid, loop_depth=depth, phase=phase,
        tile_bytes=tbytes, extra_smem_bytes=0, can_async_copy=False,
        last_use_op=edge.dst_op,
        gmem_sectors_32b=gmem_sec,
        call_action="default_reg",
    )


def materialize_unconflicted_edges(
    graph: Graph,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    base_plan: CandidatePlan,
    arch: ArchSpec,
    *,
    expand_dual_ss: bool = True,
    max_variants: int = 8,
) -> list[LayoutPlan]:
    """Close Stage 2: attach deterministic CarrierContracts to EVERY remaining unconflicted edge.

    Dual-domain expansion (when `expand_dual_ss=True`):
    1) Unconflicted edges targeting dual-domain ports (`{"reg","shared"} <= dst_allow`, e.g. `elem/cast -> wgmma.lhs`
       or `load -> wgmma.lhs`) emit BOTH RS (`scope="reg"`) and SS (`scope="shared"` + Swizzle)!
    2) Unconflicted in-loop `Load -> reg` edges emit BOTH G2R (`reg`) and G2S+S2R (`shared`, `can_async_copy=True`)!
    """
    edge_choices: list[tuple[int, list[CarrierContract]]] = []
    dual_count = 0
    dual_ops = {
        rw["op_id"]
        for rw in base_plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }

    for eid in sorted(graph.edges.keys()):
        if eid in base_plan.contracts:
            continue
        e = graph.edges[eid]
        lay = base_plan.mutated_layouts.get(eid) or fwd.get(eid) or bwd.get(eid)
        src_n, dst_n = graph.nodes[e.src_op], graph.nodes[e.dst_op]
        eff_port = _effective_dst_port(e, dual_ops)
        dst_allow = _port_scopes(arch, dst_n.kind, eff_port)
        lid, depth, phase = _edge_loop_meta(graph, e)
        tbytes = _tile_bytes(e.shape, e.elem_bits)

        is_dual_wgmma_a = (dst_n.kind == "wgmma" and eff_port == "lhs" and {"reg", "shared"}.issubset(dst_allow))
        is_inloop_load_reg = (src_n.kind == "load" and src_n.loop_id is not None and len(src_n.shape) >= 2 and "reg" in dst_allow)

        if expand_dual_ss and dual_count < 3 and (is_dual_wgmma_a or is_inloop_load_reg):
            dual_count += 1
            rs_c = _make_default_carrier(graph, e, lay, arch, dual_ops)
            smem_bits = lay.M.n_rows if lay is not None else 12
            sw, bc = (
                synthesize_swizzle(
                    [_smem_read_port_phi(apply_view_backward(lay, e.view_matrix, e.view_perm), smem_bits)],
                    smem_bits, e.elem_bits, tma_restricted=arch.supports_tma, access_bytes=16,
                )
                if lay is not None
                else (None, 1)
            )
            if src_n.kind == "load":
                hb = src_n.hbm_boundary
                if hb is None or hb.can_tile_g2s_tma():
                    ss_c = CarrierContract(
                        edge_id=eid, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                        smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes,
                        extra_smem_bytes=(0 if is_dual_wgmma_a else tbytes),
                        can_async_copy=True, last_use_op=e.dst_op,
                        gmem_sectors_32b=_ideal_32b_sectors(src_n.shape, src_n.elem_bits),
                        bank_conflict_way=bc, call_action="dual_g2s_tma",
                    )
                    edge_choices.append((eid, [rs_c, ss_c]))
                else:
                    edge_choices.append((eid, [rs_c]))
            else:
                # elem/cast -> wgmma.lhs: RS (0 SMEM) vs SS (Mech 3 R2S + Swizzle, frees regs for WGMMA-SS!)
                ss_c = CarrierContract(
                    edge_id=eid, scope="shared", loop_id=lid, loop_depth=depth, phase=phase,
                    smem_map=eye_f2(smem_bits), swizzle=sw, tile_bytes=tbytes,
                    extra_smem_bytes=tbytes, can_async_copy=False, last_use_op=e.dst_op,
                    bar_ops=1, bank_conflict_way=bc, call_action="dual_r2s_wgmma_ss",
                )
                edge_choices.append((eid, [rs_c, ss_c]))
        else:
            edge_choices.append((eid, [_make_default_carrier(graph, e, lay, arch, dual_ops)]))

    out: list[LayoutPlan] = []
    choice_lists = [cs for _, cs in edge_choices]
    for idx, combo in enumerate(itertools.product(*choice_lists)):
        if idx >= max_variants:
            break
        full_contracts = dict(base_plan.contracts)
        full_layouts = dict(base_plan.mutated_layouts)
        suffixes: list[str] = []
        for (eid, _), c in zip(edge_choices, combo):
            full_contracts[eid] = c
            if eid not in full_layouts and (eid in fwd or eid in bwd):
                full_layouts[eid] = fwd.get(eid) or bwd[eid]
            if c.call_action.startswith("dual_"):
                suffixes.append(f"E{eid}:{c.scope}")
        tag = base_plan.tag + (f"|{','.join(suffixes)}" if suffixes else "")
        wpol_cands = (
            enumerate_graph_warp_policy_candidates(
                graph, full_contracts, arch, rewrites=base_plan.rewrites, repacks=base_plan.repacks
            )
            if arch.supports_2d_warp_grid
            else [{}]
        )
        for wp_idx, wpols in enumerate(wpol_cands):
            wp_tag = tag if wp_idx == 0 else f"{tag}|wp{wp_idx}"
            out.append(
                LayoutPlan(
                    tag=wp_tag,
                    contracts=full_contracts,
                    mutated_layouts=full_layouts,
                    node_pis=dict(base_plan.node_pis),
                    repacks=base_plan.repacks,
                    rewrites=base_plan.rewrites,
                    warp_policies=wpols,
                    native_equivalent=False,
                )
            )
    return out


# ---------------------------------------------------------------------------
# 5. Top-level Phase 2 Composition & Verification Entry
# ---------------------------------------------------------------------------

def compose_and_verify(
    graph: Graph,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    conflicts: list[Conflict],
    per_conflict_plans: dict[int, list[CandidatePlan]],
    arch: ArchSpec = H100_SPEC,
    *,
    max_per_component: int = 16,
    max_total_plans: int = 64,
    expand_dual_ss: bool = True,
) -> list[LayoutPlan]:
    """Compose per-conflict candidates into verified whole-graph Pareto LayoutPlans."""
    if not conflicts:
        empty_base = CandidatePlan(tag="zero_conflict")
        whole = materialize_unconflicted_edges(graph, fwd, bwd, empty_base, arch, expand_dual_ss=expand_dual_ss)
        return [p for p in whole if verify_plan(graph, p, arch)[0]]

    components = find_footprint_components(graph, conflicts, per_conflict_plans)
    comp_frontiers: list[list[CandidatePlan]] = []

    for comp in components:
        branch_lists = [per_conflict_plans.get(cid, []) for cid in comp]
        if any(not bl for bl in branch_lists):
            return []
        # Incremental fold inside connected component: avoids blind [:8] truncation (which starves
        # WS-ready PrepackHBM(shared) plans behind G2R plans) and avoids exponential blowup on multi-GEMM DAGs.
        frontier: list[CandidatePlan] = list(branch_lists[0])
        for bl in branch_lists[1:]:
            nxt: list[CandidatePlan] = []
            for p_acc in frontier:
                for p_cur in bl:
                    merged = apply_rule_a_b(graph, (p_acc, p_cur))
                    if merged is not None:
                        nxt.append(merged)
            if not nxt:
                return []
            # Intermediate lossless Pareto pruning grouped by (capability_group, mutated node_pis keys)
            # so dual-hoisted plans wait for sibling dual conflicts to cancel speculative epilogue bridges!
            grouped: dict[tuple, list[CandidatePlan]] = {}
            for p in nxt:
                gkey = (capability_group(p), tuple(sorted(p.node_pis.keys())))
                grouped.setdefault(gkey, []).append(p)
            pruned_step: list[CandidatePlan] = []
            for grp in grouped.values():
                uniq: dict[tuple, CandidatePlan] = {}
                for p in grp:
                    uniq.setdefault(pareto_resource_key(p), p)
                items = list(uniq.items())
                for vec_i, pi in items:
                    if not any(dominates(vec_j, vec_i) for vec_j, _ in items if vec_j != vec_i):
                        pruned_step.append(pi)
            pruned_step.sort(key=resource_key)
            frontier = _balanced_cap(pruned_step, max(max_per_component * 4, 48))
        pruned = pareto_prune_by_capability(frontier, max_keep=max_per_component)
        if not pruned:
            return []
        comp_frontiers.append(pruned)

    # Combine independent components via incremental fold + capability-balanced Pareto pruning
    # so lexicographic product truncation never starves All-G2S / PrepackHBM plans behind G2R
    # plans on multi-GEMM DAGs (e.g. 3-weight Fused QKV with 10+ independent conflict components).
    combined_bases: list[CandidatePlan] = list(comp_frontiers[0])
    for cf in comp_frontiers[1:]:
        nxt: list[CandidatePlan] = []
        for p_acc in combined_bases:
            for p_cur in cf:
                m = apply_rule_a_b(graph, (p_acc, p_cur))
                if m is not None:
                    nxt.append(m)
        if not nxt:
            return []
        combined_bases = pareto_prune_by_capability(nxt, max_keep=max(max_total_plans * 2, 96))

    combined_bases = pareto_prune_by_capability(combined_bases, max_keep=max_total_plans)

    # Materialize remaining unconflicted edges across ALL bases (never starve later Pareto bases!)
    verified: list[LayoutPlan] = []
    per_base_vars = max(4, min(8, (max_total_plans * 2) // max(1, len(combined_bases))))
    for base in combined_bases:
        for lp in materialize_unconflicted_edges(
            graph, fwd, bwd, base, arch, expand_dual_ss=expand_dual_ss, max_variants=per_base_vars
        ):
            ok, _ = verify_plan(graph, lp, arch)
            if ok:
                verified.append(lp)

    # Final Pareto dedup across whole-graph plans by (capability_group -> resource_key)
    return pareto_prune_by_capability(verified, max_keep=max_total_plans, graph=graph)


def solve_graph_layouts(
    graph: Graph,
    arch: ArchSpec = H100_SPEC,
    *,
    max_depth: int = 4,
    max_total_plans: int = 64,
    expand_dual_ss: bool = True,
) -> tuple[list[Conflict], list[LayoutPlan]]:
    """One-call Stage 1 + Stage 2 pipeline: `Graph -> infer_conflicts -> solve_conflict -> compose_and_verify`."""
    conflicts, fwd, bwd = infer_conflicts(graph, arch)
    per_conflict: dict[int, list[CandidatePlan]] = {}
    for c in conflicts:
        per_conflict[c.id] = solve_conflict(graph, c, fwd, bwd, arch, max_depth=max_depth)
    plans = compose_and_verify(
        graph, fwd, bwd, conflicts, per_conflict, arch,
        max_total_plans=max_total_plans, expand_dual_ss=expand_dual_ss,
    )
    return conflicts, plans
