"""LayPipe Module 5a (`core/pipeline.py`): Contract-driven conditional pipeline synthesis (100% DSL-agnostic).

Replaces blind Cartesian product `U x Phi x (d, WS)` with contract-driven conditional synthesis:
1. `materialize_sched_graph(graph, layout_plan, arch)` — zero-compile projection of `CarrierContract`s to
   a heterogeneous execution-unit `SchedGraph` (`TMA | TC | SFU | ALU | SMEM` + analytical cycle model)
2. `estimate_plan_smem_bytes(sgraph, pipeline)`        — exact 3-phase SMEM capacity accounting (prologue / loop / epilogue)
3. `check_hard_gates(graph, plan, arch)`               — 4 deterministic physical legality walls (0 GPU cost)
4. `solve_knapsack_versions(...)`                      — cliff-constrained Knapsack Pareto solver for arbitrary
   asymmetric per-buffer depths `(V_1, ..., V_m)` under `{S_2cta_cliff, S_cap}`
5. `synthesize_pipelines(graph, layout_plan, arch)`    — generates ONLY structurally legal:
   - 1-Group (per-buffer `last_use` immediate prefetch + Knapsack asymmetric depths + Sub-K + Async WGMMA)
   - 2/3-Group WS (`consumer`, `producer_unified`, `producer_split`, Knapsack asymmetric depths, Sub-K, Async WGMMA)
   - Hopper 2-Consumer Split-M & Ping-Pong WS (`num_consumer_groups=2`, decoupled & TC/SFU token-staggered).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

from laypipe.core.ir import (
    ArchSpec,
    Graph,
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    LoopInfo,
    PipelinePlan,
)


# ---------------------------------------------------------------------------
# 1. Flat Heterogeneous Execution-Unit Scheduling View (zero compilation)
# ---------------------------------------------------------------------------

_SFU_OP_TOKENS = ("exp", "log", "sqrt", "rsqrt", "tanh", "div", "silu", "sigmoid", "gelu", "softmax")


@dataclass(frozen=True)
class SchedOp:
    op_id: int
    kind: str                 # "copy" | "gemm" | "elem" | "reduce" | "store"
    loop_id: int | None
    phase: str                # "prologue" | "in_loop" | "epilogue"
    async_done: bool
    exec_unit: str = "ALU"    # "TMA" | "TC" | "SFU" | "ALU" | "SMEM"
    work_cycles: float = 0.0


@dataclass(frozen=True)
class SchedBuf:
    buf_id: int
    edge_id: int
    name: str
    scope: str                # "shared" | "reg"
    tile_bytes: int
    extra_smem_bytes: int
    loop_id: int | None
    phase: str
    can_async_copy: bool
    early_release: bool
    is_load_buf: bool
    last_use_op: int
    has_aux_smem_buf: bool = False


@dataclass(frozen=True)
class SchedDep:
    prod_op: int
    cons_op: int
    buf_id: int
    iter_dist: int = 0        # 0 = intra-iteration, 1 = loop-carried back-edge


@dataclass(frozen=True)
class SchedGraph:
    ops: dict[int, SchedOp]
    bufs: dict[int, SchedBuf]
    deps: tuple[SchedDep, ...]
    loops: dict[int, LoopInfo]
    has_inloop_g2r: bool
    has_inloop_async_shared: bool
    tc_cycles: float = 0.0
    sfu_cycles: float = 0.0
    alu_cycles: float = 0.0
    mem_cycles: float = 0.0
    has_heavy_sfu: bool = False
    sub_k_candidates: tuple[int, ...] = ()
    can_async_wgmma_overlap: bool = False
    can_cross_iter_compute_overlap: bool = False
    has_causal_mask: bool = False
    can_split_m_2cons: bool = False
    m_tile_max: int = 0
    producer_transpose_edges: tuple[int, ...] = ()


def _node_is_sfu(node: Any) -> bool:
    """Detect whether an `elem`/`reduce` node invokes GPU Special Function Unit (SFU) / cross-lane ops."""
    if node.kind == "reduce":
        return True
    if node.kind != "elem":
        return False
    op_str = str(node.attrs.get("op", "")).lower()
    if any(tok in op_str for tok in _SFU_OP_TOKENS):
        return True
    fused = node.attrs.get("fused_ops")
    if fused:
        for step in fused:
            s_op = str(step.get("op", "")).lower()
            if any(tok in s_op for tok in _SFU_OP_TOKENS):
                return True
    return any(tok in node.name.lower() for tok in _SFU_OP_TOKENS)


def _estimate_op_cycles(node: Any, graph: Graph, exec_unit: str, arch: ArchSpec, tile_bytes: int = 0) -> float:
    """First-principles SM cycle estimate per tile operation (no tuned magic constants)."""
    numel = 1
    for d in node.shape:
        numel *= max(1, int(d))
    if exec_unit == "TC":
        # 2 * M * N * K FLOPs / SM tensor-core throughput per cycle
        m_dim = int(node.shape[0]) if len(node.shape) >= 1 else 64
        n_dim = int(node.shape[1]) if len(node.shape) >= 2 else 64
        k_dim = 64
        op_bits = 16
        for ie in graph.in_edges(node.id):
            if ie.dst_port == "lhs" and len(ie.shape) == 2:
                k_dim = int(ie.shape[0]) if ie.view_perm == (1, 0) else int(ie.shape[1])
                op_bits = int(ie.elem_bits)
                break
        base_tc = 1024.0 if arch.mma_isa == "wgmma" else 512.0
        tc_rate = base_tc * (2.0 if op_bits <= 8 else 1.0)
        return (2.0 * m_dim * n_dim * k_dim) / tc_rate
    if exec_unit == "SFU":
        # 16 SFU ops/cycle/SM (4 sub-partitions x 4 SFU)
        return float(numel) / 16.0
    if exec_unit == "ALU":
        # 128 FP32/INT32 ALU ops/cycle/SM
        return float(numel) / 128.0
    if exec_unit == "TMA":
        # ~64 B/cycle per SM steady-state HBM bandwidth share
        return float(max(64, tile_bytes)) / 64.0
    return float(numel) / 128.0


def _detect_sub_k_candidates(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec,
) -> tuple[int, ...]:
    """Detect legal Sub-K micro-pipelining factors `k_sub in {2, 4}` for pre-GEMM ALU/dequant chains.

    A GEMM operand chain is Sub-K sliceable iff:
    1. It is an in-loop pure `elem`/`cast`/`broadcast` DAG (ZERO `reduce` or upstream `gemm`!)
       transforming an in-loop `shared` Load buffer into a register `lhs`/`rhs` operand of a GEMM;
    2. Contraction width `BK` is a power of 2 divisible by `k_sub` with `BK // k_sub >= k_atom`
       (16 for 16-bit MMA, 32 for 8-bit MMA), and `>= 16` (GF(2) 128-bit strip alignment).
    """
    if layout_plan.native_equivalent:
        return ()

    dual_ops = {
        int(rw["op_id"]) for rw in layout_plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }
    in_by_dst: dict[int, list[Any]] = {}
    for e in graph.edges.values():
        if not e.is_loop_carried:
            in_by_dst.setdefault(e.dst_op, []).append(e)

    eligible_bks: list[tuple[int, int]] = []  # (BK, k_atom)
    for n in graph.nodes.values():
        if n.kind not in ("wgmma", "mma") or n.loop_id is None:
            continue
        is_dual = n.id in dual_ops
        lhs_e = next((e for e in in_by_dst.get(n.id, []) if e.dst_port == "lhs"), None)
        rhs_e = next((e for e in in_by_dst.get(n.id, []) if e.dst_port == "rhs"), None)
        if lhs_e is None or rhs_e is None:
            continue
        # On Hopper WGMMA, only the RS register A operand (`rhs` if dual else `lhs`) is in-register ALU;
        # on Ampere mma.sync, either `lhs` or `rhs` can hold a pre-GEMM register chain.
        cand_edges = [rhs_e if is_dual else lhs_e] if arch.mma_isa == "wgmma" else [lhs_e, rhs_e]
        k_dim = int(lhs_e.shape[0]) if lhs_e.view_perm == (1, 0) else int(lhs_e.shape[1])
        if k_dim <= 0 or (k_dim & (k_dim - 1)) != 0:
            continue
        op_bits = max(8, int(lhs_e.elem_bits))
        k_atom = (
            16
            if (arch.mma_atom.name == "amd_mfma_cdna2_16x16" and op_bits == 8)
            else max(16, 256 // op_bits)
        )

        for oe in cand_edges:
            src_n = graph.nodes[oe.src_op]
            if src_n.loop_id != n.loop_id or src_n.kind not in ("elem", "cast"):
                continue
            # Ensure the entire pre-GEMM chain is pure elementwise/cast/broadcast from in-loop shared loads
            # (NO upstream GEMM or reduce!).
            stack = [src_n.id]
            visited: set[int] = set()
            has_inloop_shared_load = False
            chain_ok = True
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                un = graph.nodes[u]
                if un.kind in ("wgmma", "mma", "reduce", "phi", "store"):
                    chain_ok = False
                    break
                if un.kind == "load":
                    if un.loop_id == n.loop_id:
                        # Check edge into chain is shared
                        has_inloop_shared_load = True
                    continue
                for ie in in_by_dst.get(u, []):
                    c = layout_plan.contracts.get(ie.id)
                    sn = graph.nodes[ie.src_op]
                    if sn.kind == "load" and sn.loop_id == n.loop_id:
                        if len(sn.shape) >= 2:
                            if c is not None and c.scope != "shared":
                                chain_ok = False
                                break
                            has_inloop_shared_load = True
                    elif sn.loop_id == n.loop_id:
                        stack.append(sn.id)
                if not chain_ok:
                    break
            if chain_ok and has_inloop_shared_load:
                # Also verify the partner operand comes directly from an in-loop/prologue shared load
                partner_e = lhs_e if oe is rhs_e else rhs_e
                if graph.nodes[partner_e.src_op].kind == "load":
                    eligible_bks.append((k_dim, k_atom))
                    break

    if not eligible_bks:
        return ()

    min_bk = min(bk for bk, _ in eligible_bks)
    max_atom = max(ka for _, ka in eligible_bks)
    cands: list[int] = []
    if min_bk % 2 == 0 and (min_bk // 2) >= max_atom:
        cands.append(2)
    # 4-way Sub-K is worthwhile only on wide K tiles (BK >= 128) where sub_k >= 32 avoids WGMMA issue fragmentation
    if min_bk >= 128 and min_bk % 4 == 0 and (min_bk // 4) >= max(32, max_atom):
        cands.append(4)
    return tuple(cands)


def _detect_async_wgmma_overlap(
    graph: Graph,
    arch: ArchSpec,
) -> bool:
    """Detect whether Hopper multi-GEMM async WGMMA (`T.wgmma_gemm` + deferred `wait_wgmma`) can hide ALU/TC latency.

    True when `arch.mma_isa == "wgmma"` and the loop contains >= 2 independent GEMMs (e.g., SwiGLU `Cg` and `Cu`,
    Dual-Out GEMM, MLA `Q@K + Qpe@Kpe`) where a downstream op (dequant or second GEMM) does not RAW-depend on the
    first GEMM's output. (Single-GEMM Sub-K overlap is already enabled via `k_sub_stages > 1`.)
    """
    if arch.mma_isa != "wgmma":
        return False
    inloop_gemms = [n for n in graph.nodes.values() if n.kind in ("wgmma", "mma") and n.loop_id is not None]
    if len(inloop_gemms) < 2:
        return False
    # Check if there exists a pair of in-loop GEMMs (g1, g2) with NO direct intra-iter RAW path g1 -> g2
    adj: dict[int, list[int]] = {}
    for e in graph.edges.values():
        if not e.is_loop_carried:
            adj.setdefault(e.src_op, []).append(e.dst_op)

    def _reachable(src: int, dst: int) -> bool:
        seen: set[int] = set()
        st = [src]
        while st:
            u = st.pop()
            if u == dst:
                return True
            if u in seen:
                continue
            seen.add(u)
            st.extend(adj.get(u, ()))
        return False

    for i, g1 in enumerate(inloop_gemms):
        for g2 in inloop_gemms[i + 1:]:
            if not _reachable(g1.id, g2.id) and not _reachable(g2.id, g1.id):
                return True
    return False


def _detect_cross_iter_compute_overlap(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec,
    *,
    has_heavy_sfu: bool = False,
) -> bool:
    """Detect chained 2-stage WGMMA + SFU loops (`GEMM1 -> SFU/Reduce -> GEMM2`) eligible for
    cross-iteration compute modulo scheduling (`GEMM1[k+1] || SFU[k] || GEMM2[k]` + `wait_wgmma(1)`).

    100% DSL-agnostic across all frontends:
    - Requires Hopper+ WGMMA WS + heavy intervening SFU/Reduce (`has_heavy_sfu`)
    - Exactly one Stage-1 non-loop-carried SS-WGMMA (`GEMM1`, e.g. `Q @ K^T`) reading prologue/in-loop
      async shared loads with NO loop-carried phi inputs and NO Consumer `mech3` scratch bridge on `GEMM1`
    - Exactly one Stage-2 loop-carried WGMMA (`GEMM2`, e.g. `P @ V`) RAW-dependent on `GEMM1` through
      intervening SFU/Reduce, reading a disjoint in-loop async shared load set (`K_loads & V_loads == ∅`).
    """
    if arch.mma_isa != "wgmma" or not arch.supports_ws or not has_heavy_sfu:
        return False
    dual_ops = {
        int(rw["op_id"]) for rw in layout_plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }
    if dual_ops:
        return False

    inloop_gemms = [n for n in graph.nodes.values() if n.kind in ("wgmma", "mma") and n.loop_id is not None]
    if len(inloop_gemms) != 2:
        return False

    # Build intra-iteration adjacency and reverse adjacency
    adj: dict[int, list[int]] = {}
    radj: dict[int, list[int]] = {}
    for e in graph.edges.values():
        if not e.is_loop_carried:
            adj.setdefault(e.src_op, []).append(e.dst_op)
            radj.setdefault(e.dst_op, []).append(e.src_op)

    def _reachable(src: int, dst: int) -> bool:
        seen: set[int] = set()
        st = [src]
        while st:
            u = st.pop()
            if u == dst:
                return True
            if u in seen:
                continue
            seen.add(u)
            st.extend(adj.get(u, ()))
        return False

    g_a, g_b = inloop_gemms[0], inloop_gemms[1]
    if _reachable(g_a.id, g_b.id) and not _reachable(g_b.id, g_a.id):
        g1, g2 = g_a, g_b
    elif _reachable(g_b.id, g_a.id) and not _reachable(g_a.id, g_b.id):
        g1, g2 = g_b, g_a
    else:
        return False

    # Stage 1 (`g1`) must be non-loop-carried SS-WGMMA reading ONLY prologue or direct async shared loads
    if any(oe.is_loop_carried for oe in graph.out_edges(g1.id)):
        return False
    g1_inloop_loads: set[int] = set()
    for ie in graph.in_edges(g1.id):
        if ie.dst_port == "acc":
            return False
        src_n = graph.nodes[ie.src_op]
        c = layout_plan.contracts.get(ie.id)
        if src_n.kind != "load" or c is None or c.scope != "shared" or "mech3" in c.call_action:
            return False
        if src_n.loop_id is not None:
            if not c.can_async_copy:
                return False
            g1_inloop_loads.add(src_n.id)
    if not g1_inloop_loads:
        return False

    # Stage 2 (`g2`) must feed a loop-carried accumulator phi (directly or via scaled-add elem)
    # and read an in-loop shared/prep RHS disjoint from g1
    g2_feeds_phi = False
    st_g2 = [g2.id]
    seen_g2: set[int] = set()
    while st_g2:
        u = st_g2.pop()
        if u in seen_g2:
            continue
        seen_g2.add(u)
        for oe in graph.out_edges(u):
            if oe.is_loop_carried:
                g2_feeds_phi = True
                break
            if graph.nodes[oe.dst_op].loop_id == g2.loop_id and graph.nodes[oe.dst_op].kind == "elem":
                st_g2.append(oe.dst_op)
        if g2_feeds_phi:
            break
    if not g2_feeds_phi:
        return False
    rhs2 = next((ie for ie in graph.in_edges(g2.id) if ie.dst_port == "rhs"), None)
    if rhs2 is None:
        return False
    c2 = layout_plan.contracts.get(rhs2.id)
    if c2 is None or c2.scope != "shared":
        return False
    # Trace in-loop load ancestor(s) of `g2`'s RHS
    g2_inloop_loads: set[int] = set()
    st = [rhs2.src_op]
    seen_r: set[int] = set()
    while st:
        u = st.pop()
        if u in seen_r:
            continue
        seen_r.add(u)
        un = graph.nodes[u]
        if un.kind == "load" and un.loop_id is not None:
            g2_inloop_loads.add(u)
            continue
        if un.loop_id is not None:
            for ie in graph.in_edges(u):
                if not ie.is_loop_carried:
                    st.append(ie.src_op)
    if not g2_inloop_loads or (g1_inloop_loads & g2_inloop_loads):
        return False
    return True


def _is_m_indep_rhs_transpose_edge(
    graph: Graph,
    layout_plan: LayoutPlan,
    eid: int,
    c: Any,
) -> bool:
    """Return True iff edge `eid` is an in-loop M-independent GEMM-RHS SMEM transpose bridge.

    Covers BOTH:
    - Implicit load-bridge transpose (`mech3_smem_transpose_new_buf` on `load -> wgmma.rhs`)
    - Explicit SMEM->SMEM transpose op (`load(shared) -> elem(transpose) -> wgmma.rhs` with `mech3_smem_new_buf`)
    100% DSL-agnostic across all frontends.
    """
    if c.loop_depth <= 0 or c.scope != "shared":
        return False
    if c.call_action == "mech3_smem_transpose_new_buf" and c.is_m_independent_bridge and c.can_async_copy:
        e = graph.edges.get(eid)
        return e is not None and graph.nodes[e.src_op].kind == "load"
    if c.call_action == "mech3_smem_new_buf" and eid in graph.edges:
        e = graph.edges[eid]
        src_n = graph.nodes[e.src_op]
        dst_n = graph.nodes[e.dst_op]
        if (
            dst_n.kind in ("wgmma", "mma")
            and e.dst_port == "rhs"
            and src_n.kind == "elem"
            and src_n.loop_id is not None
        ):
            in_es = graph.in_edges(src_n.id)
            if len(in_es) == 1 and graph.nodes[in_es[0].src_op].kind == "load":
                in_e = in_es[0]
                in_c = layout_plan.contracts.get(in_e.id)
                if (
                    in_c is not None
                    and in_c.scope == "shared"
                    and in_c.can_async_copy
                    and in_e.view_perm == (1, 0)
                    and in_e.dtype == e.dtype
                    and in_e.elem_bits == e.elem_bits
                ):
                    return True
    return False


def _detect_split_m_2cons_legality(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec,
    *,
    has_heavy_sfu: bool = False,
) -> tuple[bool, int]:
    """Check whether in-loop GEMMs have an M-tile >= 128 cleanly splittable across 2 Consumer WGs (`2 x 64`).

    Guards (100% DSL-agnostic):
    - `arch.supports_ws`
    - Requires heavy SFU/reduction inside the loop (`has_heavy_sfu`), where decoupling WG0/WG1 overlaps TC with SFU
    - Every in-loop GEMM has effective M-dim >= 128 and divisible by 128 (so each Consumer WG gets >= 64 rows!)
    - Zero cross-row (`axis == 0`) reductions inside the loop or epilogue (ensuring `[0:M/2]` and `[M/2:M]` are 100% independent!).
    """
    if not arch.supports_ws:
        return False, 0
    if not has_heavy_sfu:
        return False, 0
    dual_ops = {
        int(rw["op_id"]) for rw in layout_plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }
    if dual_ops:
        return False, 0
    # In-loop scratch SMEM bridges (`mech3`) are only compatible with 2-Consumer Split-M WS when
    # they are M-independent GEMM-RHS transposes offloadable to Producer WG0 (`producer_transpose`).
    for eid, c in layout_plan.contracts.items():
        if c.loop_depth > 0 and "mech3" in c.call_action:
            if not _is_m_indep_rhs_transpose_edge(graph, layout_plan, eid, c):
                return False, 0
    inloop_gemms = [n for n in graph.nodes.values() if n.kind in ("wgmma", "mma") and n.loop_id is not None]
    if not inloop_gemms:
        return False, 0
    # Dual bilinear rewrite swaps M/N and transposes epilogue; require consistent effective M across all GEMMs
    eff_ms: list[int] = []
    for g in inloop_gemms:
        if len(g.shape) < 2:
            return False, 0
        bm, bn = int(g.shape[0]), int(g.shape[1])
        m_eff = bn if g.id in dual_ops else bm
        eff_ms.append(m_eff)
    max_m = max(eff_ms)
    if min(eff_ms) < 128 or any(m % 128 != 0 for m in eff_ms):
        return False, max_m
    if len(set(eff_ms)) != 1:
        return False, max_m
    # Check no axis-0 reduction (which would require cross-WG reduction across M!)
    for n in graph.nodes.values():
        if n.kind == "reduce":
            ax = int(n.attrs.get("axis", 1))
            if ax == 0:
                return False, max_m
    return True, max_m


def materialize_sched_graph(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec = H100_SPEC,
) -> SchedGraph:
    """Project `Graph` + `LayoutPlan.contracts` into a flat heterogeneous `SchedGraph` in pure Python memory."""
    ops: dict[int, SchedOp] = {}
    bufs: dict[int, SchedBuf] = {}
    deps: list[SchedDep] = []

    has_inloop_g2r = False
    has_inloop_async_shared = False

    # Pre-scan edge contracts per producer load node to determine async capability & tile bytes
    load_async: dict[int, bool] = {}
    load_bytes: dict[int, int] = {}
    for eid, e in graph.edges.items():
        c = layout_plan.contracts.get(eid)
        if c is None:
            continue
        src_n = graph.nodes[e.src_op]
        if src_n.kind == "load":
            is_async = (c.scope == "shared" and c.can_async_copy)
            load_async[src_n.id] = load_async.get(src_n.id, False) or is_async
            load_bytes[src_n.id] = max(load_bytes.get(src_n.id, 0), c.tile_bytes)
            if src_n.loop_id is not None:
                if c.scope == "reg" and len(src_n.shape) >= 2:
                    has_inloop_g2r = True
                elif is_async:
                    has_inloop_async_shared = True

    tc_cyc = 0.0
    sfu_cyc = 0.0
    alu_cyc = 0.0
    mem_cyc = 0.0
    has_inloop_reduce = False

    for nid, n in graph.nodes.items():
        if n.kind == "load":
            is_async = load_async.get(nid, False)
            unit = "TMA" if is_async else "SMEM"
            cyc = _estimate_op_cycles(n, graph, unit, arch, tile_bytes=load_bytes.get(nid, 0))
            ops[nid] = SchedOp(nid, "copy", n.loop_id, n.phase, is_async, exec_unit=unit, work_cycles=cyc)
            if n.loop_id is not None:
                mem_cyc += cyc
        elif n.kind in ("wgmma", "mma"):
            cyc = _estimate_op_cycles(n, graph, "TC", arch)
            ops[nid] = SchedOp(nid, "gemm", n.loop_id, n.phase, False, exec_unit="TC", work_cycles=cyc)
            if n.loop_id is not None:
                tc_cyc += cyc
        elif n.kind == "store":
            cyc = _estimate_op_cycles(n, graph, "SMEM", arch)
            ops[nid] = SchedOp(nid, "store", n.loop_id, n.phase, False, exec_unit="SMEM", work_cycles=cyc)
        elif n.kind == "reduce":
            cyc = _estimate_op_cycles(n, graph, "SFU", arch)
            ops[nid] = SchedOp(nid, "reduce", n.loop_id, n.phase, False, exec_unit="SFU", work_cycles=cyc)
            if n.loop_id is not None:
                sfu_cyc += cyc
                has_inloop_reduce = True
        else:
            is_sfu = _node_is_sfu(n)
            unit = "SFU" if is_sfu else "ALU"
            cyc = _estimate_op_cycles(n, graph, unit, arch)
            ops[nid] = SchedOp(nid, "elem", n.loop_id, n.phase, False, exec_unit=unit, work_cycles=cyc)
            if n.loop_id is not None:
                if is_sfu:
                    sfu_cyc += cyc
                else:
                    alu_cyc += cyc

    next_bid = 0
    for eid, e in sorted(graph.edges.items()):
        c = layout_plan.contracts.get(eid)
        if c is None:
            continue
        src_n = graph.nodes[e.src_op]
        bid = next_bid
        next_bid += 1
        bufs[bid] = SchedBuf(
            buf_id=bid,
            edge_id=eid,
            name=e.buffer_name or f"buf_e{eid}",
            scope=c.scope,
            tile_bytes=c.tile_bytes,
            extra_smem_bytes=c.extra_smem_bytes,
            loop_id=c.loop_id,
            phase=c.phase,
            can_async_copy=c.can_async_copy,
            early_release=c.early_release,
            is_load_buf=(src_n.kind == "load"),
            last_use_op=c.last_use_op if c.last_use_op >= 0 else e.dst_op,
            has_aux_smem_buf=(
                src_n.kind == "load"
                and c.scope == "shared"
                and c.call_action == "mech3_smem_transpose_new_buf"
            ),
        )
        deps.append(SchedDep(e.src_op, e.dst_op, bid, 1 if e.is_loop_carried else 0))

    has_heavy_sfu = (sfu_cyc > 0.0 and (has_inloop_reduce or sfu_cyc >= 0.15 * max(1.0, tc_cyc)))
    has_causal_mask = any(
        n.kind == "elem" and n.loop_id is not None and n.attrs.get("causal_mask") is not None
        for n in graph.nodes.values()
    )
    sub_k_cands = _detect_sub_k_candidates(graph, layout_plan, arch)
    can_async_ov = _detect_async_wgmma_overlap(graph, arch)
    can_cross_iter = _detect_cross_iter_compute_overlap(graph, layout_plan, arch, has_heavy_sfu=has_heavy_sfu)
    can_2cons, m_max = _detect_split_m_2cons_legality(graph, layout_plan, arch, has_heavy_sfu=has_heavy_sfu)

    # Detect in-loop M-independent GEMM-RHS SMEM transpose edges offloadable to Producer WG0 on Hopper+
    pt_edges: list[int] = []
    if arch.supports_ws:
        for eid, c in sorted(layout_plan.contracts.items()):
            if _is_m_indep_rhs_transpose_edge(graph, layout_plan, eid, c):
                pt_edges.append(eid)

    return SchedGraph(
        ops=ops,
        bufs=bufs,
        deps=tuple(deps),
        loops=dict(graph.loops),
        has_inloop_g2r=has_inloop_g2r,
        has_inloop_async_shared=has_inloop_async_shared,
        tc_cycles=tc_cyc,
        sfu_cycles=sfu_cyc,
        alu_cycles=alu_cyc,
        mem_cycles=mem_cyc,
        has_heavy_sfu=has_heavy_sfu,
        sub_k_candidates=sub_k_cands,
        can_async_wgmma_overlap=can_async_ov,
        can_cross_iter_compute_overlap=can_cross_iter,
        has_causal_mask=has_causal_mask,
        can_split_m_2cons=can_2cons,
        m_tile_max=m_max,
        producer_transpose_edges=tuple(pt_edges),
    )


# ---------------------------------------------------------------------------
# 2. Exact 3-Phase SMEM Capacity Wall & 4 Physical Hard Gates (0 GPU Cost)
# ---------------------------------------------------------------------------

def _dedup_shared_bufs(sgraph: SchedGraph) -> list[tuple[SchedBuf, bool]]:
    """Deduplicate multi-consumer edges sharing the same physical SMEM buffer name.

    Returns `(buf, is_extra_clone)` so primary load buffers scale by `V_b` while
    secondary `new_buf` clones on the same source buffer are accounted at `V=1` (`extra_smem_bytes`).
    """
    seen: set[str] = set()
    out: list[tuple[SchedBuf, bool]] = []
    for b in sgraph.bufs.values():
        if b.scope != "shared":
            continue
        if b.name in seen:
            if b.extra_smem_bytes > 0:
                out.append((b, True))
            continue
        seen.add(b.name)
        out.append((b, False))
    return out


def estimate_plan_smem_bytes(sgraph: SchedGraph, pipe: PipelinePlan) -> int:
    """Exact 3-phase SMEM capacity accounting:
    S_total = max(S_prologue, sum_{b in loop_shared}(V_b * tile_bytes_b) + S_mbar, S_epilogue).
    Prologue persistent SMEM (e.g., Q_s read inside loop) coexists with steady-state loop buffers;
    `new_buf` clones use V=1; `pipe.versions[edge_id]` governs buffer multiplicity.
    """
    s_pro = 0
    s_loop = 0
    s_epi = 0
    n_mbar = 0
    sync_eids = {int(se["edge_id"]) for se in pipe.sync_edges if "edge_id" in se}
    for b, is_extra_clone in _dedup_shared_bufs(sgraph):
        if b.phase == "prologue" and b.loop_id is None:
            s_pro += b.extra_smem_bytes if is_extra_clone else b.tile_bytes
        elif b.phase == "epilogue" and b.loop_id is None:
            s_epi += b.extra_smem_bytes if is_extra_clone else b.tile_bytes
        elif is_extra_clone:
            s_loop += b.extra_smem_bytes
        elif b.edge_id in pipe.versions:
            v_b = max(1, int(pipe.versions[b.edge_id]))
            s_loop += v_b * b.tile_bytes + (b.tile_bytes if b.has_aux_smem_buf else 0)
            if pipe.warp_specialize and (v_b >= 2 or b.edge_id in sync_eids):
                n_mbar += v_b * 2
            if pipe.warp_specialize and pipe.prep_mode == "producer_transpose" and b.has_aux_smem_buf:
                n_mbar += 2  # Producer-private vraw_full + vraw_empty
        elif b.is_load_buf:
            v_b = max(1, int(pipe.num_stages))
            s_loop += v_b * b.tile_bytes + (b.tile_bytes if b.has_aux_smem_buf else 0)
            if pipe.warp_specialize:
                n_mbar += v_b * 2
            if pipe.warp_specialize and pipe.prep_mode == "producer_transpose" and b.has_aux_smem_buf:
                n_mbar += 2
        else:
            s_loop += b.extra_smem_bytes if b.extra_smem_bytes > 0 else b.tile_bytes
    if pipe.warp_specialize and pipe.ping_pong:
        n_mbar += 2  # tok0, tok1 cross-WG ping-pong token mbarriers
    loop_total = s_pro + s_loop + (n_mbar * 8 if pipe.warp_specialize else 0)
    if pipe.warp_specialize and pipe.num_consumer_groups == 2 and s_epi > s_pro:
        # 2-Consumer WS only aliases epilogue O_smem onto dead prologue Q_smem when O_smem <= Q_smem;
        # otherwise (e.g. FP8 Q -> FP16 O at D=512), O_smem coexists with loop SMEM buffers.
        loop_total += s_epi
    return max(s_pro, loop_total, s_epi)


def _min_pipelined_trip_count(sgraph: SchedGraph) -> int | None:
    trips = [lp.trip_count_est for lp in sgraph.loops.values() if lp.is_pipelined and lp.trip_count_est is not None]
    return min(trips) if trips else None


def check_hard_gates(
    graph: Graph,
    plan: JointPlan,
    arch: ArchSpec = H100_SPEC,
    sgraph: SchedGraph | None = None,
) -> tuple[bool, str]:
    """Enforce 4 deterministic physical legality walls before any compilation (0 GPU cost):
    1. 3-phase SMEM capacity wall (<= arch.smem_cap_bytes)
    2. Async-copy, Warp-Specialization, 2-Consumer Ping-Pong & Sub-K structural legality
    3. Warp alignment & register-file conservation wall (<= arch.reg_file_per_sm)
    4. Same-stage register-edge invariant & loop trip-count bound
    """
    sg = sgraph if sgraph is not None else materialize_sched_graph(graph, plan.layout, arch)
    pipe = plan.pipeline

    # Gate 1: 3-phase SMEM capacity wall
    smem = estimate_plan_smem_bytes(sg, pipe)
    if smem > arch.smem_cap_bytes:
        return False, f"SMEM OOM: {smem}B > {arch.smem_cap_bytes}B"

    # Gate 2: Async-copy, WS, 2-Consumer Ping-Pong, Sub-K & Async WGMMA legality
    if pipe.warp_specialize:
        if not arch.supports_ws:
            return False, f"WS unsupported on {arch.name}"
        if not plan.layout.native_equivalent:
            if sg.has_inloop_g2r:
                return False, "WS illegal with in-loop G2R (scope='reg' load)"
            if sg.loops and not sg.has_inloop_async_shared:
                return False, "WS pointless/illegal without in-loop async shared load"

    if pipe.num_consumer_groups not in (1, 2):
        return False, f"Unsupported num_consumer_groups={pipe.num_consumer_groups}"
    if pipe.prep_mode == "producer_transpose":
        if not (arch.supports_ws and pipe.warp_specialize and bool(sg.producer_transpose_edges)):
            return False, "producer_transpose requires Hopper+ WS and M-independent in-loop mech3 transpose bridge"
    if pipe.num_consumer_groups == 2:
        if not (arch.supports_ws and pipe.warp_specialize):
            return False, "2-Consumer WS requires Hopper+ warp_specialize=True"
        if pipe.num_warps < 8 or (pipe.num_warps % 8 != 0):
            return False, f"2-Consumer WS requires 8-warp aligned consumers, got {pipe.num_warps}"
        if sg.producer_transpose_edges:
            if pipe.prep_mode != "producer_transpose":
                return False, f"2-Consumer WS with in-loop mech3 transpose requires prep_mode='producer_transpose', got {pipe.prep_mode}"
        elif pipe.prep_mode != "consumer":
            return False, f"2-Consumer WS incompatible with prep_mode={pipe.prep_mode}"
    if pipe.ping_pong and not (pipe.warp_specialize and pipe.num_consumer_groups == 2):
        return False, "ping_pong requires warp_specialize=True and num_consumer_groups=2"
    if pipe.k_sub_stages not in (1, 2, 4):
        return False, f"k_sub_stages must be in (1, 2, 4), got {pipe.k_sub_stages}"
    if pipe.async_wgmma_overlap and arch.mma_isa != "wgmma":
        return False, f"async_wgmma_overlap unsupported on {arch.mma_isa}"
    if pipe.cross_iter_compute_overlap:
        if arch.mma_isa != "wgmma" or not (arch.supports_ws and pipe.warp_specialize):
            return False, "cross_iter_compute_overlap requires Hopper+ WGMMA warp_specialize=True"
        if pipe.k_sub_stages != 1 or pipe.ping_pong:
            return False, "cross_iter_compute_overlap requires k_sub_stages=1 and ping_pong=False"
        if pipe.num_stages < 2:
            return False, "cross_iter_compute_overlap requires num_stages >= 2"
        if (not plan.layout.native_equivalent) and (not sg.can_cross_iter_compute_overlap):
            return False, "Graph lacks legal 2-stage GEMM1 -> SFU -> GEMM2 cross-iter modulo pattern"
    if pipe.causal_mask_peel and (not plan.layout.native_equivalent) and (not sg.has_causal_mask):
        return False, "causal_mask_peel requires an in-loop causal_mask op"

    # Gate 3: Warp alignment & register-file conservation
    if pipe.num_warps <= 0:
        return False, "num_warps <= 0"
    if arch.mma_isa == "wgmma" and pipe.num_warps % 4 != 0:
        return False, f"Hopper WGMMA requires 4-warp aligned consumer, got {pipe.num_warps}"
    if pipe.warp_specialize and plan.reg_profile is not None:
        prod_r, cons_r = plan.reg_profile
        # Producer warpgroup = 4 warps, Consumers = pipe.num_warps warps (4w for 1-Cons, 8w for 2-Cons)
        total_regs = (4 * arch.warp_size) * prod_r + (pipe.num_warps * arch.warp_size) * cons_r
        if total_regs > arch.reg_file_per_sm:
            return False, f"Reg file overflow: {total_regs} > {arch.reg_file_per_sm}"

    # Gate 4: Same-stage register-edge invariant & trip-count cap
    if pipe.stages:
        for dep in sg.deps:
            if dep.iter_dist > 0:
                continue
            b = sg.bufs[dep.buf_id]
            if b.scope == "reg" and dep.prod_op in pipe.stages and dep.cons_op in pipe.stages:
                if pipe.stages[dep.prod_op] != pipe.stages[dep.cons_op]:
                    return False, f"Reg edge buf={b.name} split across stages ({pipe.stages[dep.prod_op]} != {pipe.stages[dep.cons_op]})"
    min_trip = _min_pipelined_trip_count(sg)
    max_v = max(pipe.versions.values()) if pipe.versions else pipe.num_stages
    if min_trip is not None and max(pipe.num_stages, max_v) > max(1, min_trip):
        return False, f"num_stages={max(pipe.num_stages, max_v)} exceeds trip_count={min_trip}"

    return True, "ok"


# ---------------------------------------------------------------------------
# 3. Cliff-Constrained Knapsack Asymmetric Depth Solver (Upgrade 4)
# ---------------------------------------------------------------------------

def solve_knapsack_versions(
    bufs: list[SchedBuf],
    early_edges: set[int],
    first_use_ranks: dict[str, int],
    *,
    fixed_smem_bytes: int,
    arch: ArchSpec,
    max_depth: int,
    is_ws: bool,
    extra_fixed_versions: dict[int, int] | None = None,
    include_2cta_cliff: bool = True,
) -> list[dict[int, int]]:
    """Solve Cliff-Constrained Knapsack for Pareto-distinct asymmetric depth vectors `(V_1, ..., V_m)`.

    Given SMEM walls `C in {arch.smem_2cta_cliff_bytes, arch.smem_cap_bytes}` and `2 <= V_i <= max_depth`,
    finds optimal asymmetric buffer-depth assignments maximizing latency-hiding utility
    `sum_i w_i * log2(V_i)` (weighting non-early-release & early-consumed buffers higher) that fit strictly
    under each SMEM wall — discovering solutions like MLA `(V_VT=3, V_K=2, V_Kpe=4)` or SwiGLU
    `(V_X=4, V_Wg=2, V_Wu=2)` that symmetric pipelines OOM on or miss the 2-CTA occupancy cliff!
    """
    if max_depth < 3 or len(bufs) < 2:
        return []

    # Group edges sharing the same physical SMEM buffer name so all edges of a buffer get the same depth
    by_name: dict[str, list[SchedBuf]] = {}
    for b in bufs:
        by_name.setdefault(b.name, []).append(b)
    if len(by_name) < 2:
        return []

    items: list[tuple[str, list[int], int, float, bool]] = []
    for bname, blist in sorted(by_name.items()):
        eids = [b.edge_id for b in blist]
        tbytes = max(b.tile_bytes for b in blist)
        is_early = all(b.edge_id in early_edges for b in blist)
        f_rank = first_use_ranks.get(bname, 10**6)
        # Non-early-release buffers hold SMEM across the full loop (highest stall risk when shallow);
        # earlier first_use buffers sit on the critical start-of-iteration path.
        w_i = (1.0 if is_early else 1.5) * (1.0 + 0.15 / (1.0 + min(f_rank, 16)))
        items.append((bname, eids, tbytes, w_i, is_early))

    mbar_cost = 16 if is_ws else 8
    m = len(items)
    depths_domain = list(range(2, max_depth + 1))

    # Candidate walls: 2-CTA occupancy cliff (when register-file-plausible) AND hard SMEM capacity cap
    walls = [arch.smem_2cta_cliff_bytes, arch.smem_cap_bytes] if include_2cta_cliff else [arch.smem_cap_bytes]
    results: list[dict[int, int]] = []
    seen_vecs: set[tuple[int, ...]] = set()

    def _emit_vec(vec: tuple[int, ...]) -> None:
        if len(set(vec)) < 2 or vec in seen_vecs:
            return
        seen_vecs.add(vec)
        vmap: dict[int, int] = dict(extra_fixed_versions or {})
        for (_, eids, _, _, _), v in zip(items, vec):
            for eid in eids:
                vmap[eid] = v
        results.append(vmap)

    if m <= 6:
        # Exact enumeration over tiny search space (<= 3^6 = 729)
        all_vecs: list[tuple[tuple[int, ...], int, float]] = []
        for vec in itertools.product(depths_domain, repeat=m):
            if len(set(vec)) < 2:
                continue
            smem_used = fixed_smem_bytes + sum(v * (it[2] + mbar_cost) for it, v in zip(items, vec))
            if smem_used > arch.smem_cap_bytes:
                continue
            util = sum(it[3] * math.log2(v) for it, v in zip(items, vec))
            all_vecs.append((vec, smem_used, util))

        for cap in walls:
            # Check max symmetric depth fitting under this wall so we only emit asymmetric vectors that
            # strictly beat the highest fitting symmetric depth in utility (or save SMEM below a wall!)
            max_sym_u = -1.0
            for d_sym in depths_domain:
                sym_smem = fixed_smem_bytes + sum(d_sym * (it[2] + mbar_cost) for it in items)
                if sym_smem <= cap:
                    max_sym_u = sum(it[3] * math.log2(d_sym) for it in items)
            feas = [x for x in all_vecs if x[1] <= cap]
            if not feas:
                continue
            # Best utility vector under `cap` (tie-break by lower SMEM!)
            feas.sort(key=lambda x: (-x[2], x[1], x[0]))
            best_vec, best_smem, best_u = feas[0]
            if best_u > max_sym_u + 1e-6:
                _emit_vec(best_vec)
            # Also capture the early-release-shrunk compact vector under `cap` (e.g. V_early=2, V_non_early=d)
            if any(it[4] for it in items) and any(not it[4] for it in items):
                compact = tuple(2 if it[4] else max_depth for it in items)
                c_smem = fixed_smem_bytes + sum(v * (it[2] + mbar_cost) for it, v in zip(items, compact))
                if c_smem <= cap:
                    _emit_vec(compact)
    else:
        # Greedy value-per-byte ascent for graphs with > 6 distinct in-loop shared buffers
        for cap in walls:
            vec = [2] * m
            smem_used = fixed_smem_bytes + sum(2 * (it[2] + mbar_cost) for it in items)
            if smem_used > cap:
                continue
            while True:
                best_idx = -1
                best_ratio = -1.0
                for idx, it in enumerate(items):
                    if vec[idx] >= max_depth:
                        continue
                    delta_b = it[2] + mbar_cost
                    if smem_used + delta_b > cap:
                        continue
                    delta_u = it[3] * (math.log2(vec[idx] + 1) - math.log2(vec[idx]))
                    ratio = delta_u / max(1, delta_b)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_idx = idx
                if best_idx < 0:
                    break
                vec[best_idx] += 1
                smem_used += items[best_idx][2] + mbar_cost
            _emit_vec(tuple(vec))

    return results


# ---------------------------------------------------------------------------
# 4. Contract-Driven Conditional Pipeline Synthesis (`synthesize_pipelines`)
# ---------------------------------------------------------------------------

def _detect_early_release_bufs(
    graph: Graph,
    sgraph: SchedGraph,
    order_pos: dict[int, int] | None = None,
    candidate_bufs: list[SchedBuf] | None = None,
) -> set[int]:
    """Identify in-loop shared buffers whose last consumer finishes BEFORE the final in-loop op
    (e.g., Marlin `Wq_s` consumed before `dequant` & `gemm`, or MLA `KV` when `new_buf` splits `V`).
    """
    pos_map = order_pos if order_pos is not None else {n.id: idx for idx, n in enumerate(graph.topo_order())}
    inloop_ops = [op.op_id for op in sgraph.ops.values() if op.loop_id is not None and op.op_id in pos_map]
    if len(inloop_ops) < 2:
        return set()
    last_loop_pos = max(pos_map[oid] for oid in inloop_ops)

    buf_list = candidate_bufs if candidate_bufs is not None else [
        b for b in sgraph.bufs.values()
        if b.scope == "shared" and b.is_load_buf and b.loop_id is not None
    ]
    max_cons_pos: dict[str, int] = {}
    buf_by_edge: dict[int, SchedBuf] = {}
    for b in buf_list:
        buf_by_edge[b.edge_id] = b
        pos = pos_map.get(b.last_use_op, last_loop_pos)
        max_cons_pos[b.name] = max(max_cons_pos.get(b.name, -1), pos)

    early_edges: set[int] = set()
    for eid, b in buf_by_edge.items():
        if b.early_release or max_cons_pos.get(b.name, last_loop_pos) < last_loop_pos:
            early_edges.add(eid)
    return early_edges


def _detect_producer_prep_ops(
    graph: Graph,
    sgraph: SchedGraph,
) -> tuple[set[int], list[SchedBuf], list[SchedBuf]]:
    """General Data-Prep Closure: identify in-loop SMEM->SMEM prep ops offloadable into Producer WG0.

    An in-loop `elem`/`cast` op is Producer-offloadable iff:
    1. It is NOT loop-carried (no `iter_dist > 0` dep) and NOT `gemm`/`reduce`/`store`/`phi`/`broadcast`;
    2. It has >= 1 in-loop input from Producer (`async load` or prior prep op), EVERY in-loop input is in
       Producer with `scope == "shared"`, and EVERY prologue input is in `shared` (never Consumer `reg` frag!);
    3. ALL outgoing in-loop edges write to `scope == "shared"` consumed downstream;
    4. All raw Load buffers feeding it are exclusively consumed by prep ops (guarantees 0 TMA race in both
       4-warp unified Producer and 3-Role Split-WG0!).

    Returns `(prep_op_ids, prep_raw_load_bufs, prep_out_bufs)`.
    """
    loop_carried_ops: set[int] = set()
    in_deps: dict[int, list[SchedDep]] = {}
    out_deps: dict[int, list[SchedDep]] = {}
    for d in sgraph.deps:
        if d.iter_dist > 0:
            loop_carried_ops.add(d.prod_op)
            loop_carried_ops.add(d.cons_op)
            continue
        in_deps.setdefault(d.cons_op, []).append(d)
        out_deps.setdefault(d.prod_op, []).append(d)

    async_loads = {
        op.op_id for op in sgraph.ops.values()
        if op.kind == "copy" and op.async_done and op.loop_id is not None
    }
    if not async_loads:
        return set(), [], []

    prod_closure = set(async_loads)
    cand_prep: set[int] = set()
    for n in graph.topo_order():
        if n.id not in sgraph.ops or n.loop_id is None:
            continue
        if n.kind not in ("elem", "cast") or n.id in loop_carried_ops:
            continue
        ideps = in_deps.get(n.id, [])
        odeps = [d for d in out_deps.get(n.id, []) if sgraph.ops[d.cons_op].loop_id is not None]
        if not ideps or not odeps:
            continue
        has_inloop_prod_in = False
        inputs_ok = True
        for d in ideps:
            b = sgraph.bufs[d.buf_id]
            prod_op = sgraph.ops[d.prod_op]
            if b.scope != "shared":
                inputs_ok = False
                break
            if prod_op.loop_id is not None:
                if d.prod_op not in prod_closure:
                    inputs_ok = False
                    break
                has_inloop_prod_in = True
        if not (inputs_ok and has_inloop_prod_in):
            continue
        if not all(sgraph.bufs[d.buf_id].scope == "shared" for d in odeps):
            continue
        cand_prep.add(n.id)
        prod_closure.add(n.id)

    if not cand_prep:
        return set(), [], []

    buf_consumers: dict[str, set[int]] = {}
    for d in sgraph.deps:
        if d.iter_dist == 0 and sgraph.ops[d.cons_op].loop_id is not None:
            buf_consumers.setdefault(sgraph.bufs[d.buf_id].name, set()).add(d.cons_op)

    changed = True
    while changed:
        changed = False
        for pid in list(cand_prep):
            for d in in_deps.get(pid, []):
                b = sgraph.bufs[d.buf_id]
                if b.is_load_buf and b.loop_id is not None:
                    non_prep_cons = buf_consumers.get(b.name, set()) - cand_prep
                    if non_prep_cons:
                        cand_prep.remove(pid)
                        changed = True
                        break
                elif sgraph.ops[d.prod_op].loop_id is not None and d.prod_op not in async_loads and d.prod_op not in cand_prep:
                    cand_prep.remove(pid)
                    changed = True
                    break

    if not cand_prep:
        return set(), [], []

    raw_load_bufs: list[SchedBuf] = []
    seen_raw: set[int] = set()
    out_bufs: list[SchedBuf] = []
    seen_out: set[int] = set()
    for pid in sorted(cand_prep):
        for d in in_deps.get(pid, []):
            b = sgraph.bufs[d.buf_id]
            if b.is_load_buf and b.loop_id is not None and b.edge_id not in seen_raw:
                seen_raw.add(b.edge_id)
                raw_load_bufs.append(b)
        for d in out_deps.get(pid, []):
            if d.cons_op not in cand_prep and sgraph.ops[d.cons_op].loop_id is not None:
                b = sgraph.bufs[d.buf_id]
                if b.edge_id not in seen_out:
                    seen_out.add(b.edge_id)
                    out_bufs.append(b)
    return cand_prep, raw_load_bufs, out_bufs


def schedule_inloop_ops(
    graph: Graph,
    sgraph: SchedGraph,
    op_ids: set[int],
    *,
    is_ws_consumer: bool,
    early_release_ops: set[int] = frozenset(),
) -> list[int]:
    """Dependency-safe priority list scheduling over `op_ids` (preserves ALL intra-iteration edges!).

    Hardware async-first priority (higher issues earlier, tie-break by original topo order):
    - 1-Group:     async TMA copy (3) > WGMMA/TC (2) > Early-Release consumer (1) > ALU/Store (0)
    - WS Consumer: WGMMA/TC (3) > Early-Release consumer (2) > ALU/Reduce (1) > Sync Copy/Store (0)
    """
    topo_pos = {n.id: i for i, n in enumerate(graph.topo_order())}
    indeg: dict[int, int] = {oid: 0 for oid in op_ids}
    adj: dict[int, list[int]] = {oid: [] for oid in op_ids}
    for d in sgraph.deps:
        if d.iter_dist == 0 and d.prod_op in op_ids and d.cons_op in op_ids and d.prod_op != d.cons_op:
            adj[d.prod_op].append(d.cons_op)
            indeg[d.cons_op] += 1

    def _prio(oid: int) -> tuple[int, int]:
        op = sgraph.ops[oid]
        if not is_ws_consumer:
            if op.kind == "copy" and op.async_done:
                p = 3
            elif op.kind == "gemm":
                p = 2
            elif oid in early_release_ops:
                p = 1
            else:
                p = 0
        else:
            if op.kind == "gemm":
                p = 3
            elif oid in early_release_ops:
                p = 2
            elif op.kind in ("elem", "reduce"):
                p = 1
            else:
                p = 0
        return (p, -topo_pos.get(oid, oid))

    ready = [oid for oid, deg in indeg.items() if deg == 0]
    order: list[int] = []
    while ready:
        ready.sort(key=_prio, reverse=True)
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if len(order) < len(op_ids):
        rem = sorted((oid for oid in op_ids if oid not in set(order)), key=lambda x: topo_pos.get(x, x))
        order.extend(rem)
    return order


def _first_use_ranks(sgraph: SchedGraph, cons_order: list[int]) -> dict[str, int]:
    """Compute earliest Consumer execution rank reading each shared buffer name."""
    cons_pos = {oid: idx for idx, oid in enumerate(cons_order)}
    ranks: dict[str, int] = {}
    for d in sgraph.deps:
        if d.iter_dist == 0 and d.cons_op in cons_pos:
            bn = sgraph.bufs[d.buf_id].name
            r = cons_pos[d.cons_op]
            if bn not in ranks or r < ranks[bn]:
                ranks[bn] = r
    return ranks


def _fixed_smem_overhead(sgraph: SchedGraph, variable_eids: set[int]) -> int:
    """Compute persistent prologue + single-buffered scratch SMEM outside `variable_eids`."""
    fixed = 0
    for b, is_extra_clone in _dedup_shared_bufs(sgraph):
        if b.phase == "prologue" and b.loop_id is None:
            fixed += b.extra_smem_bytes if is_extra_clone else b.tile_bytes
        elif b.phase == "epilogue" and b.loop_id is None:
            continue
        elif is_extra_clone:
            fixed += b.extra_smem_bytes
        elif b.edge_id not in variable_eids and (not b.is_load_buf):
            fixed += b.extra_smem_bytes if b.extra_smem_bytes > 0 else b.tile_bytes
    return fixed


def synthesize_pipelines(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec = H100_SPEC,
    *,
    max_stages: int = 4,
    num_warps: int = 4,
    include_ws_schedules: bool = True,
) -> list[PipelinePlan]:
    """Conditionally synthesize ONLY structurally legal fine-grained `PipelinePlan`s for `layout_plan`.

    Key capabilities beyond upstream TileLang & Triton native pipeline passes:
    1. 1-Group with per-buffer `last_use` immediate prefetch, Cliff-Constrained Knapsack asymmetric depths,
       Sub-K micro-pipelining (`k_sub_stages in {2, 4}`), and Hopper Async WGMMA overlap (`async_wgmma_overlap`).
    2. 2/3-Group Warp Specialization (`consumer`, `producer_unified`, `producer_split`) with Knapsack
       asymmetric buffer depths, Early_Release, Sub-K micro-pipelining, and Async WGMMA overlap.
    3. Hopper 2-Consumer Split-M & Ping-Pong WS (`num_consumer_groups=2`, `ping_pong in {False, True}`)
       for `num_warps >= 8` & `BM >= 128` workloads (decoupling WG0 & WG1 to overlap TC with SFU!).
    """
    sg = materialize_sched_graph(graph, layout_plan, arch)
    has_pipelined_loop = any(lp.is_pipelined for lp in sg.loops.values())
    min_trip = _min_pipelined_trip_count(sg)
    eff_max_stages = min(max_stages, max(1, min_trip)) if min_trip is not None else max_stages

    if not has_pipelined_loop:
        return [PipelinePlan(num_stages=1, num_warps=num_warps, warp_specialize=False)]

    inloop_shared_loads = [
        b for b in sg.bufs.values()
        if b.scope == "shared" and b.is_load_buf and b.loop_id is not None
    ]
    inloop_op_ids = {op.op_id for op in sg.ops.values() if op.loop_id is not None}
    early_edges = _detect_early_release_bufs(graph, sg)
    early_last_ops = {sg.bufs[b.buf_id].last_use_op for b in inloop_shared_loads if b.edge_id in early_edges}

    plans: list[PipelinePlan] = []
    seen_sigs: set[tuple] = set()

    def _add_if_legal(pipe: PipelinePlan) -> None:
        if sg.has_causal_mask and (not pipe.causal_mask_peel):
            from dataclasses import replace as _dc_replace
            pipe = _dc_replace(pipe, causal_mask_peel=True)
        sig = (
            pipe.warp_specialize,
            pipe.prep_mode,
            pipe.num_consumer_groups,
            pipe.ping_pong,
            pipe.k_sub_stages,
            pipe.async_wgmma_overlap,
            pipe.cross_iter_compute_overlap,
            pipe.causal_mask_peel,
            pipe.per_buf_last_use_prefetch,
            pipe.num_warps,
            pipe.num_stages,
            tuple(sorted(pipe.versions.items())),
            len(pipe.sync_edges),
        )
        if sig in seen_sigs:
            return
        jp = JointPlan(tile={}, layout=layout_plan, pipeline=pipe)
        ok, _ = check_hard_gates(graph, jp, arch, sgraph=sg)
        if ok:
            seen_sigs.add(sig)
            plans.append(pipe)

    # --- 1. 1-Group (No-WS) Software Pipelines ---
    if not sg.has_inloop_async_shared:
        stage_cands = [1]
    elif arch.mma_isa == "mfma":
        # AMD CDNA2/CDNA3 has 64KB LDS (32KB 2-WG/CU cliff): include s=1 alongside s>=2 so tight tiles
        # can retain 2 WG/CU occupancy without LDS OOM.
        stage_cands = list(range(1, eff_max_stages + 1))
    else:
        stage_cands = list(range(2, eff_max_stages + 1))
    ordered_1g = schedule_inloop_ops(
        graph, sg, inloop_op_ids, is_ws_consumer=False, early_release_ops=early_last_ops
    )
    ranks_1g = _first_use_ranks(sg, ordered_1g)
    has_early_1g = bool(early_edges) and sg.has_inloop_async_shared

    def _emit_1g_variant(
        s: int,
        versions_map: dict[int, int],
        *,
        per_buf_prefetch: bool,
        k_sub: int = 1,
        async_ov: bool = False,
    ) -> None:
        stages_map: dict[int, int] = {}
        orders_map: dict[int, int] = {}
        for ord_i, oid in enumerate(ordered_1g):
            op = sg.ops[oid]
            stages_map[oid] = 0 if (op.kind == "copy" and op.async_done) else max(0, s - 1)
            orders_map[oid] = ord_i
        _add_if_legal(
            PipelinePlan(
                groups={op.op_id: 0 for op in sg.ops.values()},
                stages=stages_map,
                orders=orders_map,
                versions=versions_map,
                sync_edges=(),
                num_stages=s,
                num_warps=num_warps,
                warp_specialize=False,
                prep_mode="consumer",
                num_consumer_groups=1,
                ping_pong=False,
                k_sub_stages=k_sub,
                async_wgmma_overlap=async_ov,
                per_buf_last_use_prefetch=per_buf_prefetch,
            )
        )

    for s in stage_cands:
        versions_1g = {b.edge_id: s for b in inloop_shared_loads}
        use_pblp = has_early_1g and s >= 2 and (arch.backend_target != "hip")
        # Always emit clean baseline 1-Group plan (`per_buf_prefetch=False`) for strict non-regression,
        # plus per-buffer `last_use` prefetch (`per_buf_prefetch=True`) whenever early-consumed buffers exist.
        _emit_1g_variant(s, versions_1g, per_buf_prefetch=False)
        if use_pblp:
            _emit_1g_variant(s, versions_1g, per_buf_prefetch=True)
        # Async WGMMA overlap on multi-GEMM loops (e.g., SwiGLU `dequant(Wu) || WGMMA(Cg)`);
        # keep `per_buf_prefetch=False` (`stage=S-1`) so async live fragments don't stack with `stage=S` regs.
        if sg.can_async_wgmma_overlap and s >= 2:
            _emit_1g_variant(s, versions_1g, per_buf_prefetch=False, k_sub=1, async_ov=True)
        # Sub-K micro-pipelining (`k_sub in {2, 4}`: shrinks `W_f` regs + overlaps `ALU(sub+1) || MMA(sub)`)
        if sg.sub_k_candidates and (s >= 2 or arch.mma_isa == "mfma"):
            for k_sub in sg.sub_k_candidates:
                _emit_1g_variant(
                    s, versions_1g, per_buf_prefetch=use_pblp,
                    k_sub=k_sub, async_ov=(arch.mma_isa == "wgmma"),
                )

    # 1-Group Cliff-Constrained Knapsack / Ampere Early-Slot Reuse Asymmetric Depths
    if sg.has_inloop_async_shared and eff_max_stages >= 3 and len(inloop_shared_loads) >= 2:
        if arch.supports_tma:
            # Hopper TMA: independent per-buffer mbarriers allow arbitrary Knapsack depth vectors `(V_1, ..., V_m)`
            fixed_1g = _fixed_smem_overhead(sg, {b.edge_id for b in inloop_shared_loads})
            knap_1g = solve_knapsack_versions(
                inloop_shared_loads, early_edges, ranks_1g,
                fixed_smem_bytes=fixed_1g, arch=arch, max_depth=eff_max_stages, is_ws=False,
            )
            for vmap in knap_1g:
                s_max = max(vmap.values())
                _emit_1g_variant(s_max, vmap, per_buf_prefetch=True)
        elif early_edges and arch.backend_target != "hip":
            # Ampere cp.async: single hardware FIFO queue -> Early-Slot Reuse `(V_early = S - 1, V_non_early = S)`
            # gives full `L = S - 1` prefetch lead in one unified commit_group while cutting 1 SMEM stage on every
            # early-released buffer (including ALL S2R-loaded buffers on `mma.sync`, e.g., `64KB <= 83KB` at `s=3`)!
            for s in range(3, eff_max_stages + 1):
                vmap_amp = {b.edge_id: (s - 1 if b.edge_id in early_edges else s) for b in inloop_shared_loads}
                _emit_1g_variant(s, vmap_amp, per_buf_prefetch=True)
                for k_sub in sg.sub_k_candidates:
                    _emit_1g_variant(s, vmap_amp, per_buf_prefetch=True, k_sub=k_sub, async_ov=False)

    # --- 2. Fine-Grained Warp Specialization (`T.WSSchedule` / `gl.warp_specialize` on Hopper+) ---
    can_ws = (
        include_ws_schedules
        and arch.supports_ws
        and sg.has_inloop_async_shared
        and (not sg.has_inloop_g2r)
        and (num_warps % 4 == 0)
    )
    if can_ws:
        ws_depths = [d for d in (2, 3, 4) if d <= eff_max_stages]
        if not ws_depths:
            ws_depths = [min(2, eff_max_stages)]

        def _make_syncs(
            ordered_bufs: list[SchedBuf],
            vers_map: dict[int, int],
            mode_early: set[int],
            f_ranks: dict[str, int],
            raw_eids: set[int],
        ) -> tuple[dict[str, Any], ...]:
            return tuple(
                {
                    "edge_id": b.edge_id,
                    "buf_name": b.name,
                    "depth": vers_map[b.edge_id],
                    "early_release": (b.edge_id in mode_early),
                    "first_use_rank": f_ranks.get(b.name, 10**6),
                    "is_prep_out": (not b.is_load_buf),
                }
                for b in ordered_bufs
                if b.edge_id not in raw_eids
            )

        def _emit_ws_mode(
            mode: str,
            groups_map: dict[int, int],
            cons_op_ids: set[int],
            piped_cons_bufs: list[SchedBuf],
            raw_prep_bufs: list[SchedBuf],
        ) -> None:
            cons_order = schedule_inloop_ops(
                graph, sg, cons_op_ids, is_ws_consumer=True, early_release_ops=early_last_ops
            )
            cons_pos = {oid: i for i, oid in enumerate(cons_order)}
            f_ranks = _first_use_ranks(sg, cons_order)
            mode_early = _detect_early_release_bufs(graph, sg, order_pos=cons_pos, candidate_bufs=piped_cons_bufs)
            ordered_bufs = sorted(
                piped_cons_bufs,
                key=lambda b: (f_ranks.get(b.name, 10**6), b.edge_id),
            )
            orders_ws = {oid: i for i, oid in enumerate(cons_order)}
            raw_eids = {b.edge_id for b in raw_prep_bufs}
            raw_fixed = {b.edge_id: (1 if mode == "producer_unified" else 2) for b in raw_prep_bufs}

            for d in ws_depths:
                # 2a. Symmetric depth on Consumer-facing pipelines
                vers_sym = dict(raw_fixed)
                for b in ordered_bufs:
                    vers_sym[b.edge_id] = d
                syncs_sym = _make_syncs(ordered_bufs, vers_sym, mode_early, f_ranks, raw_eids)
                _add_if_legal(
                    PipelinePlan(
                        groups=groups_map,
                        stages={},
                        orders=orders_ws,
                        versions=vers_sym,
                        sync_edges=syncs_sym,
                        num_stages=d,
                        num_warps=num_warps,
                        warp_specialize=True,
                        prep_mode=mode,
                    )
                )
                # Also emit single fused-barrier symmetric WS (`sync_edges=()`) so lightweight
                # 2-buffer GEMMs avoid per-buffer mbarrier split overhead when symmetric wins.
                if mode == "consumer" and syncs_sym:
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map,
                            stages={},
                            orders=orders_ws,
                            versions=vers_sym,
                            sync_edges=(),
                            num_stages=d,
                            num_warps=num_warps,
                            warp_specialize=True,
                            prep_mode=mode,
                        )
                    )

                # Async WGMMA overlap & Sub-K inside Consumer WS (`mode == "consumer"`)
                if mode == "consumer":
                    if sg.can_async_wgmma_overlap:
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_sym, sync_edges=syncs_sym,
                                num_stages=d, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, k_sub_stages=1, async_wgmma_overlap=True,
                            )
                        )
                    for k_sub in sg.sub_k_candidates:
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_sym, sync_edges=syncs_sym,
                                num_stages=d, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, k_sub_stages=k_sub, async_wgmma_overlap=True,
                            )
                        )
                # Cross-Iteration Compute Modulo Scheduling (`GEMM1[k+1] || SFU[k] || GEMM2[k]` + `wait_wgmma(1)`)
                allow_cm_mode = (
                    (mode == "consumer" and not sg.producer_transpose_edges)
                    or (mode == "producer_transpose" and bool(sg.producer_transpose_edges))
                )
                if allow_cm_mode and sg.can_cross_iter_compute_overlap and d >= 2:
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map, stages={}, orders=orders_ws,
                            versions=vers_sym, sync_edges=syncs_sym,
                            num_stages=d, num_warps=num_warps, warp_specialize=True,
                            prep_mode=mode, num_consumer_groups=1, ping_pong=False,
                            cross_iter_compute_overlap=True,
                        )
                    )

                # 2b. Classic Early_Release asymmetric depth (`V_early = max(2, d-1)`)
                if mode_early and d >= 3 and len(mode_early) < len(ordered_bufs):
                    vers_asym = dict(vers_sym)
                    for b in ordered_bufs:
                        vers_asym[b.edge_id] = max(2, d - 1) if b.edge_id in mode_early else d
                    syncs_asym = _make_syncs(ordered_bufs, vers_asym, mode_early, f_ranks, raw_eids)
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map, stages={}, orders=orders_ws,
                            versions=vers_asym, sync_edges=syncs_asym,
                            num_stages=d, num_warps=num_warps, warp_specialize=True,
                            prep_mode=mode,
                        )
                    )
                    if mode == "consumer" and sg.can_async_wgmma_overlap:
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_asym, sync_edges=syncs_asym,
                                num_stages=d, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, k_sub_stages=1, async_wgmma_overlap=True,
                            )
                        )

            # 2c. Cliff-Constrained Knapsack Asymmetric Depths (discovers `(3, 2, 4)` etc. under 116K & 227K walls!)
            # Note: 8-warp+ WS (`>= 12` warps = 384+ threads) is register-file-bound to 1 CTA/SM, so don't
            # artificially shrink depths to chase the 116K 2-CTA SMEM cliff on `num_warps >= 8` WS!
            if eff_max_stages >= 3 and len(ordered_bufs) >= 2:
                var_eids = {b.edge_id for b in ordered_bufs}
                fixed_ws = _fixed_smem_overhead(sg, var_eids) + sum(
                    raw_fixed[b.edge_id] * (b.tile_bytes + 16) for b in raw_prep_bufs
                )
                knap_ws = solve_knapsack_versions(
                    ordered_bufs, mode_early, f_ranks,
                    fixed_smem_bytes=fixed_ws, arch=arch, max_depth=eff_max_stages,
                    is_ws=True, extra_fixed_versions=raw_fixed,
                    include_2cta_cliff=(num_warps <= 4),
                )
                for vers_k in knap_ws:
                    d_k = max(vers_k[b.edge_id] for b in ordered_bufs)
                    syncs_k = _make_syncs(ordered_bufs, vers_k, mode_early, f_ranks, raw_eids)
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map, stages={}, orders=orders_ws,
                            versions=vers_k, sync_edges=syncs_k,
                            num_stages=d_k, num_warps=num_warps, warp_specialize=True,
                            prep_mode=mode,
                        )
                    )

            # 2d. Hopper 2-Consumer Split-M & Ping-Pong WS (`num_consumer_groups=2`, `num_warps >= 8`, `BM >= 128`)
            allow_2c_mode = (
                (mode == "consumer" and not sg.producer_transpose_edges)
                or (mode == "producer_transpose" and bool(sg.producer_transpose_edges))
            )
            if allow_2c_mode and sg.can_split_m_2cons and num_warps >= 8 and (num_warps % 8 == 0):
                for d in ws_depths:
                    vers_2c = {**raw_fixed, **{b.edge_id: d for b in ordered_bufs}}
                    syncs_2c = _make_syncs(ordered_bufs, vers_2c, mode_early, f_ranks, raw_eids)
                    # Decoupled 2-Consumer Split-M WS (zero cross-WG lockstep sync; proven +19.4% on H100 FA16!)
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map, stages={}, orders=orders_ws,
                            versions=vers_2c, sync_edges=syncs_2c,
                            num_stages=d, num_warps=num_warps, warp_specialize=True,
                            prep_mode=mode, num_consumer_groups=2, ping_pong=False,
                        )
                    )
                    # Token-synchronized Ping-Pong WS when heavy SFU coexists with TC (FlashAttention / MLA)
                    if sg.has_heavy_sfu:
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_2c, sync_edges=syncs_2c,
                                num_stages=d, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, num_consumer_groups=2, ping_pong=True,
                            )
                        )
                    # Cross-Iteration Compute Modulo Scheduling combined with 2-Consumer Split-M WS!
                    if sg.can_cross_iter_compute_overlap and d >= 2:
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_2c, sync_edges=syncs_2c,
                                num_stages=d, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, num_consumer_groups=2, ping_pong=False,
                                cross_iter_compute_overlap=True,
                            )
                        )
                # Also pair 2-Consumer Split-M WS with Knapsack asymmetric depths when SMEM exceeds hard cap
                if eff_max_stages >= 3 and len(ordered_bufs) >= 2:
                    var_eids = {b.edge_id for b in ordered_bufs}
                    fixed_2c = _fixed_smem_overhead(sg, var_eids) + sum(
                        raw_fixed[b.edge_id] * (b.tile_bytes + 16) for b in raw_prep_bufs
                    )
                    for vers_k in solve_knapsack_versions(
                        ordered_bufs, mode_early, f_ranks,
                        fixed_smem_bytes=fixed_2c, arch=arch, max_depth=eff_max_stages, is_ws=True,
                        extra_fixed_versions=raw_fixed,
                        include_2cta_cliff=False,
                    ):
                        d_k = max(vers_k[b.edge_id] for b in ordered_bufs)
                        syncs_k = _make_syncs(ordered_bufs, vers_k, mode_early, f_ranks, raw_eids)
                        _add_if_legal(
                            PipelinePlan(
                                groups=groups_map, stages={}, orders=orders_ws,
                                versions=vers_k, sync_edges=syncs_k,
                                num_stages=d_k, num_warps=num_warps, warp_specialize=True,
                                prep_mode=mode, num_consumer_groups=2, ping_pong=False,
                            )
                        )

        # Mode A: Standard Consumer WS (+ Async WGMMA / Sub-K / Knapsack / 2-Consumer Split-M & Ping-Pong)
        groups_cons = {
            op.op_id: (0 if (op.kind == "copy" and op.async_done and op.loop_id is not None) else 1)
            for op in sg.ops.values()
        }
        cons_ids_std = {oid for oid in inloop_op_ids if groups_cons[oid] == 1}
        _emit_ws_mode("consumer", groups_cons, cons_ids_std, inloop_shared_loads, [])

        # Mode B & C: Producer Data-Prep Offload (`producer_unified` 4-warp Async-First + `producer_split` WG0 Load+Prep)
        prep_ops, raw_prep_bufs, prep_out_bufs = _detect_producer_prep_ops(graph, sg)
        has_explicit_prep = bool(prep_ops and raw_prep_bufs and prep_out_bufs)
        pt_set = set(sg.producer_transpose_edges)
        explicit_pt_subsumes_split = bool(
            has_explicit_prep and pt_set and all(b.edge_id in pt_set for b in prep_out_bufs)
        )
        cons_ids_off: set[int] = set()
        if has_explicit_prep:
            raw_eids = {b.edge_id for b in raw_prep_bufs}
            direct_loads = [b for b in inloop_shared_loads if b.edge_id not in raw_eids]
            cons_facing_bufs = direct_loads + prep_out_bufs

            groups_uni = {
                op.op_id: (0 if (groups_cons[op.op_id] == 0 or op.op_id in prep_ops) else 1)
                for op in sg.ops.values()
            }
            groups_spl = {
                op.op_id: (2 if op.op_id in prep_ops else groups_cons[op.op_id])
                for op in sg.ops.values()
            }
            cons_ids_off = {oid for oid in inloop_op_ids if groups_uni[oid] == 1}
            if cons_ids_off:
                _emit_ws_mode("producer_unified", groups_uni, cons_ids_off, cons_facing_bufs, raw_prep_bufs)
                if not explicit_pt_subsumes_split:
                    _emit_ws_mode("producer_split", groups_spl, cons_ids_off, cons_facing_bufs, raw_prep_bufs)

        # Mode D: Producer-Offload Transpose WS (Producer WG0 runs TMA + 2D micro-tile V->VT transpose!)
        if sg.producer_transpose_edges:
            if has_explicit_prep and cons_ids_off and any(b.edge_id in pt_set for b in prep_out_bufs):
                _emit_ws_mode("producer_transpose", groups_spl, cons_ids_off, cons_facing_bufs, raw_prep_bufs)
            else:
                _emit_ws_mode("producer_transpose", groups_cons, cons_ids_std, inloop_shared_loads, [])

    if not plans:
        plans.append(PipelinePlan(num_stages=1, num_warps=num_warps, warp_specialize=False))
    return plans
