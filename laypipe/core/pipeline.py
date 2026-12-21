"""LayPipe Module 5a (`core/pipeline.py`): Contract-driven conditional pipeline synthesis (100% DSL-agnostic).

Replaces blind Cartesian product `U x Phi x (d, WS)` with contract-driven conditional synthesis:
1. `materialize_sched_graph(graph, layout_plan)` — zero-compile projection of `CarrierContract`s to `SchedGraph`
2. `estimate_plan_smem_bytes(sgraph, pipeline)`  — exact 3-phase SMEM capacity accounting (prologue / loop / epilogue)
3. `check_hard_gates(graph, plan, arch)`         — 4 deterministic physical legality walls (0 GPU cost)
4. `synthesize_pipelines(graph, layout_plan, arch)` — generates ONLY structurally legal 1-Group (node-stage)
   and 2-Group (heterogeneous roles, per-buffer asymmetric depths, Early_Release) `PipelinePlan`s for `layout_plan`.
"""

from __future__ import annotations

from dataclasses import dataclass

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
# 1. Flat Scheduling View (zero backend IR / zero compilation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SchedOp:
    op_id: int
    kind: str                 # "copy" | "gemm" | "elem" | "reduce" | "store"
    loop_id: int | None
    phase: str                # "prologue" | "in_loop" | "epilogue"
    async_done: bool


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


def materialize_sched_graph(graph: Graph, layout_plan: LayoutPlan) -> SchedGraph:
    """Project `Graph` + `LayoutPlan.contracts` into a flat `SchedGraph` in pure Python memory."""
    ops: dict[int, SchedOp] = {}
    bufs: dict[int, SchedBuf] = {}
    deps: list[SchedDep] = []

    has_inloop_g2r = False
    has_inloop_async_shared = False

    # Pre-scan edge contracts per producer load node to determine async capability
    load_async: dict[int, bool] = {}
    for eid, e in graph.edges.items():
        c = layout_plan.contracts.get(eid)
        if c is None:
            continue
        src_n = graph.nodes[e.src_op]
        if src_n.kind == "load":
            is_async = (c.scope == "shared" and c.can_async_copy)
            load_async[src_n.id] = load_async.get(src_n.id, False) or is_async
            if src_n.loop_id is not None:
                if c.scope == "reg":
                    has_inloop_g2r = True
                elif is_async:
                    has_inloop_async_shared = True

    for nid, n in graph.nodes.items():
        if n.kind == "load":
            is_async = load_async.get(nid, False)
            ops[nid] = SchedOp(nid, "copy", n.loop_id, n.phase, is_async)
        elif n.kind in ("wgmma", "mma"):
            ops[nid] = SchedOp(nid, "gemm", n.loop_id, n.phase, False)
        elif n.kind == "store":
            ops[nid] = SchedOp(nid, "store", n.loop_id, n.phase, False)
        elif n.kind == "reduce":
            ops[nid] = SchedOp(nid, "reduce", n.loop_id, n.phase, False)
        else:
            ops[nid] = SchedOp(nid, "elem", n.loop_id, n.phase, False)

    next_bid = 0
    for eid, e in sorted(graph.edges.items()):
        c = layout_plan.contracts.get(eid)
        if c is None:
            continue
        src_n = graph.nodes[e.src_op]
        bid = next_bid
        next_bid += 1
        # Track true last-use op across all consumers sharing the same buffer name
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
        )
        deps.append(SchedDep(e.src_op, e.dst_op, bid, 1 if e.is_loop_carried else 0))

    return SchedGraph(
        ops=ops,
        bufs=bufs,
        deps=tuple(deps),
        loops=dict(graph.loops),
        has_inloop_g2r=has_inloop_g2r,
        has_inloop_async_shared=has_inloop_async_shared,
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
    Prologue/Epilogue SMEM is mutually exclusive with steady-state loop buffers; `new_buf` clones use V=1.
    `pipe.versions[edge_id]` governs buffer multiplicity for both Load buffers and Producer-offloaded Prep outputs.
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
            # Secondary `new_buf` clone on an already-counted buffer uses single-buffered V=1
            s_loop += b.extra_smem_bytes
        elif b.edge_id in pipe.versions:
            v_b = max(1, int(pipe.versions[b.edge_id]))
            s_loop += v_b * b.tile_bytes
            if pipe.warp_specialize and (v_b >= 2 or b.edge_id in sync_eids):
                n_mbar += v_b * 2
        elif b.is_load_buf:
            v_b = max(1, int(pipe.num_stages))
            s_loop += v_b * b.tile_bytes
            if pipe.warp_specialize:
                n_mbar += v_b * 2
        else:
            # Non-load scratch / bridge buffer (e.g. W_s, S_s, new_buf) stays single-buffered (V=1)
            s_loop += b.extra_smem_bytes if b.extra_smem_bytes > 0 else b.tile_bytes
    # Include prologue persistent SMEM (e.g. Q_s read inside loop!) alongside loop SMEM
    loop_total = s_pro + s_loop + (n_mbar * 8 if pipe.warp_specialize else 0)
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
    2. Async-copy & Warp-Specialization structural legality (no WS on in-loop G2R or non-WS arch)
    3. Warp alignment & register-file conservation wall (<= arch.reg_file_per_sm)
    4. Same-stage register-edge invariant & loop trip-count bound
    """
    sg = sgraph if sgraph is not None else materialize_sched_graph(graph, plan.layout)
    pipe = plan.pipeline

    # Gate 1: 3-phase SMEM capacity wall
    smem = estimate_plan_smem_bytes(sg, pipe)
    if smem > arch.smem_cap_bytes:
        return False, f"SMEM OOM: {smem}B > {arch.smem_cap_bytes}B"

    # Gate 2: Async-copy & WS legality (only on non-native plans where contracts are populated)
    if pipe.warp_specialize:
        if not arch.supports_ws:
            return False, f"WS unsupported on {arch.name}"
        if not plan.layout.native_equivalent:
            if sg.has_inloop_g2r:
                return False, "WS illegal with in-loop G2R (scope='reg' load)"
            if sg.loops and not sg.has_inloop_async_shared:
                return False, "WS pointless/illegal without in-loop async shared load"

    # Gate 3: Warp alignment & register-file conservation
    if pipe.num_warps <= 0:
        return False, "num_warps <= 0"
    if arch.mma_isa == "wgmma" and pipe.num_warps % 4 != 0:
        return False, f"Hopper WGMMA requires 4-warp aligned consumer, got {pipe.num_warps}"
    if pipe.warp_specialize and plan.reg_profile is not None:
        prod_r, cons_r = plan.reg_profile
        # Producer warpgroup = 4 warps (128 threads), Consumer = pipe.num_warps * 32 threads
        total_regs = 128 * prod_r + (pipe.num_warps * 32) * cons_r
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
    if min_trip is not None and pipe.num_stages > max(1, min_trip):
        return False, f"num_stages={pipe.num_stages} exceeds trip_count={min_trip}"

    return True, "ok"


# ---------------------------------------------------------------------------
# 3. Contract-Driven Conditional Pipeline Synthesis (`synthesize_pipelines`)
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
                # Consumer-owned `local.fragment` cannot be read by Producer WG0!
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

    # Prune any prep op whose raw Load buffer is ALSO read directly by a non-prep Consumer op
    # (prevents intra-Producer TMA race when raw buffer is shared with Consumer WGMMA).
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


def synthesize_pipelines(
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec = H100_SPEC,
    *,
    max_stages: int = 4,
    num_warps: int = 4,
    include_ws_schedules: bool = True,
) -> list[PipelinePlan]:
    """Conditionally synthesize ONLY structurally legal 1-Group and 2/3-Group `PipelinePlan`s for `layout_plan`.

    Key properties:
    - No blind Cartesian product: `WS=True` is NEVER generated when `layout_plan` uses in-loop `G2R`
      or lacks in-loop async shared loads.
    - 1-Group plans enforce same-stage fragment invariant + dependency-safe `issue_prio` ordering.
    - WS plans order Producer TMA loads by Consumer `first_use` urgency, Consumer ops by `issue_prio`,
      and emit asymmetric `Early_Release` depths PLUS Producer Data-Prep Offload (`producer_unified`
      4-warp Async-First & `producer_split` Load+Prep Split-WG0) whenever offloadable SMEM prep ops exist!
    """
    sg = materialize_sched_graph(graph, layout_plan)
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
    topo_idx = {n.id: i for i, n in enumerate(graph.topo_order())}
    early_edges = _detect_early_release_bufs(graph, sg)
    early_last_ops = {sg.bufs[b.buf_id].last_use_op for b in inloop_shared_loads if b.edge_id in early_edges}

    plans: list[PipelinePlan] = []
    seen_sigs: set[tuple] = set()

    def _add_if_legal(pipe: PipelinePlan) -> None:
        sig = (
            pipe.warp_specialize,
            pipe.prep_mode,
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

    # --- 1. 1-Group (No-WS) Software Pipelines (`tl_pipeline_stage` + `issue_prio` `tl_pipeline_order`) ---
    stage_cands = [1] if not sg.has_inloop_async_shared else list(range(2, eff_max_stages + 1))
    ordered_1g = schedule_inloop_ops(
        graph, sg, inloop_op_ids, is_ws_consumer=False, early_release_ops=early_last_ops
    )
    for s in stage_cands:
        stages_map: dict[int, int] = {}
        orders_map: dict[int, int] = {}
        for ord_i, oid in enumerate(ordered_1g):
            op = sg.ops[oid]
            stages_map[oid] = 0 if (op.kind == "copy" and op.async_done) else max(0, s - 1)
            orders_map[oid] = ord_i
        versions_1g = {b.edge_id: s for b in inloop_shared_loads}
        _add_if_legal(
            PipelinePlan(
                groups={op.op_id: 0 for op in sg.ops.values()},
                stages=stages_map,
                orders=orders_map,
                versions=versions_1g,
                sync_edges=(),
                num_stages=s,
                num_warps=num_warps,
                warp_specialize=False,
                prep_mode="consumer",
            )
        )

    # --- 2. Fine-Grained Warp Specialization (`T.WSSchedule` on Hopper+) ---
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
            # Sort Producer-to-Consumer buffers by Consumer `first_use` urgency (tie-break topo order)
            ordered_bufs = sorted(
                piped_cons_bufs,
                key=lambda b: (f_ranks.get(b.name, 10**6), b.edge_id),
            )
            orders_ws = {oid: i for i, oid in enumerate(cons_order)}
            raw_eids = {b.edge_id for b in raw_prep_bufs}

            for d in ws_depths:
                # 2a. Symmetric depth on Consumer-facing pipelines
                vers_sym: dict[int, int] = {}
                for b in raw_prep_bufs:
                    # Unified 4-warp Producer keeps exclusive raw load V=1 private SMEM; Split-WG0 uses pipe_V depth=2
                    vers_sym[b.edge_id] = 1 if mode == "producer_unified" else 2
                for b in ordered_bufs:
                    vers_sym[b.edge_id] = d
                syncs_sym = tuple(
                    {
                        "edge_id": b.edge_id,
                        "buf_name": b.name,
                        "depth": d,
                        "early_release": (b.edge_id in mode_early),
                        "first_use_rank": f_ranks.get(b.name, 10**6),
                        "is_prep_out": (not b.is_load_buf),
                    }
                    for b in ordered_bufs
                    if b.edge_id not in raw_eids
                )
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

                # 2b. Asymmetric Early_Release depth (saves SMEM on early-consumed buffers)
                if mode_early and d >= 3 and len(mode_early) < len(ordered_bufs):
                    vers_asym = dict(vers_sym)
                    for b in ordered_bufs:
                        vers_asym[b.edge_id] = max(2, d - 1) if b.edge_id in mode_early else d
                    syncs_asym = tuple(
                        {
                            "edge_id": b.edge_id,
                            "buf_name": b.name,
                            "depth": vers_asym[b.edge_id],
                            "early_release": (b.edge_id in mode_early),
                            "first_use_rank": f_ranks.get(b.name, 10**6),
                            "is_prep_out": (not b.is_load_buf),
                        }
                        for b in ordered_bufs
                        if b.edge_id not in raw_eids
                    )
                    _add_if_legal(
                        PipelinePlan(
                            groups=groups_map,
                            stages={},
                            orders=orders_ws,
                            versions=vers_asym,
                            sync_edges=syncs_asym,
                            num_stages=d,
                            num_warps=num_warps,
                            warp_specialize=True,
                            prep_mode=mode,
                        )
                    )

        # Mode A: Standard 2-Group (`prep_mode="consumer"`: Producer 1-warp pure TMA, prep stays in Consumer)
        groups_cons = {
            op.op_id: (0 if (op.kind == "copy" and op.async_done and op.loop_id is not None) else 1)
            for op in sg.ops.values()
        }
        cons_ids_std = {oid for oid in inloop_op_ids if groups_cons[oid] == 1}
        _emit_ws_mode("consumer", groups_cons, cons_ids_std, inloop_shared_loads, [])

        # Mode B & C: Producer Data-Prep Offload (`producer_unified` 4-warp Async-First + `producer_split` WG0 Load+Prep)
        prep_ops, raw_prep_bufs, prep_out_bufs = _detect_producer_prep_ops(graph, sg)
        if prep_ops and raw_prep_bufs and prep_out_bufs:
            raw_eids = {b.edge_id for b in raw_prep_bufs}
            direct_loads = [b for b in inloop_shared_loads if b.edge_id not in raw_eids]
            cons_facing_bufs = direct_loads + prep_out_bufs

            # Mode B: `producer_unified` (4-warp WG0: Phase 1 direct TMAs -> Phase 2 raw load + 128t prep, raw V=1)
            groups_uni = {
                op.op_id: (0 if (groups_cons[op.op_id] == 0 or op.op_id in prep_ops) else 1)
                for op in sg.ops.values()
            }
            cons_ids_off = {oid for oid in inloop_op_ids if groups_uni[oid] == 1}
            if cons_ids_off:
                _emit_ws_mode("producer_unified", groups_uni, cons_ids_off, cons_facing_bufs, raw_prep_bufs)

                # Mode C: `producer_split` (3-Role Split-WG0: Load 0..1 + Prep 2..4 + Consumer 4..4+cons, raw V=2)
                groups_spl = {
                    op.op_id: (2 if op.op_id in prep_ops else groups_cons[op.op_id])
                    for op in sg.ops.values()
                }
                _emit_ws_mode("producer_split", groups_spl, cons_ids_off, cons_facing_bufs, raw_prep_bufs)

    if not plans:
        plans.append(PipelinePlan(num_stages=1, num_warps=num_warps, warp_specialize=False))
    return plans
