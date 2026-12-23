"""TileLang Zero-Intrusion Fine-Grained Pipeline Lowering (`pipeline_lower.py`, 0 lines of TileLang C++ edits).

Deterministically lowers a LayPipe `PipelinePlan` onto a layout-lowered TileLang `PrimFunc`:
1. 1-Group (`warp_specialize=False`): dependency-safe `issue_prio` + `first_use` statement ordering with
   explicit `tl_pipeline_stage` & `tl_pipeline_order` (respecting the same-stage fragment invariant) for
   upstream `PipelinePlanning -> InjectSoftwarePipeline`.
2. Fine-Grained WS (`warp_specialize=True`) via typed `T.WSSchedule` for upstream C++ `MaterializeWSSchedule()`:
   - `prep_mode="consumer"`:         2-Role (`Producer 0..1` ordered by Consumer `first_use` + `Consumer` ordered by `issue_prio`)
   - `prep_mode="producer_unified"`: 2-Role 4-warp Producer (`0..4`) with Async-First Two-Phase order (Phase 1 direct
                                     TMA loads -> Phase 2 exclusive raw load `V=1` + 128-thread SMEM prep -> `pipe_out`)
   - `prep_mode="producer_split"`:   3-Role Split-WG0 (`Load 0..1` pure non-blocking TMA + `Prep 2..4` 64-thread SMEM
                                     prep + `Consumer 4..4+cons`), 0 extra threads & cross-iteration zero TMA stalls!
   All WS modes compute exact per-buffer `first_use` (`consumer_wait`) & `last_use` (`Early_Release`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from laypipe.backends.tilelang.lower import (
    _as_int,
    _collect_used_buffer_names,
    _find_root_sblock,
    _region_buf_name,
    _update_root_sblock,
    has_inloop_global_to_frag_copy,
)
from laypipe.core.ir import PipelinePlan


# ---------------------------------------------------------------------------
# 1. Exact TIR Statement R/W Analysis & Dependency-Safe Priority Scheduling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _StmtInfo:
    kind: str                 # "g2s" | "gemm" | "reduce" | "parallel" | "smem_copy" | "fill" | "other"
    reads: frozenset[str]
    writes: frozenset[str]
    opaque: bool
    g2s_dst: str | None = None


def _analyze_tir_stmt(
    stmt: Any,
    global_names: set[str],
    shared_names: set[str],
) -> _StmtInfo:
    """Extract exact buffer read/write sets and op kind for a single TIR loop-body statement."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        op = str(stmt.value.op.name)
        args = stmt.value.args
        if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
            src_bn = _region_buf_name(args[0])
            dst_bn = _region_buf_name(args[1])
            reads = {src_bn} if src_bn else set()
            writes = {dst_bn} if dst_bn else set()
            if src_bn in global_names and dst_bn in shared_names:
                return _StmtInfo("g2s", frozenset(reads), frozenset(writes), False, g2s_dst=dst_bn)
            if src_bn in shared_names and dst_bn in shared_names:
                return _StmtInfo("smem_copy", frozenset(reads), frozenset(writes), False)
            return _StmtInfo("other", frozenset(reads), frozenset(writes), False)

        if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 3:
            ra, rb, rc = _region_buf_name(args[0]), _region_buf_name(args[1]), _region_buf_name(args[2])
            clear_accum = bool(_as_int(args[9], 0)) if len(args) > 9 else False
            reads = {b for b in (ra, rb) if b}
            if rc and not clear_accum:
                reads.add(rc)
            writes = {rc} if rc else set()
            return _StmtInfo("gemm", frozenset(reads), frozenset(writes), False)

        if op in ("tl.tileop.fill", "tl.fill") and len(args) >= 1:
            rd = _region_buf_name(args[0])
            writes = {rd} if rd else set()
            return _StmtInfo("fill", frozenset(), frozenset(writes), False)

        if op in ("tl.tileop.reduce", "tl.reduce") and len(args) >= 2:
            rs, rd = _region_buf_name(args[0]), _region_buf_name(args[1])
            clear = bool(_as_int(args[4], 1)) if len(args) > 4 else True
            reads = {rs} if rs else set()
            if rd and not clear:
                reads.add(rd)
            writes = {rd} if rd else set()
            return _StmtInfo("reduce", frozenset(reads), frozenset(writes), False)

        used = _collect_used_buffer_names(stmt)
        return _StmtInfo("other", frozenset(used), frozenset(used), True)

    if isinstance(stmt, tirx.For) and int(stmt.kind) == int(tirx.ForKind.PARALLEL):
        reads_s: set[str] = set()
        writes_s: set[str] = set()
        has_tl_call = [False]

        def _visit(n: Any) -> None:
            if isinstance(n, tirx.BufferLoad):
                reads_s.add(str(n.buffer.name))
            elif isinstance(n, tirx.BufferStore):
                writes_s.add(str(n.buffer.name))
            elif isinstance(n, tirx.Call) and str(n.op.name).startswith("tl."):
                has_tl_call[0] = True

        post_order_visit(stmt.body, _visit)
        return _StmtInfo("parallel", frozenset(reads_s), frozenset(writes_s), has_tl_call[0])

    # Unknown control flow / barrier / general stmt -> conservative barrier
    used = _collect_used_buffer_names(stmt)
    return _StmtInfo("other", frozenset(used), frozenset(used), True)


def _schedule_tir_stmts(
    infos: list[_StmtInfo],
    prio_fn: Callable[[int], tuple[int, ...]],
) -> list[int]:
    """Dependency-safe Kahn priority list scheduling preserving ALL RAW / WAR / WAW / opaque edges."""
    n = len(infos)
    if n <= 1:
        return list(range(n))
    indeg = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        ii = infos[i]
        for j in range(i + 1, n):
            ij = infos[j]
            dep = (
                ii.opaque
                or ij.opaque
                or bool(ii.writes & ij.reads)
                or bool(ii.reads & ij.writes)
                or bool(ii.writes & ij.writes)
            )
            if dep:
                adj[i].append(j)
                indeg[j] += 1

    ready = [i for i in range(n) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        ready.sort(key=lambda idx: (prio_fn(idx), -idx), reverse=True)
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return order


def _tag_ws_stmt(stmt: Any, op_id: str) -> Any:
    """Attach `tl.ws_op_id` annotation onto a TIR `For`, `Evaluate(Call)`, or generic `Stmt`."""
    import tilelang.language as T
    from tvm import tirx

    if isinstance(stmt, tirx.For):
        anns = dict(stmt.annotations) if stmt.annotations else {}
        anns[T.WSID] = op_id
        return tirx.For(stmt.loop_var, stmt.min, stmt.extent, stmt.kind, stmt.body, stmt.thread_binding, anns)
    if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        anns = dict(stmt.value.annotations) if getattr(stmt.value, "annotations", None) else {}
        anns[T.WSID] = tirx.StringImm(op_id)
        return tirx.Evaluate(tirx.Call(stmt.value.dtype, stmt.value.op, stmt.value.args, anns))
    return tirx.AttrStmt(tirx.IntImm("int32", 0), T.WSID, tirx.StringImm(op_id), stmt)


def _rewrite_num_stages(prim_func: Any, num_stages: int) -> Any:
    """Fallback helper: update `num_stages` annotation on pipelined loops cleanly."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    root = _find_root_sblock(prim_func)
    if root is None:
        return prim_func

    def _rw_for(node: Any) -> Any:
        if isinstance(node, tirx.For) and node.annotations and "num_stages" in node.annotations:
            anns = dict(node.annotations)
            if num_stages <= 1:
                anns.pop("num_stages", None)
            else:
                anns["num_stages"] = tirx.IntImm("int32", int(num_stages))
            return tirx.For(node.loop_var, node.min, node.extent, node.kind, node.body, node.thread_binding, anns)
        return None

    new_body = ir_transform(root.body, None, _rw_for, ["tirx.For"])
    return _update_root_sblock(prim_func, new_root_body=new_body)


# ---------------------------------------------------------------------------
# 2. 1-Group Lowering (`tl_pipeline_stage` + dependency-safe `issue_prio` order)
# ---------------------------------------------------------------------------

def _lower_1group_pipeline(prim_func: Any, pipeline: PipelinePlan) -> Any:
    """Lower 1-Group `PipelinePlan` into dependency-safe `issue_prio`-ordered `tl_pipeline_stage` + `tl_pipeline_order`."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    if pipeline.num_stages <= 1:
        return _rewrite_num_stages(prim_func, 1)

    root = _find_root_sblock(prim_func)
    if root is None:
        return prim_func

    global_names = {str(b.name) for b in prim_func.buffer_map.values()}
    shared_names = {str(b.name) for b in root.alloc_buffers if "shared" in str(b.scope())}

    def _rw_for(node: Any) -> Any:
        if not (isinstance(node, tirx.For) and node.annotations and "num_stages" in node.annotations):
            return None
        body_stmts = list(node.body.seq) if isinstance(node.body, tirx.SeqStmt) else [node.body]
        infos = [_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts]
        has_g2s = any(inf.kind == "g2s" for inf in infos)
        has_compute = any(inf.kind != "g2s" for inf in infos)
        if not (has_g2s and has_compute):
            anns = {k: v for k, v in node.annotations.items() if k != "num_stages"}
            return tirx.For(node.loop_var, node.min, node.extent, node.kind, node.body, node.thread_binding, anns)

        # Compute earliest Consumer use per G2S buffer so async loads issue in Consumer `first_use` order
        first_use_buf: dict[str, int] = {}
        for idx, inf in enumerate(infos):
            if inf.kind != "g2s":
                for r in inf.reads:
                    first_use_buf.setdefault(r, idx)

        def _prio_1g(idx: int) -> tuple[int, int]:
            inf = infos[idx]
            if inf.kind == "g2s":
                return (3, -first_use_buf.get(inf.g2s_dst or "", 10**6))
            if inf.kind == "gemm":
                return (2, 0)
            if inf.kind in ("parallel", "smem_copy", "reduce"):
                return (1, 0)
            return (0, 0)

        order = _schedule_tir_stmts(infos, _prio_1g)
        sched_stmts = [body_stmts[idx] for idx in order]
        # Async G2S loads at stage 0; all register-coupled compute ops share stage (S - 1)
        stages = [0 if infos[idx].kind == "g2s" else (pipeline.num_stages - 1) for idx in order]

        anns = {k: v for k, v in node.annotations.items() if k != "num_stages"}
        anns["tl_pipeline_stage"] = [tirx.IntImm("int32", s) for s in stages]
        anns["tl_pipeline_order"] = [tirx.IntImm("int32", i) for i in range(len(sched_stmts))]
        new_body = sched_stmts[0] if len(sched_stmts) == 1 else tirx.SeqStmt(sched_stmts)
        return tirx.For(node.loop_var, node.min, node.extent, node.kind, new_body, node.thread_binding, anns)

    new_body = ir_transform(root.body, None, _rw_for, ["tirx.For"])
    return _update_root_sblock(prim_func, new_root_body=new_body)


# ---------------------------------------------------------------------------
# 3. Fine-Grained WS Lowering (2-Role Consumer/Unified-Prep & 3-Role Split-WG0)
# ---------------------------------------------------------------------------

def _detect_tir_prep_ops(
    infos: list[_StmtInfo],
    g2s_indices: list[int],
    shared_names: set[str],
    root_touched_bufs: set[str],
) -> list[int]:
    """Identify TIR SMEM->SMEM prep statements safely offloadable into Producer WG0.

    Guards:
    - Statement must be `parallel` or `smem_copy`, non-opaque, writing exactly 1 distinct `shared` buffer;
    - Every read buffer MUST be in `shared_names` (NEVER a Consumer-owned `local.fragment`!) and all
      in-loop written inputs must come from `g2s` or earlier prep statements;
    - Output buffer must not be touched outside the loop;
    - Every raw `g2s` buffer consumed by a prep op must be EXCLUSIVELY consumed by prep ops (prevents
      intra-Producer TMA races when raw load buffer is shared directly with Consumer WGMMA).
    """
    g2s_set = set(g2s_indices)
    g2s_bufs = {infos[i].g2s_dst for i in g2s_indices if infos[i].g2s_dst}
    inloop_written: set[str] = set()
    for inf in infos:
        inloop_written.update(inf.writes)

    prep_indices: list[int] = []
    prep_out_bufs: set[str] = set()
    for idx, inf in enumerate(infos):
        if idx in g2s_set or inf.opaque:
            continue
        if inf.kind not in ("parallel", "smem_copy"):
            continue
        if len(inf.writes) != 1 or not inf.reads:
            continue
        out_b = next(iter(inf.writes))
        if out_b not in shared_names or out_b in g2s_bufs or out_b in prep_out_bufs or out_b in root_touched_bufs:
            continue
        if not all(r in shared_names for r in inf.reads):
            continue
        avail = g2s_bufs | prep_out_bufs
        if not any(r in avail for r in inf.reads):
            continue
        if any((r in inloop_written) and (r not in avail) for r in inf.reads):
            continue
        prep_indices.append(idx)
        prep_out_bufs.add(out_b)

    if not prep_indices:
        return []

    # Prune any prep op whose raw G2S input is ALSO directly read by a Consumer op (or if output is unused in loop)
    prep_set = set(prep_indices)
    changed = True
    while changed:
        changed = False
        cons_reads: set[str] = set()
        for idx, inf in enumerate(infos):
            if idx not in g2s_set and idx not in prep_set:
                cons_reads.update(inf.reads)
        active_outs = {next(iter(infos[i].writes)) for i in prep_set}
        for pid in list(prep_set):
            inf = infos[pid]
            out_b = next(iter(inf.writes))
            # Check raw G2S inputs are exclusive to prep_set
            bad_shared_raw = any((r in g2s_bufs) and (r in cons_reads) for r in inf.reads)
            # Check chained prep inputs still remain in prep_set
            bad_chain = any((r in inloop_written) and (r not in g2s_bufs) and (r not in active_outs) for r in inf.reads)
            # Check output is actually read by Consumer or another prep op
            other_prep_reads = set().union(*(infos[q].reads for q in prep_set if q != pid)) if len(prep_set) > 1 else set()
            unused_out = (out_b not in cons_reads) and (out_b not in other_prep_reads)
            if bad_shared_raw or bad_chain or unused_out:
                prep_set.remove(pid)
                changed = True

    return [idx for idx in prep_indices if idx in prep_set]


def _lower_ws_schedule(
    prim_func: Any,
    pipeline: PipelinePlan,
    reg_profile: tuple[int, int] | None = None,
) -> Any | None:
    """Lower WS `PipelinePlan` into typed `T.WSSchedule` with:
    - Dependency-safe `issue_prio` Consumer ordering + exact `first_use` wait & `Early_Release`;
    - Consumer `first_use` urgency Producer ordering;
    - Optional Producer Data-Prep Offload (`producer_unified` 4-warp Async-First OR `producer_split` 3-Role WG0).
    """
    import tilelang.language as T
    from tvm import tirx

    root = _find_root_sblock(prim_func)
    if root is None or has_inloop_global_to_frag_copy(prim_func):
        return None

    global_names = {str(b.name) for b in prim_func.buffer_map.values()}
    allocs = {str(b.name): b for b in root.alloc_buffers}
    shared_names = {bn for bn, b in allocs.items() if "shared" in str(b.scope())}

    stmts = list(root.body.seq) if isinstance(root.body, tirx.SeqStmt) else [root.body]
    pipelined_idxs = [
        idx for idx, st in enumerate(stmts)
        if isinstance(st, tirx.For) and st.annotations and "num_stages" in st.annotations
    ]
    if len(pipelined_idxs) != 1:
        return None
    loop_idx = pipelined_idxs[0]
    k_for = stmts[loop_idx]
    body_stmts = list(k_for.body.seq) if isinstance(k_for.body, tirx.SeqStmt) else [k_for.body]
    infos = [_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts]

    root_touched_bufs: set[str] = set()
    for idx, st in enumerate(stmts):
        if idx != loop_idx:
            root_touched_bufs.update(_collect_used_buffer_names(st))

    depth_by_buf: dict[str, int] = {}
    early_by_buf: dict[str, bool] = {}
    for se in pipeline.sync_edges:
        bn = se.get("buf_name", "")
        if bn:
            depth_by_buf[bn] = int(se.get("depth", pipeline.num_stages))
            early_by_buf[bn] = bool(se.get("early_release", True))

    # Identify G2S Producer loads (reject duplicate target buffer in one iter)
    g2s_indices: list[int] = []
    g2s_buf_to_idx: dict[str, int] = {}
    for j, inf in enumerate(infos):
        if inf.kind == "g2s" and inf.g2s_dst:
            if inf.g2s_dst in g2s_buf_to_idx:
                return None
            g2s_buf_to_idx[inf.g2s_dst] = j
            g2s_indices.append(j)
    if not g2s_indices:
        return None

    # Determine effective prep_mode and offloadable prep ops
    eff_mode = pipeline.prep_mode if pipeline.prep_mode in ("consumer", "producer_unified", "producer_split") else "consumer"
    prep_indices: list[int] = []
    if eff_mode in ("producer_unified", "producer_split"):
        prep_indices = _detect_tir_prep_ops(infos, g2s_indices, shared_names, root_touched_bufs)
        if not prep_indices:
            eff_mode = "consumer"

    g2s_set = set(g2s_indices)
    prep_set = set(prep_indices)
    cons_orig_indices = [j for j in range(len(body_stmts)) if j not in g2s_set and j not in prep_set]
    if not cons_orig_indices:
        return None

    # Tag every loop-body statement with a unique WSID
    op_ids: dict[int, str] = {}
    tagged_body: list[Any] = []
    for j, bst in enumerate(body_stmts):
        if j in g2s_set:
            oid = f"lp_prod_{j}_{infos[j].g2s_dst}"
        elif j in prep_set:
            oid = f"lp_prep_{j}_{next(iter(infos[j].writes))}"
        else:
            oid = f"lp_cons_{j}"
        op_ids[j] = oid
        tagged_body.append(_tag_ws_stmt(bst, oid))

    # Classify Producer-owned buffers vs Consumer-facing pipeline buffers
    prep_reads_all: set[str] = set().union(*(infos[p].reads for p in prep_indices)) if prep_indices else set()
    prep_outs_all: set[str] = {next(iter(infos[p].writes)) for p in prep_indices}
    raw_prep_g2s = [j for j in g2s_indices if infos[j].g2s_dst in prep_reads_all]
    direct_g2s = [j for j in g2s_indices if infos[j].g2s_dst not in prep_reads_all]

    # Guard: ROOT statements must not touch any Producer/Prep-owned pipeline buffer
    owned_pipe_bufs = {infos[j].g2s_dst for j in g2s_indices if infos[j].g2s_dst} | prep_outs_all
    if root_touched_bufs & owned_pipe_bufs:
        return None

    # Determine Consumer-facing piped buffers: direct G2S buffers + prep output buffers actually read by Consumer
    cons_reads_all: set[str] = set().union(*(infos[c].reads for c in cons_orig_indices))
    cons_piped_bufs: list[str] = []
    for j in direct_g2s:
        b = infos[j].g2s_dst
        if b is None or b not in cons_reads_all:
            return None
        cons_piped_bufs.append(b)
    prep_cons_outs: list[str] = []
    for p in prep_indices:
        ob = next(iter(infos[p].writes))
        if ob in cons_reads_all:
            prep_cons_outs.append(ob)
            cons_piped_bufs.append(ob)
    if not cons_piped_bufs:
        return None

    # --- Step 1: Dependency-Safe `issue_prio` Reordering of Consumer Statements ---
    cons_infos = [infos[j] for j in cons_orig_indices]
    # Pre-detect early-release last consumers on original Consumer order to boost their priority
    init_last: dict[str, int] = {}
    for c_i, cinf in enumerate(cons_infos):
        for pb in cons_piped_bufs:
            if pb in cinf.reads:
                init_last[pb] = c_i
    early_last_cidxs = {ci for pb, ci in init_last.items() if ci < len(cons_infos) - 1}

    def _prio_cons(ci: int) -> tuple[int, int]:
        inf = cons_infos[ci]
        if inf.kind == "gemm":
            return (3, 0)
        if ci in early_last_cidxs:
            return (2, 0)
        if inf.kind in ("parallel", "smem_copy", "reduce"):
            return (1, 0)
        return (0, 0)

    cons_sched_rel = _schedule_tir_stmts(cons_infos, _prio_cons)
    cons_sched = [cons_orig_indices[r] for r in cons_sched_rel]

    # Exact first_use & last_use on the SCHEDULED Consumer sequence!
    first_use: dict[str, int] = {}
    last_use: dict[str, int] = {}
    for c_pos, orig_j in enumerate(cons_sched):
        rset = infos[orig_j].reads
        for pb in cons_piped_bufs:
            if pb in rset:
                first_use.setdefault(pb, c_pos)
                last_use[pb] = c_pos
    if any(pb not in first_use for pb in cons_piped_bufs):
        return None

    cons_body: list[Any] = []
    for c_pos, orig_j in enumerate(cons_sched):
        for pb in cons_piped_bufs:
            if first_use[pb] == c_pos:
                cons_body.append(T.WSSync.consumer_wait(f"pipe_{pb}", stage=0))
        cons_body.append(op_ids[orig_j])
        for pb in cons_piped_bufs:
            use_early = early_by_buf.get(pb, True)
            rel_pos = last_use[pb] if use_early else (len(cons_sched) - 1)
            if rel_pos == c_pos:
                cons_body.append(T.WSSync.consumer_release(f"pipe_{pb}", stage=0))

    # --- Step 2: Tag ROOT Statements ---
    loop_id = "lp_loop_k"
    new_root_stmts: list[Any] = []
    cons_root_ops: list[str] = []
    for idx, st in enumerate(stmts):
        if idx == loop_idx:
            anns = {k: v for k, v in k_for.annotations.items() if k != "num_stages"}
            anns[T.WSID] = loop_id
            new_for = tirx.For(
                k_for.loop_var, k_for.min, k_for.extent, k_for.kind,
                tirx.SeqStmt(tagged_body), k_for.thread_binding, anns,
            )
            new_root_stmts.append(new_for)
            cons_root_ops.append(loop_id)
        else:
            oid = f"lp_root_{idx}"
            new_root_stmts.append(_tag_ws_stmt(st, oid))
            cons_root_ops.append(oid)

    # --- Step 3: Warp Allocation & Register-File Safe Profiles ---
    block_threads = 128
    if root.annotations and "tl.launch_threads" in root.annotations and root.annotations["tl.launch_threads"]:
        block_threads = max(32, _as_int(root.annotations["tl.launch_threads"][0], 128))
    cons_warps = max(4, ((block_threads // 32) + 3) // 4 * 4)
    total_warps = 4 + cons_warps
    if reg_profile is not None:
        prod_nreg, cons_nreg = reg_profile
    else:
        prod_nreg = 40
        max_safe_cons = ((64512 - 128 * prod_nreg) // (cons_warps * 32)) // 8 * 8
        cons_nreg = min(232, max(32, max_safe_cons))

    # --- Step 4: Build Role Bodies & Pipelines per `eff_mode` ---
    ws_pipelines: list[Any] = []
    for pb in cons_piped_bufs:
        depth = max(2, depth_by_buf.get(pb, pipeline.num_stages))
        ws_pipelines.append(T.WSPipeline(f"pipe_{pb}", [allocs[pb]], depth=depth))

    if eff_mode == "consumer":
        # Producer (1 warp: 0..1) issues TMA loads strictly in Consumer `first_use` urgency order!
        ordered_g2s = sorted(direct_g2s, key=lambda j: (first_use[infos[j].g2s_dst], j))
        prod_body: list[Any] = []
        for j in ordered_g2s:
            pb = infos[j].g2s_dst
            pname = f"pipe_{pb}"
            prod_body.extend([
                T.WSSync.producer_acquire(pname, stage=0),
                op_ids[j],
                T.WSSync.producer_commit(pname, stage=0),
            ])
        roles = [
            T.WSRole("Producer", warps_lo=0, warps_hi=1, max_nreg=int(prod_nreg)),
            T.WSRole("Consumer", warps_lo=4, warps_hi=4 + cons_warps, max_nreg=int(cons_nreg)),
        ]
        loop_scope_map = {"Producer": prod_body, "Consumer": cons_body}
        root_scope_map = {"Producer": [loop_id], "Consumer": cons_root_ops}

    elif eff_mode == "producer_unified":
        # Defense A: 4-warp WG0 (`0..4`) with Async-First Two-Phase Order!
        # Phase 1: Issue ALL non-blocking direct Consumer TMAs FIRST (ordered by Consumer `first_use`)
        # Phase 2: Run exclusive raw TMA loads (V=1 private SMEM!) + 128-thread Prep -> commit `pipe_out`
        ordered_direct = sorted(direct_g2s, key=lambda j: (first_use[infos[j].g2s_dst], j))
        prod_body = []
        for j in ordered_direct:
            pb = infos[j].g2s_dst
            pname = f"pipe_{pb}"
            prod_body.extend([
                T.WSSync.producer_acquire(pname, stage=0),
                op_ids[j],
                T.WSSync.producer_commit(pname, stage=0),
            ])
        # Schedule prep ops in dependency order prioritized by earliest Consumer `first_use` of their outputs
        prep_infos = [infos[p] for p in prep_indices]
        prep_order_rel = _schedule_tir_stmts(
            prep_infos,
            lambda pi: (-first_use.get(next(iter(prep_infos[pi].writes)), 10**6),),
        )
        ordered_prep = [prep_indices[r] for r in prep_order_rel]
        emitted_raw: set[int] = set()
        for p in ordered_prep:
            ob = next(iter(infos[p].writes))
            is_cons_out = ob in prep_cons_outs
            if is_cons_out:
                prod_body.append(T.WSSync.producer_acquire(f"pipe_{ob}", stage=0))
            for r in sorted(infos[p].reads):
                rj = g2s_buf_to_idx.get(r)
                if rj is not None and rj in raw_prep_g2s and rj not in emitted_raw:
                    prod_body.append(op_ids[rj])
                    emitted_raw.add(rj)
            prod_body.append(op_ids[p])
            if is_cons_out:
                prod_body.append(T.WSSync.producer_commit(f"pipe_{ob}", stage=0))

        roles = [
            T.WSRole("Producer", warps_lo=0, warps_hi=4, max_nreg=int(prod_nreg)),
            T.WSRole("Consumer", warps_lo=4, warps_hi=4 + cons_warps, max_nreg=int(cons_nreg)),
        ]
        loop_scope_map = {"Producer": prod_body, "Consumer": cons_body}
        root_scope_map = {"Producer": [loop_id], "Consumer": cons_root_ops}

    else:  # eff_mode == "producer_split"
        # Defense B: 3-Role Split-WG0 (`Load 0..1` pure non-blocking TMA + `Prep 2..4` 64t SMEM prep + `Consumer 4..`)
        for rj in raw_prep_g2s:
            rb = infos[rj].g2s_dst
            ws_pipelines.append(T.WSPipeline(f"pipe_{rb}", [allocs[rb]], depth=2))

        prep_infos = [infos[p] for p in prep_indices]
        prep_order_rel = _schedule_tir_stmts(
            prep_infos,
            lambda pi: (-first_use.get(next(iter(prep_infos[pi].writes)), 10**6),),
        )
        ordered_prep = [prep_indices[r] for r in prep_order_rel]

        # Propagate downstream Consumer `first_use` rank back to raw prep loads so `Load` starts them early
        raw_urgency: dict[str, int] = {}
        for p in ordered_prep:
            ob = next(iter(infos[p].writes))
            u_rank = first_use.get(ob, 10**6)
            for r in infos[p].reads:
                if r in g2s_buf_to_idx:
                    raw_urgency[r] = min(raw_urgency.get(r, 10**6), u_rank)

        raw_set = set(raw_prep_g2s)
        ordered_all_g2s = sorted(
            g2s_indices,
            key=lambda j: (
                raw_urgency.get(infos[j].g2s_dst, first_use.get(infos[j].g2s_dst, 10**6)),
                0 if j in raw_set else 1,  # Start prep raw loads slightly earlier when tied to hide prep latency
                j,
            ),
        )
        load_body: list[Any] = []
        for j in ordered_all_g2s:
            bn = infos[j].g2s_dst
            pname = f"pipe_{bn}"
            load_body.extend([
                T.WSSync.producer_acquire(pname, stage=0),
                op_ids[j],
                T.WSSync.producer_commit(pname, stage=0),
            ])

        # Build Prep role body: exact first_use wait & last_use release on `pipe_{rb}`, acquire/commit on `pipe_{ob}`
        raw_bufs = [infos[rj].g2s_dst for rj in raw_prep_g2s if infos[rj].g2s_dst]
        prep_first: dict[str, int] = {}
        prep_last: dict[str, int] = {}
        for p_pos, p_idx in enumerate(ordered_prep):
            for rb in raw_bufs:
                if rb in infos[p_idx].reads:
                    prep_first.setdefault(rb, p_pos)
                    prep_last[rb] = p_pos

        prep_body: list[Any] = []
        for p_pos, p_idx in enumerate(ordered_prep):
            ob = next(iter(infos[p_idx].writes))
            is_cons_out = ob in prep_cons_outs
            for rb in raw_bufs:
                if prep_first.get(rb) == p_pos:
                    prep_body.append(T.WSSync.consumer_wait(f"pipe_{rb}", stage=0))
            if is_cons_out:
                prep_body.append(T.WSSync.producer_acquire(f"pipe_{ob}", stage=0))
            prep_body.append(op_ids[p_idx])
            if is_cons_out:
                prep_body.append(T.WSSync.producer_commit(f"pipe_{ob}", stage=0))
            for rb in raw_bufs:
                if prep_last.get(rb) == p_pos:
                    prep_body.append(T.WSSync.consumer_release(f"pipe_{rb}", stage=0))

        roles = [
            T.WSRole("Load", warps_lo=0, warps_hi=1, max_nreg=int(prod_nreg)),
            T.WSRole("Prep", warps_lo=2, warps_hi=4, max_nreg=int(prod_nreg)),
            T.WSRole("Consumer", warps_lo=4, warps_hi=4 + cons_warps, max_nreg=int(cons_nreg)),
        ]
        loop_scope_map = {"Load": load_body, "Prep": prep_body, "Consumer": cons_body}
        root_scope_map = {"Load": [loop_id], "Prep": [loop_id], "Consumer": cons_root_ops}

    sched = T.WSSchedule(
        num_warps=total_warps,
        roles=roles,
        pipelines=ws_pipelines,
        scopes=[
            T.WSScope(loop_id, loop_scope_map),
            T.WSScope(T.WSScope.ROOT, root_scope_map),
        ],
    )
    return _update_root_sblock(
        prim_func,
        new_root_body=tirx.SeqStmt(new_root_stmts),
        extra_annotations={"tl.ws_schedule": sched},
    )


def lower_tilelang_pipeline_plan(
    prim_func: Any,
    pipeline: PipelinePlan,
    *,
    reg_profile: tuple[int, int] | None = None,
    arch: Any | None = None,
) -> tuple[Any, bool]:
    """Lower `pipeline` onto `prim_func`. Returns `(new_prim_func, used_explicit_ws_schedule)`."""
    arch_no_ws = arch is not None and (not getattr(arch, "supports_ws", True))
    if (not pipeline.warp_specialize) or arch_no_ws:
        # On non-WS architectures (e.g. Ampere SM80), at s >= 3 TileLang's native PipelinePlanning
        # emits full S-stage in-flight cp.async prefetch + per-buffer early release, beating uniform
        # stage [0, S-1] by 3-8%, while s == 2 keeps compact 1G lowering to minimize reg pressure/spills.
        if arch_no_ws and pipeline.num_stages >= 3:
            return _rewrite_num_stages(prim_func, pipeline.num_stages), False
        return _lower_1group_pipeline(prim_func, pipeline), False

    if pipeline.sync_edges or reg_profile is not None or pipeline.prep_mode != "consumer":
        ws_pf = _lower_ws_schedule(prim_func, pipeline, reg_profile=reg_profile)
        if ws_pf is not None:
            return ws_pf, True

    return _rewrite_num_stages(prim_func, pipeline.num_stages), False
