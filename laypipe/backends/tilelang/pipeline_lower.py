"""TileLang Zero-Intrusion Fine-Grained Pipeline Lowering (`pipeline_lower.py`, 0 lines of TileLang C++ edits).

Deterministically lowers a LayPipe `PipelinePlan` onto a layout-lowered TileLang `PrimFunc`:
1. Sub-K Micro-Pipelining (`k_sub_stages in {2, 4}`): slices `T.Parallel(dequant/gate) -> T.gemm` along K
   into `BK // k_sub` sub-tiles with double-buffered fragments + Hopper async `T.wgmma_gemm` / `T.wait_wgmma`.
2. Hopper Multi-GEMM Async WGMMA Overlap (`async_wgmma_overlap=True`): lowers eligible `T.gemm` pairs into
   `T.wgmma_gemm` with deferred `T.wait_wgmma(0)` so intervening ALU (`dequant Wu`) or back-to-back WGMMAs
   (`Q@K + Qpe@Kpe`) execute concurrently in Hopper's async tensor-core pipeline.
3. 1-Group (`warp_specialize=False`): dependency-safe `issue_prio` ordering + per-buffer `last_use` immediate
   prefetch (`tl_pipelined_num_stages` + `tl_pipeline_stage` + `tl_pipeline_order`) matching/beating upstream
   TileLang `PipelinePlanning`.
4. Fine-Grained WS (`warp_specialize=True`) via typed `T.WSSchedule` for upstream C++ `MaterializeWSSchedule()`:
   - Arbitrary Cliff-Constrained Knapsack per-buffer depths (`T.WSPipeline(..., depth=V_b)`)
   - Dynamic `setmaxnreg` profiles (`T.WSRole(..., max_nreg=...)`)
   - `prep_mode`: `"consumer"`, `"producer_unified"`, `"producer_split"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from laypipe.backends.tilelang.lower import (
    _as_int,
    _collect_used_buffer_names,
    _find_root_sblock,
    _make_region,
    _region_buf_name,
    _tir_dtype_bits,
    _update_root_sblock,
    has_inloop_global_to_frag_copy,
)
from laypipe.core.ir import PipelinePlan


# ---------------------------------------------------------------------------
# 1. Exact TIR Statement R/W Analysis & Dependency-Safe Priority Scheduling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _StmtInfo:
    kind: str                 # "g2s" | "gemm" | "wgmma_async" | "wait_wgmma" | "reduce" | "parallel" | "smem_copy" | "fill" | "other"
    reads: frozenset[str]
    writes: frozenset[str]
    opaque: bool
    g2s_dst: str | None = None
    wait_pending: int = 0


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

        if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py", "tl.tileop.wgmma_gemm", "tl.wgmma_gemm") and len(args) >= 3:
            ra, rb, rc = _region_buf_name(args[0]), _region_buf_name(args[1]), _region_buf_name(args[2])
            clear_accum = bool(_as_int(args[9], 0)) if len(args) > 9 else False
            reads = {b for b in (ra, rb) if b}
            if rc and not clear_accum:
                reads.add(rc)
            writes = {rc} if rc else set()
            kind = "wgmma_async" if "wgmma_gemm" in op else "gemm"
            return _StmtInfo(kind, frozenset(reads), frozenset(writes), False)

        if op in ("tl.wait_wgmma", "tl.warpgroup_wait"):
            wp = _as_int(args[0], 0) if len(args) >= 1 else 0
            return _StmtInfo("wait_wgmma", frozenset(), frozenset(), False, wait_pending=max(0, wp))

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

    used = _collect_used_buffer_names(stmt)
    return _StmtInfo("other", frozenset(used), frozenset(used), True)


def _propagate_async_wgmma_deps(infos: list[_StmtInfo]) -> list[_StmtInfo]:
    """Attach all in-flight `wgmma_async` buffer reads/writes onto their matching `wait_wgmma` drain points.

    Guarantees that:
    - Kahn scheduling NEVER moves a `wait_wgmma` before its `wgmma_async` producers or after a consumer of `C`;
    - Partial drains (`wait_wgmma(n)` with `n > 0`, e.g., `k_sub == 4`) retain the newest `n` in-flight WGMMAs
      until `wait_wgmma(0)` completely drains the pipeline;
    - `last_use` / `Early_Release` NEVER releases an SMEM operand buffer before `wait_wgmma(0)` completes!
    """
    if not any(inf.kind in ("wgmma_async", "wait_wgmma") for inf in infos):
        return infos
    out: list[_StmtInfo] = []
    inflight_queue: list[tuple[frozenset[str], frozenset[str]]] = []
    for inf in infos:
        if inf.kind == "wgmma_async":
            inflight_queue.append((inf.reads, inf.writes))
            out.append(inf)
        elif inf.kind == "wait_wgmma":
            n_keep = min(len(inflight_queue), max(0, int(inf.wait_pending)))
            all_r = frozenset().union(*(r for r, _ in inflight_queue)) if inflight_queue else frozenset()
            all_w = frozenset().union(*(w for _, w in inflight_queue)) if inflight_queue else frozenset()
            out.append(_StmtInfo("wait_wgmma", all_r, all_w, False, wait_pending=inf.wait_pending))
            inflight_queue = inflight_queue[len(inflight_queue) - n_keep:] if n_keep > 0 else []
        else:
            out.append(inf)
    return out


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
# 2. Sub-K Micro-Pipelining & Hopper Async WGMMA Overlap TIR Transforms
# ---------------------------------------------------------------------------

def _make_wgmma_call_from_gemm(
    gemm_call: Any,
    *,
    a_reg: Any = None,
    b_reg: Any = None,
    k_val: int | None = None,
    clear_accum: bool | None = None,
    use_async: bool = True,
) -> Any:
    """Clone a `tl.tileop.gemm` call into `tl.tileop.wgmma_gemm` (or `tl.tileop.gemm`) with exact 13-slot protocol."""
    from tvm import tirx

    args = list(gemm_call.args)
    if a_reg is not None:
        args[0] = a_reg
    if b_reg is not None:
        args[1] = b_reg
    if k_val is not None and len(args) > 7:
        args[7] = tirx.IntImm("int32", int(k_val))
    if clear_accum is not None and len(args) > 9:
        args[9] = tirx.IntImm("bool", 1 if clear_accum else 0)
        # Update C region access_mask (`2`=w when clear_accum, `3`=rw when accumulating)
        c_reg = args[2]
        if isinstance(c_reg, tirx.Call) and len(c_reg.args) >= 2 and isinstance(c_reg.args[0], tirx.BufferLoad):
            c_load = c_reg.args[0]
            args[2] = _make_region(c_load.buffer, 2 if clear_accum else 3, list(c_load.indices), list(c_reg.args[2:]))
    op_name = "tl.tileop.wgmma_gemm" if use_async else str(gemm_call.op.name)
    anns = dict(gemm_call.annotations) if getattr(gemm_call, "annotations", None) else {}
    if use_async:
        anns["wg_wait"] = tirx.IntImm("int32", -1)
    return tirx.Evaluate(tirx.Call(gemm_call.dtype, tirx.op.Op.get(op_name), args, anns))


def _make_wait_wgmma_stmt(num_pending: int = 0) -> Any:
    from tvm import tirx

    return tirx.Evaluate(
        tirx.call_intrin("handle", tirx.op.Op.get("tl.wait_wgmma"), tirx.IntImm("int32", int(num_pending)))
    )


def _slice_region_axis(region_call: Any, axis: int, start_offset: int, length: int) -> Any:
    """Slice a `tl.region(BufferLoad(buf, indices), access_mask, *extents)` along `axis`."""
    from tvm import tirx

    load = region_call.args[0]
    mask = _as_int(region_call.args[1], 1)
    indices = list(load.indices)
    extents = list(region_call.args[2:])
    if axis < 0 or axis >= len(indices) or axis >= len(extents):
        return region_call
    indices[axis] = indices[axis] + tirx.IntImm(str(indices[axis].dtype), int(start_offset)) if start_offset != 0 else indices[axis]
    extents[axis] = tirx.IntImm("int32", int(length))
    return _make_region(load.buffer, mask, indices, extents)


def _apply_subk_micro_pipeline(
    prim_func: Any,
    k_sub: int,
    *,
    async_wgmma: bool = True,
    arch: Any | None = None,
) -> Any:
    """Rewrite in-loop `T.Parallel(M_w, BK) -> W_f; T.gemm(W_f, X_s, C_f)` into `k_sub`-way Sub-K micro-pipeline.

    - Shrinks intermediate register fragment `W_f` to `(M_w, BK // k_sub)` (double-buffered `W_f0`/`W_f1`
      when `async_wgmma=True` on Hopper so `dequant(ks+1)` executes concurrently with `WGMMA(ks)`!).
    - Preserves bit-exact GF(2) 128-bit `PrepackHBM` index expressions because `sub_k >= 16` is strip-aligned.
    - Returns `prim_func` unchanged if no eligible pre-GEMM fragment chain matches.
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import substitute

    if k_sub <= 1:
        return prim_func
    root = _find_root_sblock(prim_func)
    if root is None:
        return prim_func

    is_wgmma = arch is None or getattr(arch, "mma_isa", "wgmma") == "wgmma"
    use_async = bool(async_wgmma and is_wgmma)
    global_names = {str(b.name) for b in prim_func.buffer_map.values()}
    allocs = {str(b.name): b for b in root.alloc_buffers}
    shared_names = {bn for bn, b in allocs.items() if "shared" in str(b.scope())}
    frag_names = {bn for bn, b in allocs.items() if "fragment" in str(b.scope())}

    stmts = list(root.body.seq) if isinstance(root.body, tirx.SeqStmt) else [root.body]
    pipelined_idxs = [
        idx for idx, st in enumerate(stmts)
        if isinstance(st, tirx.For) and st.annotations and "num_stages" in st.annotations
    ]
    if len(pipelined_idxs) != 1:
        return prim_func
    loop_idx = pipelined_idxs[0]
    k_for = stmts[loop_idx]
    body_stmts = list(k_for.body.seq) if isinstance(k_for.body, tirx.SeqStmt) else [k_for.body]
    infos = [_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts]

    root_other_used: set[str] = set()
    for idx, st in enumerate(stmts):
        if idx != loop_idx:
            root_other_used.update(_collect_used_buffer_names(st))

    new_alloc_buffers = list(root.alloc_buffers)
    replaced_frags: set[str] = set()
    new_body_stmts: list[Any] = []
    changed = False
    i = 0
    while i < len(body_stmts):
        st = body_stmts[i]
        inf = infos[i]
        # Match adjacent `(T.Parallel writing 2D frag W_f, T.gemm(W_f, X_s, C_f))`
        if (
            i + 1 < len(body_stmts)
            and inf.kind == "parallel"
            and (not inf.opaque)
            and len(inf.writes) == 1
            and infos[i + 1].kind == "gemm"
        ):
            wf_name = next(iter(inf.writes))
            gemm_st = body_stmts[i + 1]
            gemm_call = gemm_st.value
            ra = _region_buf_name(gemm_call.args[0])
            rb = _region_buf_name(gemm_call.args[1])
            trans_a = bool(_as_int(gemm_call.args[3], 0)) if len(gemm_call.args) > 3 else False
            trans_b = bool(_as_int(gemm_call.args[4], 0)) if len(gemm_call.args) > 4 else False
            clear_acc = bool(_as_int(gemm_call.args[9], 0)) if len(gemm_call.args) > 9 else False

            # Check W_f is exclusively produced by st and consumed by gemm_st (never touched elsewhere!)
            other_uses = any(
                (wf_name in infos[j].reads or wf_name in infos[j].writes)
                for j in range(len(body_stmts))
                if j not in (i, i + 1)
            )
            # Check if `st` reads any 2D local.fragment (e.g. PrepackHBM `Wq_s_lp_f`).
            # On Hopper WS, slicing `W_f` to `(M_w, sub_k)` while leaving a full-`BK` fragment `F_mid`
            # unsliced triggers TileLang LayoutInference fragment-size mismatch! So we either slice the
            # immediately preceding `T.Parallel(M_w, BK) -> F_mid` TOGETHER with `W_f`, or skip Sub-K!
            frag_reads_2d = [
                r for r in inf.reads
                if r in frag_names and len(allocs[r].shape) == 2
            ]
            paired_prev_st: Any | None = None
            paired_mid_name: str | None = None
            paired_mid_buf: Any | None = None
            frag_chain_ok = True
            if frag_reads_2d:
                frag_chain_ok = False
                if len(frag_reads_2d) == 1 and new_body_stmts:
                    mid_name = frag_reads_2d[0]
                    cand_prev = new_body_stmts[-1]
                    cand_prev_inf = _analyze_tir_stmt(cand_prev, global_names, shared_names)
                    mid_other_uses = any(
                        (mid_name in infos[j].reads or mid_name in infos[j].writes)
                        for j in range(len(body_stmts))
                        if j not in (i - 1, i)
                    )
                    if (
                        i >= 1
                        and body_stmts[i - 1] is cand_prev
                        and cand_prev_inf.kind == "parallel"
                        and (not cand_prev_inf.opaque)
                        and cand_prev_inf.writes == {mid_name}
                        and mid_name not in root_other_used
                        and mid_name not in replaced_frags
                        and not mid_other_uses
                        and not any(r in frag_names and len(allocs[r].shape) == 2 for r in cand_prev_inf.reads)
                        and isinstance(cand_prev, tirx.For)
                        and isinstance(cand_prev.body, tirx.For)
                        and int(cand_prev.body.kind) == int(tirx.ForKind.PARALLEL)
                    ):
                        mb = allocs[mid_name]
                        if (
                            _as_int(mb.shape[0], 0) == _as_int(cand_prev.extent, -1)
                            and _as_int(mb.shape[1], 0) == _as_int(cand_prev.body.extent, -1)
                        ):
                            paired_prev_st = cand_prev
                            paired_mid_name = mid_name
                            paired_mid_buf = mb
                            frag_chain_ok = True

            wf_on_a = (ra == wf_name and rb in shared_names and not trans_a)
            wf_on_b = ((not is_wgmma) and rb == wf_name and ra in shared_names)

            if (
                frag_chain_ok
                and wf_name in frag_names
                and wf_name not in root_other_used
                and wf_name not in replaced_frags
                and not other_uses
                and (wf_on_a or wf_on_b)
                and isinstance(st, tirx.For)
                and isinstance(st.body, tirx.For)
                and int(st.body.kind) == int(tirx.ForKind.PARALLEL)
            ):
                wf_buf = allocs[wf_name]
                if len(wf_buf.shape) == 2:
                    d0 = _as_int(wf_buf.shape[0], 0)
                    d1 = _as_int(wf_buf.shape[1], 0)
                    ext0 = _as_int(st.extent, 0)
                    ext1 = _as_int(st.body.extent, 0)
                    # Determine which axis of `W_f` is the K contraction axis:
                    # - `wf_on_a` (`not trans_a`): shape `(M_w, BK)` -> K is axis 1
                    # - `wf_on_b`: shape `(N_w, BK)` if `trans_b` else `(BK, N_w)` -> K is axis 1 if `trans_b` else 0
                    k_axis_wf = (1 if trans_b else 0) if wf_on_b else 1
                    bk = d1 if k_axis_wf == 1 else d0
                    other_d = d0 if k_axis_wf == 1 else d1
                    op_bits = _tir_dtype_bits(str(wf_buf.dtype))
                    k_atom = max(16, 256 // max(8, op_bits))
                    mid_shape_ok = (
                        paired_mid_buf is None
                        or (_as_int(paired_mid_buf.shape[0], 0) == d0 and _as_int(paired_mid_buf.shape[1], 0) == d1)
                    )
                    if (
                        mid_shape_ok
                        and d0 == ext0
                        and d1 == ext1
                        and bk % k_sub == 0
                        and (bk // k_sub) >= k_atom
                    ):
                        sub_k = bk // k_sub
                        sub_shape_ints = (other_d, sub_k) if k_axis_wf == 1 else (sub_k, other_d)
                        sub_shape = [tirx.IntImm("int32", sub_shape_ints[0]), tirx.IntImm("int32", sub_shape_ints[1])]
                        if use_async:
                            wf0 = tirx.decl_buffer(
                                sub_shape, str(wf_buf.dtype), name=f"{wf_name}_sub0", scope=str(wf_buf.scope()),
                            )
                            wf1 = tirx.decl_buffer(
                                sub_shape, str(wf_buf.dtype), name=f"{wf_name}_sub1", scope=str(wf_buf.scope()),
                            )
                            sub_bufs = [wf0, wf1]
                        else:
                            wf0 = tirx.decl_buffer(
                                sub_shape, str(wf_buf.dtype), name=f"{wf_name}_sub", scope=str(wf_buf.scope()),
                            )
                            sub_bufs = [wf0]

                        mid_sub_buf: Any | None = None
                        if paired_mid_buf is not None and paired_mid_name is not None:
                            mid_sub_buf = tirx.decl_buffer(
                                sub_shape,
                                str(paired_mid_buf.dtype),
                                name=f"{paired_mid_name}_sub",
                                scope=str(paired_mid_buf.scope()),
                            )

                        from tvm.tirx.stmt_functor import ir_transform

                        def _slice_2d_parallel_stmt(
                            orig_outer: Any,
                            orig_buf_name: str,
                            tgt_buf: Any,
                            ks_idx: int,
                            mid_remap: tuple[str, Any] | None = None,
                        ) -> Any:
                            p_in = orig_outer.body
                            p_vi = orig_outer.loop_var
                            p_vj = p_in.loop_var
                            k_var = p_vj if k_axis_wf == 1 else p_vi
                            k_var_sub = tirx.Var(f"{k_var.name}_s{ks_idx}", str(k_var.dtype))
                            k_off = (
                                tirx.IntImm(str(k_var.dtype), ks_idx * sub_k) + k_var_sub
                                if ks_idx > 0 else k_var_sub
                            )
                            store_idx = [p_vi, k_var_sub] if k_axis_wf == 1 else [k_var_sub, p_vj]
                            raw_b = p_in.body

                            def _remap_mid_and_sub(stmt_node: Any) -> Any:
                                if mid_remap is not None:
                                    m_old, m_new = mid_remap

                                    def _rw_load(node: Any) -> Any:
                                        if isinstance(node, tirx.BufferLoad) and str(node.buffer.name) == m_old and len(node.indices) == 2:
                                            new_idx = (
                                                [node.indices[0], k_var_sub]
                                                if k_axis_wf == 1
                                                else [k_var_sub, node.indices[1]]
                                            )
                                            return tirx.BufferLoad(m_new, new_idx)
                                        return None

                                    stmt_node = ir_transform(stmt_node, None, _rw_load, ["tirx.BufferLoad"])
                                return substitute(stmt_node, {k_var: k_off})

                            if isinstance(raw_b, tirx.BufferStore) and str(raw_b.buffer.name) == orig_buf_name:
                                tmp_store = _remap_mid_and_sub(tirx.BufferStore(tgt_buf, raw_b.value, store_idx))
                                new_store = tirx.BufferStore(tgt_buf, tmp_store.value, store_idx)
                            else:
                                sub_b = _remap_mid_and_sub(raw_b)

                                def _fix_store(node: Any) -> Any:
                                    if isinstance(node, tirx.BufferStore) and str(node.buffer.name) == orig_buf_name:
                                        return tirx.BufferStore(tgt_buf, node.value, store_idx)
                                    return None

                                new_store = ir_transform(sub_b, None, _fix_store, ["tirx.BufferStore"])

                            if k_axis_wf == 1:
                                new_in = tirx.For(
                                    k_var_sub, tirx.IntImm("int32", 0), tirx.IntImm("int32", sub_k),
                                    tirx.ForKind.PARALLEL, new_store, p_in.thread_binding, p_in.annotations,
                                )
                                return tirx.For(
                                    p_vi, orig_outer.min, orig_outer.extent, tirx.ForKind.PARALLEL,
                                    new_in, orig_outer.thread_binding, orig_outer.annotations,
                                )
                            new_in = tirx.For(
                                p_vj, p_in.min, p_in.extent, tirx.ForKind.PARALLEL,
                                new_store, p_in.thread_binding, p_in.annotations,
                            )
                            return tirx.For(
                                k_var_sub, tirx.IntImm("int32", 0), tirx.IntImm("int32", sub_k),
                                tirx.ForKind.PARALLEL, new_in, orig_outer.thread_binding, orig_outer.annotations,
                            )

                        partner_k_axis = (0 if trans_a else 1) if wf_on_b else (1 if trans_b else 0)
                        emitted_sub: list[Any] = []
                        for ks in range(k_sub):
                            tgt_wf = sub_bufs[ks % len(sub_bufs)]
                            if paired_prev_st is not None and paired_mid_name is not None and mid_sub_buf is not None:
                                emitted_sub.append(
                                    _slice_2d_parallel_stmt(paired_prev_st, paired_mid_name, mid_sub_buf, ks)
                                )
                            emitted_sub.append(
                                _slice_2d_parallel_stmt(
                                    st, wf_name, tgt_wf, ks,
                                    mid_remap=(paired_mid_name, mid_sub_buf) if (paired_mid_name and mid_sub_buf is not None) else None,
                                )
                            )

                            wf_sub_reg = _make_region(
                                tgt_wf, 1,
                                [tirx.IntImm("int32", 0), tirx.IntImm("int32", 0)],
                                sub_shape,
                            )
                            if wf_on_a:
                                a_sub_reg = wf_sub_reg
                                b_sub_reg = _slice_region_axis(gemm_call.args[1], partner_k_axis, ks * sub_k, sub_k)
                            else:
                                a_sub_reg = _slice_region_axis(gemm_call.args[0], partner_k_axis, ks * sub_k, sub_k)
                                b_sub_reg = wf_sub_reg
                            emitted_sub.append(
                                _make_wgmma_call_from_gemm(
                                    gemm_call,
                                    a_reg=a_sub_reg,
                                    b_reg=b_sub_reg,
                                    k_val=sub_k,
                                    clear_accum=(clear_acc if ks == 0 else False),
                                    use_async=use_async,
                                )
                            )
                            if use_async and k_sub > len(sub_bufs) and 1 <= ks < k_sub - 1:
                                emitted_sub.append(_make_wait_wgmma_stmt(1))

                        if use_async:
                            emitted_sub.append(_make_wait_wgmma_stmt(0))

                        if paired_prev_st is not None and paired_mid_name is not None and mid_sub_buf is not None:
                            new_body_stmts.pop()
                            replaced_frags.add(paired_mid_name)
                            new_alloc_buffers = [b for b in new_alloc_buffers if str(b.name) != paired_mid_name] + [mid_sub_buf]
                        new_body_stmts.extend(emitted_sub)
                        replaced_frags.add(wf_name)
                        new_alloc_buffers = [b for b in new_alloc_buffers if str(b.name) != wf_name] + sub_bufs
                        changed = True
                        i += 2
                        continue

        new_body_stmts.append(st)
        i += 1

    if not changed:
        return prim_func

    new_k_for = tirx.For(
        k_for.loop_var, k_for.min, k_for.extent, k_for.kind,
        tirx.SeqStmt(new_body_stmts), k_for.thread_binding, k_for.annotations,
    )
    stmts[loop_idx] = new_k_for

    # Prune any stale Route B1 `layout_map` entry referencing the replaced full-K fragment `W_f`
    extra_anns: dict[str, Any] = {}
    if root.annotations and "layout_map" in root.annotations:
        old_lmap = root.annotations["layout_map"]
        filtered = {k: v for k, v in old_lmap.items() if str(getattr(k, "name", k)) not in replaced_frags}
        extra_anns["layout_map"] = filtered

    return _update_root_sblock(
        prim_func,
        new_alloc_buffers=new_alloc_buffers,
        new_root_body=tirx.SeqStmt(stmts) if len(stmts) > 1 else stmts[0],
        extra_annotations=extra_anns or None,
    )


def _apply_async_wgmma_overlap(prim_func: Any, arch: Any | None = None) -> Any:
    """Overlap Hopper multi-GEMM & intervening ALU (e.g., SwiGLU `WGMMA(Cg) || dequant(Wu)`,
    MLA `WGMMA(Q@K) + WGMMA(Qpe@Kpe)`) using `T.wgmma_gemm` + deferred `T.wait_wgmma(0)`.

    Strict safety invariant: drains `wait_wgmma(0)` strictly BEFORE any statement that reads an
    in-flight accumulator OR writes an in-flight input buffer, and at loop end before next iter.
    """
    from tvm import tirx

    if arch is not None and getattr(arch, "mma_isa", "wgmma") != "wgmma":
        return prim_func
    root = _find_root_sblock(prim_func)
    if root is None:
        return prim_func

    global_names = {str(b.name) for b in prim_func.buffer_map.values()}
    shared_names = {str(b.name) for b in root.alloc_buffers if "shared" in str(b.scope())}

    stmts = list(root.body.seq) if isinstance(root.body, tirx.SeqStmt) else [root.body]
    pipelined_idxs = [
        idx for idx, st in enumerate(stmts)
        if isinstance(st, tirx.For) and st.annotations and "num_stages" in st.annotations
    ]
    if len(pipelined_idxs) != 1:
        return prim_func
    loop_idx = pipelined_idxs[0]
    k_for = stmts[loop_idx]
    body_stmts = list(k_for.body.seq) if isinstance(k_for.body, tirx.SeqStmt) else [k_for.body]
    infos = [_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts]

    gemm_idxs = [idx for idx, inf in enumerate(infos) if inf.kind == "gemm"]
    if len(gemm_idxs) < 2:
        return prim_func

    # Walk loop body, converting `gemm` -> `wgmma_gemm` and deferring `wait_wgmma(0)` across
    # non-conflicting statements (such as `dequant(Wu)` or a second independent/accumulating `gemm`!).
    new_body: list[Any] = []
    inflight_reads: set[str] = set()
    inflight_writes: set[str] = set()
    inflight_count = 0
    overlapped_ops = 0

    for st, inf in zip(body_stmts, infos):
        if inflight_count > 0:
            # Check whether `st` can safely execute while previous `wgmma_gemm`s are in flight:
            # - Another `gemm` can queue into Hopper's FIFO WGMMA pipeline (even accumulating into the same `acc`
            #   if `clear_accum=False`, since WGMMA serializes same-acc updates in hardware!)
            # - Any non-gemm statement must NOT read `inflight_writes` and must NOT write `inflight_reads | inflight_writes`
            if inf.kind == "gemm":
                gemm_call = st.value
                clear_acc = bool(_as_int(gemm_call.args[9], 0)) if len(gemm_call.args) > 9 else False
                conflict = (
                    inf.opaque
                    or bool(inf.reads & inflight_writes and clear_acc)
                    or bool((inf.reads - inf.writes) & inflight_writes)
                )
            else:
                conflict = (
                    inf.opaque
                    or bool(inf.reads & inflight_writes)
                    or bool(inf.writes & (inflight_reads | inflight_writes))
                )
            if conflict:
                new_body.append(_make_wait_wgmma_stmt(0))
                inflight_reads.clear()
                inflight_writes.clear()
                inflight_count = 0
            else:
                overlapped_ops += 1

        if inf.kind == "gemm":
            new_body.append(_make_wgmma_call_from_gemm(st.value, use_async=True))
            inflight_reads.update(inf.reads)
            inflight_writes.update(inf.writes)
            inflight_count += 1
        else:
            new_body.append(st)

    if inflight_count > 0:
        new_body.append(_make_wait_wgmma_stmt(0))

    if overlapped_ops == 0:
        return prim_func

    stmts[loop_idx] = tirx.For(
        k_for.loop_var, k_for.min, k_for.extent, k_for.kind,
        tirx.SeqStmt(new_body), k_for.thread_binding, k_for.annotations,
    )
    return _update_root_sblock(
        prim_func,
        new_root_body=tirx.SeqStmt(stmts) if len(stmts) > 1 else stmts[0],
    )


# ---------------------------------------------------------------------------
# 3. 1-Group Lowering (Per-Buffer `last_use` Immediate Prefetch + `issue_prio`)
# ---------------------------------------------------------------------------

def _lower_1group_pipeline(prim_func: Any, pipeline: PipelinePlan) -> Any:
    """Lower 1-Group `PipelinePlan` into `tl_pipelined_num_stages` + `tl_pipeline_stage` + `tl_pipeline_order`.

    When `pipeline.per_buf_last_use_prefetch=True` and any G2S buffer finishes before the last compute op,
    places each G2S copy's pipeline order immediately after its `last_use` compute consumer (`stage=0`,
    compute `stage=S`) while preserving valid intra-iter RAW order in `SeqStmt` — matching & beating
    upstream TileLang `PipelinePlanning` on BOTH H100 and A100!
    """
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
        infos = _propagate_async_wgmma_deps([_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts])
        g2s_idxs = [idx for idx, inf in enumerate(infos) if inf.kind == "g2s"]
        comp_idxs = [idx for idx, inf in enumerate(infos) if inf.kind != "g2s"]
        if not (g2s_idxs and comp_idxs):
            anns = {k: v for k, v in node.annotations.items() if k != "num_stages"}
            return tirx.For(node.loop_var, node.min, node.extent, node.kind, node.body, node.thread_binding, anns)

        # Step 1: Dependency-safe `issue_prio` scheduling of compute statements
        comp_infos = [infos[idx] for idx in comp_idxs]

        def _prio_comp(ci: int) -> tuple[int, int]:
            inf = comp_infos[ci]
            if inf.kind in ("gemm", "wgmma_async"):
                return (2, 0)
            if inf.kind in ("parallel", "smem_copy", "reduce"):
                return (1, 0)
            return (0, 0)

        comp_rel_order = _schedule_tir_stmts(comp_infos, _prio_comp)
        comp_sched = [comp_idxs[r] for r in comp_rel_order]

        # Step 2: Compute exact `first_use` & `last_use` positions on the scheduled compute sequence
        first_use_comp: dict[str, int] = {}
        last_use_comp: dict[str, int] = {}
        for c_pos, orig_idx in enumerate(comp_sched):
            for r in infos[orig_idx].reads:
                first_use_comp.setdefault(r, c_pos)
                last_use_comp[r] = c_pos

        ordered_g2s = sorted(g2s_idxs, key=lambda idx: (first_use_comp.get(infos[idx].g2s_dst or "", 10**6), idx))

        # Keep SeqStmt in valid intra-iteration dependency order: [ordered_g2s..., comp_sched...]
        seq_orig_idxs = ordered_g2s + comp_sched
        sched_stmts = [body_stmts[idx] for idx in seq_orig_idxs]
        n_g2s = len(ordered_g2s)
        n_comp = len(comp_sched)
        n_total = len(sched_stmts)
        S = int(pipeline.num_stages)

        # Check whether any G2S buffer is early-released (last_use strictly before final compute op)
        has_early = any(
            last_use_comp.get(infos[idx].g2s_dst or "", n_comp - 1) < (n_comp - 1)
            for idx in ordered_g2s
        )

        if pipeline.per_buf_last_use_prefetch and has_early:
            # Per-buffer immediate prefetch after each buffer's `last_use` consumer (stage=0 for g2s, stage=S for compute).
            # Crucial Hopper Async-WGMMA rule: never wedge a G2S copy immediately BEFORE a `wgmma_async` launch
            # (which returns in ~4 cycles); instead defer the prefetch by 1 slot so WGMMA fires first and overlaps TMA!
            eff_lu: dict[int, int] = {}
            for g_pos, orig_g in enumerate(ordered_g2s):
                dst_b = infos[orig_g].g2s_dst or ""
                lu = last_use_comp.get(dst_b, n_comp - 1)
                while (
                    lu + 1 < n_comp
                    and infos[comp_sched[lu + 1]].kind == "wgmma_async"
                    and dst_b not in infos[comp_sched[lu + 1]].writes
                ):
                    lu += 1
                eff_lu[g_pos] = lu

            stages = [0] * n_g2s + [S] * n_comp
            orders = [0] * n_total
            ord_cursor = 0
            placed_g2s: set[int] = set()
            for c_pos in range(n_comp):
                orders[n_g2s + c_pos] = ord_cursor
                ord_cursor += 1
                for g_pos in range(n_g2s):
                    if g_pos in placed_g2s:
                        continue
                    if eff_lu[g_pos] == c_pos:
                        orders[g_pos] = ord_cursor
                        ord_cursor += 1
                        placed_g2s.add(g_pos)
            for g_pos in range(n_g2s):
                if g_pos not in placed_g2s:
                    orders[g_pos] = ord_cursor
                    ord_cursor += 1
        else:
            # All copies live until end of loop -> copies at front (stage 0), compute at stage (S - 1)
            stages = [0] * n_g2s + [max(0, S - 1)] * n_comp
            orders = list(range(n_total))

        anns = {k: v for k, v in node.annotations.items() if k != "num_stages"}
        anns["tl_pipelined_num_stages"] = tirx.IntImm("int32", S)
        anns["tl_pipeline_stage"] = [tirx.IntImm("int32", s) for s in stages]
        anns["tl_pipeline_order"] = [tirx.IntImm("int32", o) for o in orders]
        new_body = sched_stmts[0] if len(sched_stmts) == 1 else tirx.SeqStmt(sched_stmts)
        return tirx.For(node.loop_var, node.min, node.extent, node.kind, new_body, node.thread_binding, anns)

    new_body = ir_transform(root.body, None, _rw_for, ["tirx.For"])
    return _update_root_sblock(prim_func, new_root_body=new_body)


# ---------------------------------------------------------------------------
# 4. Fine-Grained WS Lowering (2-Role Consumer/Unified-Prep, 3-Role Split-WG0,
#    Knapsack Asymmetric Depths, Dynamic setmaxnreg & 2-WG Ping-Pong)
# ---------------------------------------------------------------------------

def _detect_tir_prep_ops(
    infos: list[_StmtInfo],
    g2s_indices: list[int],
    shared_names: set[str],
    root_touched_bufs: set[str],
) -> list[int]:
    """Identify TIR SMEM->SMEM prep statements safely offloadable into Producer WG0."""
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
            out_b = next(iter(infos[pid].writes))
            bad_shared_raw = any((r in g2s_bufs) and (r in cons_reads) for r in inf.reads)
            bad_chain = any((r in inloop_written) and (r not in g2s_bufs) and (r not in active_outs) for r in inf.reads)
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
    - Consumer `first_use` urgency Producer ordering + Cliff-Constrained Knapsack per-buffer depths;
    - Optional Producer Data-Prep Offload (`producer_unified` & `producer_split`);
    - Dynamic `setmaxnreg` register profiles (`reg_profile`).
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
    infos = _propagate_async_wgmma_deps([_analyze_tir_stmt(st, global_names, shared_names) for st in body_stmts])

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

    prep_reads_all: set[str] = set().union(*(infos[p].reads for p in prep_indices)) if prep_indices else set()
    prep_outs_all: set[str] = {next(iter(infos[p].writes)) for p in prep_indices}
    raw_prep_g2s = [j for j in g2s_indices if infos[j].g2s_dst in prep_reads_all]
    direct_g2s = [j for j in g2s_indices if infos[j].g2s_dst not in prep_reads_all]

    owned_pipe_bufs = {infos[j].g2s_dst for j in g2s_indices if infos[j].g2s_dst} | prep_outs_all
    if root_touched_bufs & owned_pipe_bufs:
        return None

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
    init_last: dict[str, int] = {}
    for c_i, cinf in enumerate(cons_infos):
        for pb in cons_piped_bufs:
            if pb in cinf.reads:
                init_last[pb] = c_i
    early_last_cidxs = {ci for pb, ci in init_last.items() if ci < len(cons_infos) - 1}

    def _prio_cons(ci: int) -> tuple[int, int]:
        inf = cons_infos[ci]
        if inf.kind in ("gemm", "wgmma_async"):
            return (3, 0)
        if ci in early_last_cidxs:
            return (2, 0)
        if inf.kind in ("parallel", "smem_copy", "reduce"):
            return (1, 0)
        return (0, 0)

    cons_sched_rel = _schedule_tir_stmts(cons_infos, _prio_cons)
    cons_sched = [cons_orig_indices[r] for r in cons_sched_rel]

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
        prod_nreg = max(24, (int(reg_profile[0]) // 8) * 8)
        cons_nreg = min(240, max(32, (int(reg_profile[1]) // 8) * 8))
        # Clamp strictly under 65536 CTA register budget
        max_safe = ((65536 - 128 * prod_nreg) // (cons_warps * 32)) // 8 * 8
        cons_nreg = min(cons_nreg, max(32, max_safe))
    else:
        # Pure TMA Producer needs only 24 regs (`warpgroup_reg_dealloc<24>` -> 240 regs for Consumer!),
        # whereas Producer Prep Offload (`producer_unified`/`producer_split`) runs ALU and keeps 40 regs.
        prod_nreg = 24 if eff_mode == "consumer" else 40
        max_safe_cons = ((64512 - 128 * prod_nreg) // (cons_warps * 32)) // 8 * 8
        cons_nreg = min(240 if eff_mode == "consumer" else 232, max(32, max_safe_cons))

    # --- Step 4: Build Role Bodies & Pipelines per `eff_mode` ---
    ws_pipelines: list[Any] = []
    for pb in cons_piped_bufs:
        depth = max(2, depth_by_buf.get(pb, pipeline.num_stages))
        ws_pipelines.append(T.WSPipeline(f"pipe_{pb}", [allocs[pb]], depth=depth))

    if eff_mode == "consumer":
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
        for rj in raw_prep_g2s:
            rb = infos[rj].g2s_dst
            ws_pipelines.append(T.WSPipeline(f"pipe_{rb}", [allocs[rb]], depth=2))

        prep_infos = [infos[p] for p in prep_indices]
        prep_order_rel = _schedule_tir_stmts(
            prep_infos,
            lambda pi: (-first_use.get(next(iter(prep_infos[pi].writes)), 10**6),),
        )
        ordered_prep = [prep_indices[r] for r in prep_order_rel]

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
                0 if j in raw_set else 1,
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
    work_pf = prim_func

    # Step 1: Apply Sub-K micro-pipelining OR Hopper multi-GEMM async WGMMA overlap before stage/WS lowering
    if pipeline.k_sub_stages > 1:
        work_pf = _apply_subk_micro_pipeline(
            work_pf,
            int(pipeline.k_sub_stages),
            async_wgmma=bool(pipeline.async_wgmma_overlap),
            arch=arch,
        )
    elif pipeline.async_wgmma_overlap:
        work_pf = _apply_async_wgmma_overlap(work_pf, arch=arch)

    arch_no_ws = arch is not None and (not getattr(arch, "supports_ws", True))
    if (not pipeline.warp_specialize) or arch_no_ws:
        if arch_no_ws and pipeline.num_stages >= 3 and not pipeline.per_buf_last_use_prefetch:
            return _rewrite_num_stages(work_pf, pipeline.num_stages), False
        return _lower_1group_pipeline(work_pf, pipeline), False

    if (
        pipeline.sync_edges
        or reg_profile is not None
        or pipeline.prep_mode != "consumer"
        or pipeline.k_sub_stages > 1
        or pipeline.async_wgmma_overlap
    ):
        ws_pf = _lower_ws_schedule(work_pf, pipeline, reg_profile=reg_profile)
        if ws_pf is not None:
            return ws_pf, True

    return _rewrite_num_stages(work_pf, pipeline.num_stages), False
