"""TileLang TIR -> LayPipe flat Graph extractor (Chapter 10.2 T2, pure Python, zero C++ build dep).

Normalizes a TileLang PrimFunc up to the golden hook point (right before WS/SWP/LayoutInference),
then extracts Nodes, Edges (with folded view_matrix & loop-carried back-edges), LoopInfo,
exact HbmBoundary (bit_strides, valid_shape, mutability), explicit SSA phi nodes for loop-carried
buffers, implicit broadcasts from T.parallel index expressions, and quantized linked_meta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from laypipe.core.ir import (
    ArchSpec,
    Edge,
    Graph,
    H100_SPEC,
    HbmBoundary,
    LoopInfo,
    Node,
    attach_linked_meta,
    axis_perm_view_matrix,
    build_hbm_bit_strides,
    compact_graph_ids,
)


# ---------------------------------------------------------------------------
# 1. TileLang non-destructive frontend normalization (golden hook point)
# ---------------------------------------------------------------------------

def normalize_tilelang_prim_func(prim_func: Any, arch: ArchSpec = H100_SPEC) -> Any:
    """Normalize a TileLang PrimFunc up to LayoutReducer / CanonicalizeLegacyReducer.

    Stops strictly BEFORE WarpSpecialization, PipelinePlanning, InjectSoftwarePipeline,
    and LayoutInference so LayPipe sees clean tile-level ops and owns full layout/pipeline control.
    Supports both upstream TileLang (CanonicalizeLegacyReducer) and rewrite/TileLang (LayoutReducer).
    """
    import tilelang
    from tvm import IRModule, tirx
    from tvm.target import Target

    arch_tag = "sm_90a" if "90" in arch.name or "h100" in arch.name.lower() else "sm_80"
    target = Target({"kind": "cuda", "arch": arch_tag})
    fn_name = str(prim_func.attrs.get("global_symbol", "main")) if prim_func.attrs else "main"
    mod = IRModule({fn_name: prim_func})

    mod = tirx.transform.BindTarget(target)(mod)
    if hasattr(tilelang.transform, "MaterializeKernelLaunch"):
        try:
            mod = tilelang.transform.MaterializeKernelLaunch(
                lower_thread_binding=True, default_threads=128
            )(mod)
        except TypeError:
            mod = tilelang.transform.MaterializeKernelLaunch()(mod)

    for pass_name in (
        "AddWrapperForSingleBufStore",
        "LegalizeNegativeIndex",
        "InjectAssumes",
        "Simplify",
        "CanonicalizeLegacyReducer",
        "LayoutReducer",
    ):
        pass_fn = getattr(tilelang.transform, pass_name, None)
        if pass_fn is not None:
            mod = pass_fn()(mod)
    return mod[fn_name]


# ---------------------------------------------------------------------------
# 2. Helper utilities for inspecting TVM TIR Buffers, Regions, and Exprs
# ---------------------------------------------------------------------------

def _as_int(expr: Any, default: int | None = None) -> int | None:
    if isinstance(expr, int):
        return expr
    val = getattr(expr, "value", None)
    if isinstance(val, (int, bool)):
        return int(val)
    return default


def _dtype_bits(dtype_obj: Any) -> tuple[str, int]:
    s = str(dtype_obj)
    bits = getattr(dtype_obj, "bits", None)
    lanes = getattr(dtype_obj, "lanes", 1)
    if bits is not None:
        return s, int(bits) * int(lanes)
    for token, b in (
        ("float32", 32), ("int32", 32), ("uint32", 32),
        ("float16", 16), ("bfloat16", 16), ("int16", 16), ("uint16", 16),
        ("float8", 8), ("e4m3", 8), ("e5m2", 8), ("int8", 8), ("uint8", 8),
        ("int4", 4), ("uint4", 4), ("float4", 4), ("e2m1", 4),
    ):
        if token in s:
            return s, b
    return s, 16


@dataclass
class _BufMeta:
    name: str
    scope: str
    dtype: str
    elem_bits: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    is_global: bool


def _inspect_buffer(buf: Any) -> _BufMeta:
    scope = str(buf.scope()) if callable(getattr(buf, "scope", None)) else str(getattr(buf, "scope", ""))
    is_global = scope in ("", "global")
    if is_global:
        scope = "global"
    dtype, elem_bits = _dtype_bits(buf.dtype)
    shape = tuple(v if (v := _as_int(d, None)) is not None else -1 for d in buf.shape)
    if getattr(buf, "strides", None) and len(buf.strides) == len(shape):
        strides = tuple(v if (v := _as_int(s, None)) is not None else -1 for s in buf.strides)
    else:
        # Row-major default strides when TIR omits explicit strides
        st = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            st[i] = st[i + 1] * max(1, shape[i + 1]) if shape[i + 1] > 0 and st[i + 1] > 0 else -1
        strides = tuple(st)
    return _BufMeta(
        name=str(buf.name),
        scope=scope,
        dtype=dtype,
        elem_bits=elem_bits,
        shape=shape,
        strides=strides,
        is_global=is_global,
    )


@dataclass
class _RegionRef:
    buf_name: str
    indices: tuple[Any, ...]
    extents: tuple[int, ...]


def _parse_region(expr: Any) -> _RegionRef | None:
    from tvm import tirx

    if isinstance(expr, tirx.Call) and str(expr.op.name) == "tl.region" and len(expr.args) >= 2:
        base = expr.args[0]
        if isinstance(base, tirx.BufferLoad):
            exts = tuple(v if (v := _as_int(a, None)) is not None else -1 for a in expr.args[2:])
            return _RegionRef(
                buf_name=str(base.buffer.name),
                indices=tuple(base.indices),
                extents=exts,
            )
    if isinstance(expr, tirx.BufferLoad):
        shape = tuple(v if (v := _as_int(d, None)) is not None else -1 for d in expr.buffer.shape)
        return _RegionRef(
            buf_name=str(expr.buffer.name),
            indices=tuple(expr.indices),
            extents=shape,
        )
    return None


def _active_tile_and_strides(
    reg: _RegionRef,
    bmeta: _BufMeta,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Squeeze unit extents from a global tl.region to get active tile shape, strides, and base_bytes."""
    active_shape: list[int] = []
    active_strides: list[int] = []
    base_elems = 0
    for idx_expr, ext, full_dim, stride in zip(
        reg.indices, reg.extents, bmeta.shape, bmeta.strides
    ):
        const_idx = _as_int(idx_expr, None)
        if const_idx is not None and const_idx > 0 and stride > 0:
            base_elems += const_idx * stride
        if ext == 1:
            continue
        active_shape.append(ext if ext > 0 else full_dim)
        active_strides.append(stride)
    if not active_shape:
        active_shape = [1]
        active_strides = [1]
    elem_bytes = bmeta.elem_bits // 8 if bmeta.elem_bits >= 8 else 0
    base_bytes = base_elems * elem_bytes if elem_bytes > 0 else (base_elems * bmeta.elem_bits) // 8
    return tuple(active_shape), tuple(active_strides), int(base_bytes)


def _collect_buffer_loads(expr: Any) -> list[tuple[str, tuple[Any, ...]]]:
    """Collect all (buffer_name, index_exprs) read inside a TIR expression."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    found: list[tuple[str, tuple[Any, ...]]] = []

    def _visit(node: Any) -> None:
        if isinstance(node, tirx.BufferLoad):
            found.append((str(node.buffer.name), tuple(node.indices)))

    post_order_visit(expr, _visit)
    return found


def _collect_vars_in_expr(expr: Any) -> set[str]:
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    names: set[str] = set()

    def _visit(node: Any) -> None:
        if isinstance(node, tirx.Var):
            names.add(str(node.name))

    post_order_visit(expr, _visit)
    return names


def _has_mask_or_guard(stmt: Any) -> bool:
    """Check whether a copy/load statement is wrapped in an IfThenElse or uses Select/predicate."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    found = False

    def _visit(node: Any) -> None:
        nonlocal found
        if isinstance(node, (tirx.IfThenElse, tirx.Select)):
            found = True

    post_order_visit(stmt, _visit)
    return found


def _detect_tir_causal_mask(expr: Any, dst_name: str, loop_vars: list[str], cur_temporal_var: str | None) -> dict[str, Any] | None:
    """Detect causal mask `T.if_then_else(q_off + i >= k * BK + j, acc_s[i, j] (* scale), -1e9)` inside a 2D Parallel loop."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    if len(loop_vars) != 2 or not cur_temporal_var:
        return None
    cond, t_val, f_val = None, None, None
    if isinstance(expr, tirx.Call) and str(expr.op.name) == "tirx.if_then_else" and len(expr.args) == 3:
        cond, t_val, f_val = expr.args[0], expr.args[1], expr.args[2]
    elif isinstance(expr, tirx.Select):
        cond, t_val, f_val = expr.condition, expr.true_value, expr.false_value
    if cond is None:
        return None

    def _reads_dst(e: Any) -> bool:
        found = [False]
        post_order_visit(e, lambda n: found.__setitem__(0, True) if (isinstance(n, tirx.BufferLoad) and str(n.buffer.name) == dst_name) else None)
        return found[0]

    t_is_self = _reads_dst(t_val)
    f_is_self = _reads_dst(f_val)
    if t_is_self and isinstance(f_val, (tirx.FloatImm, tirx.IntImm)):
        mask_val = float(f_val.value)
        invert = False
    elif f_is_self and isinstance(t_val, (tirx.FloatImm, tirx.IntImm)):
        mask_val = float(t_val.value)
        invert = True
    else:
        return None

    cmp_map = {tirx.GE: ">=", tirx.GT: ">", tirx.LE: "<=", tirx.LT: "<"}
    cmp_op = cmp_map.get(type(cond))
    if cmp_op is None:
        return None
    lv0, lv1 = loop_vars[0], loop_vars[1]
    a_vars = _collect_vars_in_expr(cond.a)
    b_vars = _collect_vars_in_expr(cond.b)
    inv_lr = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}
    neg_cmp = {">=": "<", "<": ">=", ">": "<=", "<=": ">"}
    if (lv0 in a_vars and lv1 not in a_vars) and (lv1 in b_vars and cur_temporal_var in b_vars):
        pass
    elif (lv0 in b_vars and lv1 not in b_vars) and (lv1 in a_vars and cur_temporal_var in a_vars):
        cmp_op = inv_lr[cmp_op]
    else:
        return None
    if invert:
        cmp_op = neg_cmp[cmp_op]
    if cmp_op not in (">=", ">"):
        return None
    return {"cmp": cmp_op, "mask_val": mask_val, "k_var": cur_temporal_var}


# ---------------------------------------------------------------------------
# 3. Pre-scan inside a temporal loop to discover true loop-carried buffers
# ---------------------------------------------------------------------------

def _scan_loop_carried_buffers(
    body_stmt: Any,
    defined_before: set[str],
    buffers: dict[str, _BufMeta],
) -> list[str]:
    """Find on-chip buffers that are defined before the loop, read before full overwrite, and written in loop."""
    from tvm import tirx

    read_before_write: set[str] = set()
    written_full: set[str] = set()
    written_any: set[str] = set()

    def _mark_read(bname: str) -> None:
        if bname in buffers and not buffers[bname].is_global and bname not in written_full:
            read_before_write.add(bname)

    def _mark_write(bname: str, full: bool = True) -> None:
        if bname in buffers and not buffers[bname].is_global:
            written_any.add(bname)
            if full:
                written_full.add(bname)

    def _walk(stmt: Any) -> None:
        if isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                _walk(s)
        elif isinstance(stmt, tirx.SBlockRealize):
            _walk(stmt.block.body)
        elif isinstance(stmt, tirx.SBlock):
            _walk(stmt.body)
        elif isinstance(stmt, tirx.IfThenElse):
            _walk(stmt.then_case)
            if stmt.else_case is not None:
                _walk(stmt.else_case)
        elif isinstance(stmt, tirx.For):
            if int(stmt.kind) == int(tirx.ForKind.PARALLEL):
                # Inspect reads before store inside parallel elementwise block
                _walk_parallel(stmt)
            else:
                _walk(stmt.body)
        elif isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            op = str(stmt.value.op.name)
            args = stmt.value.args
            if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                src, dst = _parse_region(args[0]), _parse_region(args[1])
                if src:
                    _mark_read(src.buf_name)
                if dst:
                    _mark_write(dst.buf_name, full=True)
            elif op in ("tl.tileop.fill", "tl.fill") and len(args) >= 1:
                dst = _parse_region(args[0])
                if dst:
                    _mark_write(dst.buf_name, full=True)
            elif op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 10:
                a, b, c = _parse_region(args[0]), _parse_region(args[1]), _parse_region(args[2])
                clear_accum = bool(_as_int(args[9], 0))
                if a:
                    _mark_read(a.buf_name)
                if b:
                    _mark_read(b.buf_name)
                if c:
                    if not clear_accum:
                        _mark_read(c.buf_name)
                    _mark_write(c.buf_name, full=clear_accum)
            elif op in ("tl.tileop.reduce", "tl.reduce") and len(args) >= 5:
                src, dst = _parse_region(args[0]), _parse_region(args[1])
                clear = bool(_as_int(args[4], 1))
                if src:
                    _mark_read(src.buf_name)
                if dst:
                    if not clear:
                        _mark_read(dst.buf_name)
                    _mark_write(dst.buf_name, full=clear)
        elif isinstance(stmt, tirx.BufferStore):
            for bname, _ in _collect_buffer_loads(stmt.value):
                _mark_read(bname)
            _mark_write(str(stmt.buffer.name), full=False)
        elif hasattr(stmt, "body"):
            _walk(stmt.body)

    def _walk_parallel(stmt: Any) -> None:
        if isinstance(stmt, tirx.For) and int(stmt.kind) == int(tirx.ForKind.PARALLEL):
            _walk_parallel(stmt.body)
        elif isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                _walk_parallel(s)
        elif isinstance(stmt, tirx.BufferStore):
            dst_name = str(stmt.buffer.name)
            for bname, _ in _collect_buffer_loads(stmt.value):
                _mark_read(bname)
            _mark_write(dst_name, full=True)
        elif isinstance(stmt, tirx.IfThenElse):
            _walk_parallel(stmt.then_case)
            if stmt.else_case is not None:
                _walk_parallel(stmt.else_case)
        elif hasattr(stmt, "body"):
            _walk_parallel(stmt.body)

    _walk(body_stmt)
    return sorted(defined_before & read_before_write & written_any)


# ---------------------------------------------------------------------------
# 4. Main extractor: TileLang PrimFunc -> LayPipe Graph
# ---------------------------------------------------------------------------

def extract_tilelang_graph(
    prim_func: Any,
    *,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec = H100_SPEC,
    normalize: bool = True,
) -> Graph:
    """Extract a clean LayPipe Graph from a TileLang PrimFunc (raw or normalized)."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    func = normalize_tilelang_prim_func(prim_func, arch) if normalize else prim_func
    fn_name = str(func.attrs.get("global_symbol", "tilelang_kernel")) if func.attrs else "tilelang_kernel"
    static_set = set(static_weights)

    # 1. Collect all buffers (global params + on-chip sblock allocations)
    buffers: dict[str, _BufMeta] = {}
    for _, buf in func.buffer_map.items():
        bm = _inspect_buffer(buf)
        buffers[bm.name] = bm

    def _collect_allocs(node: Any) -> None:
        if isinstance(node, tirx.SBlock):
            for buf in node.alloc_buffers:
                bm = _inspect_buffer(buf)
                buffers[bm.name] = bm
        elif isinstance(node, tirx.DeclBuffer):
            bm = _inspect_buffer(node.buffer)
            buffers.setdefault(bm.name, bm)

    post_order_visit(func.body, _collect_allocs)

    # 2. Mutable graph builder state
    nodes: dict[int, Node] = {}
    edges: dict[int, Edge] = {}
    loops: dict[int, LoopInfo] = {}
    writer_of: dict[str, int] = {}
    const_initialized: set[str] = set()
    # Track folded same-dtype on-chip copies for Module 6 lowering:
    # each record captures (src_buf, dst_buf, src_scope, dst_scope, loop_id, has_war_overwrite)
    folded_copies: list[dict[str, Any]] = []
    folded_src_overwritten: list[bool] = []
    active_folded_by_src: dict[str, list[int]] = {}
    active_folded_by_dst: dict[str, list[int]] = {}
    next_nid = 0

    def _note_buffer_read(bname: str) -> None:
        """If `bname` is a folded copy destination read AFTER its source was overwritten, mark WAR-protected."""
        for idx in active_folded_by_dst.get(bname, ()):
            if folded_src_overwritten[idx]:
                folded_copies[idx]["has_war_overwrite"] = True

    def _note_buffer_write(bname: str) -> None:
        """Record overwrite of `bname`: clobbers copies reading `bname`, retires copies targeting `bname`."""
        for idx in active_folded_by_src.pop(bname, ()):
            folded_src_overwritten[idx] = True
        active_folded_by_dst.pop(bname, None)
    next_eid = 0
    next_lid = 0
    loop_stack: list[int] = []
    seen_temporal_loop = False
    under_guard = False

    def cur_loop_id() -> int | None:
        return loop_stack[-1] if loop_stack else None

    def cur_phase() -> str:
        if loop_stack:
            return "in_loop"
        return "epilogue" if seen_temporal_loop else "prologue"

    def add_node(
        kind: str,
        name: str,
        *,
        shape: tuple[int, ...],
        dtype: str,
        elem_bits: int,
        contraction_axes: tuple[int, ...] = (),
        free_axes: tuple[int, ...] = (),
        hbm_boundary: HbmBoundary | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> Node:
        nonlocal next_nid
        nid = next_nid
        next_nid += 1
        n = Node(
            id=nid,
            kind=kind,
            name=name,
            loop_id=cur_loop_id(),
            phase=cur_phase(),
            shape=shape,
            dtype=dtype,
            elem_bits=elem_bits,
            contraction_axes=contraction_axes,
            free_axes=free_axes,
            hbm_boundary=hbm_boundary,
            attrs=dict(attrs or {}),
        )
        nodes[nid] = n
        return n

    def add_edge(
        src_op: int,
        dst_op: int,
        dst_port: str,
        *,
        shape: tuple[int, ...],
        dtype: str,
        elem_bits: int,
        view_perm: tuple[int, ...] | None = None,
        is_loop_carried: bool = False,
        buffer_name: str = "",
    ) -> Edge:
        nonlocal next_eid
        if buffer_name:
            _note_buffer_read(buffer_name)
        eid = next_eid
        next_eid += 1
        vm = None
        if view_perm is not None and view_perm != tuple(range(len(shape))):
            vm = axis_perm_view_matrix(shape, view_perm)
        e = Edge(
            id=eid,
            src_op=src_op,
            dst_op=dst_op,
            dst_port=dst_port,
            shape=shape,
            dtype=dtype,
            elem_bits=elem_bits,
            view_matrix=vm,
            view_perm=view_perm if (view_perm and view_perm != tuple(range(len(shape)))) else None,
            is_loop_carried=is_loop_carried,
            buffer_name=buffer_name,
        )
        edges[eid] = e
        return e

    def _emit_copy(args: Any, guarded: bool) -> None:
        src, dst = _parse_region(args[0]), _parse_region(args[1])
        if src is None or dst is None:
            return
        sb, db = buffers.get(src.buf_name), buffers.get(dst.buf_name)
        if sb is None or db is None:
            return

        if sb.is_global and not db.is_global:
            tile_shape, tile_strides, base_bytes = _active_tile_and_strides(src, sb)
            bit_strides = build_hbm_bit_strides(tile_shape, tile_strides, sb.elem_bits)
            mut = "static_weight" if sb.name in static_set else "dynamic"
            hb = HbmBoundary(
                tensor_name=sb.name,
                dtype=sb.dtype,
                elem_bits=sb.elem_bits,
                base_bytes=base_bytes,
                bit_strides=bit_strides,
                valid_shape=tile_shape,
                mutability=mut,
                has_mask=guarded,
            )
            n = add_node(
                "load",
                f"load_{sb.name}",
                shape=db.shape,
                dtype=db.dtype,
                elem_bits=db.elem_bits,
                free_axes=tuple(range(len(db.shape))),
                hbm_boundary=hb,
                attrs={"orig_dst_buf": db.name, "orig_scope": db.scope, "elem_strides": tile_strides},
            )
            _note_buffer_write(db.name)
            writer_of[db.name] = n.id
            const_initialized.discard(db.name)
            return

        if not sb.is_global and db.is_global:
            tile_shape, tile_strides, base_bytes = _active_tile_and_strides(dst, db)
            bit_strides = build_hbm_bit_strides(tile_shape, tile_strides, db.elem_bits)
            hb = HbmBoundary(
                tensor_name=db.name,
                dtype=db.dtype,
                elem_bits=db.elem_bits,
                base_bytes=base_bytes,
                bit_strides=bit_strides,
                valid_shape=tile_shape,
                mutability="output_abi",
                has_mask=guarded,
            )
            n = add_node(
                "store",
                f"store_{db.name}",
                shape=tile_shape,
                dtype=db.dtype,
                elem_bits=db.elem_bits,
                free_axes=tuple(range(len(tile_shape))),
                hbm_boundary=hb,
                attrs={"orig_src_buf": sb.name, "orig_scope": sb.scope, "elem_strides": tile_strides},
            )
            if sb.name in writer_of:
                add_edge(
                    writer_of[sb.name], n.id, "in",
                    shape=sb.shape, dtype=sb.dtype, elem_bits=sb.elem_bits,
                    buffer_name=sb.name,
                )
            return

        # On-chip copy:
        # 1) Same dtype & same shape (pure reg<->shared shell or variable rename) -> fold out completely!
        #    Record in `folded_copies` with WAR tracking so Module 6 knows whether it is an eliminable
        #    storage shell (has_war_overwrite=False) or a mandatory state backup (has_war_overwrite=True).
        if sb.dtype == db.dtype and sb.shape == db.shape:
            _note_buffer_read(sb.name)
            _note_buffer_write(db.name)
            rec_idx = len(folded_copies)
            folded_copies.append({
                "src_buf": sb.name,
                "dst_buf": db.name,
                "src_scope": sb.scope,
                "dst_scope": db.scope,
                "loop_id": cur_loop_id(),
                "has_war_overwrite": False,
            })
            folded_src_overwritten.append(False)
            active_folded_by_src.setdefault(sb.name, []).append(rec_idx)
            active_folded_by_dst.setdefault(db.name, []).append(rec_idx)
            if sb.name in writer_of:
                writer_of[db.name] = writer_of[sb.name]
                const_initialized.discard(db.name)
            elif sb.name in const_initialized:
                writer_of.pop(db.name, None)
                const_initialized.add(db.name)
            return

        # 2) Cross-dtype on-chip copy (e.g., fp32 -> fp16) -> keep pure compute `cast` node (scope-agnostic!)
        n = add_node(
            "cast",
            f"cast_{sb.name}_to_{db.dtype}",
            shape=db.shape,
            dtype=db.dtype,
            elem_bits=db.elem_bits,
            free_axes=tuple(range(len(db.shape))),
            attrs={
                "src_dtype": sb.dtype,
                "dst_dtype": db.dtype,
                "orig_src_scope": sb.scope,
                "orig_dst_buf": db.name,
                "orig_dst_scope": db.scope,
            },
        )
        if sb.name in writer_of:
            add_edge(
                writer_of[sb.name], n.id, "in",
                shape=sb.shape, dtype=sb.dtype, elem_bits=sb.elem_bits,
                buffer_name=sb.name,
            )
        _note_buffer_write(db.name)
        writer_of[db.name] = n.id
        const_initialized.discard(db.name)

    def _emit_fill(args: Any) -> None:
        """Record scalar-constant fill without creating a dummy graph node (constants match any layout at 0 cost)."""
        dst = _parse_region(args[0])
        if dst is None or dst.buf_name not in buffers:
            return
        db = buffers[dst.buf_name]
        _note_buffer_write(db.name)
        writer_of.pop(db.name, None)
        const_initialized.add(db.name)

    def _emit_gemm(args: Any) -> None:
        a, b, c = _parse_region(args[0]), _parse_region(args[1]), _parse_region(args[2])
        if a is None or b is None or c is None:
            return
        ab, bb, cb = buffers.get(a.buf_name), buffers.get(b.buf_name), buffers.get(c.buf_name)
        if ab is None or bb is None or cb is None:
            return
        trans_a = bool(_as_int(args[3], 0))
        trans_b = bool(_as_int(args[4], 0))
        m_dim = _as_int(args[5], cb.shape[0] if len(cb.shape) >= 2 else -1) or -1
        n_dim = _as_int(args[6], cb.shape[1] if len(cb.shape) >= 2 else -1) or -1
        k_dim = _as_int(args[7], -1) or -1
        policy = _as_int(args[8], 0) if len(args) > 8 else 0
        clear_accum = bool(_as_int(args[9], 0)) if len(args) > 9 else False

        gemm_kind = "wgmma" if arch.mma_isa == "wgmma" else "mma"
        n = add_node(
            gemm_kind,
            f"{gemm_kind}_{ab.name}_x_{bb.name}_to_{cb.name}",
            shape=(m_dim, n_dim),
            dtype=cb.dtype,
            elem_bits=cb.elem_bits,
            contraction_axes=(2,),
            free_axes=(0, 1),
            attrs={
                "M": m_dim, "N": n_dim, "K": k_dim,
                "trans_A": trans_a, "trans_B": trans_b,
                "policy": policy,
                "clear_accum": clear_accum,
                "dst_buffer": cb.name,
            },
        )
        if ab.name in writer_of:
            add_edge(
                writer_of[ab.name], n.id, "lhs",
                shape=ab.shape, dtype=ab.dtype, elem_bits=ab.elem_bits,
                view_perm=(1, 0) if (trans_a and len(ab.shape) == 2) else None,
                buffer_name=ab.name,
            )
        if bb.name in writer_of:
            add_edge(
                writer_of[bb.name], n.id, "rhs",
                shape=bb.shape, dtype=bb.dtype, elem_bits=bb.elem_bits,
                view_perm=(1, 0) if (trans_b and len(bb.shape) == 2) else None,
                buffer_name=bb.name,
            )
        if not clear_accum and cb.name in writer_of:
            add_edge(
                writer_of[cb.name], n.id, "acc",
                shape=cb.shape, dtype=cb.dtype, elem_bits=cb.elem_bits,
                buffer_name=cb.name,
            )
        _note_buffer_write(cb.name)
        writer_of[cb.name] = n.id

    def _emit_reduce(args: Any) -> None:
        src, dst = _parse_region(args[0]), _parse_region(args[1])
        if src is None or dst is None:
            return
        sb, db = buffers.get(src.buf_name), buffers.get(dst.buf_name)
        if sb is None or db is None:
            return
        reduce_type = str(getattr(args[2], "value", args[2]))
        dim = _as_int(args[3], len(sb.shape) - 1) or 0
        clear = bool(_as_int(args[4], 1)) if len(args) > 4 else True
        free_axes = tuple(ax for ax in range(len(sb.shape)) if ax != dim)
        n = add_node(
            "reduce",
            f"reduce_{reduce_type}_{sb.name}_to_{db.name}",
            shape=db.shape,
            dtype=db.dtype,
            elem_bits=db.elem_bits,
            contraction_axes=(dim,),
            free_axes=free_axes,
            attrs={"reduce_type": reduce_type, "dim": dim, "clear": clear, "dst_buffer": db.name},
        )
        if sb.name in writer_of:
            add_edge(
                writer_of[sb.name], n.id, "in",
                shape=sb.shape, dtype=sb.dtype, elem_bits=sb.elem_bits,
                buffer_name=sb.name,
            )
        if not clear and db.name in writer_of:
            add_edge(
                writer_of[db.name], n.id, "acc",
                shape=db.shape, dtype=db.dtype, elem_bits=db.elem_bits,
                buffer_name=db.name,
            )
        _note_buffer_write(db.name)
        writer_of[db.name] = n.id

    def _emit_parallel_block(stmt: Any) -> None:
        """Collapse a nested T.parallel(...) tile loop into clean elem (+ implicit broadcast) nodes."""
        loop_vars: list[str] = []
        loop_extents: dict[str, int] = {}
        cur = stmt
        while isinstance(cur, tirx.For) and int(cur.kind) == int(tirx.ForKind.PARALLEL):
            lv_name = str(cur.loop_var.name)
            loop_vars.append(lv_name)
            loop_extents[lv_name] = _as_int(cur.extent, 1) or 1
            cur = cur.body

        stores: list[Any] = []

        def _find_stores(node: Any) -> None:
            if isinstance(node, tirx.BufferStore):
                stores.append(node)

        post_order_visit(cur, _find_stores)
        for st in stores:
            dst_name = str(st.buffer.name)
            db = buffers.get(dst_name)
            if db is None:
                continue
            reads = _collect_buffer_loads(st.value)
            # Deduplicate reads by (buf_name, index_sig)
            uniq_reads: list[tuple[str, tuple[Any, ...]]] = []
            seen_r: set[tuple[str, tuple[str, ...]]] = set()
            for rname, ridx in reads:
                key = (rname, tuple(str(x) for x in ridx))
                if key not in seen_r:
                    seen_r.add(key)
                    uniq_reads.append((rname, ridx))

            # Determine destination index var order (normally matches loop_vars)
            dst_var_order = [str(x) for x in st.indices]

            # Emit any inline global loads or implicit broadcasts BEFORE elem_node so node IDs stay topological!
            pending_inputs: list[tuple[int, tuple[int, ...], str, int, tuple[int, ...] | None, str]] = []
            for rname, ridx in uniq_reads:
                rb = buffers.get(rname)
                if rb is None:
                    continue
                eff_shape = rb.shape
                eff_kept_axes: list[int] | None = None
                if rname not in writer_of:
                    if not rb.is_global:
                        continue
                    # Infer active tile slice shape & strides from which parallel loop vars appear in `ridx`
                    # (handles 0D scalar `Sb[k, bx]`, 1D group/row scale `S[(k*BK)//G, bx*BN+j]` / `Sa[by*BM+i, k]`, and 2D direct loads).
                    act_shape: list[int] = []
                    act_strides: list[int] = []
                    kept_g: list[int] = []
                    for dim_i, r_expr in enumerate(ridx):
                        rvars = _collect_vars_in_expr(r_expr)
                        matched = [ax for ax, dv in enumerate(dst_var_order) if dv in rvars]
                        if matched:
                            ax_m = matched[0]
                            kept_g.append(ax_m)
                            act_shape.append(loop_extents.get(dst_var_order[ax_m], db.shape[ax_m] if ax_m < len(db.shape) else 1))
                            act_strides.append(rb.strides[dim_i] if dim_i < len(rb.strides) else 1)
                    eff_shape = tuple(act_shape)
                    eff_strides = tuple(act_strides)
                    eff_kept_axes = kept_g
                    bit_strides = build_hbm_bit_strides(eff_shape, eff_strides, rb.elem_bits) if eff_shape else ()
                    mut = "static_weight" if rb.name in static_set else "dynamic"
                    hb = HbmBoundary(
                        tensor_name=rb.name, dtype=rb.dtype, elem_bits=rb.elem_bits,
                        base_bytes=0, bit_strides=bit_strides, valid_shape=eff_shape,
                        mutability=mut, has_mask=under_guard,
                    )
                    ld = add_node(
                        "load", f"load_direct_{rb.name}",
                        shape=eff_shape, dtype=rb.dtype, elem_bits=rb.elem_bits,
                        free_axes=tuple(range(len(eff_shape))), hbm_boundary=hb,
                        attrs={"direct_global": True, "elem_strides": eff_strides, "is_scalar": (len(eff_shape) == 0)},
                    )
                    src_nid = ld.id
                else:
                    src_nid = writer_of[rname]

                if len(eff_shape) == 0 and len(db.shape) > 0:
                    # 0D scalar global load feeds `elem` directly (no broadcast node needed)
                    pending_inputs.append((src_nid, eff_shape, rb.dtype, rb.elem_bits, None, rname))
                    continue

                if len(eff_shape) < len(db.shape):
                    if eff_kept_axes is not None:
                        kept_axes = eff_kept_axes
                    else:
                        kept_axes = []
                        for r_expr in ridx:
                            rvars = _collect_vars_in_expr(r_expr)
                            matched = [ax for ax, dv in enumerate(dst_var_order) if dv in rvars]
                            if matched:
                                kept_axes.append(matched[0])
                    bcast_node = add_node(
                        "broadcast",
                        f"bcast_{rname}_to_{dst_name}",
                        shape=db.shape,
                        dtype=rb.dtype,
                        elem_bits=rb.elem_bits,
                        free_axes=tuple(kept_axes),
                        attrs={"src_shape": eff_shape, "kept_axes": tuple(kept_axes)},
                    )
                    add_edge(
                        src_nid, bcast_node.id, "in",
                        shape=eff_shape, dtype=rb.dtype, elem_bits=rb.elem_bits,
                        buffer_name=rname,
                    )
                    pending_inputs.append((bcast_node.id, db.shape, rb.dtype, rb.elem_bits, None, f"{rname}_bcast"))
                    continue

                view_perm: tuple[int, ...] | None = None
                if len(ridx) == len(dst_var_order) and len(ridx) >= 2:
                    r_var_names = [str(x) for x in ridx]
                    if set(r_var_names) == set(dst_var_order) and r_var_names != dst_var_order:
                        view_perm = tuple(r_var_names.index(dv) for dv in dst_var_order)
                pending_inputs.append((src_nid, eff_shape, rb.dtype, rb.elem_bits, view_perm, rname))

            cur_t_var = loops[cur_loop_id()].var_name if cur_loop_id() is not None else None
            cm_info = _detect_tir_causal_mask(st.value, dst_name, loop_vars, cur_t_var)
            e_attrs: dict[str, Any] = {"dst_buffer": dst_name, "loop_vars": tuple(loop_vars)}
            if cm_info is not None:
                e_attrs["causal_mask"] = cm_info
            is_pure_cast = (
                len(pending_inputs) == 1
                and isinstance(st.value, tirx.Cast)
                and isinstance(st.value.value, tirx.BufferLoad)
                and pending_inputs[0][3] != db.elem_bits
            )
            node_kind = "cast" if is_pure_cast else "elem"
            elem_node = add_node(
                node_kind,
                f"{node_kind}_{dst_name}",
                shape=db.shape,
                dtype=db.dtype,
                elem_bits=db.elem_bits,
                free_axes=tuple(range(len(db.shape))),
                attrs=e_attrs,
            )
            for src_nid, s_shape, s_dt, s_bits, vp, bname in pending_inputs:
                add_edge(
                    src_nid, elem_node.id, "in",
                    shape=s_shape, dtype=s_dt, elem_bits=s_bits,
                    view_perm=vp, buffer_name=bname,
                )

            _note_buffer_write(dst_name)
            writer_of[dst_name] = elem_node.id
            if db.is_global:
                bit_strides = build_hbm_bit_strides(db.shape, db.strides, db.elem_bits)
                hb_out = HbmBoundary(
                    tensor_name=db.name, dtype=db.dtype, elem_bits=db.elem_bits,
                    base_bytes=0, bit_strides=bit_strides, valid_shape=db.shape,
                    mutability="output_abi", has_mask=under_guard,
                )
                st_node = add_node(
                    "store", f"store_direct_{db.name}",
                    shape=db.shape, dtype=db.dtype, elem_bits=db.elem_bits,
                    free_axes=tuple(range(len(db.shape))), hbm_boundary=hb_out,
                    attrs={"direct_global": True, "elem_strides": db.strides},
                )
                add_edge(
                    elem_node.id, st_node.id, "in",
                    shape=db.shape, dtype=db.dtype, elem_bits=db.elem_bits,
                    buffer_name=db.name,
                )

    def _walk(stmt: Any) -> None:
        nonlocal next_lid, seen_temporal_loop, under_guard

        if isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                _walk(s)
        elif isinstance(stmt, tirx.SBlockRealize):
            _walk(stmt.block.body)
        elif isinstance(stmt, tirx.SBlock):
            _walk(stmt.body)
        elif isinstance(stmt, tirx.IfThenElse):
            prev = under_guard
            under_guard = True
            _walk(stmt.then_case)
            if stmt.else_case is not None:
                _walk(stmt.else_case)
            under_guard = prev
        elif isinstance(stmt, tirx.For):
            if int(stmt.kind) == int(tirx.ForKind.PARALLEL):
                _emit_parallel_block(stmt)
                return

            # Temporal serial / T.Pipelined loop
            lid = next_lid
            next_lid += 1
            anns = dict(stmt.annotations) if stmt.annotations else {}
            trip = _as_int(stmt.extent, None)
            is_pipe = ("num_stages" in anns) or (not loop_stack and (trip is None or trip > 1))
            loops[lid] = LoopInfo(
                loop_id=lid,
                depth=len(loop_stack) + 1,
                trip_count_est=trip,
                is_pipelined=is_pipe,
                var_name=str(stmt.loop_var.name),
                step=1,
            )

            # Pre-scan loop-carried buffers (including scalar-constant initialized states!) and insert SSA phis
            carried = _scan_loop_carried_buffers(
                stmt.body, set(writer_of.keys()) | const_initialized, buffers
            )
            loop_stack.append(lid)
            phi_ids: dict[str, int] = {}
            for bname in carried:
                bm = buffers[bname]
                has_tensor_init = bname in writer_of
                phi = add_node(
                    "phi",
                    f"phi_{bname}_L{lid}",
                    shape=bm.shape,
                    dtype=bm.dtype,
                    elem_bits=bm.elem_bits,
                    free_axes=tuple(range(len(bm.shape))),
                    attrs={
                        "buffer": bname,
                        "loop_id": lid,
                        "const_init": not has_tensor_init,
                    },
                )
                if has_tensor_init:
                    add_edge(
                        writer_of[bname], phi.id, "init",
                        shape=bm.shape, dtype=bm.dtype, elem_bits=bm.elem_bits,
                        buffer_name=bname,
                    )
                writer_of[bname] = phi.id
                const_initialized.discard(bname)
                phi_ids[bname] = phi.id

            _walk(stmt.body)

            # Close loop-carried back-edges (is_loop_carried=True)
            for bname, pid in phi_ids.items():
                bm = buffers[bname]
                if writer_of.get(bname) != pid:
                    _note_buffer_read(bname)
                    add_edge(
                        writer_of[bname], pid, "back",
                        shape=bm.shape, dtype=bm.dtype, elem_bits=bm.elem_bits,
                        is_loop_carried=True,
                        buffer_name=bname,
                    )

            loop_stack.pop()
            if not loop_stack:
                seen_temporal_loop = True
        elif isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            op = str(stmt.value.op.name)
            args = stmt.value.args
            if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                _emit_copy(args, under_guard or _has_mask_or_guard(stmt))
            elif op in ("tl.tileop.fill", "tl.fill") and len(args) >= 1:
                _emit_fill(args)
            elif op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 8:
                _emit_gemm(args)
            elif op in ("tl.tileop.reduce", "tl.reduce") and len(args) >= 4:
                _emit_reduce(args)
        elif isinstance(stmt, tirx.BufferStore):
            # Scalar / unrolled single-element store outside T.parallel
            _emit_parallel_block(stmt)
        elif hasattr(stmt, "body"):
            _walk(stmt.body)

    _walk(func.body)

    # 3. Link quantized metadata and compact IDs to contiguous 0..N-1 / 0..E-1
    attach_linked_meta(nodes, edges)
    nodes, edges = compact_graph_ids(nodes, edges)

    # Extract actual CTA thread count from `tilelang_root` SBlock annotations (e.g. [128,1,1] -> 4 warps, [256,1,1] -> 8 warps)
    launch_threads = 128

    def _find_threads(n: Any) -> None:
        nonlocal launch_threads
        if isinstance(n, tirx.SBlock) and n.annotations and "tl.launch_threads" in n.annotations:
            lt = n.annotations["tl.launch_threads"]
            if lt:
                v = getattr(lt[0], "value", lt[0])
                if isinstance(v, (int, bool)):
                    launch_threads = max(32, int(v))

    post_order_visit(func.body, _find_threads)

    return Graph(
        name=fn_name,
        frontend="tilelang",
        nodes=nodes,
        edges=edges,
        loops=loops,
        attrs={
            "arch": arch.name,
            "num_buffers": len(buffers),
            "num_warps": max(1, launch_threads // arch.warp_size),
            "folded_copies": tuple(folded_copies),
        },
    )
