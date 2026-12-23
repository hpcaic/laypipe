"""Raw-pointer / reduce / elementwise Triton -> Gluon lowering path.

This is the complement to `lower.py`'s TMA/WGMMA path: it lowers flat LayPipe graphs
whose loads/stores are ordinary global pointers and whose compute is reduce / broadcast /
elementwise / cast (single loop or straight-line), without TMA descriptors or WGMMA.

The generated code targets Triton 3.10 Gluon (`triton.experimental.gluon`).
"""

from __future__ import annotations

import hashlib
import keyword
import math
import re
from dataclasses import dataclass
from typing import Any

from laypipe.core.ir import ArchSpec, Graph, H100_SPEC, JointPlan, LayoutPlan, Node, PipelinePlan
from laypipe.backends.triton.lower import GluonLoweringResult, GluonLoweringUnsupported

_GL_DTYPE = {
    "float16": "gl.float16", "fp16": "gl.float16", "f16": "gl.float16",
    "bfloat16": "gl.bfloat16", "bf16": "gl.bfloat16",
    "float32": "gl.float32", "fp32": "gl.float32", "f32": "gl.float32",
    "float64": "gl.float64",
    "float8_e4m3fn": "gl.float8e4nv", "float8_e4m3": "gl.float8e4nv", "fp8_e4m3": "gl.float8e4nv",
    "f8E4M3FN": "gl.float8e4nv",
    "float8_e5m2": "gl.float8e5", "fp8_e5m2": "gl.float8e5", "f8E5M2": "gl.float8e5",
    "int8": "gl.int8", "i8": "gl.int8", "uint8": "gl.uint8", "u8": "gl.uint8", "ui8": "gl.uint8",
    "int16": "gl.int16", "i16": "gl.int16", "uint16": "gl.uint16", "u16": "gl.uint16",
    "int32": "gl.int32", "i32": "gl.int32", "uint32": "gl.uint32", "u32": "gl.uint32",
    "int64": "gl.int64", "i64": "gl.int64", "uint64": "gl.uint64",
    "bool": "gl.int1", "i1": "gl.int1",
}


def _gl_dtype(dtype: str) -> str:
    if dtype in _GL_DTYPE:
        return _GL_DTYPE[dtype]
    low = str(dtype).lower()
    # Strip Triton pointer wrapper, e.g. ``!tt.ptr<i16>`` -> ``i16``.
    if low.startswith("!tt.ptr<") and low.endswith(">"):
        inner = low[len("!tt.ptr<"):-1].strip()
        return _gl_dtype(inner)
    if low == "i16":
        return "gl.int16"
    if low == "i8":
        return "gl.int8"
    if low == "i64":
        return "gl.int64"
    if low == "u16":
        return "gl.uint16"
    if low == "u8":
        return "gl.uint8"
    if low == "u32":
        return "gl.uint32"
    if low == "u64":
        return "gl.uint64"
    if low.startswith("f8") or "float8" in low:
        return "gl.float8e4nv"
    if "bf16" in low or "bfloat" in low:
        return "gl.bfloat16"
    if "f16" in low or "float16" in low:
        return "gl.float16"
    if "f32" in low or "float32" in low:
        return "gl.float32"
    if "i32" in low or "int32" in low:
        return "gl.int32"
    raise GluonLoweringUnsupported(f"Unsupported dtype for raw Gluon lowering: {dtype!r}")


def _format_const(val: Any) -> str:
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, float)):
        fv = float(val)
        if math.isinf(fv):
            return 'float("-inf")' if fv < 0 else 'float("inf")'
        if math.isnan(fv):
            return 'float("nan")'
        return repr(fv)
    return str(val)


def _emit_scalar_op(op_name: str, args: list[str], predicate: str | None = None) -> str:
    if op_name in ("arith.mulf", "arith.muli") and len(args) >= 2:
        return f"({args[0]} * {args[1]})"
    if op_name in ("arith.addf", "arith.addi") and len(args) >= 2:
        return f"({args[0]} + {args[1]})"
    if op_name in ("arith.subf", "arith.subi") and len(args) >= 2:
        if op_name == "arith.subf" and args[0] == "0.0":
            return f"(-{args[1]})"
        return f"({args[0]} - {args[1]})"
    if op_name in ("arith.divf", "arith.divsi", "arith.divui") and len(args) >= 2:
        if op_name == "arith.divf":
            return f"({args[0]} / {args[1]})"
        return f"({args[0]} // {args[1]})"
    if op_name in ("arith.remsi", "arith.remui") and len(args) >= 2:
        return f"({args[0]} % {args[1]})"
    if op_name == "arith.negf" and len(args) >= 1:
        return f"(-{args[0]})"
    if op_name in ("arith.maximumf", "arith.maxnumf") and len(args) >= 2:
        return f"gl.maximum({args[0]}, {args[1]})"
    if op_name in ("arith.minimumf", "arith.minnumf") and len(args) >= 2:
        return f"gl.minimum({args[0]}, {args[1]})"
    if op_name in ("tt.clampf", "clampf") and len(args) >= 3:
        return f"gl.minimum(gl.maximum({args[0]}, {args[1]}), {args[2]})"
    if op_name in ("arith.select", "tt.where") and len(args) >= 3:
        return f"gl.where({args[0]}, {args[1]}, {args[2]})"
    if op_name in ("arith.andi", "arith.ori", "arith.xori", "arith.shli", "arith.shrsi", "arith.shrui"):
        args = [a[:-2] if isinstance(a, str) and re.fullmatch(r"-?\d+\.0", a) else a for a in args]
    if op_name in ("arith.andi",) and len(args) >= 2:
        return f"({args[0]} & {args[1]})"
    if op_name in ("arith.ori",) and len(args) >= 2:
        return f"({args[0]} | {args[1]})"
    if op_name in ("arith.xori",) and len(args) >= 2:
        return f"({args[0]} ^ {args[1]})"
    if op_name in ("arith.shli",) and len(args) >= 2:
        return f"({args[0]} << {args[1]})"
    if op_name in ("arith.shrsi", "arith.shrui") and len(args) >= 2:
        return f"({args[0]} >> {args[1]})"
    if op_name in ("arith.cmpi", "arith.cmpf") and len(args) >= 2:
        pred = str(predicate or "").strip().lower()
        if op_name == "arith.cmpf" and pred.startswith("o"):
            pred = pred[1:]
        ops = {
            "eq": "==", "ne": "!=",
            "slt": "<", "sle": "<=", "sgt": ">", "sge": ">=",
            "ult": "<", "ule": "<=", "ugt": ">", "uge": ">=",
            "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
        }
        if pred not in ops:
            raise GluonLoweringUnsupported(f"Unsupported compare predicate {predicate!r} for {op_name}")
        return f"(({args[0]}) {ops[pred]} ({args[1]}))"
    if op_name in ("arith.cmpi", "arith.cmpf") and len(args) < 2:
        raise GluonLoweringUnsupported(f"{op_name} expects 2 operands, got {args}")
    unary = {
        "math.exp": "gl.exp", "math.exp2": "gl.exp2",
        "math.log": "gl.log", "math.log2": "gl.log2",
        "math.sqrt": "gl.sqrt", "math.sqrt_rn": "gl.sqrt_rn",
        "math.rsqrt": "gl.rsqrt", "math.absf": "gl.abs",
        "arith.absf": "gl.abs", "math.floor": "gl.floor",
        "math.ceil": "gl.ceil", "math.erf": "gl.erf",
        "math.sin": "gl.sin", "math.cos": "gl.cos",
    }
    if op_name in unary and unary[op_name] and len(args) >= 1:
        return f"{unary[op_name]}({args[0]})"
    if op_name == "math.fma" and len(args) >= 3:
        return f"gl.fma({args[0]}, {args[1]}, {args[2]})"
    if op_name in ("math.div_rn", "arith.divf") and len(args) >= 2:
        return f"gl.div_rn({args[0]}, {args[1]})" if op_name == "math.div_rn" else f"({args[0]} / {args[1]})"
    if op_name == "math.tanh" and len(args) >= 1:
        return f"((gl.exp(2.0 * {args[0]}) - 1.0) / (gl.exp(2.0 * {args[0]}) + 1.0))"
    raise GluonLoweringUnsupported(f"Unsupported elementwise op in raw Gluon lowering: {op_name!r} (args={args})")


# ---------------------------------------------------------------------------
# Layout selection / propagation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Blocked:
    shape: tuple[int, ...]
    bits: int
    warps: int = 4


def _default_blocked_spec(shape: tuple[int, ...], bits: int, warps: int) -> tuple:
    """Return a simple valid BlockedLayout spec tuple for rank-1/2 tensor shapes."""
    warps = max(1, int(warps))
    if len(shape) == 1:
        n = int(shape[0])
        max_vec = max(1, 128 // max(8, bits))
        vec = 1
        while vec * 2 <= max_vec and vec * 2 * 32 * warps <= max(1, n):
            vec *= 2
        if n >= 32 * warps and n % (32 * warps) == 0:
            v2 = max(1, n // (32 * warps))
            v2 = 1 << (v2.bit_length() - 1)
            vec = min(max_vec, v2)
        return ("blocked", (vec,), (32,), (warps,), (0,))
    if len(shape) == 2:
        h, w = int(shape[0]), int(shape[1])
        max_vec = max(1, 128 // max(8, bits))
        vec = 1
        while vec * 2 <= max_vec and (8 * vec * 2) <= w:
            vec *= 2
        tpw_y = min(8, max(1, w // max(1, vec)))
        tpw_x = max(1, 32 // tpw_y)
        # choose warps x (rows) * warps y (cols) = warps, favour split along larger axes
        wx = 1
        while wx * 2 <= warps and (h >= tpw_x * wx * 2):
            wx *= 2
        wy = warps // wx
        if wy * tpw_y * vec > w and wx > 1:
            # try moving warps to rows if cols are skinny
            wy = 1; wx = warps
        return ("blocked", (1, vec), (tpw_x, tpw_y), (wx, wy), (1, 0))
    raise GluonLoweringUnsupported(f"Unsupported tensor rank {len(shape)} for raw Gluon lowering")


def _make_layout_registry():
    defs: list[str] = []
    cache: dict[tuple, str] = {}
    counter = [0]

    def get(spec: tuple) -> str:
        if spec in cache:
            return cache[spec]
        if spec[0] == "blocked":
            _, spt, tpw, wpc, order = spec
            name = f"_blk_l{counter[0]}"; counter[0] += 1
            defs.append(
                f"{name}: gl.constexpr = gl.BlockedLayout(size_per_thread={list(spt)}, "
                f"threads_per_warp={list(tpw)}, warps_per_cta={list(wpc)}, order={list(order)})"
            )
            cache[spec] = name
            return name
        if spec[0] == "slice":
            _, axis, parent = spec
            pname = get(parent)
            name = f"_sl_d{axis}_{counter[0]}"; counter[0] += 1
            defs.append(f"{name}: gl.constexpr = gl.SliceLayout(dim={axis}, parent={pname})")
            cache[spec] = name
            return name
        raise ValueError(spec)
    return get, defs


def _is_scalar(shape: tuple[int, ...]) -> bool:
    return len(shape) == 0


def _dot_mma_spec(node: Node, graph: Graph, num_warps: int):
    """Return NVMMADistributedLayout spec for tt.dot when mma_v2-eligible, else None."""
    if len(node.shape) != 2 or node.dtype not in ("float32", "float16", "bfloat16"):
        return None
    ins = graph.in_edges(node.id)
    lhs = next((graph.nodes[e.src_op] for e in ins if e.dst_port == "lhs"), None)
    rhs = next((graph.nodes[e.src_op] for e in ins if e.dst_port == "rhs"), None)
    if lhs is None or rhs is None or len(lhs.shape) != 2 or len(rhs.shape) != 2:
        return None
    if lhs.dtype not in ("float16", "bfloat16", "float32") or rhs.dtype not in ("float16", "bfloat16", "float32"):
        return None
    K = int(lhs.shape[1])
    if int(rhs.shape[0]) != K:
        return None
    if K < (8 if node.dtype == "float32" else 16) or K % (8 if node.dtype == "float32" else 16) != 0:
        return None
    M, N = int(node.shape[0]), int(node.shape[1])
    if M < 16 or N < 8 or M % 16 != 0 or N % 8 != 0:
        return None
    for wm in (num_warps, 2, 1):
        if wm > num_warps or num_warps % wm != 0:
            continue
        wn = num_warps // wm
        if M % (16 * wm) == 0 and N % (8 * wn) == 0:
            return ("nvmmadist", (M, N), wm, wn)
    return None


def _assign_layouts(graph: Graph, num_warps: int) -> dict[int, tuple | None]:
    nodes = graph.nodes
    layout: dict[int, tuple | None] = {}
    for nid, n in nodes.items():
        if n.kind in ("load", "store", "elem", "cast", "reduce", "broadcast", "phi", "wgmma", "mma"):
            if _is_scalar(n.shape):
                layout[nid] = None
            else:
                layout[nid] = _default_blocked_spec(n.shape, max(8, n.elem_bits), num_warps)
        else:
            layout[nid] = None

    # Propagate reduce/broadcast layout constraints until stable
    for _ in range(8):
        changed = False
        for nid in sorted(nodes):
            n = nodes[nid]
            ins = graph.in_edges(nid)
            if n.kind == "reduce" and ins:
                src = ins[0].src_op
                axis = int(n.attrs.get("axis", n.contraction_axes[0] if n.contraction_axes else 0))
                if not _is_scalar(n.shape) and layout.get(src) is not None:
                    want = ("slice", axis, layout[src])
                    if layout.get(nid) != want:
                        layout[nid] = want; changed = True
            elif n.kind == "broadcast" and ins:
                src = ins[0].src_op
                e = n.attrs.get("expanded_axis", None)
                if e is None:
                    # infer inserted axis from shapes
                    ssrc = nodes[src].shape
                    e = 0
                    for ax in range(len(n.shape)):
                        if ax >= len(ssrc) or ssrc[ax] != n.shape[ax]:
                            e = ax; break
                if _is_scalar(nodes[src].shape):
                    continue
                if len(nodes[src].shape) == len(n.shape):
                    # Rank-preserving broadcast: source shares output layout (dimensions of size 1 expand).
                    if layout.get(nid) is not None and layout.get(src) != layout[nid]:
                        layout[src] = layout[nid]; changed = True
                elif layout.get(nid) is not None:
                    want_src = ("slice", int(e), layout[nid])
                    if layout.get(src) != want_src:
                        layout[src] = want_src; changed = True
            elif n.kind in ("elem", "cast"):
                if _is_scalar(n.shape):
                    layout[nid] = None; continue
                tensor_srcs = [ie.src_op for ie in ins if not _is_scalar(nodes[ie.src_op].shape)]
                if tensor_srcs:
                    # prefer layout of tensor source with same rank; don't override a forced slice layout incorrectly
                    cand = layout.get(tensor_srcs[0])
                    if cand is not None and layout.get(nid) != cand:
                        # only adopt if shapes equal or same rank; if nid already default and src slice, src shape likely rank-1 broadcast? handled by broadcast node
                        if nodes[tensor_srcs[0]].shape == n.shape:
                            layout[nid] = cand; changed = True
            elif n.kind == "store" and ins:
                src = ins[0].src_op
                if not _is_scalar(n.shape) and layout.get(src) is not None and nodes[src].shape == n.shape:
                    if layout.get(nid) != layout[src]:
                        layout[nid] = layout[src]; changed = True
        if not changed:
            break
    return layout


# ---------------------------------------------------------------------------
# Raw pointer / op emitters
# ---------------------------------------------------------------------------

def _trace_ptr_attrs(n: Node) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    a = n.attrs
    hb = n.hbm_boundary
    param = a.get("ptr_param") or (hb.tensor_name if hb is not None else None)
    if not param:
        raise GluonLoweringUnsupported(f"Raw {n.kind} '{n.name}' missing ptr_param")
    scalar = a.get("ptr_scalar_offset")
    starts = a.get("axis_start_exprs")
    strides = a.get("axis_stride_exprs")
    if starts is not None and strides is not None:
        scalar = scalar or "0"
        return str(param), str(scalar), tuple(str(x) for x in starts), tuple(str(x) for x in strides)
    # fallback to older frontend attrs (1D only, requires ptr_base_expr)
    if len(n.shape) == 1 and "ptr_base_expr" in a:
        scalar = a.get("ptr_base_expr", "0")
        es = a.get("elem_strides", (1,))
        st = str(es[0]) if es else "1"
        return str(param), str(scalar), ("0",), (st,)
    raise GluonLoweringUnsupported(
        f"Raw {n.kind} '{n.name}' shape={n.shape} missing axis_start_exprs/axis_stride_exprs "
        "(frontend pointer-component attributes required)"
    )


def _ptr_addr_expr(n: Node, layout_var: str | None, layout_spec, layout_to_var) -> str:
    param, scalar, starts, strides = _trace_ptr_attrs(n)
    shape = n.shape
    parts = [param]
    if scalar not in ("0", "0.0"):
        parts.append(f"({scalar})")
    if len(shape) == 1:
        npow = int(shape[0])
        idx = f"gl.arange(0, {npow}, layout={layout_var})"
        start, stride = starts[0], strides[0]
        if "__LP_IDX__" in start:
            idx = f"({start.replace('__LP_IDX__', idx)})"
        elif start not in ("0", "0.0"):
            idx = f"(({start}) + {idx})"
        if stride not in ("1", "1.0"):
            idx = f"(({idx}) * ({stride}))"
        parts.append(idx)
    elif len(shape) == 2:
        m, nn = int(shape[0]), int(shape[1])
        if layout_spec is None or layout_spec[0] not in ("blocked", "nvmmadist"):
            raise GluonLoweringUnsupported(f"Raw {n.kind} '{n.name}' requires 2D distributed layout")
        sl1 = ("slice", 1, layout_spec)
        sl0 = ("slice", 0, layout_spec)
        row_idx = f"gl.arange(0, {m}, layout={layout_to_var(sl1)})"
        col_idx = f"gl.arange(0, {nn}, layout={layout_to_var(sl0)})"
        s0, st0 = starts[0], strides[0]
        s1, st1 = starts[1], strides[1]
        if "__LP_IDX__" in s0:
            row_idx = f"({s0.replace('__LP_IDX__', row_idx)})"
        elif s0 not in ("0", "0.0"):
            row_idx = f"(({s0}) + {row_idx})"
        if st0 not in ("1", "1.0"):
            row_idx = f"(({row_idx}) * ({st0}))"
        if "__LP_IDX__" in s1:
            col_idx = f"({s1.replace('__LP_IDX__', col_idx)})"
        elif s1 not in ("0", "0.0"):
            col_idx = f"(({s1}) + {col_idx})"
        if st1 not in ("1", "1.0"):
            col_idx = f"(({col_idx}) * ({st1}))"
        parts.append(f"({row_idx})[:, None]")
        parts.append(f"({col_idx})[None, :]")
    else:
        raise GluonLoweringUnsupported(f"Raw {n.kind} '{n.name}' rank {len(shape)} unsupported")
    return " + ".join(parts)


def _emit_elem_expr(node: Node, in_vars: list[str], out_var: str, indent: str) -> list[str]:
    fused = node.attrs.get("fused_ops")
    if fused:
        lines: list[str] = []
        tmp_vars: list[str] = []
        for idx, step in enumerate(fused):
            tvar = out_var if idx == len(fused) - 1 else f"{out_var}_t{idx}"
            args = []
            for kind_tok, val_tok in step["args"]:
                if kind_tok == "const":
                    args.append(_format_const(val_tok))
                elif kind_tok == "tmp":
                    args.append(tmp_vars[int(val_tok)])
                else:
                    args.append(in_vars[int(val_tok)])
            lines.append(f"{indent}{tvar} = {_emit_scalar_op(step['op'], args, step.get('predicate'))}")
            tmp_vars.append(tvar)
        return lines
    op_name = str(node.attrs.get("op", "arith.mulf"))
    raw_ops = node.attrs.get("expr_operands")
    if raw_ops is not None:
        args = [
            _format_const(v) if k == "const" else in_vars[int(v)]
            for k, v in raw_ops
        ]
    else:
        args = list(in_vars)
    return [f"{indent}{out_var} = {_emit_scalar_op(op_name, args, node.attrs.get('predicate'))}"]


def _scalar_alias_name(node: Node, reserved: set[str]) -> str | None:
    ssa = node.attrs.get("ssa")
    if not isinstance(ssa, str) or not ssa.startswith("%"):
        return None
    name = ssa[1:].replace("#", "_").replace(".", "_")
    if not name.isidentifier() or keyword.iskeyword(name):
        return None
    if name in reserved or name in ("gl", "gluon", "range"):
        return None
    return name


def _const_store_value(node: Node) -> Any:
    for key in ("store_const", "value_const", "const_value"):
        if key in node.attrs:
            v = node.attrs[key]
            if isinstance(v, (tuple, list)) and len(v) == 2 and v[0] == "const":
                return v[1]
            return v
    return None


def _extract_runtime_params(graph: Graph) -> tuple[tuple[str, ...], set[str]]:
    raw_order = list(graph.attrs.get("param_order", ()))
    if not raw_order:
        names: list[str] = []
        for n in graph.nodes.values():
            if n.kind in ("load", "store") and n.hbm_boundary is not None:
                tn = n.hbm_boundary.tensor_name
                if tn not in names:
                    names.append(tn)
        return tuple(names), set()
    out: list[str] = []
    descs: set[str] = set()
    i, n_p = 0, len(raw_order)
    while i < n_p:
        pname, ptype = raw_order[i]
        if "!tt.tensordesc" in ptype:
            out.append(pname); descs.add(pname); i += 1
            pref = f"{pname}_"
            while i < n_p and raw_order[i][0].startswith(pref) and raw_order[i][0][len(pref):].isdigit() and raw_order[i][1] in ("i32", "i64"):
                i += 1
        else:
            out.append(pname); i += 1
    return tuple(out), descs


def lower_raw_triton_to_gluon(
    graph: Graph,
    layout_plan: LayoutPlan,
    pipeline_plan: PipelinePlan,
    *,
    arch: ArchSpec = H100_SPEC,
) -> GluonLoweringResult:
    if layout_plan.native_equivalent:
        raise GluonLoweringUnsupported("native_equivalent plans compile unmodified @triton.jit directly, not Gluon")
    if any(lp.depth > 1 for lp in graph.loops.values()):
        raise GluonLoweringUnsupported("Raw Gluon lowering supports only depth-1 loops (no nesting)")
    num_warps = max(1, int(pipeline_plan.num_warps or 4))
    runtime_params, descs = _extract_runtime_params(graph)
    if descs:
        raise GluonLoweringUnsupported("Raw Gluon path does not accept TMA descriptor params")
    reserved_names = set(runtime_params)
    layout = _assign_layouts(graph, num_warps)
    # Register layout constexprs
    cache: dict[tuple, str] = {}
    layout_defs: list[str] = []
    counter = [0]

    def layout_to_var(spec) -> str:
        if spec in cache:
            return cache[spec]
        if spec[0] == "blocked":
            _, spt, tpw, wpc, order = spec
            nm = f"_blk_l{counter[0]}"; counter[0] += 1
            layout_defs.append(
                f"{nm}: gl.constexpr = gl.BlockedLayout(size_per_thread={list(spt)}, "
                f"threads_per_warp={list(tpw)}, warps_per_cta={list(wpc)}, order={list(order)})"
            )
            cache[spec] = nm
            return nm
        if spec[0] == "slice":
            _, axis, parent = spec
            pnm = layout_to_var(parent)
            nm = f"_sl_d{axis}_{counter[0]}"; counter[0] += 1
            layout_defs.append(f"{nm}: gl.constexpr = gl.SliceLayout(dim={axis}, parent={pnm})")
            cache[spec] = nm
            return nm
        if spec[0] == "dotop":
            _, parent, operand_index, k_width = spec
            pnm = layout_to_var(parent)
            nm = f"_dop_{operand_index}_{counter[0]}"; counter[0] += 1
            layout_defs.append(
                f"{nm}: gl.constexpr = gl.DotOperandLayout(parent={pnm}, operand_index={operand_index}, k_width={k_width})"
            )
            cache[spec] = nm
            return nm
        if spec[0] == "nvmmadist":
            _, shape_mn, wm, wn = spec
            nm = f"_mma_l{counter[0]}"; counter[0] += 1
            layout_defs.append(
                f"{nm}: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[{wm}, {wn}], instr_shape=[16, 8])"
            )
            cache[spec] = nm
            return nm
        raise ValueError(spec)

    def layout_var_for_node(nid: int):
        sp = layout.get(nid)
        return None if sp is None else layout_to_var(sp)

    phis_by_loop: dict[int, list[Node]] = {}
    for n in graph.nodes.values():
        if n.kind == "phi":
            if n.loop_id is None:
                raise GluonLoweringUnsupported(f"Phi node '{n.name}' without loop_id")
            phis_by_loop.setdefault(int(n.loop_id), []).append(n)

    body: list[str] = []
    var_of: dict[int, str] = {}
    scalar_nodes: set[int] = set()

    def in_var_list(n: Node) -> list[str]:
        res = []
        for e in graph.in_edges(n.id):
            if e.src_op not in var_of:
                raise GluonLoweringUnsupported(f"Node {n.id} ({n.name}) uses unmaterialized input {e.src_op}")
            res.append(var_of[e.src_op])
        return res

    def convert_to_layout(v: str, src_nid: int, dst_nid: int, dst_shape) -> str:
        slv = layout_var_for_node(src_nid)
        dlv = layout_var_for_node(dst_nid)
        sn = graph.nodes[src_nid]
        if slv is not None and dlv is not None and slv != dlv and sn.shape == dst_shape:
            return f"gl.convert_layout({v}, {dlv})"
        return v

    def mask_expr_for(n: Node, target_lv: str | None, target_shape) -> str | None:
        mn = n.attrs.get("mask_node")
        if mn is not None:
            mn = int(mn)
            if mn in var_of:
                mv = var_of[mn]
                mn_node = graph.nodes.get(mn)
                if (target_lv is not None and mn_node is not None
                        and tuple(mn_node.shape) == tuple(target_shape)
                        and layout_var_for_node(mn) is not None
                        and layout_var_for_node(mn) != target_lv):
                    mv = f"gl.convert_layout({mv}, {target_lv})"
                return mv
        me = n.attrs.get("mask_expr")
        if me is not None and str(me) not in ("", "None"):
            return str(me)
        return None

    def emit_node(n: Node, ind_lvl: int) -> None:
        ind = indent * ind_lvl
        nid = n.id
        vname = f"_v{nid}"
        if n.kind == "load":
            if n.attrs.get("is_descriptor"):
                raise GluonLoweringUnsupported("Raw Gluon path does not support descriptor loads")
            lv = layout_var_for_node(nid)
            if lv is None:
                if not _is_scalar(n.shape):
                    raise GluonLoweringUnsupported(f"Load '{n.name}' has unsupported scalar layout")
                a = n.attrs
                hb = n.hbm_boundary
                param = a.get("ptr_param") or (hb.tensor_name if hb is not None else None)
                if not param:
                    raise GluonLoweringUnsupported(f"Scalar load '{n.name}' missing ptr_param")
                scalar = a.get("ptr_scalar_offset") or a.get("ptr_base_expr") or "0"
                addr = str(param) if scalar in ("0", "0.0") else f"({param} + ({scalar}))"
                body.append(f"{ind}{vname} = gl.load({addr})")
                alias = _scalar_alias_name(n, reserved_names)
                if alias:
                    body.append(f"{ind}{alias} = {vname}")
                var_of[nid] = vname
                scalar_nodes.add(nid)
            else:
                addr = _ptr_addr_expr(n, lv, layout.get(nid), layout_to_var)
                me = mask_expr_for(n, lv, n.shape)
                if me is not None:
                    other = n.attrs.get("mask_other", n.attrs.get("load_other", 0.0))
                    body.append(f"{ind}{vname} = gl.load({addr}, mask=({me}), other={_format_const(other)})")
                else:
                    body.append(f"{ind}{vname} = gl.load({addr})")
                alias = _scalar_alias_name(n, reserved_names)
                if alias:
                    body.append(f"{ind}{alias} = {vname}")
                var_of[nid] = vname
        elif n.kind == "store":
            if n.attrs.get("is_descriptor"):
                raise GluonLoweringUnsupported("Raw Gluon path does not support descriptor stores")
            ins = graph.in_edges(nid)
            const_val = None
            if not ins:
                const_val = _const_store_value(n)
                if const_val is None:
                    raise GluonLoweringUnsupported(f"Store '{n.name}' has no value input")
            if ins:
                val = var_of[ins[0].src_op]
                src_dt = graph.nodes[ins[0].src_op].dtype
                if n.dtype and src_dt != n.dtype:
                    val = f"({val}).to({_gl_dtype(n.dtype)})"
            atomic = str(n.attrs.get("atomic_op") or "").strip().lower()
            if atomic.startswith("f") and len(atomic) > 1:
                atomic = atomic[1:]
            atomic_fn = {
                "add": "gl.atomic_add", "max": "gl.atomic_max", "min": "gl.atomic_min",
                "xchg": "gl.atomic_xchg", "and": "gl.atomic_and", "or": "gl.atomic_or",
                "xor": "gl.atomic_xor",
            }.get(atomic)
            if atomic and atomic_fn is None:
                raise GluonLoweringUnsupported(f"Unsupported atomic_rmw op '{atomic}' in '{n.name}'")
            if _is_scalar(n.shape):
                a = n.attrs
                hb = n.hbm_boundary
                param = a.get("ptr_param") or (hb.tensor_name if hb is not None else None)
                if not param:
                    raise GluonLoweringUnsupported(f"Scalar store '{n.name}' missing ptr_param")
                scalar = a.get("ptr_scalar_offset") or a.get("ptr_base_expr") or "0"
                addr = str(param) if scalar in ("0", "0.0") else f"({param} + ({scalar}))"
                if const_val is not None and not ins:
                    val = f"gl.full((), {_format_const(const_val)}, {_gl_dtype(n.dtype)})"
                me = mask_expr_for(n, None, n.shape)
                if atomic_fn:
                    if me is not None:
                        body.append(f"{ind}{vname} = {atomic_fn}({addr}, {val}, mask=({me}))")
                    else:
                        body.append(f"{ind}{vname} = {atomic_fn}({addr}, {val})")
                    var_of[nid] = vname
                elif me is not None:
                    body.append(f"{ind}gl.store({addr}, {val}, mask=({me}))")
                else:
                    body.append(f"{ind}gl.store({addr}, {val})")
            else:
                lv = layout_var_for_node(nid)
                if lv is None:
                    raise GluonLoweringUnsupported(f"Store '{n.name}' has scalar shape but layout missing")
                addr = _ptr_addr_expr(n, lv, layout.get(nid), layout_to_var)
                if const_val is not None and not ins:
                    if isinstance(const_val, (int, float)) and float(const_val) == 0.0:
                        val = f"gl.zeros({list(n.shape)}, {_gl_dtype(n.dtype)}, layout={lv})"
                    else:
                        val = f"gl.full({list(n.shape)}, {_format_const(const_val)}, {_gl_dtype(n.dtype)}, layout={lv})"
                elif ins and graph.nodes[ins[0].src_op].shape == ():
                    val = f"(gl.zeros({list(n.shape)}, {_gl_dtype(n.dtype)}, layout={lv}) + ({val}))"
                me = mask_expr_for(n, lv, n.shape)
                if atomic_fn:
                    if me is not None:
                        body.append(f"{ind}{vname} = {atomic_fn}({addr}, {val}, mask=({me}))")
                    else:
                        body.append(f"{ind}{vname} = {atomic_fn}({addr}, {val})")
                    var_of[nid] = vname
                elif me is not None:
                    body.append(f"{ind}gl.store({addr}, {val}, mask=({me}))")
                else:
                    body.append(f"{ind}gl.store({addr}, {val})")
        elif n.kind == "cast":
            ins = in_var_list(n)
            if len(ins) != 1:
                raise GluonLoweringUnsupported(f"Cast '{n.name}' expects 1 input")
            src_nid = graph.in_edges(nid)[0].src_op
            v = convert_to_layout(ins[0], src_nid, nid, n.shape)
            body.append(f"{ind}{vname} = ({v}).to({_gl_dtype(n.dtype)})")
            if _is_scalar(n.shape):
                alias = _scalar_alias_name(n, reserved_names)
                if alias:
                    body.append(f"{ind}{alias} = {vname}")
            var_of[nid] = vname
            if _is_scalar(n.shape): scalar_nodes.add(nid)
        elif n.kind == "elem":
            if n.attrs.get("is_const_table"):
                raise GluonLoweringUnsupported(f"Constant table node '{n.name}' unsupported in raw Gluon path")
            node_lv = layout_var_for_node(nid)
            if n.attrs.get("op") == "tt.make_range":
                if node_lv is None:
                    raise GluonLoweringUnsupported(f"make_range '{n.name}' missing layout")
                st = int(n.attrs.get("start", 0))
                en = int(n.attrs.get("end", n.shape[0] if n.shape else 0))
                body.append(f"{ind}{vname} = gl.arange({st}, {en}, layout={node_lv})")
                var_of[nid] = vname
                return
            ins = in_var_list(n)
            if node_lv is not None:
                adj = []
                for e, v in zip(graph.in_edges(nid), ins):
                    sn = graph.nodes[e.src_op]
                    slv = layout_var_for_node(e.src_op)
                    if slv is not None and slv != node_lv and sn.shape == n.shape:
                        v = f"gl.convert_layout({v}, {node_lv})"
                    adj.append(v)
                ins = adj
            lines = _emit_elem_expr(n, ins, vname, ind)
            body.extend(lines)
            if _is_scalar(n.shape):
                alias = _scalar_alias_name(n, reserved_names)
                if alias:
                    body.append(f"{ind}{alias} = {vname}")
            var_of[nid] = vname
            if _is_scalar(n.shape): scalar_nodes.add(nid)
        elif n.kind == "reduce":
            ins = in_var_list(n)
            if len(ins) != 1:
                raise GluonLoweringUnsupported(f"Reduce '{n.name}' expects 1 input")
            rtype = str(n.attrs.get("reduce_type", "sum"))
            axis = int(n.attrs.get("axis", 0))
            src = ins[0]
            if rtype == "sum": fn = "gl.sum"
            elif rtype == "max": fn = "gl.max"
            elif rtype == "min": fn = "gl.min"
            elif rtype == "prod": fn = "gl.prod"
            else: fn = None
            if fn is None:
                raise GluonLoweringUnsupported(f"Unsupported reduce type '{rtype}' in '{n.name}'")
            body.append(f"{ind}{vname} = {fn}({src}, axis={axis})")
            if _is_scalar(n.shape):
                alias = _scalar_alias_name(n, reserved_names)
                if alias:
                    body.append(f"{ind}{alias} = {vname}")
            var_of[nid] = vname
            if _is_scalar(n.shape): scalar_nodes.add(nid)
        elif n.kind == "broadcast":
            ins = in_var_list(n)
            if len(ins) != 1:
                raise GluonLoweringUnsupported(f"Broadcast '{n.name}' expects 1 input")
            e = graph.in_edges(nid)[0]
            src_node = graph.nodes[e.src_op]
            out_lv = layout_var_for_node(nid)
            if _is_scalar(src_node.shape):
                body.append(
                    f"{ind}{vname} = gl.zeros({list(n.shape)}, {_gl_dtype(n.dtype)}, layout={out_lv}) + ({ins[0]})"
                )
            else:
                src_lv = layout_var_for_node(e.src_op)
                if len(src_node.shape) == len(n.shape):
                    base_expr = ins[0]
                    if src_lv is not None and src_lv != out_lv:
                        base_expr = f"gl.convert_layout({base_expr}, {out_lv})"
                    if tuple(src_node.shape) == tuple(n.shape):
                        body.append(f"{ind}{vname} = {base_expr}")
                    else:
                        body.append(
                            f"{ind}{vname} = gl.zeros({list(n.shape)}, {_gl_dtype(n.dtype)}, layout={out_lv}) + ({base_expr})"
                        )
                else:
                    ex = n.attrs.get("expanded_axis", None)
                    if ex is None:
                        ssrc = src_node.shape
                        ex = 0
                        for ax in range(len(n.shape)):
                            if ax >= len(ssrc) or ssrc[ax] != n.shape[ax]:
                                ex = ax; break
                    ex = int(ex)
                    want_src = layout_to_var(("slice", ex, layout[nid]))
                    base_expr = ins[0]
                    if src_lv is not None and src_lv != want_src:
                        base_expr = f"gl.convert_layout({base_expr}, {want_src})"
                    if ex == 1:
                        body.append(f"{ind}{vname} = {base_expr}[:, None]")
                    elif ex == 0:
                        body.append(f"{ind}{vname} = {base_expr}[None, :]")
                    else:
                        body.append(f"{ind}{vname} = gl.expand_dims({base_expr}, {ex})")
            var_of[nid] = vname
        elif n.kind in ("wgmma", "mma"):
            in_by_port: dict[str, list[int]] = {}
            for e in graph.in_edges(nid):
                in_by_port.setdefault(e.dst_port, []).append(e.src_op)
            if "lhs" not in in_by_port or "rhs" not in in_by_port:
                raise GluonLoweringUnsupported(f"Dot node '{n.name}' missing lhs/rhs edge")
            node_spec = layout.get(nid)
            if node_spec is None:
                raise GluonLoweringUnsupported(f"Dot node '{n.name}' requires 2D layout")
            mma_spec = _dot_mma_spec(n, graph, num_warps)
            use_mma = mma_spec is not None
            node_lv = layout_to_var(node_spec)
            lhs_nid = in_by_port["lhs"][0]
            rhs_nid = in_by_port["rhs"][0]
            k_width = 8 if use_mma else 0
            if use_mma:
                mma_lv = layout_to_var(mma_spec)
                lhs_lv = layout_to_var(("dotop", mma_spec, 0, k_width))
                rhs_lv = layout_to_var(("dotop", mma_spec, 1, k_width))
            else:
                mma_lv = node_lv
                lhs_lv = layout_to_var(("dotop", node_spec, 0, k_width))
                rhs_lv = layout_to_var(("dotop", node_spec, 1, k_width))
            lhs_v = var_of[lhs_nid]
            rhs_v = var_of[rhs_nid]
            lhs_src_dt = graph.nodes[lhs_nid].dtype
            rhs_src_dt = graph.nodes[rhs_nid].dtype
            if not use_mma:
                # Gluon FMA dot requires operands/accumulator of the same element type; upcast narrow inputs
                # (fp16/bf16/fp8) to the accumulator dtype (usually f32) before dot_fma.
                if lhs_src_dt and n.dtype and lhs_src_dt != n.dtype:
                    lhs_v = f"(({lhs_v}).to({_gl_dtype(n.dtype)}))"
                if rhs_src_dt and n.dtype and rhs_src_dt != n.dtype:
                    rhs_v = f"(({rhs_v}).to({_gl_dtype(n.dtype)}))"
            if layout_var_for_node(lhs_nid) != lhs_lv:
                lhs_v = f"gl.convert_layout({lhs_v}, {lhs_lv})"
            if layout_var_for_node(rhs_nid) != rhs_lv:
                rhs_v = f"gl.convert_layout({rhs_v}, {rhs_lv})"
            acc_nids = in_by_port.get("acc", [])
            if acc_nids and not n.attrs.get("clear_accum"):
                acc_nid = acc_nids[0]
                acc_v = var_of[acc_nid]
                acc_src_dt = graph.nodes[acc_nid].dtype
                if acc_src_dt and n.dtype and acc_src_dt != n.dtype:
                    acc_v = f"(({acc_v}).to({_gl_dtype(n.dtype)}))"
                if layout_var_for_node(acc_nid) != mma_lv:
                    acc_v = f"gl.convert_layout({acc_v}, {mma_lv})"
            else:
                acc_v = f"gl.zeros({list(n.shape)}, {_gl_dtype(n.dtype)}, layout={mma_lv})"
            if use_mma:
                body.append(f"{ind}{vname}_mma = mma_v2({lhs_v}, {rhs_v}, {acc_v}, input_precision='tf32')")
                body.append(f"{ind}{vname} = gl.convert_layout({vname}_mma, {node_lv})")
                mma_used[0] = True
            else:
                body.append(f"{ind}{vname} = gl.dot_fma({lhs_v}, {rhs_v}, {acc_v})")
            var_of[nid] = vname
        elif n.kind == "phi":
            var_of[nid] = vname
        else:
            raise GluonLoweringUnsupported(f"Raw Gluon path unsupported node kind '{n.kind}' ({n.name})")

    indent = "    "
    mma_used = [False]
    ind_lvl = 1
    ordered = [n for n in sorted(graph.nodes.values(), key=lambda x: x.id) if n.kind != "phi"]
    loop_lids = sorted(graph.loops)
    if len(loop_lids) > 1:
        raise GluonLoweringUnsupported(f"Raw Gluon lowering supports at most 1 loop (got {len(loop_lids)})")
    loop_lid = loop_lids[0] if loop_lids else None

    def _depends_on_loop(nid: int) -> bool:
        stack = [nid]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            cn = graph.nodes.get(cur)
            if cn is None:
                continue
            if cn.kind == "phi" or cn.loop_id is not None:
                return True
            for e in graph.in_edges(cur):
                stack.append(e.src_op)
        return False

    pre_nodes = [n for n in ordered if n.loop_id is None and not _depends_on_loop(n.id)]
    loop_nodes = [n for n in ordered if n.loop_id is not None]
    post_nodes = [n for n in ordered if n.loop_id is None and _depends_on_loop(n.id)]

    for n in pre_nodes:
        emit_node(n, ind_lvl)

    if loop_lid is not None:
        if loop_lid not in graph.loops:
            raise GluonLoweringUnsupported(f"Unknown loop id {loop_lid}")
        lb = graph.attrs.get("loop_bounds", {}).get(loop_lid, {})
        ivar = str(lb.get("ivar", f"k_{loop_lid}"))
        lb_expr = str(lb.get("lb_expr", "0"))
        ub_expr = str(lb.get("ub_expr", "0"))
        step = int(lb.get("step", graph.loops[loop_lid].step or 1))
        for phi in sorted(phis_by_loop.get(loop_lid, []), key=lambda x: x.id):
            lv = layout_var_for_node(phi.id)
            inits = [e for e in graph.in_edges(phi.id) if (not e.is_loop_carried and e.dst_port != "back")]
            if inits and inits[0].src_op in var_of:
                src_nid = inits[0].src_op
                val = convert_to_layout(var_of[src_nid], src_nid, phi.id, phi.shape)
                body.append(f"{indent * ind_lvl}_v{phi.id} = {val}")
            else:
                init_val = phi.attrs.get("init_val", None)
                shape = phi.shape
                dt = _gl_dtype(phi.dtype)
                if _is_scalar(shape):
                    if init_val is not None:
                        init_src = _format_const(init_val)
                    elif phi.attrs.get("init_expr") is not None:
                        init_src = str(phi.attrs.get("init_expr"))
                    else:
                        init_src = _format_const(0.0)
                    body.append(f"{indent * ind_lvl}_v{phi.id} = {init_src}")
                elif lv is None:
                    raise GluonLoweringUnsupported(f"Cannot initialize phi '{phi.name}' without layout")
                elif init_val is None or init_val == 0.0:
                    body.append(f"{indent * ind_lvl}_v{phi.id} = gl.zeros({list(shape)}, {dt}, layout={lv})")
                else:
                    body.append(f"{indent * ind_lvl}_v{phi.id} = gl.full({list(shape)}, {_format_const(init_val)}, {dt}, layout={lv})")
            var_of[phi.id] = f"_v{phi.id}"
        body.append(f"{indent * ind_lvl}for {ivar} in range({lb_expr}, {ub_expr}, {step}):")
        ind_lvl += 1
        for n in loop_nodes:
            if n.loop_id != loop_lid:
                raise GluonLoweringUnsupported(f"Raw Gluon lowering does not support nested loops (node {n.id} loop {n.loop_id})")
            emit_node(n, ind_lvl)
        for phi in sorted(phis_by_loop.get(loop_lid, []), key=lambda x: x.id):
            backs = [e for e in graph.in_edges(phi.id) if e.is_loop_carried or e.dst_port == "back"]
            if backs:
                src_nid = backs[0].src_op
                if src_nid not in var_of:
                    raise GluonLoweringUnsupported(f"Phi '{phi.name}' back source {src_nid} not emitted")
                val = convert_to_layout(var_of[src_nid], src_nid, phi.id, phi.shape)
                body.append(f"{indent * ind_lvl}_v{phi.id} = {val}")
        ind_lvl -= 1
        for phi in phis_by_loop.get(loop_lid, []):
            backs = [e for e in graph.in_edges(phi.id) if e.is_loop_carried or e.dst_port == "back"]
            if backs:
                src_nid = backs[0].src_op
                if graph.nodes[src_nid].loop_id == loop_lid:
                    var_of[src_nid] = f"_v{phi.id}"

    for n in post_nodes:
        emit_node(n, ind_lvl)

    func_name = f"lp_gl_{re.sub(r'[^0-9a-zA-Z_]', '_', graph.name or 'lp_kernel')}"
    sig = ", ".join(runtime_params)
    src_lines = [
        "import triton.experimental.gluon as gluon",
        "import triton.experimental.gluon.language as gl",
    ]
    if mma_used[0]:
        src_lines.append("from triton.experimental.gluon.language.nvidia.ampere import mma_v2")
    src_lines += [
        "",
        "@gluon.jit",
        f"def {func_name}({sig}):",
    ]
    if layout_defs:
        src_lines.extend(indent + l for l in layout_defs)
    else:
        src_lines.append(indent + "pass")
    src_lines.extend(body if body else [indent + "pass"])
    src = "\n".join(src_lines) + "\n"
    return GluonLoweringResult(
        source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        func_name=func_name,
        runtime_params=runtime_params,
        desc_specs={},
        repack_fns={},
        num_warps=num_warps,
        metadata={"raw_path": True, "num_stages": pipeline_plan.num_stages,
                  "warp_specialize": False, "prep_mode": None},
    )


__all__ = ["lower_raw_triton_to_gluon"]
