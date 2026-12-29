"""Triton TTIR -> LayPipe flat Graph extractor (Chapter 10.3 R2, pure Python, 0 C++ changes).

Parses Triton SSA TTIR text directly:
- Separates dataflow tensors from address/index pointer arithmetic (zero address-node pollution)
- Traces tt.load / tt.store / tt.descriptor_load pointers backwards to recover exact HbmBoundary
- Folds zero-copy tt.trans / tt.reshape (including multi-dim reshape+trans+reshape) into Edge.view_matrix
- Maps scf.for + iter_args + scf.yield into LoopInfo + explicit SSA phi nodes with is_loop_carried back-edges
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from laypipe.core.ir import (
    ArchSpec,
    Edge,
    F2Matrix,
    Graph,
    H100_SPEC,
    HbmBoundary,
    LoopInfo,
    Node,
    PtxasLedger,
    attach_linked_meta,
    axis_perm_view_matrix,
    build_hbm_bit_strides,
    compact_graph_ids,
    detect_arch_spec,
    matmul_f2,
)
from laypipe.runtime.cache import expand_tile_space
from laypipe.runtime.ptxas import parse_amdgcn_and_log, parse_ptx_and_log

# ---------------------------------------------------------------------------
# 1. Regex patterns for clean TTIR SSA parsing
# ---------------------------------------------------------------------------

_RE_FUNC = re.compile(r"tt\.func\s+(?:public\s+)?@([\w$]+)\((.*?)\)\s*(?:attributes|\{)")
_RE_PARAM = re.compile(r"(%[\w$]+)\s*:\s*(!tt\.(?:ptr|tensordesc)<[^>]+>|[\w<>]+)")
_RE_TENSOR_TYPE = re.compile(r"tensor<((?:\d+x)*)(!tt\.ptr<[^>]+>|[^>]+)>")
_RE_PTR_ELEM = re.compile(r"!tt\.ptr<([^>]+)>")
_RE_TENSORDESC_ELEM = re.compile(r"!tt\.tensordesc<tensor<((?:\d+x)*)([^>]+)>>")
_RE_DENSE_INT = re.compile(r"arith\.constant\s+dense<(-?\d+)>\s*:\s*tensor<")
_RE_SCALAR_INT = re.compile(r"arith\.constant\s+(-?\d+)\s*:\s*i\d+")
_RE_DENSE_FLOAT = re.compile(r"arith\.constant\s+dense<([^>\[\]]+)>\s*:\s*tensor<[^>]*f\d+>")
_RE_SCALAR_FLOAT = re.compile(r"arith\.constant\s+([-\d.eE+]+|0x[0-9a-fA-F]+)\s*:\s*f\d+")
_RE_ZERO_FLOAT = re.compile(r"arith\.constant\s+dense<0(?:\.0+)?(?:e[+-]\d+)?>\s*:\s*tensor<")
_RE_ASSIGN = re.compile(r"^(%[\w$]+(?::\d+)?)\s*=\s*(.+)$")
_RE_ORDER = re.compile(r"order\s*=\s*array<i32:\s*([^>]+)>")
_RE_AXIS = re.compile(r"axis\s*=\s*(\d+)")
_RE_SCF_FOR = re.compile(
    r"^(?:(%[\w$]+(?::\d+)?)\s*=\s*)?scf\.for\s+(%[\w$]+)\s*=\s*(%[\w$]+)\s+to\s+(%[\w$]+)\s+step\s+(%[\w$]+)(.*?)\{"
)
_RE_ITER_ARGS = re.compile(r"iter_args\(([^)]*)\)")
_RE_SSA_NAMES = re.compile(r"%[\w$]+(?:#\d+)?")


def _strip_loc(line: str) -> str:
    idx = line.find(" loc(")
    return line[:idx].strip() if idx != -1 else line.strip()


def _dtype_bits(dt: str) -> tuple[str, int]:
    d = dt.strip()
    mapping = {
        "f32": ("float32", 32), "i32": ("int32", 32), "ui32": ("uint32", 32),
        "f16": ("float16", 16), "bf16": ("bfloat16", 16), "i16": ("int16", 16),
        "f8E4M3FN": ("float8_e4m3fn", 8), "f8E5M2": ("float8_e5m2", 8),
        "f8E4M3FNUZ": ("float8_e4m3fnuz", 8), "i8": ("int8", 8), "ui8": ("uint8", 8),
        "i4": ("int4", 4), "i1": ("bool", 1), "f64": ("float64", 64), "i64": ("int64", 64),
    }
    if d in mapping:
        return mapping[d]
    if "f8" in d:
        return (d, 8)
    if "f16" in d or "bf16" in d:
        return (d, 16)
    if "f32" in d or "i32" in d:
        return (d, 32)
    return (d, 16)


def _parse_tensor_type(tstr: str) -> tuple[tuple[int, ...], str, int, bool] | None:
    """Return (shape, dtype_name, elem_bits, is_ptr_tensor) for a tensor<...> MLIR type."""
    m = _RE_TENSOR_TYPE.search(tstr)
    if not m:
        return None
    dims_raw, elem_raw = m.group(1), m.group(2).strip()
    shape = tuple(int(x) for x in dims_raw.rstrip("x").split("x") if x)
    pm = _RE_PTR_ELEM.match(elem_raw)
    if pm:
        dt, bits = _dtype_bits(pm.group(1))
        return shape, dt, bits, True
    dt, bits = _dtype_bits(elem_raw)
    return shape, dt, bits, False


def _is_pointer_or_index_type(tstr: str) -> bool:
    out_tstr = re.split(r"\s*(?:->|\bto\b)\s*", tstr)[-1]
    if "!tt.ptr<" in out_tstr or "!tt.tensordesc<" in out_tstr:
        return True
    parsed = _parse_tensor_type(out_tstr)
    if parsed is not None:
        _, dt, _, is_ptr = parsed
        return is_ptr or dt in ("int32", "int64", "bool")
    return out_tstr.strip() in ("i1", "i32", "i64", "index")


# ---------------------------------------------------------------------------
# 2. Backward pointer/stride tracer for exact HbmBoundary recovery
# ---------------------------------------------------------------------------

@dataclass
class _RawDef:
    lhs: str
    op: str
    rhs: str
    operands: tuple[str, ...]
    type_str: str


def _trace_ptr_and_strides(
    ptr_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    tile_shape: tuple[int, ...],
) -> tuple[str, tuple[int, ...]]:
    """Trace a TTIR pointer SSA expression backward to recover (base_param_name, per_axis_elem_strides).

    Handles arbitrary 2D/ND row-major, column-major, and transposed Triton pointer constructions
    built from tt.make_range + tt.expand_dims + tt.broadcast + arith.muli + tt.addptr + tt.splat.
    """
    ndim = len(tile_shape)
    base_name = ptr_ssa.lstrip("%")

    # 1. Find base parameter pointer name
    visited: set[str] = set()
    stack = [ptr_ssa]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur in params:
            base_name = cur.lstrip("%")
            break
        d = raw_defs.get(cur)
        if d is None:
            continue
        if d.op in ("tt.addptr", "tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.trans"):
            if d.operands:
                stack.append(d.operands[0])
        elif d.op == "tt.make_tensor_ptr":
            if d.operands:
                stack.append(d.operands[0])

    # 2. Trace element offset contribution of each tile axis (returns dict: axis -> elem_stride)
    memo: dict[str, dict[int, int]] = {}

    def _axis_strides(ssa: str, depth: int = 0) -> dict[int, int]:
        if ssa in memo or depth > 32:
            return memo.get(ssa, {})
        d = raw_defs.get(ssa)
        if d is None:
            return {}

        res: dict[int, int] = {}
        if d.op == "tt.make_range":
            res = {0: 1}
        elif d.op == "tt.expand_dims" and d.operands:
            sub = _axis_strides(d.operands[0], depth + 1)
            am = _RE_AXIS.search(d.rhs)
            ins_ax = int(am.group(1)) if am else 0
            for ax, st in sub.items():
                res[ax + 1 if ax >= ins_ax else ax] = st
        elif d.op == "tt.broadcast" and d.operands:
            res = dict(_axis_strides(d.operands[0], depth + 1))
        elif d.op == "tt.splat":
            res = {}
        elif d.op == "tt.trans" and d.operands:
            sub = _axis_strides(d.operands[0], depth + 1)
            om = _RE_ORDER.search(d.rhs)
            if om:
                perm = [int(x.strip()) for x in om.group(1).split(",")]
                inv = {src_ax: out_ax for out_ax, src_ax in enumerate(perm)}
                for ax, st in sub.items():
                    if ax in inv:
                        res[inv[ax]] = st
        elif d.op in ("arith.addi", "tt.addptr") and len(d.operands) >= 2:
            a = _axis_strides(d.operands[0], depth + 1)
            b = _axis_strides(d.operands[1], depth + 1)
            res = dict(a)
            for ax, st in b.items():
                if ax in res and (res[ax] < 0 or st < 0):
                    res[ax] = -1
                else:
                    res[ax] = res.get(ax, 0) + st
        elif d.op == "arith.muli" and len(d.operands) >= 2:
            op0, op1 = d.operands[0], d.operands[1]
            c0 = int_consts.get(op0)
            c1 = int_consts.get(op1)
            if c1 is not None:
                for ax, st in _axis_strides(op0, depth + 1).items():
                    res[ax] = (st * c1) if st > 0 else -1
            elif c0 is not None:
                for ax, st in _axis_strides(op1, depth + 1).items():
                    res[ax] = (st * c0) if st > 0 else -1
            else:
                # Multiplied by a dynamic runtime stride (e.g. `pm[:, None] * K`): mark as dynamic outer (-1)
                # so it never falsely aliases the unit-stride contiguous axis!
                sub = _axis_strides(op0, depth + 1) or _axis_strides(op1, depth + 1)
                res = {ax: -1 for ax in sub}
        elif d.op == "tt.make_tensor_ptr":
            # Fallback to row-major if symbolic strides
            res = {}

        memo[ssa] = res
        return res

    found = _axis_strides(ptr_ssa)
    # Build complete stride tuple; assign dynamic outer axes (-1) distinct pow2 tile strides above known axes
    default_st = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        default_st[i] = default_st[i + 1] * max(1, tile_shape[i + 1])

    if found and len(found) == ndim and all(v > 0 for v in found.values()):
        strides = tuple(found[ax] for ax in range(ndim))
    elif found:
        out_st = [0] * ndim
        running = 1
        for ax in range(ndim - 1, -1, -1):
            v = found.get(ax, 0)
            if v > 0:
                out_st[ax] = v
                running = max(running, v * max(1, tile_shape[ax]))
        for ax in range(ndim - 1, -1, -1):
            if out_st[ax] == 0:
                out_st[ax] = running if found.get(ax, 0) < 0 else default_st[ax]
                running = max(running, out_st[ax] * max(1, tile_shape[ax]))
        strides = tuple(out_st)
    else:
        strides = tuple(default_st)
    return base_name, strides


def _parse_mlir_float(tok: str) -> float | None:
    t = tok.strip()
    if t.startswith("0x") or t.startswith("0X"):
        import struct
        try:
            u = int(t, 16)
            if len(t) <= 10:
                return struct.unpack("!f", struct.pack("!I", u & 0xFFFFFFFF))[0]
            return struct.unpack("!d", struct.pack("!Q", u & 0xFFFFFFFFFFFFFFFF))[0]
        except Exception:
            return None
    try:
        return float(t)
    except Exception:
        return None


def _trace_scalar_expr(
    ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> str:
    """Trace a TTIR scalar index SSA expression back to clean symbolic Gluon Python syntax."""
    if depth > 24:
        return ssa.lstrip("%")
    if ssa in loop_ivars:
        return loop_ivars[ssa]
    if ssa in int_consts:
        return str(int_consts[ssa])
    if ssa in params:
        return ssa.lstrip("%")
    d = raw_defs.get(ssa)
    if d is None:
        return ssa.lstrip("%")
    if d.op == "tt.get_program_id":
        ax = 0
        if " y " in f" {d.rhs} " or " y:" in d.rhs:
            ax = 1
        elif " z " in f" {d.rhs} " or " z:" in d.rhs:
            ax = 2
        return f"gl.program_id({ax})"
    if d.op in ("arith.extsi", "arith.extui", "arith.trunci", "tt.splat") and d.operands:
        return _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if len(d.operands) >= 2:
        a = _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        b = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
        if d.op == "arith.muli":
            return f"({a} * {b})"
        if d.op == "arith.addi":
            return f"({a} + {b})"
        if d.op == "arith.subi":
            return f"({a} - {b})"
        if d.op in ("arith.divsi", "arith.divui"):
            return f"({a} // {b})"
        if d.op in ("arith.ceildivsi", "arith.ceildivui"):
            return f"((({a}) + ({b}) - 1) // ({b}))"
        if d.op in ("arith.remsi", "arith.remui"):
            return f"({a} % {b})"
        if d.op in ("arith.minsi", "arith.minui"):
            return f"gl.minimum({a}, {b})"
        if d.op in ("arith.maxsi", "arith.maxui"):
            return f"gl.maximum({a}, {b})"
    return ssa.lstrip("%")


def _trace_range_axis_and_base(
    ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> tuple[int, str] | None:
    """Trace a 2D broadcast index tensor back to `(axis_0_or_1, scalar_base_expr)` for causal mask detection.

    Matches patterns like `tt.broadcast(tt.expand_dims(tt.splat(base) + tt.make_range(0, N), axis=1))`
    -> `(0, base_expr)` (varies along row axis 0) or `axis=0` -> `(1, base_expr)` (varies along col axis 1).
    """
    if depth > 16:
        return None
    d = raw_defs.get(ssa)
    if d is None:
        return None
    if d.op == "tt.broadcast" and d.operands:
        return _trace_range_axis_and_base(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op == "tt.expand_dims" and d.operands:
        am = _RE_AXIS.search(d.rhs)
        exp_ax = int(am.group(1)) if am else 0
        # 1D tensor expanded at axis=1 varies along axis 0 (rows); expanded at axis=0 varies along axis 1 (cols)
        vary_ax = 0 if exp_ax == 1 else 1
        base = _trace_1d_range_base(d.operands[0], raw_defs, int_consts, params, loop_ivars, 0)
        return (vary_ax, base) if base is not None else None
    return None


def _trace_1d_range_base(
    ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> str | None:
    """Trace a 1D index vector `base + make_range(0, N)` back to `base_expr` (returns None if no make_range)."""
    if depth > 12:
        return None
    d = raw_defs.get(ssa)
    if d is None:
        return None
    if d.op == "tt.make_range":
        return "0"
    if d.op in ("arith.extsi", "arith.extui", "arith.trunci") and d.operands:
        return _trace_1d_range_base(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op == "arith.addi" and len(d.operands) >= 2:
        b0 = _trace_1d_range_base(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        b1 = _trace_1d_range_base(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
        if b0 is not None and b1 is None:
            sc = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars)
            return sc if b0 == "0" else f"({b0} + {sc})"
        if b1 is not None and b0 is None:
            sc = _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars)
            return sc if b1 == "0" else f"({sc} + {b1})"
    return None


def _trace_1d_ptr_affine(
    ptr_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> tuple[str, str]:
    """Recover symbolic `(base_offset_expr, elem_stride_expr)` for a 0D/1D pointer expression
    of the form `base_ptr + base_offset + arange(0, N) * elem_stride`.
    """
    if depth > 24 or ptr_ssa in params:
        return "0", "0"
    d = raw_defs.get(ptr_ssa)
    if d is None:
        return "0", "0"
    if d.op == "tt.make_range":
        return "0", "1"
    if d.op in ("arith.extsi", "arith.extui", "arith.trunci") and d.operands:
        return _trace_1d_ptr_affine(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op == "tt.splat" and d.operands:
        op0 = d.operands[0]
        if op0 in params:
            return "0", "0"
        d0 = raw_defs.get(op0)
        if d0 is not None and d0.op in ("tt.addptr", "tt.splat"):
            return _trace_1d_ptr_affine(op0, raw_defs, int_consts, params, loop_ivars, depth + 1)
        return _trace_scalar_expr(op0, raw_defs, int_consts, params, loop_ivars, depth + 1), "0"
    if d.op == "arith.muli" and len(d.operands) >= 2:
        b0, s0 = _trace_1d_ptr_affine(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        b1, s1 = _trace_1d_ptr_affine(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
        if s0 != "0" and s1 == "0":
            sc = b1 if b1 != "0" else _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
            nb = "0" if b0 == "0" else f"({b0} * {sc})"
            ns = sc if s0 == "1" else f"({s0} * {sc})"
            return nb, ns
        if s1 != "0" and s0 == "0":
            sc = b0 if b0 != "0" else _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
            nb = "0" if b1 == "0" else f"({sc} * {b1})"
            ns = sc if s1 == "1" else f"({sc} * {s1})"
            return nb, ns
        return _trace_scalar_expr(ptr_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1), "0"
    if d.op in ("tt.addptr", "arith.addi") and len(d.operands) >= 2:
        b0, s0 = _trace_1d_ptr_affine(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        op1 = d.operands[1]
        d1 = raw_defs.get(op1)
        if d1 is not None and (
            d1.op in ("tt.make_range", "tt.addptr", "tt.splat")
            or ("tensor<" in d1.type_str and d1.op in ("arith.addi", "arith.muli", "arith.extsi", "arith.extui", "arith.trunci"))
        ):
            b1, s1 = _trace_1d_ptr_affine(op1, raw_defs, int_consts, params, loop_ivars, depth + 1)
        else:
            b1, s1 = _trace_scalar_expr(op1, raw_defs, int_consts, params, loop_ivars, depth + 1), "0"
        base = b1 if b0 == "0" else (b0 if b1 == "0" else f"({b0} + {b1})")
        stride = s1 if s0 == "0" else (s0 if s1 == "0" else f"({s0} + {s1})")
        return base, stride
    return "0", "0"


def _trace_2d_ptr_coords(
    ptr_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
) -> tuple[str, str, str]:
    """Recover symbolic `(coord0_expr, coord1_expr, batch_offset_expr)` from a 2D TTIR pointer expression.

    Handles arbitrary pointer arithmetic of the form:
      `base_ptr + batch_off + (coord0 + arange(0, H))[:, None] * stride0 + (coord1 + arange(0, W))[None, :] * stride1`
    so non-TMA backends (e.g. Ampere `cp.async` Gluon) can emit exact coalesced pointer loads/stores.
    """
    ax_memo: dict[str, frozenset[int]] = {}

    def _axes_of(ssa: str, depth: int = 0) -> frozenset[int]:
        if ssa in ax_memo or depth > 32:
            return ax_memo.get(ssa, frozenset())
        d = raw_defs.get(ssa)
        if d is None:
            res: frozenset[int] = frozenset()
        elif d.op == "tt.make_range":
            res = frozenset({0})
        elif d.op == "tt.expand_dims" and d.operands:
            sub = _axes_of(d.operands[0], depth + 1)
            am = _RE_AXIS.search(d.rhs)
            ins_ax = int(am.group(1)) if am else 0
            res = frozenset((ax + 1 if ax >= ins_ax else ax) for ax in sub)
        elif d.op == "tt.broadcast" and d.operands:
            res = _axes_of(d.operands[0], depth + 1)
        elif d.op == "tt.splat":
            res = frozenset()
        elif d.op == "tt.trans" and d.operands:
            sub = _axes_of(d.operands[0], depth + 1)
            om = _RE_ORDER.search(d.rhs)
            if om:
                perm = [int(x.strip()) for x in om.group(1).split(",")]
                inv = {src_ax: out_ax for out_ax, src_ax in enumerate(perm)}
                res = frozenset(inv[ax] for ax in sub if ax in inv)
            else:
                res = sub
        elif d.op in ("arith.addi", "arith.subi", "arith.muli", "tt.addptr") and len(d.operands) >= 2:
            res = _axes_of(d.operands[0], depth + 1) | _axes_of(d.operands[1], depth + 1)
        else:
            res = frozenset()
        ax_memo[ssa] = res
        return res

    def _extract_1d_coord(ssa: str, depth: int = 0) -> str:
        """Unwrap stride multiplier & broadcast/expand_dims to recover scalar offset added to `tt.make_range`."""
        if depth > 32:
            return "0"
        d = raw_defs.get(ssa)
        if d is None:
            return "0"
        if d.op == "tt.make_range":
            return "0"
        if d.op in ("tt.broadcast", "tt.expand_dims", "arith.extsi", "arith.extui", "arith.trunci") and d.operands:
            return _extract_1d_coord(d.operands[0], depth + 1)
        if d.op == "arith.muli" and len(d.operands) >= 2:
            a0, a1 = _axes_of(d.operands[0]), _axes_of(d.operands[1])
            if a0 and not a1:
                return _extract_1d_coord(d.operands[0], depth + 1)
            if a1 and not a0:
                return _extract_1d_coord(d.operands[1], depth + 1)
            return "0"
        if d.op in ("arith.addi", "tt.addptr") and len(d.operands) >= 2:
            a0, a1 = _axes_of(d.operands[0]), _axes_of(d.operands[1])
            if a0 and not a1:
                c_sub = _extract_1d_coord(d.operands[0], depth + 1)
                c_sc = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars)
                return c_sc if c_sub == "0" else f"({c_sub} + {c_sc})"
            if a1 and not a0:
                c_sub = _extract_1d_coord(d.operands[1], depth + 1)
                c_sc = _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars)
                return c_sc if c_sub == "0" else f"({c_sc} + {c_sub})"
        return "0"

    c0_parts: list[str] = []
    c1_parts: list[str] = []
    batch_parts: list[str] = []

    def _collect(ssa: str, depth: int = 0) -> None:
        if depth > 32 or ssa in params:
            return
        d = raw_defs.get(ssa)
        if d is None:
            return
        if d.op in ("tt.splat", "tt.broadcast", "tt.expand_dims") and d.operands:
            _collect(d.operands[0], depth + 1)
            return
        if d.op == "tt.addptr" and len(d.operands) >= 2:
            _collect(d.operands[0], depth + 1)
            off = d.operands[1]
            axs = _axes_of(off)
            if axs == frozenset({0}):
                c = _extract_1d_coord(off)
                if c != "0":
                    c0_parts.append(c)
            elif axs == frozenset({1}):
                c = _extract_1d_coord(off)
                if c != "0":
                    c1_parts.append(c)
            elif not axs:
                sc = _trace_scalar_expr(off, raw_defs, int_consts, params, loop_ivars)
                if sc != "0":
                    batch_parts.append(sc)
            else:
                _collect(off, depth + 1)
            return
        if d.op == "arith.addi" and len(d.operands) >= 2:
            for opnd in d.operands[:2]:
                axs = _axes_of(opnd)
                if axs == frozenset({0}):
                    c = _extract_1d_coord(opnd)
                    if c != "0":
                        c0_parts.append(c)
                elif axs == frozenset({1}):
                    c = _extract_1d_coord(opnd)
                    if c != "0":
                        c1_parts.append(c)
                elif not axs:
                    sc = _trace_scalar_expr(opnd, raw_defs, int_consts, params, loop_ivars)
                    if sc != "0":
                        batch_parts.append(sc)
                else:
                    _collect(opnd, depth + 1)

    _collect(ptr_ssa)

    def _join_sum(parts: list[str]) -> str:
        if not parts:
            return "0"
        return parts[0] if len(parts) == 1 else "(" + " + ".join(parts) + ")"

    return _join_sum(c0_parts), _join_sum(c1_parts), _join_sum(batch_parts)


def _fuse_pure_elem_chains(
    nodes: dict[int, Node],
    edges: dict[int, Edge],
) -> tuple[dict[int, Node], dict[int, Edge]]:
    """Collapse maximal single-loop, same-shape, same-dtype pure `elem` DAGs (e.g. `tl.sigmoid = subf->exp->addf->divf->mulf`)
    into one canonical `elem` node while preserving the exact ordered micro-op list in `attrs['fused_ops']`."""
    in_by_n: dict[int, list[Edge]] = {}
    out_by_n: dict[int, list[Edge]] = {}
    for e in edges.values():
        in_by_n.setdefault(e.dst_op, []).append(e)
        out_by_n.setdefault(e.src_op, []).append(e)

    # Identify pure elem nodes eligible for absorption into their unique/common elem sink
    # Group connected pure elem components sharing (loop_id, phase, shape, dtype) with a SINGLE sink elem node
    elem_ids = [
        nid for nid, n in nodes.items()
        if n.kind == "elem" and not n.attrs.get("is_const_table") and n.attrs.get("causal_mask") is None
    ]
    if len(elem_ids) < 2:
        return nodes, edges

    # Build sink-rooted clusters: an elem node `u` is absorbed into sink `s` if ALL consumers of `u`
    # lie in the same (loop_id, phase, shape, dtype) elem cluster feeding `s` with identity views.
    absorbed_into: dict[int, int] = {}
    # Process in reverse topo order (approximate by descending node id since SSA is topo-sorted)
    for nid in sorted(elem_ids, reverse=True):
        n = nodes[nid]
        outs = out_by_n.get(nid, [])
        if not outs:
            continue
        # Check if every outgoing edge goes to an elem node in the same cluster (same loop/shape/dtype, identity view)
        sinks: set[int] = set()
        ok = True
        for oe in outs:
            if oe.is_loop_carried or oe.view_matrix is not None or oe.view_perm is not None:
                ok = False
                break
            dst = nodes[oe.dst_op]
            if (
                dst.kind != "elem"
                or dst.attrs.get("causal_mask") is not None
                or dst.loop_id != n.loop_id
                or dst.phase != n.phase
                or dst.shape != n.shape
                or dst.dtype != n.dtype
            ):
                ok = False
                break
            sinks.add(absorbed_into.get(dst.id, dst.id))
        if ok and len(sinks) == 1:
            absorbed_into[nid] = next(iter(sinks))

    if not absorbed_into:
        return nodes, edges

    clusters: dict[int, list[int]] = {}
    for u, s in absorbed_into.items():
        clusters.setdefault(s, []).append(u)

    new_nodes = dict(nodes)
    new_edges = dict(edges)
    next_eid = max(new_edges.keys(), default=-1) + 1

    for sink_id, members in clusters.items():
        member_set = set(members) | {sink_id}
        ordered = sorted(member_set)  # SSA order == valid topological order!
        sink_n = new_nodes[sink_id]

        # Collect external incoming edges (deduped by (src_op, view_perm))
        ext_edges: list[Edge] = []
        ext_key_to_idx: dict[tuple[int, tuple[int, ...] | None], int] = {}
        # Map internal node id -> micro-op step index
        node_to_step: dict[int, int] = {}
        fused_ops: list[dict[str, Any]] = []

        for mid in ordered:
            mn = nodes[mid]
            m_ins = in_by_n.get(mid, [])
            raw_ops = mn.attrs.get("expr_operands")
            step_args: list[tuple[str, Any]] = []
            if raw_ops is not None:
                in_cursor = 0
                for kind_tok, val_tok in raw_ops:
                    if kind_tok == "const":
                        step_args.append(("const", val_tok))
                    else:
                        if in_cursor < len(m_ins):
                            ie = m_ins[in_cursor]
                            in_cursor += 1
                            if ie.src_op in node_to_step:
                                step_args.append(("tmp", node_to_step[ie.src_op]))
                            else:
                                ek = (ie.src_op, ie.view_perm)
                                if ek not in ext_key_to_idx:
                                    ext_key_to_idx[ek] = len(ext_edges)
                                    ext_edges.append(ie)
                                step_args.append(("ext", ext_key_to_idx[ek]))
            else:
                for ie in m_ins:
                    if ie.src_op in node_to_step:
                        step_args.append(("tmp", node_to_step[ie.src_op]))
                    else:
                        ek = (ie.src_op, ie.view_perm)
                        if ek not in ext_key_to_idx:
                            ext_key_to_idx[ek] = len(ext_edges)
                            ext_edges.append(ie)
                        step_args.append(("ext", ext_key_to_idx[ek]))
            node_to_step[mid] = len(fused_ops)
            fused_ops.append({"op": mn.attrs.get("op", "arith.mulf"), "args": step_args})

        # Remove absorbed nodes and all internal/old incoming edges into cluster
        for eid, e in list(new_edges.items()):
            if e.dst_op in member_set:
                del new_edges[eid]
        for u in members:
            new_nodes.pop(u, None)

        # Wire deduplicated external inputs directly into sink_id
        for ie in ext_edges:
            new_edges[next_eid] = Edge(
                id=next_eid,
                src_op=ie.src_op,
                dst_op=sink_id,
                dst_port="in",
                shape=ie.shape,
                dtype=ie.dtype,
                elem_bits=ie.elem_bits,
                view_matrix=ie.view_matrix,
                view_perm=ie.view_perm,
                is_loop_carried=ie.is_loop_carried,
                buffer_name=ie.buffer_name,
            )
            next_eid += 1

        new_attrs = dict(sink_n.attrs)
        new_attrs["fused_ops"] = fused_ops
        new_nodes[sink_id] = Node(
            id=sink_n.id,
            kind=sink_n.kind,
            name=f"fused_{sink_n.name}",
            loop_id=sink_n.loop_id,
            phase=sink_n.phase,
            shape=sink_n.shape,
            dtype=sink_n.dtype,
            elem_bits=sink_n.elem_bits,
            contraction_axes=sink_n.contraction_axes,
            free_axes=sink_n.free_axes,
            hbm_boundary=sink_n.hbm_boundary,
            attrs=new_attrs,
        )

    return new_nodes, new_edges


# ---------------------------------------------------------------------------
# 3. Main extractor: TTIR text -> LayPipe Graph
# ---------------------------------------------------------------------------

@dataclass
class _ViewAlias:
    """Folded zero-copy view chain: target_ssa is a pure view of root_ssa."""

    root_ssa: str
    root_shape: tuple[int, ...]
    cur_shape: tuple[int, ...]
    view_matrix: F2Matrix | None
    view_perm: tuple[int, ...] | None


def extract_ttir_graph(
    ttir_text: str,
    *,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec = H100_SPEC,
    fuse_elem_chains: bool = False,
    tensor_strides: dict[str, tuple[int, ...]] | None = None,
) -> Graph:
    """Extract a clean LayPipe Graph directly from Triton TTIR MLIR text."""
    lines = ttir_text.splitlines()
    static_set = set(static_weights)
    stride_hints = dict(tensor_strides or {})

    fn_name = "triton_kernel"
    params: dict[str, str] = {}
    param_order: list[tuple[str, str]] = []
    for line in lines:
        m = _RE_FUNC.search(line)
        if m:
            fn_name = m.group(1)
            for pm in _RE_PARAM.finditer(m.group(2)):
                params[pm.group(1)] = pm.group(2)
                param_order.append((pm.group(1).lstrip("%"), pm.group(2)))
            break

    nodes: dict[int, Node] = {}
    edges: dict[int, Edge] = {}
    loops: dict[int, LoopInfo] = {}
    loop_bounds: dict[int, dict[str, Any]] = {}
    loop_ivars: dict[str, str] = {}

    raw_defs: dict[str, _RawDef] = {}
    int_consts: dict[str, int] = {}
    float_consts: dict[str, float] = {}
    const_data_ssas: set[str] = set()
    zero_float_consts: set[str] = set()
    # Maps SSA name -> (node_id, shape, dtype, elem_bits)
    ssa_to_node: dict[str, tuple[int, tuple[int, ...], str, int]] = {}
    # Maps SSA name -> folded zero-copy view alias
    view_aliases: dict[str, _ViewAlias] = {}
    # Pending expand_dims on data tensors (collapsed with following tt.broadcast)
    pending_expand: dict[str, tuple[str, int]] = {}

    next_nid = 0
    next_eid = 0
    next_lid = 0
    # Loop stack records: (loop_id, res_prefix, iter_arg_phis: list[(iter_ssa, phi_id, shape, dtype, bits)])
    loop_stack: list[tuple[int, str | None, list[tuple[str, int, tuple[int, ...], str, int]]]] = []
    # Explicit brace stack ("for" | "if" | "other", optional result prefix) so scf.if inside scf.for
    # never pops loop_stack and scf.if return values remain wired into dataflow!
    brace_stack: list[tuple[str, str | None]] = []
    seen_loop = False

    def cur_loop_id() -> int | None:
        return loop_stack[-1][0] if loop_stack else None

    def cur_phase() -> str:
        if loop_stack:
            return "in_loop"
        return "epilogue" if seen_loop else "prologue"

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
        view_matrix: F2Matrix | None = None,
        view_perm: tuple[int, ...] | None = None,
        is_loop_carried: bool = False,
        buffer_name: str = "",
    ) -> Edge:
        nonlocal next_eid
        eid = next_eid
        next_eid += 1
        e = Edge(
            id=eid,
            src_op=src_op,
            dst_op=dst_op,
            dst_port=dst_port,
            shape=shape,
            dtype=dtype,
            elem_bits=elem_bits,
            view_matrix=view_matrix,
            view_perm=view_perm,
            is_loop_carried=is_loop_carried,
            buffer_name=buffer_name,
        )
        edges[eid] = e
        return e

    def resolve_source(ssa: str) -> tuple[int, tuple[int, ...], str, int, F2Matrix | None, tuple[int, ...] | None, str] | None:
        """Resolve an operand SSA (unwrapping folded zero-copy views) to its producer Node & view."""
        if ssa in view_aliases:
            va = view_aliases[ssa]
            base = ssa_to_node.get(va.root_ssa)
            if base is None:
                return None
            nid, shape, dt, bits = base
            return nid, shape, dt, bits, va.view_matrix, va.view_perm, va.root_ssa
        if ssa in pending_expand and pending_expand[ssa][0] != ssa:
            src_ssa, _ = pending_expand[ssa]
            return resolve_source(src_ssa)
        base = ssa_to_node.get(ssa)
        if base is None:
            return None
        nid, shape, dt, bits = base
        return nid, shape, dt, bits, None, None, ssa

    def _record_raw(lhs: str, rhs: str) -> _RawDef:
        op_token = rhs.split()[0].strip('"')
        colon_idx = rhs.rfind(" : ")
        op_part = rhs[:colon_idx] if colon_idx != -1 else rhs
        type_str = rhs[colon_idx + 3 :] if colon_idx != -1 else ""
        # Strip attribute braces {...} or <{...}> before scanning operand SSA names
        clean_ops = re.sub(r"<?\{[^}]*\}>?", " ", op_part)
        operands = tuple(_RE_SSA_NAMES.findall(clean_ops))
        rd = _RawDef(lhs=lhs, op=op_token, rhs=rhs, operands=operands, type_str=type_str)
        raw_defs[lhs] = rd
        return rd

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        raw = _strip_loc(lines[i])
        i += 1
        if not raw or raw.startswith(("#", "//", "module", "tt.func", "tt.return", "^bb")):
            continue

        # --- Closing brace (or `} else {`) of scf.for / scf.if / function ---
        if raw.startswith("}"):
            if raw.endswith("{"):
                # `} else {` stays inside the same scf.if scope
                continue
            kind_closed, _ = brace_stack.pop() if brace_stack else ("other", None)
            if kind_closed == "for" and loop_stack:
                loop_stack.pop()
                if not loop_stack:
                    seen_loop = True
            continue

        # --- scf.if inside or outside scf.for: track brace depth and optional result prefix ---
        if_m = re.match(r"^(?:(%[\w$]+(?::\d+)?)\s*=\s*)?scf\.if\b", raw)
        if if_m and raw.endswith("{"):
            if_res = if_m.group(1).split(":")[0] if if_m.group(1) else None
            brace_stack.append(("if", if_res))
            continue

        # --- scf.yield: close loop-carried back-edges for scf.for, or bind result SSA for scf.if ---
        if raw.startswith("scf.yield"):
            colon = raw.rfind(" : ")
            yield_part = raw[:colon] if colon != -1 else raw
            yield_vals = _RE_SSA_NAMES.findall(yield_part)
            if brace_stack and brace_stack[-1][0] == "for" and loop_stack:
                lid, res_prefix, phi_entries = loop_stack[-1]
                for idx, (y_ssa, (_, phi_id, shape, dt, bits)) in enumerate(zip(yield_vals, phi_entries)):
                    src = resolve_source(y_ssa)
                    if src is not None:
                        src_nid, s_shape, s_dt, s_bits, vm, vp, buf_n = src
                        add_edge(
                            src_nid, phi_id, "back",
                            shape=s_shape, dtype=s_dt, elem_bits=s_bits,
                            view_matrix=vm, view_perm=vp,
                            is_loop_carried=True, buffer_name=buf_n,
                        )
                        if res_prefix is not None:
                            out_key = f"{res_prefix}#{idx}" if len(phi_entries) > 1 else res_prefix
                            ssa_to_node[out_key] = (src_nid, shape, dt, bits)
            elif brace_stack and brace_stack[-1][0] == "if" and brace_stack[-1][1] is not None:
                if_res = brace_stack[-1][1]
                for idx, y_ssa in enumerate(yield_vals):
                    src = resolve_source(y_ssa)
                    if src is not None:
                        out_key = f"{if_res}#{idx}" if len(yield_vals) > 1 else if_res
                        ssa_to_node.setdefault(out_key, (src[0], src[1], src[2], src[3]))
            continue

        # --- scf.for loop header ---
        fm = _RE_SCF_FOR.match(raw)
        if fm:
            brace_stack.append(("for", None))
            res_raw, ivar, lb_ssa, ub_ssa, step_ssa, rest = fm.groups()
            res_prefix = res_raw.split(":")[0] if res_raw else None
            lid = next_lid
            next_lid += 1
            lb = int_consts.get(lb_ssa)
            ub = int_consts.get(ub_ssa)
            st = int_consts.get(step_ssa, 1)
            trip = ((ub - lb + st - 1) // st) if (lb is not None and ub is not None and st and st > 0) else None
            loops[lid] = LoopInfo(
                loop_id=lid,
                depth=len(loop_stack) + 1,
                trip_count_est=trip,
                is_pipelined=True,
                var_name=ivar.lstrip("%"),
                step=st or 1,
            )
            loop_ivars[ivar] = f"k_{lid}"
            loop_bounds[lid] = {
                "ivar": f"k_{lid}",
                "lb_expr": _trace_scalar_expr(lb_ssa, raw_defs, int_consts, params, loop_ivars),
                "ub_expr": _trace_scalar_expr(ub_ssa, raw_defs, int_consts, params, loop_ivars),
                "step": int(st or 1),
            }

            # Parse iter_args(%a_27 = %a, %m_28 = %m, ...) and output types -> (...)
            phi_entries: list[tuple[str, int, tuple[int, ...], str, int]] = []
            im = _RE_ITER_ARGS.search(rest)
            ret_types_part = rest.split("->")[-1] if "->" in rest else ""
            ret_types = re.findall(r"tensor<[^>]+>|i\d+|f\d+", ret_types_part)

            loop_stack.append((lid, res_prefix, phi_entries))
            if im:
                pairs = [p.strip() for p in im.group(1).split(",") if "=" in p]
                for idx, pair in enumerate(pairs):
                    iter_ssa, init_ssa = [x.strip() for x in pair.split("=", 1)]
                    tstr = ret_types[idx] if idx < len(ret_types) else ""
                    parsed = _parse_tensor_type(tstr)
                    if parsed is None:
                        continue
                    shape, dt, bits, is_ptr = parsed
                    if is_ptr:
                        continue
                    is_const_init = init_ssa in const_data_ssas
                    init_val = float_consts.get(init_ssa, 0.0 if init_ssa in zero_float_consts else None)
                    phi = add_node(
                        "phi",
                        f"phi_{iter_ssa.lstrip('%')}_L{lid}",
                        shape=shape, dtype=dt, elem_bits=bits,
                        free_axes=tuple(range(len(shape))),
                        attrs={"iter_ssa": iter_ssa, "loop_id": lid, "const_init": is_const_init, "init_val": init_val},
                    )
                    if not is_const_init:
                        src = resolve_source(init_ssa)
                        if src is not None:
                            src_nid, s_shape, s_dt, s_bits, vm, vp, buf_n = src
                            add_edge(
                                src_nid, phi.id, "init",
                                shape=s_shape, dtype=s_dt, elem_bits=s_bits,
                                view_matrix=vm, view_perm=vp, buffer_name=buf_n,
                            )
                    ssa_to_node[iter_ssa] = (phi.id, shape, dt, bits)
                    phi_entries.append((iter_ssa, phi.id, shape, dt, bits))
            continue

        # --- tt.store (no LHS assignment) ---
        if raw.startswith(("tt.store ", "tt.descriptor_store ")):
            is_desc = raw.startswith("tt.descriptor_store")
            colon = raw.rfind(" : ")
            op_part = raw[:colon] if colon != -1 else raw
            type_str = raw[colon + 3 :] if colon != -1 else ""
            clean_ops = re.sub(r"\{[^}]*\}", " ", op_part)
            operands = _RE_SSA_NAMES.findall(clean_ops)
            if is_desc and len(operands) >= 2:
                desc_ssa, val_ssa = operands[0], operands[-1]
                coord_ssas = operands[1:-1]
                coord_exprs = tuple(
                    _trace_scalar_expr(cs, raw_defs, int_consts, params, loop_ivars) for cs in coord_ssas
                )
                parsed = _parse_tensor_type(type_str)
                if parsed is not None:
                    shape, dt, bits, _ = parsed
                    bname_st = desc_ssa.lstrip("%")
                    if bname_st in stride_hints and len(stride_hints[bname_st]) == len(shape):
                        use_st = tuple(int(x) for x in stride_hints[bname_st])
                    else:
                        default_st = [1] * len(shape)
                        for ax in range(len(shape) - 2, -1, -1):
                            default_st[ax] = default_st[ax + 1] * max(1, shape[ax + 1])
                        use_st = tuple(default_st)
                    hb = HbmBoundary(
                        tensor_name=bname_st, dtype=dt, elem_bits=bits,
                        base_bytes=0, bit_strides=build_hbm_bit_strides(shape, use_st, bits),
                        valid_shape=shape, mutability="output_abi",
                    )
                    sn = add_node("store", f"store_{hb.tensor_name}", shape=shape, dtype=dt, elem_bits=bits,
                                  free_axes=tuple(range(len(shape))), hbm_boundary=hb,
                                  attrs={"elem_strides": use_st, "is_descriptor": True, "coord_exprs": coord_exprs})
                    src = resolve_source(val_ssa)
                    if src:
                        add_edge(src[0], sn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
            elif len(operands) >= 2:
                ptr_ssa, val_ssa = operands[0], operands[1]
                has_mask = len(operands) >= 3
                parsed = _parse_tensor_type(type_str)
                if parsed is not None:
                    shape, dt, bits, _ = parsed
                    bname, strides = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, shape)
                    hb = HbmBoundary(
                        tensor_name=bname, dtype=dt, elem_bits=bits,
                        base_bytes=0, bit_strides=build_hbm_bit_strides(shape, strides, bits),
                        valid_shape=shape, mutability="output_abi", has_mask=has_mask,
                    )
                    st_attrs: dict[str, Any] = {"elem_strides": strides, "is_descriptor": False}
                    if len(shape) == 2:
                        c0, c1, b_off = _trace_2d_ptr_coords(ptr_ssa, raw_defs, int_consts, params, loop_ivars)
                        st_attrs["ptr_param"] = bname
                        st_attrs["coord_exprs"] = (c0, c1)
                        st_attrs["ptr_batch_offset"] = b_off
                    sn = add_node("store", f"store_{bname}", shape=shape, dtype=dt, elem_bits=bits,
                                  free_axes=tuple(range(len(shape))), hbm_boundary=hb,
                                  attrs=st_attrs)
                    src = resolve_source(val_ssa)
                    if src:
                        add_edge(src[0], sn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
            continue

        # --- Multi-line "tt.reduce" op ---
        am = _RE_ASSIGN.match(raw)
        if not am:
            continue
        lhs, rhs = am.group(1), am.group(2)

        if rhs.startswith('"tt.reduce"') or rhs.startswith("tt.reduce"):
            block_lines = [rhs]
            while i < n_lines and not block_lines[-1].strip().startswith("})"):
                block_lines.append(_strip_loc(lines[i]))
                i += 1
            full_text = " ".join(block_lines)
            in_ssa_m = re.search(r'"?tt\.reduce"?\((%[\w$]+)\)', full_text)
            ax_m = _RE_AXIS.search(full_text)
            tail_m = re.search(r"\}\)\s*:\s*\(([^)]+)\)\s*->\s*(.+)$", full_text)
            if in_ssa_m and tail_m:
                in_ssa = in_ssa_m.group(1)
                axis = int(ax_m.group(1)) if ax_m else 0
                out_parsed = _parse_tensor_type(tail_m.group(2))
                in_parsed = _parse_tensor_type(tail_m.group(1))
                if out_parsed and in_parsed:
                    out_shape, dt, bits, _ = out_parsed
                    in_shape = in_parsed[0]
                    if "maxnumf" in full_text or "maximumf" in full_text or "maxsi" in full_text:
                        rtype = "max"
                    elif "minnumf" in full_text or "minimumf" in full_text:
                        rtype = "min"
                    elif "mulf" in full_text:
                        rtype = "prod"
                    else:
                        rtype = "sum"
                    free_axes = tuple(ax for ax in range(len(in_shape)) if ax != axis)
                    rn = add_node(
                        "reduce", f"reduce_{rtype}_{lhs.lstrip('%')}",
                        shape=out_shape, dtype=dt, elem_bits=bits,
                        contraction_axes=(axis,), free_axes=free_axes,
                        attrs={"reduce_type": rtype, "axis": axis, "dim": axis, "ssa": lhs},
                    )
                    src = resolve_source(in_ssa)
                    if src:
                        add_edge(src[0], rn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                    ssa_to_node[lhs] = (rn.id, out_shape, dt, bits)
            continue

        rd = _record_raw(lhs, rhs)

        # --- Constants: omit uniform splat constants (0 cost under any layout), keep non-uniform `dense<[...]` tables ---
        if rd.op == "arith.constant":
            if m := _RE_SCALAR_INT.search(rhs):
                int_consts[lhs] = int(m.group(1))
                continue
            if m := _RE_DENSE_INT.search(rhs):
                int_consts[lhs] = int(m.group(1))
                continue
            if m := _RE_SCALAR_FLOAT.search(rhs):
                fv = _parse_mlir_float(m.group(1))
                if fv is not None:
                    float_consts[lhs] = fv
                    if fv == 0.0:
                        zero_float_consts.add(lhs)
                const_data_ssas.add(lhs)
                continue
            if "dense<[" not in rhs:
                if m := _RE_DENSE_FLOAT.search(rhs):
                    fv = _parse_mlir_float(m.group(1))
                    if fv is not None:
                        float_consts[lhs] = fv
                if _RE_ZERO_FLOAT.search(rhs):
                    zero_float_consts.add(lhs)
                    float_consts.setdefault(lhs, 0.0)
                const_data_ssas.add(lhs)
                continue
            parsed = _parse_tensor_type(rd.type_str)
            if parsed and not parsed[3]:
                shape, dt, bits, _ = parsed
                cn = add_node(
                    "elem", f"const_table_{lhs.lstrip('%')}",
                    shape=shape, dtype=dt, elem_bits=bits,
                    free_axes=tuple(range(len(shape))),
                    attrs={"is_const_table": True, "ssa": lhs},
                )
                ssa_to_node[lhs] = (cn.id, shape, dt, bits)
            continue

        if rd.op == "tt.splat" and rd.operands:
            op0 = rd.operands[0]
            if op0 in float_consts:
                float_consts[lhs] = float_consts[op0]
                const_data_ssas.add(lhs)
                if float_consts[lhs] == 0.0:
                    zero_float_consts.add(lhs)
                continue
            if op0 in ssa_to_node and ssa_to_node[op0][1] == ():
                # Splat of a live 0D scalar load (e.g., DeepSeek-V3 blockwise FP8 scale `sb`):
                # keep as 0D scalar alias so 1D `(M,1) * splat(sb)` stays 1D before broadcast!
                ssa_to_node[lhs] = ssa_to_node[op0]
                continue

        # --- Global Loads (tt.load & tt.descriptor_load) ---
        if rd.op in ("tt.load", "tt.descriptor_load"):
            is_desc = rd.op == "tt.descriptor_load"
            parsed = _parse_tensor_type(rd.type_str)
            if parsed is None:
                # 0D scalar pointer load: `tt.load %ptr : !tt.ptr<f32>`
                pm_sc = _RE_PTR_ELEM.search(rd.type_str) if not is_desc else None
                if pm_sc is None:
                    continue
                dt, bits = _dtype_bits(pm_sc.group(1))
                shape = ()
                ptr_ssa = rd.operands[0]
                has_mask = len(rd.operands) >= 2
                bname, _ = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, (1,))
                base_e, _ = _trace_1d_ptr_affine(ptr_ssa, raw_defs, int_consts, params, loop_ivars)
                mut = "static_weight" if bname in static_set else "dynamic"
                hb = HbmBoundary(
                    tensor_name=bname, dtype=dt, elem_bits=bits,
                    base_bytes=0, bit_strides=(), valid_shape=(),
                    mutability=mut, has_mask=has_mask,
                )
                ln = add_node(
                    "load", f"load_{bname}",
                    shape=(), dtype=dt, elem_bits=bits, free_axes=(), hbm_boundary=hb,
                    attrs={
                        "ssa": lhs, "is_descriptor": False, "is_scalar": True,
                        "ptr_param": bname, "ptr_base_expr": base_e, "ptr_elem_stride_expr": "0",
                        "elem_strides": (),
                    },
                )
                ssa_to_node[lhs] = (ln.id, (), dt, bits)
                continue
            shape, dt, bits, _ = parsed
            extra_load_attrs: dict[str, Any] = {"ssa": lhs, "is_descriptor": is_desc}
            if is_desc:
                bname = rd.operands[0].lstrip("%") if rd.operands else lhs.lstrip("%")
                coord_exprs = tuple(
                    _trace_scalar_expr(cs, raw_defs, int_consts, params, loop_ivars) for cs in rd.operands[1:]
                )
                extra_load_attrs["coord_exprs"] = coord_exprs
                if bname in stride_hints and len(stride_hints[bname]) == len(shape):
                    strides = tuple(int(x) for x in stride_hints[bname])
                else:
                    default_st = [1] * len(shape)
                    for ax in range(len(shape) - 2, -1, -1):
                        default_st[ax] = default_st[ax + 1] * max(1, shape[ax + 1])
                    strides = tuple(default_st)
                has_mask = False
            else:
                ptr_ssa = rd.operands[0]
                has_mask = len(rd.operands) >= 2
                bname, strides = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, shape)
                if len(shape) == 1:
                    base_e, st_e = _trace_1d_ptr_affine(ptr_ssa, raw_defs, int_consts, params, loop_ivars)
                    extra_load_attrs["ptr_param"] = bname
                    extra_load_attrs["ptr_base_expr"] = base_e
                    extra_load_attrs["ptr_elem_stride_expr"] = st_e if st_e != "0" else "1"
                elif len(shape) == 2:
                    c0, c1, b_off = _trace_2d_ptr_coords(ptr_ssa, raw_defs, int_consts, params, loop_ivars)
                    extra_load_attrs["ptr_param"] = bname
                    extra_load_attrs["coord_exprs"] = (c0, c1)
                    extra_load_attrs["ptr_batch_offset"] = b_off
            extra_load_attrs["elem_strides"] = strides
            mut = "static_weight" if bname in static_set else "dynamic"
            hb = HbmBoundary(
                tensor_name=bname, dtype=dt, elem_bits=bits,
                base_bytes=0, bit_strides=build_hbm_bit_strides(shape, strides, bits),
                valid_shape=shape, mutability=mut, has_mask=has_mask,
            )
            ln = add_node(
                "load", f"load_{bname}_{lhs.lstrip('%')}",
                shape=shape, dtype=dt, elem_bits=bits,
                free_axes=tuple(range(len(shape))),
                hbm_boundary=hb,
                attrs=extra_load_attrs,
            )
            ssa_to_node[lhs] = (ln.id, shape, dt, bits)
            continue

        # --- Skip pure pointer / scalar / index arithmetic ---
        if rd.op not in ("tt.dot", "arith.select") and _is_pointer_or_index_type(rd.type_str):
            continue

        # --- Zero-copy views folded into Edge.view_matrix (tt.trans & tt.reshape) ---
        if rd.op == "tt.trans" and rd.operands:
            src_ssa = rd.operands[0]
            om = _RE_ORDER.search(rhs)
            arrow = rd.type_str.split("->")
            in_p = _parse_tensor_type(arrow[0]) if len(arrow) >= 2 else None
            out_p = _parse_tensor_type(arrow[1]) if len(arrow) >= 2 else None
            if om and in_p and out_p and (src_ssa in ssa_to_node or src_ssa in view_aliases):
                perm = tuple(int(x.strip()) for x in om.group(1).split(","))
                vm_step = axis_perm_view_matrix(in_p[0], perm)
                if src_ssa in view_aliases:
                    prev = view_aliases[src_ssa]
                    comp_vm = (
                        matmul_f2(vm_step, prev.view_matrix)
                        if (vm_step is not None and prev.view_matrix is not None)
                        else (vm_step or prev.view_matrix)
                    )
                    if comp_vm is not None and comp_vm.is_identity():
                        comp_vm = None
                    comp_perm: tuple[int, ...] | None = None
                    if prev.view_perm is not None and len(perm) == len(prev.view_perm):
                        cand_p = tuple(prev.view_perm[p] for p in perm)
                        if cand_p != tuple(range(len(cand_p))):
                            comp_perm = cand_p
                    elif prev.view_matrix is None and len(out_p[0]) == len(prev.root_shape):
                        if perm != tuple(range(len(perm))):
                            comp_perm = perm
                    view_aliases[lhs] = _ViewAlias(
                        root_ssa=prev.root_ssa,
                        root_shape=prev.root_shape,
                        cur_shape=out_p[0],
                        view_matrix=comp_vm,
                        view_perm=comp_perm,
                    )
                else:
                    view_aliases[lhs] = _ViewAlias(
                        root_ssa=src_ssa,
                        root_shape=in_p[0],
                        cur_shape=out_p[0],
                        view_matrix=vm_step,
                        view_perm=perm,
                    )
                continue

        if rd.op == "tt.reshape" and rd.operands:
            src_ssa = rd.operands[0]
            arrow = rd.type_str.split("->")
            in_p = _parse_tensor_type(arrow[0]) if len(arrow) >= 2 else None
            out_p = _parse_tensor_type(arrow[1]) if len(arrow) >= 2 else None
            # Detect generic sub-byte unpack idiom (`tt.join` + `tt.reshape` expanding last dim by `pack_factor = 8 // b`)!
            if in_p and out_p and len(in_p[0]) >= 3 and len(out_p[0]) == 2:
                src_d = raw_defs.get(src_ssa)
                if src_d is not None and src_d.op == "tt.join":
                    def _collect_join_lanes(j_ssa: str, dead_join: set[str]) -> list[str]:
                        jd = raw_defs.get(j_ssa)
                        if jd is not None and jd.op == "tt.reshape" and len(jd.operands) == 1:
                            inner = raw_defs.get(jd.operands[0])
                            if inner is not None and inner.op == "tt.join":
                                dead_join.add(j_ssa)
                                return _collect_join_lanes(jd.operands[0], dead_join)
                        if jd is not None and jd.op == "tt.join" and len(jd.operands) == 2:
                            dead_join.add(j_ssa)
                            left = _collect_join_lanes(jd.operands[0], dead_join)
                            right = _collect_join_lanes(jd.operands[1], dead_join)
                            if len(left) == len(right):
                                # Interleaving `left` and `right` matches `tt.reshape(tt.join(left, right))`
                                return [x for pair in zip(left, right) for x in pair]
                            return left + right
                        return [j_ssa]

                    def _trace_subbyte_lane(lane_ssa: str) -> tuple[str, int, int, bool, float, set[str]] | None:
                        """Trace `((wq >> shift) & mask).to(fp) [- zp]` -> `(load_ssa, shift, mask, signed, zp, dead_ssas)`."""
                        dead: set[str] = set()
                        cur = lane_ssa
                        zp = 0.0
                        d_cur = raw_defs.get(cur)
                        if d_cur is not None and d_cur.op == "arith.subf" and len(d_cur.operands) >= 2 and d_cur.operands[1] in float_consts:
                            zp = float(float_consts[d_cur.operands[1]])
                            dead.add(cur)
                            cur = d_cur.operands[0]
                            d_cur = raw_defs.get(cur)
                        if d_cur is None or d_cur.op not in ("arith.uitofp", "arith.sitofp") or not d_cur.operands:
                            return None
                        is_signed = (d_cur.op == "arith.sitofp")
                        dead.add(cur)
                        cur = d_cur.operands[0]
                        d_cur = raw_defs.get(cur)
                        mask_v = 0
                        if d_cur is not None and d_cur.op == "arith.andi" and len(d_cur.operands) >= 2 and d_cur.operands[1] in int_consts:
                            mask_v = int(int_consts[d_cur.operands[1]])
                            dead.add(cur)
                            cur = d_cur.operands[0]
                            d_cur = raw_defs.get(cur)
                        shift_v = 0
                        if d_cur is not None and d_cur.op in ("arith.shrui", "arith.shrsi") and len(d_cur.operands) >= 2 and d_cur.operands[1] in int_consts:
                            shift_v = int(int_consts[d_cur.operands[1]])
                            dead.add(cur)
                            cur = d_cur.operands[0]
                            d_cur = raw_defs.get(cur)
                        if d_cur is not None and d_cur.op in ("tt.descriptor_load", "tt.load") and cur in ssa_to_node:
                            return cur, shift_v, mask_v, is_signed, zp, dead
                        return None

                    dead_join_ssas: set[str] = set()
                    lanes = _collect_join_lanes(src_ssa, dead_join_ssas)
                    pf = len(lanes)
                    if pf in (2, 4) and out_p[0][0] == in_p[0][0]:
                        elem_b = 8 // pf
                        exp_mask = (1 << elem_b) - 1
                        traced = [_trace_subbyte_lane(ls) for ls in lanes]
                        if all(t is not None for t in traced):
                            ld_ssas = {t[0] for t in traced}
                            shifts = [t[1] for t in traced]
                            masks = {t[2] for t in traced}
                            signeds = {t[3] for t in traced}
                            zps = {t[4] for t in traced}
                            if (
                                len(ld_ssas) == 1
                                and shifts == [k * elem_b for k in range(pf)]
                                and (masks == {exp_mask} or (elem_b == 4 and masks <= {exp_mask, 0}))
                                and len(signeds) == 1
                                and len(zps) == 1
                            ):
                                ld_ssa = next(iter(ld_ssas))
                                ld_nid = ssa_to_node[ld_ssa][0]
                                ld_n = nodes[ld_nid]
                                if ld_n.kind == "load" and ld_n.elem_bits == 8 and len(ld_n.shape) == 2 and out_p[0][1] == ld_n.shape[1] * pf:
                                    is_signed = next(iter(signeds))
                                    zp_val = next(iter(zps))
                                    out_shape, out_dt, out_bits, _ = out_p
                                    sub_dt = f"int{elem_b}" if is_signed else f"uint{elem_b}"
                                    # Prune dead intermediate unpack lane & nested-interleave nodes & edges
                                    dead_nids = {ssa_to_node[ds][0] for t in traced for ds in t[5] if ds in ssa_to_node}
                                    dead_nids.update(ssa_to_node[ds][0] for ds in dead_join_ssas if ds in ssa_to_node)
                                    for dnid in dead_nids:
                                        nodes.pop(dnid, None)
                                    for eid in [k for k, e in edges.items() if e.src_op in dead_nids or e.dst_op in dead_nids]:
                                        edges.pop(eid, None)
                                    # Upgrade load node to logical sub-byte `(H, W)` `elem_bits = elem_b`!
                                    old_st = ld_n.attrs.get("elem_strides", (ld_n.shape[1], 1))
                                    log_st = (int(old_st[0]) * pf, 1) if len(old_st) == 2 else (out_shape[1], 1)
                                    new_hb = HbmBoundary(
                                        tensor_name=ld_n.hbm_boundary.tensor_name,
                                        dtype=sub_dt,
                                        elem_bits=elem_b,
                                        base_bytes=ld_n.hbm_boundary.base_bytes,
                                        bit_strides=build_hbm_bit_strides(out_shape, log_st, elem_b),
                                        valid_shape=out_shape,
                                        mutability=ld_n.hbm_boundary.mutability,
                                        has_mask=ld_n.hbm_boundary.has_mask,
                                    )
                                    new_ld_attrs = dict(ld_n.attrs)
                                    new_ld_attrs["elem_strides"] = log_st
                                    new_ld_attrs["subbyte_pack"] = {
                                        "elem_bits": elem_b,
                                        "pack_factor": pf,
                                        "packed_shape": tuple(ld_n.shape),
                                        "signed": is_signed,
                                        "zero_point": zp_val,
                                    }
                                    nodes[ld_nid] = Node(
                                        id=ld_n.id, kind="load", name=ld_n.name,
                                        loop_id=ld_n.loop_id, phase=ld_n.phase,
                                        shape=out_shape, dtype=sub_dt, elem_bits=elem_b,
                                        free_axes=ld_n.free_axes, hbm_boundary=new_hb,
                                        attrs=new_ld_attrs,
                                    )
                                    ssa_to_node[ld_ssa] = (ld_nid, out_shape, sub_dt, elem_b)
                                    # Emit single clean generic sub-byte unpack cast node!
                                    cn = add_node(
                                        "cast", f"unpack_{sub_dt}_to_{out_dt}_{lhs.lstrip('%')}",
                                        shape=out_shape, dtype=out_dt, elem_bits=out_bits,
                                        free_axes=(0, 1),
                                        attrs={
                                            "op": "subbyte_unpack",
                                            "ssa": lhs,
                                            "subbyte_unpack": {
                                                "elem_bits": elem_b,
                                                "pack_factor": pf,
                                                "signed": is_signed,
                                                "zero_point": zp_val,
                                            },
                                        },
                                    )
                                    add_edge(ld_nid, cn.id, "in", shape=out_shape, dtype=sub_dt, elem_bits=elem_b,
                                             buffer_name=new_hb.tensor_name)
                                    ssa_to_node[lhs] = (cn.id, out_shape, out_dt, out_bits)
                                    continue
            if in_p and out_p and (src_ssa in ssa_to_node or src_ssa in view_aliases):
                # Power-of-2 zero-copy reshape is identity on flat logical bits; preserve existing view_matrix!
                if src_ssa in view_aliases:
                    prev = view_aliases[src_ssa]
                    view_aliases[lhs] = _ViewAlias(
                        root_ssa=prev.root_ssa,
                        root_shape=prev.root_shape,
                        cur_shape=out_p[0],
                        view_matrix=prev.view_matrix,
                        view_perm=prev.view_perm if out_p[0] == prev.cur_shape else None,
                    )
                else:
                    view_aliases[lhs] = _ViewAlias(
                        root_ssa=src_ssa,
                        root_shape=in_p[0],
                        cur_shape=out_p[0],
                        view_matrix=None,
                        view_perm=None,
                    )
                continue

        # --- expand_dims + broadcast on data tensors ---
        if rd.op == "tt.expand_dims" and rd.operands:
            src_ssa = rd.operands[0]
            if src_ssa in ssa_to_node or src_ssa in view_aliases:
                am_ax = _RE_AXIS.search(rhs)
                pending_expand[lhs] = (src_ssa, int(am_ax.group(1)) if am_ax else 0)
            continue

        if rd.op == "tt.broadcast" and rd.operands:
            src_ssa = rd.operands[0]
            arrow = rd.type_str.split("->")
            out_p = _parse_tensor_type(arrow[-1])
            ins_ax: int | None = None
            if src_ssa in pending_expand:
                src_ssa, ins_ax = pending_expand[src_ssa]
            src = resolve_source(src_ssa)
            if src and out_p:
                out_shape, dt, bits, _ = out_p
                if ins_ax is None and len(src[1]) == len(out_shape):
                    bcast_axes = [ax for ax, (s0, s1) in enumerate(zip(src[1], out_shape)) if s0 == 1 and s1 > 1]
                    if len(bcast_axes) == 1:
                        ins_ax = bcast_axes[0]
                kept = tuple(ax for ax in range(len(out_shape)) if ax != ins_ax) if ins_ax is not None else ()
                bn = add_node(
                    "broadcast", f"bcast_{lhs.lstrip('%')}",
                    shape=out_shape, dtype=dt, elem_bits=bits,
                    free_axes=kept,
                    attrs={"src_shape": src[1], "expanded_axis": ins_ax, "ssa": lhs},
                )
                add_edge(src[0], bn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                         view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                ssa_to_node[lhs] = (bn.id, out_shape, dt, bits)
            continue

        # --- Matrix multiplication (tt.dot) ---
        if rd.op == "tt.dot" and len(rd.operands) >= 2:
            arrow = rd.type_str.split("->")
            out_p = _parse_tensor_type(arrow[-1])
            if out_p is None:
                continue
            out_shape, dt, bits, _ = out_p
            lhs_ssa, rhs_ssa = rd.operands[0], rd.operands[1]
            acc_ssa = rd.operands[2] if len(rd.operands) >= 3 else None
            gemm_kind = "wgmma" if arch.mma_isa == "wgmma" else "mma"
            dn = add_node(
                gemm_kind, f"{gemm_kind}_{lhs.lstrip('%')}",
                shape=out_shape, dtype=dt, elem_bits=bits,
                contraction_axes=(2,), free_axes=(0, 1),
                attrs={"ssa": lhs, "clear_accum": acc_ssa is None or acc_ssa in zero_float_consts},
            )
            s_lhs = resolve_source(lhs_ssa)
            if s_lhs:
                add_edge(s_lhs[0], dn.id, "lhs", shape=s_lhs[1], dtype=s_lhs[2], elem_bits=s_lhs[3],
                         view_matrix=s_lhs[4], view_perm=s_lhs[5], buffer_name=s_lhs[6])
            s_rhs = resolve_source(rhs_ssa)
            if s_rhs:
                add_edge(s_rhs[0], dn.id, "rhs", shape=s_rhs[1], dtype=s_rhs[2], elem_bits=s_rhs[3],
                         view_matrix=s_rhs[4], view_perm=s_rhs[5], buffer_name=s_rhs[6])
            if acc_ssa is not None and acc_ssa not in zero_float_consts:
                s_acc = resolve_source(acc_ssa)
                if s_acc:
                    add_edge(s_acc[0], dn.id, "acc", shape=s_acc[1], dtype=s_acc[2], elem_bits=s_acc[3],
                             view_matrix=s_acc[4], view_perm=s_acc[5], buffer_name=s_acc[6])
            ssa_to_node[lhs] = (dn.id, out_shape, dt, bits)
            continue

        # --- Cast ops ---
        if rd.op in ("arith.truncf", "arith.extf", "tt.fp_to_fp", "arith.sitofp", "arith.uitofp", "arith.fptosi"):
            arrow = re.split(r"\s*(?:->|\bto\b)\s*", rd.type_str)
            out_p = _parse_tensor_type(arrow[-1])
            src = resolve_source(rd.operands[0]) if rd.operands else None
            if src and out_p:
                out_shape, dt, bits, _ = out_p
                cn = add_node(
                    "cast", f"cast_{lhs.lstrip('%')}",
                    shape=out_shape, dtype=dt, elem_bits=bits,
                    free_axes=tuple(range(len(out_shape))),
                    attrs={"op": rd.op, "ssa": lhs},
                )
                add_edge(src[0], cn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                         view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                ssa_to_node[lhs] = (cn.id, out_shape, dt, bits)
            continue

        # --- Causal mask select (`arith.select %cmp, %data, %neg_inf`) ---
        if rd.op == "arith.select" and len(rd.operands) >= 3 and cur_loop_id() is not None:
            cond_ssa, t_ssa, f_ssa = rd.operands[0], rd.operands[1], rd.operands[2]
            t_src, f_src = resolve_source(t_ssa), resolve_source(f_ssa)
            cond_d = raw_defs.get(cond_ssa)
            # Parse output tensor type from the second type of `tensor<...xi1>, tensor<...xf32>`
            t_parts = rd.type_str.split(",")
            out_p = _parse_tensor_type(t_parts[-1]) if t_parts else None
            if (
                out_p is not None
                and cond_d is not None
                and cond_d.op == "arith.cmpi"
                and len(cond_d.operands) >= 2
                and ((t_src is not None and f_ssa in float_consts) or (f_src is not None and t_ssa in float_consts))
            ):
                pred_m = re.search(r"arith\.cmpi\s+(sge|sgt|sle|slt|uge|ugt|ule|ult)\b", cond_d.rhs)
                r0 = _trace_range_axis_and_base(cond_d.operands[0], raw_defs, int_consts, params, loop_ivars)
                r1 = _trace_range_axis_and_base(cond_d.operands[1], raw_defs, int_consts, params, loop_ivars)
                if pred_m and r0 is not None and r1 is not None and {r0[0], r1[0]} == {0, 1}:
                    pred = pred_m.group(1)
                    # Normalize so `q_base` is axis 0 (rows) and `k_base` is axis 1 (cols),
                    # and `cmp` means "KEEP data when (q_idx <cmp> k_idx)"!
                    flip_lr = (r0[0] == 1)
                    q_base = r1[1] if flip_lr else r0[1]
                    k_base = r0[1] if flip_lr else r1[1]
                    cmp_map = {"sge": ">=", "uge": ">=", "sgt": ">", "ugt": ">", "sle": "<=", "ule": "<=", "slt": "<", "ult": "<"}
                    inv_lr = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}
                    neg_cmp = {">=": "<", "<": ">=", ">": "<=", "<=": ">"}
                    cmp_op = cmp_map[pred]
                    if flip_lr:
                        cmp_op = inv_lr[cmp_op]
                    if t_src is not None:
                        data_src, mask_val = t_src, float_consts[f_ssa]
                    else:
                        data_src, mask_val = f_src, float_consts[t_ssa]
                        cmp_op = neg_cmp[cmp_op]
                    if cmp_op in (">=", ">") and any(iv in k_base for iv in loop_ivars.values()):
                        out_shape, dt, bits, _ = out_p
                        en = add_node(
                            "elem", f"causal_mask_{lhs.lstrip('%')}",
                            shape=out_shape, dtype=dt, elem_bits=bits,
                            free_axes=tuple(range(len(out_shape))),
                            attrs={
                                "op": "causal_mask",
                                "ssa": lhs,
                                "causal_mask": {
                                    "q_base_expr": q_base,
                                    "k_base_expr": k_base,
                                    "cmp": cmp_op,
                                    "mask_val": float(mask_val),
                                    "row_dim": int(out_shape[0]),
                                    "col_dim": int(out_shape[1]),
                                },
                            },
                        )
                        add_edge(data_src[0], en.id, "in", shape=data_src[1], dtype=data_src[2], elem_bits=data_src[3],
                                 view_matrix=data_src[4], view_perm=data_src[5], buffer_name=data_src[6])
                        ssa_to_node[lhs] = (en.id, out_shape, dt, bits)
                        continue

        # --- Data elementwise ops (arith.* / math.*) ---
        if rd.op.startswith(("arith.", "math.")):
            out_p = _parse_tensor_type(rd.type_str)
            resolved_in: list[Any] = []
            expr_operands: list[tuple[str, Any]] = []
            expanded_ax_in: int | None = None
            for op_ssa in rd.operands:
                if op_ssa in pending_expand:
                    e_src_ssa, e_ax = pending_expand[op_ssa]
                    r = resolve_source(e_src_ssa)
                    if r is not None:
                        expanded_ax_in = e_ax
                        expr_operands.append(("in", len(resolved_in)))
                        resolved_in.append(r)
                        continue
                r = resolve_source(op_ssa)
                if r is not None:
                    expr_operands.append(("in", len(resolved_in)))
                    resolved_in.append(r)
                elif op_ssa in float_consts:
                    expr_operands.append(("const", float_consts[op_ssa]))
                elif op_ssa in int_consts:
                    expr_operands.append(("const", float(int_consts[op_ssa])))
            # Filter out constant-only inputs unless paired with live dataflow ops
            if out_p and resolved_in:
                out_shape, dt, bits, _ = out_p
                # If a 1D expanded tensor `(M, 1)` combines with a 0D scalar (e.g., DeepSeek-V3 `sa[:, None] * sb`),
                # keep the elem node 1D `(M,)` and record `pending_expand` so the following `tt.broadcast` stays clean!
                if expanded_ax_in is not None and len(out_shape) == 2 and out_shape[expanded_ax_in] == 1:
                    squeezed_sh = (out_shape[1 - expanded_ax_in],)
                    en = add_node(
                        "elem", f"{rd.op.split('.')[-1]}_{lhs.lstrip('%')}",
                        shape=squeezed_sh, dtype=dt, elem_bits=bits,
                        free_axes=(0,),
                        attrs={"op": rd.op, "ssa": lhs, "expr_operands": expr_operands},
                    )
                    for src in resolved_in:
                        add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                    ssa_to_node[lhs] = (en.id, squeezed_sh, dt, bits)
                    pending_expand[lhs] = (lhs, expanded_ax_in)
                    continue
                en = add_node(
                    "elem", f"{rd.op.split('.')[-1]}_{lhs.lstrip('%')}",
                    shape=out_shape, dtype=dt, elem_bits=bits,
                    free_axes=tuple(range(len(out_shape))),
                    attrs={"op": rd.op, "ssa": lhs, "expr_operands": expr_operands},
                )
                for src in resolved_in:
                    add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                             view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                ssa_to_node[lhs] = (en.id, out_shape, dt, bits)

    if fuse_elem_chains:
        nodes, edges = _fuse_pure_elem_chains(nodes, edges)

    attach_linked_meta(nodes, edges)
    nodes, edges = compact_graph_ids(nodes, edges)

    return Graph(
        name=fn_name,
        frontend="triton",
        nodes=nodes,
        edges=edges,
        loops=loops,
        attrs={
            "arch": arch.name,
            "params": params,
            "param_order": param_order,
            "loop_bounds": loop_bounds,
        },
    )


# ---------------------------------------------------------------------------
# 4. Triton `@triton.jit` TTIR extraction helpers & PTX telemetry parser
# ---------------------------------------------------------------------------

def make_ttir_text(
    jit_fn: Any,
    signature: dict[str, str],
    constexprs: dict[str, Any],
    arch: ArchSpec | None = None,
) -> str:
    """Compile a `@triton.jit` kernel only up to pure algorithmic TTIR text (fast, zero cubin)."""
    from triton._C.libtriton import ir as triton_ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, make_backend

    spec = arch or detect_arch_spec()
    if spec.backend_target == "hip":
        gtarget = GPUTarget("hip", spec.isa_target, spec.warp_size)
        backend = make_backend(gtarget)
        opts = backend.parse_options({"num_warps": 4, "num_stages": 2})
        src = ASTSource(jit_fn, signature=signature, constexprs=constexprs)
        ctx = triton_ir.context()
        triton_ir.load_dialects(ctx)
        backend.load_dialects(ctx)
        mod = src.make_ir(gtarget, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx)
        mod = backend.make_ttir(mod, {}, opts)
        return str(mod)
    cc = 90 if ("90" in spec.name or "h100" in spec.name.lower()) else 80
    gtarget = GPUTarget("cuda", cc, 32)
    backend = make_backend(gtarget)
    opts = backend.parse_options({"num_warps": 4, "num_stages": 2})
    src = ASTSource(jit_fn, signature=signature, constexprs=constexprs)
    ctx = triton_ir.context()
    triton_ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(gtarget, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx)
    mod = backend.make_ttir(mod, {}, opts, cc)
    return str(mod)


def extract_triton_graph(
    jit_fn: Any,
    signature: dict[str, str],
    constexprs: dict[str, Any],
    *,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec | None = None,
) -> Graph:
    """Frontend entry: `@triton.jit` kernel -> TTIR -> LayPipe flat Graph."""
    spec = arch or detect_arch_spec()
    ttir = make_ttir_text(jit_fn, signature, constexprs, arch=spec)
    g = extract_ttir_graph(ttir, static_weights=static_weights, arch=spec)
    g.attrs["ttir_sha256"] = hashlib.sha256(ttir.encode("utf-8")).hexdigest()
    return g


def parse_triton_compiled_kernel(compiled: Any, arch: ArchSpec = H100_SPEC) -> PtxasLedger:
    """Extract real PtxasLedger directly from a compiled Triton baseline kernel object."""
    if hasattr(compiled, "_init_handles") and not getattr(compiled, "n_regs", 0):
        try:
            compiled._init_handles()
        except Exception:
            pass
    asm = getattr(compiled, "asm", {}) or {}
    meta = getattr(compiled, "metadata", None)
    regs = int(getattr(compiled, "n_regs", 0) or 0)
    spills = int(getattr(compiled, "n_spills", 0) or 0)
    smem = int(getattr(meta, "shared", 0) or 0)
    num_warps = int(getattr(meta, "num_warps", 4) or 4)
    if arch.backend_target == "hip" or "amdgcn" in asm:
        amd_raw = asm.get("amdgcn", "")
        amd_text = amd_raw.decode("utf-8", errors="ignore") if isinstance(amd_raw, bytes) else str(amd_raw)
        wsz = int(getattr(meta, "warp_size", arch.warp_size) or arch.warp_size)
        has_yaml_vgpr = (".vgpr_count:" in amd_text) or ("vgpr_count" in amd_text)
        return parse_amdgcn_and_log(
            isa_text=amd_text,
            metadata_log=amd_text,
            vgprs=None if has_yaml_vgpr else regs,
            spill_bytes=(spills * 4) if spills else None,
            lds_bytes=smem if smem else None,
            threads_per_block=num_warps * wsz,
            arch=arch,
        )
    ptx_raw = asm.get("ptx", "")
    ptx_text = ptx_raw.decode("utf-8", errors="ignore") if isinstance(ptx_raw, bytes) else str(ptx_raw)
    return parse_ptx_and_log(
        ptx_text=ptx_text,
        regs=regs,
        spill_bytes=spills * 4,
        smem_bytes=smem,
        threads_per_block=num_warps * 32,
        arch=arch,
    )


class TritonGraphHandle:
    """Lightweight handle returned by `@laypipe.optimize(...)` on `@triton.jit` kernels for TTIR graph extraction."""

    def __init__(
        self,
        jit_fn: Any,
        *,
        tile_space: dict[str, list[int]] | None = None,
        static_weights: tuple[str, ...] = (),
        arch: ArchSpec | None = None,
    ) -> None:
        self.jit_fn = jit_fn
        self.tile_space = tile_space or {}
        self.static_weights = tuple(static_weights)
        self.arch = arch or detect_arch_spec()
        self.last_graph: Graph | None = None
        self.__name__ = getattr(jit_fn, "__name__", "triton_kernel")

    def extract_graph(self, signature: dict[str, str], constexprs: dict[str, Any]) -> Graph:
        """Extract a DSL-agnostic `laypipe.core.ir.Graph` directly from this `@triton.jit` kernel."""
        tiles = expand_tile_space(self.tile_space)
        consts = {**tiles[0], **constexprs}
        g = extract_triton_graph(
            self.jit_fn, signature, consts,
            static_weights=self.static_weights, arch=self.arch,
        )
        self.last_graph = g
        return g

    def __getitem__(self, grid: Any) -> Any:
        """Forward direct launch syntax `kernel[grid](...)` straight to the unmodified `@triton.jit` kernel."""
        return self.jit_fn[grid]
