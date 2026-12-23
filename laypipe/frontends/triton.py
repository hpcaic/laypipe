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
from laypipe.runtime.ptxas import parse_ptx_and_log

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
_RE_SCALAR_FLOAT = re.compile(
    r"arith\.constant\s+([-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|0[xX][0-9a-fA-F]+))\s*:\s*f\d+"
)
_RE_ZERO_FLOAT = re.compile(r"arith\.constant\s+dense<[+-]?0(?:\.0+)?(?:e[+-]?\d+)?>\s*:\s*tensor<")
_RE_DENSE_BOOL = re.compile(r"arith\.constant\s+dense<(true|false)>\s*:\s*tensor<[^>]*i1>")
_RE_SCALAR_BOOL = re.compile(r"arith\.constant\s+(true|false)\s*:\s*i1")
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


def _parse_last_tensor_type(tstr: str) -> tuple[tuple[int, ...], str, int, bool] | None:
    """Parse the last tensor<...> type in a multi-type MLIR annotation (e.g. arith.select result type)."""
    matches = list(_RE_TENSOR_TYPE.finditer(tstr))
    if not matches:
        return None
    m = matches[-1]
    dims_raw, elem_raw = m.group(1), m.group(2).strip()
    shape = tuple(int(x) for x in dims_raw.rstrip("x").split("x") if x)
    pm = _RE_PTR_ELEM.match(elem_raw)
    if pm:
        dt, bits = _dtype_bits(pm.group(1))
        return shape, dt, bits, True
    dt, bits = _dtype_bits(elem_raw)
    return shape, dt, bits, False


def _block_is_simple_early_return(lines: list[str], start_idx: int, target_label: str) -> bool:
    """Return True if `target_label` is a plain top-level block that terminates in `tt.return` without branching."""
    see_target = False
    body: list[str] = []
    for j in range(start_idx, len(lines)):
        line = _strip_loc(lines[j])
        if not line:
            continue
        if line.startswith(target_label + "("):
            # Target block has block arguments (merge/CFG join shape): do not silently skip it.
            return False
        lm = re.match(r"^\^[\w$]+:", line)
        if lm:
            if see_target:
                break
            if lm.group(0)[:-1] == target_label:
                see_target = True
            continue
        if see_target:
            body.append(line)
    if not see_target or not body:
        return False
    if any(b.startswith(("cf.br", "cf.cond_br")) for b in body):
        return False
    return any(b == "tt.return" or b.startswith(("tt.return ", "tt.return(")) for b in body)


def _is_pointer_or_index_type(tstr: str) -> bool:
    if "!tt.ptr<" in tstr or "!tt.tensordesc<" in tstr:
        return True
    parsed = _parse_tensor_type(tstr)
    if parsed is not None:
        _, dt, _, is_ptr = parsed
        return is_ptr or dt in ("int32", "int64", "bool")
    return tstr.strip() in ("i1", "i32", "i64", "index")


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
    ptr_phi_offsets: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Trace a TTIR pointer SSA expression backward to recover (base_param_name, per_axis_elem_strides).

    Handles arbitrary 2D/ND row-major, column-major, and transposed Triton pointer constructions
    built from tt.make_range + tt.expand_dims + tt.broadcast + arith.muli + tt.addptr + tt.splat.
    """
    if ptr_phi_offsets and ptr_ssa in ptr_phi_offsets:
        ptr_ssa = ptr_phi_offsets[ptr_ssa][0]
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
        elif d.op in ("arith.remsi", "arith.remui") and d.operands:
            res = dict(_axis_strides(d.operands[0], depth + 1))
        elif d.op in ("arith.extsi", "arith.extui", "arith.trunci", "arith.bitcast") and d.operands:
            res = dict(_axis_strides(d.operands[0], depth + 1))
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
    body = t[1:] if t.startswith(("+", "-")) else t
    sign = -1.0 if t.startswith("-") else 1.0
    if body.startswith("0x") or body.startswith("0X"):
        import struct
        try:
            u = int(body, 16)
            if len(body) <= 10:
                return sign * struct.unpack("!f", struct.pack("!I", u & 0xFFFFFFFF))[0]
            return sign * struct.unpack("!d", struct.pack("!Q", u & 0xFFFFFFFFFFFFFFFF))[0]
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
    if d.op in ("tt.get_program_id", "tt.get_num_programs"):
        ax = 0
        if " y " in f" {d.rhs} " or " y:" in d.rhs:
            ax = 1
        elif " z " in f" {d.rhs} " or " z:" in d.rhs:
            ax = 2
        fn = "gl.program_id" if d.op == "tt.get_program_id" else "gl.num_programs"
        return f"{fn}({ax})"
    if d.op in ("arith.extsi", "arith.extui", "arith.trunci", "tt.splat") and d.operands:
        return _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op == "arith.cmpi" and len(d.operands) >= 2:
        pm = re.search(r"arith\.cmpi\s+(\w+)", d.rhs)
        if pm:
            a = _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
            b = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
            ce = _scalar_cmp_expr(pm.group(1), [a, b])
            if ce is not None:
                return ce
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
        if d.op in ("arith.remsi", "arith.remui"):
            return f"({a} % {b})"
        if d.op in ("arith.minsi", "arith.minui"):
            return f"gl.minimum({a}, {b})"
        if d.op in ("arith.maxsi", "arith.maxui"):
            return f"gl.maximum({a}, {b})"
        if d.op == "arith.andi":
            return f"({a} & {b})"
        if d.op == "arith.ori":
            return f"({a} | {b})"
        if d.op == "arith.xori":
            return f"({a} ^ {b})"
    return ssa.lstrip("%")


_PTR_IDX_TOKEN = "__LP_IDX__"


def _trace_tensor_index_expr(
    ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> str | None:
    """Trace a 1D elementwise index tensor expression to a template with __LP_IDX__ for its make_range."""
    if depth > 24:
        return None
    if ssa in loop_ivars:
        return loop_ivars[ssa]
    if ssa in int_consts:
        return str(int_consts[ssa])
    if ssa in params:
        return ssa.lstrip("%")
    d = raw_defs.get(ssa)
    if d is None:
        return None
    if "tensor<" not in d.type_str and "tensor<" not in d.rhs:
        return _trace_scalar_expr(ssa, raw_defs, int_consts, params, loop_ivars)
    if d.op == "tt.make_range":
        return _PTR_IDX_TOKEN
    if d.op in ("arith.extsi", "arith.extui", "arith.trunci", "arith.bitcast"):
        return _trace_tensor_index_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1) if d.operands else None
    if d.op in ("tt.splat", "tt.broadcast"):
        if not d.operands:
            return None
        return _trace_tensor_index_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
    if len(d.operands) >= 2:
        a = _trace_tensor_index_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        b = _trace_tensor_index_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
        if a is None or b is None:
            return None
        if d.op == "arith.addi":
            return f"({a} + {b})"
        if d.op == "arith.subi":
            return f"({a} - {b})"
        if d.op == "arith.muli":
            return f"({a} * {b})"
        if d.op in ("arith.divsi", "arith.divui"):
            return f"({a} // {b})"
        if d.op in ("arith.remsi", "arith.remui"):
            return f"({a} % {b})"
        if d.op in ("arith.minsi", "arith.minui"):
            return f"gl.minimum({a}, {b})"
        if d.op in ("arith.maxsi", "arith.maxui"):
            return f"gl.maximum({a}, {b})"
    return None


def _trace_1d_ptr_base_offset(
    ptr_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> str:
    """Recover scalar base offset expression for a 1D `tt.load(base + scalar_off + arange(0, N))`."""
    if depth > 24:
        return "0"
    if ptr_ssa in params:
        return "0"
    d = raw_defs.get(ptr_ssa)
    if d is None:
        return "0"
    if d.op == "tt.make_range":
        return "0"
    if d.op == "tt.splat" and d.operands:
        op0 = d.operands[0]
        if op0 in params:
            return "0"
        d0 = raw_defs.get(op0)
        if d0 is not None and d0.op in ("tt.addptr", "tt.splat"):
            return _trace_1d_ptr_base_offset(op0, raw_defs, int_consts, params, loop_ivars, depth + 1)
        return _trace_scalar_expr(op0, raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op == "tt.addptr" and len(d.operands) >= 2:
        a = _trace_1d_ptr_base_offset(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        op1 = d.operands[1]
        d1 = raw_defs.get(op1)
        if d1 is not None and d1.op in ("tt.make_range", "tt.addptr", "tt.splat"):
            b = _trace_1d_ptr_base_offset(op1, raw_defs, int_consts, params, loop_ivars, depth + 1)
        elif d1 is not None and d1.op == "arith.addi" and "tensor<" in d1.type_str:
            b = _trace_1d_ptr_base_offset(op1, raw_defs, int_consts, params, loop_ivars, depth + 1)
        else:
            b = _trace_scalar_expr(op1, raw_defs, int_consts, params, loop_ivars, depth + 1)
        if a == "0":
            return b
        if b == "0":
            return a
        return f"({a} + {b})"
    if d.op == "arith.addi" and len(d.operands) >= 2:
        a = _trace_1d_ptr_base_offset(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
        b = _trace_1d_ptr_base_offset(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
        if a == "0":
            return b
        if b == "0":
            return a
        return f"({a} + {b})"
    return "0"


def _expr_add(a: str, b: str) -> str:
    if a == "0":
        return b
    if b == "0":
        return a
    return f"({a} + {b})"


def _expr_mul(a: str, b: str) -> str:
    if a == "0" or b == "0":
        return "0"
    if a == "1":
        return b
    if b == "1":
        return a
    return f"({a} * {b})"


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i < len(s) - 1:
                balanced = False
                break
        if not balanced:
            break
        s = s[1:-1].strip()
    return s


def _split_top_level(expr: str, op: str) -> tuple[str, str] | None:
    depth = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and expr.startswith(op, i):
            return expr[:i].strip(), expr[i + len(op):].strip()
        i += 1
    return None


def _trace_conditional_increment_offset(
    delta_expr: str, k_expr: str, lb_expr: str, step: int,
) -> str | None:
    """Recognize a loop-carried pointer delta of the form `[((k + 1) % N) == 0]` (unit step).

    For such delayed conditional increments the total offset after `t` iterations is
    `floor(k / N) - floor(lb / N)`, not `t * delta(k)`.
    """
    if step != 1:
        return None
    body = _strip_outer_parens(delta_expr)
    parts = _split_top_level(body, "==")
    if parts is None:
        return None
    lhs, rhs = parts
    if _strip_outer_parens(rhs) != "0":
        return None
    mod_parts = _split_top_level(_strip_outer_parens(lhs), "%")
    if mod_parts is None:
        return None
    dividend, modulus = mod_parts
    div_norm = re.sub(r"\s+", "", _strip_outer_parens(dividend))
    k_norm = re.sub(r"\s+", "", k_expr)
    if div_norm not in (f"{k_norm}+1", f"1+{k_norm}"):
        return None
    n = modulus.strip()
    if not n:
        return None
    return f"(({k_expr} // ({n})) - ({lb_expr} // ({n})))"


def _scalar_op_expr(op_name: str, args: list[str]) -> str | None:
    """Build a Python/Gluon expression for a scalar op over traced scalar operands."""
    if op_name in ("arith.mulf", "arith.muli") and len(args) >= 2:
        return _expr_mul(args[0], args[1])
    if op_name in ("arith.addf", "arith.addi") and len(args) >= 2:
        return _expr_add(args[0], args[1])
    if op_name in ("arith.subf", "arith.subi") and len(args) >= 2:
        return f"({args[0]} - {args[1]})"
    if op_name in ("arith.divf", "arith.divsi", "arith.divui") and len(args) >= 2:
        return f"({args[0]} / {args[1]})" if op_name == "arith.divf" else f"({args[0]} // {args[1]})"
    if op_name in ("arith.remsi", "arith.remui") and len(args) >= 2:
        return f"({args[0]} % {args[1]})"
    if op_name == "arith.negf" and len(args) >= 1:
        return f"(-{args[0]})"
    if op_name in ("arith.maximumf", "arith.maxnumf") and len(args) >= 2:
        return f"gl.maximum({args[0]}, {args[1]})"
    if op_name in ("arith.minimumf", "arith.minnumf") and len(args) >= 2:
        return f"gl.minimum({args[0]}, {args[1]})"
    if op_name == "tt.clampf" and len(args) >= 3:
        return f"gl.minimum(gl.maximum({args[0]}, {args[1]}), {args[2]})"
    unary_map = {
        "math.exp": "gl.exp", "math.exp2": "gl.exp2",
        "math.log": "gl.log", "math.log2": "gl.log2",
        "math.sqrt": "gl.sqrt", "math.rsqrt": "gl.rsqrt",
        "math.absf": "gl.abs", "arith.absf": "gl.abs",
    }
    if op_name in unary_map and len(args) >= 1:
        return f"{unary_map[op_name]}({args[0]})"
    if op_name == "math.tanh" and len(args) >= 1:
        return f"((gl.exp(2.0 * {args[0]}) - 1.0) / (gl.exp(2.0 * {args[0]}) + 1.0))"
    return None


_CMP_PREDICATE_OP = {
    "eq": "==", "ne": "!=",
    "slt": "<", "sle": "<=", "sgt": ">", "sge": ">=",
    "ult": "<", "ule": "<=", "ugt": ">", "uge": ">=",
    "olt": "<", "ole": "<=", "ogt": ">", "oge": ">=",
    "oeq": "==", "one": "!=", "ueq": "==", "une": "!=",
}


def _scalar_cmp_expr(predicate: str, args: list[str]) -> str | None:
    op = _CMP_PREDICATE_OP.get(predicate)
    if op is None or len(args) < 2:
        return None
    return f"(({args[0]}) {op} ({args[1]}))"


_NUMERIC_LITERAL_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|0[xX][0-9a-fA-F]+)$"
)
_GL_SCALAR_DTYPE_NAMES = {
    "float64": "gl.float64",
    "float32": "gl.float32",
    "float16": "gl.float16",
    "bfloat16": "gl.bfloat16",
    "int64": "gl.int64",
    "uint64": "gl.uint64",
    "int32": "gl.int32",
    "uint32": "gl.uint32",
    "int16": "gl.int16",
    "uint16": "gl.uint16",
    "int8": "gl.int8",
    "uint8": "gl.uint8",
    "float8_e4m3fn": "gl.float8e4nv",
    "float8_e5m2": "gl.float8e5",
}


def _scalar_cast_expr(op_name: str, in_expr: str, out_dtype: str) -> str:
    """Format a scalar cast expression for Gluon-safe runtime values or plain Python literals."""
    s = in_expr.strip()
    if _NUMERIC_LITERAL_RE.match(s):
        try:
            if re.match(r"^[+-]?0[xX]", s):
                val: int | float = int(s, 0)
            elif any(c in s for c in ".eE"):
                val = float(s)
            else:
                val = int(s)
        except Exception:
            val = None
        if val is not None:
            if op_name in ("arith.sitofp", "arith.uitofp", "arith.extf", "arith.truncf", "tt.fp_to_fp"):
                return repr(float(val)) if out_dtype.startswith("float") else str(int(val))
            if op_name in ("arith.fptosi", "arith.trunci", "arith.extsi", "arith.extui"):
                return str(int(val))
            return repr(val)
    gl_dtype = _GL_SCALAR_DTYPE_NAMES.get(out_dtype)
    if gl_dtype is None:
        if out_dtype.startswith("float"):
            gl_dtype = "gl.float32"
        elif out_dtype.startswith(("int", "uint")) or out_dtype == "bool":
            gl_dtype = "gl.int32"
        else:
            return in_expr
    return f"(({in_expr}).to({gl_dtype}))"


_EXTERN_ELEM_OP_MAP = {
    "__nv_rsqrtf": "math.rsqrt",
    "__nv_sqrtf": "math.sqrt",
    "__nv_expf": "math.exp",
    "__nv_exp2f": "math.exp2",
    "__nv_logf": "math.log",
    "__nv_log2f": "math.log2",
    "__nv_tanhf": "math.tanh",
    "__nv_absf": "math.absf",
}


def _trace_iter_delta(
    ssa: str,
    iter_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
) -> str | None:
    """Trace how a loop-carried scalar iter_arg is updated by the loop yield value."""
    if ssa == iter_ssa:
        return "0"
    if depth > 24:
        return None
    d = raw_defs.get(ssa)
    if d is None:
        return None
    if d.op in ("tt.splat", "arith.extsi", "arith.extui", "arith.trunci") and d.operands:
        return _trace_iter_delta(d.operands[0], iter_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1)
    if d.op in ("arith.addi", "tt.addptr") and len(d.operands) >= 2:
        da = _trace_iter_delta(d.operands[0], iter_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1)
        if da is not None:
            other = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
            return _expr_add(da, other)
        db = _trace_iter_delta(d.operands[1], iter_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1)
        if db is not None:
            other = _trace_scalar_expr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1)
            return _expr_add(db, other)
    if d.op == "arith.subi" and len(d.operands) >= 2:
        da = _trace_iter_delta(d.operands[0], iter_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1)
        if da is not None:
            other = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1)
            return f"({da} - {other})"
    return None


def _ssa_is_pointer(ssa: str, raw_defs: dict[str, _RawDef], params: dict[str, str]) -> bool:
    if ssa in params:
        return "!tt.ptr<" in params[ssa] or "!tt.tensordesc<" in params[ssa]
    d = raw_defs.get(ssa)
    return bool(d is not None and ("!tt.ptr<" in d.type_str or "!tt.tensordesc<" in d.type_str))


def _absorb_affine_scalar(
    scalar: str,
    axes: dict[int, tuple[str, str]],
) -> tuple[str, dict[int, tuple[str, str]]]:
    if scalar == "0" or len(axes) != 1:
        return scalar, axes
    ax, (start, stride) = next(iter(axes.items()))
    if stride == "1":
        new_axes = dict(axes)
        new_axes[ax] = (_expr_add(start, scalar), stride)
        return "0", new_axes
    return scalar, axes


def _decompose_affine_ptr(
    ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    depth: int = 0,
    ptr_phi_offsets: dict[str, tuple[str, str]] | None = None,
) -> tuple[str | None, str, dict[int, tuple[str, str]]]:
    """Decompose a pointer/index SSA into (base_param, scalar_offset, {axis: (start_expr, stride_expr)})."""
    if depth > 32:
        return None, "0", {}
    if ptr_phi_offsets and ssa in ptr_phi_offsets:
        init_ssa, delta_expr = ptr_phi_offsets[ssa]
        base, sc, axes = _decompose_affine_ptr(
            init_ssa, raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets
        )
        sc = _expr_add(sc, delta_expr)
        sc, axes = _absorb_affine_scalar(sc, axes)
        return base, sc, axes
    if ssa in loop_ivars:
        return None, loop_ivars[ssa], {}
    if ssa in int_consts:
        return None, str(int_consts[ssa]), {}
    if ssa in params:
        if "!tt.ptr<" in params[ssa]:
            return ssa.lstrip("%"), "0", {}
        return None, ssa.lstrip("%"), {}
    d = raw_defs.get(ssa)
    if d is None:
        return None, ssa.lstrip("%"), {}
    is_tensor = "tensor<" in d.type_str or "tensor<" in d.rhs
    if not is_tensor:
        if d.op == "tt.addptr" and len(d.operands) >= 2:
            base, sc, axes = _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
            off = _trace_scalar_expr(d.operands[1], raw_defs, int_consts, params, loop_ivars)
            return base, _expr_add(sc, off), axes
        return None, _trace_scalar_expr(ssa, raw_defs, int_consts, params, loop_ivars), {}

    op = d.op
    if op == "tt.make_range":
        start = "0"
        sm = re.search(r"start\s*=\s*(-?\d+)", d.rhs)
        if sm:
            start = sm.group(1)
        return None, "0", {0: (start, "1")}
    if op == "tt.splat" and d.operands:
        op0 = d.operands[0]
        if _ssa_is_pointer(op0, raw_defs, params):
            return _decompose_affine_ptr(op0, raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        val = _trace_scalar_expr(op0, raw_defs, int_consts, params, loop_ivars)
        return None, val, {}
    if op == "tt.expand_dims" and d.operands:
        base, sc, axes = _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        am = _RE_AXIS.search(d.rhs)
        ins_ax = int(am.group(1)) if am else 0
        return base, sc, {
            (ax + 1 if ax >= ins_ax else ax): (st, sd) for ax, (st, sd) in axes.items()
        }
    if op == "tt.broadcast" and d.operands:
        return _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
    if op == "tt.trans" and d.operands:
        base, sc, axes = _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        om = _RE_ORDER.search(d.rhs)
        if om:
            perm = [int(x.strip()) for x in om.group(1).split(",")]
            inv = {src_ax: out_ax for out_ax, src_ax in enumerate(perm)}
            axes = {inv[ax]: (st, sd) for ax, (st, sd) in axes.items() if ax in inv}
        return base, sc, axes
    if op == "tt.reshape" and d.operands:
        return _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
    if op in ("arith.addi", "tt.addptr") and len(d.operands) >= 2:
        b1, s1, a1 = _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        b2, s2, a2 = _decompose_affine_ptr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        base = b1 or b2
        sc = _expr_add(s1, s2)
        axes = dict(a1)
        for ax, (st, sd) in a2.items():
            if ax in axes:
                old_st, old_sd = axes[ax]
                axes[ax] = (old_st if old_st != "0" else st, _expr_add(old_sd, sd))
            else:
                axes[ax] = (st, sd)
        sc, axes = _absorb_affine_scalar(sc, axes)
        return base, sc, axes
    if op == "arith.muli" and len(d.operands) >= 2:
        b1, s1, a1 = _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        b2, s2, a2 = _decompose_affine_ptr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        if a1 and not a2:
            axes = {ax: (st, _expr_mul(sd, s2)) for ax, (st, sd) in a1.items()}
            sc = _expr_mul(s1, s2)
            sc, axes = _absorb_affine_scalar(sc, axes)
            return b1, sc, axes
        if a2 and not a1:
            axes = {ax: (st, _expr_mul(sd, s1)) for ax, (st, sd) in a2.items()}
            sc = _expr_mul(s1, s2)
            sc, axes = _absorb_affine_scalar(sc, axes)
            return b2, sc, axes
        if not a1 and not a2:
            return b1 or b2, _expr_mul(s1, s2), {}
    if op in ("arith.extsi", "arith.extui", "arith.trunci", "arith.bitcast") and d.operands:
        return _decompose_affine_ptr(d.operands[0], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
    if op in ("arith.remsi", "arith.remui", "arith.divsi", "arith.divui") and len(d.operands) >= 2:
        # Per-element modulo/division on an affine index tensor, e.g. (pid_m*BM + arange) % M
        # or ((pid_n*BN + arange) % N) // group_n.
        # Keep it as a full-axis template; the backend substitutes the layout arange tensor.
        expr = _trace_tensor_index_expr(ssa, raw_defs, int_consts, params, loop_ivars)
        if expr is not None and _PTR_IDX_TOKEN in expr:
            return None, "0", {0: (expr, "1")}
    if op in ("arith.select", "tt.where") and len(d.operands) >= 3:
        b1, s1, a1 = _decompose_affine_ptr(d.operands[1], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        b2, s2, a2 = _decompose_affine_ptr(d.operands[2], raw_defs, int_consts, params, loop_ivars, depth + 1, ptr_phi_offsets)
        if a1 and not a2 and s2 in ("0", "0.0"):
            return b1, s1, a1
        if a2 and not a1 and s1 in ("0", "0.0"):
            return b2, s2, a2
        if a1 and not a2 and s1 in ("0", "0.0"):
            return b1, s2, a2
        if a2 and not a1 and s2 in ("0", "0.0"):
            return b2, s1, a1
    return None, _trace_scalar_expr(ssa, raw_defs, int_consts, params, loop_ivars), {}


def _trace_ptr_components(
    ptr_ssa: str,
    raw_defs: dict[str, _RawDef],
    int_consts: dict[str, int],
    params: dict[str, str],
    loop_ivars: dict[str, str],
    tile_shape: tuple[int, ...],
    fallback_base: str,
    fallback_strides: tuple[int, ...],
    ptr_phi_offsets: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    """Return (ptr_param, scalar_offset, axis_start_exprs, axis_stride_exprs) for a raw pointer."""
    ndim = len(tile_shape)
    base, scalar, axes = _decompose_affine_ptr(
        ptr_ssa, raw_defs, int_consts, params, loop_ivars, ptr_phi_offsets=ptr_phi_offsets
    )
    starts: list[str] = []
    strides: list[str] = []
    default_st = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        default_st[i] = default_st[i + 1] * max(1, tile_shape[i + 1])
    for ax in range(ndim):
        if ax in axes:
            st, sd = axes[ax]
            starts.append(st or "0")
            strides.append(sd or "1")
        else:
            starts.append("0")
            fb = fallback_strides[ax] if ax < len(fallback_strides) else default_st[ax]
            strides.append(str(fb if fb > 0 else default_st[ax]))
    return (base or fallback_base), (scalar or "0"), tuple(starts), tuple(strides)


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
        if n.kind == "elem"
        and not n.attrs.get("is_const_table")
        and n.attrs.get("op") != "tt.make_range"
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
            if dst.kind != "elem" or dst.attrs.get("op") == "tt.make_range" or dst.loop_id != n.loop_id or dst.phase != n.phase or dst.shape != n.shape or dst.dtype != n.dtype:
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

    def _root_node(nid: int) -> int:
        seen: set[int] = set()
        while nid in absorbed_into and nid not in seen:
            seen.add(nid)
            nid = absorbed_into[nid]
        return nid

    for nid, n in new_nodes.items():
        mn = n.attrs.get("mask_node")
        if isinstance(mn, int) and mn in absorbed_into:
            fixed = dict(n.attrs)
            fixed["mask_node"] = _root_node(mn)
            n.attrs = fixed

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
    ptr_phi_offsets: dict[str, tuple[str, str]] = {}

    raw_defs: dict[str, _RawDef] = {}
    int_consts: dict[str, int] = {}
    float_consts: dict[str, float] = {}
    bool_consts: dict[str, bool] = {}
    # Pure scalar expressions (runtime scalar params / constants / scalar arith chains with no dataflow node)
    scalar_exprs: dict[str, str] = {}
    const_data_ssas: set[str] = set()
    zero_float_consts: set[str] = set()
    # Maps SSA name -> (node_id, shape, dtype, elem_bits)
    ssa_to_node: dict[str, tuple[int, tuple[int, ...], str, int]] = {}
    # Maps SSA name -> folded zero-copy view alias
    view_aliases: dict[str, _ViewAlias] = {}
    # Pending expand_dims on data tensors (collapsed with following tt.broadcast)
    pending_expand: dict[str, tuple[str, int]] = {}
    # Lazy range nodes: only materialize a graph node if a dataflow consumer actually uses the range
    make_range_defs: dict[str, dict[str, Any]] = {}
    # Lazy tensor index arithmetic nodes (e.g. offsets = arange + splat(i)) consumed by cmp/select/cast
    lazy_elem_defs: dict[str, dict[str, Any]] = {}
    lazy_expand_defs: dict[str, dict[str, Any]] = {}
    lazy_broadcast_defs: dict[str, dict[str, Any]] = {}

    next_nid = 0
    next_eid = 0
    next_lid = 0
    # Loop stack records: (loop_id, res_prefix, iter_arg_phis: list[(iter_ssa, phi_id, shape, dtype, bits)])
    loop_stack: list[tuple[int, str | None, list[tuple[str, int, tuple[int, ...], str, int]]]] = []
    # Explicit brace stack ("for" | "if" | "other", optional result prefix) so scf.if inside scf.for
    # never pops loop_stack and scf.if return values remain wired into dataflow!
    brace_stack: list[tuple[str, Any]] = []
    seen_loop = False

    def cur_loop_id() -> int | None:
        return loop_stack[-1][0] if loop_stack else None

    def cur_phase() -> str:
        if loop_stack:
            return "in_loop"
        return "epilogue" if seen_loop else "prologue"

    def begin_ssa_def(lhs: str) -> None:
        """Clear active bindings for a newly defined SSA name (handles sibling-loop SSA reuse)."""
        ssa_to_node.pop(lhs, None)
        scalar_exprs.pop(lhs, None)
        view_aliases.pop(lhs, None)
        pending_expand.pop(lhs, None)
        make_range_defs.pop(lhs, None)
        lazy_elem_defs.pop(lhs, None)
        lazy_expand_defs.pop(lhs, None)
        lazy_broadcast_defs.pop(lhs, None)
        int_consts.pop(lhs, None)
        float_consts.pop(lhs, None)
        bool_consts.pop(lhs, None)
        const_data_ssas.discard(lhs)
        zero_float_consts.discard(lhs)

    def snapshot_loop_scope() -> dict[str, Any]:
        return {
            "raw_defs": dict(raw_defs),
            "int_consts": dict(int_consts),
            "float_consts": dict(float_consts),
            "bool_consts": dict(bool_consts),
            "scalar_exprs": dict(scalar_exprs),
            "const_data_ssas": set(const_data_ssas),
            "zero_float_consts": set(zero_float_consts),
            "ssa_to_node": dict(ssa_to_node),
            "view_aliases": dict(view_aliases),
            "pending_expand": dict(pending_expand),
            "make_range_defs": dict(make_range_defs),
            "lazy_elem_defs": dict(lazy_elem_defs),
            "lazy_expand_defs": dict(lazy_expand_defs),
            "lazy_broadcast_defs": dict(lazy_broadcast_defs),
            "loop_ivars": dict(loop_ivars),
            "ptr_phi_offsets": dict(ptr_phi_offsets),
            "exported": {},
        }

    def restore_loop_scope(frame: dict[str, Any]) -> None:
        for name in (
            "raw_defs", "int_consts", "float_consts", "bool_consts", "scalar_exprs",
            "ssa_to_node", "view_aliases", "pending_expand", "make_range_defs",
            "lazy_elem_defs", "lazy_expand_defs", "lazy_broadcast_defs", "loop_ivars",
            "ptr_phi_offsets",
        ):
            target = {
                "raw_defs": raw_defs, "int_consts": int_consts, "float_consts": float_consts,
                "bool_consts": bool_consts, "scalar_exprs": scalar_exprs, "ssa_to_node": ssa_to_node,
                "view_aliases": view_aliases, "pending_expand": pending_expand,
                "make_range_defs": make_range_defs, "lazy_elem_defs": lazy_elem_defs,
                "lazy_expand_defs": lazy_expand_defs, "lazy_broadcast_defs": lazy_broadcast_defs,
                "loop_ivars": loop_ivars, "ptr_phi_offsets": ptr_phi_offsets,
            }[name]
            target.clear()
            target.update(frame[name])
        for name, target in (("const_data_ssas", const_data_ssas), ("zero_float_consts", zero_float_consts)):
            target.clear()
            target.update(frame[name])
        # Loop result aliases escape the loop region even though body-local SSA bindings do not.
        for key, value in frame["exported"].items():
            scalar_exprs.pop(key, None)
            view_aliases.pop(key, None)
            pending_expand.pop(key, None)
            make_range_defs.pop(key, None)
            lazy_elem_defs.pop(key, None)
            lazy_expand_defs.pop(key, None)
            lazy_broadcast_defs.pop(key, None)
            int_consts.pop(key, None)
            float_consts.pop(key, None)
            bool_consts.pop(key, None)
            ssa_to_node[key] = value

    loop_scope_stack: list[dict[str, Any]] = []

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

    def ensure_range_node(ssa: str) -> None:
        """Materialize a lazy `tt.make_range` node when consumed by a dataflow op."""
        if ssa not in make_range_defs:
            return
        info = make_range_defs[ssa]
        existing = ssa_to_node.get(ssa)
        if existing is not None:
            en = nodes.get(existing[0])
            if en is not None and en.loop_id == info["loop_id"] and en.phase == info["phase"]:
                return
            ssa_to_node.pop(ssa, None)
        nonlocal next_nid
        nid = next_nid
        next_nid += 1
        shape = info["shape"]
        n = Node(
            id=nid,
            kind="elem",
            name=f"range_{ssa.lstrip('%')}",
            loop_id=info["loop_id"],
            phase=info["phase"],
            shape=shape,
            dtype="int32",
            elem_bits=32,
            free_axes=tuple(range(len(shape))),
            attrs={
                "op": "tt.make_range",
                "start": info["start"],
                "end": info["end"],
                "ssa": ssa,
            },
        )
        nodes[nid] = n
        ssa_to_node[ssa] = (nid, shape, "int32", 32)

    def ensure_lazy_elem_node(ssa: str) -> None:
        """Materialize a skipped tensor index arith op on demand for mask/cast dataflow completeness."""
        if ssa not in lazy_elem_defs:
            return
        info = lazy_elem_defs[ssa]
        existing = ssa_to_node.get(ssa)
        if existing is not None:
            en = nodes.get(existing[0])
            if en is not None and en.loop_id == info["loop_id"] and en.phase == info["phase"]:
                return
            ssa_to_node.pop(ssa, None)
        nonlocal next_nid
        rd_l = info["def"]
        resolved_l: list[Any] = []
        expr_l: list[tuple[str, Any]] = []
        for op_ssa in rd_l.operands:
            spec = resolve_elem_operand(op_ssa, resolved_l)
            if spec is None:
                return
            expr_l.append(spec)
        nid = next_nid
        next_nid += 1
        shape_l = info["shape"]
        n = Node(
            id=nid,
            kind="elem",
            name=f"{rd_l.op.split('.')[-1]}_{ssa.lstrip('%')}",
            loop_id=info["loop_id"],
            phase=info["phase"],
            shape=shape_l,
            dtype=info["dt"],
            elem_bits=info["bits"],
            free_axes=tuple(range(len(shape_l))),
            attrs={"op": rd_l.op, "ssa": ssa, "expr_operands": expr_l},
        )
        nodes[nid] = n
        for src in resolved_l:
            add_edge(src[0], nid, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                     view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
        ssa_to_node[ssa] = (nid, shape_l, info["dt"], info["bits"])

    def ensure_expand_node(ssa: str) -> None:
        """Materialize an explicit broadcast node for a direct resolve of a lazy expand_dims."""
        if ssa not in lazy_expand_defs:
            return
        info = lazy_expand_defs[ssa]
        existing = ssa_to_node.get(ssa)
        if existing is not None:
            en = nodes.get(existing[0])
            if en is not None and en.loop_id == info["loop_id"] and en.phase == info["phase"]:
                return
            ssa_to_node.pop(ssa, None)
        src = resolve_source(info["src_ssa"])
        if src is None:
            return
        nonlocal next_nid
        nid = next_nid
        next_nid += 1
        axis = int(info["axis"])
        shape_e = info["shape"]
        dt_e = info.get("dt", src[2])
        bits_e = info.get("bits", src[3])
        n = Node(
            id=nid,
            kind="broadcast",
            name=f"bcast_{ssa.lstrip('%')}",
            loop_id=info["loop_id"],
            phase=info["phase"],
            shape=shape_e,
            dtype=dt_e,
            elem_bits=bits_e,
            free_axes=tuple(ax for ax in range(len(shape_e)) if ax != axis),
            attrs={"src_shape": src[1], "expanded_axis": axis, "ssa": ssa},
        )
        nodes[nid] = n
        add_edge(src[0], nid, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
        ssa_to_node[ssa] = (nid, shape_e, dt_e, bits_e)
        pending_expand.pop(ssa, None)

    def ensure_broadcast_node(ssa: str) -> None:
        """Materialize a deferred broadcast node once its source becomes resolvable."""
        if ssa not in lazy_broadcast_defs:
            return
        info = lazy_broadcast_defs[ssa]
        existing = ssa_to_node.get(ssa)
        if existing is not None:
            en = nodes.get(existing[0])
            if en is not None and en.loop_id == info["loop_id"] and en.phase == info["phase"]:
                return
            ssa_to_node.pop(ssa, None)
        src = resolve_source(info["src_ssa"])
        if src is None:
            return
        nonlocal next_nid
        out_shape = info["shape"]
        exp_axis = info.get("axis_hint")
        if exp_axis is None:
            if len(src[1]) == len(out_shape):
                exp_axis = None
            elif len(out_shape) == len(src[1]) + 1:
                for ax in range(len(out_shape)):
                    if out_shape[:ax] + out_shape[ax + 1 :] == src[1]:
                        exp_axis = ax
                        break
            else:
                exp_axis = None
        kept = tuple(ax for ax in range(len(out_shape)) if ax != exp_axis) if exp_axis is not None else ()
        nid = next_nid
        next_nid += 1
        n = Node(
            id=nid,
            kind="broadcast",
            name=f"bcast_{ssa.lstrip('%')}",
            loop_id=info["loop_id"],
            phase=info["phase"],
            shape=out_shape,
            dtype=info["dt"],
            elem_bits=info["bits"],
            free_axes=kept,
            attrs={"src_shape": src[1], "expanded_axis": exp_axis, "ssa": ssa},
        )
        nodes[nid] = n
        add_edge(src[0], nid, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
        ssa_to_node[ssa] = (nid, out_shape, info["dt"], info["bits"])

    def resolve_source(ssa: str) -> tuple[int, tuple[int, ...], str, int, F2Matrix | None, tuple[int, ...] | None, str] | None:
        """Resolve an operand SSA (unwrapping folded zero-copy views) to its producer Node & view."""
        if ssa in make_range_defs:
            ensure_range_node(ssa)
        if ssa in lazy_elem_defs:
            ensure_lazy_elem_node(ssa)
        if ssa in lazy_expand_defs:
            ensure_expand_node(ssa)
        if ssa in lazy_broadcast_defs:
            ensure_broadcast_node(ssa)
        if ssa in view_aliases:
            va = view_aliases[ssa]
            base = ssa_to_node.get(va.root_ssa)
            if base is None:
                return None
            nid, shape, dt, bits = base
            return nid, shape, dt, bits, va.view_matrix, va.view_perm, va.root_ssa
        base = ssa_to_node.get(ssa)
        if base is not None:
            nid, shape, dt, bits = base
            return nid, shape, dt, bits, None, None, ssa
        if ssa in pending_expand:
            src_ssa, _ = pending_expand[ssa]
            return resolve_source(src_ssa)
        return None

    def scalar_value_expr(ssa: str) -> str | None:
        """Resolve a scalar SSA to a symbolic Python expression string (for const operands)."""
        if ssa in scalar_exprs:
            return scalar_exprs[ssa]
        if ssa in bool_consts:
            return "True" if bool_consts[ssa] else "False"
        if ssa in float_consts:
            return repr(float_consts[ssa])
        if ssa in int_consts:
            return str(int_consts[ssa])
        if ssa in params:
            return ssa.lstrip("%")
        expr = _trace_scalar_expr(ssa, raw_defs, int_consts, params, loop_ivars)
        if expr != ssa.lstrip("%"):
            return expr
        return None

    def const_numeric_value(ssa: str) -> int | float | None:
        if ssa in float_consts:
            return float_consts[ssa]
        if ssa in int_consts:
            return int_consts[ssa]
        return None

    def attach_raw_mask_attrs(
        attrs: dict[str, Any],
        operands: tuple[str, ...],
        *,
        mask_idx: int,
        with_other: bool = False,
    ) -> None:
        """Wire raw load/store mask node (or scalar mask expr) and optional `other` constant."""
        if len(operands) <= mask_idx:
            return
        mask_ssa = operands[mask_idx]
        mask_src = resolve_source(mask_ssa)
        if mask_src is not None:
            attrs["mask_node"] = mask_src[0]
        else:
            mask_expr = scalar_value_expr(mask_ssa)
            if mask_expr is not None:
                attrs["mask_expr"] = mask_expr
        if with_other and len(operands) > mask_idx + 1:
            other_ssa = operands[mask_idx + 1]
            if other_ssa in bool_consts:
                attrs["mask_other"] = bool_consts[other_ssa]
            elif other_ssa in float_consts:
                attrs["mask_other"] = float_consts[other_ssa]
            elif other_ssa in int_consts:
                attrs["mask_other"] = int_consts[other_ssa]

    def resolve_elem_operand(op_ssa: str, resolved_in: list[Any]) -> tuple[str, Any] | None:
        """Resolve one elementwise operand to ('in', idx) or ('const', value)."""
        r = resolve_source(op_ssa)
        if r is not None:
            idx = len(resolved_in)
            resolved_in.append(r)
            return ("in", idx)
        if op_ssa in bool_consts:
            return ("const", bool_consts[op_ssa])
        if op_ssa in float_consts:
            return ("const", float_consts[op_ssa])
        if op_ssa in int_consts:
            return ("const", int(int_consts[op_ssa]))
        if op_ssa in scalar_exprs:
            return ("const", scalar_exprs[op_ssa])
        expr = scalar_value_expr(op_ssa)
        if expr is not None:
            return ("const", expr)
        return None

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

    current_block: str | None = None
    skipped_block_labels: set[str] = set()
    skipped_conditional_blocks: list[str] = []
    active_skipped_block = False

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        raw = _strip_loc(lines[i])
        i += 1
        if raw.startswith("^"):
            lm_label = re.match(r"^(\^[\w$]+):", raw)
            if lm_label:
                current_block = lm_label.group(1)
                active_skipped_block = current_block in skipped_block_labels
            continue
        if active_skipped_block:
            continue
        if raw.startswith("cf.cond_br"):
            cm = re.match(
                r"^cf\.cond_br\s+%[\w$]+(?:#\d+)?\s*,\s*(\^[\w$]+)\s*(?:\([^)]*\))?\s*,\s*(\^[\w$]+)\s*(?:\([^)]*\))?(?=\s|:|$)",
                raw,
            )
            if cm and not re.search(r"\^[\w$]+\s*\(", raw):
                t_bb, _f_bb = cm.group(1), cm.group(2)
                if _block_is_simple_early_return(lines, i, t_bb):
                    if t_bb not in skipped_block_labels:
                        skipped_block_labels.add(t_bb)
                        skipped_conditional_blocks.append(t_bb)
            continue
        if raw.startswith("cf.br"):
            continue
        if not raw or raw.startswith(("#", "//", "module", "tt.func", "tt.return", "^bb")):
            continue

        # --- Closing brace (or `} else {`) of scf.for / scf.if / function ---
        if raw.startswith("}"):
            if raw.endswith("{"):
                # `} else {` switches the active branch of the innermost scf.if frame
                if "else" in raw and brace_stack and brace_stack[-1][0] == "if" and isinstance(brace_stack[-1][1], dict):
                    brace_stack[-1][1]["in_else"] = True
                continue
            kind_closed, payload_closed = brace_stack.pop() if brace_stack else ("other", None)
            if kind_closed == "if" and isinstance(payload_closed, dict):
                frame_i = payload_closed
                if frame_i.get("res") is not None and frame_i["then"] and frame_i["else"]:
                    cond_expr = scalar_value_expr(frame_i["cond"]) if frame_i.get("cond") else None
                    if cond_expr is not None:
                        for res_idx, t_entry in frame_i["then"].items():
                            e_entry = frame_i["else"].get(res_idx)
                            if e_entry is None:
                                continue
                            t_key, _t_ssa, t_src = t_entry
                            _e_key, _e_ssa, e_src = e_entry
                            if t_src[0] == e_src[0]:
                                continue
                            sel_shape = t_src[1]
                            if not sel_shape:
                                continue
                            sel_node = add_node(
                                "elem",
                                f"select_{t_key.lstrip('%')}",
                                shape=sel_shape,
                                dtype=t_src[2],
                                elem_bits=t_src[3],
                                free_axes=tuple(range(len(sel_shape))),
                                attrs={
                                    "op": "arith.select",
                                    "ssa": t_key,
                                    "expr_operands": [("const", cond_expr), ("in", 0), ("in", 1)],
                                },
                            )
                            add_edge(
                                t_src[0], sel_node.id, "in",
                                shape=t_src[1], dtype=t_src[2], elem_bits=t_src[3],
                                view_matrix=t_src[4], view_perm=t_src[5], buffer_name=t_src[6],
                            )
                            add_edge(
                                e_src[0], sel_node.id, "in",
                                shape=e_src[1], dtype=e_src[2], elem_bits=e_src[3],
                                view_matrix=e_src[4], view_perm=e_src[5], buffer_name=e_src[6],
                            )
                            ssa_to_node[t_key] = (sel_node.id, sel_shape, t_src[2], t_src[3])
            if kind_closed == "for" and loop_stack:
                loop_stack.pop()
                if loop_scope_stack:
                    restore_loop_scope(loop_scope_stack.pop())
                if not loop_stack:
                    seen_loop = True
            continue

        # --- scf.if inside or outside scf.for: track brace depth and optional result prefix ---
        if_m = re.match(r"^(?:(%[\w$]+(?::\d+)?)\s*=\s*)?scf\.if\b\s*(%[\w$]+)?", raw)
        if if_m and raw.endswith("{"):
            if_res = if_m.group(1).split(":")[0] if if_m.group(1) else None
            brace_stack.append(("if", {
                "res": if_res,
                "cond": if_m.group(2),
                "then": {},
                "else": {},
                "in_else": False,
            }))
            continue

        # --- scf.yield: close loop-carried back-edges for scf.for, or bind result SSA for scf.if ---
        if raw.startswith("scf.yield"):
            colon = raw.rfind(" : ")
            yield_part = raw[:colon] if colon != -1 else raw
            yield_vals = _RE_SSA_NAMES.findall(yield_part)
            if brace_stack and brace_stack[-1][0] == "for" and loop_stack:
                lid, res_prefix, phi_entries = loop_stack[-1]
                scope_frame = loop_scope_stack[-1] if loop_scope_stack else None
                for idx, (y_ssa, entry) in enumerate(zip(yield_vals, phi_entries)):
                    if entry is None:
                        continue
                    _, phi_id, shape, dt, bits = entry
                    src = resolve_source(y_ssa)
                    if src is not None:
                        src_nid, s_shape, s_dt, s_bits, vm, vp, buf_n = src
                        edge_shape = s_shape if s_shape else (shape if shape else (1,))
                        add_edge(
                            src_nid, phi_id, "back",
                            shape=edge_shape, dtype=s_dt, elem_bits=s_bits,
                            view_matrix=vm, view_perm=vp,
                            is_loop_carried=True, buffer_name=buf_n,
                        )
                        if res_prefix is not None:
                            out_key = f"{res_prefix}#{idx}" if len(phi_entries) > 1 else res_prefix
                            ssa_to_node[out_key] = (src_nid, shape, dt, bits)
                            if scope_frame is not None:
                                scope_frame["exported"][out_key] = (src_nid, shape, dt, bits)
            elif brace_stack and brace_stack[-1][0] == "if" and isinstance(brace_stack[-1][1], dict):
                frame_i = brace_stack[-1][1]
                if_res = frame_i.get("res")
                if if_res is not None:
                    branch_key = "else" if frame_i.get("in_else") else "then"
                    for idx, y_ssa in enumerate(yield_vals):
                        src = resolve_source(y_ssa)
                        if src is not None:
                            out_key = f"{if_res}#{idx}" if len(yield_vals) > 1 else if_res
                            frame_i[branch_key][idx] = (out_key, y_ssa, src)
                            if branch_key == "then":
                                ssa_to_node.setdefault(out_key, (src[0], src[1], src[2], src[3]))
            continue

        # --- scf.for loop header ---
        fm = _RE_SCF_FOR.match(raw)
        if fm:
            brace_stack.append(("for", None))
            loop_scope_stack.append(snapshot_loop_scope())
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
            ret_types = re.findall(r"tensor<(?:[^<>]|<[^<>]*>)+>|!tt\.ptr<[^<>]*>|i\d+|f\d+", ret_types_part)
            pairs = [p.strip() for p in im.group(1).split(",") if "=" in p] if im else []

            # Look ahead inside this loop body for scalar iter_arg updates (before they are parsed in the main pass).
            probe_defs: dict[str, _RawDef] | None = None
            body_yield_vals: list[str] = []
            if im and pairs:
                probe_defs = dict(raw_defs)
                depth = 1
                j = i
                while j < n_lines:
                    bline = _strip_loc(lines[j])
                    j += 1
                    if not bline:
                        continue
                    if bline.startswith("}"):
                        if bline.endswith("{"):
                            continue
                        depth -= 1
                        if depth <= 0:
                            break
                        continue
                    if depth == 1 and bline.startswith("scf.yield"):
                        colon_b = bline.rfind(" : ")
                        yp_b = bline[:colon_b] if colon_b != -1 else bline
                        body_yield_vals = _RE_SSA_NAMES.findall(yp_b)
                        break
                    am_b = _RE_ASSIGN.match(bline)
                    if am_b and not bline.startswith(("tt.store", "tt.descriptor_store")):
                        l2, r2 = am_b.group(1), am_b.group(2)
                        op_tok2 = r2.split()[0].strip('"')
                        if not op_tok2.startswith("scf."):
                            cidx2 = r2.rfind(" : ")
                            op_part2 = r2[:cidx2] if cidx2 != -1 else r2
                            typ2 = r2[cidx2 + 3 :] if cidx2 != -1 else ""
                            clean2 = re.sub(r"<?\{[^}]*\}>?", " ", op_part2)
                            ops2 = tuple(_RE_SSA_NAMES.findall(clean2))
                            probe_defs[l2] = _RawDef(lhs=l2, op=op_tok2, rhs=r2, operands=ops2, type_str=typ2)
                    if bline.endswith("{"):
                        depth += 1

            loop_stack.append((lid, res_prefix, phi_entries))
            if im:
                for idx, pair in enumerate(pairs):
                    iter_ssa, init_ssa = [x.strip() for x in pair.split("=", 1)]
                    begin_ssa_def(iter_ssa)
                    tstr = ret_types[idx] if idx < len(ret_types) else ""
                    parsed = _parse_tensor_type(tstr)
                    if parsed is None:
                        if not tstr:
                            phi_entries.append(None)
                            continue
                        dt_s, bits_s = _dtype_bits(tstr.strip().split()[0])
                        init_expr = _trace_scalar_expr(init_ssa, raw_defs, int_consts, params, loop_ivars)
                        if init_ssa in float_consts:
                            init_val_s: Any = float_consts[init_ssa]
                            is_const_init_s = True
                        elif init_ssa in int_consts:
                            init_val_s = int_consts[init_ssa]
                            is_const_init_s = True
                        else:
                            init_val_s = float_consts.get(init_ssa, 0.0 if init_ssa in zero_float_consts else None)
                            is_const_init_s = init_ssa in const_data_ssas
                        delta_expr = None
                        y_ssa = body_yield_vals[idx] if idx < len(body_yield_vals) else None
                        if y_ssa is not None and probe_defs is not None:
                            delta_expr = _trace_iter_delta(
                                y_ssa, iter_ssa, probe_defs, int_consts, params, loop_ivars
                            )
                        is_float_scalar = dt_s.startswith(("float", "bfloat"))
                        if not is_float_scalar and delta_expr is not None:
                            # Keep simple linear integer coordinate/offset recurrences as closed-form scalar exprs.
                            k_expr = loop_ivars.get(ivar, f"k_{lid}")
                            lb_expr = loop_bounds[lid]["lb_expr"]
                            if delta_expr == "0":
                                scalar_loop_expr = init_expr
                            elif delta_expr == str(int(st or 1)):
                                step_delta = k_expr if lb_expr == "0" else f"({k_expr} - {lb_expr})"
                                scalar_loop_expr = _expr_add(init_expr, step_delta)
                            else:
                                iters_expr = (
                                    f"({k_expr} // {int(st or 1)})" if lb_expr == "0"
                                    else f"(({k_expr} - {lb_expr}) // {int(st or 1)})"
                                )
                                scalar_loop_expr = _expr_add(init_expr, _expr_mul(iters_expr, delta_expr))
                            loop_ivars[iter_ssa] = scalar_loop_expr
                            phi_entries.append(None)
                            continue
                        phi_s = add_node(
                            "phi",
                            f"phi_{iter_ssa.lstrip('%')}_L{lid}",
                            shape=(), dtype=dt_s, elem_bits=bits_s,
                            free_axes=(),
                            attrs={
                                "iter_ssa": iter_ssa,
                                "loop_id": lid,
                                "const_init": is_const_init_s,
                                "init_val": init_val_s,
                                "init_expr": init_expr,
                            },
                        )
                        if not is_const_init_s:
                            src_init = resolve_source(init_ssa)
                            if src_init is not None:
                                src_nid, s_shape, s_dt, s_bits, vm, vp, buf_n = src_init
                                add_edge(
                                    src_nid, phi_s.id, "init",
                                    shape=s_shape if s_shape else (1,),
                                    dtype=s_dt, elem_bits=s_bits,
                                    view_matrix=vm, view_perm=vp, buffer_name=buf_n,
                                )
                        ssa_to_node[iter_ssa] = (phi_s.id, (), dt_s, bits_s)
                        phi_entries.append((iter_ssa, phi_s.id, (), dt_s, bits_s))
                        continue
                    shape, dt, bits, is_ptr = parsed
                    if is_ptr:
                        y_ssa_p = body_yield_vals[idx] if idx < len(body_yield_vals) else None
                        if y_ssa_p is not None and probe_defs is not None:
                            delta_p = _trace_iter_delta(
                                y_ssa_p, iter_ssa, probe_defs, int_consts, params, loop_ivars
                            )
                            if delta_p is not None:
                                st_p = int(st or 1)
                                k_expr_p = loop_ivars.get(ivar, f"k_{lid}")
                                lb_expr_p = loop_bounds[lid]["lb_expr"]
                                cond_off = _trace_conditional_increment_offset(
                                    delta_p, k_expr_p, lb_expr_p, st_p
                                )
                                if delta_p == "0":
                                    off_expr_p = "0"
                                elif cond_off is not None:
                                    off_expr_p = cond_off
                                elif st_p == 1 and lb_expr_p == "0":
                                    off_expr_p = _expr_mul(k_expr_p, delta_p)
                                elif lb_expr_p == "0":
                                    off_expr_p = _expr_mul(f"({k_expr_p} // {st_p})", delta_p)
                                else:
                                    off_expr_p = _expr_mul(f"(({k_expr_p} - {lb_expr_p}) // {st_p})", delta_p)
                                ptr_phi_offsets[iter_ssa] = (init_ssa, off_expr_p)
                        phi_entries.append(None)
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
                    bname, strides = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, shape, ptr_phi_offsets)
                    p_param, p_scalar, p_starts, p_strides = _trace_ptr_components(
                        ptr_ssa, raw_defs, int_consts, params, loop_ivars, shape, bname, strides, ptr_phi_offsets
                    )
                    hb = HbmBoundary(
                        tensor_name=bname, dtype=dt, elem_bits=bits,
                        base_bytes=0, bit_strides=build_hbm_bit_strides(shape, strides, bits),
                        valid_shape=shape, mutability="output_abi", has_mask=has_mask,
                    )
                    src = resolve_source(val_ssa)
                    store_attrs = {
                        "elem_strides": strides,
                        "ptr_param": p_param,
                        "ptr_scalar_offset": p_scalar,
                        "axis_start_exprs": p_starts,
                        "axis_stride_exprs": p_strides,
                    }
                    if src is None:
                        sc_val = const_numeric_value(val_ssa)
                        if sc_val is not None:
                            store_attrs["store_const"] = sc_val
                    if has_mask:
                        attach_raw_mask_attrs(store_attrs, operands, mask_idx=2, with_other=False)
                    sn = add_node("store", f"store_{bname}", shape=shape, dtype=dt, elem_bits=bits,
                                  free_axes=tuple(range(len(shape))), hbm_boundary=hb,
                                  attrs=store_attrs)
                    if src:
                        add_edge(src[0], sn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                elif not is_desc and "!tt.ptr<" in type_str and "tensor<" not in type_str:
                    src = resolve_source(val_ssa)
                    if src is not None:
                        dt_s, bits_s = src[2], src[3]
                    else:
                        pm_s = _RE_PTR_ELEM.search(type_str)
                        dt_s, bits_s = _dtype_bits(pm_s.group(1)) if pm_s else ("float32", 32)
                    bname_s, _ = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, (), ptr_phi_offsets)
                    p_param_s, p_scalar_s, _, _ = _trace_ptr_components(
                        ptr_ssa, raw_defs, int_consts, params, loop_ivars, (), bname_s, (), ptr_phi_offsets
                    )
                    hb_s = HbmBoundary(
                        tensor_name=bname_s, dtype=dt_s, elem_bits=bits_s,
                        base_bytes=0, bit_strides=(), valid_shape=(),
                        mutability="output_abi", has_mask=has_mask,
                    )
                    s_store_attrs = {
                        "elem_strides": (),
                        "ptr_param": p_param_s,
                        "ptr_scalar_offset": p_scalar_s,
                        "axis_start_exprs": (),
                        "axis_stride_exprs": (),
                        "is_scalar_store": True,
                    }
                    if src is None:
                        sc_val_s = const_numeric_value(val_ssa)
                        if sc_val_s is not None:
                            s_store_attrs["store_const"] = sc_val_s
                    if has_mask:
                        attach_raw_mask_attrs(s_store_attrs, operands, mask_idx=2, with_other=False)
                    sn = add_node(
                        "store", f"store_{bname_s}",
                        shape=(), dtype=dt_s, elem_bits=bits_s,
                        free_axes=(), hbm_boundary=hb_s,
                        attrs=s_store_attrs,
                    )
                    if src is not None:
                        # Scalar edges carry a 1-element shape to keep generic layout solvers safe.
                        add_edge(src[0], sn.id, "in", shape=(1,), dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
            continue

        # --- Multi-line "tt.reduce" op ---
        am = _RE_ASSIGN.match(raw)
        if not am:
            continue
        lhs, rhs = am.group(1), am.group(2)
        begin_ssa_def(lhs)

        if rhs.startswith('"tt.reduce"') or rhs.startswith("tt.reduce"):
            block_lines = [rhs]
            while i < n_lines and not block_lines[-1].strip().startswith("})"):
                block_lines.append(_strip_loc(lines[i]))
                i += 1
            full_text = " ".join(block_lines)
            in_ssa_m = re.search(r'"?tt\.reduce"?\((%[\w$]+(?:#\d+)?)\)', full_text)
            ax_m = _RE_AXIS.search(full_text)
            tail_m = re.search(r"\}\)\s*:\s*\(([^)]+)\)\s*->\s*(.+)$", full_text)
            if in_ssa_m and tail_m:
                in_ssa = in_ssa_m.group(1)
                axis = int(ax_m.group(1)) if ax_m else 0
                out_raw = tail_m.group(2).strip()
                out_parsed = _parse_tensor_type(out_raw)
                in_parsed = _parse_tensor_type(tail_m.group(1))
                if out_parsed is None and out_raw and "tensor<" not in out_raw:
                    sdt, sbits = _dtype_bits(out_raw.split()[0])
                    out_parsed = ((), sdt, sbits, False)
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
                        attrs={"reduce_type": rtype, "axis": axis, "ssa": lhs},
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
            if m := _RE_DENSE_BOOL.search(rhs) or _RE_SCALAR_BOOL.search(rhs):
                bool_consts[lhs] = m.group(1) == "true"
                const_data_ssas.add(lhs)
                continue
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
            if op0 in bool_consts:
                bool_consts[lhs] = bool_consts[op0]
                const_data_ssas.add(lhs)
                continue
            if op0 in float_consts:
                float_consts[lhs] = float_consts[op0]
                const_data_ssas.add(lhs)
                if float_consts[lhs] == 0.0:
                    zero_float_consts.add(lhs)
                continue
            if op0 in scalar_exprs:
                scalar_exprs[lhs] = scalar_exprs[op0]
                continue
            src = resolve_source(op0)
            if src is not None and len(src[1]) == 0:
                # Scalar dataflow node (e.g. scalar reduce) splatted to tensor: alias it as a scalar edge source.
                ssa_to_node[lhs] = (src[0], (), src[2], src[3])
                continue
            if not _ssa_is_pointer(op0, raw_defs, params):
                expr = scalar_value_expr(op0)
                if expr is not None:
                    scalar_exprs[lhs] = expr
                    continue

        # --- Global Loads (tt.load & tt.descriptor_load) ---
        if rd.op in ("tt.load", "tt.descriptor_load"):
            is_desc = rd.op == "tt.descriptor_load"
            parsed = _parse_tensor_type(rd.type_str)
            if parsed is None:
                if not is_desc and "!tt.ptr<" in rd.type_str and "tensor<" not in rd.type_str:
                    ptr_ssa = rd.operands[0]
                    has_mask_s = len(rd.operands) >= 2
                    pm_l = _RE_PTR_ELEM.search(rd.type_str)
                    dt_l, bits_l = _dtype_bits(pm_l.group(1)) if pm_l else ("float32", 32)
                    bname_l, _ = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, (), ptr_phi_offsets)
                    p_param_l, p_scalar_l, _, _ = _trace_ptr_components(
                        ptr_ssa, raw_defs, int_consts, params, loop_ivars, (), bname_l, (), ptr_phi_offsets
                    )
                    mut_l = "static_weight" if bname_l in static_set else "dynamic"
                    hb_l = HbmBoundary(
                        tensor_name=bname_l, dtype=dt_l, elem_bits=bits_l,
                        base_bytes=0, bit_strides=(), valid_shape=(),
                        mutability=mut_l, has_mask=has_mask_s,
                    )
                    scalar_load_attrs = {
                        "ssa": lhs,
                        "is_descriptor": False,
                        "ptr_param": p_param_l,
                        "ptr_scalar_offset": p_scalar_l,
                        "axis_start_exprs": (),
                        "axis_stride_exprs": (),
                        "is_scalar_load": True,
                        "elem_strides": (),
                    }
                    if has_mask_s:
                        attach_raw_mask_attrs(scalar_load_attrs, rd.operands, mask_idx=1, with_other=True)
                    ln_s = add_node(
                        "load", f"load_{bname_l}_{lhs.lstrip('%')}",
                        shape=(), dtype=dt_l, elem_bits=bits_l,
                        free_axes=(), hbm_boundary=hb_l,
                        attrs=scalar_load_attrs,
                    )
                    ssa_to_node[lhs] = (ln_s.id, (), dt_l, bits_l)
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
                bname, strides = _trace_ptr_and_strides(ptr_ssa, raw_defs, int_consts, params, shape, ptr_phi_offsets)
                p_param, p_scalar, p_starts, p_strides = _trace_ptr_components(
                    ptr_ssa, raw_defs, int_consts, params, loop_ivars, shape, bname, strides, ptr_phi_offsets
                )
                extra_load_attrs["ptr_param"] = p_param
                extra_load_attrs["ptr_scalar_offset"] = p_scalar
                extra_load_attrs["axis_start_exprs"] = p_starts
                extra_load_attrs["axis_stride_exprs"] = p_strides
                if len(shape) == 1:
                    extra_load_attrs["ptr_base_expr"] = _trace_1d_ptr_base_offset(
                        ptr_ssa, raw_defs, int_consts, params, loop_ivars
                    )
                if has_mask:
                    attach_raw_mask_attrs(extra_load_attrs, rd.operands, mask_idx=1, with_other=True)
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

        # --- Atomic read-modify-write (lowered as an HBM store with atomic op) ---
        if rd.op == "tt.atomic_rmw" and len(rd.operands) >= 2:
            ptr_ssa_a, val_ssa_a = rd.operands[0], rd.operands[1]
            has_mask_a = len(rd.operands) >= 3
            arrow_a = rd.type_str.split("->")
            result_str_a = arrow_a[-1].strip() if len(arrow_a) >= 2 else ""
            out_p_a = _parse_tensor_type(result_str_a) if result_str_a else _parse_tensor_type(rd.type_str)
            if out_p_a is not None:
                shape_a, dt_a, bits_a, _ = out_p_a
            else:
                if result_str_a and "tensor<" not in result_str_a and "!tt." not in result_str_a:
                    dt_a, bits_a = _dtype_bits(result_str_a.split()[0])
                else:
                    pm_a = _RE_PTR_ELEM.search(rd.type_str)
                    dt_a, bits_a = _dtype_bits(pm_a.group(1)) if pm_a else ("float32", 32)
                shape_a = ()
            op_m_a = re.search(r"tt\.atomic_rmw\s+([a-zA-Z0-9_]+)", rhs)
            raw_atom = op_m_a.group(1) if op_m_a else ""
            atomic_map = {
                "fadd": "add", "add": "add", "addf": "add",
                "fmax": "max", "max": "max", "maxnumf": "max",
                "fmin": "min", "min": "min", "minnumf": "min",
            }
            atomic_op = atomic_map.get(raw_atom, raw_atom)
            bname_a, strides_a = _trace_ptr_and_strides(ptr_ssa_a, raw_defs, int_consts, params, shape_a, ptr_phi_offsets)
            p_param_a, p_scalar_a, p_starts_a, p_strides_a = _trace_ptr_components(
                ptr_ssa_a, raw_defs, int_consts, params, loop_ivars, shape_a, bname_a, strides_a, ptr_phi_offsets
            )
            hb_a = HbmBoundary(
                tensor_name=bname_a, dtype=dt_a, elem_bits=bits_a,
                base_bytes=0, bit_strides=build_hbm_bit_strides(shape_a, strides_a, bits_a),
                valid_shape=shape_a, mutability="output_abi", has_mask=has_mask_a,
            )
            atomic_attrs: dict[str, Any] = {
                "atomic_op": atomic_op,
                "ptr_param": p_param_a,
                "ptr_scalar_offset": p_scalar_a,
                "axis_start_exprs": p_starts_a,
                "axis_stride_exprs": p_strides_a,
                "elem_strides": strides_a,
                "ssa": lhs,
            }
            if has_mask_a:
                attach_raw_mask_attrs(atomic_attrs, rd.operands, mask_idx=2, with_other=False)
            val_src_a = resolve_source(val_ssa_a)
            sn_a = add_node(
                "store", f"store_atomic_{bname_a}",
                shape=shape_a, dtype=dt_a, elem_bits=bits_a,
                free_axes=tuple(range(len(shape_a))), hbm_boundary=hb_a,
                attrs=atomic_attrs,
            )
            if val_src_a is not None:
                edge_shape_a = val_src_a[1] if val_src_a[1] else shape_a
                add_edge(val_src_a[0], sn_a.id, "in", shape=edge_shape_a, dtype=val_src_a[2], elem_bits=val_src_a[3],
                         view_matrix=val_src_a[4], view_perm=val_src_a[5], buffer_name=val_src_a[6])
            ssa_to_node[lhs] = (sn_a.id, shape_a, dt_a, bits_a)
            continue

        # --- expand_dims + broadcast on non-pointer tensors (including mask/index chains) ---
        if rd.op == "tt.expand_dims" and rd.operands and "!tt.ptr<" not in rd.type_str:
            src_ssa = rd.operands[0]
            src = resolve_source(src_ssa)
            if src is None:
                continue
            am_ax = _RE_AXIS.search(rhs)
            axis = int(am_ax.group(1)) if am_ax else 0
            out_p_e = _parse_last_tensor_type(rd.type_str)
            if out_p_e is not None:
                out_shape_e, dt_e, bits_e, _ = out_p_e
            else:
                out_shape_e = src[1][:axis] + (1,) + src[1][axis:]
                dt_e, bits_e = src[2], src[3]
            pending_expand[lhs] = (src_ssa, axis)
            lazy_expand_defs[lhs] = {
                "src_ssa": src_ssa,
                "axis": axis,
                "shape": out_shape_e,
                "dt": dt_e,
                "bits": bits_e,
                "loop_id": cur_loop_id(),
                "phase": cur_phase(),
            }
            continue

        if rd.op == "tt.broadcast" and rd.operands and "!tt.ptr<" not in rd.type_str:
            src_ssa = rd.operands[0]
            arrow_b = rd.type_str.split("->")
            out_p_b = _parse_tensor_type(arrow_b[-1])
            if out_p_b is None:
                continue
            out_shape_b, dt_b, bits_b, _ = out_p_b
            ins_ax: int | None = None
            if src_ssa in pending_expand:
                src_ssa, ins_ax = pending_expand[src_ssa]
            src = resolve_source(src_ssa)
            if src is not None:
                if ins_ax is not None:
                    exp_axis = ins_ax
                elif len(src[1]) == len(out_shape_b):
                    exp_axis = None
                elif len(out_shape_b) == len(src[1]) + 1:
                    exp_axis = None
                    for ax in range(len(out_shape_b)):
                        if out_shape_b[:ax] + out_shape_b[ax + 1 :] == src[1]:
                            exp_axis = ax
                            break
                else:
                    exp_axis = None
                kept = tuple(ax for ax in range(len(out_shape_b)) if ax != exp_axis) if exp_axis is not None else ()
                bn = add_node(
                    "broadcast", f"bcast_{lhs.lstrip('%')}",
                    shape=out_shape_b, dtype=dt_b, elem_bits=bits_b,
                    free_axes=kept,
                    attrs={"src_shape": src[1], "expanded_axis": exp_axis, "ssa": lhs},
                )
                add_edge(src[0], bn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                         view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                ssa_to_node[lhs] = (bn.id, out_shape_b, dt_b, bits_b)
            else:
                lazy_broadcast_defs[lhs] = {
                    "src_ssa": src_ssa,
                    "shape": out_shape_b,
                    "dt": dt_b,
                    "bits": bits_b,
                    "axis_hint": ins_ax,
                    "loop_id": cur_loop_id(),
                    "phase": cur_phase(),
                }
            continue

        # --- Tensor range / comparisons / select (mask dataflow) ---
        if rd.op == "tt.make_range":
            parsed_r = _parse_tensor_type(rd.type_str)
            if parsed_r is not None:
                shape_r = parsed_r[0]
                sm = re.search(r"start\s*=\s*(-?\d+)", rhs)
                em = re.search(r"end\s*=\s*(-?\d+)", rhs)
                make_range_defs[lhs] = {
                    "shape": shape_r,
                    "start": int(sm.group(1)) if sm else 0,
                    "end": int(em.group(1)) if em else (shape_r[0] if shape_r else 0),
                    "loop_id": cur_loop_id(),
                    "phase": cur_phase(),
                }
            continue

        if rd.op in ("arith.cmpi", "arith.cmpf"):
            is_tensor_cmp = "tensor<" in rd.type_str
            shape_c: tuple[int, ...] = ()
            shape_ok = True
            if is_tensor_cmp:
                parsed_c = _parse_tensor_type(rd.type_str)
                if parsed_c is None:
                    shape_ok = False
                else:
                    shape_c = parsed_c[0]
            if shape_ok:
                pred_m = re.search(r"arith\.cmp[if]\s+([a-z]+)", rhs)
                predicate = pred_m.group(1) if pred_m else ""
                resolved_c: list[Any] = []
                expr_c: list[tuple[str, Any]] = []
                for op_ssa in rd.operands:
                    spec = resolve_elem_operand(op_ssa, resolved_c)
                    if spec is not None:
                        expr_c.append(spec)
                if len(expr_c) == len(rd.operands) and resolved_c:
                    en = add_node(
                        "elem", f"{rd.op.split('.')[-1]}_{lhs.lstrip('%')}",
                        shape=shape_c, dtype="bool", elem_bits=1,
                        free_axes=tuple(range(len(shape_c))),
                        attrs={
                            "op": rd.op,
                            "predicate": predicate,
                            "ssa": lhs,
                            "expr_operands": expr_c,
                        },
                    )
                    for src in resolved_c:
                        add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                    ssa_to_node[lhs] = (en.id, shape_c, "bool", 1)
                elif not is_tensor_cmp and len(expr_c) == len(rd.operands):
                    arg_exprs: list[str] = []
                    ok_cmp = True
                    for op_ssa in rd.operands:
                        ex = scalar_value_expr(op_ssa)
                        if ex is None:
                            ok_cmp = False
                            break
                        arg_exprs.append(ex)
                    if ok_cmp:
                        expr_cmp = _scalar_cmp_expr(predicate, arg_exprs)
                        if expr_cmp is not None:
                            scalar_exprs[lhs] = expr_cmp
            continue

        if rd.op == "arith.select":
            out_shape_s: tuple[int, ...] = ()
            if "tensor<" in rd.type_str:
                out_p = _parse_last_tensor_type(rd.type_str)
                if out_p is None:
                    continue
                out_shape_s, dt_s, bits_s, _ = out_p
            else:
                raw_out_s = rd.type_str.strip()
                if not raw_out_s or "!tt." in raw_out_s or "tensor<" in raw_out_s:
                    continue
                dt_s, bits_s = _dtype_bits(raw_out_s.split(",")[-1].strip().split()[0])
            has_nonuniform_table = any(
                (dd := raw_defs.get(o)) is not None
                and dd.op == "arith.constant"
                and "dense<[" in dd.rhs
                for o in rd.operands
            )
            if not has_nonuniform_table:
                resolved_s: list[Any] = []
                expr_s: list[tuple[str, Any]] = []
                for op_ssa in rd.operands:
                    spec = resolve_elem_operand(op_ssa, resolved_s)
                    if spec is not None:
                        expr_s.append(spec)
                if len(expr_s) == len(rd.operands) and resolved_s:
                    en = add_node(
                        "elem", f"select_{lhs.lstrip('%')}",
                        shape=out_shape_s, dtype=dt_s, elem_bits=bits_s,
                        free_axes=tuple(range(len(out_shape_s))),
                        attrs={"op": "arith.select", "ssa": lhs, "expr_operands": expr_s},
                    )
                    for src in resolved_s:
                        add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                    ssa_to_node[lhs] = (en.id, out_shape_s, dt_s, bits_s)
            continue

        if rd.op in (
            "arith.extsi", "arith.extui", "arith.trunci", "arith.truncf", "arith.extf",
            "tt.fp_to_fp", "arith.sitofp", "arith.uitofp", "arith.fptosi",
        ) and "tensor<" in rd.type_str:
            arrow_c = re.split(r"\s*(?:->|\bto\b)\s*", rd.type_str)
            out_p_c = _parse_tensor_type(arrow_c[-1])
            src_c = resolve_source(rd.operands[0]) if rd.operands else None
            if src_c is not None and out_p_c is not None:
                out_shape_c, dt_c, bits_c, _ = out_p_c
                cn_c = add_node(
                    "cast", f"cast_{lhs.lstrip('%')}",
                    shape=out_shape_c, dtype=dt_c, elem_bits=bits_c,
                    free_axes=tuple(range(len(out_shape_c))),
                    attrs={"op": rd.op, "ssa": lhs},
                )
                add_edge(src_c[0], cn_c.id, "in", shape=src_c[1], dtype=src_c[2], elem_bits=src_c[3],
                         view_matrix=src_c[4], view_perm=src_c[5], buffer_name=src_c[6])
                ssa_to_node[lhs] = (cn_c.id, out_shape_c, dt_c, bits_c)
            continue

        # --- Skip pure pointer / scalar / index arithmetic ---
        if _is_pointer_or_index_type(rd.type_str):
            if (
                rd.op.startswith(("arith.", "math."))
                and "tensor<" in rd.type_str
                and "!tt.ptr<" not in rd.type_str
                and "!tt.tensordesc<" not in rd.type_str
            ):
                parsed_l = _parse_tensor_type(rd.type_str)
                if parsed_l is not None and not parsed_l[3]:
                    lazy_elem_defs[lhs] = {
                        "def": rd,
                        "shape": parsed_l[0],
                        "dt": parsed_l[1],
                        "bits": parsed_l[2],
                        "loop_id": cur_loop_id(),
                        "phase": cur_phase(),
                    }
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
        if rd.op in (
            "arith.truncf", "arith.extf", "tt.fp_to_fp", "arith.sitofp", "arith.uitofp", "arith.fptosi",
            "arith.extsi", "arith.extui", "arith.trunci",
        ):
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
            elif out_p is None:
                out_raw_c = arrow[-1].strip()
                if out_raw_c and "tensor<" not in out_raw_c and "!tt." not in out_raw_c:
                    dt, bits = _dtype_bits(out_raw_c)
                    if src is not None and len(src[1]) == 0:
                        cn = add_node(
                            "cast", f"cast_{lhs.lstrip('%')}",
                            shape=(), dtype=dt, elem_bits=bits,
                            attrs={"op": rd.op, "ssa": lhs},
                        )
                        add_edge(src[0], cn.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                        ssa_to_node[lhs] = (cn.id, (), dt, bits)
                    else:
                        in_expr = scalar_value_expr(rd.operands[0]) if rd.operands else None
                        if in_expr is not None:
                            scalar_exprs[lhs] = _scalar_cast_expr(rd.op, in_expr, dt)
            continue

        # --- Scalar extern_elementwise (e.g. libdevice __nv_rsqrtf) ---
        if rd.op == "tt.extern_elementwise" and rd.operands:
            sym_m = re.search(r'symbol\s*=\s*"([^"]+)"', rhs)
            mapped_op = _EXTERN_ELEM_OP_MAP.get(sym_m.group(1)) if sym_m else None
            if mapped_op is not None:
                resolved_in: list[Any] = []
                expr_operands: list[tuple[str, Any]] = []
                for op_ssa in rd.operands:
                    spec = resolve_elem_operand(op_ssa, resolved_in)
                    if spec is not None:
                        expr_operands.append(spec)
                out_p = _parse_tensor_type(rd.type_str)
                if out_p is not None and resolved_in:
                    out_shape, dt, bits, _ = out_p
                    en = add_node(
                        "elem", f"{mapped_op.split('.')[-1]}_{lhs.lstrip('%')}",
                        shape=out_shape, dtype=dt, elem_bits=bits,
                        free_axes=tuple(range(len(out_shape))),
                        attrs={"op": mapped_op, "original_op": rd.op, "ssa": lhs, "expr_operands": expr_operands},
                    )
                    for src in resolved_in:
                        add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                 view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                    ssa_to_node[lhs] = (en.id, out_shape, dt, bits)
                elif out_p is None:
                    raw_out = rd.type_str.split("->")[-1].strip()
                    if raw_out and "tensor<" not in raw_out:
                        dt, bits = _dtype_bits(raw_out)
                        if resolved_in:
                            en = add_node(
                                "elem", f"{mapped_op.split('.')[-1]}_{lhs.lstrip('%')}",
                                shape=(), dtype=dt, elem_bits=bits,
                                attrs={"op": mapped_op, "original_op": rd.op, "ssa": lhs, "expr_operands": expr_operands},
                            )
                            for src in resolved_in:
                                add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                         view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                            ssa_to_node[lhs] = (en.id, (), dt, bits)
                        else:
                            arg_exprs = [scalar_value_expr(op_ssa) for op_ssa in rd.operands]
                            if all(x is not None for x in arg_exprs):
                                expr = _scalar_op_expr(mapped_op, [str(x) for x in arg_exprs])
                                if expr is not None:
                                    scalar_exprs[lhs] = expr
            continue

        # --- Data elementwise ops (arith.* / math.* / tt.clampf) ---
        if rd.op.startswith(("arith.", "math.")) or rd.op == "tt.clampf":
            out_p = _parse_tensor_type(rd.type_str)
            resolved_in: list[Any] = []
            expr_operands: list[tuple[str, Any]] = []
            for op_ssa in rd.operands:
                spec = resolve_elem_operand(op_ssa, resolved_in)
                if spec is not None:
                    expr_operands.append(spec)
            # Filter out constant-only inputs unless paired with live dataflow ops
            if out_p and resolved_in:
                out_shape, dt, bits, _ = out_p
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
            elif out_p is None:
                raw_out = rd.type_str.strip()
                if raw_out and "tensor<" not in raw_out and "!tt." not in raw_out:
                    if "->" in raw_out:
                        raw_dt = raw_out.split("->")[-1].strip()
                    elif " to " in raw_out:
                        raw_dt = raw_out.split(" to ")[-1].strip()
                    else:
                        raw_dt = raw_out.split()[0].split(",")[0]
                    dt, bits = _dtype_bits(raw_dt)
                    if resolved_in:
                        en = add_node(
                            "elem", f"{rd.op.split('.')[-1]}_{lhs.lstrip('%')}",
                            shape=(), dtype=dt, elem_bits=bits,
                            attrs={"op": rd.op, "ssa": lhs, "expr_operands": expr_operands},
                        )
                        for src in resolved_in:
                            add_edge(src[0], en.id, "in", shape=src[1], dtype=src[2], elem_bits=src[3],
                                     view_matrix=src[4], view_perm=src[5], buffer_name=src[6])
                        ssa_to_node[lhs] = (en.id, (), dt, bits)
                    else:
                        arg_exprs = []
                        ok = True
                        for op_ssa in rd.operands:
                            e = scalar_value_expr(op_ssa)
                            if e is None:
                                ok = False
                                break
                            arg_exprs.append(e)
                        if ok:
                            expr = _scalar_op_expr(rd.op, arg_exprs)
                            if expr is not None:
                                scalar_exprs[lhs] = expr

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
            "skipped_conditional_blocks": list(skipped_conditional_blocks),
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
    ptx_raw = asm.get("ptx", "")
    ptx_text = ptx_raw.decode("utf-8", errors="ignore") if isinstance(ptx_raw, bytes) else str(ptx_raw)
    meta = getattr(compiled, "metadata", None)
    regs = int(getattr(compiled, "n_regs", 0) or 0)
    spills = int(getattr(compiled, "n_spills", 0) or 0)
    smem = int(getattr(meta, "shared", 0) or 0)
    num_warps = int(getattr(meta, "num_warps", 4) or 4)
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
