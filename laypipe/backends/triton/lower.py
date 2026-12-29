"""LayPipe General Graph-Driven Triton/Gluon Lowering Engine (`laypipe/backends/triton/lower.py`).

Layer 2 of `laypipe/backends/triton/`:
Deterministically lowers ANY verified `(Graph, LayoutPlan, PipelinePlan)` extracted from a user's
`@triton.jit` TTIR into a `@gluon.jit` kernel (`gluon_to_ttgir -> make_llir -> make_ptx -> make_cubin`),
100% bypassing Triton's native `make_ttgir` layout & software-pipelining passes with ZERO upstream C++ edits.

Modular architecture:
- `repack.py`: Pure GF(2) runtime repackers, `SharedLinearLayout` bases & zero-SHFL axis permutation codegen.
- `lower.py` (this module): Graph/Layout/Rewrite analysis + shared compute-body / prologue / epilogue emitters.
- `pipeline_lower.py`: 1-Group, 2-Role WS, and 2/3-Role Producer Data-Prep Offload schedule emitters.
- `driver.py`: 3-function compiler adapter (`extract_graph`, `lower_and_compile`, `tune_triton_kernel`).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from laypipe.backends.triton.pipeline_lower import (
    emit_1group_kernel,
    emit_ampere_1group_kernel,
    emit_cdna2_1group_kernel,
    emit_ws_2consumer_kernel,
    emit_ws_consumer_kernel,
    emit_ws_prep_offload_kernel,
)
from laypipe.backends.triton.repack import (
    build_f2_axis_perm_gluon_expr,
    build_f2_shared_linear_bases,
    make_f2_2d_repacker,
    make_f2_axis_repacker,
    make_transpose_repacker,
)
from laypipe.core.ir import (
    ArchSpec,
    Edge,
    Graph,
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    Node,
    PipelinePlan,
)


class GluonLoweringUnsupported(ValueError):
    """Raised when a candidate `(LayoutPlan, PipelinePlan)` cannot legally lower to Hopper Gluon TMA/WGMMA."""


def _build_f2_axis_perm_gluon_expr(
    val_expr: str,
    shape_2d: tuple[int, int],
    P_rows: tuple[int, ...],
    c_off: int = 0,
    axis: int = 1,
) -> str:
    return build_f2_axis_perm_gluon_expr(
        val_expr, shape_2d, P_rows, c_off, axis=axis, error_cls=GluonLoweringUnsupported
    )


@dataclass(frozen=True)
class GluonDescSpec:
    """Host-side descriptor / pointer specification matching the lowered `@gluon.jit` SMEM layout."""

    param_name: str
    block_shape: tuple[int, ...]
    swizzle_bytes: int
    elem_bits: int
    transposed_layout: bool = False
    transpose_hbm: bool = False
    use_gf2_128b: bool = False
    is_pointer: bool = False
    has_mask: bool = False


@dataclass(frozen=True)
class GluonLoweringResult:
    """Complete deterministic output of lowering `(Graph, LayoutPlan, PipelinePlan)` to `@gluon.jit`."""

    source: str
    source_sha256: str
    func_name: str
    runtime_params: tuple[str, ...]
    desc_specs: dict[str, GluonDescSpec]
    repack_fns: dict[str, Callable[[Any], Any]]
    num_warps: int
    metadata: dict[str, Any] = field(default_factory=dict)
    pointer_params: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 1. Dtype, Swizzle, Layout & Expression Helpers
# ---------------------------------------------------------------------------

_GL_DTYPE_MAP: dict[str, str] = {
    "float16": "gl.float16",
    "fp16": "gl.float16",
    "f16": "gl.float16",
    "bfloat16": "gl.bfloat16",
    "bf16": "gl.bfloat16",
    "float32": "gl.float32",
    "fp32": "gl.float32",
    "f32": "gl.float32",
    "float8_e4m3fn": "gl.float8e4nv",
    "float8_e4m3": "gl.float8e4nv",
    "fp8_e4m3": "gl.float8e4nv",
    "f8E4M3FN": "gl.float8e4nv",
    "float8_e5m2": "gl.float8e5",
    "fp8_e5m2": "gl.float8e5",
    "f8E5M2": "gl.float8e5",
    "int8": "gl.int8",
    "i8": "gl.int8",
    "uint8": "gl.uint8",
    "u8": "gl.uint8",
    "ui8": "gl.uint8",
    "int16": "gl.int16",
    "i16": "gl.int16",
    "uint16": "gl.uint16",
    "u16": "gl.uint16",
    "int4": "gl.uint8",
    "i4": "gl.uint8",
    "uint4": "gl.uint8",
    "float4": "gl.uint8",
    "int2": "gl.uint8",
    "i2": "gl.uint8",
    "uint2": "gl.uint8",
    "int1": "gl.uint8",
    "uint1": "gl.uint8",
    "int32": "gl.int32",
    "i32": "gl.int32",
}


def _gl_dtype(dtype: str) -> str:
    if dtype in _GL_DTYPE_MAP:
        return _GL_DTYPE_MAP[dtype]
    raise GluonLoweringUnsupported(f"Unsupported dtype for Gluon lowering: {dtype!r}")


def _pick_swizzle_bytes(
    swizzle: tuple[int, int, int] | None,
    shape: tuple[int, ...],
    elem_bits: int,
    *,
    is_wgmma_or_tma: bool = True,
) -> int:
    """Translate LayPipe `(B, M, S)` swizzle to exact legal Hopper `NVMMASharedLayout` swizzle_byte_width."""
    inner = shape[-1] if shape else 1
    row_bytes = inner * max(1, elem_bits // 8)
    max_legal = 0
    for cand in (128, 64, 32):
        if row_bytes >= cand and row_bytes % cand == 0:
            max_legal = cand
            break
    if swizzle is None:
        return max_legal if is_wgmma_or_tma else 0
    b_bits = int(swizzle[0])
    want = {3: 128, 2: 64, 1: 32}.get(min(b_bits, 3), max_legal if is_wgmma_or_tma else 0)
    if is_wgmma_or_tma and want > 0:
        want = max(want, max_legal)
    return min(want, max_legal)


def _mma_warps_and_instr(
    m_dim: int,
    n_dim: int,
    operand_bits: int,
    num_warps: int,
) -> tuple[list[int], list[int], int]:
    """Compute legal Hopper `NVMMADistributedLayout(warps_per_cta, instr_shape)` and `k_width`."""
    eff_bits = max(8, int(operand_bits))
    k_instr = max(8, 256 // eff_bits)
    k_width = max(1, 32 // eff_bits)
    if num_warps >= 8 and m_dim >= 128:
        wpc = [8, 1]
    elif num_warps >= 8 and m_dim == 64 and n_dim >= 16:
        wpc = [4, 2]
    else:
        wpc = [4, 1]
    n_instr = min(256, max(8, n_dim // wpc[1]))
    return wpc, [16, n_instr, k_instr], k_width


def _blocked_layout_expr(shape: tuple[int, int], elem_bits: int, num_warps: int = 4) -> str:
    """Compute a guaranteed-legal coalesced `gl.BlockedLayout` expression for a 2D `(H, W)` tile."""
    h, w = int(shape[0]), int(shape[1])
    max_vec = max(1, 128 // max(8, elem_bits))
    vec = 1
    while vec * 2 <= max_vec and (8 * vec * 2) <= w:
        vec *= 2
    tpw_y = min(8, max(1, w // vec))
    tpw_x = max(1, 32 // tpw_y)
    wx = min(num_warps, max(1, h // tpw_x))
    wy = max(1, num_warps // wx)
    return (
        f"gl.BlockedLayout(size_per_thread=[1, {vec}], "
        f"threads_per_warp=[{tpw_x}, {tpw_y}], "
        f"warps_per_cta=[{wx}, {wy}], order=[1, 0])"
    )


def _bilateral_transpose_blocked_expr(
    src_shape: tuple[int, int],
    elem_bits: int,
    num_warps: int = 4,
    microtile: tuple[int, int] = (),
) -> str:
    """Compute F0 bilateral-vectorized 2D micro-tile `gl.BlockedLayout` for zero-scalar SMEM transpose.

    Reads `src_smem(H, W)` along contiguous axis 1 (`s1` = 32-bit -> `ldmatrix.x4`) while holding
    `s0` rows along axis 0 (`s0` = 128-bit -> `st.shared.v4` after `gl.permute`, spanning 16-token
    `paired_k` inside `V_reg` for 0 `shfl.sync`, 0 `ld.shared.b8`, 0 `st.shared.b8`).
    """
    h, w = int(src_shape[0]), int(src_shape[1])
    eb = max(8, int(elem_bits))
    want_s0 = int(microtile[0]) if len(microtile) >= 2 and microtile[0] > 0 else max(1, 128 // eb)
    want_s1 = int(microtile[1]) if len(microtile) >= 2 and microtile[1] > 0 else max(1, 32 // eb)
    s0 = 1
    while s0 * 2 <= want_s0 and (h % (s0 * 2) == 0):
        s0 *= 2
    s1 = 1
    while s1 * 2 <= want_s1 and (w % (s1 * 2) == 0):
        s1 *= 2
    tot_threads = 32 * max(1, int(num_warps))
    while s0 > 1 and (s0 * s1 * tot_threads > h * w):
        s0 //= 2
    while s1 > 1 and (s0 * s1 * tot_threads > h * w):
        s1 //= 2
    rem_h = h // s0
    rem_w = w // s1
    best: tuple[int, int, int, int] | None = None
    best_key: tuple[int, int] = (10**9, 10**9)
    t1 = 1
    while t1 <= 32:
        t0 = 32 // t1
        if rem_h % t0 == 0 and rem_w % t1 == 0:
            w0 = 1
            while w0 <= num_warps:
                if num_warps % w0 == 0:
                    w1 = num_warps // w0
                    if (rem_h // t0) % w0 == 0 and (rem_w // t1) % w1 == 0:
                        key = (abs(t1 - 8), abs(w0 - w1))
                        if key < best_key:
                            best_key = key
                            best = (t0, t1, w0, w1)
                w0 *= 2
        t1 *= 2
    if best is None:
        return _blocked_layout_expr(src_shape, elem_bits, num_warps)
    t0, t1, w0, w1 = best
    return (
        f"gl.BlockedLayout(size_per_thread=[{s0}, {s1}], "
        f"threads_per_warp=[{t0}, {t1}], "
        f"warps_per_cta=[{w0}, {w1}], order=[1, 0])"
    )


def _ampere_blocked_layout_expr(shape: tuple[int, int], elem_bits: int, num_warps: int = 4) -> str:
    """Compute a 128-bit coalesced `gl.BlockedLayout` for Ampere `cp.async` & `gl.store` (handles 8b/16b/32b)."""
    h, w = int(shape[0]), int(shape[1])
    vec = min(max(1, 128 // max(8, elem_bits)), w)
    while vec > 1 and (w % vec != 0):
        vec //= 2
    tpw_y = min(32, max(1, w // vec))
    while tpw_y > 1 and (32 % tpw_y != 0):
        tpw_y //= 2
    tpw_x = max(1, 32 // tpw_y)
    wx = min(num_warps, max(1, h // tpw_x))
    while wx > 1 and (num_warps % wx != 0):
        wx -= 1
    wy = max(1, num_warps // wx)
    return (
        f"gl.BlockedLayout(size_per_thread=[1, {vec}], "
        f"threads_per_warp=[{tpw_x}, {tpw_y}], "
        f"warps_per_cta=[{wx}, {wy}], order=[1, 0])"
    )


def _ampere_swizzled_shared_expr(
    swizzle: tuple[int, int, int] | None,
    shape: tuple[int, int],
    elem_bits: int,
    *,
    use_gf2_128b: bool = False,
    is_8bit_mma_b_nmajor: bool = False,
) -> str:
    """Translate LayPipe `(B, M, S)` swizzle to exact Ampere `gl.SwizzledSharedLayout`."""
    if use_gf2_128b:
        return "gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])"
    h, w = int(shape[0]), int(shape[1])
    eb = max(8, int(elem_bits))
    if is_8bit_mma_b_nmajor and eb == 8:
        # Ampere `mma.sync.m16n8k32.s8` N-major B (`V:(S,D)`): Triton's vectorized `ld.shared.v4 + prmt.b32`
        # S2R path requires 8B swizzle chunks across 16 phases (vs `vec=16`, which falls back to 512x `ld.shared.b8`).
        vec = min(8, w)
        per_phase = max(1, 128 // max(16, w))
        max_phase = max(1, min(16 // per_phase, max(1, h // per_phase)))
        return f"gl.SwizzledSharedLayout(vec={vec}, per_phase={per_phase}, max_phase={max_phase}, order=[1, 0])"
    vec = min(max(1, 128 // eb), w)
    row_bytes = w * max(1, eb // 8)
    per_phase = max(1, 128 // max(16, row_bytes))
    max_legal_phase = max(1, min(8 // per_phase, max(1, h // per_phase)))
    # On Ampere SM80, `SwizzledSharedLayout` needs the full 128B swizzle span (`max_phase = 8 // per_phase`,
    # matching Triton's `getDefaultSwizzle`) to avoid 2-way SMEM bank conflicts on 8-bit `ldmatrix.m8n8.x4`
    # when a Hopper/CuTe `B=2` swizzle tuple is passed for 128B rows (e.g., `128 x int8` Q/K tiles).
    max_phase = max_legal_phase
    return f"gl.SwizzledSharedLayout(vec={vec}, per_phase={per_phase}, max_phase={max_phase}, order=[1, 0])"


def _cdna_blocked_layout_expr(shape: tuple[int, int], elem_bits: int, num_warps: int = 4) -> str:
    """Compute a 128-bit coalesced wave64 `gl.BlockedLayout` for AMD CDNA2 (`tpw_x * tpw_y == 64`)."""
    h, w = int(shape[0]), int(shape[1])
    vec = min(max(1, 128 // max(8, elem_bits)), w)
    while vec > 1 and (w % vec != 0):
        vec //= 2
    tpw_y = min(64, max(1, w // vec))
    while tpw_y > 1 and (64 % tpw_y != 0):
        tpw_y //= 2
    tpw_x = max(1, 64 // tpw_y)
    wx = min(num_warps, max(1, h // tpw_x))
    while wx > 1 and (num_warps % wx != 0):
        wx -= 1
    wy = max(1, num_warps // wx)
    return (
        f"gl.BlockedLayout(size_per_thread=[1, {vec}], "
        f"threads_per_warp=[{tpw_x}, {tpw_y}], "
        f"warps_per_cta=[{wx}, {wy}], order=[1, 0])"
    )


def _cdna_bilateral_transpose_blocked_expr(
    src_shape: tuple[int, int],
    elem_bits: int,
    num_warps: int = 4,
    microtile: tuple[int, int] = (),
) -> str:
    """Compute wave64 bilateral 2D micro-tile `gl.BlockedLayout` for LDS transpose on CDNA2."""
    h, w = int(src_shape[0]), int(src_shape[1])
    eb = max(8, int(elem_bits))
    vec_max = max(1, 128 // eb)
    if len(microtile) == 2 and microtile[0] >= 1 and microtile[1] >= 1:
        s0, s1 = int(microtile[0]), int(microtile[1])
    else:
        s0 = min(vec_max, h)
        s1 = min(vec_max, w)
        while s0 * s1 * 64 * num_warps > h * w and (s0 > 1 or s1 > 1):
            if s0 >= s1 and s0 > 1:
                s0 //= 2
            elif s1 > 1:
                s1 //= 2
            else:
                break
    best: tuple[int, int, int, int, int] | None = None
    best_score = -1
    for t0 in (1, 2, 4, 8, 16, 32, 64):
        t1 = 64 // t0
        if s0 * t0 > h or s1 * t1 > w:
            continue
        for w0 in range(1, num_warps + 1):
            if num_warps % w0 != 0:
                continue
            w1 = num_warps // w0
            if s0 * t0 * w0 <= h and s1 * t1 * w1 <= w:
                score = min(s0, s1) * 100 + s0 * s1 * 10 - abs(w0 - w1)
                if score > best_score:
                    best_score = score
                    best = (t0, t1, w0, w1, s0 * s1)
    if best is None:
        return _cdna_blocked_layout_expr(src_shape, elem_bits, num_warps)
    t0, t1, w0, w1, _ = best
    return (
        f"gl.BlockedLayout(size_per_thread=[{s0}, {s1}], "
        f"threads_per_warp=[{t0}, {t1}], "
        f"warps_per_cta=[{w0}, {w1}], order=[1, 0])"
    )


def _cdna_swizzled_shared_expr(
    swizzle: tuple[int, int, int] | None,
    shape: tuple[int, int],
    elem_bits: int,
    *,
    use_gf2_128b: bool = False,
) -> str:
    """Translate LayPipe swizzle to bank-conflict-free AMD CDNA2 32-bank LDS `gl.SwizzledSharedLayout`."""
    if use_gf2_128b:
        return "gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])"
    h, w = int(shape[0]), int(shape[1])
    eb = max(8, int(elem_bits))
    vec = min(max(1, 128 // eb), w)
    while vec > 1 and (w % vec != 0):
        vec //= 2
    row_bytes = w * max(1, eb // 8)
    per_phase = max(1, 128 // max(16, row_bytes))
    max_phase = max(1, min(16 // per_phase, max(1, w // max(1, vec)), max(1, h // per_phase)))
    return f"gl.SwizzledSharedLayout(vec={vec}, per_phase={per_phase}, max_phase={max_phase}, order=[1, 0])"


def _extract_runtime_params(graph: Graph) -> tuple[tuple[str, ...], set[str]]:
    """Extract clean `@gluon.jit` runtime parameter names from TTIR `param_order`, stripping Triton's
    auto-generated TMA descriptor shadow shape/stride params (`<desc>_0`, `<desc>_1`, ...)."""
    raw_order: list[tuple[str, str]] = list(graph.attrs.get("param_order", ()))
    if not raw_order:
        names: list[str] = []
        descs: set[str] = set()
        for n in graph.nodes.values():
            if n.kind in ("load", "store") and n.hbm_boundary is not None:
                tn = n.hbm_boundary.tensor_name
                if tn not in names:
                    names.append(tn)
                if n.attrs.get("is_descriptor"):
                    descs.add(tn)
        return tuple(names), descs

    out: list[str] = []
    descs: set[str] = set()
    i, n_p = 0, len(raw_order)
    while i < n_p:
        pname, ptype = raw_order[i]
        if "!tt.tensordesc" in ptype:
            out.append(pname)
            descs.add(pname)
            i += 1
            shadow_prefix = f"{pname}_"
            while i < n_p:
                sp_name, sp_type = raw_order[i]
                if sp_name.startswith(shadow_prefix) and sp_name[len(shadow_prefix):].isdigit() and sp_type in ("i32", "i64"):
                    i += 1
                else:
                    break
        else:
            out.append(pname)
            i += 1
    return tuple(out), descs


def _subst_ivar(expr: str, ivar: str, repl: str) -> str:
    return re.sub(rf"\b{re.escape(ivar)}\b", repl, expr) if ivar else expr


def _format_const(val: Any) -> str:
    if isinstance(val, bool):
        return "1.0" if val else "0.0"
    if isinstance(val, (int, float)):
        fv = float(val)
        if math.isinf(fv):
            return 'float("-inf")' if fv < 0 else 'float("inf")'
        if math.isnan(fv):
            return 'float("nan")'
        return repr(fv)
    return str(val)


def _emit_scalar_elem_op(op_name: str, args: list[str]) -> str:
    if op_name in ("arith.mulf", "arith.muli") and len(args) >= 2:
        return f"({args[0]} * {args[1]})"
    if op_name in ("arith.addf", "arith.addi") and len(args) >= 2:
        return f"({args[0]} + {args[1]})"
    if op_name in ("arith.subf", "arith.subi") and len(args) >= 2:
        if op_name == "arith.subf" and args[0] == "0.0":
            return f"(-{args[1]})"
        return f"({args[0]} - {args[1]})"
    if op_name == "arith.divf" and len(args) >= 2:
        return f"({args[0]} / {args[1]})"
    if op_name == "arith.negf" and len(args) >= 1:
        return f"(-{args[0]})"
    if op_name in ("arith.maximumf", "arith.maxnumf") and len(args) >= 2:
        return f"gl.maximum({args[0]}, {args[1]})"
    if op_name in ("arith.minimumf", "arith.minnumf") and len(args) >= 2:
        return f"gl.minimum({args[0]}, {args[1]})"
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
    raise GluonLoweringUnsupported(f"Unsupported elementwise op in Gluon lowering: {op_name!r} (args={args})")


def _emit_elem_node_lines(node: Node, in_vars: list[str], out_var: str, indent: str) -> list[str]:
    """Emit Python lines computing a single or fused `elem` node."""
    fused = node.attrs.get("fused_ops")
    if fused:
        lines: list[str] = []
        tmp_vars: list[str] = []
        for idx, step in enumerate(fused):
            tvar = out_var if idx == len(fused) - 1 else f"{out_var}_t{idx}"
            args_str = [
                _format_const(val_tok) if kind_tok == "const"
                else tmp_vars[int(val_tok)] if kind_tok == "tmp"
                else in_vars[int(val_tok)]
                for kind_tok, val_tok in step["args"]
            ]
            lines.append(f"{indent}{tvar} = {_emit_scalar_elem_op(step['op'], args_str)}")
            tmp_vars.append(tvar)
        return lines

    op_name = str(node.attrs.get("op", "arith.mulf"))
    raw_ops = node.attrs.get("expr_operands")
    args_str = (
        [_format_const(v) if k == "const" else in_vars[int(v)] for k, v in raw_ops]
        if raw_ops is not None
        else list(in_vars)
    )
    return [f"{indent}{out_var} = {_emit_scalar_elem_op(op_name, args_str)}"]


def _subbyte_byte_projection(
    P_tile: Any,
    logical_shape: tuple[int, int],
    sub_bits: int,
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...], list[list[int]]]:
    """General GF(2) byte-level projection for ANY sub-byte precision (`b = 4, 2, 1`; `sub_bits = log2(8 // b)`).

    Extracts the `sub_bits` intra-byte basis vectors `P_tile.col(0..sub_bits-1)` as `(axis, bit_idx)` pairs,
    compresses the remaining logical bits into a 2D byte tensor `byte_shape = (H_b, W_b)` (`H_b * W_b == H*W // 2**sub_bits`),
    and returns `(byte_shape, intra_axes, offset_bases)` for `gl.SharedLinearLayout`.
    """
    h, w = int(logical_shape[0]), int(logical_shape[1])
    bh = (h - 1).bit_length() if h > 1 else 0
    bw = (w - 1).bit_length() if w > 1 else 0
    total = bh + bw
    intra_axes_list: list[tuple[int, int]] = []
    for j in range(sub_bits):
        v = P_tile.col(j)
        if v == 0 or (v & (v - 1)) != 0:
            raise GluonLoweringUnsupported(f"Non-basis intra-byte GF(2) column col({j})={v}")
        b_idx = v.bit_length() - 1
        intra_axes_list.append((1, b_idx) if b_idx < bw else (0, b_idx - bw))
    intra_axes = tuple(intra_axes_list)
    intra_set = set(intra_axes)
    rem_row_bits = [r for r in range(bh) if (0, r) not in intra_set]
    rem_col_bits = [c for c in range(bw) if (1, c) not in intra_set]
    byte_shape = (1 << len(rem_row_bits), 1 << len(rem_col_bits))

    def _compress(vec: int) -> list[int]:
        r_out, c_out = 0, 0
        for i, rb in enumerate(rem_row_bits):
            if (vec >> (bw + rb)) & 1:
                r_out |= 1 << i
        for i, cb in enumerate(rem_col_bits):
            if (vec >> cb) & 1:
                c_out |= 1 << i
        return [r_out, c_out]

    bases = [_compress(P_tile.col(c)) for c in range(sub_bits, total)]
    return byte_shape, intra_axes, bases


def _dll_expr_from_L_subbyte(
    L: Any,
    logical_shape: tuple[int, int],
    intra_axes: tuple[tuple[int, int], ...],
) -> str:
    """Project a GF(2) 2D logical layout `L` over `(H, W)` into an exact compressed byte-level
    `gl.DistributedLinearLayout` over `(H_b, W_b)` `uint8` (zero `shfl.sync`, 128-bit `lds` for W4 / W2 / W1!).
    """
    h, w = int(logical_shape[0]), int(logical_shape[1])
    bh = (h - 1).bit_length() if h > 1 else 0
    bw = (w - 1).bit_length() if w > 1 else 0
    intra_set = set(intra_axes)
    intra_masks = {(1 << b) if ax == 1 else (1 << (bw + b)) for ax, b in intra_axes}
    rem_row_bits = [r for r in range(bh) if (0, r) not in intra_set]
    rem_col_bits = [c for c in range(bw) if (1, c) not in intra_set]
    hb, wb_dim = 1 << len(rem_row_bits), 1 << len(rem_col_bits)

    def _col(c: int) -> int:
        v = 0
        for r, row in enumerate(L.M.rows):
            if (row >> c) & 1:
                v |= (1 << r)
        return v

    def _compress(vec: int) -> list[int]:
        r_out, c_out = 0, 0
        for i, rb in enumerate(rem_row_bits):
            if (vec >> (bw + rb)) & 1:
                r_out |= 1 << i
        for i, cb in enumerate(rem_col_bits):
            if (vec >> cb) & 1:
                c_out |= 1 << i
        return [r_out, c_out]

    n_slot, n_reg, n_lane, n_warp = L.dims[:4]
    n_loc = n_slot + n_reg
    local_cols = [_col(c) for c in range(n_loc)]
    lane_cols = [_col(c) for c in range(n_loc, n_loc + n_lane)]
    warp_cols = [_col(c) for c in range(n_loc + n_lane, n_loc + n_lane + n_warp)]
    byte_reg_cols = [v for v in local_cols if v not in intra_masks]
    rb = [_compress(v) for v in byte_reg_cols]
    lb = [_compress(v) for v in lane_cols]
    wb = [_compress(v) for v in warp_cols]
    return (
        f"gl.DistributedLinearLayout(reg_bases={rb}, lane_bases={lb}, "
        f"warp_bases={wb}, block_bases=[], shape=[{hb}, {wb_dim}])"
    )


def _emit_subbyte_unpack_lines(
    p_var: str,
    out_var: str,
    unpack_info: dict[str, Any],
    logical_shape: tuple[int, int],
    dst_dtype: str,
    dst_lv: str,
    indent: str,
    *,
    post_transpose: bool = False,
    intra_axes: tuple[tuple[int, int], ...] = (),
) -> list[str]:
    """Generic parameterized sub-byte unpack (`pack_factor = 8 // elem_bits`, supports W4 / W2 / W1).

    Extracts `pack_factor` bit-slices from `uint8`, casts/de-biases to `dst_dtype`, inserts each
    intra-byte logical bit `(ax, bit_idx)` via exact `gl.join` + `gl.permute` + `reshape`, optionally
    permutes `(1, 0)` when `post_transpose=True` (non-prepacked transposed weight), and converts to `dst_lv`.
    """
    import bisect

    b = int(unpack_info.get("elem_bits", 4))
    pf = int(unpack_info.get("pack_factor", 8 // max(1, b)))
    sub_bits = (pf - 1).bit_length()
    signed = bool(unpack_info.get("signed", False))
    zp = float(unpack_info.get("zero_point", 0.0))
    mask = (1 << b) - 1
    dst_gl = _gl_dtype(dst_dtype)
    h_tot, w_tot = int(logical_shape[0]), int(logical_shape[1])
    bh = (h_tot - 1).bit_length() if h_tot > 1 else 0
    bw = (w_tot - 1).bit_length() if w_tot > 1 else 0
    eff_intra = intra_axes if len(intra_axes) == sub_bits else tuple((1, j) for j in range(sub_bits))
    intra_set = set(eff_intra)
    cur_r = [r for r in range(bh) if (0, r) not in intra_set]
    cur_c = [c for c in range(bw) if (1, c) not in intra_set]
    cur_h, cur_w = 1 << len(cur_r), 1 << len(cur_c)

    lines: list[str] = []
    parts: list[str] = []
    for lane in range(pf):
        sh = lane * b
        pv = f"{out_var}_p{lane}"
        raw = f"({p_var} & {mask})" if sh == 0 else f"(({p_var} >> {sh}) & {mask})"
        if signed:
            sign_bit = 1 << (b - 1)
            full_rng = 1 << b
            lines.append(f"{indent}{pv}_r = {raw}")
            lines.append(f"{indent}{pv} = gl.where({pv}_r >= {sign_bit}, {pv}_r.to({dst_gl}) - {float(full_rng)!r}, {pv}_r.to({dst_gl}))")
            if zp != 0.0:
                lines.append(f"{indent}{pv} = ({pv} - {_format_const(zp)})")
        elif zp != 0.0:
            lines.append(f"{indent}{pv} = ({raw}.to({dst_gl}) - {_format_const(zp)})")
        else:
            lines.append(f"{indent}{pv} = {raw}.to({dst_gl})")
        parts.append(pv)

    for st_j, (ax, b_idx) in enumerate(eff_intra):
        nxt_parts: list[str] = []
        if ax == 1:
            pos = bisect.bisect_left(cur_c, b_idx)
            low_sz = 1 << pos
            high_sz = cur_w // low_sz
            new_h, new_w = cur_h, cur_w * 2
            for p_i, (lo_v, hi_v) in enumerate(zip(parts[0::2], parts[1::2])):
                jv = f"{out_var}_s{st_j}_{p_i}"
                if low_sz == 1:
                    lines.append(f"{indent}{jv} = gl.join({lo_v}, {hi_v}).reshape([{new_h}, {new_w}])")
                else:
                    lines.append(
                        f"{indent}{jv} = gl.join({lo_v}.reshape([{cur_h}, {high_sz}, {low_sz}]), "
                        f"{hi_v}.reshape([{cur_h}, {high_sz}, {low_sz}])).permute((0, 1, 3, 2)).reshape([{new_h}, {new_w}])"
                    )
                nxt_parts.append(jv)
            cur_c.insert(pos, b_idx)
            cur_h, cur_w = new_h, new_w
        else:
            pos = bisect.bisect_left(cur_r, b_idx)
            low_sz = 1 << pos
            high_sz = cur_h // low_sz
            new_h, new_w = cur_h * 2, cur_w
            for p_i, (lo_v, hi_v) in enumerate(zip(parts[0::2], parts[1::2])):
                jv = f"{out_var}_s{st_j}_{p_i}"
                lines.append(
                    f"{indent}{jv} = gl.join({lo_v}.reshape([{high_sz}, {low_sz}, {cur_w}]), "
                    f"{hi_v}.reshape([{high_sz}, {low_sz}, {cur_w}])).permute((0, 3, 1, 2)).reshape([{new_h}, {new_w}])"
                )
                nxt_parts.append(jv)
            cur_r.insert(pos, b_idx)
            cur_h, cur_w = new_h, new_w
        parts = nxt_parts

    final_j = parts[0]
    if post_transpose:
        lines.append(f"{indent}{out_var} = gl.convert_layout(gl.permute({final_j}, (1, 0)), {dst_lv})")
    else:
        lines.append(f"{indent}{out_var} = gl.convert_layout({final_j}, {dst_lv})")
    return lines


def _bind_1d_load_slice_layout(
    lid: int,
    ln: Node,
    graph: Graph,
    node_reg_layout: dict[int, str],
    node_transposed: dict[int, bool],
    wgmmas: dict[int, _WgmmaInfo],
    lreg: _LayoutRegistry,
) -> None:
    """Bind a 1D (non-scalar) pointer Load and its 1D pre-broadcast elem/cast chain to an exact `SliceLayout`."""
    if len(ln.shape) == 0:
        return
    # BFS forward through 1D elem/cast ops to find downstream broadcast consumer
    bcast_n: Node | None = None
    chain_1d: list[int] = [lid]
    q = [lid]
    seen: set[int] = {lid}
    while q and bcast_n is None:
        u = q.pop(0)
        for oe in graph.out_edges(u):
            dn = graph.nodes[oe.dst_op]
            if dn.kind == "broadcast":
                bcast_n = dn
                break
            is_1d_like = (len(dn.shape) == 1) or (lreg.warp_size == 64 and dn.kind == "cast" and len(dn.shape) == 2 and 1 in dn.shape)
            if dn.id not in seen and dn.kind in ("elem", "cast") and is_1d_like:
                seen.add(dn.id)
                chain_1d.append(dn.id)
                q.append(dn.id)
    if bcast_n is None:
        raise GluonLoweringUnsupported(f"1D load '{ln.name}' without broadcast consumer unsupported")
    parent_lv = node_reg_layout.get(bcast_n.id) or next(
        (node_reg_layout[boe.dst_op] for boe in graph.out_edges(bcast_n.id) if boe.dst_op in node_reg_layout),
        next(iter(wgmmas.values())).dot_a_layout_var,
    )
    orig_ax = int(bcast_n.attrs["expanded_axis"]) if bcast_n.attrs.get("expanded_axis") is not None else 0
    eff_ax = (1 - orig_ax) if node_transposed.get(bcast_n.id, False) else orig_ax
    sl_var = lreg.get_slice(eff_ax, parent_lv)
    for cid in chain_1d:
        node_reg_layout[cid] = sl_var
    # Remember original broadcast axis (`1` => M-indexed row vector, `0` => N-indexed col vector)
    ln.attrs["_bcast_orig_ax"] = orig_ax


# ---------------------------------------------------------------------------
# 2. Internal Lowering IR & Modular Graph Analysis Stages
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Cdna2G2rBSpec:
    """AMD CDNA2 (`gfx90a`) zero-LDS coalesced G2R Direct `PrepackHBM` spec for MFMA operand B (8b/16b & 4b sub-byte)."""

    bk: int
    bn: int
    n_atom: int
    k_atom: int
    k_groups: int
    k_tiles: int
    n_tiles: int
    rows: int
    vec_elems: int
    rows_per_n: int
    k_coord: str
    n_coord: str
    pre_transpose: bool
    dot_b_layout_var: str
    dll_var: str
    subbyte_pf: int = 1
    zero_point: float = 0.0


def make_cdna2_mfma_b_g2r_repacker(
    bk: int,
    bn: int,
    *,
    n_atom: int = 16,
    k_atom: int = 16,
    pre_transpose: bool = False,
    subbyte_pf: int = 1,
    zero_point: float = 0.0,
) -> Callable[[Any], Any]:
    """Offline `PrepackHBM` repacker for CDNA2 wave64 MFMA (`16x16x16` or `32x32x8`) B-operand G2R Direct.

    Supports both full-byte (`8b`/`16b`, `subbyte_pf=1`) and 4-bit packed (`subbyte_pf=2`) static weights.
    Produces a contiguous 2D tensor `(K_pad // bk, (N_pad // n_atom) * 64 * vec_elems)` where each wave64
    lane's `vec_elems` elements sit contiguously for 100% coalesced `cdna3.buffer_load` with zero LDS.
    """
    k_groups = k_atom // 4
    k_tiles = bk // k_atom
    vec_elems = k_tiles * (4 // subbyte_pf)

    def _repack(tensor: Any) -> Any:
        import torch

        if subbyte_pf == 2:
            raw = tensor.contiguous()
            lead = raw.shape[:-2]
            d0, d1 = int(raw.shape[-2]), int(raw.shape[-1])
            lo = raw & 0x0F
            hi = (raw >> 4) & 0x0F
            nib = torch.stack((lo, hi), dim=-1).reshape(*lead, d0, d1 * 2)
            t = nib.transpose(-2, -1).contiguous() if pre_transpose else nib.contiguous()
            k_orig, n_orig = int(t.shape[-2]), int(t.shape[-1])
            k_pad = ((k_orig + bk - 1) // bk) * bk
            n_pad = ((n_orig + bn - 1) // bn) * bn
            if k_pad != k_orig or n_pad != n_orig:
                fill_v = int(round(zero_point)) & 0x0F
                padded = torch.full((*lead, k_pad, n_pad), fill_v, dtype=t.dtype, device=t.device)
                padded[..., :k_orig, :n_orig] = t
                t = padded
            w = t.view(*lead, k_pad // bk, k_tiles, k_groups, 2, 2, n_pad // n_atom, n_atom)
            packed = (w[..., 0, :, :] | (w[..., 1, :, :] << 4))
            n_lead = len(lead)
            perm = tuple(range(n_lead)) + (n_lead + 0, n_lead + 4, n_lead + 2, n_lead + 5, n_lead + 1, n_lead + 3)
            return packed.permute(*perm).contiguous().view(*lead, k_pad // bk, (n_pad // n_atom) * 64 * vec_elems)

        t = tensor.transpose(-2, -1).contiguous() if pre_transpose else tensor.contiguous()
        k_orig, n_orig = int(t.shape[-2]), int(t.shape[-1])
        k_pad = ((k_orig + bk - 1) // bk) * bk
        n_pad = ((n_orig + bn - 1) // bn) * bn
        if k_pad != k_orig or n_pad != n_orig:
            padded = torch.zeros((*t.shape[:-2], k_pad, n_pad), dtype=t.dtype, device=t.device)
            padded[..., :k_orig, :n_orig] = t
            t = padded
        lead = t.shape[:-2]
        w = t.view(*lead, k_pad // bk, k_tiles, k_groups, 4, n_pad // n_atom, n_atom)
        n_lead = len(lead)
        perm = tuple(range(n_lead)) + (n_lead + 0, n_lead + 4, n_lead + 2, n_lead + 5, n_lead + 1, n_lead + 3)
        w = w.permute(*perm).contiguous()
        return w.view(*lead, k_pad // bk, (n_pad // n_atom) * 64 * vec_elems)

    return _repack


@dataclass
class _LoadBufPlan:
    node_id: int
    param_name: str
    phys_shape: tuple[int, int]
    dtype: str
    elem_bits: int
    phys_coords: tuple[str, ...]
    hbm_transpose: bool
    use_gf2_128b: bool
    swizzle_bytes: int
    is_smem_wgmma_operand: bool
    early_release: bool
    depth: int
    tile_bytes: int
    is_raw_prep_buf: bool = False
    first_use_rank: int = 10**6
    is_prologue: bool = False
    is_pointer: bool = False
    batch_offset: str = "0"
    has_mask: bool = False
    smem_layout_expr: str = ""
    subbyte_pf: int = 1
    logical_elem_bits: int = 0
    logical_shape: tuple[int, int] = (0, 0)
    subbyte_byte_shape: tuple[int, int] = (0, 0)
    subbyte_intra_axes: tuple[tuple[int, int], ...] = ()
    subbyte_dll_var: str = ""
    subbyte_subk_dll_vars: dict[int, str] = field(default_factory=dict)
    target_mma_bits: int | None = None
    target_mma_role: str = "wgmma_a"
    target_mma_warps: tuple[int, int] = (4, 1)
    cdna2_g2r_b: _Cdna2G2rBSpec | None = None


@dataclass
class _WgmmaInfo:
    node_id: int
    is_dual: bool
    acc_edge: Edge | None
    acc_phi_id: int | None
    clear_accum: bool
    a_edge: Edge
    b_edge: Edge
    m_dim: int
    n_dim: int
    k_dim: int
    operand_bits: int
    acc_dtype: str
    a_is_smem: bool
    mma_layout_var: str
    dot_a_layout_var: str
    can_be_async: bool = True
    paired_k_rw: dict[str, Any] | None = None
    dot_b_layout_var: str = ""
    b_is_smem: bool = True
    use_ampere_mma: bool = False
    use_amd_mfma: bool = False
    warps_2d: tuple[int, int] = (4, 1)
    mfma_atom_mnk: tuple[int, int, int] = (16, 16, 16)

    @property
    def uses_reg_mma(self) -> bool:
        return self.use_ampere_mma or self.use_amd_mfma


@dataclass
class _PhiInfo:
    node_id: int
    var_name: str
    shape: tuple[int, ...]
    dtype: str
    init_val: float | None
    init_edge: Edge | None
    back_edge: Edge | None
    layout_var: str
    used_in_epilogue: bool


@dataclass
class _ScratchBridge:
    var_name: str
    shape: tuple[int, int]
    dtype: str
    swizzle_bytes: int
    paired_k: tuple[tuple[int, ...], int] | None = None
    microtile: tuple[int, int] = ()
    edge_id: int = -1


@dataclass
class _LowerContext:
    graph: Graph
    pipeline_plan: PipelinePlan
    num_warps: int
    runtime_params: tuple[str, ...]
    desc_params: set[str]
    loop_id: int | None
    loop_ivar: str
    loop_lb: str
    loop_ub: str
    loop_step: int
    dual_wgmmas: set[int]
    paired_k_by_op: dict[int, dict[str, Any]]
    node_transposed: dict[int, bool]
    wgmmas: dict[int, _WgmmaInfo]
    phis: dict[int, _PhiInfo]
    inloop_loads: dict[int, _LoadBufPlan]
    prologue_2d_loads: dict[int, _LoadBufPlan]
    prologue_1d_loads: dict[int, Node]
    inloop_1d_loads: dict[int, Node]
    node_reg_layout: dict[int, str]
    slice_cache: dict[tuple[int, str], str]
    scratch_bridges: dict[int, _ScratchBridge]
    prep_ops: set[int]
    prep_out_edges: list[Edge]
    prep_out_depths: dict[int, int]
    layout_defs: list[tuple[str, str]]
    gf2_layout_vars: dict[int, str]
    desc_specs: dict[str, GluonDescSpec]
    repack_fns: dict[str, Callable[[Any], Any]]
    reg_profile: tuple[int, int] | None = None
    arch: ArchSpec = H100_SPEC
    pointer_params: tuple[str, ...] = ()
    sub_k_wgmmas: dict[int, tuple[int, tuple[int, ...], str]] = field(default_factory=dict)
    producer_trans_bridges: dict[int, _ScratchBridge] = field(default_factory=dict)  # load_node_id -> bridge
    scaled_acc_fusions: dict[int, tuple[int, int, int]] = field(default_factory=dict)  # wgmma_id -> (add_id, phi_id, scale_id)
    ampere_cp_async_paired_k_loads: dict[int, tuple[tuple[int, ...], int]] = field(default_factory=dict)  # load_node_id -> (P_k_rows, c_k)
    ampere_hoisted_pro_a: dict[int, tuple[int, str, bool]] = field(default_factory=dict)  # load_node_id -> (wgmma_id, dot_a_layout_var, need_transpose)


class _LayoutRegistry:
    """Deduplicated registry of `@gluon.jit` `gl.constexpr` layout variable declarations."""

    def __init__(self, num_warps: int, warp_size: int = 32) -> None:
        self.num_warps = num_warps
        self.warp_size = warp_size
        self.defs: list[tuple[str, str]] = []
        self.mma_cache: dict[tuple[int, int, int], tuple[str, str]] = {}
        self.mma_v2_cache: dict[tuple[int, int, int, int, int], tuple[str, str, str]] = {}
        self.mfma_cache: dict[tuple[int, int, int, int, int, int, int], tuple[str, str, str]] = {}
        self.slice_cache: dict[tuple[int, str], str] = {}
        self.blocked_cache: dict[tuple[tuple[int, int], int, int], str] = {}

    def get_mma_pair(self, m_dim: int, n_dim: int, operand_bits: int) -> tuple[str, str]:
        key = (m_dim, n_dim, operand_bits)
        if key not in self.mma_cache:
            idx = len(self.mma_cache)
            mma_v, dot_v = f"_mma_l{idx}", f"_dot_a{idx}"
            wpc, instr_sh, k_width = _mma_warps_and_instr(m_dim, n_dim, operand_bits, self.num_warps)
            self.defs.append((mma_v, f"gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta={wpc}, instr_shape={instr_sh})"))
            self.defs.append((dot_v, f"gl.DotOperandLayout(operand_index=0, parent={mma_v}, k_width={k_width})"))
            self.mma_cache[key] = (mma_v, dot_v)
        return self.mma_cache[key]

    def get_mma_v2_triple(
        self, m_dim: int, n_dim: int, operand_bits: int, warps_per_cta: tuple[int, int]
    ) -> tuple[str, str, str]:
        """Ampere SM80 `mma.sync` (`version=[2, 0]`) triple: `(mma_acc, dot_a, dot_b)` with exact 2D warp grid."""
        mw, nw = int(warps_per_cta[0]), int(warps_per_cta[1])
        key = (m_dim, n_dim, operand_bits, mw, nw)
        if key not in self.mma_v2_cache:
            idx = len(self.mma_v2_cache)
            mma_v, dot_a_v, dot_b_v = f"_mma2_l{idx}", f"_dot_a{idx}", f"_dot_b{idx}"
            k_width = max(1, 32 // max(8, int(operand_bits)))
            self.defs.append(
                (mma_v, f"gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[{mw}, {nw}], instr_shape=[16, 8])")
            )
            self.defs.append((dot_a_v, f"gl.DotOperandLayout(operand_index=0, parent={mma_v}, k_width={k_width})"))
            self.defs.append((dot_b_v, f"gl.DotOperandLayout(operand_index=1, parent={mma_v}, k_width={k_width})"))
            self.mma_v2_cache[key] = (mma_v, dot_a_v, dot_b_v)
        return self.mma_v2_cache[key]

    def get_mfma_triple(
        self,
        m_dim: int,
        n_dim: int,
        operand_bits: int,
        warps_per_cta: tuple[int, int],
        version: int = 2,
        atom_mn: int = 16,
    ) -> tuple[str, str, str]:
        """AMD CDNA2 (`version=2`, `gfx90a`) MFMA triple: `(mfma_acc, dot_a, dot_b)` with wave64 2D warp grid."""
        mw, nw = int(warps_per_cta[0]), int(warps_per_cta[1])
        ob = max(8, int(operand_bits))
        eff_mn = 32 if (version == 2 and ob == 16 and atom_mn == 32) else 16
        key = (m_dim, n_dim, ob, mw, nw, version, eff_mn)
        if key not in self.mfma_cache:
            idx = len(self.mfma_cache)
            mma_v, dot_a_v, dot_b_v = f"_mfma_l{idx}", f"_dot_a{idx}", f"_dot_b{idx}"
            if ob == 32:
                k_instr, k_width = 4, 1
            elif ob == 8 and version >= 3:
                k_instr, k_width = 32, 8
            elif eff_mn == 32:
                # CDNA2 (version=2): FP16/BF16 32x32x8 (`k_width=4`, halves MFMA & ds_read count!)
                k_instr, k_width = 8, 4
            else:
                # CDNA2 (version=2): FP16/BF16 16x16x16 (`k_width=4`) and INT8 16x16x16 (`k_width=4`)
                k_instr, k_width = 16, 4
            self.defs.append(
                (
                    mma_v,
                    f"amd.AMDMFMALayout(version={version}, instr_shape=[{eff_mn}, {eff_mn}, {k_instr}], "
                    f"transposed=True, warps_per_cta=[{mw}, {nw}], element_bitwidth=32)",
                )
            )
            self.defs.append((dot_a_v, f"gl.DotOperandLayout(operand_index=0, parent={mma_v}, k_width={k_width})"))
            self.defs.append((dot_b_v, f"gl.DotOperandLayout(operand_index=1, parent={mma_v}, k_width={k_width})"))
            self.mfma_cache[key] = (mma_v, dot_a_v, dot_b_v)
        return self.mfma_cache[key]

    def get_slice(self, dim: int, parent_lv: str) -> str:
        key = (dim, parent_lv)
        if key not in self.slice_cache:
            svar = f"_sl_d{dim}_{len(self.slice_cache)}"
            self.defs.append((svar, f"gl.SliceLayout(dim={dim}, parent={parent_lv})"))
            self.slice_cache[key] = svar
        return self.slice_cache[key]

    def get_blocked(self, shape_2d: tuple[int, int], bits: int, warps: int | None = None) -> str:
        w = self.num_warps if warps is None else warps
        key = (shape_2d, bits, w)
        if key not in self.blocked_cache:
            bvar = f"_blk_l{len(self.blocked_cache)}"
            if self.warp_size == 64:
                self.defs.append((bvar, _cdna_blocked_layout_expr(shape_2d, bits, w)))
            else:
                self.defs.append((bvar, _blocked_layout_expr(shape_2d, bits, w)))
            self.blocked_cache[key] = bvar
        return self.blocked_cache[key]


def _propagate_transposed_orientation(
    graph: Graph,
    topo_nodes: list[Node],
    layout_plan: LayoutPlan,
    dual_wgmmas: set[int],
) -> dict[int, bool]:
    """Propagate `(1, 0)` transposed orientation forward and backward from `dual_wgmmas`."""
    node_transposed: dict[int, bool] = {nid: False for nid in graph.nodes}
    for wid in dual_wgmmas:
        node_transposed[wid] = True
        for ie in graph.in_edges(wid):
            if ie.dst_port == "acc" and graph.nodes[ie.src_op].kind == "phi":
                node_transposed[ie.src_op] = True

    for n in topo_nodes:
        if n.id in dual_wgmmas or n.kind in ("load", "store", "phi", "wgmma", "mma", "reduce"):
            continue
        ins = graph.in_edges(n.id)
        if not ins:
            continue
        any_src_t, all_compat = False, True
        for ie in ins:
            c = layout_plan.contracts.get(ie.id)
            if node_transposed.get(ie.src_op, False):
                if c is not None and "mech3" in c.call_action:
                    all_compat = False
                else:
                    any_src_t = True
            elif graph.nodes[ie.src_op].kind != "broadcast":
                all_compat = False
        if any_src_t and all_compat:
            node_transposed[n.id] = True

    for wid in dual_wgmmas:
        for ie in graph.in_edges(wid):
            if ie.dst_port == "rhs":
                re_ = ie
                if graph.nodes[re_.src_op].kind in ("elem", "cast", "broadcast"):
                    stack = [(re_.src_op, re_.view_perm != (1, 0))]
                    visited: set[int] = set()
                    while stack:
                        cur_id, cur_t = stack.pop()
                        if cur_id in visited:
                            continue
                        visited.add(cur_id)
                        node_transposed[cur_id] = cur_t
                        for ie2 in graph.in_edges(cur_id):
                            sn = graph.nodes[ie2.src_op]
                            if sn.kind in ("elem", "cast", "broadcast") and sn.loop_id == graph.nodes[cur_id].loop_id:
                                stack.append((sn.id, cur_t ^ (ie2.view_perm == (1, 0))))
    # On non-WGMMA (Ampere mma_v2) with transposed register rhs chain `tl.trans(dequant(Wq))`,
    # propagate transposed orientation into the pre-GEMM rhs chain so dequant lives natively in `dot_b` (K, N)!
    for n in topo_nodes:
        if n.kind == "mma" and n.id not in dual_wgmmas:
            for re_ in graph.in_edges(n.id):
                if re_.dst_port == "rhs" and re_.view_perm == (1, 0):
                    if graph.nodes[re_.src_op].kind in ("elem", "cast", "broadcast"):
                        stack = [(re_.src_op, True)]
                        visited = set()
                        while stack:
                            cur_id, cur_t = stack.pop()
                            if cur_id in visited:
                                continue
                            visited.add(cur_id)
                            node_transposed[cur_id] = cur_t
                            for ie2 in graph.in_edges(cur_id):
                                sn = graph.nodes[ie2.src_op]
                                if sn.kind in ("elem", "cast", "broadcast") and sn.loop_id == graph.nodes[cur_id].loop_id:
                                    stack.append((sn.id, cur_t ^ (ie2.view_perm == (1, 0))))
    return node_transposed


def _analyze_wgmmas(
    graph: Graph,
    topo_nodes: list[Node],
    topo_pos: dict[int, int],
    layout_plan: LayoutPlan,
    dual_wgmmas: set[int],
    paired_k_by_op: dict[int, dict[str, Any]],
    loop_id: int | None,
    lreg: _LayoutRegistry,
    arch: ArchSpec = H100_SPEC,
) -> dict[int, _WgmmaInfo]:
    """Analyze every WGMMA node: operand routing, MMA/DotOperand layouts, and race-free async safety."""
    wgmma_nodes = [n for n in topo_nodes if n.kind in ("wgmma", "mma")]
    if not wgmma_nodes:
        raise GluonLoweringUnsupported("Graph contains no WGMMA/MMA compute node")

    # Pre-check CDNA2 (`version=2`) FP16 `32x32x8` MFMA eligibility across all MMAs in the graph:
    # `32x32x8` excels on (a) chained FP16 attention MMAs (`BM//mw >= 32`, e.g. FA/GQA/MLA 128x64: 1.17x faster),
    # and (b) compact-K (`BK <= 32`) FP16 GEMMs (e.g. Gated GEMM 64x128x32), while keeping `16x16x16` for
    # BK>=64 W8A16/W4A16/W8A8 GEMMs where `16x16x16` maintains 8KB LDS / 6 WG/CU occupancy.
    cdna2_use_mfma32 = False
    if arch.mma_isa == "mfma" and not ("942" in arch.isa_target or "mi300" in arch.name.lower()):
        from laypipe.core.infer import compute_warp_partition as _cwp_check

        has_chained_inloop_mma = any(
            any((not oe.is_loop_carried) and graph.nodes[oe.dst_op].loop_id == loop_id for oe in graph.out_edges(wn.id))
            for wn in wgmma_nodes
        )
        all_fp16_32_ok = True
        all_compact_k = True
        pre_warps: dict[int, tuple[int, int]] = {}
        for wn in wgmma_nodes:
            is_d = wn.id in dual_wgmmas
            le = next(e for e in graph.in_edges(wn.id) if e.dst_port == "lhs")
            re_ = next(e for e in graph.in_edges(wn.id) if e.dst_port == "rhs")
            ae = next((e for e in graph.in_edges(wn.id) if e.dst_port == "acc"), None)
            clr = (ae is None) or bool(wn.attrs.get("clear_accum", False))
            a_e = re_ if is_d else le
            md, nd_ = (int(wn.shape[1]), int(wn.shape[0])) if is_d else (int(wn.shape[0]), int(wn.shape[1]))
            kd = int(le.shape[0]) if le.view_perm == (1, 0) else int(le.shape[1])
            if (not clr) and ae is not None and ae.src_op in pre_warps:
                mw_, nw_ = pre_warps[ae.src_op]
            else:
                wpe = layout_plan.warp_policies.get(wn.id)
                if wpe is not None and int(wpe[1]) * int(wpe[2]) == lreg.num_warps:
                    mw_, nw_ = int(wpe[1]), int(wpe[2])
                else:
                    pid_ = int(wpe[0]) if wpe is not None else 0
                    pt_ = _cwp_check(md, nd_, lreg.num_warps, arch, policy=pid_) or _cwp_check(md, nd_, lreg.num_warps, arch, policy=0)
                    mw_, nw_ = pt_ if pt_ is not None else (lreg.num_warps, 1)
            pre_warps[wn.id] = (mw_, nw_)
            if int(a_e.elem_bits) != 16 or kd < 8 or (kd % 8) != 0:
                all_fp16_32_ok = False
                break
            if (md // mw_) < 32 or ((md // mw_) % 32) != 0 or (nd_ // nw_) < 32 or ((nd_ // nw_) % 32) != 0:
                all_fp16_32_ok = False
                break
            if kd > 32:
                all_compact_k = False
        cdna2_use_mfma32 = all_fp16_32_ok and (has_chained_inloop_mma or all_compact_k)

    wgmmas: dict[int, _WgmmaInfo] = {}
    for wn in wgmma_nodes:
        is_dual = wn.id in dual_wgmmas
        lhs_e = next(e for e in graph.in_edges(wn.id) if e.dst_port == "lhs")
        rhs_e = next(e for e in graph.in_edges(wn.id) if e.dst_port == "rhs")
        acc_e = next((e for e in graph.in_edges(wn.id) if e.dst_port == "acc"), None)
        acc_phi_id = acc_e.src_op if (acc_e is not None and graph.nodes[acc_e.src_op].kind == "phi") else None
        clear_accum = (acc_e is None) or bool(wn.attrs.get("clear_accum", False))

        a_edge, b_edge = (rhs_e, lhs_e) if is_dual else (lhs_e, rhs_e)
        bm, bn = int(wn.shape[0]), int(wn.shape[1])
        m_dim, n_dim = (bn, bm) if is_dual else (bm, bn)
        k_dim = int(lhs_e.shape[0]) if lhs_e.view_perm == (1, 0) else int(lhs_e.shape[1])
        operand_bits = int(a_edge.elem_bits)

        a_src = graph.nodes[a_edge.src_op]
        a_contract = layout_plan.contracts.get(a_edge.id)
        use_amd_mfma = (arch.mma_isa == "mfma")
        use_ampere = (arch.mma_isa != "wgmma") and (not use_amd_mfma)
        if use_ampere or use_amd_mfma:
            from laypipe.core.infer import compute_warp_partition

            a_is_smem = False
            b_is_smem = False
            if (not clear_accum) and acc_e is not None and acc_e.src_op in wgmmas:
                # Chained `mma_v2`/`mfma` accumulation (e.g. MLA `qk = Q@C^T; qk = Qpe@Kpe^T + qk`)
                # MUST match its predecessor accumulator's exact `warps_2d` / `mma_layout`!
                mw, nw = wgmmas[acc_e.src_op].warps_2d
            else:
                wp_entry = layout_plan.warp_policies.get(wn.id)
                if wp_entry is not None and int(wp_entry[1]) * int(wp_entry[2]) == lreg.num_warps:
                    mw, nw = int(wp_entry[1]), int(wp_entry[2])
                else:
                    pol_id = int(wp_entry[0]) if wp_entry is not None else 0
                    part = compute_warp_partition(m_dim, n_dim, lreg.num_warps, arch, policy=pol_id)
                    if part is None and pol_id != 0:
                        part = compute_warp_partition(m_dim, n_dim, lreg.num_warps, arch, policy=0)
                    mw, nw = part if part is not None else (lreg.num_warps, 1)
            if use_amd_mfma:
                mfma_ver = 3 if ("942" in arch.isa_target or "mi300" in arch.name.lower()) else 2
                atom_mn = 32 if (mfma_ver == 2 and cdna2_use_mfma32 and operand_bits == 16) else 16
                atom_k = 8 if atom_mn == 32 else (32 if (mfma_ver >= 3 and operand_bits == 8) else (4 if operand_bits == 32 else 16))
                mma_var, dot_a_var, dot_b_var = lreg.get_mfma_triple(
                    m_dim, n_dim, operand_bits, (mw, nw), version=mfma_ver, atom_mn=atom_mn,
                )
            else:
                atom_mn, atom_k = 16, 16
                mma_var, dot_a_var, dot_b_var = lreg.get_mma_v2_triple(m_dim, n_dim, operand_bits, (mw, nw))
            wgmmas[wn.id] = _WgmmaInfo(
                node_id=wn.id, is_dual=is_dual, acc_edge=acc_e, acc_phi_id=acc_phi_id,
                clear_accum=clear_accum, a_edge=a_edge, b_edge=b_edge,
                m_dim=m_dim, n_dim=n_dim, k_dim=k_dim, operand_bits=operand_bits,
                acc_dtype=wn.dtype, a_is_smem=a_is_smem,
                mma_layout_var=mma_var, dot_a_layout_var=dot_a_var,
                can_be_async=False, paired_k_rw=paired_k_by_op.get(wn.id),
                dot_b_layout_var=dot_b_var, b_is_smem=b_is_smem,
                use_ampere_mma=use_ampere, use_amd_mfma=use_amd_mfma, warps_2d=(mw, nw),
                mfma_atom_mnk=(atom_mn, atom_mn, atom_k),
            )
            continue

        if a_src.kind == "load":
            if a_contract is not None and ("ldsm" in a_contract.call_action or "prepack_hbm_shared" in a_contract.call_action):
                a_is_smem = False
            elif operand_bits not in arch.wgmma_mn_major_bits and (a_edge.view_perm != (1, 0) if is_dual else a_edge.view_perm == (1, 0)):
                a_is_smem = False
            else:
                a_is_smem = True
        else:
            a_is_smem = bool(
                a_contract is not None
                and a_contract.scope == "shared"
                and ("r2s" in a_contract.call_action or "mech3" in a_contract.call_action)
            )

        mma_var, dot_a_var = lreg.get_mma_pair(m_dim, n_dim, operand_bits)
        wgmmas[wn.id] = _WgmmaInfo(
            node_id=wn.id, is_dual=is_dual, acc_edge=acc_e, acc_phi_id=acc_phi_id,
            clear_accum=clear_accum, a_edge=a_edge, b_edge=b_edge,
            m_dim=m_dim, n_dim=n_dim, k_dim=k_dim, operand_bits=operand_bits,
            acc_dtype=wn.dtype, a_is_smem=a_is_smem,
            mma_layout_var=mma_var, dot_a_layout_var=dot_a_var,
            paired_k_rw=paired_k_by_op.get(wn.id),
        )

    if arch.mma_isa != "wgmma":
        return wgmmas

    # Race-free `can_be_async` classification (SS-WGMMA only: sync QK, async SS PV/GEMM).
    # Hopper PTX ISA: RS-WGMMA (`a_is_smem=False`) reads register operand A asynchronously,
    # whereas `warpgroup_mma_wait(..., deps=(acc,))` only pins the accumulator and not operand A.
    # Allowing `num_outstanding >= 1` across a loop back-edge on RS-WGMMA lets LLVM/ptxas reuse
    # operand A's registers in iter k+1 while iter k's WGMMA is still reading them (WAR race).
    sync_pos: list[int] = []
    for wid, wi in wgmmas.items():
        has_inloop_cons = any(
            (not oe.is_loop_carried) and graph.nodes[oe.dst_op].loop_id == loop_id
            for oe in graph.out_edges(wid)
        )
        wi.can_be_async = (
            wi.a_is_smem
            and (not has_inloop_cons)
            and any(oe.is_loop_carried for oe in graph.out_edges(wid))
        )
        if not wi.can_be_async:
            sync_pos.append(topo_pos[wid])
    earliest_sync = min(sync_pos) if sync_pos else 10**9

    for wid, wi in wgmmas.items():
        if not wi.can_be_async:
            continue
        for oe in graph.out_edges(wid):
            if oe.is_loop_carried and graph.nodes[oe.dst_op].kind == "phi":
                for pe in graph.out_edges(oe.dst_op):
                    if pe.dst_op != wid and graph.nodes[pe.dst_op].loop_id == loop_id and topo_pos[pe.dst_op] < earliest_sync:
                        wi.can_be_async = False
                        break
    return wgmmas


def _assign_reg_layouts_and_phis(
    graph: Graph,
    topo_nodes: list[Node],
    wgmmas: dict[int, _WgmmaInfo],
    node_transposed: dict[int, bool],
    loop_id: int | None,
    lreg: _LayoutRegistry,
) -> tuple[dict[int, str], dict[int, _PhiInfo]]:
    """Assign register layouts to every compute/phi/broadcast/reduce node and build `_PhiInfo`s."""
    node_reg_layout: dict[int, str] = {}
    for wid, wi in wgmmas.items():
        node_reg_layout[wid] = wi.mma_layout_var
        if wi.acc_phi_id is not None:
            node_reg_layout[wi.acc_phi_id] = wi.mma_layout_var
        for oe in graph.out_edges(wid):
            if oe.is_loop_carried and graph.nodes[oe.dst_op].kind == "phi":
                node_reg_layout[oe.dst_op] = wi.mma_layout_var

    for _ in range(3):
        for n in topo_nodes:
            if n.kind in ("load", "store", "wgmma", "mma"):
                continue
            if n.kind == "phi":
                if n.id not in node_reg_layout:
                    back_e = next((e for e in graph.in_edges(n.id) if e.is_loop_carried), None)
                    if back_e is not None and back_e.src_op in node_reg_layout:
                        node_reg_layout[n.id] = node_reg_layout[back_e.src_op]
                continue
            if n.id in node_reg_layout:
                continue
            ins = graph.in_edges(n.id)
            if n.kind == "reduce":
                if ins and ins[0].src_op in node_reg_layout:
                    node_reg_layout[n.id] = lreg.get_slice(int(n.attrs.get("axis", 1)), node_reg_layout[ins[0].src_op])
            elif n.kind == "broadcast":
                for oe in graph.out_edges(n.id):
                    if oe.dst_op in node_reg_layout:
                        node_reg_layout[n.id] = node_reg_layout[oe.dst_op]
                        break
            elif n.kind in ("elem", "cast"):
                if len(n.shape) == 2:
                    for ie in ins:
                        sn = graph.nodes[ie.src_op]
                        if len(sn.shape) == 2 and ie.src_op in node_reg_layout and sn.kind != "broadcast":
                            node_reg_layout[n.id] = node_reg_layout[ie.src_op]
                            break
                if n.id not in node_reg_layout:
                    for ie in ins:
                        if ie.src_op in node_reg_layout:
                            node_reg_layout[n.id] = node_reg_layout[ie.src_op]
                            break

    # Backward `dot_a` (and `dot_b` on Ampere) layout into pure pre-GEMM chains not already bound to an upstream MMA
    for wi in wgmmas.values():
        if not wi.a_is_smem and graph.nodes[wi.a_edge.src_op].kind in ("elem", "cast", "broadcast") and wi.a_edge.src_op not in node_reg_layout:
            st = [wi.a_edge.src_op]
            while st:
                u = st.pop()
                if u in node_reg_layout:
                    continue
                node_reg_layout[u] = wi.dot_a_layout_var
                for ie in graph.in_edges(u):
                    sn = graph.nodes[ie.src_op]
                    if sn.kind in ("elem", "cast", "broadcast") and sn.loop_id == loop_id:
                        st.append(ie.src_op)
        if (
            wi.uses_reg_mma
            and (not wi.b_is_smem)
            and wi.dot_b_layout_var
            and graph.nodes[wi.b_edge.src_op].kind in ("elem", "cast", "broadcast")
            and wi.b_edge.src_op not in node_reg_layout
        ):
            st = [wi.b_edge.src_op]
            while st:
                u = st.pop()
                if u in node_reg_layout:
                    continue
                node_reg_layout[u] = wi.dot_b_layout_var
                for ie in graph.in_edges(u):
                    sn = graph.nodes[ie.src_op]
                    if sn.kind in ("elem", "cast", "broadcast") and sn.loop_id == loop_id:
                        st.append(ie.src_op)

    for _ in range(3):
        for n in reversed(topo_nodes):
            if n.kind in ("broadcast", "elem", "cast") and len(n.shape) == 2 and n.id not in node_reg_layout:
                for oe in graph.out_edges(n.id):
                    if oe.dst_op in node_reg_layout and len(graph.nodes[oe.dst_op].shape) == 2:
                        node_reg_layout[n.id] = node_reg_layout[oe.dst_op]
                        break

    for n in topo_nodes:
        if n.id in node_reg_layout or n.kind in ("load", "store", "wgmma", "mma", "phi"):
            continue
        if n.loop_id is not None:
            eff_sh = (int(n.shape[1]), int(n.shape[0])) if node_transposed.get(n.id, False) and len(n.shape) == 2 else tuple(int(x) for x in n.shape)
            if len(eff_sh) == 2:
                node_reg_layout[n.id] = lreg.get_blocked(eff_sh, n.elem_bits)
        else:
            inherited = next((node_reg_layout[ie.src_op] for ie in graph.in_edges(n.id) if ie.src_op in node_reg_layout), None)
            if inherited is not None:
                node_reg_layout[n.id] = inherited
            elif len(n.shape) == 2:
                node_reg_layout[n.id] = lreg.get_blocked((int(n.shape[0]), int(n.shape[1])), n.elem_bits)

    phis: dict[int, _PhiInfo] = {}
    for n in topo_nodes:
        if n.kind != "phi" or n.loop_id != loop_id:
            continue
        init_e = next((e for e in graph.in_edges(n.id) if not e.is_loop_carried and e.dst_port == "init"), None)
        back_e = next((e for e in graph.in_edges(n.id) if e.is_loop_carried), None)
        eff_sh = (int(n.shape[1]), int(n.shape[0])) if (len(n.shape) == 2 and node_transposed.get(n.id, False)) else tuple(int(x) for x in n.shape)
        lv = node_reg_layout.get(n.id)
        if lv is None:
            raise GluonLoweringUnsupported(f"Could not infer Gluon layout for phi node '{n.name}'")
        back_src = back_e.src_op if back_e is not None else -1
        used_epi = any(
            graph.nodes[oe.dst_op].loop_id is None
            for oe in (graph.out_edges(n.id) + (graph.out_edges(back_src) if back_src >= 0 else []))
        )
        phis[n.id] = _PhiInfo(
            node_id=n.id, var_name=f"_phi_{n.id}", shape=eff_sh, dtype=n.dtype,
            init_val=n.attrs.get("init_val", 0.0), init_edge=init_e, back_edge=back_e,
            layout_var=lv, used_in_epilogue=used_epi,
        )
    return node_reg_layout, phis


def _analyze_prep_and_bridges(
    graph: Graph,
    layout_plan: LayoutPlan,
    pipeline_plan: PipelinePlan,
    wgmmas: dict[int, _WgmmaInfo],
    node_transposed: dict[int, bool],
    node_reg_layout: dict[int, str],
    paired_k_rhs_edges: dict[int, dict[str, Any]],
    lreg: _LayoutRegistry,
) -> tuple[set[int], list[Edge], dict[int, int], dict[int, _ScratchBridge]]:
    """Identify Producer Data-Prep Offload subgraphs and Mech 3 / R2S SMEM scratch bridges."""
    prep_mode = str(pipeline_plan.prep_mode or "consumer")
    prep_ops: set[int] = set()
    prep_out_edges: list[Edge] = []
    prep_out_depths: dict[int, int] = {}
    if pipeline_plan.warp_specialize and prep_mode in ("producer_unified", "producer_split", "producer_transpose"):
        for nid, grp in pipeline_plan.groups.items():
            n = graph.nodes.get(nid)
            if n is not None and n.loop_id is not None and n.kind in ("elem", "cast"):
                if (prep_mode == "producer_unified" and grp == 0) or (
                    prep_mode in ("producer_split", "producer_transpose") and grp == 2
                ):
                    prep_ops.add(nid)
        if prep_ops:
            for e in graph.edges.values():
                if e.src_op in prep_ops and e.dst_op not in prep_ops and graph.nodes[e.dst_op].loop_id is not None:
                    prep_out_edges.append(e)
                    prep_out_depths[e.id] = max(2, int(pipeline_plan.versions.get(e.id, pipeline_plan.num_stages)))
            for pid in prep_ops:
                pn = graph.nodes[pid]
                eff_sh = (int(pn.shape[1]), int(pn.shape[0])) if node_transposed.get(pid, False) else (int(pn.shape[0]), int(pn.shape[1]))
                node_reg_layout[pid] = lreg.get_blocked(eff_sh, pn.elem_bits, 4)

    scratch_bridges: dict[int, _ScratchBridge] = {}
    for eid, e in graph.edges.items():
        if e.is_loop_carried or (e.src_op in prep_ops and e.dst_op not in prep_ops):
            continue
        c = layout_plan.contracts.get(eid)
        if c is None:
            continue
        dst, src = graph.nodes[e.dst_op], graph.nodes[e.src_op]
        if dst.kind in ("wgmma", "mma"):
            wi = wgmmas[dst.id]
            pk_info = None
            if eid in paired_k_rhs_edges and "mech3" in c.call_action:
                rw_pk = paired_k_rhs_edges[eid]
                pk_info = (tuple(rw_pk["P_k_rows"]), int(rw_pk.get("c_k", 0)))
            if e.id == wi.b_edge.id and (
                ("mech3" in c.call_action) or ((not wi.uses_reg_mma) and src.kind != "load")
            ):
                br_sh = (wi.n_dim, wi.k_dim)
                sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=True)
                scratch_bridges[eid] = _ScratchBridge(
                    f"_br_smem_{eid}", br_sh, e.dtype, sw,
                    paired_k=pk_info, microtile=tuple(c.transpose_microtile), edge_id=eid,
                )
            elif e.id == wi.a_edge.id and wi.a_is_smem and src.kind != "load":
                br_sh = (wi.m_dim, wi.k_dim)
                sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=True)
                scratch_bridges[eid] = _ScratchBridge(f"_br_smem_{eid}", br_sh, e.dtype, sw, edge_id=eid)
        elif src.loop_id is None and dst.loop_id is None and "mech3" in c.call_action and len(e.shape) == 2:
            br_sh = (int(e.shape[0]), int(e.shape[1]))
            sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=False)
            scratch_bridges[eid] = _ScratchBridge(f"_epi_br_{eid}", br_sh, e.dtype, sw, edge_id=eid)

    return prep_ops, prep_out_edges, prep_out_depths, scratch_bridges


def _analyze_loads_and_stores(
    graph: Graph,
    topo_nodes: list[Node],
    layout_plan: LayoutPlan,
    pipeline_plan: PipelinePlan,
    wgmmas: dict[int, _WgmmaInfo],
    node_transposed: dict[int, bool],
    node_reg_layout: dict[int, str],
    scratch_bridges: dict[int, _ScratchBridge],
    prep_ops: set[int],
    paired_k_rhs_edges: dict[int, dict[str, Any]],
    lreg: _LayoutRegistry,
    arch: ArchSpec = H100_SPEC,
) -> tuple[
    dict[int, _LoadBufPlan],
    dict[int, _LoadBufPlan],
    dict[int, Node],
    dict[int, Node],
    dict[int, str],
    dict[str, GluonDescSpec],
    dict[str, Callable[[Any], Any]],
]:
    """Analyze all Load (1D/0D prologue & in-loop, 2D prologue TMA, in-loop TMA) & Store nodes + PrepackHBM repackers."""
    prep_mode = str(pipeline_plan.prep_mode or "consumer")
    repack_load_ids = {int(rp["load_node"]) for rp in layout_plan.repacks if "load_node" in rp}
    sync_by_eid = {int(se["edge_id"]): se for se in pipeline_plan.sync_edges if "edge_id" in se}

    inloop_loads: dict[int, _LoadBufPlan] = {}
    prologue_2d_loads: dict[int, _LoadBufPlan] = {}
    prologue_1d_loads: dict[int, Node] = {}
    inloop_1d_loads: dict[int, Node] = {}
    gf2_layout_vars: dict[int, str] = {}
    desc_specs: dict[str, GluonDescSpec] = {}
    repack_fns: dict[str, Callable[[Any], Any]] = {}

    for n in topo_nodes:
        if n.kind != "load":
            continue
        if len(n.shape) <= 1 and not n.attrs.get("is_descriptor"):
            if n.loop_id is None:
                prologue_1d_loads[n.id] = n
            else:
                inloop_1d_loads[n.id] = n
            continue
        is_ptr_2d = (not arch.supports_tma) and (not n.attrs.get("is_descriptor")) and len(n.shape) == 2 and bool(n.attrs.get("ptr_param"))
        if (not n.attrs.get("is_descriptor") and not is_ptr_2d) or len(n.shape) != 2:
            raise GluonLoweringUnsupported(f"Load '{n.name}' (desc={n.attrs.get('is_descriptor')}, shape={n.shape}) unsupported")
        outs = graph.out_edges(n.id)
        if not outs:
            continue
        pname = str(n.attrs["ptr_param"]) if is_ptr_2d else (n.hbm_boundary.tensor_name if n.hbm_boundary is not None else n.name)
        orig_coords = tuple(str(x) for x in n.attrs.get("coord_exprs", ("0", "0")))
        if len(orig_coords) != 2:
            raise GluonLoweringUnsupported(f"Expected 2D coords for '{pname}', got {orig_coords}")
        batch_off = str(n.attrs.get("ptr_batch_offset", "0"))
        has_mask = bool(n.hbm_boundary.has_mask) if n.hbm_boundary is not None else False

        is_pro = (n.loop_id is None)
        is_prepacked = (n.id in repack_load_ids) or any(
            (layout_plan.contracts.get(oe.id) is not None and layout_plan.contracts[oe.id].prep_action is not None)
            for oe in outs
        )
        paired_k_rhs_rw = next((paired_k_rhs_edges[oe.id] for oe in outs if oe.id in paired_k_rhs_edges), None)
        is_raw_prep = (not is_pro) and bool(prep_ops) and all(oe.dst_op in prep_ops for oe in outs)

        is_smem_wgmma, is_reg_loaded = False, False
        target_mma_bits: int | None = None
        target_mma_role: str = "wgmma_a"
        target_mma_wi: _WgmmaInfo | None = None
        hbm_transpose_votes: list[bool] = []
        for oe in outs:
            dst = graph.nodes[oe.dst_op]
            if dst.kind in ("wgmma", "mma"):
                wi = wgmmas[dst.id]
                if oe.id == wi.b_edge.id:
                    if wi.uses_reg_mma:
                        is_reg_loaded = True
                        target_mma_bits = wi.operand_bits if target_mma_bits is None else min(target_mma_bits, wi.operand_bits)
                        target_mma_role = "mma_b"
                        target_mma_wi = wi
                        if is_prepacked:
                            hbm_transpose_votes.append((oe.view_perm != (1, 0)) if not wi.is_dual else False)
                    else:
                        is_reg_loaded |= (oe.id in scratch_bridges)
                        is_smem_wgmma |= (oe.id not in scratch_bridges)
                        if is_prepacked:
                            hbm_transpose_votes.append((oe.view_perm != (1, 0)) if not wi.is_dual else False)
                else:
                    if wi.a_is_smem:
                        is_smem_wgmma = True
                    else:
                        is_reg_loaded = True
                        target_mma_bits = wi.operand_bits if target_mma_bits is None else min(target_mma_bits, wi.operand_bits)
                        target_mma_role = "mma_a" if wi.uses_reg_mma else "wgmma_a"
                        target_mma_wi = wi
                    if is_prepacked:
                        hbm_transpose_votes.append((oe.view_perm == (1, 0)) ^ (wi.is_dual and oe.dst_port == "rhs"))
            else:
                is_reg_loaded = True
                dst_lv = node_reg_layout.get(dst.id, "")
                if dst_lv.startswith("_dot_a"):
                    for wi in wgmmas.values():
                        if wi.dot_a_layout_var == dst_lv:
                            target_mma_bits = wi.operand_bits if target_mma_bits is None else min(target_mma_bits, wi.operand_bits)
                            target_mma_role = "mma_a" if wi.uses_reg_mma else "wgmma_a"
                            target_mma_wi = wi
                elif dst_lv.startswith("_dot_b"):
                    for wi in wgmmas.values():
                        if wi.dot_b_layout_var == dst_lv:
                            target_mma_bits = wi.operand_bits if target_mma_bits is None else min(target_mma_bits, wi.operand_bits)
                            target_mma_role = "mma_b"
                            target_mma_wi = wi
                if is_prepacked:
                    if dst_lv.startswith("_dot_b") and arch.mma_isa != "wgmma":
                        # Ampere `mma_b` spatial-reduction coords are `(N, K)`: transpose `(K, N) -> (N, K)` unless already transposed!
                        hbm_transpose_votes.append(not ((oe.view_perm == (1, 0)) ^ node_transposed.get(dst.id, False)))
                    else:
                        hbm_transpose_votes.append((oe.view_perm == (1, 0)) ^ node_transposed.get(dst.id, False))

        hbm_transpose = is_prepacked and bool(hbm_transpose_votes) and all(hbm_transpose_votes)
        orig_sh = (int(n.shape[0]), int(n.shape[1]))
        sb_pack = n.attrs.get("subbyte_pack")
        subbyte_pf = int(sb_pack["pack_factor"]) if (sb_pack and n.elem_bits < 8) else (8 // n.elem_bits if n.elem_bits in (1, 2, 4) else 1)
        sub_bits = (subbyte_pf - 1).bit_length() if subbyte_pf > 1 else 0
        logical_sh = (orig_sh[1], orig_sh[0]) if hbm_transpose else orig_sh
        phys_sh = (logical_sh[0], logical_sh[1] // subbyte_pf) if subbyte_pf > 1 else logical_sh
        phys_elem_bits = 8 if subbyte_pf > 1 else n.elem_bits
        if subbyte_pf > 1 and hbm_transpose:
            phys_coords = (f"(({orig_coords[1]}) * {subbyte_pf})", f"(({orig_coords[0]}) // {subbyte_pf})")
        elif hbm_transpose:
            phys_coords = (orig_coords[1], orig_coords[0])
        else:
            phys_coords = orig_coords

        # AMD CDNA2 (`gfx90a`) zero-LDS coalesced G2R Direct for prepacked static MFMA-B weights
        # (supports both `16x16x16` & `32x32x8` MFMA atoms, and both `8b`/`16b` & `4b` sub-byte weights):
        # strictly isolated to `arch.mma_isa == "mfma"` when `LayoutPlan` selects `scope == "reg"`.
        first_c = next((layout_plan.contracts.get(oe.id) for oe in outs if oe.id in layout_plan.contracts), None)
        cdna2_g2r_b: _Cdna2G2rBSpec | None = None
        if (
            arch.mma_isa == "mfma"
            and (not is_pro)
            and is_ptr_2d
            and (not is_raw_prep)
            and is_prepacked
            and (first_c is not None and first_c.scope == "reg")
            and (paired_k_rhs_rw is None)
            and (subbyte_pf in (1, 2))
            and (n.elem_bits in (4, 8, 16))
            and (batch_off == "0")
            and target_mma_role == "mma_b"
            and target_mma_wi is not None
            and target_mma_wi.use_amd_mfma
            and (not target_mma_wi.is_dual)
        ):
            bk_g, bn_g = int(target_mma_wi.k_dim), int(target_mma_wi.n_dim)
            mw_g, nw_g = target_mma_wi.warps_2d
            n_atom_g = int(target_mma_wi.mfma_atom_mnk[1])
            k_atom_g = int(target_mma_wi.mfma_atom_mnk[2])
            k_groups_g = k_atom_g // 4
            k_tiles_g = bk_g // k_atom_g
            n_tiles_g = bn_g // n_atom_g
            vec_g = k_tiles_g * (4 // subbyte_pf)
            dims_ok = (
                n_atom_g in (16, 32)
                and k_atom_g in (8, 16)
                and n_atom_g * k_groups_g == 64
                and bk_g >= k_atom_g and bn_g >= n_atom_g
                and (bk_g % k_atom_g) == 0 and (bn_g % n_atom_g) == 0
                and (k_tiles_g & (k_tiles_g - 1)) == 0
                and (n_tiles_g & (n_tiles_g - 1)) == 0
                and (mw_g & (mw_g - 1)) == 0
                and (nw_g & (nw_g - 1)) == 0
                and n_tiles_g >= nw_g
                and (n_tiles_g % nw_g) == 0
                and vec_g >= 1 and (vec_g & (vec_g - 1)) == 0
            )
            nk_votes: list[bool] = []
            cons_ok = dims_ok
            zp_g = float(sb_pack.get("zero_point", 0.0)) if isinstance(sb_pack, dict) else 0.0
            for oe in outs:
                if oe.id in scratch_bridges:
                    cons_ok = False
                    break
                dst_n = graph.nodes[oe.dst_op]
                if subbyte_pf > 1:
                    if not (dst_n.kind == "cast" and dst_n.attrs.get("subbyte_unpack")):
                        cons_ok = False
                        break
                    if node_reg_layout.get(dst_n.id) != target_mma_wi.dot_b_layout_var:
                        cons_ok = False
                        break
                    zp_g = float(dst_n.attrs["subbyte_unpack"].get("zero_point", zp_g))
                    nk_votes.append((oe.view_perm == (1, 0)) ^ node_transposed.get(dst_n.id, False))
                elif dst_n.kind in ("wgmma", "mma"):
                    wi_d = wgmmas.get(dst_n.id)
                    if wi_d is None or wi_d.b_edge.id != oe.id or wi_d.dot_b_layout_var != target_mma_wi.dot_b_layout_var:
                        cons_ok = False
                        break
                    nk_votes.append(oe.view_perm == (1, 0))
                else:
                    if node_reg_layout.get(dst_n.id) != target_mma_wi.dot_b_layout_var:
                        cons_ok = False
                        break
                    nk_votes.append((oe.view_perm == (1, 0)) ^ node_transposed.get(dst_n.id, False))
            if cons_ok and nk_votes and len(set(nk_votes)) == 1:
                hbm_is_nk = nk_votes[0]
                want_sh = (bn_g, bk_g) if hbm_is_nk else (bk_g, bn_g)
                if orig_sh == want_sh:
                    rows_g = n_tiles_g * 64
                    nw_bits = (nw_g - 1).bit_length()
                    mw_bits = (mw_g - 1).bit_length()
                    nt_bits = (n_tiles_g - 1).bit_length()
                    vec_bits = (vec_g - 1).bit_length()
                    rb_g = [[0, 1 << i] for i in range(vec_bits)] + [
                        [64 << i, 0] for i in range(nw_bits, nt_bits)
                    ]
                    lb_g = [[1 << i, 0] for i in range(6)]
                    wb_g = [[64 << i, 0] for i in range(nw_bits)] + [[0, 0] for _ in range(mw_bits)]
                    dll_v = f"_cdna2_g2r_dll_{n.id}"
                    lreg.defs.append(
                        (
                            dll_v,
                            f"gl.DistributedLinearLayout(reg_bases={rb_g}, lane_bases={lb_g}, "
                            f"warp_bases={wb_g}, block_bases=[], shape=[{rows_g}, {vec_g}])",
                        )
                    )
                    # Sub-byte input tensors in Triton are packed along axis 1 (`orig_coords[1]` is in byte units!)
                    if hbm_is_nk:
                        k_c_g = f"(({orig_coords[1]}) * {subbyte_pf})" if subbyte_pf > 1 else orig_coords[1]
                        n_c_g = orig_coords[0]
                    else:
                        k_c_g = orig_coords[0]
                        n_c_g = f"(({orig_coords[1]}) * {subbyte_pf})" if subbyte_pf > 1 else orig_coords[1]
                    cdna2_g2r_b = _Cdna2G2rBSpec(
                        bk=bk_g,
                        bn=bn_g,
                        n_atom=n_atom_g,
                        k_atom=k_atom_g,
                        k_groups=k_groups_g,
                        k_tiles=k_tiles_g,
                        n_tiles=n_tiles_g,
                        rows=rows_g,
                        vec_elems=vec_g,
                        rows_per_n=(64 // n_atom_g),
                        k_coord=k_c_g,
                        n_coord=n_c_g,
                        pre_transpose=hbm_is_nk,
                        dot_b_layout_var=target_mma_wi.dot_b_layout_var,
                        dll_var=dll_v,
                        subbyte_pf=subbyte_pf,
                        zero_point=zp_g,
                    )

        # General GF(2) intra-tile 128b/256b packing derivation for ANY low-bit weight (W8, W4, W2, ...) -> WGMMA-RS A / Ampere MMA B!
        pack_spec = None
        L_tgt_pack = None
        if (
            cdna2_g2r_b is None
            and is_prepacked
            and (paired_k_rhs_rw is None)
            and (target_mma_bits is not None)
            and 0 < n.elem_bits < target_mma_bits
            and (not is_smem_wgmma)
            and (not is_raw_prep)
        ):
            from laypipe.core.f2_core import derive_intra_tile_pack_matrix
            from laypipe.core.infer import _mma_rowcol_layout, get_mma_operand_reg_layout

            if arch.mma_isa != "wgmma" and target_mma_wi is not None:
                mw_t, nw_t = target_mma_wi.warps_2d
                L_tgt_pack = get_mma_operand_reg_layout(
                    logical_sh, target_mma_bits, arch, role=target_mma_role, m_warp=mw_t, n_warp=nw_t
                )
                pack_role = "mma_b_k_major" if target_mma_role == "mma_b" else target_mma_role
                pack_spec = derive_intra_tile_pack_matrix(
                    L_tgt_pack, logical_sh, n.elem_bits,
                    mma_elem_bits=target_mma_bits, role=pack_role, mma_isa=arch.mma_isa,
                    prefer_lane_bits=128,
                )
            else:
                n_warp_bits = max(2, (max(1, lreg.num_warps) - 1).bit_length())
                L_tgt_pack = _mma_rowcol_layout(
                    logical_sh, target_mma_bits, n_warp_bits,
                    is_fp8_wgmma_a=(target_mma_bits == 8 and arch.mma_isa == "wgmma"),
                )
                pack_spec = derive_intra_tile_pack_matrix(
                    L_tgt_pack, logical_sh, n.elem_bits, mma_elem_bits=target_mma_bits, role="wgmma_a",
                )
        use_gf2_128b = pack_spec is not None
        subbyte_dll_var = ""
        subbyte_byte_shape = phys_sh
        subbyte_intra_axes: tuple[tuple[int, int], ...] = tuple((1, j) for j in range(sub_bits)) if subbyte_pf > 1 else ()
        if pack_spec is not None:
            sw_bytes = 0
            f2_var = f"_f2_l_{n.id}"
            if subbyte_pf > 1:
                subbyte_byte_shape, subbyte_intra_axes, bases = _subbyte_byte_projection(
                    pack_spec.P_tile, logical_sh, sub_bits
                )
                subbyte_dll_var = f"_f2_dll_{n.id}"
                lreg.defs.append((subbyte_dll_var, _dll_expr_from_L_subbyte(L_tgt_pack, logical_sh, subbyte_intra_axes)))
            else:
                bases = build_f2_shared_linear_bases(pack_spec.P_tile, phys_sh)
            lreg.defs.append((f2_var, f"gl.SharedLinearLayout(offset_bases={bases}, alignment=16)"))
            gf2_layout_vars[n.id] = f2_var
        else:
            sw_bytes = _pick_swizzle_bytes(first_c.swizzle if first_c else None, phys_sh, phys_elem_bits, is_wgmma_or_tma=True)
            if subbyte_pf > 1:
                subbyte_dll_var = lreg.get_blocked(phys_sh, 8)

        is_8bit_mma_b_nmajor = (
            (not arch.supports_tma)
            and phys_elem_bits == 8
            and (not use_gf2_128b)
            and any(
                (oe.dst_op in wgmmas)
                and (oe.id not in scratch_bridges)
                and (wgmmas[oe.dst_op].b_edge.id == oe.id)
                and not ((oe.view_perm == (1, 0)) ^ hbm_transpose ^ wgmmas[oe.dst_op].is_dual)
                for oe in outs
            )
        )
        if arch.mma_isa == "mfma":
            smem_lay_expr = _cdna_swizzled_shared_expr(
                first_c.swizzle if first_c else None,
                phys_sh,
                phys_elem_bits,
                use_gf2_128b=use_gf2_128b,
            )
        elif not arch.supports_tma:
            smem_lay_expr = _ampere_swizzled_shared_expr(
                first_c.swizzle if first_c else None,
                phys_sh,
                phys_elem_bits,
                use_gf2_128b=use_gf2_128b,
                is_8bit_mma_b_nmajor=is_8bit_mma_b_nmajor,
            )
        else:
            smem_lay_expr = (
                f"gl.NVMMASharedLayout(swizzle_byte_width={sw_bytes}, "
                f"element_bitwidth={phys_elem_bits}, rank=2, transposed=False)"
            )

        depths = [int(pipeline_plan.versions[oe.id]) for oe in outs if oe.id in pipeline_plan.versions]
        if is_pro:
            depth = 1
        elif is_raw_prep:
            depth = 1 if prep_mode == "producer_unified" else 2
        else:
            depth = max(1, max(depths)) if depths else max(1, int(pipeline_plan.num_stages))

        ranks = [int(sync_by_eid[oe.id].get("first_use_rank", 10**6)) for oe in outs if oe.id in sync_by_eid]
        sync_early = [
            bool(sync_by_eid[oe.id]["early_release"])
            for oe in outs
            if oe.id in sync_by_eid and "early_release" in sync_by_eid[oe.id]
        ]
        early_rel = (not is_pro) and is_reg_loaded and (not is_smem_wgmma) and (all(sync_early) if sync_early else True)
        lb_plan = _LoadBufPlan(
            node_id=n.id, param_name=pname, phys_shape=phys_sh, dtype=n.dtype, elem_bits=phys_elem_bits,
            phys_coords=phys_coords, hbm_transpose=hbm_transpose, use_gf2_128b=use_gf2_128b,
            swizzle_bytes=sw_bytes, is_smem_wgmma_operand=is_smem_wgmma,
            early_release=early_rel,
            depth=depth, tile_bytes=phys_sh[0] * phys_sh[1] * max(1, phys_elem_bits // 8),
            is_raw_prep_buf=is_raw_prep, first_use_rank=(min(ranks) if ranks else n.id), is_prologue=is_pro,
            is_pointer=is_ptr_2d, batch_offset=batch_off, has_mask=has_mask, smem_layout_expr=smem_lay_expr,
            subbyte_pf=subbyte_pf, logical_elem_bits=n.elem_bits, logical_shape=logical_sh,
            subbyte_byte_shape=subbyte_byte_shape, subbyte_intra_axes=subbyte_intra_axes,
            subbyte_dll_var=subbyte_dll_var, target_mma_bits=target_mma_bits, target_mma_role=target_mma_role,
            target_mma_warps=(target_mma_wi.warps_2d if target_mma_wi is not None else (lreg.num_warps, 1)),
            cdna2_g2r_b=cdna2_g2r_b,
        )
        (prologue_2d_loads if is_pro else inloop_loads)[n.id] = lb_plan
        desc_specs[pname] = GluonDescSpec(
            param_name=pname, block_shape=phys_sh, swizzle_bytes=sw_bytes, elem_bits=phys_elem_bits,
            transposed_layout=False, transpose_hbm=(False if cdna2_g2r_b is not None else hbm_transpose),
            use_gf2_128b=use_gf2_128b, is_pointer=is_ptr_2d, has_mask=has_mask,
        )

        if cdna2_g2r_b is not None:
            repack_fns[pname] = make_cdna2_mfma_b_g2r_repacker(
                bk=cdna2_g2r_b.bk,
                bn=cdna2_g2r_b.bn,
                n_atom=cdna2_g2r_b.n_atom,
                k_atom=cdna2_g2r_b.k_atom,
                pre_transpose=cdna2_g2r_b.pre_transpose,
                subbyte_pf=cdna2_g2r_b.subbyte_pf,
                zero_point=cdna2_g2r_b.zero_point,
            )
        elif paired_k_rhs_rw is not None and is_prepacked:
            rhs_e = graph.edges[int(paired_k_rhs_rw["rhs_edge"])]
            k_ax = -1 if ((rhs_e.view_perm == (1, 0)) ^ hbm_transpose) else -2
            repack_fns[pname] = make_f2_axis_repacker(
                tuple(paired_k_rhs_rw["P_k_rows"]), int(paired_k_rhs_rw.get("c_k", 0)), axis=k_ax, pre_transpose=hbm_transpose
            )
        elif pack_spec is not None:
            repack_fns[pname] = make_f2_2d_repacker(
                pack_spec.P_strip.rows, 0,
                tile_shape=pack_spec.strip_shape,
                pre_transpose=hbm_transpose,
                elem_bits=pack_spec.src_elem_bits,
                pack_subbyte=(subbyte_pf > 1),
                input_is_packed=(subbyte_pf > 1),
            )
        elif hbm_transpose:
            if subbyte_pf > 1:
                from laypipe.core.ir import eye_f2

                b_id = (logical_sh[0] - 1).bit_length() + (logical_sh[1] - 1).bit_length()
                repack_fns[pname] = make_f2_2d_repacker(
                    eye_f2(b_id).rows, 0,
                    tile_shape=logical_sh,
                    pre_transpose=True,
                    elem_bits=n.elem_bits,
                    pack_subbyte=True,
                    input_is_packed=True,
                )
            else:
                repack_fns[pname] = make_transpose_repacker()
        elif is_prepacked:
            rp_rec = next((rp for rp in layout_plan.repacks if rp.get("load_node") == n.id and rp.get("P_rows")), None)
            if rp_rec is not None:
                p_rows = tuple(rp_rec["P_rows"])
                c_off = int(rp_rec.get("c_off", 0))
                b_out = (orig_sh[0] - 1).bit_length() if orig_sh[0] > 1 else 0
                b_in = (orig_sh[1] - 1).bit_length() if orig_sh[1] > 1 else 0
                if len(p_rows) == b_out + b_in and (1 << b_out) == orig_sh[0] and (1 << b_in) == orig_sh[1]:
                    repack_fns[pname] = make_f2_2d_repacker(
                        p_rows, c_off, tile_shape=orig_sh, elem_bits=n.elem_bits,
                        pack_subbyte=(subbyte_pf > 1), input_is_packed=(subbyte_pf > 1),
                    )

    # Bind 1D prologue & in-loop pointer loads + cross-MMA broadcasts to exact SliceLayouts
    for lid, ln in list(prologue_1d_loads.items()) + list(inloop_1d_loads.items()):
        _bind_1d_load_slice_layout(lid, ln, graph, node_reg_layout, node_transposed, wgmmas, lreg)

    for n in topo_nodes:
        if n.kind == "broadcast" and n.id in node_reg_layout:
            orig_ax = int(n.attrs["expanded_axis"]) if n.attrs.get("expanded_axis") is not None else 0
            lreg.get_slice((1 - orig_ax) if node_transposed.get(n.id, False) else orig_ax, node_reg_layout[n.id])

    store_nodes = [n for n in topo_nodes if n.kind == "store"]
    if not store_nodes:
        raise GluonLoweringUnsupported("Graph contains no store node")
    for sn in store_nodes:
        is_ptr_st = (not arch.supports_tma) and (not sn.attrs.get("is_descriptor")) and len(sn.shape) == 2 and bool(sn.attrs.get("ptr_param"))
        if (not sn.attrs.get("is_descriptor") and not is_ptr_st) or len(sn.shape) != 2:
            raise GluonLoweringUnsupported(f"Output store '{sn.name}' must be a 2D TensorDescriptor or 2D pointer store")
        sname = str(sn.attrs["ptr_param"]) if is_ptr_st else (sn.hbm_boundary.tensor_name if sn.hbm_boundary is not None else sn.name)
        s_sh = (int(sn.shape[0]), int(sn.shape[1]))
        st_mask = bool(sn.hbm_boundary.has_mask) if sn.hbm_boundary is not None else False
        desc_specs[sname] = GluonDescSpec(
            param_name=sname, block_shape=s_sh,
            swizzle_bytes=_pick_swizzle_bytes(None, s_sh, sn.elem_bits, is_wgmma_or_tma=arch.supports_tma),
            elem_bits=sn.elem_bits, is_pointer=is_ptr_st, has_mask=st_mask,
        )

    return inloop_loads, prologue_2d_loads, prologue_1d_loads, inloop_1d_loads, gf2_layout_vars, desc_specs, repack_fns


def _detect_gluon_subk_wgmmas(
    graph: Graph,
    loop_id: int | None,
    pipeline_plan: PipelinePlan,
    wgmmas: dict[int, _WgmmaInfo],
    inloop_loads: dict[int, _LoadBufPlan],
    prologue_2d_loads: dict[int, _LoadBufPlan],
    inloop_1d_loads: dict[int, Node],
    scratch_bridges: dict[int, _ScratchBridge],
    arch: ArchSpec,
) -> dict[int, tuple[int, tuple[int, ...], str]]:
    """Identify Hopper WGMMA & Ampere `mma_v2` nodes lowerable as Sub-K micro-pipelines (`for _ks in gl.static_range(k_sub)`).

    - Hopper WGMMA (`arch.mma_isa == "wgmma"`): pre-GEMM register ALU chain on A (`side="a"`), SMEM B.
    - Ampere `mma_v2` (`arch.mma_isa == "mma.sync"`): pre-GEMM register ALU chain on A (`side="a"`) OR B (`side="b"`),
      shrinking register pressure 2x-4x on Marlin/SwiGLU/Gated-GEMM!
    Returns `{wgmma_id: (sub_k, topo_chain_node_ids, side)}` and sets `wi.can_be_async = False`.
    """
    k_sub = int(pipeline_plan.k_sub_stages)
    if k_sub <= 1 or arch.mma_isa not in ("wgmma", "mma.sync", "mfma") or loop_id is None:
        return {}

    all_loads = {**prologue_2d_loads, **inloop_loads}
    topo_pos = {n.id: i for i, n in enumerate(graph.topo_order())}
    subk_map: dict[int, tuple[int, tuple[int, ...], str]] = {}
    claimed_chain_nodes: set[int] = set()

    for wid, wi in wgmmas.items():
        if wi.paired_k_rw is not None:
            continue
        k_atom = (
            16
            if (arch.mma_atom.name == "amd_mfma_cdna2_16x16" and wi.operand_bits == 8)
            else max(16, 256 // max(8, wi.operand_bits))
        )
        if wi.k_dim % k_sub != 0 or (wi.k_dim // k_sub) < k_atom:
            continue
        sub_k = wi.k_dim // k_sub

        # Hopper WGMMA: only A operand is register ALU; Ampere mma_v2 / AMD MFMA: either A or B can be register ALU!
        cand_sides: list[tuple[str, Edge, Edge]] = []
        if not wi.a_is_smem:
            cand_sides.append(("a", wi.a_edge, wi.b_edge))
        if wi.uses_reg_mma:
            cand_sides.append(("b", wi.b_edge, wi.a_edge))

        for side, chain_edge, partner_edge in cand_sides:
            if partner_edge.id in scratch_bridges or partner_edge.src_op not in all_loads:
                continue
            if all_loads[partner_edge.src_op].cdna2_g2r_b is not None:
                continue
            chain_src = graph.nodes[chain_edge.src_op]
            if chain_src.loop_id != loop_id or chain_src.kind not in ("elem", "cast"):
                continue

            chain: set[int] = set()
            stack = [chain_src.id]
            chain_ok = True
            has_inloop_load = False
            while stack:
                u = stack.pop()
                if u in chain:
                    continue
                if u in claimed_chain_nodes:
                    chain_ok = False
                    break
                un = graph.nodes[u]
                if un.kind not in ("elem", "cast", "broadcast"):
                    chain_ok = False
                    break
                chain.add(u)
                for ie in graph.in_edges(u):
                    if ie.is_loop_carried:
                        chain_ok = False
                        break
                    sn = graph.nodes[ie.src_op]
                    if sn.loop_id != loop_id:
                        continue
                    if sn.kind == "load":
                        if sn.id in inloop_1d_loads:
                            continue
                        if sn.id not in inloop_loads or inloop_loads[sn.id].cdna2_g2r_b is not None:
                            chain_ok = False
                            break
                        has_inloop_load = True
                    else:
                        stack.append(sn.id)
                if not chain_ok:
                    break

            if not (chain_ok and has_inloop_load and chain):
                continue

            for cid in chain:
                for oe in graph.out_edges(cid):
                    if oe.dst_op != wid and oe.dst_op not in chain:
                        chain_ok = False
                        break
                if not chain_ok:
                    break
            if not chain_ok:
                continue

            ordered_chain = tuple(sorted(chain, key=lambda x: topo_pos.get(x, x)))
            subk_map[wid] = (sub_k, ordered_chain, side)
            claimed_chain_nodes.update(chain)
            wi.can_be_async = False
            break

    return subk_map


def _analyze_lowering(
    graph: Graph,
    layout_plan: LayoutPlan,
    pipeline_plan: PipelinePlan,
    reg_profile: tuple[int, int] | None = None,
    arch: ArchSpec = H100_SPEC,
) -> _LowerContext:
    if len(graph.loops) > 1:
        raise GluonLoweringUnsupported(f"Nested/multi-loop graphs ({len(graph.loops)} loops) not yet lowered in Gluon backend")

    runtime_params, desc_params = _extract_runtime_params(graph)
    loop_id = next(iter(graph.loops.keys())) if graph.loops else None
    lb_info = (graph.attrs.get("loop_bounds") or {}).get(loop_id, {}) if loop_id is not None else {}
    loop_ivar = str(lb_info.get("ivar", f"k_{loop_id}" if loop_id is not None else ""))
    loop_lb = str(lb_info.get("lb_expr", "0"))
    loop_ub = str(lb_info.get("ub_expr", "K"))
    loop_step = int(lb_info.get("step", graph.loops[loop_id].step if loop_id is not None else 1))

    if arch.mma_isa == "mfma":
        raw_nw = max(2, int(pipeline_plan.num_warps or 4))
        num_warps = 1 << (raw_nw.bit_length() - 1)
    else:
        num_warps = max(4, (int(pipeline_plan.num_warps or 4) // 4) * 4)

    dual_wgmmas = {
        int(rw["op_id"]) for rw in layout_plan.rewrites
        if rw.get("kind") in ("wgmma_bilinear_dual", "gemm_transpose_dual") and "op_id" in rw
    }
    paired_k_by_op: dict[int, dict[str, Any]] = {}
    paired_k_rhs_edges: dict[int, dict[str, Any]] = {}
    for rw in layout_plan.rewrites:
        if rw.get("kind") == "paired_contraction_k" and "op_id" in rw:
            paired_k_by_op[int(rw["op_id"])] = rw
            if "rhs_edge" in rw:
                paired_k_rhs_edges[int(rw["rhs_edge"])] = rw

    # Reject in-loop G2R on TMA TensorDescriptors or Ampere cp.async 2D loads (G2S-only pipeline);
    # on AMD CDNA2 (`mfma`), `scope == "reg"` is supported natively (prepacked MFMA-B -> zero-LDS G2R Direct,
    # while unprepacked dynamic 2D activations automatically stage through LDS for coalesced MFMA-A reads).
    for eid, e in graph.edges.items():
        src_n = graph.nodes[e.src_op]
        if src_n.kind == "load" and src_n.loop_id is not None and (
            src_n.attrs.get("is_descriptor") or ((not arch.supports_tma) and len(src_n.shape) == 2)
        ):
            c = layout_plan.contracts.get(eid)
            if c is not None and c.scope == "reg":
                if arch.mma_isa == "mfma" and (not src_n.attrs.get("is_descriptor")):
                    continue
                raise GluonLoweringUnsupported(
                    f"In-loop G2R contract ({c.call_action}) on 2D async-copy load '{src_n.name}' "
                    "is incompatible with async_copy_global_to_shared."
                )

    topo_nodes = graph.topo_order()
    topo_pos = {n.id: idx for idx, n in enumerate(topo_nodes)}
    lreg = _LayoutRegistry(num_warps, warp_size=arch.warp_size)

    node_transposed = _propagate_transposed_orientation(graph, topo_nodes, layout_plan, dual_wgmmas)
    wgmmas = _analyze_wgmmas(graph, topo_nodes, topo_pos, layout_plan, dual_wgmmas, paired_k_by_op, loop_id, lreg, arch=arch)
    node_reg_layout, phis = _assign_reg_layouts_and_phis(graph, topo_nodes, wgmmas, node_transposed, loop_id, lreg)
    prep_ops, prep_out_edges, prep_out_depths, scratch_bridges = _analyze_prep_and_bridges(
        graph, layout_plan, pipeline_plan, wgmmas, node_transposed, node_reg_layout, paired_k_rhs_edges, lreg
    )
    inloop_loads, prologue_2d_loads, prologue_1d_loads, inloop_1d_loads, gf2_layout_vars, desc_specs, repack_fns = _analyze_loads_and_stores(
        graph, topo_nodes, layout_plan, pipeline_plan, wgmmas, node_transposed,
        node_reg_layout, scratch_bridges, prep_ops, paired_k_rhs_edges, lreg, arch=arch,
    )
    sub_k_wgmmas = _detect_gluon_subk_wgmmas(
        graph, loop_id, pipeline_plan, wgmmas, inloop_loads, prologue_2d_loads,
        inloop_1d_loads, scratch_bridges, arch,
    )
    # Derive sliced byte-level DLLs for any sub-byte load feeding a Sub-K WGMMA chain
    for wid, (sub_k, chain_ids, _side) in sub_k_wgmmas.items():
        for cid in chain_ids:
            for cie in graph.in_edges(cid):
                lb_c = inloop_loads.get(cie.src_op)
                if lb_c is not None and lb_c.subbyte_pf > 1 and sub_k not in lb_c.subbyte_subk_dll_vars:
                    pf = lb_c.subbyte_pf
                    sub_bits = (pf - 1).bit_length()
                    sub_log_sh = (lb_c.logical_shape[0], sub_k)
                    if lb_c.use_gf2_128b and lb_c.target_mma_bits is not None:
                        from laypipe.core.infer import _mma_rowcol_layout, get_mma_operand_reg_layout

                        if arch.mma_isa != "wgmma":
                            L_sub = get_mma_operand_reg_layout(
                                sub_log_sh, lb_c.target_mma_bits, arch,
                                role=lb_c.target_mma_role, m_warp=lb_c.target_mma_warps[0], n_warp=lb_c.target_mma_warps[1],
                            )
                        else:
                            n_wb = max(2, (max(1, lreg.num_warps) - 1).bit_length())
                            L_sub = _mma_rowcol_layout(
                                sub_log_sh, lb_c.target_mma_bits, n_wb,
                                is_fp8_wgmma_a=(lb_c.target_mma_bits == 8 and arch.mma_isa == "wgmma"),
                            )
                        dv = f"_f2_sdll_{lb_c.node_id}_{sub_k}"
                        lreg.defs.append((dv, _dll_expr_from_L_subbyte(L_sub, sub_log_sh, lb_c.subbyte_intra_axes)))
                        lb_c.subbyte_subk_dll_vars[sub_k] = dv
                    else:
                        # Non-prepacked sub-byte load `(BK, BN // pf)`: K is unpacked dim 0!
                        if lb_c.hbm_transpose:
                            lb_c.subbyte_subk_dll_vars[sub_k] = lreg.get_blocked((sub_log_sh[0], sub_k // pf), 8)
                        else:
                            lb_c.subbyte_subk_dll_vars[sub_k] = lreg.get_blocked((sub_k, lb_c.phys_shape[1]), 8)

    # Promote M-independent in-loop `mech3_smem_transpose_new_buf` bridges into Producer WG0 offload
    # when `prep_mode == "producer_transpose"` (eliminates Consumer scratch bridge and unlocks 2-Consumer WS!).
    producer_trans_bridges: dict[int, _ScratchBridge] = {}
    if arch.supports_ws and pipeline_plan.warp_specialize and pipeline_plan.prep_mode == "producer_transpose":
        promoted_eids: list[int] = []
        for eid, br in scratch_bridges.items():
            if br.var_name.startswith("_epi_"):
                continue
            e = graph.edges.get(eid)
            c = layout_plan.contracts.get(eid)
            if (
                e is not None
                and c is not None
                and e.src_op in inloop_loads
                and c.call_action == "mech3_smem_transpose_new_buf"
                and c.is_m_independent_bridge
                and len(graph.out_edges(e.src_op)) == 1
            ):
                producer_trans_bridges[e.src_op] = br
                inloop_loads[e.src_op].early_release = False
                inloop_loads[e.src_op].is_smem_wgmma_operand = True
                promoted_eids.append(eid)
        for eid in promoted_eids:
            del scratch_bridges[eid]

    # Detect in-place scaled accumulator pattern: `phi = phi * scale + wgmma(a, b, zeros)`
    # Eliminates a redundant second FP32 accumulator tile (~64 regs/thread) + full-tile fadd!
    scaled_acc_fusions: dict[int, tuple[int, int, int]] = {}
    for wid, wi in wgmmas.items():
        if wi.uses_reg_mma or wid in sub_k_wgmmas or (not (wi.clear_accum or wi.acc_edge is None)):
            continue
        if wi.acc_dtype != "float32":
            continue
        outs = [oe for oe in graph.out_edges(wid) if not oe.is_loop_carried]
        if len(outs) != 1:
            continue
        add_n = graph.nodes[outs[0].dst_op]
        if add_n.kind != "elem" or add_n.loop_id != loop_id:
            continue
        fops = add_n.attrs.get("fused_ops") or []
        if len(fops) != 2 or fops[0].get("op") != "arith.mulf" or fops[1].get("op") != "arith.addf":
            continue
        mul_args = fops[0].get("args", ())
        add_args = fops[1].get("args", ())
        if len(mul_args) != 2 or len(add_args) != 2:
            continue
        if not (all(a[0] == "ext" for a in mul_args)):
            continue
        i_mma = None
        if add_args[0] == ("tmp", 0) and add_args[1][0] == "ext":
            i_mma = int(add_args[1][1])
        elif add_args[1] == ("tmp", 0) and add_args[0][0] == "ext":
            i_mma = int(add_args[0][1])
        if i_mma is None:
            continue
        add_ins = graph.in_edges(add_n.id)
        if max(int(mul_args[0][1]), int(mul_args[1][1]), i_mma) >= len(add_ins):
            continue
        if add_ins[i_mma].src_op != wid:
            continue
        m0_op = add_ins[int(mul_args[0][1])].src_op
        m1_op = add_ins[int(mul_args[1][1])].src_op
        phi_op, sc_op = (m0_op, m1_op) if m0_op in phis else ((m1_op, m0_op) if m1_op in phis else (-1, -1))
        if phi_op < 0 or sc_op == wid:
            continue
        if phis[phi_op].layout_var != wi.mma_layout_var or phis[phi_op].dtype != "float32":
            continue
        if topo_pos.get(sc_op, 10**9) >= topo_pos.get(wid, -1):
            continue
        scaled_acc_fusions[wid] = (add_n.id, phi_op, sc_op)

    # Zero-overhead Ampere `cp.async` row-index folding for dynamic R=1 `paired_contraction_k` RHS loads
    # whose physical axis 0 is the contraction axis K (100% 16B-coalesced along inner col N, zero SMEM scratch!).
    # Works both for direct S2R loads AND when feeding a `mech3_smem_transpose_new_buf` scratch bridge!
    ampere_cp_async_paired_k_loads: dict[int, tuple[tuple[int, ...], int]] = {}
    ampere_hoisted_pro_a: dict[int, tuple[int, str, bool]] = {}
    if not arch.supports_tma:
        all_ld_map = {**prologue_2d_loads, **inloop_loads}
        for wi in wgmmas.values():
            if not (wi.uses_reg_mma and wi.paired_k_rw is not None):
                continue
            if wi.b_edge.src_op not in all_ld_map:
                continue
            lb = all_ld_map[wi.b_edge.src_op]
            if not lb.is_pointer or lb.param_name in repack_fns:
                continue
            need_t = (wi.b_edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
            if need_t or len(graph.out_edges(lb.node_id)) != 1:
                continue
            pk_rows = tuple(int(r) for r in wi.paired_k_rw["P_k_rows"])
            c_k = int(wi.paired_k_rw.get("c_k", 0))
            if pk_rows and (int(lb.phys_shape[0]) % (1 << len(pk_rows)) == 0):
                ampere_cp_async_paired_k_loads[lb.node_id] = (pk_rows, c_k)

        # Faithful lowering of `scope == "reg"` on prologue 2D loads (`Q` in Attention/MLA):
        # hoist `_pro_smem.load(dot_a_layout)` into the prologue before in-loop SMEM allocations
        # so Triton reclaims `_pro_smem`'s 8-16 KB SMEM (unlocking 2-CTA occupancy under A100's 83KB cliff!)
        # and eliminates redundant in-loop `ldmatrix` reloads. (`scope == "shared"` keeps `_pro_smem` live to save regs.)
        for lb in prologue_2d_loads.values():
            outs_p = graph.out_edges(lb.node_id)
            if len(outs_p) != 1:
                continue
            oe = outs_p[0]
            c_pro = layout_plan.contracts.get(oe.id)
            if c_pro is None or c_pro.scope != "reg":
                continue
            if oe.dst_op not in wgmmas or oe.id in scratch_bridges:
                continue
            wi = wgmmas[oe.dst_op]
            if wi.uses_reg_mma and wi.a_edge.id == oe.id and (not wi.a_is_smem):
                need_t = (wi.a_edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
                ampere_hoisted_pro_a[lb.node_id] = (wi.node_id, wi.dot_a_layout_var, need_t)

    ptr_params = tuple(p for p, sp in desc_specs.items() if sp.is_pointer)
    return _LowerContext(
        graph=graph, pipeline_plan=pipeline_plan, num_warps=num_warps,
        runtime_params=runtime_params, desc_params=desc_params,
        loop_id=loop_id, loop_ivar=loop_ivar, loop_lb=loop_lb, loop_ub=loop_ub, loop_step=loop_step,
        dual_wgmmas=dual_wgmmas, paired_k_by_op=paired_k_by_op, node_transposed=node_transposed,
        wgmmas=wgmmas, phis=phis, inloop_loads=inloop_loads, prologue_2d_loads=prologue_2d_loads,
        prologue_1d_loads=prologue_1d_loads, inloop_1d_loads=inloop_1d_loads, node_reg_layout=node_reg_layout, slice_cache=lreg.slice_cache,
        scratch_bridges=scratch_bridges, prep_ops=prep_ops, prep_out_edges=prep_out_edges,
        prep_out_depths=prep_out_depths, layout_defs=lreg.defs, gf2_layout_vars=gf2_layout_vars,
        desc_specs=desc_specs, repack_fns=repack_fns, reg_profile=reg_profile,
        arch=arch, pointer_params=ptr_params, sub_k_wgmmas=sub_k_wgmmas,
        producer_trans_bridges=producer_trans_bridges, scaled_acc_fusions=scaled_acc_fusions,
        ampere_cp_async_paired_k_loads=ampere_cp_async_paired_k_loads,
        ampere_hoisted_pro_a=ampere_hoisted_pro_a,
    )


# ---------------------------------------------------------------------------
# 3. Compute Body, Prologue & Epilogue Emitters (Shared by All Pipeline Modes)
# ---------------------------------------------------------------------------

def _smem_slot_load_expr(
    ctx: _LowerContext,
    lb: _LoadBufPlan,
    slot_expr: str,
    target_layout_var: str,
    *,
    need_transpose: bool,
) -> str:
    if lb.cdna2_g2r_b is not None:
        # CDNA2 G2R Direct: `slot_expr` is already the in-register tensor in `dot_b_layout_var` (zero LDS!)
        return (
            slot_expr
            if target_layout_var == lb.cdna2_g2r_b.dot_b_layout_var
            else f"gl.convert_layout({slot_expr}, {target_layout_var})"
        )
    if lb.use_gf2_128b:
        f2_var = ctx.gf2_layout_vars[lb.node_id]
        r_sh = lb.subbyte_byte_shape if (lb.subbyte_pf > 1 and lb.subbyte_byte_shape[0] > 0) else lb.phys_shape
        reinterp = f"{slot_expr}._reinterpret({_gl_dtype(lb.dtype)}, [{r_sh[0]}, {r_sh[1]}], {f2_var})"
        return f"{reinterp}.permute((1, 0)).load({target_layout_var})" if need_transpose else f"{reinterp}.load({target_layout_var})"
    return f"{slot_expr}.permute((1, 0)).load({target_layout_var})" if need_transpose else f"{slot_expr}.load({target_layout_var})"


def _wgmma_smem_operand_expr(lb: _LoadBufPlan, slot_expr: str, edge: Edge, wi: _WgmmaInfo) -> str:
    need_perm = (edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
    return f"{slot_expr}.permute((1, 0))" if need_perm else slot_expr


def _emit_prologue_1d(
    ctx: _LowerContext,
    indent: str,
    *,
    m_row_offset: str | None = None,
    m_split_full: int = 0,
) -> tuple[list[str], dict[int, str]]:
    """Emit prologue 1D scale/bias loads (and any prologue 1D casts)."""
    lines: list[str] = []
    var_of: dict[int, str] = {}
    for lid, ln in ctx.prologue_1d_loads.items():
        pname = str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
        base = str(ln.attrs.get("ptr_base_expr", "0"))
        n_elem = int(ln.shape[0])
        is_m_split = bool(m_row_offset and m_split_full > 0 and n_elem == m_split_full)
        eff_n = (m_split_full // 2) if is_m_split else n_elem
        sl_var = ctx.node_reg_layout[lid]
        vname = f"_v{lid}"
        off_parts = []
        if base != "0":
            off_parts.append(f"({base})")
        if is_m_split:
            off_parts.append(f"({m_row_offset})")
        off_parts.append(f"gl.arange(0, {eff_n}, layout={sl_var})")
        addr = f"{pname} + " + " + ".join(off_parts)
        lines.append(f"{indent}{vname} = gl.load({addr})")
        var_of[lid] = vname
        for oe in ctx.graph.out_edges(lid):
            dn = ctx.graph.nodes[oe.dst_op]
            if dn.kind == "cast" and dn.loop_id is None:
                cv = f"_v{dn.id}"
                lines.append(f"{indent}{cv} = {vname}.to({_gl_dtype(dn.dtype)})")
                var_of[dn.id] = cv
    # Handle loop-invariant prologue broadcasts hoisted out of scf.for (e.g. Triton HIP LICM on `sc[None, :]`)
    for n in ctx.graph.topo_order():
        if n.loop_id is None and n.kind == "broadcast" and n.id not in var_of:
            ins = ctx.graph.in_edges(n.id)
            if len(ins) == 1 and ins[0].src_op in var_of:
                bv = f"_v{n.id}"
                lines.append(f"{indent}{bv} = {_emit_broadcast_expr(ctx, n, ins[0].src_op, var_of[ins[0].src_op])}")
                var_of[n.id] = bv
    return lines, var_of


def _emit_prologue_2d(ctx: _LowerContext, indent: str) -> tuple[list[str], dict[int, str]]:
    """Emit one-shot 2D prologue TMA loads (e.g., `Q` / `Q_pe` in FlashAttention & MLA) into SMEM."""
    if not ctx.prologue_2d_loads:
        return [], {}
    lines: list[str] = []
    slot_map: dict[int, str] = {}
    tot_bytes = sum(lb.tile_bytes for lb in ctx.prologue_2d_loads.values())
    for lb in ctx.prologue_2d_loads.values():
        lines.append(
            f"{indent}_pro_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
            f"swizzle_byte_width={lb.swizzle_bytes}, element_bitwidth={lb.elem_bits}, rank=2, transposed=False)"
        )
        lines.append(
            f"{indent}_pro_smem_{lb.node_id} = gl.allocate_shared_memory("
            f"{_gl_dtype(lb.dtype)}, [{lb.phys_shape[0]}, {lb.phys_shape[1]}], _pro_sl_{lb.node_id})"
        )
        slot_map[lb.node_id] = f"_pro_smem_{lb.node_id}"
    lines.extend([
        f"{indent}_pro_bar = mbarrier.allocate_mbarrier(batch=1)",
        f"{indent}mbarrier.init(_pro_bar.index(0), count=1)",
        f"{indent}mbarrier.expect(_pro_bar.index(0), {tot_bytes})",
    ])
    for lb in ctx.prologue_2d_loads.values():
        lines.append(
            f"{indent}tma.async_copy_global_to_shared({lb.param_name}, [{', '.join(lb.phys_coords)}], _pro_bar.index(0), _pro_smem_{lb.node_id})"
        )
    lines.extend([f"{indent}mbarrier.wait(_pro_bar.index(0), 0)", f"{indent}mbarrier.invalidate(_pro_bar.index(0))"])
    return lines, slot_map


def _emit_phi_inits(ctx: _LowerContext, pro_vars: dict[int, str], indent: str) -> list[str]:
    """Initialize all loop-carried `phi` registers (2D accumulators and 1D softmax states)."""
    lines: list[str] = []
    for p in ctx.phis.values():
        if p.init_edge is not None and p.init_edge.src_op in pro_vars:
            lines.append(f"{indent}{p.var_name} = {pro_vars[p.init_edge.src_op]}")
            continue
        sh_str = f"({p.shape[0]},)" if len(p.shape) == 1 else f"({p.shape[0]}, {p.shape[1]})"
        iv = 0.0 if p.init_val is None else p.init_val
        if iv == 0.0:
            lines.append(f"{indent}{p.var_name} = gl.zeros({sh_str}, dtype={_gl_dtype(p.dtype)}, layout={p.layout_var})")
        else:
            lines.append(f"{indent}{p.var_name} = gl.full({sh_str}, {_format_const(iv)}, dtype={_gl_dtype(p.dtype)}, layout={p.layout_var})")
    return lines


def _emit_broadcast_expr(ctx: _LowerContext, node: Node, src_node_id: int, src_expr: str) -> str:
    """Emit `[:, None]` or `[None, :]` with automatic `gl.convert_layout` if `SliceLayout` parents differ (`BK != D`)."""
    orig_ax = int(node.attrs["expanded_axis"]) if node.attrs.get("expanded_axis") is not None else 0
    eff_ax = (1 - orig_ax) if ctx.node_transposed.get(node.id, False) else orig_ax
    dst_2d_lv = ctx.node_reg_layout.get(node.id)
    src_lv = ctx.node_reg_layout.get(src_node_id)
    use_expr = src_expr
    if dst_2d_lv is not None:
        want_sl = ctx.slice_cache.get((eff_ax, dst_2d_lv))
        if want_sl is not None and src_lv is not None and src_lv != want_sl:
            use_expr = f"gl.convert_layout({src_expr}, {want_sl})"
    return f"{use_expr}[:, None]" if eff_ax == 1 else f"{use_expr}[None, :]"


def _emit_epilogue(
    ctx: _LowerContext,
    phi_vars: dict[int, str],
    pro_vars: dict[int, str],
    indent: str,
    *,
    m_row_offset: str | None = None,
    m_split_full: int = 0,
    reuse_smem_by_key: dict[tuple[tuple[int, int], str, int], str] | None = None,
) -> list[str]:
    """Emit epilogue elem/cast/broadcast/reduce/store sequence with hoisted transpose at TMA store."""
    lines: list[str] = []
    val_of: dict[int, str] = dict(pro_vars)
    for pid, pvar in phi_vars.items():
        val_of[pid] = pvar
        pinfo = ctx.phis.get(pid)
        if pinfo is not None and pinfo.back_edge is not None:
            val_of[pinfo.back_edge.src_op] = pvar

    epi_smem_cache: dict[tuple[tuple[int, int], str, int], str] = dict(reuse_smem_by_key or {})
    epi_br_cache: dict[int, str] = {}

    for n in ctx.graph.topo_order():
        if n.loop_id is not None or n.id in val_of or n.kind in ("load", "phi", "wgmma", "mma"):
            continue
        ins = ctx.graph.in_edges(n.id)
        if n.kind == "store":
            ie = ins[0]
            sname = str(n.attrs["ptr_param"]) if ((not ctx.arch.supports_tma) and n.attrs.get("ptr_param")) else (
                n.hbm_boundary.tensor_name if n.hbm_boundary is not None else n.name
            )
            spec = ctx.desc_specs[sname]
            raw_coords = tuple(str(x) for x in n.attrs.get("coord_exprs", ("0", "0")))
            is_m_split_st = bool(m_row_offset and m_split_full > 0 and int(n.shape[0]) == m_split_full)
            st_shape = (m_split_full // 2, int(spec.block_shape[1])) if is_m_split_st else tuple(spec.block_shape)
            coords = (f"({raw_coords[0]}) + ({m_row_offset})", raw_coords[1]) if is_m_split_st else raw_coords
            src_v = val_of[ie.src_op]
            store_val = f"gl.permute({src_v}, (1, 0))" if ctx.node_transposed.get(ie.src_op, False) else src_v
            if spec.is_pointer:
                bh, bw = int(st_shape[0]), int(st_shape[1])
                idx = len(epi_smem_cache)
                blk_v = f"_epi_blk_{idx}"
                epi_smem_cache[(st_shape, n.dtype, idx)] = blk_v
                epi_blk_expr = (
                    _cdna_blocked_layout_expr((bh, bw), spec.elem_bits, ctx.num_warps)
                    if ctx.arch.mma_isa == "mfma"
                    else _ampere_blocked_layout_expr((bh, bw), spec.elem_bits, ctx.num_warps)
                )
                lines.append(f"{indent}{blk_v}: gl.constexpr = {epi_blk_expr}")
                lines.append(f"{indent}_st_v_{idx} = gl.convert_layout({store_val}, {blk_v})")
                b_off = str(n.attrs.get("ptr_batch_offset", "0"))
                base_ptr = f"({sname} + ({b_off}))" if b_off != "0" else sname
                lines.append(f"{indent}_st_r_{idx} = ({coords[0]}) + gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
                lines.append(f"{indent}_st_c_{idx} = ({coords[1]}) + gl.arange(0, {bw}, layout=gl.SliceLayout(0, {blk_v}))")
                lines.append(
                    f"{indent}_st_p_{idx} = {base_ptr} + _st_r_{idx}[:, None] * _lp_s0_{sname} + _st_c_{idx}[None, :] * _lp_s1_{sname}"
                )
                if spec.has_mask:
                    lines.append(
                        f"{indent}_st_m_{idx} = (_st_r_{idx}[:, None] < _lp_d0_{sname}) & (_st_c_{idx}[None, :] < _lp_d1_{sname})"
                    )
                    lines.append(f"{indent}gl.store(_st_p_{idx}, _st_v_{idx}, mask=_st_m_{idx})")
                else:
                    lines.append(f"{indent}gl.store(_st_p_{idx}, _st_v_{idx})")
                continue
            s_key = (st_shape, n.dtype, spec.swizzle_bytes)
            if s_key not in epi_smem_cache:
                idx = len(epi_smem_cache)
                sl_v, sm_v = f"_epi_sl{idx}", f"_epi_smem{idx}"
                lines.append(
                    f"{indent}{sl_v}: gl.constexpr = gl.NVMMASharedLayout("
                    f"swizzle_byte_width={spec.swizzle_bytes}, element_bitwidth={spec.elem_bits}, rank=2, transposed=False)"
                )
                lines.append(
                    f"{indent}{sm_v} = gl.allocate_shared_memory({_gl_dtype(n.dtype)}, [{st_shape[0]}, {st_shape[1]}], {sl_v})"
                )
                epi_smem_cache[s_key] = sm_v
            sm_v = epi_smem_cache[s_key]
            lines.extend([
                f"{indent}{sm_v}.store({store_val})",
                f"{indent}hopper.fence_async_shared()",
                f"{indent}tma.async_copy_shared_to_global({sname}, [{', '.join(coords)}], {sm_v})",
                f"{indent}tma.store_wait(0)",
            ])
            continue

        in_exprs: list[str] = []
        for ie in ins:
            sv = val_of[ie.src_op]
            if ie.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[ie.id]
                if ie.id not in epi_br_cache:
                    if ctx.arch.supports_tma:
                        sl_e = f"gl.NVMMASharedLayout(swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={ie.elem_bits}, rank=2, transposed=False)"
                    elif ctx.arch.mma_isa == "mfma":
                        sl_e = _cdna_swizzled_shared_expr(None, br.shape, ie.elem_bits, use_gf2_128b=False)
                    else:
                        sl_e = _ampere_swizzled_shared_expr(None, br.shape, ie.elem_bits, use_gf2_128b=False)
                    lines.append(f"{indent}{br.var_name}_sl: gl.constexpr = {sl_e}")
                    lines.append(
                        f"{indent}{br.var_name} = gl.allocate_shared_memory({_gl_dtype(br.dtype)}, [{br.shape[0]}, {br.shape[1]}], {br.var_name}_sl)"
                    )
                    epi_br_cache[ie.id] = br.var_name
                bv = f"_v_br_{ie.id}"
                if ctx.arch.mma_isa == "mfma" and (not ctx.node_transposed.get(ie.src_op, False)):
                    lines.append(f"{indent}{br.var_name}.store({sv})")
                else:
                    lines.append(f"{indent}{br.var_name}.store(gl.permute({sv}, (1, 0)))")
                lines.append(f"{indent}gl.barrier()")
                lines.append(f"{indent}{bv} = {br.var_name}.load({ctx.node_reg_layout[n.id]})")
                in_exprs.append(bv)
            else:
                in_exprs.append(sv)

        out_v = f"_v{n.id}"
        if n.kind == "cast":
            lines.append(f"{indent}{out_v} = {in_exprs[0]}.to({_gl_dtype(n.dtype)})")
        elif n.kind == "broadcast":
            lines.append(f"{indent}{out_v} = {_emit_broadcast_expr(ctx, n, ins[0].src_op, in_exprs[0])}")
        elif n.kind == "reduce":
            lines.append(f"{indent}{out_v} = gl.{n.attrs.get('reduce_type', 'sum')}({in_exprs[0]}, axis={int(n.attrs.get('axis', 1))})")
        elif n.kind == "elem":
            cm = n.attrs.get("causal_mask")
            if cm is not None:
                if skip_causal_mask:
                    lines.append(f"{indent}{out_v} = {in_exprs[0]}")
                else:
                    row_d = int(m_row_dim) if m_row_dim is not None else int(cm["row_dim"])
                    col_d = int(cm["col_dim"])
                    q_base = str(cm["q_base_expr"])
                    q_off = f"(({q_base}) + ({m_row_offset}))" if m_row_offset is not None else q_base
                    k_val = f"(({ctx.loop_lb}) + ({k_iter_expr}) * {ctx.loop_step})" if ctx.loop_lb != "0" else f"(({k_iter_expr}) * {ctx.loop_step})"
                    k_off = _subst_ivar(str(cm["k_base_expr"]), ctx.loop_ivar, k_val)
                    q_v, k_v = f"_{vp}cm_q_{n.id}", f"_{vp}cm_k_{n.id}"
                    if causal_guard_var is not None:
                        lines.append(f"{indent}{out_v} = {in_exprs[0]}")
                        lines.append(f"{indent}if {k_iter_expr} >= {causal_guard_var}:")
                        gi = indent + "    "
                        lines.append(f"{gi}{q_v} = ({q_off}) + gl.arange(0, {row_d}, layout=gl.SliceLayout(1, {dst_lv}))")
                        lines.append(f"{gi}{k_v} = ({k_off}) + gl.arange(0, {col_d}, layout=gl.SliceLayout(0, {dst_lv}))")
                        lines.append(
                            f"{gi}{out_v} = gl.where({q_v}[:, None] {cm['cmp']} {k_v}[None, :], "
                            f"{out_v}, {_format_const(cm['mask_val'])})"
                        )
                    else:
                        lines.append(f"{indent}{q_v} = ({q_off}) + gl.arange(0, {row_d}, layout=gl.SliceLayout(1, {dst_lv}))")
                        lines.append(f"{indent}{k_v} = ({k_off}) + gl.arange(0, {col_d}, layout=gl.SliceLayout(0, {dst_lv}))")
                        lines.append(
                            f"{indent}{out_v} = gl.where({q_v}[:, None] {cm['cmp']} {k_v}[None, :], "
                            f"{in_exprs[0]}, {_format_const(cm['mask_val'])})"
                        )
            else:
                lines.extend(_emit_elem_node_lines(n, in_exprs, out_v, indent))
        else:
            raise GluonLoweringUnsupported(f"Unsupported epilogue node kind: {n.kind} ({n.name})")
        val_of[n.id] = out_v

    return lines


def _scheduled_inloop_nodes(
    ctx: _LowerContext,
    skip_nodes: set[int] = frozenset(),
) -> list[Node]:
    """Return the exact dependency-safe execution order of in-loop compute nodes honoring `PipelinePlan.orders`."""
    subk_chain_skip: set[int] = set()
    for _, chain_ids, _ in ctx.sub_k_wgmmas.values():
        subk_chain_skip.update(chain_ids)
    eff_skip = set(skip_nodes) | subk_chain_skip
    raw_inloop = [
        n for n in ctx.graph.topo_order()
        if n.loop_id == ctx.loop_id and n.kind not in ("load", "phi") and n.id not in eff_skip
    ]
    orders = ctx.pipeline_plan.orders
    if not (orders and len(raw_inloop) > 1):
        return raw_inloop

    inloop_ids = {n.id for n in raw_inloop}
    topo_idx = {n.id: i for i, n in enumerate(raw_inloop)}
    indeg = {n.id: 0 for n in raw_inloop}
    adj: dict[int, list[int]] = {n.id: [] for n in raw_inloop}
    for n in raw_inloop:
        for ie in ctx.graph.in_edges(n.id):
            if (not ie.is_loop_carried) and ie.src_op in inloop_ids and ie.src_op != n.id:
                adj[ie.src_op].append(n.id)
                indeg[n.id] += 1
    ready = [nid for nid, d in indeg.items() if d == 0]
    out: list[Node] = []
    while ready:
        ready.sort(key=lambda nid: (orders.get(nid, 10**6), topo_idx[nid]))
        u = ready.pop(0)
        out.append(ctx.graph.nodes[u])
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return out


def _scheduled_load_use_positions(
    ctx: _LowerContext,
    sched_nodes: list[Node],
) -> dict[int, list[tuple[int, int]]]:
    """Map each in-loop load node ID -> sorted list of `(sched_pos, consumer_node_id)` in actual execution order."""
    pos_by_nid = {n.id: idx for idx, n in enumerate(sched_nodes)}
    # Map Sub-K chain nodes to their owning WGMMA's scheduled position
    chain_owner: dict[int, int] = {}
    for wid, (_, chain_ids, _) in ctx.sub_k_wgmmas.items():
        for cid in chain_ids:
            chain_owner[cid] = wid
    uses: dict[int, list[tuple[int, int]]] = {}
    for lid in ctx.inloop_loads:
        ul: list[tuple[int, int]] = []
        for oe in ctx.graph.out_edges(lid):
            eff_dst = chain_owner.get(oe.dst_op, oe.dst_op)
            if eff_dst in pos_by_nid:
                ul.append((pos_by_nid[eff_dst], eff_dst))
        ul.sort(key=lambda x: x[0])
        uses[lid] = ul
    return uses


def _emit_inloop_1d_load_expr(
    ctx: _LowerContext,
    ln: Node,
    *,
    k_iter_expr: str = "_ki",
    m_row_offset: str | None = None,
    m_row_dim: int | None = None,
) -> str:
    """Emit an in-loop 1D vector or 0D scalar pointer load (e.g. Marlin groupwise `S`, DeepSeek-V3 `Sa`/`Sb`)."""
    pname = str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
    k_val = (
        f"(({ctx.loop_lb}) + ({k_iter_expr}) * {ctx.loop_step})"
        if ctx.loop_lb != "0"
        else f"(({k_iter_expr}) * {ctx.loop_step})"
    )
    base = _subst_ivar(str(ln.attrs.get("ptr_base_expr", "0")), ctx.loop_ivar, k_val)
    if len(ln.shape) == 0 or ln.attrs.get("is_scalar"):
        return f"gl.load({pname} + ({base}))" if base != "0" else f"gl.load({pname})"
    n_elem = int(ln.shape[0])
    stride_e = _subst_ivar(str(ln.attrs.get("ptr_elem_stride_expr", "1")), ctx.loop_ivar, k_val)
    is_m_split = bool(
        m_row_offset is not None
        and m_row_dim is not None
        and n_elem == int(m_row_dim) * 2
        and int(ln.attrs.get("_bcast_orig_ax", 0)) == 1
    )
    eff_n = int(m_row_dim) if is_m_split else n_elem
    sl_var = ctx.node_reg_layout[ln.id]
    rng = f"gl.arange(0, {eff_n}, layout={sl_var})"
    if is_m_split:
        rng = f"(({m_row_offset}) + {rng})"
    rng_term = rng if stride_e == "1" else f"({rng} * ({stride_e}))"
    parts = [f"({base})"] if base != "0" else []
    parts.append(rng_term)
    return f"gl.load({pname} + " + " + ".join(parts) + ")"


def _emit_inloop_compute_body(
    ctx: _LowerContext,
    *,
    indent: str,
    pro_vars: dict[int, str],
    slot_expr_for_load: dict[int, str],
    wait_before_load: dict[int, list[str]] | None = None,
    arrive_after_reg_load: dict[int, list[str]] | None = None,
    prep_out_slot_expr: dict[int, str] | None = None,
    prep_out_wait: dict[int, list[str]] | None = None,
    is_async_wgmma: bool = True,
    skip_nodes: set[int] = frozenset(),
    only_nodes: set[int] | None = None,
    initial_val_of: dict[int, str] | None = None,
    force_async_wgmmas: set[int] = frozenset(),
    var_prefix: str = "",
    skip_causal_mask: bool = False,
    causal_guard_var: str | None = None,
    k_iter_expr: str = "_ki",
    m_row_offset: str | None = None,
    m_row_dim: int | None = None,
    before_node: dict[int, list[str]] | None = None,
    after_node: dict[int, list[str]] | None = None,
) -> tuple[list[str], dict[int, str]]:
    """Emit the Consumer in-loop DAG (S2R loads, Early_Release, Sub-K micro-pipelines, reduce/elem/cast/bcast, WGMMAs)."""
    lines: list[str] = []
    val_of: dict[int, str] = {**pro_vars, **{pid: p.var_name for pid, p in ctx.phis.items()}}
    if initial_val_of:
        val_of.update(initial_val_of)
    all_loads: dict[int, _LoadBufPlan] = {**ctx.prologue_2d_loads, **ctx.inloop_loads}
    waited_loads: set[int] = set()
    waited_prep_outs: set[int] = set()
    cdna2_smem_a_cse: dict[tuple[int, str, str, bool], str] = {}

    reg_uses_rem = {
        lid: sum(1 for oe in ctx.graph.out_edges(lid) if oe.dst_op not in skip_nodes and (only_nodes is None or oe.dst_op in only_nodes))
        for lid, lb in ctx.inloop_loads.items()
        if lb.early_release and not lb.is_raw_prep_buf
    }

    def _ensure_load_waited(lid: int) -> None:
        if wait_before_load and lid in wait_before_load and lid not in waited_loads:
            lines.extend(wait_before_load[lid])
            waited_loads.add(lid)

    def _maybe_early_release(lid: int) -> None:
        if arrive_after_reg_load and lid in arrive_after_reg_load and lid in reg_uses_rem:
            reg_uses_rem[lid] -= 1
            if reg_uses_rem[lid] <= 0:
                lines.extend(arrive_after_reg_load[lid])

    prep_out_by_eid = {e.id: e for e in ctx.prep_out_edges}
    inloop_nodes = _scheduled_inloop_nodes(ctx, skip_nodes)
    if only_nodes is not None:
        inloop_nodes = [nd for nd in inloop_nodes if nd.id in only_nodes]
    # Only activate scaled-accumulator fusions whose scale op is actually scheduled BEFORE the WGMMA
    sched_pos = {nd.id: idx for idx, nd in enumerate(inloop_nodes)}
    active_scaled_acc: dict[int, tuple[int, int, int]] = {
        wid: (add_id, phi_id, sc_id)
        for wid, (add_id, phi_id, sc_id) in ctx.scaled_acc_fusions.items()
        if wid in sched_pos and add_id in sched_pos and (sc_id in val_of or sched_pos.get(sc_id, -1) < sched_pos[wid])
    }
    fused_add_to_wgmma: dict[int, int] = {add_id: wid for wid, (add_id, _, _) in active_scaled_acc.items()}
    vp = var_prefix

    # Lazily emit any in-loop 1D/0D pointer loads (groupwise / blockwise scales) on first consumption
    def _resolve_val_or_1d_load(src_id: int, cur_ind: str) -> str:
        if src_id not in val_of and src_id in ctx.inloop_1d_loads:
            ln = ctx.inloop_1d_loads[src_id]
            v1d = f"_{vp}ld1d_{src_id}"
            if src_id in slot_expr_for_load and m_row_offset is None and src_id in ctx.node_reg_layout:
                lines.append(f"{cur_ind}{v1d} = {slot_expr_for_load[src_id]}.load({ctx.node_reg_layout[src_id]})")
            else:
                lines.append(
                    f"{cur_ind}{v1d} = {_emit_inloop_1d_load_expr(ctx, ln, k_iter_expr=k_iter_expr, m_row_offset=m_row_offset, m_row_dim=m_row_dim)}"
                )
            val_of[src_id] = v1d
        return val_of[src_id]

    for n in inloop_nodes:
        if n.id in fused_add_to_wgmma:
            wid_src = fused_add_to_wgmma[n.id]
            val_of[n.id] = val_of[wid_src]
            if after_node and n.id in after_node:
                lines.extend(after_node[n.id])
            continue
        if before_node and n.id in before_node:
            lines.extend(before_node[n.id])
        ins = ctx.graph.in_edges(n.id)
        if n.kind in ("wgmma", "mma") and n.id in ctx.sub_k_wgmmas:
            wi = ctx.wgmmas[n.id]
            sub_k, chain_ids, side = ctx.sub_k_wgmmas[n.id]
            k_sub = wi.k_dim // sub_k
            chain_edge = wi.a_edge if side == "a" else wi.b_edge
            partner_edge = wi.b_edge if side == "a" else wi.a_edge

            # Wait for every in-loop load feeding the pre-GEMM chain + partner operand BEFORE the Sub-K loop
            chain_load_ids: list[int] = []
            for cid in chain_ids:
                for cie in ctx.graph.in_edges(cid):
                    if cie.src_op in ctx.inloop_loads:
                        _ensure_load_waited(cie.src_op)
                        chain_load_ids.append(cie.src_op)
                    elif cie.src_op in ctx.inloop_1d_loads:
                        _resolve_val_or_1d_load(cie.src_op, indent)
            if partner_edge.src_op in ctx.inloop_loads:
                _ensure_load_waited(partner_edge.src_op)

            acc_in = (
                f"gl.zeros(({wi.m_dim}, {wi.n_dim}), dtype={_gl_dtype(wi.acc_dtype)}, layout={wi.mma_layout_var})"
                if (wi.clear_accum or wi.acc_edge is None)
                else val_of[wi.acc_edge.src_op]
            )
            acc_w = f"_acc_subk_{n.id}"
            if wi.uses_reg_mma:
                lines.append(f"{indent}{acc_w} = {acc_in}")
            else:
                lines.append(f"{indent}{acc_w} = hopper.warpgroup_mma_init({acc_in})")
            lines.append(f"{indent}for _ks in gl.static_range({k_sub}):")
            si = indent + "    "
            sub_val: dict[int, str] = dict(val_of)
            for cid in chain_ids:
                cn = ctx.graph.nodes[cid]
                c_dst_lv = ctx.node_reg_layout[cid]
                c_in_exprs: list[str] = []
                # Determine which axis of `eff_sh(cid)` is the contraction axis K
                c_flip = (chain_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(cid, False) ^ wi.is_dual
                k_ax_eff = (0 if c_flip else 1) if side == "a" else (1 if c_flip else 0)
                c_subbyte_post_t = False
                c_subbyte_log_sh: tuple[int, int] = (0, 0)
                c_subbyte_intra: tuple[tuple[int, int], ...] = ()
                for cie in ctx.graph.in_edges(cid):
                    if cie.src_op in all_loads:
                        lb = all_loads[cie.src_op]
                        need_t = (cie.view_perm == (1, 0)) ^ lb.hbm_transpose ^ ctx.node_transposed.get(cid, False)
                        s_base = slot_expr_for_load[lb.node_id]
                        if lb.use_gf2_128b:
                            f2_var = ctx.gf2_layout_vars[lb.node_id]
                            r_sh = lb.subbyte_byte_shape if (lb.subbyte_pf > 1 and lb.subbyte_byte_shape[0] > 0) else lb.phys_shape
                            desc_e = f"{s_base}._reinterpret({_gl_dtype(lb.dtype)}, [{r_sh[0]}, {r_sh[1]}], {f2_var})"
                        else:
                            desc_e = s_base
                        if lb.subbyte_pf > 1:
                            # Sub-byte SMEM is packed along its intra-byte axes: NEVER transpose BEFORE unpacking!
                            load_lv = lb.subbyte_subk_dll_vars[sub_k]
                            c_subbyte_intra = lb.subbyte_intra_axes
                            if need_t:
                                # Physical SMEM is `(BK, BN // pf)`: K is unpacked dim `1 - k_ax_eff` (dim 0)!
                                k_phys = 1 - k_ax_eff
                                ld_expr = f"{desc_e}.slice(_ks * {sub_k}, {sub_k}, dim={k_phys}).load({load_lv})"
                                c_subbyte_post_t = True
                                c_subbyte_log_sh = (sub_k, lb.logical_shape[1]) if k_phys == 0 else (lb.logical_shape[0], sub_k)
                            else:
                                n_col_intra = sum(1 for ax, _ in lb.subbyte_intra_axes if ax == 1)
                                sl_k = sub_k >> n_col_intra
                                ld_expr = f"{desc_e}.slice(_ks * {sl_k}, {sl_k}, dim={k_ax_eff}).load({load_lv})"
                                c_subbyte_post_t = False
                                c_subbyte_log_sh = (lb.logical_shape[0], sub_k)
                        else:
                            # Always `.permute((1, 0))` BEFORE `.slice(..., dim=k_ax_eff)` — Gluon's `memdesc_trans`
                            # rejects transposing an already-sliced `SharedLinearLayout`!
                            if need_t:
                                ld_expr = f"{desc_e}.permute((1, 0)).slice(_ks * {sub_k}, {sub_k}, dim={k_ax_eff}).load({c_dst_lv})"
                            else:
                                ld_expr = f"{desc_e}.slice(_ks * {sub_k}, {sub_k}, dim={k_ax_eff}).load({c_dst_lv})"
                        rv = f"_sub_ld_{cie.id}"
                        lines.append(f"{si}{rv} = {ld_expr}")
                        c_in_exprs.append(rv)
                    else:
                        c_in_exprs.append(sub_val[cie.src_op])
                cov = f"_sub_v{cid}"
                if cn.kind == "cast" and cn.attrs.get("subbyte_unpack"):
                    sb_u = cn.attrs["subbyte_unpack"]
                    lines.extend(_emit_subbyte_unpack_lines(
                        c_in_exprs[0], cov, sb_u, c_subbyte_log_sh, cn.dtype, c_dst_lv, si,
                        post_transpose=c_subbyte_post_t, intra_axes=c_subbyte_intra,
                    ))
                elif cn.kind == "cast":
                    lines.append(f"{si}{cov} = {c_in_exprs[0]}.to({_gl_dtype(cn.dtype)})")
                elif cn.kind == "broadcast":
                    lines.append(f"{si}{cov} = {_emit_broadcast_expr(ctx, cn, ctx.graph.in_edges(cid)[0].src_op, c_in_exprs[0])}")
                elif cn.kind == "elem":
                    lines.extend(_emit_elem_node_lines(cn, c_in_exprs, cov, si))
                else:
                    raise GluonLoweringUnsupported(f"Unsupported Sub-K chain node: {cn.kind}")
                sub_val[cid] = cov

            chain_sub = sub_val[chain_edge.src_op]
            want_chain_lv = wi.dot_a_layout_var if side == "a" else wi.dot_b_layout_var
            if ctx.node_reg_layout.get(chain_edge.src_op) != want_chain_lv:
                need_tc = (chain_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(chain_edge.src_op, False) ^ wi.is_dual
                c_t = f"gl.permute({chain_sub}, (1, 0))" if need_tc else chain_sub
                lines.append(f"{si}_wc_sub_{n.id} = gl.convert_layout({c_t}, {want_chain_lv})")
                chain_sub = f"_wc_sub_{n.id}"

            lb_p = all_loads[partner_edge.src_op]
            need_perm_p = (partner_edge.view_perm == (1, 0)) ^ lb_p.hbm_transpose ^ wi.is_dual
            p_k_eff = 0 if side == "a" else 1
            p_base = slot_expr_for_load[lb_p.node_id]
            if lb_p.use_gf2_128b:
                f2_p = ctx.gf2_layout_vars[lb_p.node_id]
                p_desc = f"{p_base}._reinterpret({_gl_dtype(lb_p.dtype)}, [{lb_p.phys_shape[0]}, {lb_p.phys_shape[1]}], {f2_p})"
            else:
                p_desc = p_base

            if wi.uses_reg_mma:
                partner_lv = wi.dot_b_layout_var if side == "a" else wi.dot_a_layout_var
                p_sl = (
                    f"{p_desc}.permute((1, 0)).slice(_ks * {sub_k}, {sub_k}, dim={p_k_eff})"
                    if need_perm_p
                    else f"{p_desc}.slice(_ks * {sub_k}, {sub_k}, dim={p_k_eff})"
                )
                p_var = f"_wp_sub_{n.id}"
                lines.append(f"{si}{p_var} = {p_sl}.load({partner_lv})")
                a_sub, b_sub = (chain_sub, p_var) if side == "a" else (p_var, chain_sub)
                mma_call = "cdna3.mfma" if wi.use_amd_mfma else "ampere.mma_v2"
                lines.append(f"{si}{acc_w} = {mma_call}({a_sub}, {b_sub}, {acc_w})")
                out_v = acc_w
            else:
                p_k_phys = (1 if need_perm_p else 0) if side == "a" else (0 if need_perm_p else 1)
                b_sl = f"{p_desc}.slice(_ks * {sub_k}, {sub_k}, dim={p_k_phys})"
                b_sub = f"{b_sl}.permute((1, 0))" if need_perm_p else b_sl
                # `chain_sub` is a register operand (RS-WGMMA): keep synchronous per sub-K slice
                # so LLVM/ptxas cannot clobber `_ks` operand registers with `_ks+1` values.
                lines.append(f"{si}{acc_w} = hopper.warpgroup_mma({chain_sub}, {b_sub}, {acc_w}, is_async=False)")
                out_v = acc_w

            for clid in chain_load_ids:
                _maybe_early_release(clid)
            if wi.uses_reg_mma and partner_edge.src_op in ctx.inloop_loads:
                _maybe_early_release(partner_edge.src_op)
            val_of[n.id] = out_v
            if after_node and n.id in after_node:
                lines.extend(after_node[n.id])
            continue

        if n.kind in ("wgmma", "mma"):
            wi = ctx.wgmmas[n.id]

            def _wait_op_edge(op_edge: Edge) -> None:
                if op_edge.id in prep_out_by_eid and prep_out_wait and op_edge.id not in waited_prep_outs:
                    lines.extend(prep_out_wait[op_edge.id])
                    waited_prep_outs.add(op_edge.id)
                elif op_edge.src_op in ctx.inloop_loads:
                    _ensure_load_waited(op_edge.src_op)

            # Wait on A operand first so `a_expr` layout conversion & `_sc_acc` scaling overlap
            # with Producer's B-operand TMA/transpose delivery!
            _wait_op_edge(wi.a_edge)

            # Resolve A operand (RS register tensor OR SS SMEM descriptor)
            if wi.a_edge.id in prep_out_by_eid and prep_out_slot_expr:
                p_slot = prep_out_slot_expr[wi.a_edge.id]
                if wi.a_is_smem:
                    a_expr = p_slot
                else:
                    a_expr = f"_{vp}wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = {p_slot}.load({wi.dot_a_layout_var})")
            elif wi.a_edge.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[wi.a_edge.id]
                src_v = val_of[wi.a_edge.src_op]
                need_p = (wi.a_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(wi.a_edge.src_op, False) ^ wi.is_dual
                lines.append(f"{indent}{br.var_name}.store(gl.permute({src_v}, (1, 0)))" if need_p else f"{indent}{br.var_name}.store({src_v})")
                if wi.uses_reg_mma:
                    lines.append(f"{indent}gl.barrier()")
                    a_expr = f"_wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = {br.var_name}.load({wi.dot_a_layout_var})")
                else:
                    lines.append(f"{indent}hopper.fence_async_shared()")
                    a_expr = br.var_name
            elif wi.a_edge.src_op in all_loads:
                lb = all_loads[wi.a_edge.src_op]
                if lb.node_id in ctx.ampere_hoisted_pro_a and lb.node_id in val_of:
                    a_expr = val_of[lb.node_id]
                elif wi.a_is_smem:
                    a_expr = _wgmma_smem_operand_expr(lb, slot_expr_for_load[lb.node_id], wi.a_edge, wi)
                else:
                    s_expr = slot_expr_for_load[lb.node_id]
                    need_t = (wi.a_edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
                    cse_key = (lb.node_id, s_expr, wi.dot_a_layout_var, need_t)
                    if ctx.arch.mma_isa == "mfma" and cse_key in cdna2_smem_a_cse:
                        a_expr = cdna2_smem_a_cse[cse_key]
                    else:
                        a_expr = f"_{vp}wa_{n.id}"
                        lines.append(f"{indent}{a_expr} = {_smem_slot_load_expr(ctx, lb, s_expr, wi.dot_a_layout_var, need_transpose=need_t)}")
                        if ctx.arch.mma_isa == "mfma":
                            cdna2_smem_a_cse[cse_key] = a_expr
                    _maybe_early_release(lb.node_id)
            else:
                raw_a = val_of[wi.a_edge.src_op]
                src_lv = ctx.node_reg_layout.get(wi.a_edge.src_op)
                if wi.paired_k_rw is not None:
                    perm_e = _build_f2_axis_perm_gluon_expr(
                        raw_a, (wi.m_dim, wi.k_dim), tuple(wi.paired_k_rw["P_k_rows"]), int(wi.paired_k_rw.get("c_k", 0)), axis=1
                    )
                    a_expr = f"_{vp}wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = gl.convert_layout({perm_e}, {wi.dot_a_layout_var})")
                elif src_lv != wi.dot_a_layout_var:
                    need_t = (wi.a_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(wi.a_edge.src_op, False) ^ wi.is_dual
                    src_t = f"gl.permute({raw_a}, (1, 0))" if need_t else raw_a
                    a_expr = f"_{vp}wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = gl.convert_layout({src_t}, {wi.dot_a_layout_var})")
                else:
                    a_expr = raw_a

            # Pre-scale accumulator in-place BEFORE waiting on B operand (overlaps ALU with Producer VT/TMA!)
            sc_v_pre: str | None = None
            if (not wi.uses_reg_mma) and n.id in active_scaled_acc:
                _, phi_id, sc_id = active_scaled_acc[n.id]
                sc_v_pre = f"_{vp}sc_acc_{n.id}"
                lines.append(f"{indent}{sc_v_pre} = ({val_of[phi_id]} * {val_of[sc_id]})")

            _wait_op_edge(wi.b_edge)

            # Resolve B operand (register tensor on Ampere mma_v2 / AMD MFMA; SMEM descriptor on Hopper WGMMA)
            if wi.uses_reg_mma:
                if wi.b_edge.id in ctx.scratch_bridges:
                    br = ctx.scratch_bridges[wi.b_edge.id]
                    if wi.b_edge.src_op in all_loads:
                        lb = all_loads[wi.b_edge.src_op]
                        s_expr = slot_expr_for_load[lb.node_id]
                        tmp_l = f"_blk_br_{wi.b_edge.id}"
                        need_p = (lb.phys_shape != br.shape) or ((wi.b_edge.view_perm != (1, 0)) and not lb.hbm_transpose and not wi.is_dual)
                        if need_p:
                            # F0 bilateral 2D micro-tile load along contiguous source axis -> in-reg permute (`ld.shared.v4 + prmt.b32 + st.shared.v4`, 0 `ld.b8`!)
                            bt_expr = (
                                _cdna_bilateral_transpose_blocked_expr(lb.phys_shape, lb.elem_bits, ctx.num_warps, br.microtile)
                                if wi.use_amd_mfma
                                else _bilateral_transpose_blocked_expr(lb.phys_shape, lb.elem_bits, ctx.num_warps, br.microtile)
                            )
                            lines.append(f"{indent}{tmp_l}: gl.constexpr = {bt_expr}")
                            lines.append(f"{indent}_tmp_br_{wi.b_edge.id} = gl.permute({s_expr}.load({tmp_l}), (1, 0))")
                        else:
                            bl_expr = (
                                _cdna_blocked_layout_expr(br.shape, lb.elem_bits, ctx.num_warps)
                                if wi.use_amd_mfma
                                else _ampere_blocked_layout_expr(br.shape, lb.elem_bits, ctx.num_warps)
                            )
                            lines.append(f"{indent}{tmp_l}: gl.constexpr = {bl_expr}")
                            lines.append(f"{indent}_tmp_br_{wi.b_edge.id} = {s_expr}.load({tmp_l})")
                        _maybe_early_release(lb.node_id)
                        st_e = f"_tmp_br_{wi.b_edge.id}"
                        if br.paired_k is not None and (lb.node_id not in ctx.ampere_cp_async_paired_k_loads):
                            st_e = _build_f2_axis_perm_gluon_expr(st_e, br.shape, br.paired_k[0], br.paired_k[1], axis=1)
                        lines.append(f"{indent}{br.var_name}.store({st_e})")
                    else:
                        src_v = val_of[wi.b_edge.src_op]
                        src_n = ctx.graph.nodes[wi.b_edge.src_op]
                        src_sh = (int(src_n.shape[1]), int(src_n.shape[0])) if ctx.node_transposed.get(src_n.id, False) else (int(src_n.shape[0]), int(src_n.shape[1]))
                        need_p = (wi.b_edge.view_perm != (1, 0)) if src_sh != br.shape else False
                        lines.append(f"{indent}{br.var_name}.store(gl.permute({src_v}, (1, 0)))" if need_p else f"{indent}{br.var_name}.store({src_v})")
                    lines.append(f"{indent}gl.barrier()")
                    b_expr = f"_wb_{n.id}"
                    lines.append(f"{indent}{b_expr} = {br.var_name}.permute((1, 0)).load({wi.dot_b_layout_var})")
                elif wi.b_edge.src_op in all_loads:
                    lb = all_loads[wi.b_edge.src_op]
                    s_expr = slot_expr_for_load[lb.node_id]
                    need_t = (wi.b_edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
                    b_expr = f"_wb_{n.id}"
                    if (
                        wi.paired_k_rw is not None
                        and (lb.param_name not in ctx.repack_fns)
                        and (lb.node_id not in ctx.ampere_cp_async_paired_k_loads)
                    ):
                        # Dynamic R=1 `paired_contraction_k` on Ampere/CDNA2 RHS without offline
                        # HBM repack: load into BlockedLayout, apply matching K-axis permutation
                        # (`axis=0` on `(K, N)`), then convert to `dot_b_layout_var`.
                        tmp_bl = f"_blk_pkb_{n.id}"
                        pk_bl_expr = (
                            _cdna_blocked_layout_expr((wi.k_dim, wi.n_dim), lb.elem_bits, ctx.num_warps)
                            if wi.use_amd_mfma
                            else _ampere_blocked_layout_expr((wi.k_dim, wi.n_dim), lb.elem_bits, ctx.num_warps)
                        )
                        lines.append(f"{indent}{tmp_bl}: gl.constexpr = {pk_bl_expr}")
                        raw_b_e = _smem_slot_load_expr(ctx, lb, s_expr, tmp_bl, need_transpose=need_t)
                        lines.append(f"{indent}_wb_raw_{n.id} = {raw_b_e}")
                        _maybe_early_release(lb.node_id)
                        perm_b = _build_f2_axis_perm_gluon_expr(
                            f"_wb_raw_{n.id}", (wi.k_dim, wi.n_dim),
                            tuple(wi.paired_k_rw["P_k_rows"]), int(wi.paired_k_rw.get("c_k", 0)), axis=0,
                        )
                        lines.append(f"{indent}{b_expr} = gl.convert_layout({perm_b}, {wi.dot_b_layout_var})")
                    else:
                        lines.append(f"{indent}{b_expr} = {_smem_slot_load_expr(ctx, lb, s_expr, wi.dot_b_layout_var, need_transpose=need_t)}")
                        _maybe_early_release(lb.node_id)
                else:
                    raw_b = val_of[wi.b_edge.src_op]
                    src_lv = ctx.node_reg_layout.get(wi.b_edge.src_op)
                    need_t = (wi.b_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(wi.b_edge.src_op, False) ^ wi.is_dual
                    src_t = f"gl.permute({raw_b}, (1, 0))" if need_t else raw_b
                    if src_lv != wi.dot_b_layout_var or need_t:
                        b_expr = f"_wb_{n.id}"
                        lines.append(f"{indent}{b_expr} = gl.convert_layout({src_t}, {wi.dot_b_layout_var})")
                    else:
                        b_expr = raw_b

                out_v = f"_v{n.id}"
                mma_call = "cdna3.mfma" if wi.use_amd_mfma else "ampere.mma_v2"
                if wi.clear_accum or wi.acc_edge is None:
                    z_v = f"_z_{n.id}"
                    lines.append(f"{indent}{z_v} = gl.zeros(({wi.m_dim}, {wi.n_dim}), dtype={_gl_dtype(wi.acc_dtype)}, layout={wi.mma_layout_var})")
                    lines.append(f"{indent}{out_v} = {mma_call}({a_expr}, {b_expr}, {z_v})")
                else:
                    lines.append(f"{indent}{out_v} = {mma_call}({a_expr}, {b_expr}, {val_of[wi.acc_edge.src_op]})")
                val_of[n.id] = out_v
                continue

            if wi.b_edge.id in prep_out_by_eid and prep_out_slot_expr:
                b_expr = f"{prep_out_slot_expr[wi.b_edge.id]}.permute((1, 0))"
            elif wi.b_edge.src_op in ctx.producer_trans_bridges:
                # Producer WG0 already transposed (and paired_k-permuted) `V -> VT(N, K)` in SMEM!
                b_expr = f"{slot_expr_for_load[wi.b_edge.src_op]}.permute((1, 0))"
            elif wi.b_edge.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[wi.b_edge.id]
                if wi.b_edge.src_op in all_loads:
                    lb = all_loads[wi.b_edge.src_op]
                    s_expr = slot_expr_for_load[lb.node_id]
                    tmp_l = f"_blk_br_{wi.b_edge.id}"
                    need_p = (lb.phys_shape != br.shape) or ((wi.b_edge.view_perm != (1, 0)) and not lb.hbm_transpose and not wi.is_dual)
                    if need_p:
                        # F0 bilateral 2D micro-tile load along contiguous source axis -> in-reg permute (`ldmatrix + prmt.b32 + st.shared.v4`, 0 `ld.b8`!)
                        lines.append(
                            f"{indent}{tmp_l}: gl.constexpr = "
                            f"{_bilateral_transpose_blocked_expr(lb.phys_shape, lb.elem_bits, ctx.num_warps, br.microtile)}"
                        )
                        lines.append(f"{indent}_tmp_br_{wi.b_edge.id} = gl.permute({s_expr}.load({tmp_l}), (1, 0))")
                    else:
                        lines.append(f"{indent}{tmp_l}: gl.constexpr = {_blocked_layout_expr(br.shape, lb.elem_bits, ctx.num_warps)}")
                        lines.append(f"{indent}_tmp_br_{wi.b_edge.id} = {s_expr}.load({tmp_l})")
                    _maybe_early_release(lb.node_id)
                    st_e = f"_tmp_br_{wi.b_edge.id}"
                    if br.paired_k is not None:
                        st_e = _build_f2_axis_perm_gluon_expr(st_e, br.shape, br.paired_k[0], br.paired_k[1], axis=1)
                    lines.append(f"{indent}{br.var_name}.store({st_e})")
                else:
                    src_v = val_of[wi.b_edge.src_op]
                    src_n = ctx.graph.nodes[wi.b_edge.src_op]
                    src_sh = (int(src_n.shape[1]), int(src_n.shape[0])) if ctx.node_transposed.get(src_n.id, False) else (int(src_n.shape[0]), int(src_n.shape[1]))
                    need_p = (wi.b_edge.view_perm != (1, 0)) if src_sh != br.shape else False
                    lines.append(f"{indent}{br.var_name}.store(gl.permute({src_v}, (1, 0)))" if need_p else f"{indent}{br.var_name}.store({src_v})")
                lines.append(f"{indent}hopper.fence_async_shared()")
                b_expr = f"{br.var_name}.permute((1, 0))"
            elif wi.b_edge.src_op in all_loads:
                lb = all_loads[wi.b_edge.src_op]
                b_expr = _wgmma_smem_operand_expr(lb, slot_expr_for_load[lb.node_id], wi.b_edge, wi)
            else:
                raise GluonLoweringUnsupported(f"WGMMA B-slot edge {wi.b_edge.id} has non-SMEM source without bridge")

            out_v = f"_{vp}v{n.id}"
            async_str = "True" if ((n.id in force_async_wgmmas) or (is_async_wgmma and wi.can_be_async)) else "False"
            if sc_v_pre is not None:
                lines.append(f"{indent}{out_v} = hopper.warpgroup_mma({a_expr}, {b_expr}, {sc_v_pre}, use_acc=True, is_async={async_str})")
            elif wi.clear_accum or wi.acc_edge is None:
                z_v = f"_{vp}z_{n.id}"
                lines.append(f"{indent}{z_v} = gl.zeros(({wi.m_dim}, {wi.n_dim}), dtype={_gl_dtype(wi.acc_dtype)}, layout={wi.mma_layout_var})")
                lines.append(f"{indent}{out_v} = hopper.warpgroup_mma({a_expr}, {b_expr}, {z_v}, use_acc=False, is_async={async_str})")
            else:
                lines.append(f"{indent}{out_v} = hopper.warpgroup_mma({a_expr}, {b_expr}, {val_of[wi.acc_edge.src_op]}, is_async={async_str})")
            val_of[n.id] = out_v
            if after_node and n.id in after_node:
                lines.extend(after_node[n.id])
            continue

        in_exprs: list[str] = []
        dst_lv = ctx.node_reg_layout.get(n.id, "")
        subbyte_post_t = False
        subbyte_log_sh: tuple[int, int] = (0, 0)
        subbyte_intra: tuple[tuple[int, int], ...] = ()
        cdna2_g2r_unpack_spec: _Cdna2G2rBSpec | None = None
        for ie in ins:
            if ie.id in prep_out_by_eid and prep_out_slot_expr:
                if prep_out_wait and ie.id not in waited_prep_outs:
                    lines.extend(prep_out_wait[ie.id])
                    waited_prep_outs.add(ie.id)
                rv = f"_{vp}po_{ie.id}"
                lines.append(f"{indent}{rv} = {prep_out_slot_expr[ie.id]}.load({dst_lv})")
                in_exprs.append(rv)
            elif ie.src_op in all_loads:
                lb = all_loads[ie.src_op]
                if not lb.is_prologue:
                    _ensure_load_waited(lb.node_id)
                need_t = (ie.view_perm == (1, 0)) ^ lb.hbm_transpose ^ ctx.node_transposed.get(n.id, False)
                rv = f"_{vp}ld_{ie.id}"
                if lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf > 1:
                    # CDNA2 zero-LDS sub-byte G2R Direct: raw uint8 tensor is already in registers!
                    cdna2_g2r_unpack_spec = lb.cdna2_g2r_b
                    in_exprs.append(slot_expr_for_load[lb.node_id])
                    if not lb.is_prologue:
                        _maybe_early_release(lb.node_id)
                    continue
                if lb.subbyte_pf > 1:
                    # Sub-byte SMEM is packed along intra-byte axes: load untransposed, unpack, then permute if `need_t`!
                    subbyte_post_t = need_t
                    subbyte_log_sh = lb.logical_shape
                    subbyte_intra = lb.subbyte_intra_axes
                    lines.append(f"{indent}{rv} = {_smem_slot_load_expr(ctx, lb, slot_expr_for_load[lb.node_id], lb.subbyte_dll_var, need_transpose=False)}")
                else:
                    lines.append(f"{indent}{rv} = {_smem_slot_load_expr(ctx, lb, slot_expr_for_load[lb.node_id], dst_lv, need_transpose=need_t)}")
                if not lb.is_prologue:
                    _maybe_early_release(lb.node_id)
                in_exprs.append(rv)
            else:
                in_exprs.append(_resolve_val_or_1d_load(ie.src_op, indent))

        out_v = f"_{vp}v{n.id}"
        if n.kind == "cast" and n.attrs.get("subbyte_unpack"):
            sb_u = n.attrs["subbyte_unpack"]
            if cdna2_g2r_unpack_spec is not None:
                g_u = cdna2_g2r_unpack_spec
                dst_gl = _gl_dtype(n.dtype)
                raw_v = in_exprs[0]
                signed_u = bool(sb_u.get("signed", False))
                zp_u = float(sb_u.get("zero_point", 0.0))
                if signed_u:
                    lines.append(f"{indent}{out_v}_lo = ((({raw_v} & 0x0F).to(gl.int8) << 4) >> 4).to({dst_gl})")
                    lines.append(f"{indent}{out_v}_hi = (((({raw_v} >> 4) & 0x0F).to(gl.int8) << 4) >> 4).to({dst_gl})")
                else:
                    zp_suf = f" - {_format_const(zp_u)}" if zp_u != 0.0 else ""
                    lines.append(f"{indent}{out_v}_lo = ({raw_v} & 0x0F).to({dst_gl}){zp_suf}")
                    lines.append(f"{indent}{out_v}_hi = (({raw_v} >> 4) & 0x0F).to({dst_gl}){zp_suf}")
                lines.append(
                    f"{indent}{out_v} = gl.convert_layout("
                    f"gl.permute(gl.join({out_v}_lo, {out_v}_hi).reshape({g_u.n_tiles}, {g_u.k_groups}, {g_u.n_atom}, {g_u.k_tiles}, 4), (3, 1, 4, 0, 2)).reshape({g_u.bk}, {g_u.bn}), "
                    f"{dst_lv})"
                )
            else:
                lines.extend(_emit_subbyte_unpack_lines(
                    in_exprs[0], out_v, sb_u, subbyte_log_sh, n.dtype, dst_lv, indent,
                    post_transpose=subbyte_post_t, intra_axes=subbyte_intra,
                ))
        elif n.kind == "cast":
            lines.append(f"{indent}{out_v} = {in_exprs[0]}.to({_gl_dtype(n.dtype)})")
        elif n.kind == "broadcast":
            lines.append(f"{indent}{out_v} = {_emit_broadcast_expr(ctx, n, ins[0].src_op, in_exprs[0])}")
        elif n.kind == "reduce":
            lines.append(f"{indent}{out_v} = gl.{n.attrs.get('reduce_type', 'sum')}({in_exprs[0]}, axis={int(n.attrs.get('axis', 1))})")
        elif n.kind == "elem":
            cm = n.attrs.get("causal_mask")
            if cm is not None:
                if skip_causal_mask:
                    lines.append(f"{indent}{out_v} = {in_exprs[0]}")
                else:
                    row_d = int(m_row_dim) if m_row_dim is not None else int(cm["row_dim"])
                    col_d = int(cm["col_dim"])
                    q_base = str(cm["q_base_expr"])
                    q_off = f"(({q_base}) + ({m_row_offset}))" if m_row_offset is not None else q_base
                    k_val = f"(({ctx.loop_lb}) + ({k_iter_expr}) * {ctx.loop_step})" if ctx.loop_lb != "0" else f"(({k_iter_expr}) * {ctx.loop_step})"
                    k_off = _subst_ivar(str(cm["k_base_expr"]), ctx.loop_ivar, k_val)
                    q_v, k_v = f"_{vp}cm_q_{n.id}", f"_{vp}cm_k_{n.id}"
                    if causal_guard_var is not None:
                        lines.append(f"{indent}{out_v} = {in_exprs[0]}")
                        lines.append(f"{indent}if {k_iter_expr} >= {causal_guard_var}:")
                        gi = indent + "    "
                        lines.append(f"{gi}{q_v} = ({q_off}) + gl.arange(0, {row_d}, layout=gl.SliceLayout(1, {dst_lv}))")
                        lines.append(f"{gi}{k_v} = ({k_off}) + gl.arange(0, {col_d}, layout=gl.SliceLayout(0, {dst_lv}))")
                        lines.append(
                            f"{gi}{out_v} = gl.where({q_v}[:, None] {cm['cmp']} {k_v}[None, :], "
                            f"{out_v}, {_format_const(cm['mask_val'])})"
                        )
                    else:
                        lines.append(f"{indent}{q_v} = ({q_off}) + gl.arange(0, {row_d}, layout=gl.SliceLayout(1, {dst_lv}))")
                        lines.append(f"{indent}{k_v} = ({k_off}) + gl.arange(0, {col_d}, layout=gl.SliceLayout(0, {dst_lv}))")
                        lines.append(
                            f"{indent}{out_v} = gl.where({q_v}[:, None] {cm['cmp']} {k_v}[None, :], "
                            f"{in_exprs[0]}, {_format_const(cm['mask_val'])})"
                        )
            else:
                lines.extend(_emit_elem_node_lines(n, in_exprs, out_v, indent))
        else:
            raise GluonLoweringUnsupported(f"Unsupported in-loop node kind: {n.kind} ({n.name})")
        val_of[n.id] = out_v
        if after_node and n.id in after_node:
            lines.extend(after_node[n.id])

    return lines, val_of


def _emit_scratch_allocs(ctx: _LowerContext, indent: str) -> list[str]:
    lines: list[str] = []
    for eid, br in ctx.scratch_bridges.items():
        if br.var_name.startswith("_epi_"):
            continue
        eb = ctx.graph.edges[eid].elem_bits
        if ctx.arch.supports_tma:
            sl_expr = f"gl.NVMMASharedLayout(swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={eb}, rank=2, transposed=False)"
        elif ctx.arch.mma_isa == "mfma":
            sl_expr = _cdna_swizzled_shared_expr(None, br.shape, eb, use_gf2_128b=False)
        else:
            sl_expr = _ampere_swizzled_shared_expr(None, br.shape, eb, use_gf2_128b=False)
        lines.append(f"{indent}{br.var_name}_sl: gl.constexpr = {sl_expr}")
        lines.append(
            f"{indent}{br.var_name} = gl.allocate_shared_memory({_gl_dtype(br.dtype)}, [{br.shape[0]}, {br.shape[1]}], {br.var_name}_sl)"
        )
    return lines


def _has_inloop_scratch(ctx: _LowerContext) -> bool:
    return any(not br.var_name.startswith("_epi_") for br in ctx.scratch_bridges.values())


# ---------------------------------------------------------------------------
# 4. Public Entry: `(Graph, JointPlan) -> GluonLoweringResult`
# ---------------------------------------------------------------------------

def lower_triton_to_gluon(
    graph: Graph,
    plan: JointPlan | LayoutPlan,
    pipeline: PipelinePlan | None = None,
    *,
    arch: ArchSpec = H100_SPEC,
    reg_profile: tuple[int, int] | None = None,
) -> GluonLoweringResult:
    """Deterministically lower `(Graph, LayoutPlan, PipelinePlan)` into a `@gluon.jit` Python module.

    Bypasses Triton's `make_ttgir` layout & pipeline passes 100% by targeting Triton 3.7.1's
    official `gluon_to_ttgir -> make_llir -> make_ptx -> make_cubin` backend path.
    """
    if isinstance(plan, JointPlan):
        lp, pp = plan.layout, (pipeline if pipeline is not None else plan.pipeline)
        rp = reg_profile if reg_profile is not None else plan.reg_profile
    else:
        lp, pp = plan, (pipeline if pipeline is not None else PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False))
        rp = reg_profile

    if lp.native_equivalent:
        raise GluonLoweringUnsupported("native_equivalent plans compile unmodified @triton.jit directly, not Gluon")

    ctx = _analyze_lowering(graph, lp, pp, reg_profile=rp, arch=arch)
    func_name = f"lp_gl_{re.sub(r'[^0-9a-zA-Z_]', '_', graph.name or 'lp_kernel')}"

    out_desc_specs = dict(ctx.desc_specs)
    launch_num_warps = ctx.num_warps
    if arch.mma_isa == "mfma":
        src = emit_cdna2_1group_kernel(ctx, func_name)
    elif not arch.supports_tma:
        src = emit_ampere_1group_kernel(ctx, func_name)
    elif pp.warp_specialize and pp.num_consumer_groups == 2 and ctx.inloop_loads:
        src, out_desc_specs, launch_num_warps = emit_ws_2consumer_kernel(ctx, func_name)
    elif pp.warp_specialize and ctx.inloop_loads:
        if pp.prep_mode in ("producer_unified", "producer_split", "producer_transpose") and ctx.prep_ops:
            src = emit_ws_prep_offload_kernel(ctx, func_name)
        else:
            src = emit_ws_consumer_kernel(ctx, func_name)
    else:
        src = emit_1group_kernel(ctx, func_name)

    return GluonLoweringResult(
        source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        func_name=func_name,
        runtime_params=ctx.runtime_params,
        desc_specs=out_desc_specs,
        repack_fns=ctx.repack_fns,
        num_warps=launch_num_warps,
        pointer_params=ctx.pointer_params,
        metadata={
            "warp_specialize": bool(pp.warp_specialize and arch.supports_ws),
            "prep_mode": pp.prep_mode,
            "num_consumer_groups": int(pp.num_consumer_groups),
            "ping_pong": bool(pp.ping_pong),
            "k_sub_stages": int(pp.k_sub_stages),
            "async_wgmma_overlap": bool(pp.async_wgmma_overlap),
            "cross_iter_compute_overlap": bool(pp.cross_iter_compute_overlap),
            "causal_mask_peel": bool(pp.causal_mask_peel),
            "per_buf_last_use_prefetch": bool(pp.per_buf_last_use_prefetch),
            "num_stages": pp.num_stages,
            "dual_wgmmas": sorted(ctx.dual_wgmmas),
            "paired_k_wgmmas": sorted(ctx.paired_k_by_op.keys()),
            "gf2_128b_loads": sorted(ctx.gf2_layout_vars.keys()),
            "sub_k_wgmmas": sorted(ctx.sub_k_wgmmas.keys()),
            "prologue_2d_loads": sorted(ctx.prologue_2d_loads.keys()),
            "early_release_loads": sorted(lb.node_id for lb in ctx.inloop_loads.values() if lb.early_release),
            "load_depths": {lb.param_name: lb.depth for lb in ctx.inloop_loads.values()},
        },
    )


__all__ = [
    "GluonDescSpec",
    "GluonLoweringResult",
    "GluonLoweringUnsupported",
    "build_f2_axis_perm_gluon_expr",
    "build_f2_shared_linear_bases",
    "lower_triton_to_gluon",
    "make_f2_2d_repacker",
    "make_f2_axis_repacker",
    "make_transpose_repacker",
]
