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
    emit_ws_consumer_kernel,
    emit_ws_prep_offload_kernel,
)
from laypipe.backends.triton.repack import (
    build_f2_axis_perm_gluon_expr,
    build_f2_shared_linear_bases,
    build_w8a16_128b_shared_linear_bases,
    make_f2_2d_repacker,
    make_f2_axis_repacker,
    make_transpose_repacker,
    make_w8a16_128b_repacker,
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
    """Host-side `GlTensorDesc` specification matching the lowered `@gluon.jit` SMEM layout."""

    param_name: str
    block_shape: tuple[int, ...]
    swizzle_bytes: int
    elem_bits: int
    transposed_layout: bool = False
    transpose_hbm: bool = False
    use_gf2_128b: bool = False
    is_output: bool = False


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
    "int4": "gl.int8",
    "i4": "gl.int8",
    "uint4": "gl.uint8",
    "float4": "gl.uint8",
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
        return "True" if val else "False"
    if isinstance(val, (int, float)):
        fv = float(val)
        if math.isinf(fv):
            return 'float("-inf")' if fv < 0 else 'float("inf")'
        if math.isnan(fv):
            return 'float("nan")'
        return repr(fv)
    return str(val)


def _emit_scalar_elem_op(op_name: str, args: list[str], predicate: str | None = None) -> str:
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
    if op_name in ("tt.clampf", "clampf") and len(args) >= 3:
        return f"gl.minimum(gl.maximum({args[0]}, {args[1]}), {args[2]})"
    if op_name in ("arith.select", "tt.where") and len(args) >= 3:
        return f"gl.where({args[0]}, {args[1]}, {args[2]})"
    if op_name in ("arith.andi", "arith.ori", "arith.xori") and len(args) >= 2:
        op_sym = {"arith.andi": "&", "arith.ori": "|", "arith.xori": "^"}[op_name]
        return f"({args[0]} {op_sym} {args[1]})"
    if op_name in ("arith.cmpi", "arith.cmpf") and len(args) >= 2:
        pred = str(predicate or "").lower()
        if op_name == "arith.cmpf" and pred.startswith("o"):
            pred = pred[1:]
        ops = {"eq": "==", "ne": "!=", "slt": "<", "sle": "<=", "sgt": ">", "sge": ">=",
               "ult": "<", "ule": "<=", "ugt": ">", "uge": ">=",
               "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
        if pred not in ops:
            raise GluonLoweringUnsupported(f"Unsupported compare predicate {predicate!r} for {op_name}")
        return f"(({args[0]}) {ops[pred]} ({args[1]}))"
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


def _emit_elem_node_lines(
    node: Node,
    in_vars: list[str],
    out_var: str,
    indent: str,
    ctx: "_LowerContext | None" = None,
) -> list[str]:
    """Emit Python lines computing a single or fused `elem` node."""
    ivar = ctx.loop_ivar if (ctx is not None and node.loop_id is not None) else ""
    irepl = ""
    if ivar:
        irepl = f"(_ki * {ctx.loop_step})" if ctx.loop_lb == "0" else f"(({ctx.loop_lb}) + _ki * {ctx.loop_step})"

    def _fmt(v: Any) -> str:
        if isinstance(v, str) and ivar:
            v = _subst_ivar(v, ivar, irepl)
        return _format_const(v)

    fused = node.attrs.get("fused_ops")
    if fused:
        lines: list[str] = []
        tmp_vars: list[str] = []
        for idx, step in enumerate(fused):
            tvar = out_var if idx == len(fused) - 1 else f"{out_var}_t{idx}"
            args_str = [
                _fmt(val_tok) if kind_tok == "const"
                else tmp_vars[int(val_tok)] if kind_tok == "tmp"
                else in_vars[int(val_tok)]
                for kind_tok, val_tok in step["args"]
            ]
            lines.append(f"{indent}{tvar} = {_emit_scalar_elem_op(step['op'], args_str, step.get('predicate'))}")
            tmp_vars.append(tvar)
        return lines

    op_name = str(node.attrs.get("op", "arith.mulf"))
    raw_ops = node.attrs.get("expr_operands")
    args_str = (
        [_fmt(v) if k == "const" else in_vars[int(v)] for k, v in raw_ops]
        if raw_ops is not None
        else list(in_vars)
    )
    return [f"{indent}{out_var} = {_emit_scalar_elem_op(op_name, args_str, node.attrs.get('predicate'))}"]


# ---------------------------------------------------------------------------
# 2. Internal Lowering IR & Modular Graph Analysis Stages
# ---------------------------------------------------------------------------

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


class _LayoutRegistry:
    """Deduplicated registry of `@gluon.jit` `gl.constexpr` layout variable declarations."""

    def __init__(self, num_warps: int) -> None:
        self.num_warps = num_warps
        self.defs: list[tuple[str, str]] = []
        self.mma_cache: dict[tuple[int, int, int], tuple[str, str]] = {}
        self.slice_cache: dict[tuple[int, str], str] = {}
        self.blocked_cache: dict[tuple[tuple[int, int], int, int], str] = {}
        self.blocked1d_cache: dict[tuple[tuple[int], int, int], str] = {}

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
            self.defs.append((bvar, _blocked_layout_expr(shape_2d, bits, w)))
            self.blocked_cache[key] = bvar
        return self.blocked_cache[key]

    def get_blocked_1d(self, shape_1d: tuple[int], bits: int, warps: int | None = None) -> str:
        w = self.num_warps if warps is None else warps
        key = (shape_1d, bits, w)
        if key not in self.blocked1d_cache:
            bvar = f"_blk1_l{len(self.blocked1d_cache)}"
            self.defs.append((bvar, f"gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[{w}], order=[0])"))
            self.blocked1d_cache[key] = bvar
        return self.blocked1d_cache[key]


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
        rhs_es = [e for e in graph.in_edges(wid) if e.dst_port == "rhs"]
        if not rhs_es:
            continue
        re_ = rhs_es[0]
        if graph.nodes[re_.src_op].kind in ("elem", "cast", "broadcast"):
            stack = [(re_.src_op, re_.view_perm != (1, 0))]
            visited: set[int] = set()
            while stack:
                cur_id, cur_t = stack.pop()
                if cur_id in visited:
                    continue
                visited.add(cur_id)
                node_transposed[cur_id] = cur_t
                for ie in graph.in_edges(cur_id):
                    sn = graph.nodes[ie.src_op]
                    if sn.kind in ("elem", "cast", "broadcast") and sn.loop_id == graph.nodes[cur_id].loop_id:
                        stack.append((sn.id, cur_t ^ (ie.view_perm == (1, 0))))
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

    # Race-free `can_be_async` classification (sync QK, async PV/GEMM)
    sync_pos: list[int] = []
    for wid, wi in wgmmas.items():
        has_inloop_cons = any(
            (not oe.is_loop_carried) and graph.nodes[oe.dst_op].loop_id == loop_id
            for oe in graph.out_edges(wid)
        )
        wi.can_be_async = (not has_inloop_cons) and any(oe.is_loop_carried for oe in graph.out_edges(wid))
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

    # Backward `dot_a` layout into pure pre-GEMM chains not already bound to an upstream WGMMA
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

    for n in reversed(topo_nodes):
        if n.kind == "broadcast" and n.id not in node_reg_layout:
            for oe in graph.out_edges(n.id):
                if oe.dst_op in node_reg_layout:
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
            inherited = next(
                (
                    node_reg_layout[ie.src_op]
                    for ie in graph.in_edges(n.id)
                    if ie.src_op in node_reg_layout
                    and len(graph.nodes[ie.src_op].shape) == len(n.shape)
                ),
                None,
            )
            if inherited is not None:
                node_reg_layout[n.id] = inherited
            elif len(n.shape) == 2:
                node_reg_layout[n.id] = lreg.get_blocked((int(n.shape[0]), int(n.shape[1])), n.elem_bits)
            elif len(n.shape) == 1:
                node_reg_layout[n.id] = lreg.get_blocked_1d((int(n.shape[0]),), n.elem_bits)
    # Raw (non-descriptor) stores: layout from stored value / 1D blocked layout
    for n in topo_nodes:
        if n.kind != "store" or n.attrs.get("is_descriptor"):
            continue
        ins = graph.in_edges(n.id)
        lv = None
        if ins:
            lv = node_reg_layout.get(ins[0].src_op)
        if lv is None and len(n.shape) == 1:
            lv = lreg.get_blocked_1d((int(n.shape[0]),), n.elem_bits)
        if lv is None and len(n.shape) == 2:
            lv = lreg.get_blocked((int(n.shape[0]), int(n.shape[1])), n.elem_bits)
        if lv is not None:
            node_reg_layout[n.id] = lv

    # Propagate raw-store layout backward through its epilogue mask subgraph so all
    # elementwise/broadcast mask operands are layout-consistent with the stored value.
    for n in topo_nodes:
        if n.kind != "store" or n.attrs.get("is_descriptor"):
            continue
        lv = node_reg_layout.get(n.id)
        mn = n.attrs.get("mask_node")
        if lv is None or mn is None:
            continue
        srank = len(n.shape)
        stack = [int(mn)]
        seen: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            un = graph.nodes.get(u)
            if un is None or un.loop_id is not None:
                continue
            if len(un.shape) != srank:
                continue
            node_reg_layout[u] = lv
            for ie in graph.in_edges(u):
                sn = graph.nodes[ie.src_op]
                if sn.loop_id is None and len(sn.shape) == srank and sn.kind in ("elem", "cast", "broadcast", "reduce"):
                    stack.append(ie.src_op)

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
    if pipeline_plan.warp_specialize and prep_mode in ("producer_unified", "producer_split"):
        for nid, grp in pipeline_plan.groups.items():
            n = graph.nodes.get(nid)
            if n is not None and n.loop_id is not None and n.kind in ("elem", "cast"):
                if (prep_mode == "producer_unified" and grp == 0) or (prep_mode == "producer_split" and grp == 2):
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
            if e.id == wi.b_edge.id and (src.kind != "load" or "mech3" in c.call_action):
                br_sh = (wi.n_dim, wi.k_dim)
                sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=True)
                scratch_bridges[eid] = _ScratchBridge(f"_br_smem_{eid}", br_sh, e.dtype, sw, paired_k=pk_info)
            elif e.id == wi.a_edge.id and wi.a_is_smem and src.kind != "load":
                br_sh = (wi.m_dim, wi.k_dim)
                sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=True)
                scratch_bridges[eid] = _ScratchBridge(f"_br_smem_{eid}", br_sh, e.dtype, sw)
        elif src.loop_id is None and dst.loop_id is None and "mech3" in c.call_action and len(e.shape) == 2:
            br_sh = (int(e.shape[0]), int(e.shape[1]))
            sw = _pick_swizzle_bytes(c.swizzle, br_sh, e.elem_bits, is_wgmma_or_tma=False)
            scratch_bridges[eid] = _ScratchBridge(f"_epi_br_{eid}", br_sh, e.dtype, sw)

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
    dict[int, str],
    dict[str, GluonDescSpec],
    dict[str, Callable[[Any], Any]],
]:
    """Analyze all Load (1D prologue, 2D prologue TMA, in-loop TMA) & Store nodes + PrepackHBM repackers."""
    prep_mode = str(pipeline_plan.prep_mode or "consumer")
    repack_load_ids = {int(rp["load_node"]) for rp in layout_plan.repacks if "load_node" in rp}
    sync_by_eid = {int(se["edge_id"]): se for se in pipeline_plan.sync_edges if "edge_id" in se}

    inloop_loads: dict[int, _LoadBufPlan] = {}
    prologue_2d_loads: dict[int, _LoadBufPlan] = {}
    prologue_1d_loads: dict[int, Node] = {}
    gf2_layout_vars: dict[int, str] = {}
    desc_specs: dict[str, GluonDescSpec] = {}
    repack_fns: dict[str, Callable[[Any], Any]] = {}

    for n in topo_nodes:
        if n.kind != "load":
            continue
        if n.loop_id is None and len(n.shape) == 1 and not n.attrs.get("is_descriptor"):
            prologue_1d_loads[n.id] = n
            continue
        if len(n.shape) == 0 and not n.attrs.get("is_descriptor"):
            # Scalar pointer load (e.g. per-tensor FP8 scale); emitted inline in the consumer region.
            continue
        if not n.attrs.get("is_descriptor") or len(n.shape) != 2:
            raise GluonLoweringUnsupported(f"Load '{n.name}' (desc={n.attrs.get('is_descriptor')}, shape={n.shape}) unsupported")
        outs = graph.out_edges(n.id)
        if not outs:
            continue
        pname = n.hbm_boundary.tensor_name if n.hbm_boundary is not None else n.name
        orig_coords = tuple(str(x) for x in n.attrs.get("coord_exprs", ("0", "0")))
        if len(orig_coords) != 2:
            raise GluonLoweringUnsupported(f"Expected 2D coords for '{pname}', got {orig_coords}")

        is_pro = (n.loop_id is None)
        is_prepacked = (n.id in repack_load_ids) or any(
            (layout_plan.contracts.get(oe.id) is not None and layout_plan.contracts[oe.id].prep_action is not None)
            for oe in outs
        )
        paired_k_rhs_rw = next((paired_k_rhs_edges[oe.id] for oe in outs if oe.id in paired_k_rhs_edges), None)
        is_raw_prep = (not is_pro) and bool(prep_ops) and all(oe.dst_op in prep_ops for oe in outs)

        is_smem_wgmma, is_reg_loaded = False, False
        target_mma_bits: int | None = None
        hbm_transpose_votes: list[bool] = []
        for oe in outs:
            dst = graph.nodes[oe.dst_op]
            if dst.kind in ("wgmma", "mma"):
                wi = wgmmas[dst.id]
                if oe.id == wi.b_edge.id:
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
                    if is_prepacked:
                        hbm_transpose_votes.append((oe.view_perm == (1, 0)) ^ (wi.is_dual and oe.dst_port == "rhs"))
            else:
                is_reg_loaded = True
                if dst.id in node_reg_layout and node_reg_layout[dst.id].startswith("_dot_a"):
                    for wi in wgmmas.values():
                        if wi.dot_a_layout_var == node_reg_layout[dst.id]:
                            target_mma_bits = wi.operand_bits if target_mma_bits is None else min(target_mma_bits, wi.operand_bits)
                if is_prepacked:
                    hbm_transpose_votes.append((oe.view_perm == (1, 0)) ^ node_transposed.get(dst.id, False))

        hbm_transpose = is_prepacked and bool(hbm_transpose_votes) and all(hbm_transpose_votes)
        orig_sh = (int(n.shape[0]), int(n.shape[1]))
        phys_sh = (orig_sh[1], orig_sh[0]) if hbm_transpose else orig_sh
        phys_coords = (orig_coords[1], orig_coords[0]) if hbm_transpose else orig_coords

        # General GF(2) intra-tile 128b/256b packing derivation for ANY low-bit weight (W8, W4, W2, ...) -> WGMMA-RS A!
        pack_spec = None
        if (
            is_prepacked
            and (paired_k_rhs_rw is None)
            and (target_mma_bits is not None)
            and 0 < n.elem_bits < target_mma_bits
            and (not is_smem_wgmma)
            and (not is_raw_prep)
        ):
            from laypipe.core.f2_core import derive_intra_tile_pack_matrix
            from laypipe.core.infer import _mma_rowcol_layout

            n_warp_bits = max(2, (max(1, lreg.num_warps) - 1).bit_length())
            L_tgt = _mma_rowcol_layout(
                phys_sh, target_mma_bits, n_warp_bits,
                is_fp8_wgmma_a=(target_mma_bits == 8 and arch.mma_isa == "wgmma"),
            )
            pack_spec = derive_intra_tile_pack_matrix(
                L_tgt, phys_sh, n.elem_bits, mma_elem_bits=target_mma_bits, role="wgmma_a",
            )
        use_gf2_128b = pack_spec is not None
        if pack_spec is not None:
            sw_bytes = 0
            f2_var = f"_f2_l_{n.id}"
            bases = build_f2_shared_linear_bases(pack_spec.P_tile, phys_sh)
            lreg.defs.append((f2_var, f"gl.SharedLinearLayout(offset_bases={bases}, alignment=16)"))
            gf2_layout_vars[n.id] = f2_var
        else:
            first_c = next((layout_plan.contracts.get(oe.id) for oe in outs if oe.id in layout_plan.contracts), None)
            sw_bytes = _pick_swizzle_bytes(first_c.swizzle if first_c else None, phys_sh, n.elem_bits, is_wgmma_or_tma=True)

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
            node_id=n.id, param_name=pname, phys_shape=phys_sh, dtype=n.dtype, elem_bits=n.elem_bits,
            phys_coords=phys_coords, hbm_transpose=hbm_transpose, use_gf2_128b=use_gf2_128b,
            swizzle_bytes=sw_bytes, is_smem_wgmma_operand=is_smem_wgmma,
            early_release=early_rel,
            depth=depth, tile_bytes=phys_sh[0] * phys_sh[1] * max(1, n.elem_bits // 8),
            is_raw_prep_buf=is_raw_prep, first_use_rank=(min(ranks) if ranks else n.id), is_prologue=is_pro,
        )
        (prologue_2d_loads if is_pro else inloop_loads)[n.id] = lb_plan
        desc_specs[pname] = GluonDescSpec(
            param_name=pname, block_shape=phys_sh, swizzle_bytes=sw_bytes, elem_bits=n.elem_bits,
            transposed_layout=False, transpose_hbm=hbm_transpose, use_gf2_128b=use_gf2_128b, is_output=False,
        )

        if paired_k_rhs_rw is not None and is_prepacked:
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
            )
        elif hbm_transpose:
            repack_fns[pname] = make_transpose_repacker()
        elif is_prepacked:
            rp_rec = next((rp for rp in layout_plan.repacks if rp.get("load_node") == n.id and rp.get("P_rows")), None)
            if rp_rec is not None:
                p_rows = tuple(rp_rec["P_rows"])
                c_off = int(rp_rec.get("c_off", 0))
                b_out = (orig_sh[0] - 1).bit_length() if orig_sh[0] > 1 else 0
                b_in = (orig_sh[1] - 1).bit_length() if orig_sh[1] > 1 else 0
                if len(p_rows) == b_out + b_in and (1 << b_out) == orig_sh[0] and (1 << b_in) == orig_sh[1]:
                    repack_fns[pname] = make_f2_2d_repacker(p_rows, c_off, tile_shape=orig_sh, elem_bits=n.elem_bits)

    # Bind 1D prologue pointer loads & cross-MMA broadcasts to exact SliceLayouts
    for lid, ln in prologue_1d_loads.items():
        outs = graph.out_edges(lid)
        bcast_n = next((graph.nodes[oe.dst_op] for oe in outs if graph.nodes[oe.dst_op].kind == "broadcast"), None)
        if bcast_n is None:
            raise GluonLoweringUnsupported(f"Prologue 1D load '{ln.name}' without broadcast consumer unsupported")
        parent_lv = node_reg_layout.get(bcast_n.id) or next(
            (node_reg_layout[boe.dst_op] for boe in graph.out_edges(bcast_n.id) if boe.dst_op in node_reg_layout),
            next(iter(wgmmas.values())).dot_a_layout_var,
        )
        orig_ax = int(bcast_n.attrs.get("expanded_axis") or 0)
        sl_var = lreg.get_slice((1 - orig_ax) if node_transposed.get(bcast_n.id, False) else orig_ax, parent_lv)
        node_reg_layout[lid] = sl_var
        for oe in outs:
            if graph.nodes[oe.dst_op].kind == "cast":
                node_reg_layout[oe.dst_op] = sl_var

    for n in topo_nodes:
        if n.kind == "broadcast" and n.id in node_reg_layout and n.attrs.get("expanded_axis") is not None:
            orig_ax = int(n.attrs.get("expanded_axis"))
            lreg.get_slice((1 - orig_ax) if node_transposed.get(n.id, False) else orig_ax, node_reg_layout[n.id])

    store_nodes = [n for n in topo_nodes if n.kind == "store"]
    if not store_nodes:
        raise GluonLoweringUnsupported("Graph contains no store node")
    for sn in store_nodes:
        if sn.attrs.get("is_descriptor"):
            if len(sn.shape) != 2:
                raise GluonLoweringUnsupported(f"Output store '{sn.name}' must be a 2D TensorDescriptor store")
            sname = sn.hbm_boundary.tensor_name if sn.hbm_boundary is not None else sn.name
            s_sh = (int(sn.shape[0]), int(sn.shape[1]))
            desc_specs[sname] = GluonDescSpec(
                param_name=sname, block_shape=s_sh,
                swizzle_bytes=_pick_swizzle_bytes(None, s_sh, sn.elem_bits, is_wgmma_or_tma=True),
                elem_bits=sn.elem_bits, is_output=True,
            )
        else:
            # Raw pointer store (e.g. 1D LSE `store_M`) emitted in epilogue alongside TMA output store.
            if len(sn.shape) not in (1, 2):
                raise GluonLoweringUnsupported(f"Raw output store '{sn.name}' rank {len(sn.shape)} unsupported")
            if len(sn.shape) == 2:
                slv = node_reg_layout.get(sn.id)
                if slv is None:
                    raise GluonLoweringUnsupported(f"Raw output store '{sn.name}' has no register layout")
                lreg.get_slice(0, slv)
                lreg.get_slice(1, slv)

    return inloop_loads, prologue_2d_loads, prologue_1d_loads, gf2_layout_vars, desc_specs, repack_fns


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

    # Reject in-loop G2R on TMA TensorDescriptors (Hopper TMA is G2S-only)
    for eid, e in graph.edges.items():
        src_n = graph.nodes[e.src_op]
        if src_n.kind == "load" and src_n.loop_id is not None and src_n.attrs.get("is_descriptor"):
            c = layout_plan.contracts.get(eid)
            if c is not None and c.scope == "reg":
                raise GluonLoweringUnsupported(
                    f"In-loop G2R contract ({c.call_action}) on TMA TensorDescriptor '{src_n.hbm_boundary.tensor_name}' "
                    "is incompatible with Hopper TMA async_load."
                )

    topo_nodes = graph.topo_order()
    topo_pos = {n.id: idx for idx, n in enumerate(topo_nodes)}
    lreg = _LayoutRegistry(num_warps)

    node_transposed = _propagate_transposed_orientation(graph, topo_nodes, layout_plan, dual_wgmmas)
    wgmmas = _analyze_wgmmas(graph, topo_nodes, topo_pos, layout_plan, dual_wgmmas, paired_k_by_op, loop_id, lreg, arch=arch)
    node_reg_layout, phis = _assign_reg_layouts_and_phis(graph, topo_nodes, wgmmas, node_transposed, loop_id, lreg)
    prep_ops, prep_out_edges, prep_out_depths, scratch_bridges = _analyze_prep_and_bridges(
        graph, layout_plan, pipeline_plan, wgmmas, node_transposed, node_reg_layout, paired_k_rhs_edges, lreg
    )
    inloop_loads, prologue_2d_loads, prologue_1d_loads, gf2_layout_vars, desc_specs, repack_fns = _analyze_loads_and_stores(
        graph, topo_nodes, layout_plan, pipeline_plan, wgmmas, node_transposed,
        node_reg_layout, scratch_bridges, prep_ops, paired_k_rhs_edges, lreg, arch=arch,
    )

    return _LowerContext(
        graph=graph, pipeline_plan=pipeline_plan, num_warps=num_warps,
        runtime_params=runtime_params, desc_params=desc_params,
        loop_id=loop_id, loop_ivar=loop_ivar, loop_lb=loop_lb, loop_ub=loop_ub, loop_step=loop_step,
        dual_wgmmas=dual_wgmmas, paired_k_by_op=paired_k_by_op, node_transposed=node_transposed,
        wgmmas=wgmmas, phis=phis, inloop_loads=inloop_loads, prologue_2d_loads=prologue_2d_loads,
        prologue_1d_loads=prologue_1d_loads, node_reg_layout=node_reg_layout, slice_cache=lreg.slice_cache,
        scratch_bridges=scratch_bridges, prep_ops=prep_ops, prep_out_edges=prep_out_edges,
        prep_out_depths=prep_out_depths, layout_defs=lreg.defs, gf2_layout_vars=gf2_layout_vars,
        desc_specs=desc_specs, repack_fns=repack_fns, reg_profile=reg_profile,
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
    if lb.use_gf2_128b:
        f2_var = ctx.gf2_layout_vars[lb.node_id]
        return f"{slot_expr}.reinterpret({_gl_dtype(lb.dtype)}, [{lb.phys_shape[0]}, {lb.phys_shape[1]}], {f2_var}).load({target_layout_var})"
    return f"{slot_expr}.permute((1, 0)).load({target_layout_var})" if need_transpose else f"{slot_expr}.load({target_layout_var})"


def _wgmma_smem_operand_expr(lb: _LoadBufPlan, slot_expr: str, edge: Edge, wi: _WgmmaInfo) -> str:
    need_perm = (edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
    return f"{slot_expr}.permute((1, 0))" if need_perm else slot_expr


def _emit_prologue_1d(ctx: _LowerContext, indent: str) -> tuple[list[str], dict[int, str]]:
    """Emit prologue 1D scale/bias loads (and any prologue 1D casts)."""
    lines: list[str] = []
    var_of: dict[int, str] = {}
    for lid, ln in ctx.prologue_1d_loads.items():
        pname = str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
        base = str(ln.attrs.get("ptr_base_expr", "0"))
        n_elem = int(ln.shape[0])
        sl_var = ctx.node_reg_layout[lid]
        vname = f"_v{lid}"
        addr = f"{pname} + ({base}) + gl.arange(0, {n_elem}, layout={sl_var})" if base != "0" else f"{pname} + gl.arange(0, {n_elem}, layout={sl_var})"
        lines.append(f"{indent}{vname} = gl.load({addr})")
        var_of[lid] = vname
        for oe in ctx.graph.out_edges(lid):
            dn = ctx.graph.nodes[oe.dst_op]
            if dn.kind == "cast" and dn.loop_id is None:
                cv = f"_v{dn.id}"
                lines.append(f"{indent}{cv} = {vname}.to({_gl_dtype(dn.dtype)})")
                var_of[dn.id] = cv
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
            f"{indent}tma.async_load({lb.param_name}, [{', '.join(lb.phys_coords)}], _pro_bar.index(0), _pro_smem_{lb.node_id})"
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
    """Emit `[:, None]` / `[None, :]` (expand_dims) or `.broadcast_to(shape)` (same-rank broadcast)."""
    dst_lv = ctx.node_reg_layout.get(node.id)
    src_lv = ctx.node_reg_layout.get(src_node_id)
    exp_axis_attr = node.attrs.get("expanded_axis")
    if exp_axis_attr is None:
        shape = tuple(int(x) for x in node.shape)
        expr = f"{src_expr}.broadcast_to({shape!r})"
        if dst_lv is not None and src_lv is not None and src_lv != dst_lv:
            expr = f"gl.convert_layout({expr}, {dst_lv})"
        return expr
    orig_ax = int(exp_axis_attr)
    eff_ax = (1 - orig_ax) if ctx.node_transposed.get(node.id, False) else orig_ax
    use_expr = src_expr
    if dst_lv is not None:
        want_sl = ctx.slice_cache.get((eff_ax, dst_lv))
        if want_sl is not None and src_lv is not None and src_lv != want_sl:
            use_expr = f"gl.convert_layout({src_expr}, {want_sl})"
    return f"{use_expr}[:, None]" if eff_ax == 1 else f"{use_expr}[None, :]"


def _emit_epilogue(
    ctx: _LowerContext,
    phi_vars: dict[int, str],
    pro_vars: dict[int, str],
    indent: str,
) -> list[str]:
    """Emit epilogue elem/cast/broadcast/reduce/store sequence with hoisted transpose at TMA store."""
    lines: list[str] = []
    val_of: dict[int, str] = dict(pro_vars)
    for pid, pvar in phi_vars.items():
        val_of[pid] = pvar
        pinfo = ctx.phis.get(pid)
        if pinfo is not None and pinfo.back_edge is not None:
            val_of[pinfo.back_edge.src_op] = pvar

    epi_smem_cache: dict[tuple[tuple[int, int], str, int], str] = {}
    epi_br_cache: dict[int, str] = {}

    for n in ctx.graph.topo_order():
        if n.loop_id is not None or n.id in val_of or n.kind in ("phi", "wgmma", "mma"):
            continue
        if n.kind == "load":
            if len(n.shape) == 0 and not n.attrs.get("is_descriptor"):
                a = n.attrs
                hb = n.hbm_boundary
                param = a.get("ptr_param") or (hb.tensor_name if hb is not None else None)
                if not param:
                    raise GluonLoweringUnsupported(f"Scalar epilogue load '{n.name}' missing ptr_param")
                scalar = a.get("ptr_scalar_offset") or a.get("ptr_base_expr") or "0"
                addr = str(param) if scalar in ("0", "0.0") else f"({param} + ({scalar}))"
                out_v = f"_v{n.id}"
                lines.append(f"{indent}{out_v} = gl.load({addr})")
                val_of[n.id] = out_v
            continue
        ins = ctx.graph.in_edges(n.id)
        if n.kind == "store" and not n.attrs.get("is_descriptor"):
            ie = ins[0]
            src_v = val_of[ie.src_op]
            lv = ctx.node_reg_layout.get(ie.src_op) or ctx.node_reg_layout.get(n.id)
            if lv is None:
                raise GluonLoweringUnsupported(f"Raw epilogue store '{n.name}' has no register layout")
            a = n.attrs
            hb = n.hbm_boundary
            param = a.get("ptr_param") or (hb.tensor_name if hb is not None else None)
            if not param:
                raise GluonLoweringUnsupported(f"Raw epilogue store '{n.name}' missing ptr_param")
            scalar_off = str(a.get("ptr_scalar_offset", "0"))
            starts = tuple(str(x) for x in a.get("axis_start_exprs", ("0",)))
            strides = tuple(str(x) for x in a.get("axis_stride_exprs", ("1",)))
            addr = str(param)
            if scalar_off not in ("0", "0.0"):
                addr = f"({addr} + ({scalar_off}))"
            if len(n.shape) == 1:
                idx = f"gl.arange(0, {int(n.shape[0])}, layout={lv})"
                if starts[0] not in ("0", "0.0"):
                    idx = f"(({starts[0]}) + {idx})"
                if strides[0] not in ("1", "1.0"):
                    idx = f"(({idx}) * ({strides[0]}))"
                addr = f"{addr} + ({idx})"
            else:
                m, nn = int(n.shape[0]), int(n.shape[1])
                sl_row = ctx.slice_cache.get((1, lv))
                sl_col = ctx.slice_cache.get((0, lv))
                if sl_row is None or sl_col is None:
                    raise GluonLoweringUnsupported(f"Raw output store '{n.name}' missing SliceLayouts for layout {lv}")
                r_idx = f"gl.arange(0, {m}, layout={sl_row})"
                c_idx = f"gl.arange(0, {nn}, layout={sl_col})"
                if starts[0] not in ("0", "0.0"):
                    r_idx = f"(({starts[0]}) + {r_idx})"
                if starts[1] not in ("0", "0.0"):
                    c_idx = f"(({starts[1]}) + {c_idx})"
                addr = f"{addr} + ({r_idx})[:, None] * ({strides[0]}) + ({c_idx})[None, :] * ({strides[1]})"
            if n.dtype and ctx.graph.nodes[ie.src_op].dtype != n.dtype:
                src_v = f"({src_v}).to({_gl_dtype(n.dtype)})"
            mask_v = None
            mn = a.get("mask_node")
            if mn is not None:
                mn = int(mn)
                if mn in val_of:
                    mask_v = val_of[mn]
                    if ctx.node_reg_layout.get(mn) not in (None, lv):
                        mask_v = f"gl.convert_layout({mask_v}, {lv})"
            if mask_v:
                lines.append(f"{indent}gl.store({addr}, {src_v}, mask=({mask_v}))")
            else:
                lines.append(f"{indent}gl.store({addr}, {src_v})")
            continue

        if n.kind == "store":
            ie = ins[0]
            sname = n.hbm_boundary.tensor_name if n.hbm_boundary is not None else n.name
            spec = ctx.desc_specs[sname]
            coords = tuple(str(x) for x in n.attrs.get("coord_exprs", ("0", "0")))
            s_key = (spec.block_shape, n.dtype, spec.swizzle_bytes)
            if s_key not in epi_smem_cache:
                idx = len(epi_smem_cache)
                sl_v, sm_v = f"_epi_sl{idx}", f"_epi_smem{idx}"
                lines.append(
                    f"{indent}{sl_v}: gl.constexpr = gl.NVMMASharedLayout("
                    f"swizzle_byte_width={spec.swizzle_bytes}, element_bitwidth={spec.elem_bits}, rank=2, transposed=False)"
                )
                lines.append(
                    f"{indent}{sm_v} = gl.allocate_shared_memory({_gl_dtype(n.dtype)}, [{spec.block_shape[0]}, {spec.block_shape[1]}], {sl_v})"
                )
                epi_smem_cache[s_key] = sm_v
            sm_v = epi_smem_cache[s_key]
            src_v = val_of[ie.src_op]
            store_val = f"gl.permute({src_v}, (1, 0))" if ctx.node_transposed.get(ie.src_op, False) else src_v
            lines.extend([
                f"{indent}{sm_v}.store({store_val})",
                f"{indent}hopper.fence_async_shared()",
                f"{indent}tma.async_store({sname}, [{', '.join(coords)}], {sm_v})",
                f"{indent}tma.store_wait(0)",
            ])
            continue

        in_exprs: list[str] = []
        for ie in ins:
            sv = val_of[ie.src_op]
            if ie.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[ie.id]
                if ie.id not in epi_br_cache:
                    lines.append(
                        f"{indent}{br.var_name}_sl: gl.constexpr = gl.NVMMASharedLayout("
                        f"swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={ie.elem_bits}, rank=2, transposed=False)"
                    )
                    lines.append(
                        f"{indent}{br.var_name} = gl.allocate_shared_memory({_gl_dtype(br.dtype)}, [{br.shape[0]}, {br.shape[1]}], {br.var_name}_sl)"
                    )
                    epi_br_cache[ie.id] = br.var_name
                bv = f"_v_br_{ie.id}"
                lines.append(f"{indent}{br.var_name}.store(gl.permute({sv}, (1, 0)))")
                lines.append(f"{indent}{bv} = {br.var_name}.load({ctx.node_reg_layout[n.id]})")
                in_exprs.append(bv)
            else:
                in_exprs.append(sv)

        out_v = f"_v{n.id}"
        if n.kind == "elem" and n.attrs.get("op") == "tt.make_range":
            lv = ctx.node_reg_layout.get(n.id)
            if lv is None:
                raise GluonLoweringUnsupported(f"make_range node '{n.name}' has no register layout")
            st = int(n.attrs.get("start", 0))
            en = int(n.attrs.get("end", int(n.shape[0]) if n.shape else 0))
            lines.append(f"{indent}{out_v} = gl.arange({st}, {en}, layout={lv})")
            val_of[n.id] = out_v
            continue
        if n.kind == "cast":
            lines.append(f"{indent}{out_v} = {in_exprs[0]}.to({_gl_dtype(n.dtype)})")
        elif n.kind == "broadcast":
            lines.append(f"{indent}{out_v} = {_emit_broadcast_expr(ctx, n, ins[0].src_op, in_exprs[0])}")
        elif n.kind == "reduce":
            lines.append(f"{indent}{out_v} = gl.{n.attrs.get('reduce_type', 'sum')}({in_exprs[0]}, axis={int(n.attrs.get('axis', 1))})")
        elif n.kind == "elem":
            lines.extend(_emit_elem_node_lines(n, in_exprs, out_v, indent, ctx))
        else:
            raise GluonLoweringUnsupported(f"Unsupported epilogue node kind: {n.kind} ({n.name})")
        val_of[n.id] = out_v

    return lines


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
) -> tuple[list[str], dict[int, str]]:
    """Emit the Consumer in-loop DAG (S2R loads, Early_Release, reduce/elem/cast/bcast, paired_k, WGMMAs)."""
    lines: list[str] = []
    val_of: dict[int, str] = {**pro_vars, **{pid: p.var_name for pid, p in ctx.phis.items()}}
    all_loads: dict[int, _LoadBufPlan] = {**ctx.prologue_2d_loads, **ctx.inloop_loads}
    waited_loads: set[int] = set()
    waited_prep_outs: set[int] = set()
    reg_uses_rem = {
        lid: sum(1 for oe in ctx.graph.out_edges(lid) if oe.dst_op not in skip_nodes)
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
    raw_inloop = [
        n for n in ctx.graph.topo_order()
        if n.loop_id == ctx.loop_id and n.kind not in ("load", "phi") and n.id not in skip_nodes
    ]
    orders = ctx.pipeline_plan.orders
    if orders and len(raw_inloop) > 1:
        # Dependency-safe Kahn list scheduling honoring `PipelinePlan.orders` (preserving all RAW edges!)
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
        inloop_nodes: list[Node] = []
        while ready:
            ready.sort(key=lambda nid: (orders.get(nid, 10**6), topo_idx[nid]))
            u = ready.pop(0)
            inloop_nodes.append(ctx.graph.nodes[u])
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
    else:
        inloop_nodes = raw_inloop

    for n in inloop_nodes:
        ins = ctx.graph.in_edges(n.id)
        if n.kind in ("wgmma", "mma"):
            wi = ctx.wgmmas[n.id]
            for op_edge in (wi.a_edge, wi.b_edge):
                if op_edge.id in prep_out_by_eid and prep_out_wait and op_edge.id not in waited_prep_outs:
                    lines.extend(prep_out_wait[op_edge.id])
                    waited_prep_outs.add(op_edge.id)
                elif op_edge.src_op in ctx.inloop_loads:
                    _ensure_load_waited(op_edge.src_op)

            # Resolve A operand (RS register tensor OR SS SMEM descriptor)
            if wi.a_edge.id in prep_out_by_eid and prep_out_slot_expr:
                p_slot = prep_out_slot_expr[wi.a_edge.id]
                if wi.a_is_smem:
                    a_expr = p_slot
                else:
                    a_expr = f"_wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = {p_slot}.load({wi.dot_a_layout_var})")
            elif wi.a_edge.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[wi.a_edge.id]
                src_v = val_of[wi.a_edge.src_op]
                need_p = (wi.a_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(wi.a_edge.src_op, False) ^ wi.is_dual
                lines.append(f"{indent}{br.var_name}.store(gl.permute({src_v}, (1, 0)))" if need_p else f"{indent}{br.var_name}.store({src_v})")
                lines.append(f"{indent}hopper.fence_async_shared()")
                a_expr = br.var_name
            elif wi.a_edge.src_op in all_loads:
                lb = all_loads[wi.a_edge.src_op]
                s_expr = slot_expr_for_load[lb.node_id]
                if wi.a_is_smem:
                    a_expr = _wgmma_smem_operand_expr(lb, s_expr, wi.a_edge, wi)
                else:
                    need_t = (wi.a_edge.view_perm == (1, 0)) ^ lb.hbm_transpose ^ wi.is_dual
                    a_expr = f"_wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = {_smem_slot_load_expr(ctx, lb, s_expr, wi.dot_a_layout_var, need_transpose=need_t)}")
                    _maybe_early_release(lb.node_id)
            else:
                raw_a = val_of[wi.a_edge.src_op]
                src_lv = ctx.node_reg_layout.get(wi.a_edge.src_op)
                if wi.paired_k_rw is not None:
                    perm_e = _build_f2_axis_perm_gluon_expr(
                        raw_a, (wi.m_dim, wi.k_dim), tuple(wi.paired_k_rw["P_k_rows"]), int(wi.paired_k_rw.get("c_k", 0)), axis=1
                    )
                    a_expr = f"_wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = gl.convert_layout({perm_e}, {wi.dot_a_layout_var})")
                elif src_lv != wi.dot_a_layout_var:
                    need_t = (wi.a_edge.view_perm == (1, 0)) ^ ctx.node_transposed.get(wi.a_edge.src_op, False) ^ wi.is_dual
                    src_t = f"gl.permute({raw_a}, (1, 0))" if need_t else raw_a
                    a_expr = f"_wa_{n.id}"
                    lines.append(f"{indent}{a_expr} = gl.convert_layout({src_t}, {wi.dot_a_layout_var})")
                else:
                    a_expr = raw_a

            # Resolve B operand (always SMEM descriptor on Hopper WGMMA)
            if wi.b_edge.id in prep_out_by_eid and prep_out_slot_expr:
                b_expr = f"{prep_out_slot_expr[wi.b_edge.id]}.permute((1, 0))"
            elif wi.b_edge.id in ctx.scratch_bridges:
                br = ctx.scratch_bridges[wi.b_edge.id]
                if wi.b_edge.src_op in all_loads:
                    lb = all_loads[wi.b_edge.src_op]
                    s_expr = slot_expr_for_load[lb.node_id]
                    tmp_l = f"_blk_br_{wi.b_edge.id}"
                    lines.append(f"{indent}{tmp_l}: gl.constexpr = {_blocked_layout_expr(br.shape, lb.elem_bits, ctx.num_warps)}")
                    need_p = (lb.phys_shape != br.shape) or ((wi.b_edge.view_perm != (1, 0)) and not lb.hbm_transpose and not wi.is_dual)
                    ld_e = f"{s_expr}.permute((1, 0)).load({tmp_l})" if need_p else f"{s_expr}.load({tmp_l})"
                    lines.append(f"{indent}_tmp_br_{wi.b_edge.id} = {ld_e}")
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

            out_v = f"_v{n.id}"
            async_str = "True" if (is_async_wgmma and wi.can_be_async) else "False"
            if wi.clear_accum or wi.acc_edge is None:
                z_v = f"_z_{n.id}"
                lines.append(f"{indent}{z_v} = gl.zeros(({wi.m_dim}, {wi.n_dim}), dtype={_gl_dtype(wi.acc_dtype)}, layout={wi.mma_layout_var})")
                lines.append(f"{indent}{out_v} = hopper.warpgroup_mma({a_expr}, {b_expr}, {z_v}, use_acc=False, is_async={async_str})")
            else:
                lines.append(f"{indent}{out_v} = hopper.warpgroup_mma({a_expr}, {b_expr}, {val_of[wi.acc_edge.src_op]}, is_async={async_str})")
            val_of[n.id] = out_v
            continue

        in_exprs: list[str] = []
        dst_lv = ctx.node_reg_layout[n.id]
        for ie in ins:
            if ie.id in prep_out_by_eid and prep_out_slot_expr:
                if prep_out_wait and ie.id not in waited_prep_outs:
                    lines.extend(prep_out_wait[ie.id])
                    waited_prep_outs.add(ie.id)
                rv = f"_po_{ie.id}"
                lines.append(f"{indent}{rv} = {prep_out_slot_expr[ie.id]}.load({dst_lv})")
                in_exprs.append(rv)
            elif ie.src_op in all_loads:
                lb = all_loads[ie.src_op]
                if not lb.is_prologue:
                    _ensure_load_waited(lb.node_id)
                need_t = (ie.view_perm == (1, 0)) ^ lb.hbm_transpose ^ ctx.node_transposed.get(n.id, False)
                rv = f"_ld_{ie.id}"
                lines.append(f"{indent}{rv} = {_smem_slot_load_expr(ctx, lb, slot_expr_for_load[lb.node_id], dst_lv, need_transpose=need_t)}")
                if not lb.is_prologue:
                    _maybe_early_release(lb.node_id)
                in_exprs.append(rv)
            else:
                in_exprs.append(val_of[ie.src_op])

        out_v = f"_v{n.id}"
        if n.kind == "elem" and n.attrs.get("op") == "tt.make_range":
            lv = ctx.node_reg_layout.get(n.id)
            if lv is None:
                raise GluonLoweringUnsupported(f"make_range node '{n.name}' has no register layout")
            st = int(n.attrs.get("start", 0))
            en = int(n.attrs.get("end", int(n.shape[0]) if n.shape else 0))
            lines.append(f"{indent}{out_v} = gl.arange({st}, {en}, layout={lv})")
            val_of[n.id] = out_v
            continue
        if n.kind == "cast":
            lines.append(f"{indent}{out_v} = {in_exprs[0]}.to({_gl_dtype(n.dtype)})")
        elif n.kind == "broadcast":
            lines.append(f"{indent}{out_v} = {_emit_broadcast_expr(ctx, n, ins[0].src_op, in_exprs[0])}")
        elif n.kind == "reduce":
            lines.append(f"{indent}{out_v} = gl.{n.attrs.get('reduce_type', 'sum')}({in_exprs[0]}, axis={int(n.attrs.get('axis', 1))})")
        elif n.kind == "elem":
            lines.extend(_emit_elem_node_lines(n, in_exprs, out_v, indent, ctx))
        else:
            raise GluonLoweringUnsupported(f"Unsupported in-loop node kind: {n.kind} ({n.name})")
        val_of[n.id] = out_v

    return lines, val_of


def _emit_scratch_allocs(ctx: _LowerContext, indent: str) -> list[str]:
    lines: list[str] = []
    for eid, br in ctx.scratch_bridges.items():
        if br.var_name.startswith("_epi_"):
            continue
        eb = ctx.graph.edges[eid].elem_bits
        lines.append(
            f"{indent}{br.var_name}_sl: gl.constexpr = gl.NVMMASharedLayout("
            f"swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={eb}, rank=2, transposed=False)"
        )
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

    # Raw-pointer / reduce / elementwise / dot path (non-TMA-descriptor graphs)
    has_mma = any(n.kind in ("wgmma", "mma") for n in graph.nodes.values())
    uses_desc = any(
        n.kind in ("load", "store") and bool(n.attrs.get("is_descriptor"))
        for n in graph.nodes.values()
    )
    if (not has_mma) or (not uses_desc):
        from laypipe.backends.triton.raw_lower import lower_raw_triton_to_gluon
        return lower_raw_triton_to_gluon(graph, lp, pp, arch=arch)

    ctx = _analyze_lowering(graph, lp, pp, reg_profile=rp, arch=arch)
    func_name = f"lp_gl_{re.sub(r'[^0-9a-zA-Z_]', '_', graph.name or 'lp_kernel')}"

    if pp.warp_specialize and ctx.inloop_loads:
        if pp.prep_mode in ("producer_unified", "producer_split") and ctx.prep_ops:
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
        desc_specs=ctx.desc_specs,
        repack_fns=ctx.repack_fns,
        num_warps=ctx.num_warps,
        metadata={
            "warp_specialize": pp.warp_specialize,
            "prep_mode": pp.prep_mode,
            "num_stages": pp.num_stages,
            "dual_wgmmas": sorted(ctx.dual_wgmmas),
            "paired_k_wgmmas": sorted(ctx.paired_k_by_op.keys()),
            "gf2_128b_loads": sorted(ctx.gf2_layout_vars.keys()),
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
    "build_w8a16_128b_shared_linear_bases",
    "lower_triton_to_gluon",
    "make_f2_2d_repacker",
    "make_f2_axis_repacker",
    "make_transpose_repacker",
    "make_w8a16_128b_repacker",
]
