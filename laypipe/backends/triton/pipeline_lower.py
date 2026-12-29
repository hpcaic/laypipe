"""LayPipe Triton/Gluon Pipeline Schedule Emitters (`laypipe/backends/triton/pipeline_lower.py`).

Layer 3 of `laypipe/backends/triton/` (mirrors `laypipe/backends/tilelang/pipeline_lower.py`):
Deterministically lowers an analyzed `_LowerContext` into one of the 3 LayPipe `PipelinePlan` modes:
  1. `emit_1group_kernel`: 1-Group (`warp_specialize=False`, zero-division ring counters, 1G Asymmetric Early-Release)
  2. `emit_ws_consumer_kernel`: 2-Role Warp-Specialized (`prep_mode="consumer"`, asymmetric `versions`, `Early_Release`, `worker_num_regs`)
  3. `emit_ws_prep_offload_kernel`: Producer Data-Prep Offload (`producer_unified` 2-Role 4w & `producer_split` 3-Role Load+Prep+Cons).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from laypipe.backends.triton.lower import _LoadBufPlan, _LowerContext, _PhiInfo


_GLUON_HEADER: tuple[str, ...] = (
    "import triton.experimental.gluon as gluon",
    "import triton.experimental.gluon.language as gl",
    "from triton.experimental.gluon.language.nvidia import hopper",
    "from triton.experimental.gluon.language.nvidia.hopper import tma, mbarrier",
    "",
)


# ---------------------------------------------------------------------------
# Shared Ring-Counter, SMEM/Mbarrier & TMA Helpers (Zero Boilerplate Duplication)
# ---------------------------------------------------------------------------

def _k_expr(ctx: _LowerContext, idx_expr: str) -> str:
    if ctx.loop_lb == "0":
        return f"({idx_expr} * {ctx.loop_step})"
    return f"(({ctx.loop_lb}) + {idx_expr} * {ctx.loop_step})"


def _emit_num_iters(ctx: _LowerContext, ind: str) -> str:
    if ctx.loop_lb == "0":
        return f"{ind}_num_iters = gl.maximum(0, (({ctx.loop_ub}) + {ctx.loop_step - 1}) // {ctx.loop_step})"
    return f"{ind}_num_iters = gl.maximum(0, (({ctx.loop_ub}) - ({ctx.loop_lb}) + {ctx.loop_step - 1}) // {ctx.loop_step})"


def _find_causal_mask(ctx: _LowerContext) -> dict[str, Any] | None:
    if not ctx.pipeline_plan.causal_mask_peel:
        return None
    for n in ctx.graph.nodes.values():
        if n.kind == "elem" and n.loop_id == ctx.loop_id and n.attrs.get("causal_mask") is not None:
            return n.attrs["causal_mask"]
    return None


def _emit_causal_main_iters(ctx: _LowerContext, cm: dict[str, Any], ind: str) -> str:
    """Compute exact leading unmasked iteration count `_main_iters` (0.._main_iters-1 are 100% unmasked!)."""
    q_b = str(cm["q_base_expr"])
    step = max(1, int(ctx.loop_step))
    col_d = int(cm["col_dim"])
    slack = (step - col_d) + (1 if cm["cmp"] == ">=" else 0)
    lb_sub = "" if ctx.loop_lb == "0" else f" - ({ctx.loop_lb})"
    adj = f" + ({slack})" if slack != 0 else ""
    return f"{ind}_main_iters = gl.minimum(_num_iters, gl.maximum(0, ({q_b}){lb_sub}{adj}) // {step})"


def _emit_ring_init(s_var: str, ph_var: str, depth: int, ind: str, prev_var: str | None = None) -> list[str]:
    """Initialize zero-division ring-buffer `(slot, phase)` counters before a `for _ki` loop."""
    if depth <= 1:
        return []
    out = [f"{ind}{s_var} = 0", f"{ind}{ph_var} = 0"]
    if prev_var is not None:
        out.append(f"{ind}{prev_var} = 0")
    return out


def _emit_ring_step(s_var: str, ph_var: str, depth: int, ind: str, prev_var: str | None = None) -> list[str]:
    """Advance zero-division ring-buffer `(slot, phase)` counters at end of a `for _ki` loop body."""
    if depth <= 1:
        return []
    out: list[str] = []
    if prev_var is not None:
        out.append(f"{ind}{prev_var} = {s_var}")
    if depth == 2:
        out.extend([
            f"{ind}{s_var} = {s_var} ^ 1",
            f"{ind}if {s_var} == 0:",
            f"{ind}    {ph_var} = {ph_var} ^ 1",
        ])
        return out
    out.extend([
        f"{ind}{s_var} = {s_var} + 1",
        f"{ind}if {s_var} == {depth}:",
        f"{ind}    {s_var} = 0",
        f"{ind}    {ph_var} = {ph_var} ^ 1",
    ])
    return out


def _slot_phase_exprs(s_var: str, ph_var: str, depth: int) -> tuple[str, str]:
    return ("0", "(_ki & 1)") if depth <= 1 else (s_var, ph_var)


def _emit_tma_producer_step(
    ctx: _LowerContext,
    lb: _LoadBufPlan,
    ind: str,
    *,
    iter_expr: str = "_ki",
    skip_wait: bool = False,
) -> list[str]:
    """Emit one producer TMA ring-buffer step: `wait(_empty) -> expect(_full) -> tma.async_copy -> ring_step`."""
    from laypipe.backends.triton.lower import _subst_ivar

    v = lb.depth
    s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v)
    coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, iter_expr)) for c in lb.phys_coords)
    lines: list[str] = []
    if not skip_wait:
        lines.extend([
            f"{ind}if {iter_expr} >= {v}:",
            f"{ind}    mbarrier.wait(_empty_{lb.node_id}.index({s_e}), {ph_e} ^ 1)",
        ])
    lines.extend([
        f"{ind}mbarrier.expect(_full_{lb.node_id}.index({s_e}), {lb.tile_bytes})",
        f"{ind}tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], "
        f"_full_{lb.node_id}.index({s_e}), _smem_{lb.node_id}.index({s_e}))",
    ])
    lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v, ind))
    return lines


def _emit_producer_transpose_body(
    ctx: _LowerContext,
    loads: list[_LoadBufPlan],
    pi: str,
    pbi: str,
    *,
    m_split_load_ids: set[int] = frozenset(),
    half_inloop: dict[int, _LoadBufPlan] | None = None,
    m_half: int = 0,
) -> list[str]:
    """Emit 4-warp Producer WG0 body with K-first 1-step TMA lookahead + F0 2D micro-tile V->VT transpose.

    Overlaps `TMA(K[ki+1])` and `TMA(V[ki+1] -> _vraw)` with 2D bilateral `ldmatrix + prmt.b32 + st.shared.v4`
    transpose of `V[ki] -> VT[ki]`, hiding transpose latency completely behind Consumer `QK + Softmax`!
    Uses Gluon's partition-local `gl.barrier()` (`bar.sync 2, 128`) for zero-race 4-warp Producer sync.
    """
    from laypipe.backends.triton.lower import (
        _bilateral_transpose_blocked_expr,
        _build_f2_axis_perm_gluon_expr,
        _subst_ivar,
    )

    direct_loads = [lb for lb in loads if lb.node_id not in ctx.producer_trans_bridges]
    trans_loads = [lb for lb in loads if lb.node_id in ctx.producer_trans_bridges]
    lines: list[str] = []

    for lb in trans_loads:
        br = ctx.producer_trans_bridges[lb.node_id]
        lines.append(
            f"{pi}_blk_pt_{lb.node_id}: gl.constexpr = "
            f"{_bilateral_transpose_blocked_expr(lb.phys_shape, lb.elem_bits, 4, br.microtile)}"
        )
    for lb in loads:
        lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, pi))

    def _emit_direct_step(lb: _LoadBufPlan, ind: str, iter_expr: str, skip_wait: bool) -> list[str]:
        if lb.node_id in m_split_load_ids and half_inloop is not None:
            hlb = half_inloop[lb.node_id]
            v = hlb.depth
            s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v)
            c0_b = _subst_ivar(hlb.phys_coords[0], ctx.loop_ivar, _k_expr(ctx, iter_expr))
            c1_b = _subst_ivar(hlb.phys_coords[1], ctx.loop_ivar, _k_expr(ctx, iter_expr))
            out_s: list[str] = []
            if not skip_wait:
                out_s.extend([
                    f"{ind}if {iter_expr} >= {v}:",
                    f"{ind}    mbarrier.wait(_empty_{lb.node_id}_0.index({s_e}), {ph_e} ^ 1)",
                ])
            out_s.extend([
                f"{ind}mbarrier.expect(_full_{lb.node_id}_0.index({s_e}), {hlb.tile_bytes})",
                f"{ind}tma.async_copy_global_to_shared({hlb.param_name}, [{c0_b}, {c1_b}], "
                f"_full_{lb.node_id}_0.index({s_e}), _smem_{lb.node_id}_0.index({s_e}))",
            ])
            if not skip_wait:
                out_s.extend([
                    f"{ind}if {iter_expr} >= {v}:",
                    f"{ind}    mbarrier.wait(_empty_{lb.node_id}_1.index({s_e}), {ph_e} ^ 1)",
                ])
            out_s.extend([
                f"{ind}mbarrier.expect(_full_{lb.node_id}_1.index({s_e}), {hlb.tile_bytes})",
                f"{ind}tma.async_copy_global_to_shared({hlb.param_name}, [({c0_b}) + {m_half}, {c1_b}], "
                f"_full_{lb.node_id}_1.index({s_e}), _smem_{lb.node_id}_1.index({s_e}))",
            ])
            out_s.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v, ind))
            return out_s
        return _emit_tma_producer_step(ctx, lb, ind, iter_expr=iter_expr, skip_wait=skip_wait)

    # Iter-0 TMA prologue: push K[0] & V[0] -> _vraw immediately so Consumer starts QK_0 with 0 stall!
    lines.append(f"{pi}if _num_iters > 0:")
    for lb in direct_loads:
        lines.extend(_emit_direct_step(lb, pbi, "0", skip_wait=True))
    for lb in trans_loads:
        c0_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "0")) for c in lb.phys_coords)
        lines.extend([
            f"{pbi}mbarrier.expect(_vraw_full_{lb.node_id}.index(0), {lb.tile_bytes})",
            f"{pbi}tma.async_copy_global_to_shared({lb.param_name}, [{c0_s}], "
            f"_vraw_full_{lb.node_id}.index(0), _vraw_{lb.node_id})",
        ])

    # Main Producer loop: stay 1 step ahead on direct_loads (K) and overlap TMA(V[ki+1]) with V[ki]->VT[ki]!
    lines.append(f"{pi}for _ki in range(_num_iters):")
    if direct_loads:
        lines.append(f"{pbi}if (_ki + 1) < _num_iters:")
        for lb in direct_loads:
            lines.extend(_emit_direct_step(lb, pbi + "    ", "(_ki + 1)", skip_wait=False))
    for lb in trans_loads:
        br = ctx.producer_trans_bridges[lb.node_id]
        v = lb.depth
        s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v)
        c_nxt = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "(_ki + 1)")) for c in lb.phys_coords)
        lines.extend([
            f"{pbi}mbarrier.wait(_vraw_full_{lb.node_id}.index(0), _ki & 1)",
            f"{pbi}_x_pt_{lb.node_id} = _vraw_{lb.node_id}.load(_blk_pt_{lb.node_id})",
            f"{pbi}gl.barrier()",
            f"{pbi}if (_ki + 1) < _num_iters:",
            f"{pbi}    mbarrier.expect(_vraw_full_{lb.node_id}.index(0), {lb.tile_bytes})",
            f"{pbi}    tma.async_copy_global_to_shared({lb.param_name}, [{c_nxt}], "
            f"_vraw_full_{lb.node_id}.index(0), _vraw_{lb.node_id})",
            f"{pbi}_xt_pt_{lb.node_id} = gl.permute(_x_pt_{lb.node_id}, (1, 0))",
        ])
        st_e = f"_xt_pt_{lb.node_id}"
        if br.paired_k is not None:
            st_e = _build_f2_axis_perm_gluon_expr(st_e, br.shape, br.paired_k[0], br.paired_k[1], axis=1)
        lines.extend([
            f"{pbi}if _ki >= {v}:",
            f"{pbi}    mbarrier.wait(_empty_{lb.node_id}.index({s_e}), {ph_e} ^ 1)",
            f"{pbi}_smem_{lb.node_id}.index({s_e}).store({st_e})",
            f"{pbi}hopper.fence_async_shared()",
            f"{pbi}gl.barrier()",
            f"{pbi}mbarrier.arrive(_full_{lb.node_id}.index({s_e}), count=1)",
        ])
        lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v, pbi))
    return lines


def _emit_load_buf_alloc(lb: _LoadBufPlan, depth: int, ind: str, *, with_full_empty: bool, need_empty: bool = True) -> list[str]:
    from laypipe.backends.triton.lower import _gl_dtype

    lines = [
        f"{ind}_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
        f"swizzle_byte_width={lb.swizzle_bytes}, element_bitwidth={lb.elem_bits}, rank=2, transposed=False)",
        f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory("
        f"{_gl_dtype(lb.dtype)}, [{depth}, {lb.phys_shape[0]}, {lb.phys_shape[1]}], _sl_{lb.node_id})",
    ]
    if with_full_empty:
        lines.append(f"{ind}_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch={depth})")
        if need_empty:
            lines.append(f"{ind}_empty_{lb.node_id} = mbarrier.allocate_mbarrier(batch={depth})")
        lines.append(f"{ind}for _s in gl.static_range({depth}):")
        lines.append(f"{ind}    mbarrier.init(_full_{lb.node_id}.index(_s), count=1)")
        if need_empty:
            lines.append(f"{ind}    mbarrier.init(_empty_{lb.node_id}.index(_s), count=1)")
    return lines


def _emit_async_wgmma_wait(var_names: list[str], num_outstanding: int, ind: str) -> str:
    deps_tuple = f"({var_names[0]},)" if len(var_names) == 1 else f"({', '.join(var_names)})"
    lhs = var_names[0] if len(var_names) == 1 else ", ".join(var_names)
    return f"{ind}{lhs} = hopper.warpgroup_mma_wait(num_outstanding={num_outstanding}, deps={deps_tuple})"


def _emit_tuple_expr(items: list[str]) -> str:
    return f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"


def _plan_cross_iter_modulo(ctx: _LowerContext) -> dict[str, Any] | None:
    """Partition a chained 2-stage WGMMA + SFU loop (`GEMM1 -> SFU1 -> SFU2 -> GEMM2`) for
    cross-iteration compute modulo scheduling (`GEMM1[k+1] || SFU2[k] -> GEMM2[k] || SFU1[k+1]` + `wait_wgmma(1)`).

    Returns None if the loop does not satisfy every safety invariant.
    """
    from laypipe.backends.triton.lower import _has_inloop_scratch, _scheduled_inloop_nodes

    if (
        not ctx.pipeline_plan.cross_iter_compute_overlap
        or ctx.pipeline_plan.ping_pong
        or ctx.sub_k_wgmmas
        or ctx.prep_ops
        or _has_inloop_scratch(ctx)
        or len(ctx.wgmmas) != 2
    ):
        return None

    inloop_nodes = _scheduled_inloop_nodes(ctx)
    inloop_ids = {n.id for n in inloop_nodes}
    w_list = [n.id for n in inloop_nodes if n.id in ctx.wgmmas]
    if len(w_list) != 2:
        return None
    g1_id, g2_id = w_list[0], w_list[1]
    wi1, wi2 = ctx.wgmmas[g1_id], ctx.wgmmas[g2_id]

    # Stage 1 (`g1`) must be non-loop-carried SS-WGMMA reading prologue/in-loop direct async shared loads
    if (not wi1.a_is_smem) or (not wi1.b_is_smem) or (wi1.acc_phi_id is not None):
        return None
    if any(oe.is_loop_carried for oe in ctx.graph.out_edges(g1_id)):
        return None
    k_load_ids: set[int] = set()
    for e_op in (wi1.a_edge, wi1.b_edge):
        if e_op.src_op in ctx.inloop_loads:
            k_load_ids.add(e_op.src_op)
        elif e_op.src_op not in ctx.prologue_2d_loads:
            return None
    if not k_load_ids:
        return None

    # Stage 2 (`g2`) must update a loop-carried accumulator phi and read disjoint in-loop shared loads
    g2_fused_add: int | None = None
    g2_phi_id: int | None = wi2.acc_phi_id
    if g2_id in ctx.scaled_acc_fusions:
        g2_fused_add, g2_phi_id, _ = ctx.scaled_acc_fusions[g2_id]
    if g2_phi_id is None:
        for oe in ctx.graph.out_edges(g2_id):
            if oe.is_loop_carried and oe.dst_op in ctx.phis:
                g2_phi_id = oe.dst_op
                break
    if g2_phi_id is None:
        return None
    # Ensure `g2` has no un-fused post-GEMM intra-iter consumer (so `g2` can stay async until wait(0))
    for oe in ctx.graph.out_edges(g2_id):
        if (not oe.is_loop_carried) and oe.dst_op in inloop_ids and oe.dst_op != g2_fused_add:
            return None
    v_load_ids: set[int] = set()
    for e_op in (wi2.a_edge, wi2.b_edge):
        if e_op.src_op in ctx.inloop_loads:
            v_load_ids.add(e_op.src_op)
    if not v_load_ids or (k_load_ids & v_load_ids):
        return None
    # Verify all in-loop loads are strictly partitioned into `k_load_ids` vs `v_load_ids` and have depth >= 2
    if (k_load_ids | v_load_ids) != set(ctx.inloop_loads.keys()):
        return None
    if any(ctx.inloop_loads[lid].depth < 2 for lid in (k_load_ids | v_load_ids)):
        return None

    # Partition in-loop non-load nodes into `stage1_gemm = {g1_id}`, `stage2_nodes` (`sfu2 + g2`), and `sfu1_nodes`
    adj: dict[int, list[int]] = {}
    for e in ctx.graph.edges.values():
        if (not e.is_loop_carried) and e.src_op in inloop_ids and e.dst_op in inloop_ids:
            adj.setdefault(e.src_op, []).append(e.dst_op)

    stage2_seed: set[int] = {g2_id}
    if g2_fused_add is not None:
        stage2_seed.add(g2_fused_add)
    # Any op touching `g2_phi_id` (e.g., `acc_o *= m_scale`) must run AFTER `PV[k-1]` drains!
    for oe in ctx.graph.out_edges(g2_phi_id):
        if (not oe.is_loop_carried) and oe.dst_op in inloop_ids:
            stage2_seed.add(oe.dst_op)
    # Immediate `cast` producing `g2`'s A-operand (`P = p_cur.to(fp16/fp8)`) must run AFTER `PV[k-1]` drains!
    if wi2.a_edge.src_op in inloop_ids:
        a_src = ctx.graph.nodes[wi2.a_edge.src_op]
        if a_src.kind == "cast" and all(oe.dst_op == g2_id for oe in ctx.graph.out_edges(a_src.id) if not oe.is_loop_carried):
            stage2_seed.add(a_src.id)

    # Forward closure from `stage2_seed` inside the loop
    stage2_nodes: set[int] = set()
    st = list(stage2_seed)
    while st:
        u = st.pop()
        if u in stage2_nodes or u not in inloop_ids:
            continue
        stage2_nodes.add(u)
        st.extend(adj.get(u, ()))

    # Pull any `broadcast` node whose ONLY intra-iter consumers are in `stage2_nodes` into `stage2_nodes`
    # (prevents carrying a huge `(M, D)` broadcast across iterations instead of a tiny `(M,)` row vector!)
    changed = True
    while changed:
        changed = False
        for nd in inloop_nodes:
            if nd.id in stage2_nodes or nd.id == g1_id or nd.kind != "broadcast":
                continue
            outs_in = [oe.dst_op for oe in ctx.graph.out_edges(nd.id) if (not oe.is_loop_carried) and oe.dst_op in inloop_ids]
            if outs_in and all(dst in stage2_nodes for dst in outs_in):
                stage2_nodes.add(nd.id)
                changed = True

    if g1_id in stage2_nodes:
        return None
    sfu1_nodes = inloop_ids - {g1_id} - stage2_nodes
    if not sfu1_nodes:
        return None

    # Soundness: `sfu1_nodes` must not read `v_load_ids` or `stage2_nodes`; `stage2_nodes` must not read `k_load_ids`
    for e in ctx.graph.edges.values():
        if e.is_loop_carried:
            continue
        if e.dst_op in sfu1_nodes and (e.src_op in v_load_ids or e.src_op in stage2_nodes):
            return None
        if e.dst_op in stage2_nodes and (e.src_op in k_load_ids or e.src_op == g1_id):
            return None

    carry_nids = sorted({
        e.src_op for e in ctx.graph.edges.values()
        if (not e.is_loop_carried) and e.src_op in sfu1_nodes and e.dst_op in stage2_nodes
    })
    sfu1_phis = [p for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in sfu1_nodes]
    stage2_phis = [p for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in stage2_nodes]
    if len(sfu1_phis) + len(stage2_phis) != sum(1 for p in ctx.phis.values() if p.back_edge is not None):
        return None

    return {
        "g1_id": g1_id,
        "g2_id": g2_id,
        "k_loads": [ctx.inloop_loads[lid] for lid in sorted(k_load_ids)],
        "v_loads": [ctx.inloop_loads[lid] for lid in sorted(v_load_ids)],
        "sfu1_nodes": sfu1_nodes,
        "stage2_nodes": stage2_nodes,
        "carry_nids": carry_nids,
        "sfu1_phis": sfu1_phis,
        "stage2_phis": stage2_phis,
    }


def _emit_modulo_consumer_body(
    ctx: _LowerContext,
    mplan: dict[str, Any],
    loads: list[_LoadBufPlan],
    pro_vars: dict[int, str],
    ci: str,
    *,
    m_row_offset: str | None = None,
    m_row_dim: int | None = None,
) -> list[str]:
    """Emit cross-iteration modulo Consumer body (`GEMM1[k+1] || SFU2[k] -> GEMM2[k] || SFU1[k+1]` + `wait_wgmma(1)`).

    Shared identically by BOTH 1-Consumer WS (`emit_ws_consumer_kernel`) and 2-Consumer Split-M WS
    (`emit_ws_2consumer_kernel`, including `producer_transpose`). Supports Causal Mask Peeling (`_main_iters`)!
    """
    from laypipe.backends.triton.lower import _emit_inloop_compute_body

    g1_id: int = mplan["g1_id"]
    g2_id: int = mplan["g2_id"]
    k_loads: list[_LoadBufPlan] = mplan["k_loads"]
    v_loads: list[_LoadBufPlan] = mplan["v_loads"]
    sfu1_nodes: set[int] = mplan["sfu1_nodes"]
    stage2_nodes: set[int] = mplan["stage2_nodes"]
    carry_nids: list[int] = mplan["carry_nids"]
    sfu1_phis = mplan["sfu1_phis"]
    stage2_phis = mplan["stage2_phis"]
    cm_peel = _find_causal_mask(ctx)

    lines: list[str] = []
    for lb in loads:
        lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ci))
    if cm_peel is not None:
        lines.append(_emit_causal_main_iters(ctx, cm_peel, ci))

    def _slot_wait_for(sub_loads: list[_LoadBufPlan], ind: str) -> tuple[dict[int, str], dict[int, list[str]]]:
        smap: dict[int, str] = {plb.node_id: f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()}
        wmap: dict[int, list[str]] = {}
        for lb in sub_loads:
            s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
            smap[lb.node_id] = f"_smem_{lb.node_id}.index({s_e})"
            wmap[lb.node_id] = [f"{ind}mbarrier.wait(_full_{lb.node_id}.index({s_e}), {ph_e})"]
        return smap, wmap

    def _release_and_step(sub_loads: list[_LoadBufPlan], ind: str, do_step: bool = True) -> list[str]:
        out: list[str] = []
        for lb in sub_loads:
            s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
            out.append(f"{ind}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")
            if do_step:
                out.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ind))
        return out

    lines.append(f"{ci}if _num_iters > 0:")
    bi = ci + "    "

    # --- 1. Prologue (`t = 0`): wait K[0] -> GEMM1[0] (async) -> wait(0) -> release K[0] -> SFU1[0] ---
    k_smap_p, k_wmap_p = _slot_wait_for(k_loads, bi)
    g1_p_lines, g1_p_val = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=k_smap_p, wait_before_load=k_wmap_p,
        is_async_wgmma=False, only_nodes={g1_id}, force_async_wgmmas={g1_id}, var_prefix="p0_",
        k_iter_expr="0", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
    )
    lines.extend(g1_p_lines)
    lines.append(_emit_async_wgmma_wait([g1_p_val[g1_id]], 0, bi))
    lines.extend(_release_and_step(k_loads, bi, do_step=True))

    # Prologue `t = 0`: apply causal mask (note: `t = 0` runs only once per CTA, and handles `bx == 0`!)
    sfu1_p_lines, sfu1_p_val = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=k_smap_p,
        is_async_wgmma=False, only_nodes=sfu1_nodes, initial_val_of={g1_id: g1_p_val[g1_id]}, var_prefix="p0_",
        skip_causal_mask=False, k_iter_expr="0", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
    )
    lines.extend(sfu1_p_lines)
    carry_map: dict[int, str] = {nid: f"_cm_c_{nid}" for nid in carry_nids}
    for nid in carry_nids:
        lines.append(f"{bi}{carry_map[nid]} = {sfu1_p_val[nid]}")
    for p in sfu1_phis:
        lines.append(f"{bi}{p.var_name} = {sfu1_p_val[p.back_edge.src_op]}")

    def _emit_steady_step(loop_ind: str, *, skip_mask: bool, vp_tag: str) -> list[str]:
        sl: list[str] = []
        k_smap_l, k_wmap_l = _slot_wait_for(k_loads, loop_ind)
        v_smap_l, v_wmap_l = _slot_wait_for(v_loads, loop_ind)
        g1_l_lines, g1_l_val = _emit_inloop_compute_body(
            ctx, indent=loop_ind, pro_vars=pro_vars, slot_expr_for_load=k_smap_l, wait_before_load=k_wmap_l,
            is_async_wgmma=False, only_nodes={g1_id}, force_async_wgmmas={g1_id}, var_prefix=f"{vp_tag}1_",
            skip_causal_mask=skip_mask, k_iter_expr="_ki", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
        )
        sl.extend(g1_l_lines)
        g2_l_lines, g2_l_val = _emit_inloop_compute_body(
            ctx, indent=loop_ind, pro_vars=pro_vars, slot_expr_for_load=v_smap_l, wait_before_load=v_wmap_l,
            is_async_wgmma=False, only_nodes=stage2_nodes, initial_val_of=carry_map,
            force_async_wgmmas={g2_id}, var_prefix=f"{vp_tag}2_",
            skip_causal_mask=skip_mask, k_iter_expr="(_ki - 1)", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
        )
        sl.extend(g2_l_lines)
        sl.append(_emit_async_wgmma_wait([g1_l_val[g1_id]], 1, loop_ind))
        sl.extend(_release_and_step(k_loads, loop_ind, do_step=True))
        sfu1_l_lines, sfu1_l_val = _emit_inloop_compute_body(
            ctx, indent=loop_ind, pro_vars=pro_vars, slot_expr_for_load=k_smap_l,
            is_async_wgmma=False, only_nodes=sfu1_nodes, initial_val_of={g1_id: g1_l_val[g1_id]}, var_prefix=f"{vp_tag}1_",
            skip_causal_mask=skip_mask, k_iter_expr="_ki", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
        )
        sl.extend(sfu1_l_lines)
        for nid in carry_nids:
            sl.append(f"{loop_ind}{carry_map[nid]} = {sfu1_l_val[nid]}")
        for p in sfu1_phis:
            sl.append(f"{loop_ind}{p.var_name} = {sfu1_l_val[p.back_edge.src_op]}")
        sl.append(_emit_async_wgmma_wait([g2_l_val[g2_id]], 0, loop_ind))
        sl.extend(_release_and_step(v_loads, loop_ind, do_step=True))
        for p in stage2_phis:
            sl.append(f"{loop_ind}{p.var_name} = {g2_l_val[p.back_edge.src_op]}")
        return sl

    # --- 2. Steady-State (`t = 1 .. _num_iters - 1`), peeled into mask-free main + diagonal tail when causal! ---
    lbi = bi + "    "
    if cm_peel is not None:
        lines.append(f"{bi}for _ki in range(1, _main_iters):")
        lines.extend(_emit_steady_step(lbi, skip_mask=True, vp_tag="m"))
        lines.append(f"{bi}for _ki in range(gl.maximum(1, _main_iters), _num_iters):")
        lines.extend(_emit_steady_step(lbi, skip_mask=False, vp_tag="t"))
    else:
        lines.append(f"{bi}for _ki in range(1, _num_iters):")
        lines.extend(_emit_steady_step(lbi, skip_mask=False, vp_tag="m"))

    # --- 3. Epilogue (final `t = _num_iters - 1`): SFU2[N-1] + GEMM2[N-1] -> wait(0) -> release V[N-1] ---
    v_smap_e, v_wmap_e = _slot_wait_for(v_loads, bi)
    g2_e_lines, g2_e_val = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=v_smap_e, wait_before_load=v_wmap_e,
        is_async_wgmma=False, only_nodes=stage2_nodes, initial_val_of=carry_map,
        force_async_wgmmas={g2_id}, var_prefix="ep_",
        skip_causal_mask=True, k_iter_expr="(_num_iters - 1)", m_row_offset=m_row_offset, m_row_dim=m_row_dim,
    )
    lines.extend(g2_e_lines)
    lines.append(_emit_async_wgmma_wait([g2_e_val[g2_id]], 0, bi))
    lines.extend(_release_and_step(v_loads, bi, do_step=False))
    for p in stage2_phis:
        lines.append(f"{bi}{p.var_name} = {g2_e_val[p.back_edge.src_op]}")

    return lines


def _ws_shared_param_lists(ctx: _LowerContext, loads: list[_LoadBufPlan]) -> tuple[list[str], list[str], list[str], list[_PhiInfo]]:
    from laypipe.backends.triton.lower import GluonLoweringUnsupported

    pro_1d_ptrs = list(dict.fromkeys(
        str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
        for ln in list(ctx.prologue_1d_loads.values()) + list(ctx.inloop_1d_loads.values())
    ))
    load_desc_params = list(dict.fromkeys(lb.param_name for lb in loads))
    scalar_params = [p for p in ctx.runtime_params if p not in ctx.desc_params and p not in pro_1d_ptrs]
    ret_phis = [p for p in ctx.phis.values() if p.used_in_epilogue] or list(ctx.phis.values())
    if not ret_phis:
        raise GluonLoweringUnsupported("Warp-specialized Gluon lowering requires at least one loop-carried phi")
    return pro_1d_ptrs, load_desc_params, scalar_params, ret_phis


def _emit_ws_epilogue(ctx: _LowerContext, ret_phis: list[_PhiInfo], ind: str) -> list[str]:
    from laypipe.backends.triton.lower import _emit_epilogue, _emit_prologue_1d

    lines: list[str] = []
    epi_pro_vars: dict[int, str] = {}
    if any(ctx.graph.nodes[oe.dst_op].loop_id is None for lid in ctx.prologue_1d_loads for oe in ctx.graph.out_edges(lid)):
        epi_pro_lines, epi_pro_vars = _emit_prologue_1d(ctx, ind)
        lines.extend(epi_pro_lines)
    phi_vars = {p.node_id: p.var_name for p in ret_phis}
    lines.extend(_emit_epilogue(ctx, phi_vars, epi_pro_vars, ind))
    return lines


# ---------------------------------------------------------------------------
# 1. 1-Group Emitter (`warp_specialize=False`)
# ---------------------------------------------------------------------------

def emit_1group_kernel(ctx: _LowerContext, func_name: str) -> str:
    """Emit race-free 1-Group (`warp_specialize=False`) `@gluon.jit` kernel with zero-division
    ring counters, Cliff-Constrained Knapsack arbitrary per-buffer depths, and per-buffer `last_use`
    immediate prefetch (`per_buf_last_use_prefetch=True`)."""
    from laypipe.backends.triton.lower import (
        _emit_epilogue,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_prologue_2d,
        _emit_scratch_allocs,
        _has_inloop_scratch,
        _scheduled_inloop_nodes,
        _scheduled_load_use_positions,
        _subst_ivar,
    )

    S = max(1, int(ctx.pipeline_plan.num_stages))
    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    has_scratch = _has_inloop_scratch(ctx)
    async_wgmmas = [wid for wid, wi in ctx.wgmmas.items() if wi.can_be_async]
    sched_nodes = _scheduled_inloop_nodes(ctx)
    load_use_pos = _scheduled_load_use_positions(ctx, sched_nodes)

    # Check if we need multi-group Knapsack / per-buffer early-release prefetch lowering
    distinct_depths = sorted({lb.depth for lb in loads}) if loads else [S]
    early_loads = [lb for lb in loads if lb.early_release]
    smem_loads = [lb for lb in loads if not lb.early_release]
    use_per_buf = bool(ctx.pipeline_plan.per_buf_last_use_prefetch) and bool(early_loads) and bool(smem_loads)
    use_knapsack_multi = (len(distinct_depths) >= 2) or (use_per_buf and S >= 2)

    lines: list[str] = list(_GLUON_HEADER) + [
        "@gluon.jit",
        f"def {func_name}({', '.join(ctx.runtime_params)}):",
    ]
    ind = "    "
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lvar}: gl.constexpr = {lexpr}")

    pro1d_lines, pro_vars = _emit_prologue_1d(ctx, ind)
    lines.extend(pro1d_lines)
    pro2d_lines, pro2d_slots = _emit_prologue_2d(ctx, ind)
    lines.extend(pro2d_lines)

    if use_knapsack_multi and loads and max(distinct_depths) >= 2:
        # General Multi-Group Knapsack + Per-Buffer `last_use` Immediate Prefetch path!
        # Each early-release buffer (`is_ef=True`) gets its OWN independent mbarrier so it prefetches
        # immediately after its OWN last register load regardless of `PipelinePlan.orders` scheduling.
        grp_map: dict[tuple[int, bool, int], list[_LoadBufPlan]] = {}
        for lb in loads:
            is_early_full = bool(ctx.pipeline_plan.per_buf_last_use_prefetch) and lb.early_release and lb.depth >= 2
            grp_key = (lb.depth, is_early_full, lb.node_id if is_early_full else -1)
            grp_map.setdefault(grp_key, []).append(lb)
        groups = [
            (gi, d_g, is_ef, g_lbs)
            for gi, ((d_g, is_ef, _), g_lbs) in enumerate(sorted(grp_map.items(), key=lambda kv: (not kv[0][1], kv[0][0], kv[0][2])))
        ]
        std_depths = [d_g for _, d_g, is_ef, _ in groups if not is_ef]
        allow_async_multi = (len(async_wgmmas) < 2) or bool(ctx.pipeline_plan.async_wgmma_overlap)
        use_async = (not has_scratch) and bool(async_wgmmas) and allow_async_multi and all(d >= 2 for d in std_depths)

        for lb in loads:
            lines.extend(_emit_load_buf_alloc(lb, lb.depth, ind, with_full_empty=False))
        lines.extend(_emit_scratch_allocs(ctx, ind))

        for gi, d_g, is_ef, g_lbs in groups:
            lines.append(f"{ind}_bars_g{gi} = mbarrier.allocate_mbarrier(batch={d_g})")
            lines.append(f"{ind}for _s in gl.static_range({d_g}):")
            lines.append(f"{ind}    mbarrier.init(_bars_g{gi}.index(_s), count=1)")
            lines.append(f"{ind}_bytes_g{gi}: gl.constexpr = {sum(lb.tile_bytes for lb in g_lbs)}")

        lines.append(_emit_num_iters(ctx, ind))
        cm_1g_m = _find_causal_mask(ctx)
        if cm_1g_m is not None:
            lines.append(_emit_causal_main_iters(ctx, cm_1g_m, ind))

        # Prologue prefetch per depth group
        for gi, d_g, is_ef, g_lbs in groups:
            n_pro = d_g if is_ef else max(0, d_g - 1)
            if n_pro > 0:
                lines.append(f"{ind}for _p in gl.static_range({n_pro}):")
                lines.append(f"{ind}    if _p < _num_iters:")
                lines.append(f"{ind}        mbarrier.expect(_bars_g{gi}.index(_p), _bytes_g{gi})")
                for lb in g_lbs:
                    coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_p")) for c in lb.phys_coords)
                    lines.append(
                        f"{ind}        tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars_g{gi}.index(_p), _smem_{lb.node_id}.index(_p))"
                    )

        lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

        for gi, d_g, is_ef, _ in groups:
            if d_g >= 2:
                lines.extend(_emit_ring_init(f"_cs_g{gi}", f"_ph_g{gi}", d_g, ind))
                if not is_ef:
                    lines.append(f"{ind}_ns_g{gi} = {d_g - 1}")

        lines.append(f"{ind}for _ki in range(_num_iters):")
        bi = ind + "    "
        slot_map: dict[int, str] = dict(pro2d_slots)
        wait_map: dict[int, list[str]] = {}
        arrive_map: dict[int, list[str]] = {}

        for gi, d_g, is_ef, g_lbs in groups:
            if d_g == 1:
                lines.append(f"{bi}if _ki > 0:")
                lines.append(f"{bi}    gl.barrier()")
                lines.append(f"{bi}mbarrier.expect(_bars_g{gi}.index(0), _bytes_g{gi})")
                for lb in g_lbs:
                    coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_ki")) for c in lb.phys_coords)
                    lines.append(
                        f"{bi}tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars_g{gi}.index(0), _smem_{lb.node_id}.index(0))"
                    )
                    slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
                lines.append(f"{bi}mbarrier.wait(_bars_g{gi}.index(0), _ki & 1)")
                continue

            for lb in g_lbs:
                slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs_g{gi})"
            # Wait right before the earliest scheduled consumer of this depth group (exact Kahn + Sub-K order!)
            first_lb = min(
                g_lbs,
                key=lambda lb: (load_use_pos.get(lb.node_id, [(10**9, -1)])[0][0], lb.node_id),
            )
            wait_map.setdefault(first_lb.node_id, []).append(
                f"{bi}mbarrier.wait(_bars_g{gi}.index(_cs_g{gi}), _ph_g{gi})"
            )
            if is_ef:
                # Immediately prefetch `_ki + d_g` into `_cs_g{gi}` right after this buffer's last register load!
                lb_ef = g_lbs[0]
                pf_lines = [
                    f"{bi}_nxt_g{gi} = _ki + {d_g}",
                    f"{bi}if _nxt_g{gi} < _num_iters:",
                    f"{bi}    gl.barrier()",
                    f"{bi}    mbarrier.expect(_bars_g{gi}.index(_cs_g{gi}), _bytes_g{gi})",
                    f"{bi}    tma.async_copy_global_to_shared({lb_ef.param_name}, ["
                    + ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, f"_nxt_g{gi}")) for c in lb_ef.phys_coords)
                    + f"], _bars_g{gi}.index(_cs_g{gi}), _smem_{lb_ef.node_id}.index(_cs_g{gi}))",
                ]
                arrive_map.setdefault(lb_ef.node_id, []).extend(pf_lines)

        body_lines, val_of = _emit_inloop_compute_body(
            ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
            wait_before_load=wait_map, arrive_after_reg_load=arrive_map, is_async_wgmma=use_async,
            causal_guard_var="_main_iters" if cm_1g_m is not None else None,
        )
        lines.extend(body_lines)

        if use_async:
            lines.append(_emit_async_wgmma_wait([val_of[wid] for wid in async_wgmmas], len(async_wgmmas), bi))
        for p in ctx.phis.values():
            if p.back_edge is not None:
                lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")

        # End-of-iteration TMA prefetch for standard (non-early-full) depth groups
        for gi, d_g, is_ef, g_lbs in groups:
            if d_g >= 2 and not is_ef:
                lines.append(f"{bi}_nxt_g{gi} = _ki + {d_g - 1}")
                lines.append(f"{bi}if _nxt_g{gi} < _num_iters:")
                lines.append(f"{bi}    mbarrier.expect(_bars_g{gi}.index(_ns_g{gi}), _bytes_g{gi})")
                for lb in g_lbs:
                    coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, f"_nxt_g{gi}")) for c in lb.phys_coords)
                    lines.append(
                        f"{bi}    tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars_g{gi}.index(_ns_g{gi}), _smem_{lb.node_id}.index(_ns_g{gi}))"
                    )

        for gi, d_g, is_ef, _ in groups:
            if d_g >= 2:
                lines.extend(_emit_ring_step(f"_cs_g{gi}", f"_ph_g{gi}", d_g, bi))
                if not is_ef:
                    lines.extend([f"{bi}_ns_g{gi} = _ns_g{gi} + 1", f"{bi}if _ns_g{gi} == {d_g}:", f"{bi}    _ns_g{gi} = 0"])

        if use_async:
            async_phis = [p.var_name for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in async_wgmmas]
            if async_phis:
                lines.append(_emit_async_wgmma_wait(async_phis, 0, ind))

        for gi, d_g, _, _ in groups:
            lines.extend([f"{ind}for _s in gl.static_range({d_g}):", f"{ind}    mbarrier.invalidate(_bars_g{gi}.index(_s))"])

        lines.extend(_emit_epilogue(ctx, {pid: p.var_name for pid, p in ctx.phis.items()}, pro_vars, ind))
        return "\n".join(lines) + "\n"

    # Single-group fast path (uniform depth S across all in-loop loads)
    allow_async_multi = (len(async_wgmmas) < 2) or bool(ctx.pipeline_plan.async_wgmma_overlap)
    use_async = (S >= 2) and (not has_scratch) and bool(async_wgmmas) and allow_async_multi
    for lb in loads:
        lines.extend(_emit_load_buf_alloc(lb, S, ind, with_full_empty=False))
    lines.extend(_emit_scratch_allocs(ctx, ind))

    lines.append(f"{ind}_bars = mbarrier.allocate_mbarrier(batch={S})")
    lines.append(f"{ind}for _s in gl.static_range({S}):")
    lines.append(f"{ind}    mbarrier.init(_bars.index(_s), count=1)")
    lines.append(f"{ind}_tot_bytes: gl.constexpr = {sum(lb.tile_bytes for lb in loads)}")
    lines.append(_emit_num_iters(ctx, ind))
    cm_1g_u = _find_causal_mask(ctx)
    if cm_1g_u is not None:
        lines.append(_emit_causal_main_iters(ctx, cm_1g_u, ind))

    if S >= 2 and loads:
        lines.append(f"{ind}for _p in gl.static_range({S - 1}):")
        lines.append(f"{ind}    if _p < _num_iters:")
        lines.append(f"{ind}        mbarrier.expect(_bars.index(_p), _tot_bytes)")
        for lb in loads:
            coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_p")) for c in lb.phys_coords)
            lines.append(
                f"{ind}        tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars.index(_p), _smem_{lb.node_id}.index(_p))"
            )

    lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

    if S >= 2:
        lines.extend(_emit_ring_init("_cs", "_ph", S, ind))
        lines.append(f"{ind}_ns = {S - 1}")

    lines.append(f"{ind}for _ki in range(_num_iters):")
    bi = ind + "    "
    slot_map: dict[int, str] = dict(pro2d_slots)
    if S == 1:
        if loads:
            lines.append(f"{bi}mbarrier.expect(_bars.index(0), _tot_bytes)")
            for lb in loads:
                coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_ki")) for c in lb.phys_coords)
                lines.append(
                    f"{bi}tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars.index(0), _smem_{lb.node_id}.index(0))"
                )
        lines.append(f"{bi}mbarrier.wait(_bars.index(0), _ki & 1)")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
    else:
        lines.append(f"{bi}mbarrier.wait(_bars.index(_cs), _ph)")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map, is_async_wgmma=use_async,
        causal_guard_var="_main_iters" if cm_1g_u is not None else None,
    )
    lines.extend(body_lines)

    if use_async:
        lines.append(_emit_async_wgmma_wait([val_of[wid] for wid in async_wgmmas], len(async_wgmmas), bi))
    for p in ctx.phis.values():
        if p.back_edge is not None:
            lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")

    if S >= 2 and loads:
        lines.append(f"{bi}_nxt = _ki + {S - 1}")
        lines.append(f"{bi}if _nxt < _num_iters:")
        lines.append(f"{bi}    mbarrier.expect(_bars.index(_ns), _tot_bytes)")
        for lb in loads:
            coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_nxt")) for c in lb.phys_coords)
            lines.append(
                f"{bi}    tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars.index(_ns), _smem_{lb.node_id}.index(_ns))"
            )

    if S >= 2:
        lines.extend(_emit_ring_step("_cs", "_ph", S, bi))
        lines.extend([f"{bi}_ns = _ns + 1", f"{bi}if _ns == {S}:", f"{bi}    _ns = 0"])

    if use_async:
        async_phis = [p.var_name for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in async_wgmmas]
        if async_phis:
            lines.append(_emit_async_wgmma_wait(async_phis, 0, ind))

    lines.extend([f"{ind}for _s in gl.static_range({S}):", f"{ind}    mbarrier.invalidate(_bars.index(_s))"])
    lines.extend(_emit_epilogue(ctx, {pid: p.var_name for pid, p in ctx.phis.items()}, pro_vars, ind))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2. 2-Role Warp-Specialized Emitter (`prep_mode="consumer"`)
# ---------------------------------------------------------------------------

def _resolve_ws_worker_nregs(
    ctx: _LowerContext,
    defaults: list[int],
) -> list[int]:
    """Compute Hopper-safe `worker_num_regs` honoring `ctx.reg_profile` under the 65536-reg CTA cap."""
    n_workers = len(defaults)
    max_total_worker_regs = max(24 * n_workers, (65536 - ctx.num_warps * 32 * 64) // 128)
    regs = list(defaults)
    if ctx.reg_profile is not None and len(ctx.reg_profile) >= 1 and int(ctx.reg_profile[0]) >= 24:
        prof_r = min(168, max(24, (int(ctx.reg_profile[0]) // 8) * 8))
        if n_workers == 1:
            regs[0] = prof_r
        else:
            # Keep Load lightweight while applying `reg_profile[0]` budget to worker partitions
            regs[0] = min(regs[0], prof_r)
            regs[-1] = max(24, min(prof_r, max_total_worker_regs - regs[0]))
    # Enforce CTA register-file cap across all worker warpgroups (each worker = 4 warps = 128 threads)
    tot = sum(regs)
    if tot > max_total_worker_regs:
        scale = max_total_worker_regs / max(1, tot)
        regs = [max(24, (int(r * scale) // 8) * 8) for r in regs]
    return regs


def emit_ws_consumer_kernel(ctx: _LowerContext, func_name: str) -> str:
    """Emit 2-Role Warp-Specialized (`warp_specialize=True, prep_mode="consumer"`) `@gluon.jit` kernel."""
    from laypipe.backends.triton.lower import (
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_prologue_2d,
        _emit_scratch_allocs,
        _has_inloop_scratch,
        _scheduled_inloop_nodes,
        _scheduled_load_use_positions,
    )

    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    has_scratch = _has_inloop_scratch(ctx)
    async_wgmmas = [wid for wid, wi in ctx.wgmmas.items() if wi.can_be_async]
    async_wgmma_set = set(async_wgmmas)
    # Only loads actually read by an ASYNC WGMMA need delayed previous-iteration release;
    # loads read strictly by SYNCHRONOUS WGMMAs (e.g. `K_s`, `Kpe_s` in FA/MLA) can release immediately after `QK`!
    async_smem_loads = [
        lb for lb in loads
        if lb.is_smem_wgmma_operand
        and any(oe.dst_op in async_wgmma_set for oe in ctx.graph.out_edges(lb.node_id))
    ]
    async_smem_ids = {lb.node_id for lb in async_smem_loads}
    has_pt = bool(ctx.producer_trans_bridges)
    min_async_d = 3 if has_pt else 2
    allow_async_multi = (len(async_wgmmas) < 2) or bool(ctx.pipeline_plan.async_wgmma_overlap)
    use_delayed_async = (
        (not has_scratch)
        and bool(async_smem_loads)
        and all(lb.depth >= min_async_d for lb in async_smem_loads)
        and bool(async_wgmmas)
        and allow_async_multi
    )
    # Identify sync-only SMEM WGMMA loads (e.g., `K_s`, `Kpe_s`) whose exact last scheduled consumer finishes before loop end
    sched_inloop = _scheduled_inloop_nodes(ctx)
    load_uses_ws = _scheduled_load_use_positions(ctx, sched_inloop)
    last_inloop_pos = len(sched_inloop) - 1
    sync_smem_early_after: dict[int, int] = {}  # load_id -> last_use_op_id
    for lb in loads:
        if lb.early_release or (use_delayed_async and lb.node_id in async_smem_ids):
            continue
        ul = load_uses_ws.get(lb.node_id, [])
        if ul:
            last_pos, last_op = ul[-1]
            if last_pos < last_inloop_pos:
                sync_smem_early_after[lb.node_id] = last_op

    prod_nreg = _resolve_ws_worker_nregs(ctx, [56 if has_pt else 40])[0]

    pro_1d_ptrs, load_desc_params, scalar_params, ret_phis = _ws_shared_param_lists(ctx, loads)
    ret_vars = [p.var_name for p in ret_phis]

    lines: list[str] = list(_GLUON_HEADER)

    # --- 1. Producer Partition ---
    prod_args: list[str] = list(load_desc_params)
    for lb in loads:
        prod_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
        if lb.node_id in ctx.producer_trans_bridges:
            prod_args.extend([f"_vraw_{lb.node_id}", f"_vraw_full_{lb.node_id}"])
    prod_args.extend(scalar_params + ["_num_iters"])

    lines.extend(["@gluon.jit", f"def {func_name}_prod({', '.join(prod_args)}):"])
    pi, pbi = "    ", "        "
    if has_pt:
        lines.extend(_emit_producer_transpose_body(ctx, loads, pi, pbi))
    else:
        for lb in loads:
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, pi))
        lines.append(f"{pi}for _ki in range(_num_iters):")
        for lb in loads:
            lines.extend(_emit_tma_producer_step(ctx, lb, pbi))
    lines.append("")

    # --- 2. Consumer Partition ---
    cons_args: list[str] = [f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()]
    for lb in loads:
        cons_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
    cons_args.extend(pro_1d_ptrs + scalar_params + ["_num_iters"])

    lines.extend(["@gluon.jit", f"def {func_name}_cons({', '.join(cons_args)}):"])
    ci, cbi = "    ", "        "
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ci}{lvar}: gl.constexpr = {lexpr}")
    pro_lines, pro_vars = _emit_prologue_1d(ctx, ci)
    lines.extend(pro_lines)
    lines.extend(_emit_scratch_allocs(ctx, ci))
    lines.extend(_emit_phi_inits(ctx, pro_vars, ci))

    mplan_1c = _plan_cross_iter_modulo(ctx)
    if mplan_1c is not None:
        lines.extend(_emit_modulo_consumer_body(ctx, mplan_1c, loads, pro_vars, ci))
        lines.append(f"{ci}return {', '.join(ret_vars)}")
        lines.append("")
    else:
        cm_1c = _find_causal_mask(ctx)
        for lb in loads:
            pvar = f"_ps_{lb.node_id}" if (use_delayed_async and lb.node_id in async_smem_ids) else None
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ci, prev_var=pvar))
        if cm_1c is not None:
            lines.append(_emit_causal_main_iters(ctx, cm_1c, ci))

        def _emit_1c_iter_body(skip_m: bool, vp_t: str) -> list[str]:
            bl: list[str] = []
            slot_map: dict[int, str] = {plb.node_id: f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()}
            wait_map: dict[int, list[str]] = {}
            arrive_map: dict[int, list[str]] = {}
            after_hook: dict[int, list[str]] = {}
            for lb in loads:
                s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                slot_map[lb.node_id] = f"_smem_{lb.node_id}.index({s_e})"
                wait_map[lb.node_id] = [f"{cbi}mbarrier.wait(_full_{lb.node_id}.index({s_e}), {ph_e})"]
                if lb.early_release:
                    arrive_map[lb.node_id] = [f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"]
                elif lb.node_id in sync_smem_early_after:
                    after_hook.setdefault(sync_smem_early_after[lb.node_id], []).append(
                        f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"
                    )

            body_lines, val_of = _emit_inloop_compute_body(
                ctx, indent=cbi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
                wait_before_load=wait_map, arrive_after_reg_load=arrive_map,
                is_async_wgmma=use_delayed_async, after_node=after_hook or None,
                skip_causal_mask=skip_m, var_prefix=vp_t,
            )
            bl.extend(body_lines)

            if use_delayed_async:
                bl.append(_emit_async_wgmma_wait([val_of[wid] for wid in async_wgmmas], len(async_wgmmas), cbi))
            for p in ctx.phis.values():
                if p.back_edge is not None:
                    bl.append(f"{cbi}{p.var_name} = {val_of[p.back_edge.src_op]}")

            if use_delayed_async:
                bl.append(f"{cbi}if _ki > 0:")
                for lb in async_smem_loads:
                    bl.append(f"{cbi}    mbarrier.arrive(_empty_{lb.node_id}.index(_ps_{lb.node_id}), count=1)")
                for lb in loads:
                    if (not lb.early_release) and (lb.node_id not in async_smem_ids) and (lb.node_id not in sync_smem_early_after):
                        s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                        bl.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")
            else:
                for lb in loads:
                    if (not lb.early_release) and (lb.node_id not in sync_smem_early_after):
                        s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                        bl.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")

            for lb in loads:
                pvar = f"_ps_{lb.node_id}" if (use_delayed_async and lb.node_id in async_smem_ids) else None
                bl.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, cbi, prev_var=pvar))
            return bl

        if cm_1c is not None:
            lines.append(f"{ci}for _ki in range(_main_iters):")
            lines.extend(_emit_1c_iter_body(True, "cm_"))
            lines.append(f"{ci}for _ki in range(_main_iters, _num_iters):")
            lines.extend(_emit_1c_iter_body(False, "ct_"))
        else:
            lines.append(f"{ci}for _ki in range(_num_iters):")
            lines.extend(_emit_1c_iter_body(False, ""))

        if use_delayed_async:
            async_phis = [p.var_name for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in async_wgmmas]
            if async_phis:
                lines.append(_emit_async_wgmma_wait(async_phis, 0, ci))

        lines.append(f"{ci}return {', '.join(ret_vars)}")
        lines.append("")

    # --- 3. Top-Level Entry ---
    from laypipe.backends.triton.lower import _gl_dtype

    ind = "    "
    lines.extend(["@gluon.jit", f"def {func_name}({', '.join(ctx.runtime_params)}):"])
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lvar}: gl.constexpr = {lexpr}")
    pro2d_lines, _ = _emit_prologue_2d(ctx, ind)
    lines.extend(pro2d_lines)
    for lb in loads:
        if lb.node_id in ctx.producer_trans_bridges:
            br = ctx.producer_trans_bridges[lb.node_id]
            lines.extend([
                f"{ind}_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={lb.elem_bits}, rank=2, transposed=False)",
                f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory("
                f"{_gl_dtype(lb.dtype)}, [{lb.depth}, {br.shape[0]}, {br.shape[1]}], _sl_{lb.node_id})",
                f"{ind}_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch={lb.depth})",
                f"{ind}_empty_{lb.node_id} = mbarrier.allocate_mbarrier(batch={lb.depth})",
                f"{ind}for _s in gl.static_range({lb.depth}):",
                f"{ind}    mbarrier.init(_full_{lb.node_id}.index(_s), count=1)",
                f"{ind}    mbarrier.init(_empty_{lb.node_id}.index(_s), count=1)",
                f"{ind}_vraw_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={lb.swizzle_bytes}, element_bitwidth={lb.elem_bits}, rank=2, transposed=False)",
                f"{ind}_vraw_{lb.node_id} = gl.allocate_shared_memory("
                f"{_gl_dtype(lb.dtype)}, [{lb.phys_shape[0]}, {lb.phys_shape[1]}], _vraw_sl_{lb.node_id})",
                f"{ind}_vraw_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch=1)",
                f"{ind}mbarrier.init(_vraw_full_{lb.node_id}.index(0), count=1)",
            ])
        else:
            lines.extend(_emit_load_buf_alloc(lb, lb.depth, ind, with_full_empty=True))
    lines.append(_emit_num_iters(ctx, ind))
    lines.append(
        f"{ind}{', '.join(ret_vars)} = gl.warp_specialize("
        f"[({func_name}_cons, {_emit_tuple_expr(cons_args)}), ({func_name}_prod, {_emit_tuple_expr(prod_args)})], "
        f"worker_num_warps=[4], worker_num_regs=[{prod_nreg}])"
    )
    for lb in loads:
        lines.extend([
            f"{ind}for _s in gl.static_range({lb.depth}):",
            f"{ind}    mbarrier.invalidate(_full_{lb.node_id}.index(_s))",
            f"{ind}    mbarrier.invalidate(_empty_{lb.node_id}.index(_s))",
        ])
        if lb.node_id in ctx.producer_trans_bridges:
            lines.append(f"{ind}mbarrier.invalidate(_vraw_full_{lb.node_id}.index(0))")
    lines.extend(_emit_ws_epilogue(ctx, ret_phis, ind))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2b. Hopper 2-Consumer Split-M & Ping-Pong WS (`num_consumer_groups=2`)
# ---------------------------------------------------------------------------

def emit_ws_2consumer_kernel(ctx: _LowerContext, func_name: str) -> tuple[str, dict[str, Any], int]:
    """Emit Hopper 2-Consumer Split-M WS (`Cons0` 4w + `Cons1` 4w + `Prod` 4w = 12 warps = 384 threads).

    Decouples `Cons0` (`[0 : BM/2]`) and `Cons1` (`[BM/2 : BM]`) into independent 4-warp partitions sharing
    the Producer TMA ring (`empty.init(count=2)` for shared K/V/W loads; split halves for M-indexed loads),
    eliminating cross-WG lockstep stalls (proven +19.4% on H100 FA16!) with optional Ping-Pong `tok0`/`tok1`
    TC/SFU turn handoffs when `ctx.pipeline_plan.ping_pong=True`.

    Returns `(source, updated_desc_specs, launch_num_warps=4)`.
    """
    from dataclasses import replace as dc_replace
    from laypipe.backends.triton.lower import (
        GluonDescSpec,
        GluonLoweringUnsupported,
        _LayoutRegistry,
        _assign_reg_layouts_and_phis,
        _bind_1d_load_slice_layout,
        _emit_epilogue,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _gl_dtype,
        _has_inloop_scratch,
        _pick_swizzle_bytes,
        _scheduled_inloop_nodes,
        _scheduled_load_use_positions,
        _subst_ivar,
    )

    if ctx.num_warps < 8 or ctx.dual_wgmmas or ctx.prep_ops or _has_inloop_scratch(ctx) or ctx.sub_k_wgmmas:
        raise GluonLoweringUnsupported("2-Consumer Split-M WS requires >=8 warps, non-dual, zero scratch/prep")

    m_dims = {wi.m_dim for wi in ctx.wgmmas.values()}
    if len(m_dims) != 1:
        raise GluonLoweringUnsupported(f"2-Consumer Split-M WS requires uniform M across WGMMAs, got {m_dims}")
    M_full = next(iter(m_dims))
    if M_full < 128 or (M_full % 128) != 0:
        raise GluonLoweringUnsupported(f"2-Consumer Split-M WS requires M >= 128 multiple of 128, got {M_full}")
    M_half = M_full // 2

    # Validate prologue 2D loads & epilogue stores are M-splittable along axis 0
    for plb in ctx.prologue_2d_loads.values():
        if plb.phys_shape[0] != M_full or plb.hbm_transpose or plb.use_gf2_128b:
            raise GluonLoweringUnsupported(f"Prologue load '{plb.param_name}' shape {plb.phys_shape} not M-splittable")
    store_nodes = [n for n in ctx.graph.topo_order() if n.kind == "store"]
    for sn in store_nodes:
        if len(sn.shape) != 2 or int(sn.shape[0]) != M_full:
            raise GluonLoweringUnsupported(f"Store '{sn.name}' shape {sn.shape} not M-splittable")
        sname = sn.hbm_boundary.tensor_name if sn.hbm_boundary is not None else sn.name
        if ctx.desc_specs[sname].is_pointer:
            raise GluonLoweringUnsupported("2-Consumer Split-M WS requires TMA TensorDescriptor stores")

    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    # Classify each in-loop load as M-split (row axis is M_full and independent of loop_ivar) vs shared across both WGs
    wgmma_b_load_ids = {wi.b_edge.src_op for wi in ctx.wgmmas.values()}
    m_split_load_ids: set[int] = set()
    for lb in loads:
        row_has_ivar = bool(ctx.loop_ivar and ctx.loop_ivar in lb.phys_coords[0])
        is_m_idx = (
            lb.phys_shape[0] == M_full
            and (not row_has_ivar)
            and (lb.node_id not in wgmma_b_load_ids)
            and (not lb.hbm_transpose)
        )
        if is_m_idx:
            if lb.use_gf2_128b:
                raise GluonLoweringUnsupported(f"GF(2) 128b M-split load '{lb.param_name}' unsupported in 2-Consumer WS")
            m_split_load_ids.add(lb.node_id)

    # Build half-M 4-warp Consumer `_LowerContext` reusing ALL existing layout/body/epilogue emitters!
    topo_nodes = ctx.graph.topo_order()
    half_lreg = _LayoutRegistry(num_warps=4)
    half_wgmmas = {}
    for wid, wi in ctx.wgmmas.items():
        mma_v, dot_a_v = half_lreg.get_mma_pair(M_half, wi.n_dim, wi.operand_bits)
        half_wgmmas[wid] = dc_replace(
            wi, m_dim=M_half, mma_layout_var=mma_v, dot_a_layout_var=dot_a_v, can_be_async=False
        )
    half_reg_layout, raw_half_phis = _assign_reg_layouts_and_phis(
        ctx.graph, topo_nodes, half_wgmmas, ctx.node_transposed, ctx.loop_id, half_lreg
    )
    # Bind 1D prologue & in-loop loads + cross-MMA broadcasts to exact half-M SliceLayouts
    for lid, ln in list(ctx.prologue_1d_loads.items()) + list(ctx.inloop_1d_loads.items()):
        _bind_1d_load_slice_layout(lid, ln, ctx.graph, half_reg_layout, ctx.node_transposed, half_wgmmas, half_lreg)
    for n in topo_nodes:
        if n.kind == "broadcast" and n.id in half_reg_layout:
            orig_ax = int(n.attrs["expanded_axis"]) if n.attrs.get("expanded_axis") is not None else 0
            half_lreg.get_slice(orig_ax, half_reg_layout[n.id])

    half_phis = {}
    for pid, pi in raw_half_phis.items():
        if len(pi.shape) == 1 and pi.shape[0] == M_full:
            h_sh = (M_half,)
        elif len(pi.shape) == 2 and pi.shape[0] == M_full:
            h_sh = (M_half, pi.shape[1])
        else:
            h_sh = pi.shape
        half_phis[pid] = dc_replace(pi, shape=h_sh)

    out_desc_specs = dict(ctx.desc_specs)
    half_pro2d = {}
    for pid, plb in ctx.prologue_2d_loads.items():
        h_sh = (M_half, plb.phys_shape[1])
        h_sw = _pick_swizzle_bytes(None, h_sh, plb.elem_bits, is_wgmma_or_tma=True)
        half_pro2d[pid] = dc_replace(
            plb, phys_shape=h_sh, swizzle_bytes=h_sw, tile_bytes=M_half * plb.phys_shape[1] * max(1, plb.elem_bits // 8)
        )
        out_desc_specs[plb.param_name] = dc_replace(out_desc_specs[plb.param_name], block_shape=h_sh, swizzle_bytes=h_sw)

    half_inloop = {}
    for lid, lb in ctx.inloop_loads.items():
        if lid in m_split_load_ids:
            h_sh = (M_half, lb.phys_shape[1])
            h_sw = _pick_swizzle_bytes(None, h_sh, lb.elem_bits, is_wgmma_or_tma=True)
            half_inloop[lid] = dc_replace(
                lb, phys_shape=h_sh, swizzle_bytes=h_sw, tile_bytes=M_half * lb.phys_shape[1] * max(1, lb.elem_bits // 8)
            )
            out_desc_specs[lb.param_name] = dc_replace(out_desc_specs[lb.param_name], block_shape=h_sh, swizzle_bytes=h_sw)
        else:
            half_inloop[lid] = lb

    for sn in store_nodes:
        sname = sn.hbm_boundary.tensor_name if sn.hbm_boundary is not None else sn.name
        sp = out_desc_specs[sname]
        h_sh = (M_half, int(sp.block_shape[1]))
        h_sw = _pick_swizzle_bytes(None, h_sh, sp.elem_bits, is_wgmma_or_tma=True)
        out_desc_specs[sname] = dc_replace(sp, block_shape=h_sh, swizzle_bytes=h_sw)

    half_ctx = dc_replace(
        ctx,
        num_warps=4,
        wgmmas=half_wgmmas,
        phis=half_phis,
        inloop_loads=half_inloop,
        prologue_2d_loads=half_pro2d,
        node_reg_layout=half_reg_layout,
        slice_cache=half_lreg.slice_cache,
        layout_defs=half_lreg.defs,
        desc_specs=out_desc_specs,
    )

    # Resolve Hopper 3-WG register budget (`128 * prod_r + 256 * cons_r <= 65536`)
    has_pt = bool(ctx.producer_trans_bridges)
    if ctx.reg_profile is not None and len(ctx.reg_profile) >= 2:
        min_pr = 56 if has_pt else 24
        prod_nreg = max(min_pr, min(168, (int(ctx.reg_profile[0]) // 8) * 8))
        max_c = ((65536 - 128 * prod_nreg) // 256) // 8 * 8
        cons_nreg = max(64, min(232, min(max_c, (int(ctx.reg_profile[1]) // 8) * 8)))
    elif has_pt:
        prod_nreg, cons_nreg = 56, 224
    else:
        prod_nreg, cons_nreg = 40, 232

    use_pp = bool(ctx.pipeline_plan.ping_pong)
    pro_1d_ptrs = list(dict.fromkeys(
        str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
        for ln in list(ctx.prologue_1d_loads.values()) + list(ctx.inloop_1d_loads.values())
    ))
    load_desc_params = list(dict.fromkeys(lb.param_name for lb in loads))
    store_desc_params = list(dict.fromkeys(
        (sn.hbm_boundary.tensor_name if sn.hbm_boundary is not None else sn.name) for sn in store_nodes
    ))
    scalar_params = [p for p in ctx.runtime_params if p not in ctx.desc_params and p not in pro_1d_ptrs]

    lines: list[str] = list(_GLUON_HEADER)

    # --- 1. Producer Partition (4 warps, 40/56 regs) ---
    prod_args: list[str] = list(load_desc_params)
    for lb in loads:
        if lb.node_id in m_split_load_ids:
            prod_args.extend([
                f"_smem_{lb.node_id}_0", f"_full_{lb.node_id}_0", f"_empty_{lb.node_id}_0",
                f"_smem_{lb.node_id}_1", f"_full_{lb.node_id}_1", f"_empty_{lb.node_id}_1",
            ])
        else:
            prod_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
            if lb.node_id in ctx.producer_trans_bridges:
                prod_args.extend([f"_vraw_{lb.node_id}", f"_vraw_full_{lb.node_id}"])
    prod_args.extend(scalar_params + ["_num_iters"])

    lines.extend(["@gluon.jit", f"def {func_name}_prod({', '.join(prod_args)}):"])
    pi, pbi = "    ", "        "
    if has_pt:
        lines.extend(_emit_producer_transpose_body(
            ctx, loads, pi, pbi,
            m_split_load_ids=m_split_load_ids, half_inloop=half_inloop, m_half=M_half,
        ))
    else:
        for lb in loads:
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, pi))
        lines.append(f"{pi}for _ki in range(_num_iters):")
        for lb in loads:
            hlb = half_inloop[lb.node_id]
            v = hlb.depth
            s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v)
            if lb.node_id in m_split_load_ids:
                c0_base = _subst_ivar(hlb.phys_coords[0], ctx.loop_ivar, _k_expr(ctx, "_ki"))
                c1_base = _subst_ivar(hlb.phys_coords[1], ctx.loop_ivar, _k_expr(ctx, "_ki"))
                lines.extend([
                    f"{pbi}if _ki >= {v}:",
                    f"{pbi}    mbarrier.wait(_empty_{lb.node_id}_0.index({s_e}), {ph_e} ^ 1)",
                    f"{pbi}mbarrier.expect(_full_{lb.node_id}_0.index({s_e}), {hlb.tile_bytes})",
                    f"{pbi}tma.async_copy_global_to_shared({hlb.param_name}, [{c0_base}, {c1_base}], "
                    f"_full_{lb.node_id}_0.index({s_e}), _smem_{lb.node_id}_0.index({s_e}))",
                    f"{pbi}if _ki >= {v}:",
                    f"{pbi}    mbarrier.wait(_empty_{lb.node_id}_1.index({s_e}), {ph_e} ^ 1)",
                    f"{pbi}mbarrier.expect(_full_{lb.node_id}_1.index({s_e}), {hlb.tile_bytes})",
                    f"{pbi}tma.async_copy_global_to_shared({hlb.param_name}, [({c0_base}) + {M_half}, {c1_base}], "
                    f"_full_{lb.node_id}_1.index({s_e}), _smem_{lb.node_id}_1.index({s_e}))",
                ])
                lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v, pbi))
            else:
                lines.extend(_emit_tma_producer_step(ctx, lb, pbi))
    lines.append("")

    # --- 2. Parameterized Half-M Consumer Partition (4 warps each for Cons0 & Cons1!) ---
    cons_params: list[str] = [f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()]
    for lb in loads:
        cons_params.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
    if use_pp:
        cons_params.extend(["_tok_wait", "_tok_arr"])
    cons_params.extend(store_desc_params + pro_1d_ptrs + scalar_params + ["_num_iters", "_m_off"])
    if use_pp:
        cons_params.append("IS_WG1: gl.constexpr")

    lines.extend(["@gluon.jit", f"def {func_name}_cons({', '.join(cons_params)}):"])
    ci, cbi = "    ", "        "
    for lvar, lexpr in half_ctx.layout_defs:
        lines.append(f"{ci}{lvar}: gl.constexpr = {lexpr}")
    pro_lines, pro_vars = _emit_prologue_1d(half_ctx, ci, m_row_offset="_m_off", m_split_full=M_full)
    lines.extend(pro_lines)
    lines.extend(_emit_phi_inits(half_ctx, pro_vars, ci))

    mplan_2c = _plan_cross_iter_modulo(half_ctx)
    if mplan_2c is not None:
        lines.extend(_emit_modulo_consumer_body(
            half_ctx, mplan_2c, loads, pro_vars, ci, m_row_offset="_m_off", m_row_dim=M_half,
        ))
    else:
        cm_2c = _find_causal_mask(half_ctx)
        for lb in loads:
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ci))
        if cm_2c is not None:
            lines.append(_emit_causal_main_iters(half_ctx, cm_2c, ci))

        # Identify sync-WGMMA SMEM loads (e.g., `K_s`, `Kpe_s`) that finish strictly before end of loop ->
        # release `_empty_{lb}` IMMEDIATELY after their exact last scheduled consumer (e.g. right after `QK`, BEFORE Softmax & `PV`!)
        sched_inloop_2c = _scheduled_inloop_nodes(half_ctx)
        load_uses_2c = _scheduled_load_use_positions(half_ctx, sched_inloop_2c)
        last_pos_2c = len(sched_inloop_2c) - 1

        def _emit_2c_iter_body(skip_m: bool, vp_t: str) -> list[str]:
            bl: list[str] = []
            slot_map: dict[int, str] = {plb.node_id: f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()}
            wait_map: dict[int, list[str]] = {}
            arrive_map: dict[int, list[str]] = {}
            before_hook: dict[int, list[str]] = {}
            after_hook: dict[int, list[str]] = {}
            early_after_2c: dict[int, int] = {}
            for lb in loads:
                s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                slot_map[lb.node_id] = f"_smem_{lb.node_id}.index({s_e})"
                wait_map[lb.node_id] = [f"{cbi}mbarrier.wait(_full_{lb.node_id}.index({s_e}), {ph_e})"]
                if lb.early_release:
                    arrive_map[lb.node_id] = [f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"]
                else:
                    ul = load_uses_2c.get(lb.node_id, [])
                    if ul:
                        last_pos, last_op = ul[-1]
                        if last_pos < last_pos_2c:
                            early_after_2c[lb.node_id] = last_op
                            after_hook.setdefault(last_op, []).append(
                                f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"
                            )

            if use_pp:
                # Bracket the primary in-loop WGMMA (e.g. QK) with Ping-Pong turn token handoff (`tok0`/`tok1`)
                first_wid = next(
                    (n.id for n in topo_nodes if n.loop_id == ctx.loop_id and n.kind in ("wgmma", "mma")),
                    None,
                )
                if first_wid is not None:
                    before_hook.setdefault(first_wid, []).extend([
                        f"{cbi}if IS_WG1:",
                        f"{cbi}    mbarrier.wait(_tok_wait, _ki & 1)",
                        f"{cbi}else:",
                        f"{cbi}    if _ki > 0:",
                        f"{cbi}        mbarrier.wait(_tok_wait, (_ki - 1) & 1)",
                    ])
                    after_hook.setdefault(first_wid, []).append(f"{cbi}mbarrier.arrive(_tok_arr, count=1)")

            body_lines, val_of = _emit_inloop_compute_body(
                half_ctx, indent=cbi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
                wait_before_load=wait_map, arrive_after_reg_load=arrive_map,
                is_async_wgmma=False, before_node=before_hook or None, after_node=after_hook or None,
                skip_causal_mask=skip_m, var_prefix=vp_t, m_row_offset="_m_off", m_row_dim=M_half,
            )
            bl.extend(body_lines)
            for p in half_ctx.phis.values():
                if p.back_edge is not None:
                    bl.append(f"{cbi}{p.var_name} = {val_of[p.back_edge.src_op]}")
            for lb in loads:
                if (not lb.early_release) and (lb.node_id not in early_after_2c):
                    s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                    bl.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")
            for lb in loads:
                bl.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, cbi))
            return bl

        if cm_2c is not None:
            lines.append(f"{ci}for _ki in range(_main_iters):")
            lines.extend(_emit_2c_iter_body(True, "cm_"))
            lines.append(f"{ci}for _ki in range(_main_iters, _num_iters):")
            lines.extend(_emit_2c_iter_body(False, "ct_"))
        else:
            lines.append(f"{ci}for _ki in range(_num_iters):")
            lines.extend(_emit_2c_iter_body(False, ""))

    # Reuse dead prologue 2D SMEM (`Q_0`/`Q_1`) as epilogue TMA store SMEM when (shape, dtype, swizzle) match
    # and zero epilogue nodes read it! Saves 32KB SMEM on FA16 (keeping BM=128 under 116KB).
    reuse_epi_smem = {
        (plb.phys_shape, plb.dtype, plb.swizzle_bytes): f"_pro_smem_{plb.node_id}"
        for plb in half_pro2d.values()
        if not any(ctx.graph.nodes[oe.dst_op].loop_id is None for oe in ctx.graph.out_edges(plb.node_id))
    }
    lines.extend(_emit_epilogue(
        half_ctx, {pid: p.var_name for pid, p in half_ctx.phis.items()}, pro_vars, ci,
        m_row_offset="_m_off", m_split_full=M_full, reuse_smem_by_key=reuse_epi_smem,
    ))
    lines.append("")

    # --- 3. Top-Level Entry (launched with num_warps=4 for Cons0; workers=[4, 4] for Cons1 + Prod) ---
    ind = "    "
    lines.extend(["@gluon.jit", f"def {func_name}({', '.join(ctx.runtime_params)}):"])
    # Prologue 2D loads split into `_pro_smem_{id}_0` and `_pro_smem_{id}_1`
    if half_pro2d:
        tot_pro_bytes = sum(plb.tile_bytes * 2 for plb in half_pro2d.values())
        for plb in half_pro2d.values():
            lines.append(
                f"{ind}_pro_sl_{plb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={plb.swizzle_bytes}, element_bitwidth={plb.elem_bits}, rank=2, transposed=False)"
            )
            lines.append(
                f"{ind}_pro_smem_{plb.node_id}_0 = gl.allocate_shared_memory("
                f"{_gl_dtype(plb.dtype)}, [{plb.phys_shape[0]}, {plb.phys_shape[1]}], _pro_sl_{plb.node_id})"
            )
            lines.append(
                f"{ind}_pro_smem_{plb.node_id}_1 = gl.allocate_shared_memory("
                f"{_gl_dtype(plb.dtype)}, [{plb.phys_shape[0]}, {plb.phys_shape[1]}], _pro_sl_{plb.node_id})"
            )
        lines.extend([
            f"{ind}_pro_bar = mbarrier.allocate_mbarrier(batch=1)",
            f"{ind}mbarrier.init(_pro_bar.index(0), count=1)",
            f"{ind}mbarrier.expect(_pro_bar.index(0), {tot_pro_bytes})",
        ])
        for plb in half_pro2d.values():
            c0, c1 = plb.phys_coords[0], plb.phys_coords[1]
            lines.append(f"{ind}tma.async_copy_global_to_shared({plb.param_name}, [{c0}, {c1}], _pro_bar.index(0), _pro_smem_{plb.node_id}_0)")
            lines.append(f"{ind}tma.async_copy_global_to_shared({plb.param_name}, [({c0}) + {M_half}, {c1}], _pro_bar.index(0), _pro_smem_{plb.node_id}_1)")
        lines.extend([f"{ind}mbarrier.wait(_pro_bar.index(0), 0)", f"{ind}mbarrier.invalidate(_pro_bar.index(0))"])

    # In-loop SMEM & mbarriers (`count=2` on shared empty barriers, `count=1` on split rings!)
    for lb in loads:
        hlb = half_inloop[lb.node_id]
        if lb.node_id in ctx.producer_trans_bridges:
            br = ctx.producer_trans_bridges[lb.node_id]
            lines.extend([
                f"{ind}_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={br.swizzle_bytes}, element_bitwidth={hlb.elem_bits}, rank=2, transposed=False)",
                f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory({_gl_dtype(hlb.dtype)}, [{hlb.depth}, {br.shape[0]}, {br.shape[1]}], _sl_{lb.node_id})",
                f"{ind}_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                f"{ind}_empty_{lb.node_id} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                f"{ind}for _s in gl.static_range({hlb.depth}):",
                f"{ind}    mbarrier.init(_full_{lb.node_id}.index(_s), count=1)",
                f"{ind}    mbarrier.init(_empty_{lb.node_id}.index(_s), count=2)",
                f"{ind}_vraw_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={hlb.swizzle_bytes}, element_bitwidth={hlb.elem_bits}, rank=2, transposed=False)",
                f"{ind}_vraw_{lb.node_id} = gl.allocate_shared_memory({_gl_dtype(hlb.dtype)}, [{hlb.phys_shape[0]}, {hlb.phys_shape[1]}], _vraw_sl_{lb.node_id})",
                f"{ind}_vraw_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch=1)",
                f"{ind}mbarrier.init(_vraw_full_{lb.node_id}.index(0), count=1)",
            ])
        elif lb.node_id in m_split_load_ids:
            lines.append(
                f"{ind}_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={hlb.swizzle_bytes}, element_bitwidth={hlb.elem_bits}, rank=2, transposed=False)"
            )
            for half_idx in (0, 1):
                lines.extend([
                    f"{ind}_smem_{lb.node_id}_{half_idx} = gl.allocate_shared_memory({_gl_dtype(hlb.dtype)}, [{hlb.depth}, {hlb.phys_shape[0]}, {hlb.phys_shape[1]}], _sl_{lb.node_id})",
                    f"{ind}_full_{lb.node_id}_{half_idx} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                    f"{ind}_empty_{lb.node_id}_{half_idx} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                    f"{ind}for _s in gl.static_range({hlb.depth}):",
                    f"{ind}    mbarrier.init(_full_{lb.node_id}_{half_idx}.index(_s), count=1)",
                    f"{ind}    mbarrier.init(_empty_{lb.node_id}_{half_idx}.index(_s), count=1)",
                ])
        else:
            lines.extend([
                f"{ind}_sl_{lb.node_id}: gl.constexpr = gl.NVMMASharedLayout("
                f"swizzle_byte_width={hlb.swizzle_bytes}, element_bitwidth={hlb.elem_bits}, rank=2, transposed=False)",
                f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory({_gl_dtype(hlb.dtype)}, [{hlb.depth}, {hlb.phys_shape[0]}, {hlb.phys_shape[1]}], _sl_{lb.node_id})",
                f"{ind}_full_{lb.node_id} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                f"{ind}_empty_{lb.node_id} = mbarrier.allocate_mbarrier(batch={hlb.depth})",
                f"{ind}for _s in gl.static_range({hlb.depth}):",
                f"{ind}    mbarrier.init(_full_{lb.node_id}.index(_s), count=1)",
                f"{ind}    mbarrier.init(_empty_{lb.node_id}.index(_s), count=2)",
            ])

    if use_pp:
        lines.extend([
            f"{ind}_tok0 = mbarrier.allocate_mbarrier()",
            f"{ind}_tok1 = mbarrier.allocate_mbarrier()",
            f"{ind}mbarrier.init(_tok0, count=1)",
            f"{ind}mbarrier.init(_tok1, count=1)",
        ])

    lines.append(_emit_num_iters(ctx, ind))

    def _cons_call_args(half_idx: int) -> list[str]:
        a: list[str] = [f"_pro_smem_{plb.node_id}_{half_idx}" for plb in ctx.prologue_2d_loads.values()]
        for lb in loads:
            if lb.node_id in m_split_load_ids:
                a.extend([f"_smem_{lb.node_id}_{half_idx}", f"_full_{lb.node_id}_{half_idx}", f"_empty_{lb.node_id}_{half_idx}"])
            else:
                a.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
        if use_pp:
            a.extend(["_tok1", "_tok0"] if half_idx == 0 else ["_tok0", "_tok1"])
        a.extend(store_desc_params + pro_1d_ptrs + scalar_params + ["_num_iters", "0" if half_idx == 0 else str(M_half)])
        if use_pp:
            a.append("False" if half_idx == 0 else "True")
        return a

    c0_args = _cons_call_args(0)
    c1_args = _cons_call_args(1)
    lines.append(
        f"{ind}gl.warp_specialize(["
        f"({func_name}_cons, {_emit_tuple_expr(c0_args)}), "
        f"({func_name}_cons, {_emit_tuple_expr(c1_args)}), "
        f"({func_name}_prod, {_emit_tuple_expr(prod_args)})], "
        f"worker_num_warps=[4, 4], worker_num_regs=[{cons_nreg}, {prod_nreg}])"
    )

    for lb in loads:
        if lb.node_id in m_split_load_ids:
            for half_idx in (0, 1):
                lines.extend([
                    f"{ind}for _s in gl.static_range({lb.depth}):",
                    f"{ind}    mbarrier.invalidate(_full_{lb.node_id}_{half_idx}.index(_s))",
                    f"{ind}    mbarrier.invalidate(_empty_{lb.node_id}_{half_idx}.index(_s))",
                ])
        else:
            lines.extend([
                f"{ind}for _s in gl.static_range({lb.depth}):",
                f"{ind}    mbarrier.invalidate(_full_{lb.node_id}.index(_s))",
                f"{ind}    mbarrier.invalidate(_empty_{lb.node_id}.index(_s))",
            ])
            if lb.node_id in ctx.producer_trans_bridges:
                lines.append(f"{ind}mbarrier.invalidate(_vraw_full_{lb.node_id}.index(0))")
    if use_pp:
        lines.extend([f"{ind}mbarrier.invalidate(_tok0)", f"{ind}mbarrier.invalidate(_tok1)"])

    return "\n".join(lines) + "\n", out_desc_specs, 4


# ---------------------------------------------------------------------------
# 3. Producer Data-Prep Offload WS (`producer_unified` & `producer_split`)
# ---------------------------------------------------------------------------

def emit_ws_prep_offload_kernel(ctx: _LowerContext, func_name: str) -> str:
    """Emit Producer Data-Prep Offload WS (`producer_unified` 2-Role 4w OR `producer_split` 3-Role Load+Prep+Cons)."""
    from laypipe.backends.triton.lower import (
        GluonLoweringUnsupported,
        _emit_elem_node_lines,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_prologue_2d,
        _emit_scratch_allocs,
        _gl_dtype,
        _pick_swizzle_bytes,
        _smem_slot_load_expr,
        _subst_ivar,
    )

    is_split = ctx.pipeline_plan.prep_mode in ("producer_split", "producer_transpose")
    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    direct_loads = [lb for lb in loads if not lb.is_raw_prep_buf]
    raw_loads = [lb for lb in loads if lb.is_raw_prep_buf]
    prep_outs = ctx.prep_out_edges

    if not raw_loads or not prep_outs:
        return emit_ws_consumer_kernel(ctx, func_name)

    pro_1d_ptrs, load_desc_params, scalar_params, ret_phis = _ws_shared_param_lists(ctx, loads)
    ret_vars = [p.var_name for p in ret_phis]

    prep_out_meta: dict[int, tuple[tuple[int, int], str, int, int, int, bool]] = {}
    for pe in prep_outs:
        src_n = ctx.graph.nodes[pe.src_op]
        src_sh = (int(src_n.shape[1]), int(src_n.shape[0])) if ctx.node_transposed.get(src_n.id, False) else (int(src_n.shape[0]), int(src_n.shape[1]))
        dst_n = ctx.graph.nodes[pe.dst_op]
        need_perm_store = False
        psh = src_sh
        if dst_n.kind in ("wgmma", "mma"):
            wi = ctx.wgmmas[dst_n.id]
            if pe.id == wi.b_edge.id:
                psh = (wi.n_dim, wi.k_dim)
                need_perm_store = (pe.view_perm != (1, 0)) if not ctx.node_transposed.get(src_n.id, False) else (pe.view_perm == (1, 0))
        sw = _pick_swizzle_bytes(None, psh, pe.elem_bits, is_wgmma_or_tma=True)
        prep_out_meta[pe.id] = (psh, pe.dtype, pe.elem_bits, sw, ctx.prep_out_depths[pe.id], need_perm_store)

    def _emit_prep_dag(ind: str, raw_slot_map: dict[int, str], raw_wait_map: dict[int, list[str]], raw_rel_map: dict[int, list[str]]) -> list[str]:
        out_l: list[str] = []
        val_of: dict[int, str] = {}
        waited: set[int] = set()
        for pid in sorted(ctx.prep_ops):
            pn = ctx.graph.nodes[pid]
            dst_lv = ctx.node_reg_layout[pid]
            in_exprs: list[str] = []
            for ie in ctx.graph.in_edges(pid):
                if ie.src_op in ctx.inloop_loads:
                    lb = ctx.inloop_loads[ie.src_op]
                    if lb.node_id not in waited and lb.node_id in raw_wait_map:
                        out_l.extend(raw_wait_map[lb.node_id])
                        waited.add(lb.node_id)
                    need_t = (ie.view_perm == (1, 0)) ^ lb.hbm_transpose ^ ctx.node_transposed.get(pid, False)
                    rv = f"_pld_{ie.id}"
                    out_l.append(f"{ind}{rv} = {_smem_slot_load_expr(ctx, lb, raw_slot_map[lb.node_id], dst_lv, need_transpose=need_t)}")
                    in_exprs.append(rv)
                else:
                    in_exprs.append(val_of[ie.src_op])
            ov = f"_pv{pid}"
            if pn.kind == "cast":
                out_l.append(f"{ind}{ov} = {in_exprs[0]}.to({_gl_dtype(pn.dtype)})")
            elif pn.kind == "elem":
                out_l.extend(_emit_elem_node_lines(pn, in_exprs, ov, ind))
            else:
                raise GluonLoweringUnsupported(f"Unsupported Producer prep op: {pn.kind}")
            val_of[pid] = ov
        for rlines in raw_rel_map.values():
            out_l.extend(rlines)
        for pe in prep_outs:
            _, _, _, _, vd, need_perm_store = prep_out_meta[pe.id]
            ps_e, pph_e = _slot_phase_exprs(f"_ps_{pe.id}", f"_pph_{pe.id}", vd)
            st_val = f"gl.permute({val_of[pe.src_op]}, (1, 0))" if need_perm_store else val_of[pe.src_op]
            out_l.extend([
                f"{ind}if _ki >= {vd}:",
                f"{ind}    mbarrier.wait(_po_empty_{pe.id}.index({ps_e}), {pph_e} ^ 1)",
                f"{ind}_po_smem_{pe.id}.index({ps_e}).store({st_val})",
                f"{ind}hopper.fence_async_shared()",
                f"{ind}mbarrier.arrive(_po_full_{pe.id}.index({ps_e}), count=1)",
            ])
            out_l.extend(_emit_ring_step(f"_ps_{pe.id}", f"_pph_{pe.id}", vd, ind))
        return out_l

    lines: list[str] = list(_GLUON_HEADER)
    pi, pbi = "    ", "        "

    if not is_split:
        prod_args = list(load_desc_params)
        for lb in direct_loads:
            prod_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
        for lb in raw_loads:
            prod_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}"])
        for pe in prep_outs:
            prod_args.extend([f"_po_smem_{pe.id}", f"_po_full_{pe.id}", f"_po_empty_{pe.id}"])
        prod_args.extend(scalar_params + ["_num_iters"])

        lines.extend(["@gluon.jit", f"def {func_name}_prod({', '.join(prod_args)}):"])
        for lvar, lexpr in ctx.layout_defs:
            lines.append(f"{pi}{lvar}: gl.constexpr = {lexpr}")
        for lb in direct_loads:
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, pi))
        for pe in prep_outs:
            lines.extend(_emit_ring_init(f"_ps_{pe.id}", f"_pph_{pe.id}", prep_out_meta[pe.id][4], pi))
        lines.append(f"{pi}for _ki in range(_num_iters):")
        for lb in direct_loads:
            lines.extend(_emit_tma_producer_step(ctx, lb, pbi))
        raw_slots: dict[int, str] = {}
        raw_waits: dict[int, list[str]] = {}
        for lb in raw_loads:
            coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_ki")) for c in lb.phys_coords)
            lines.append(f"{pbi}mbarrier.expect(_full_{lb.node_id}.index(0), {lb.tile_bytes})")
            lines.append(
                f"{pbi}tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], "
                f"_full_{lb.node_id}.index(0), _smem_{lb.node_id}.index(0))"
            )
            raw_slots[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
            raw_waits[lb.node_id] = [f"{pbi}mbarrier.wait(_full_{lb.node_id}.index(0), _ki & 1)"]
        lines.extend(_emit_prep_dag(pbi, raw_slots, raw_waits, {}))
        lines.append("")
    else:
        load_args = list(load_desc_params)
        for lb in loads:
            load_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
        load_args.extend(scalar_params + ["_num_iters"])

        lines.extend(["@gluon.jit", f"def {func_name}_load({', '.join(load_args)}):"])
        for lb in loads:
            lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, pi))
        lines.append(f"{pi}for _ki in range(_num_iters):")
        for lb in loads:
            lines.extend(_emit_tma_producer_step(ctx, lb, pbi))
        lines.append("")

        prep_args: list[str] = []
        for lb in raw_loads:
            prep_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
        for pe in prep_outs:
            prep_args.extend([f"_po_smem_{pe.id}", f"_po_full_{pe.id}", f"_po_empty_{pe.id}"])
        prep_args.append("_num_iters")

        lines.extend(["@gluon.jit", f"def {func_name}_prep({', '.join(prep_args)}):"])
        for lvar, lexpr in ctx.layout_defs:
            lines.append(f"{pi}{lvar}: gl.constexpr = {lexpr}")
        for lb in raw_loads:
            lines.extend(_emit_ring_init(f"_rs_{lb.node_id}", f"_rph_{lb.node_id}", lb.depth, pi))
        for pe in prep_outs:
            lines.extend(_emit_ring_init(f"_ps_{pe.id}", f"_pph_{pe.id}", prep_out_meta[pe.id][4], pi))
        lines.append(f"{pi}for _ki in range(_num_iters):")
        raw_slots, raw_waits, raw_rels = {}, {}, {}
        for lb in raw_loads:
            rs_e, rph_e = _slot_phase_exprs(f"_rs_{lb.node_id}", f"_rph_{lb.node_id}", lb.depth)
            raw_slots[lb.node_id] = f"_smem_{lb.node_id}.index({rs_e})"
            raw_waits[lb.node_id] = [f"{pbi}mbarrier.wait(_full_{lb.node_id}.index({rs_e}), {rph_e})"]
            raw_rels[lb.node_id] = [f"{pbi}mbarrier.arrive(_empty_{lb.node_id}.index({rs_e}), count=1)"]
        lines.extend(_emit_prep_dag(pbi, raw_slots, raw_waits, raw_rels))
        for lb in raw_loads:
            lines.extend(_emit_ring_step(f"_rs_{lb.node_id}", f"_rph_{lb.node_id}", lb.depth, pbi))
        lines.append("")

    # --- Consumer Partition ---
    cons_args: list[str] = [f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()]
    for lb in direct_loads:
        cons_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
    for pe in prep_outs:
        cons_args.extend([f"_po_smem_{pe.id}", f"_po_full_{pe.id}", f"_po_empty_{pe.id}"])
    cons_args.extend(pro_1d_ptrs + scalar_params + ["_num_iters"])

    lines.extend(["@gluon.jit", f"def {func_name}_cons({', '.join(cons_args)}):"])
    ci, cbi = "    ", "        "
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ci}{lvar}: gl.constexpr = {lexpr}")
    pro_lines, pro_vars = _emit_prologue_1d(ctx, ci)
    lines.extend(pro_lines)
    lines.extend(_emit_scratch_allocs(ctx, ci))
    lines.extend(_emit_phi_inits(ctx, pro_vars, ci))
    for lb in direct_loads:
        lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ci))
    for pe in prep_outs:
        lines.extend(_emit_ring_init(f"_ps_{pe.id}", f"_pph_{pe.id}", prep_out_meta[pe.id][4], ci))

    lines.append(f"{ci}for _ki in range(_num_iters):")
    slot_map: dict[int, str] = {plb.node_id: f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()}
    wait_map: dict[int, list[str]] = {}
    arrive_map: dict[int, list[str]] = {}
    for lb in direct_loads:
        s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
        slot_map[lb.node_id] = f"_smem_{lb.node_id}.index({s_e})"
        wait_map[lb.node_id] = [f"{cbi}mbarrier.wait(_full_{lb.node_id}.index({s_e}), {ph_e})"]
        if lb.early_release:
            arrive_map[lb.node_id] = [f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"]

    po_slot_map, po_wait_map = {}, {}
    for pe in prep_outs:
        vd = prep_out_meta[pe.id][4]
        ps_e, pph_e = _slot_phase_exprs(f"_ps_{pe.id}", f"_pph_{pe.id}", vd)
        po_slot_map[pe.id] = f"_po_smem_{pe.id}.index({ps_e})"
        po_wait_map[pe.id] = [f"{cbi}mbarrier.wait(_po_full_{pe.id}.index({ps_e}), {pph_e})"]

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=cbi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
        wait_before_load=wait_map, arrive_after_reg_load=arrive_map,
        prep_out_slot_expr=po_slot_map, prep_out_wait=po_wait_map,
        is_async_wgmma=False, skip_nodes=ctx.prep_ops,
    )
    lines.extend(body_lines)
    for p in ctx.phis.values():
        if p.back_edge is not None:
            lines.append(f"{cbi}{p.var_name} = {val_of[p.back_edge.src_op]}")
    for lb in direct_loads:
        if not lb.early_release:
            s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
            lines.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")
    for pe in prep_outs:
        vd = prep_out_meta[pe.id][4]
        ps_e, _ = _slot_phase_exprs(f"_ps_{pe.id}", f"_pph_{pe.id}", vd)
        lines.append(f"{cbi}mbarrier.arrive(_po_empty_{pe.id}.index({ps_e}), count=1)")
    for lb in direct_loads:
        lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, cbi))
    for pe in prep_outs:
        lines.extend(_emit_ring_step(f"_ps_{pe.id}", f"_pph_{pe.id}", prep_out_meta[pe.id][4], cbi))

    lines.append(f"{ci}return {', '.join(ret_vars)}")
    lines.append("")

    # --- Top-Level Entry ---
    ind = "    "
    lines.extend(["@gluon.jit", f"def {func_name}({', '.join(ctx.runtime_params)}):"])
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lvar}: gl.constexpr = {lexpr}")
    pro2d_lines, _ = _emit_prologue_2d(ctx, ind)
    lines.extend(pro2d_lines)
    for lb in loads:
        lines.extend(_emit_load_buf_alloc(lb, lb.depth, ind, with_full_empty=True, need_empty=(is_split or not lb.is_raw_prep_buf)))
    for pe in prep_outs:
        psh, pdt, peb, psw, vd, _ = prep_out_meta[pe.id]
        lines.extend([
            f"{ind}_po_sl_{pe.id}: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width={psw}, element_bitwidth={peb}, rank=2, transposed=False)",
            f"{ind}_po_smem_{pe.id} = gl.allocate_shared_memory({_gl_dtype(pdt)}, [{vd}, {psh[0]}, {psh[1]}], _po_sl_{pe.id})",
            f"{ind}_po_full_{pe.id} = mbarrier.allocate_mbarrier(batch={vd})",
            f"{ind}_po_empty_{pe.id} = mbarrier.allocate_mbarrier(batch={vd})",
            f"{ind}for _s in gl.static_range({vd}):",
            f"{ind}    mbarrier.init(_po_full_{pe.id}.index(_s), count=1)",
            f"{ind}    mbarrier.init(_po_empty_{pe.id}.index(_s), count=1)",
        ])
    lines.append(_emit_num_iters(ctx, ind))

    if not is_split:
        w_regs = _resolve_ws_worker_nregs(ctx, [64])
        lines.append(
            f"{ind}{', '.join(ret_vars)} = gl.warp_specialize("
            f"[({func_name}_cons, {_emit_tuple_expr(cons_args)}), ({func_name}_prod, {_emit_tuple_expr(prod_args)})], "
            f"worker_num_warps=[4], worker_num_regs={w_regs})"
        )
    else:
        w_regs = _resolve_ws_worker_nregs(ctx, [32, 64])
        lines.append(
            f"{ind}{', '.join(ret_vars)} = gl.warp_specialize("
            f"[({func_name}_cons, {_emit_tuple_expr(cons_args)}), ({func_name}_load, {_emit_tuple_expr(load_args)}), ({func_name}_prep, {_emit_tuple_expr(prep_args)})], "
            f"worker_num_warps=[4, 4], worker_num_regs={w_regs})"
        )

    for lb in loads:
        lines.extend([
            f"{ind}for _s in gl.static_range({lb.depth}):",
            f"{ind}    mbarrier.invalidate(_full_{lb.node_id}.index(_s))",
        ])
        if is_split or not lb.is_raw_prep_buf:
            lines.append(f"{ind}    mbarrier.invalidate(_empty_{lb.node_id}.index(_s))")
    for pe in prep_outs:
        vd = prep_out_meta[pe.id][4]
        lines.extend([
            f"{ind}for _s in gl.static_range({vd}):",
            f"{ind}    mbarrier.invalidate(_po_full_{pe.id}.index(_s))",
            f"{ind}    mbarrier.invalidate(_po_empty_{pe.id}.index(_s))",
        ])
    lines.extend(_emit_ws_epilogue(ctx, ret_phis, ind))
    return "\n".join(lines) + "\n"



# ---------------------------------------------------------------------------
# 4. Ampere SM80 1-Group Emitter (`cp.async` + `mma_v2` + `SwizzledSharedLayout`)
# ---------------------------------------------------------------------------

_AMPERE_GLUON_HEADER: tuple[str, ...] = (
    "import triton.experimental.gluon as gluon",
    "import triton.experimental.gluon.language as gl",
    "from triton.experimental.gluon.language.nvidia import ampere",
    "from triton.experimental.gluon.language.nvidia.ampere import async_copy",
    "",
)


def _emit_ampere_cp_async_issue(
    ctx: _LowerContext,
    lb: _LoadBufPlan,
    slot_expr: str,
    iter_idx_expr: str | None,
    ind: str,
) -> list[str]:
    from laypipe.backends.triton.lower import _subst_ivar

    if iter_idx_expr is not None:
        k_e = _k_expr(ctx, iter_idx_expr)
        c0 = _subst_ivar(lb.phys_coords[0], ctx.loop_ivar, k_e)
        c1 = _subst_ivar(lb.phys_coords[1], ctx.loop_ivar, k_e)
        b_off = _subst_ivar(lb.batch_offset, ctx.loop_ivar, k_e)
    else:
        c0, c1, b_off = lb.phys_coords[0], lb.phys_coords[1], lb.batch_offset

    base_ptr = f"({lb.param_name} + ({b_off}))" if b_off != "0" else lb.param_name
    r_e = f"(({c0}) + _ld_r_{lb.node_id})" if c0 != "0" else f"_ld_r_{lb.node_id}"
    c_e = f"(({c1}) + _ld_c_{lb.node_id})" if c1 != "0" else f"_ld_c_{lb.node_id}"
    ptrs = f"{base_ptr} + {r_e}[:, None] * _lp_s0_{lb.param_name} + {c_e}[None, :] * _lp_s1_{lb.param_name}"
    if lb.has_mask:
        mask = f"({r_e}[:, None] < _lp_d0_{lb.param_name}) & ({c_e}[None, :] < _lp_d1_{lb.param_name})"
        return [f"{ind}async_copy.async_copy_global_to_shared({slot_expr}, {ptrs}, mask={mask})"]
    return [f"{ind}async_copy.async_copy_global_to_shared({slot_expr}, {ptrs})"]


def _emit_ampere_cp_async_1d_issue(
    ctx: _LowerContext,
    ln: Any,
    slot_expr: str,
    iter_idx_expr: str,
    ind: str,
) -> list[str]:
    from laypipe.backends.triton.lower import _subst_ivar

    pname = str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
    k_val = _k_expr(ctx, iter_idx_expr)
    base = _subst_ivar(str(ln.attrs.get("ptr_base_expr", "0")), ctx.loop_ivar, k_val)
    ptrs = f"{pname} + ({base}) + _ld1d_c_{ln.id}" if base != "0" else f"{pname} + _ld1d_c_{ln.id}"
    return [f"{ind}async_copy.async_copy_global_to_shared({slot_expr}, {ptrs})"]


def emit_ampere_1group_kernel(ctx: _LowerContext, func_name: str) -> str:
    """Emit Ampere SM80 1-Group `@gluon.jit` kernel using `ampere.async_copy` + `ampere.mma_v2` (zero TMA/Hopper)."""
    from laypipe.backends.triton.lower import (
        _ampere_blocked_layout_expr,
        _emit_epilogue,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_scratch_allocs,
        _gl_dtype,
        _smem_slot_load_expr,
    )

    S = max(1, int(ctx.pipeline_plan.num_stages))
    loads = sorted(ctx.inloop_loads.values(), key=lambda lb: lb.first_use_rank)
    pro_loads = list(ctx.prologue_2d_loads.values())

    # Eligible contiguous in-loop 1D vector loads (e.g. SageAttention `Ks`, KV8 `Ks`/`Vs`, Mamba-2 `G_k`):
    # pipeline them via `cp.async` into tiny SMEM ring buffers alongside 2D tiles to avoid synchronous
    # post-MMA `ld.global` stalls and redundant cross-warp global traffic!
    piped_1d_loads = [
        ln for ln in sorted(ctx.inloop_1d_loads.values(), key=lambda nd: nd.id)
        if len(ln.shape) == 1
        and not ln.attrs.get("is_scalar")
        and str(ln.attrs.get("ptr_elem_stride_expr", "1")) == "1"
        and int(ln.shape[0]) >= 32
        and (int(ln.shape[0]) & (int(ln.shape[0]) - 1)) == 0
        and int(ln.elem_bits) in (16, 32)
        and ln.id in ctx.node_reg_layout
    ]
    has_any_piped = bool(loads or piped_1d_loads)

    extra_ptr_params = [
        f"_lp_{field}_{p}"
        for p in ctx.pointer_params
        for field in ("s0", "s1", "d0", "d1")
    ]
    all_params = list(ctx.runtime_params) + extra_ptr_params

    lines: list[str] = list(_AMPERE_GLUON_HEADER)
    lines.append("@gluon.jit")
    lines.append(f"def {func_name}({', '.join(all_params)}):")
    ind = "    "
    for lname, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lname}: gl.constexpr = {lexpr}")

    pro_lines, pro_vars = _emit_prologue_1d(ctx, ind)
    lines.extend(pro_lines)

    # Pre-declare deduplicated coalesced BlockedLayout & tile index ranges for every 2D pointer load
    # (avoids holding duplicate 16-reg `gl.arange` vectors live across the K-loop for K/V or W_q/W_k/W_v!).
    _seen_blk: dict[str, str] = {}
    _seen_r: dict[tuple[int, str, Any], str] = {}
    _seen_c: dict[tuple[int, str], str] = {}
    for lb in pro_loads + loads:
        bh, bw = int(lb.phys_shape[0]), int(lb.phys_shape[1])
        blk_expr = _ampere_blocked_layout_expr((bh, bw), lb.elem_bits, ctx.num_warps)
        if blk_expr in _seen_blk:
            blk_v = _seen_blk[blk_expr]
        else:
            blk_v = f"_ld_blk_{lb.node_id}"
            _seen_blk[blk_expr] = blk_v
            lines.append(f"{ind}{blk_v}: gl.constexpr = {blk_expr}")

        pk_key = ctx.ampere_cp_async_paired_k_loads.get(lb.node_id)
        r_key = (bh, blk_v, pk_key)
        if r_key in _seen_r:
            lines.append(f"{ind}_ld_r_{lb.node_id} = {_seen_r[r_key]}")
        elif pk_key is not None:
            pk_rows, c_k = pk_key
            k_bits = len(pk_rows)
            blk_mask = (1 << k_bits) - 1
            base_r_key = (bh, blk_v, None)
            if base_r_key in _seen_r:
                raw_r = _seen_r[base_r_key]
            else:
                raw_r = f"_ld_r_raw_{lb.node_id}"
                _seen_r[base_r_key] = raw_r
                lines.append(f"{ind}{raw_r} = gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
            terms: list[str] = [f"({raw_r} & {~blk_mask})"]
            for src_b, rmask in enumerate(pk_rows):
                xor_bits: list[str] = []
                for dst_b in range(k_bits):
                    if (rmask >> dst_b) & 1:
                        xor_bits.append(f"(({raw_r} >> {dst_b}) & 1)" if dst_b > 0 else f"({raw_r} & 1)")
                if (c_k >> src_b) & 1:
                    xor_bits.append("1")
                if xor_bits:
                    b_expr = " ^ ".join(xor_bits)
                    terms.append(f"(({b_expr}) << {src_b})" if src_b > 0 else f"({b_expr})")
            lines.append(f"{ind}_ld_r_{lb.node_id} = " + " | ".join(terms))
            _seen_r[r_key] = f"_ld_r_{lb.node_id}"
        else:
            lines.append(f"{ind}_ld_r_{lb.node_id} = gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
            _seen_r[r_key] = f"_ld_r_{lb.node_id}"

        c_key = (bw, blk_v)
        if c_key in _seen_c:
            lines.append(f"{ind}_ld_c_{lb.node_id} = {_seen_c[c_key]}")
        else:
            lines.append(f"{ind}_ld_c_{lb.node_id} = gl.arange(0, {bw}, layout=gl.SliceLayout(0, {blk_v}))")
            _seen_c[c_key] = f"_ld_c_{lb.node_id}"

    # Pre-declare deduplicated 1D cp.async BlockedLayout & index vectors for pipelined in-loop 1D loads
    _seen_1d_blk: dict[int, str] = {}
    _seen_1d_c: dict[tuple[int, int], str] = {}
    for ln in piped_1d_loads:
        eb = int(ln.elem_bits)
        vec_1d = max(1, 32 // eb)
        n_el = int(ln.shape[0])
        if vec_1d not in _seen_1d_blk:
            bv = f"_ld1d_blk_{vec_1d}"
            _seen_1d_blk[vec_1d] = bv
            lines.append(
                f"{ind}{bv}: gl.constexpr = gl.BlockedLayout("
                f"size_per_thread=[{vec_1d}], threads_per_warp=[32], warps_per_cta=[{ctx.num_warps}], order=[0])"
            )
        bv = _seen_1d_blk[vec_1d]
        ckey = (n_el, vec_1d)
        if ckey in _seen_1d_c:
            lines.append(f"{ind}_ld1d_c_{ln.id} = {_seen_1d_c[ckey]}")
        else:
            lines.append(f"{ind}_ld1d_c_{ln.id} = gl.arange(0, {n_el}, layout={bv})")
            _seen_1d_c[ckey] = f"_ld1d_c_{ln.id}"

    # 2D prologue cp.async loads (e.g. `Q` in FlashAttention)
    pro2d_slots: dict[int, str] = {}
    if pro_loads:
        for lb in pro_loads:
            lines.append(f"{ind}_pro_sl_{lb.node_id}: gl.constexpr = {lb.smem_layout_expr}")
            lines.append(
                f"{ind}_pro_smem_{lb.node_id} = gl.allocate_shared_memory("
                f"{_gl_dtype(lb.dtype)}, [{lb.phys_shape[0]}, {lb.phys_shape[1]}], _pro_sl_{lb.node_id})"
            )
            lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_pro_smem_{lb.node_id}", None, ind))
            pro2d_slots[lb.node_id] = f"_pro_smem_{lb.node_id}"
        lines.append(f"{ind}async_copy.commit_group()")
        lines.append(f"{ind}async_copy.wait_group(0)")
        lines.append(f"{ind}gl.barrier()")
        for lb in pro_loads:
            if lb.node_id in ctx.ampere_hoisted_pro_a:
                _, dot_a_var, need_t = ctx.ampere_hoisted_pro_a[lb.node_id]
                vname = f"_pro_a_{lb.node_id}"
                lines.append(
                    f"{ind}{vname} = {_smem_slot_load_expr(ctx, lb, pro2d_slots[lb.node_id], dot_a_var, need_transpose=need_t)}"
                )
                pro_vars[lb.node_id] = vname

    # Detect Ampere FIFO-Safe Early-Slot Reuse Ring:
    # For lead `L = S - 1 >= 2`, early-release loads (including ALL S2R-loaded buffers on `mma.sync`!)
    # allocate only `L` SMEM slots (overwriting `_cs_e` right after their last S2R load + `gl.barrier()`!)
    # while non-early loads allocate `S = L + 1` slots — cutting 1 full SMEM stage per early buffer
    # (e.g., fitting under A100's 83KB 2-CTA cliff!) in ONE unified `L`-step FIFO `commit_group()`!
    early_reuse_loads = [
        lb for lb in loads
        if lb.early_release and (S >= 3) and (lb.depth == S - 1 or bool(ctx.pipeline_plan.per_buf_last_use_prefetch))
    ]
    early_reuse_ids = {lb.node_id for lb in early_reuse_loads}
    use_early_reuse = (S >= 3) and bool(early_reuse_loads)
    has_non_early = use_early_reuse and (len(early_reuse_loads) < len(loads) or bool(piped_1d_loads))
    L_lead = S - 1

    # In-loop SMEM ring buffers (2D + pipelined 1D)
    for lb in loads:
        alloc_d = L_lead if (use_early_reuse and lb.node_id in early_reuse_ids) else S
        lines.append(f"{ind}_sl_{lb.node_id}: gl.constexpr = {lb.smem_layout_expr}")
        lines.append(
            f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory("
            f"{_gl_dtype(lb.dtype)}, [{alloc_d}, {lb.phys_shape[0]}, {lb.phys_shape[1]}], _sl_{lb.node_id})"
        )
    for ln in piped_1d_loads:
        vec_1d = max(1, 32 // int(ln.elem_bits))
        lines.append(f"{ind}_sl1d_{ln.id}: gl.constexpr = gl.SwizzledSharedLayout(vec={vec_1d}, per_phase=1, max_phase=1, order=[0])")
        lines.append(
            f"{ind}_smem_1d_{ln.id} = gl.allocate_shared_memory("
            f"{_gl_dtype(ln.dtype)}, [{S}, {int(ln.shape[0])}], _sl1d_{ln.id})"
        )
    lines.extend(_emit_scratch_allocs(ctx, ind))
    lines.append(_emit_num_iters(ctx, ind))
    cm_amp = _find_causal_mask(ctx)
    if cm_amp is not None:
        lines.append(_emit_causal_main_iters(ctx, cm_amp, ind))

    # Prologue prefetch:
    # - For S == 2 (double-buffered, L = 1): prefetch iter 0, wait & barrier in prologue, then issue
    #   `cp.async(_nxt = _ki + 1 -> _ns)` at TOP of loop so iter `k+1` overlaps 100% with iter `k` compute,
    #   followed by a single unconditional `wait_group(0); gl.barrier()` at bottom (zero `if/else` split).
    # - For S >= 3 (L >= 2): prefetch `S - 1` stages with unconditional `commit_group()` in prologue,
    #   single top-of-loop `wait_group(S - 2); gl.barrier()`, and bottom-of-loop `cp.async` + unconditional
    #   `commit_group()` (keeps `S - 2 >= 1` tiles in flight during compute with zero mid-loop LLVM hazard!).
    if S == 2 and has_any_piped:
        lines.append(f"{ind}if 0 < _num_iters:")
        for lb in loads:
            lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(0)", "0", ind + "    "))
        for ln in piped_1d_loads:
            lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(0)", "0", ind + "    "))
        lines.append(f"{ind}    async_copy.commit_group()")
        lines.append(f"{ind}    async_copy.wait_group(0)")
        lines.append(f"{ind}gl.barrier()")
    elif S >= 3 and has_any_piped:
        lines.append(f"{ind}for _p in gl.static_range({S - 1}):")
        lines.append(f"{ind}    if _p < _num_iters:")
        for lb in loads:
            lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_p)", "_p", ind + "        "))
        for ln in piped_1d_loads:
            lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(_p)", "_p", ind + "        "))
        lines.append(f"{ind}    async_copy.commit_group()")

    lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

    if S >= 2:
        if (not use_early_reuse) or has_non_early:
            lines.append(f"{ind}_cs = 0")
            lines.append(f"{ind}_ns = {S - 1}")
        if use_early_reuse:
            lines.append(f"{ind}_cs_e = 0")

    lines.append(f"{ind}for _ki in range(_num_iters):")
    bi = ind + "    "
    slot_map: dict[int, str] = dict(pro2d_slots)
    arrive_map: dict[int, list[str]] = {}
    if S == 1:
        if has_any_piped:
            lines.append(f"{bi}if _ki > 0:")
            lines.append(f"{bi}    gl.barrier()")
            for lb in loads:
                lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(0)", "_ki", bi))
            for ln in piped_1d_loads:
                lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(0)", "_ki", bi))
            lines.append(f"{bi}async_copy.commit_group()")
            lines.append(f"{bi}async_copy.wait_group(0)")
            lines.append(f"{bi}gl.barrier()")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(0)"
    elif S == 2:
        if has_any_piped:
            lines.append(f"{bi}_nxt = _ki + 1")
            lines.append(f"{bi}if _nxt < _num_iters:")
            for lb in loads:
                lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_ns)", "_nxt", bi + "    "))
            for ln in piped_1d_loads:
                lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(_ns)", "_nxt", bi + "    "))
            lines.append(f"{bi}    async_copy.commit_group()")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"
    elif use_early_reuse:
        if has_any_piped:
            lines.append(f"{bi}async_copy.wait_group({L_lead - 1})")
            lines.append(f"{bi}gl.barrier()")
        lines.append(f"{bi}_nxt = _ki + {L_lead}")
        for lb in loads:
            if lb.node_id in early_reuse_ids:
                slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs_e)"
                pf_lines = [
                    f"{bi}if _nxt < _num_iters:",
                    f"{bi}    gl.barrier()",
                ] + _emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_cs_e)", "_nxt", bi + "    ")
                arrive_map[lb.node_id] = pf_lines
            else:
                slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"
    else:
        if has_any_piped:
            lines.append(f"{bi}async_copy.wait_group({S - 2})")
            lines.append(f"{bi}gl.barrier()")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
        arrive_after_reg_load=arrive_map or None, is_async_wgmma=False,
        causal_guard_var="_main_iters" if cm_amp is not None else None,
    )
    lines.extend(body_lines)

    for p in ctx.phis.values():
        if p.back_edge is not None:
            lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")

    if has_any_piped and S == 2:
        lines.append(f"{bi}async_copy.wait_group(0)")
        lines.append(f"{bi}gl.barrier()")
    elif has_any_piped and S >= 3:
        if use_early_reuse:
            # Issue any remaining (non-early + 1D) loads for `_nxt = _ki + L` and commit BOTH early + non-early in 1 group!
            if has_non_early:
                lines.append(f"{bi}if _nxt < _num_iters:")
                for lb in loads:
                    if lb.node_id not in early_reuse_ids:
                        lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_ns)", "_nxt", bi + "    "))
                for ln in piped_1d_loads:
                    lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(_ns)", "_nxt", bi + "    "))
            lines.append(f"{bi}async_copy.commit_group()")
        else:
            lines.append(f"{bi}_nxt = _ki + {S - 1}")
            lines.append(f"{bi}if _nxt < _num_iters:")
            for lb in loads:
                lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_ns)", "_nxt", bi + "    "))
            for ln in piped_1d_loads:
                lines.extend(_emit_ampere_cp_async_1d_issue(ctx, ln, f"_smem_1d_{ln.id}.index(_ns)", "_nxt", bi + "    "))
            lines.append(f"{bi}async_copy.commit_group()")
    if S == 2:
        lines.append(f"{bi}_cs = _cs ^ 1")
        lines.append(f"{bi}_ns = _ns ^ 1")
    elif S >= 3:
        if (not use_early_reuse) or has_non_early:
            lines.extend([
                f"{bi}_cs = _cs + 1",
                f"{bi}if _cs == {S}:",
                f"{bi}    _cs = 0",
                f"{bi}_ns = _ns + 1",
                f"{bi}if _ns == {S}:",
                f"{bi}    _ns = 0",
            ])
        if use_early_reuse:
            if L_lead == 2:
                lines.append(f"{bi}_cs_e = _cs_e ^ 1")
            else:
                lines.extend([
                    f"{bi}_cs_e = _cs_e + 1",
                    f"{bi}if _cs_e == {L_lead}:",
                    f"{bi}    _cs_e = 0",
                ])

    phi_vars = {pid: p.var_name for pid, p in ctx.phis.items()}
    lines.extend(_emit_epilogue(ctx, phi_vars, pro_vars, ind))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. AMD CDNA2 (`gfx90a`, MI210/MI250) 1-Group Emitter (wave64 + `AMDMFMALayout(v=2)` + `cdna3.mfma`)
# ---------------------------------------------------------------------------

_CDNA2_GLUON_HEADER: tuple[str, ...] = (
    "import triton.experimental.gluon as gluon",
    "import triton.experimental.gluon.language as gl",
    "from triton.experimental.gluon.language import amd",
    "from triton.experimental.gluon.language.amd import cdna3",
    "",
)


def _emit_cdna2_g2r_load(
    ctx: _LowerContext,
    lb: _LoadBufPlan,
    dst_var: str,
    iter_idx_expr: str | None,
    ind: str,
    *,
    extra_guard: str | None = None,
) -> list[str]:
    from laypipe.backends.triton.lower import _subst_ivar

    if iter_idx_expr is not None:
        k_e = _k_expr(ctx, iter_idx_expr)
        c0 = _subst_ivar(lb.phys_coords[0], ctx.loop_ivar, k_e)
        c1 = _subst_ivar(lb.phys_coords[1], ctx.loop_ivar, k_e)
        b_off = _subst_ivar(lb.batch_offset, ctx.loop_ivar, k_e)
    else:
        c0, c1, b_off = lb.phys_coords[0], lb.phys_coords[1], lb.batch_offset

    base_ptr = f"({lb.param_name} + ({b_off}))" if b_off != "0" else lb.param_name
    r_e = f"(({c0}) + _ld_r_{lb.node_id})" if c0 != "0" else f"_ld_r_{lb.node_id}"
    c_e = f"(({c1}) + _ld_c_{lb.node_id})" if c1 != "0" else f"_ld_c_{lb.node_id}"
    # Use 32-bit AMD hardware `cdna3.buffer_load` when no scalar `extra_guard` is needed
    # (halves address VGPRs & emits `buffer_load_dwordx4`); fall back to `gl.load` only for scalar-guarded loads.
    if extra_guard is None:
        off_i32 = f"({r_e}[:, None] * _lp_s0_{lb.param_name} + {c_e}[None, :] * _lp_s1_{lb.param_name}).to(gl.int32)"
        if lb.has_mask:
            mask_expr = f"({r_e}[:, None] < _lp_d0_{lb.param_name}) & ({c_e}[None, :] < _lp_d1_{lb.param_name})"
            return [f"{ind}{dst_var} = cdna3.buffer_load({base_ptr}, {off_i32}, mask={mask_expr}, other=0)"]
        return [f"{ind}{dst_var} = cdna3.buffer_load({base_ptr}, {off_i32})"]

    ptrs = f"{base_ptr} + {r_e}[:, None] * _lp_s0_{lb.param_name} + {c_e}[None, :] * _lp_s1_{lb.param_name}"
    mask_parts: list[str] = [f"({extra_guard})"]
    if lb.has_mask:
        mask_parts.append(f"({r_e}[:, None] < _lp_d0_{lb.param_name}) & ({c_e}[None, :] < _lp_d1_{lb.param_name})")
    mask_expr = " & ".join(mask_parts)
    return [f"{ind}{dst_var} = gl.load({ptrs}, mask={mask_expr}, other=0)"]


def _emit_cdna2_direct_b_load(
    ctx: _LowerContext,
    lb: _LoadBufPlan,
    dst_var: str,
    iter_idx_expr: str,
    ind: str,
    *,
    extra_guard: str | None = None,
) -> list[str]:
    """Emit zero-LDS 128-bit coalesced `cdna3.buffer_load` directly from prepacked CDNA2 MFMA-B HBM layout."""
    from laypipe.backends.triton.lower import _subst_ivar

    g = lb.cdna2_g2r_b
    assert g is not None
    k_val = _k_expr(ctx, iter_idx_expr)
    k_e = _subst_ivar(g.k_coord, ctx.loop_ivar, k_val)
    off_i32 = f"(_g2r_base_{lb.node_id} + ((({k_e}) // {g.bk}) * _lp_s0_{lb.param_name}).to(gl.int32))"
    if extra_guard is None:
        return [f"{ind}{dst_var} = cdna3.buffer_load({lb.param_name}, {off_i32})"]
    return [f"{ind}{dst_var} = gl.load({lb.param_name} + {off_i32}, mask=({extra_guard}), other=0)"]


def _emit_cdna2_direct_b_unpack(lb: _LoadBufPlan, raw_var: str, dst_var: str, ind: str) -> str:
    """Zero-instruction metadata reshape+permute+convert_layout from CDNA2 G2R Direct `DistributedLinearLayout` to `dot_b`."""
    g = lb.cdna2_g2r_b
    assert g is not None
    return (
        f"{ind}{dst_var} = gl.convert_layout("
        f"gl.permute({raw_var}.reshape({g.n_tiles}, {g.k_groups}, {g.n_atom}, {g.k_tiles}, 4), (3, 1, 4, 0, 2)).reshape({g.bk}, {g.bn}), "
        f"{g.dot_b_layout_var})"
    )


def _emit_cdna2_g2r_1d_load(
    ctx: _LowerContext,
    ln: Any,
    dst_var: str,
    iter_idx_expr: str,
    ind: str,
    *,
    extra_guard: str | None = None,
) -> list[str]:
    from laypipe.backends.triton.lower import _subst_ivar

    pname = str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
    k_val = _k_expr(ctx, iter_idx_expr)
    base = _subst_ivar(str(ln.attrs.get("ptr_base_expr", "0")), ctx.loop_ivar, k_val)
    ptrs = f"{pname} + ({base}) + _ld1d_c_{ln.id}" if base != "0" else f"{pname} + _ld1d_c_{ln.id}"
    if extra_guard:
        return [f"{ind}{dst_var} = gl.load({ptrs}, mask=({extra_guard}), other=0)"]
    return [f"{ind}{dst_var} = gl.load({ptrs})"]


def emit_cdna2_1group_kernel(ctx: _LowerContext, func_name: str) -> str:
    """Emit AMD CDNA2 (`gfx90a`, MI210/MI250) 1-Group `@gluon.jit` kernel using wave64 `AMDMFMALayout(v=2)`
    + `cdna3.mfma` + `cdna3.buffer_load` + zero-LDS 128-bit G2R Direct `PrepackHBM` (100% isolated from Hopper/Ampere)."""
    from laypipe.backends.triton.lower import (
        _cdna_blocked_layout_expr,
        _emit_epilogue,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_scratch_allocs,
        _gl_dtype,
        _smem_slot_load_expr,
    )

    S = max(1, int(ctx.pipeline_plan.num_stages))
    loads = sorted(ctx.inloop_loads.values(), key=lambda lb: lb.first_use_rank)
    lds_loads = [lb for lb in loads if lb.cdna2_g2r_b is None]
    g2r_loads = [lb for lb in loads if lb.cdna2_g2r_b is not None]
    pro_loads = list(ctx.prologue_2d_loads.values())

    piped_1d_loads = [
        ln for ln in sorted(ctx.inloop_1d_loads.values(), key=lambda nd: nd.id)
        if len(ln.shape) == 1
        and not ln.attrs.get("is_scalar")
        and str(ln.attrs.get("ptr_elem_stride_expr", "1")) == "1"
        and int(ln.shape[0]) >= 64
        and (int(ln.shape[0]) & (int(ln.shape[0]) - 1)) == 0
        and int(ln.elem_bits) in (16, 32)
        and ln.id in ctx.node_reg_layout
    ]
    has_any_lds = bool(lds_loads or piped_1d_loads)
    has_any_piped = bool(loads or piped_1d_loads)

    extra_ptr_params = [
        f"_lp_{field}_{p}"
        for p in ctx.pointer_params
        for field in ("s0", "s1", "d0", "d1")
    ]
    all_params = list(ctx.runtime_params) + extra_ptr_params

    lines: list[str] = list(_CDNA2_GLUON_HEADER)
    lines.append("@gluon.jit")
    lines.append(f"def {func_name}({', '.join(all_params)}):")
    ind = "    "
    for lname, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lname}: gl.constexpr = {lexpr}")

    pro_lines, pro_vars = _emit_prologue_1d(ctx, ind)
    lines.extend(pro_lines)

    # Deduplicated wave64 coalesced BlockedLayout & tile index vectors for LDS-staged 2D loads
    _seen_blk: dict[str, str] = {}
    _seen_r: dict[tuple[int, str, Any], str] = {}
    _seen_c: dict[tuple[int, str], str] = {}
    for lb in pro_loads + lds_loads:
        bh, bw = int(lb.phys_shape[0]), int(lb.phys_shape[1])
        blk_expr = _cdna_blocked_layout_expr((bh, bw), lb.elem_bits, ctx.num_warps)
        if blk_expr in _seen_blk:
            blk_v = _seen_blk[blk_expr]
        else:
            blk_v = f"_ld_blk_{lb.node_id}"
            _seen_blk[blk_expr] = blk_v
            lines.append(f"{ind}{blk_v}: gl.constexpr = {blk_expr}")

        pk_key = ctx.ampere_cp_async_paired_k_loads.get(lb.node_id)
        r_key = (bh, blk_v, pk_key)
        if r_key in _seen_r:
            lines.append(f"{ind}_ld_r_{lb.node_id} = {_seen_r[r_key]}")
        elif pk_key is not None:
            pk_rows, c_k = pk_key
            k_bits = len(pk_rows)
            blk_mask = (1 << k_bits) - 1
            base_r_key = (bh, blk_v, None)
            if base_r_key in _seen_r:
                raw_r = _seen_r[base_r_key]
            else:
                raw_r = f"_ld_r_raw_{lb.node_id}"
                _seen_r[base_r_key] = raw_r
                lines.append(f"{ind}{raw_r} = gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
            terms: list[str] = [f"({raw_r} & {~blk_mask})"]
            for src_b, rmask in enumerate(pk_rows):
                xor_bits: list[str] = []
                for dst_b in range(k_bits):
                    if (rmask >> dst_b) & 1:
                        xor_bits.append(f"(({raw_r} >> {dst_b}) & 1)" if dst_b > 0 else f"({raw_r} & 1)")
                if (c_k >> src_b) & 1:
                    xor_bits.append("1")
                if xor_bits:
                    b_expr = " ^ ".join(xor_bits)
                    terms.append(f"(({b_expr}) << {src_b})" if src_b > 0 else f"({b_expr})")
            lines.append(f"{ind}_ld_r_{lb.node_id} = " + " | ".join(terms))
            _seen_r[r_key] = f"_ld_r_{lb.node_id}"
        else:
            lines.append(f"{ind}_ld_r_{lb.node_id} = gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
            _seen_r[r_key] = f"_ld_r_{lb.node_id}"

        c_key = (bw, blk_v)
        if c_key in _seen_c:
            lines.append(f"{ind}_ld_c_{lb.node_id} = {_seen_c[c_key]}")
        else:
            lines.append(f"{ind}_ld_c_{lb.node_id} = gl.arange(0, {bw}, layout=gl.SliceLayout(0, {blk_v}))")
            _seen_c[c_key] = f"_ld_c_{lb.node_id}"

    # Precomputed loop-invariant 32-bit offsets for zero-LDS CDNA2 G2R Direct MFMA-B loads
    for lb in g2r_loads:
        g = lb.cdna2_g2r_b
        assert g is not None
        lines.append(f"{ind}_ld_r_{lb.node_id} = gl.arange(0, {g.rows}, layout=gl.SliceLayout(1, {g.dll_var}))")
        lines.append(f"{ind}_ld_c_{lb.node_id} = gl.arange(0, {g.vec_elems}, layout=gl.SliceLayout(0, {g.dll_var}))")
        lines.append(
            f"{ind}_g2r_base_{lb.node_id} = ((({g.n_coord}) * {g.rows_per_n} + _ld_r_{lb.node_id})[:, None] * {g.vec_elems} "
            f"+ _ld_c_{lb.node_id}[None, :]).to(gl.int32)"
        )

    # Deduplicated 1D wave64 BlockedLayout & index vectors for pipelined in-loop 1D loads
    _seen_1d_blk: dict[int, str] = {}
    _seen_1d_c: dict[tuple[int, int], str] = {}
    for ln in piped_1d_loads:
        eb = int(ln.elem_bits)
        vec_1d = max(1, 32 // eb)
        n_el = int(ln.shape[0])
        if vec_1d not in _seen_1d_blk:
            bv = f"_ld1d_blk_{vec_1d}"
            _seen_1d_blk[vec_1d] = bv
            lines.append(
                f"{ind}{bv}: gl.constexpr = gl.BlockedLayout("
                f"size_per_thread=[{vec_1d}], threads_per_warp=[64], warps_per_cta=[{ctx.num_warps}], order=[0])"
            )
        bv = _seen_1d_blk[vec_1d]
        ckey = (n_el, vec_1d)
        if ckey in _seen_1d_c:
            lines.append(f"{ind}_ld1d_c_{ln.id} = {_seen_1d_c[ckey]}")
        else:
            lines.append(f"{ind}_ld1d_c_{ln.id} = gl.arange(0, {n_el}, layout={bv})")
            _seen_1d_c[ckey] = f"_ld1d_c_{ln.id}"

    # 2D prologue loads (e.g., `Q` in FlashAttention / MLA) staged through LDS -> optional reg hoisting
    pro2d_slots: dict[int, str] = {}
    if pro_loads:
        for lb in pro_loads:
            lines.append(f"{ind}_pro_sl_{lb.node_id}: gl.constexpr = {lb.smem_layout_expr}")
            lines.append(
                f"{ind}_pro_smem_{lb.node_id} = gl.allocate_shared_memory("
                f"{_gl_dtype(lb.dtype)}, [{lb.phys_shape[0]}, {lb.phys_shape[1]}], _pro_sl_{lb.node_id})"
            )
            lines.extend(_emit_cdna2_g2r_load(ctx, lb, f"_pro_tmp_{lb.node_id}", None, ind))
            lines.append(f"{ind}_pro_smem_{lb.node_id}.store(_pro_tmp_{lb.node_id})")
            pro2d_slots[lb.node_id] = f"_pro_smem_{lb.node_id}"
        lines.append(f"{ind}gl.barrier()")
        for lb in pro_loads:
            if lb.node_id in ctx.ampere_hoisted_pro_a:
                _, dot_a_var, need_t = ctx.ampere_hoisted_pro_a[lb.node_id]
                vname = f"_pro_a_{lb.node_id}"
                lines.append(
                    f"{ind}{vname} = {_smem_slot_load_expr(ctx, lb, pro2d_slots[lb.node_id], dot_a_var, need_transpose=need_t)}"
                )
                pro_vars[lb.node_id] = vname

    # In-loop LDS ring buffers ONLY for `lds_loads` (`g2r_loads` consume 0 bytes of LDS!)
    ring_slots = 1 if S == 1 else min(S, 2)
    for lb in lds_loads:
        lines.append(f"{ind}_sl_{lb.node_id}: gl.constexpr = {lb.smem_layout_expr}")
        lines.append(
            f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory("
            f"{_gl_dtype(lb.dtype)}, [{ring_slots}, {lb.phys_shape[0]}, {lb.phys_shape[1]}], _sl_{lb.node_id})"
        )
    for ln in piped_1d_loads:
        vec_1d = max(1, 32 // int(ln.elem_bits))
        lines.append(f"{ind}_sl1d_{ln.id}: gl.constexpr = gl.SwizzledSharedLayout(vec={vec_1d}, per_phase=1, max_phase=1, order=[0])")
        lines.append(
            f"{ind}_smem_1d_{ln.id} = gl.allocate_shared_memory("
            f"{_gl_dtype(ln.dtype)}, [{ring_slots}, {int(ln.shape[0])}], _sl1d_{ln.id})"
        )

    lines.extend(_emit_scratch_allocs(ctx, ind))
    lines.append(_emit_num_iters(ctx, ind))
    cm_cdna = _find_causal_mask(ctx)
    if cm_cdna is not None:
        lines.append(_emit_causal_main_iters(ctx, cm_cdna, ind))

    lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

    if ring_slots == 1:
        lines.append(f"{ind}for _ki in range(_num_iters):")
        bi = ind + "    "
        slot_map: dict[int, str] = dict(pro2d_slots)
        if has_any_piped:
            if has_any_lds:
                lines.append(f"{bi}if _ki > 0:")
                lines.append(f"{bi}    gl.barrier()")
            for lb in lds_loads:
                lines.extend(_emit_cdna2_g2r_load(ctx, lb, f"_ld_v_{lb.node_id}", "_ki", bi))
                lines.append(f"{bi}_smem_{lb.node_id}.index(0).store(_ld_v_{lb.node_id})")
            for lb in g2r_loads:
                lines.extend(_emit_cdna2_direct_b_load(ctx, lb, f"_g2r_raw_{lb.node_id}", "_ki", bi))
            for ln in piped_1d_loads:
                lines.extend(_emit_cdna2_g2r_1d_load(ctx, ln, f"_ld1d_v_{ln.id}", "_ki", bi))
                lines.append(f"{bi}_smem_1d_{ln.id}.index(0).store(_ld1d_v_{ln.id})")
            if has_any_lds:
                lines.append(f"{bi}gl.barrier()")
            for lb in g2r_loads:
                if lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf == 1:
                    lines.append(_emit_cdna2_direct_b_unpack(lb, f"_g2r_raw_{lb.node_id}", f"_g2r_{lb.node_id}", bi))
        for lb in lds_loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
        for lb in g2r_loads:
            slot_map[lb.node_id] = (
                f"_g2r_raw_{lb.node_id}"
                if (lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf > 1)
                else f"_g2r_{lb.node_id}"
            )
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(0)"

        body_lines, val_of = _emit_inloop_compute_body(
            ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
            arrive_after_reg_load=None, is_async_wgmma=False,
            causal_guard_var="_main_iters" if cm_cdna is not None else None,
        )
        lines.extend(body_lines)
        for p in ctx.phis.values():
            if p.back_edge is not None:
                lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")
    elif cm_cdna is None and has_any_piped:
        # S >= 2 unmasked peeled double-buffered register prefetch:
        # eliminates per-iteration `mask=(_has_nxt), other=0` from the hot loop and uses 32-bit `cdna3.buffer_load`!
        lines.append(f"{ind}if _num_iters > 0:")
        ii = ind + "    "
        for lb in lds_loads:
            lines.extend(_emit_cdna2_g2r_load(ctx, lb, f"_p0_{lb.node_id}", "0", ii))
            lines.append(f"{ii}_smem_{lb.node_id}.index(0).store(_p0_{lb.node_id})")
        for lb in g2r_loads:
            lines.extend(_emit_cdna2_direct_b_load(ctx, lb, f"_g2r_cur_{lb.node_id}", "0", ii))
        for ln in piped_1d_loads:
            lines.extend(_emit_cdna2_g2r_1d_load(ctx, ln, f"_p0_1d_{ln.id}", "0", ii))
            lines.append(f"{ii}_smem_1d_{ln.id}.index(0).store(_p0_1d_{ln.id})")
        if has_any_lds:
            lines.append(f"{ii}gl.barrier()")
        lines.append(f"{ii}_cs = 0")
        lines.append(f"{ii}_ns = 1")
        lines.append(f"{ii}for _ki in range(_num_iters - 1):")
        bi = ii + "    "
        lines.append(f"{bi}_nxt = _ki + 1")
        for lb in lds_loads:
            lines.extend(_emit_cdna2_g2r_load(ctx, lb, f"_pf_{lb.node_id}", "_nxt", bi))
        for lb in g2r_loads:
            lines.extend(_emit_cdna2_direct_b_load(ctx, lb, f"_g2r_nxt_{lb.node_id}", "_nxt", bi))
        for ln in piped_1d_loads:
            lines.extend(_emit_cdna2_g2r_1d_load(ctx, ln, f"_pf1d_{ln.id}", "_nxt", bi))
        for lb in g2r_loads:
            if lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf == 1:
                lines.append(_emit_cdna2_direct_b_unpack(lb, f"_g2r_cur_{lb.node_id}", f"_g2r_{lb.node_id}", bi))
        slot_map = dict(pro2d_slots)
        for lb in lds_loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for lb in g2r_loads:
            slot_map[lb.node_id] = (
                f"_g2r_cur_{lb.node_id}"
                if (lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf > 1)
                else f"_g2r_{lb.node_id}"
            )
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"

        body_lines, val_of = _emit_inloop_compute_body(
            ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
            arrive_after_reg_load=None, is_async_wgmma=False,
        )
        lines.extend(body_lines)
        for p in ctx.phis.values():
            if p.back_edge is not None:
                lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")
        for lb in lds_loads:
            lines.append(f"{bi}_smem_{lb.node_id}.index(_ns).store(_pf_{lb.node_id})")
        for ln in piped_1d_loads:
            lines.append(f"{bi}_smem_1d_{ln.id}.index(_ns).store(_pf1d_{ln.id})")
        if has_any_lds:
            lines.append(f"{bi}gl.barrier()")
        for lb in g2r_loads:
            lines.append(f"{bi}_g2r_cur_{lb.node_id} = _g2r_nxt_{lb.node_id}")
        lines.append(f"{bi}_cs = _cs ^ 1")
        lines.append(f"{bi}_ns = _ns ^ 1")

        # Peeled final iteration (`_ki = _num_iters - 1`): compute only, zero redundant prefetch/barrier
        lines.append(f"{ii}_ki = _num_iters - 1")
        for lb in g2r_loads:
            if lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf == 1:
                lines.append(_emit_cdna2_direct_b_unpack(lb, f"_g2r_cur_{lb.node_id}", f"_g2r_tl_{lb.node_id}", ii))
        tail_slot_map = dict(pro2d_slots)
        for lb in lds_loads:
            tail_slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for lb in g2r_loads:
            tail_slot_map[lb.node_id] = (
                f"_g2r_cur_{lb.node_id}"
                if (lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf > 1)
                else f"_g2r_tl_{lb.node_id}"
            )
        for ln in piped_1d_loads:
            tail_slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"
        tl_lines, tl_val_of = _emit_inloop_compute_body(
            ctx, indent=ii, pro_vars=pro_vars, slot_expr_for_load=tail_slot_map,
            arrive_after_reg_load=None, is_async_wgmma=False, var_prefix="tl_",
        )
        lines.extend(tl_lines)
        for p in ctx.phis.values():
            if p.back_edge is not None:
                lines.append(f"{ii}{p.var_name} = {tl_val_of[p.back_edge.src_op]}")
    else:
        # S >= 2 causal-masked loop (single loop to avoid duplicating FlashAttention online softmax body)
        if has_any_piped:
            lines.append(f"{ind}if 0 < _num_iters:")
            for lb in lds_loads:
                lines.extend(_emit_cdna2_g2r_load(ctx, lb, f"_p0_{lb.node_id}", "0", ind + "    "))
                lines.append(f"{ind}    _smem_{lb.node_id}.index(0).store(_p0_{lb.node_id})")
            for lb in g2r_loads:
                lines.extend(_emit_cdna2_direct_b_load(ctx, lb, f"_g2r_cur_{lb.node_id}", "0", ind + "    "))
            for ln in piped_1d_loads:
                lines.extend(_emit_cdna2_g2r_1d_load(ctx, ln, f"_p0_1d_{ln.id}", "0", ind + "    "))
                lines.append(f"{ind}    _smem_1d_{ln.id}.index(0).store(_p0_1d_{ln.id})")
            if has_any_lds:
                lines.append(f"{ind}gl.barrier()")
        lines.append(f"{ind}_cs = 0")
        lines.append(f"{ind}_ns = 1")
        lines.append(f"{ind}for _ki in range(_num_iters):")
        bi = ind + "    "
        slot_map = dict(pro2d_slots)
        if has_any_piped:
            lines.append(f"{bi}_nxt = _ki + 1")
            lines.append(f"{bi}_has_nxt = _nxt < _num_iters")
            for lb in lds_loads:
                lines.extend(
                    _emit_cdna2_g2r_load(ctx, lb, f"_pf_{lb.node_id}", "_nxt", bi, extra_guard="_has_nxt")
                )
            for lb in g2r_loads:
                lines.extend(
                    _emit_cdna2_direct_b_load(ctx, lb, f"_g2r_nxt_{lb.node_id}", "_nxt", bi, extra_guard="_has_nxt")
                )
            for ln in piped_1d_loads:
                lines.extend(
                    _emit_cdna2_g2r_1d_load(ctx, ln, f"_pf1d_{ln.id}", "_nxt", bi, extra_guard="_has_nxt")
                )
            for lb in g2r_loads:
                if lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf == 1:
                    lines.append(_emit_cdna2_direct_b_unpack(lb, f"_g2r_cur_{lb.node_id}", f"_g2r_{lb.node_id}", bi))
        for lb in lds_loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"
        for lb in g2r_loads:
            slot_map[lb.node_id] = (
                f"_g2r_cur_{lb.node_id}"
                if (lb.cdna2_g2r_b is not None and lb.cdna2_g2r_b.subbyte_pf > 1)
                else f"_g2r_{lb.node_id}"
            )
        for ln in piped_1d_loads:
            slot_map[ln.id] = f"_smem_1d_{ln.id}.index(_cs)"

        body_lines, val_of = _emit_inloop_compute_body(
            ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
            arrive_after_reg_load=None, is_async_wgmma=False,
            causal_guard_var="_main_iters" if cm_cdna is not None else None,
        )
        lines.extend(body_lines)
        for p in ctx.phis.values():
            if p.back_edge is not None:
                lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")
        if has_any_piped:
            for lb in lds_loads:
                lines.append(f"{bi}_smem_{lb.node_id}.index(_ns).store(_pf_{lb.node_id})")
            for ln in piped_1d_loads:
                lines.append(f"{bi}_smem_1d_{ln.id}.index(_ns).store(_pf1d_{ln.id})")
            if has_any_lds:
                lines.append(f"{bi}gl.barrier()")
            for lb in g2r_loads:
                lines.append(f"{bi}_g2r_cur_{lb.node_id} = _g2r_nxt_{lb.node_id}")
        lines.append(f"{bi}_cs = _cs ^ 1")
        lines.append(f"{bi}_ns = _ns ^ 1")

    phi_vars = {pid: p.var_name for pid, p in ctx.phis.items()}
    lines.extend(_emit_epilogue(ctx, phi_vars, pro_vars, ind))
    return "\n".join(lines) + "\n"


__all__ = [
    "emit_1group_kernel",
    "emit_ampere_1group_kernel",
    "emit_cdna2_1group_kernel",
    "emit_ws_2consumer_kernel",
    "emit_ws_consumer_kernel",
    "emit_ws_prep_offload_kernel",
]
