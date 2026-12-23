"""LayPipe Triton/Gluon Pipeline Schedule Emitters (`laypipe/backends/triton/pipeline_lower.py`).

Layer 3 of `laypipe/backends/triton/` (mirrors `laypipe/backends/tilelang/pipeline_lower.py`):
Deterministically lowers an analyzed `_LowerContext` into one of the 3 LayPipe `PipelinePlan` modes:
  1. `emit_1group_kernel`: 1-Group (`warp_specialize=False`, zero-division ring counters, 1G Asymmetric Early-Release)
  2. `emit_ws_consumer_kernel`: 2-Role Warp-Specialized (`prep_mode="consumer"`, asymmetric `versions`, `Early_Release`, `worker_num_regs`)
  3. `emit_ws_prep_offload_kernel`: Producer Data-Prep Offload (`producer_unified` 2-Role 4w & `producer_split` 3-Role Load+Prep+Cons).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
        return f"{ind}_num_iters = (({ctx.loop_ub}) + {ctx.loop_step - 1}) // {ctx.loop_step}"
    return f"{ind}_num_iters = (({ctx.loop_ub}) - ({ctx.loop_lb}) + {ctx.loop_step - 1}) // {ctx.loop_step}"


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
    out.extend([
        f"{ind}{s_var} = {s_var} + 1",
        f"{ind}if {s_var} == {depth}:",
        f"{ind}    {s_var} = 0",
        f"{ind}    {ph_var} = {ph_var} ^ 1",
    ])
    return out


def _slot_phase_exprs(s_var: str, ph_var: str, depth: int) -> tuple[str, str]:
    return ("0", "(_ki & 1)") if depth <= 1 else (s_var, ph_var)


def _emit_tma_producer_step(ctx: _LowerContext, lb: _LoadBufPlan, ind: str) -> list[str]:
    """Emit one producer TMA ring-buffer step: `wait(_empty) -> expect(_full) -> tma.async_copy -> ring_step`."""
    from laypipe.backends.triton.lower import _subst_ivar

    v = lb.depth
    s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v)
    coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_ki")) for c in lb.phys_coords)
    lines = [
        f"{ind}if _ki >= {v}:",
        f"{ind}    mbarrier.wait(_empty_{lb.node_id}.index({s_e}), {ph_e} ^ 1)",
        f"{ind}mbarrier.expect(_full_{lb.node_id}.index({s_e}), {lb.tile_bytes})",
        f"{ind}tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], "
        f"_full_{lb.node_id}.index({s_e}), _smem_{lb.node_id}.index({s_e}))",
    ]
    lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", v, ind))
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


def _ws_shared_param_lists(ctx: _LowerContext, loads: list[_LoadBufPlan]) -> tuple[list[str], list[str], list[str], list[_PhiInfo]]:
    from laypipe.backends.triton.lower import GluonLoweringUnsupported

    pro_1d_ptrs = list(dict.fromkeys(
        str(ln.attrs.get("ptr_param", ln.hbm_boundary.tensor_name if ln.hbm_boundary else ln.name))
        for ln in ctx.prologue_1d_loads.values()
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
    ring counters and 1-Group Asymmetric Early-Release (`V_early = S - 1`, `V_smem = S`)."""
    from laypipe.backends.triton.lower import (
        _emit_epilogue,
        _emit_inloop_compute_body,
        _emit_phi_inits,
        _emit_prologue_1d,
        _emit_prologue_2d,
        _emit_scratch_allocs,
        _has_inloop_scratch,
        _subst_ivar,
    )

    S = max(1, int(ctx.pipeline_plan.num_stages))
    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    has_scratch = _has_inloop_scratch(ctx)
    async_wgmmas = [wid for wid, wi in ctx.wgmmas.items() if wi.can_be_async]
    use_async = (S >= 2) and (not has_scratch) and bool(async_wgmmas)

    early_loads = [lb for lb in loads if lb.early_release]
    smem_loads = [lb for lb in loads if not lb.early_release]
    use_asym_1g = (S >= 3) and use_async and bool(early_loads) and bool(smem_loads)
    S_e = (S - 1) if use_asym_1g else S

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

    for lb in loads:
        d_lb = S_e if (use_asym_1g and lb.early_release) else S
        lines.extend(_emit_load_buf_alloc(lb, d_lb, ind, with_full_empty=False))
    lines.extend(_emit_scratch_allocs(ctx, ind))

    if use_asym_1g:
        lines.append(f"{ind}_bars_e = mbarrier.allocate_mbarrier(batch={S_e})")
        lines.append(f"{ind}_bars_s = mbarrier.allocate_mbarrier(batch={S})")
        lines.append(f"{ind}for _s in gl.static_range({S_e}):")
        lines.append(f"{ind}    mbarrier.init(_bars_e.index(_s), count=1)")
        lines.append(f"{ind}for _s in gl.static_range({S}):")
        lines.append(f"{ind}    mbarrier.init(_bars_s.index(_s), count=1)")
        lines.append(f"{ind}_bytes_e: gl.constexpr = {sum(lb.tile_bytes for lb in early_loads)}")
        lines.append(f"{ind}_bytes_s: gl.constexpr = {sum(lb.tile_bytes for lb in smem_loads)}")
    else:
        lines.append(f"{ind}_bars = mbarrier.allocate_mbarrier(batch={S})")
        lines.append(f"{ind}for _s in gl.static_range({S}):")
        lines.append(f"{ind}    mbarrier.init(_bars.index(_s), count=1)")
        lines.append(f"{ind}_tot_bytes: gl.constexpr = {sum(lb.tile_bytes for lb in loads)}")

    lines.append(_emit_num_iters(ctx, ind))

    if S >= 2 and loads:
        lines.append(f"{ind}for _p in gl.static_range({S - 1}):")
        lines.append(f"{ind}    if _p < _num_iters:")
        if use_asym_1g:
            lines.append(f"{ind}        mbarrier.expect(_bars_e.index(_p), _bytes_e)")
            lines.append(f"{ind}        mbarrier.expect(_bars_s.index(_p), _bytes_s)")
        else:
            lines.append(f"{ind}        mbarrier.expect(_bars.index(_p), _tot_bytes)")
        for lb in loads:
            coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_p")) for c in lb.phys_coords)
            b_arr = ("_bars_e" if lb.early_release else "_bars_s") if use_asym_1g else "_bars"
            lines.append(
                f"{ind}        tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], {b_arr}.index(_p), _smem_{lb.node_id}.index(_p))"
            )

    lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

    if S >= 2:
        if use_asym_1g:
            lines.extend(_emit_ring_init("_cs_e", "_ph_e", S_e, ind))
            lines.extend(_emit_ring_init("_cs_s", "_ph_s", S, ind))
            lines.append(f"{ind}_ns_s = {S - 1}")
        else:
            lines.extend(_emit_ring_init("_cs", "_ph", S, ind))
            lines.append(f"{ind}_ns = {S - 1}")

    lines.append(f"{ind}for _ki in range(_num_iters):")
    bi = ind + "    "
    wait_map: dict[int, list[str]] | None = None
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
    elif use_asym_1g:
        lines.append(f"{bi}mbarrier.wait(_bars_e.index(_cs_e), _ph_e)")
        topo_pos = {n.id: idx for idx, n in enumerate(ctx.graph.topo_order())}
        first_smem = min(
            smem_loads,
            key=lambda lb: min((topo_pos.get(oe.dst_op, 10**9) for oe in ctx.graph.out_edges(lb.node_id)), default=10**9),
        ).node_id
        wait_map = {first_smem: [f"{bi}mbarrier.wait(_bars_s.index(_cs_s), _ph_s)"]}
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index({'_cs_e' if lb.early_release else '_cs_s'})"
    else:
        lines.append(f"{bi}mbarrier.wait(_bars.index(_cs), _ph)")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
        wait_before_load=wait_map, is_async_wgmma=use_async,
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
        if use_asym_1g:
            lines.append(f"{bi}    gl.barrier()")
            lines.append(f"{bi}    mbarrier.expect(_bars_e.index(_cs_e), _bytes_e)")
            lines.append(f"{bi}    mbarrier.expect(_bars_s.index(_ns_s), _bytes_s)")
            for lb in loads:
                coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_nxt")) for c in lb.phys_coords)
                b_slot = "_bars_e.index(_cs_e)" if lb.early_release else "_bars_s.index(_ns_s)"
                s_idx = "_cs_e" if lb.early_release else "_ns_s"
                lines.append(
                    f"{bi}    tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], {b_slot}, _smem_{lb.node_id}.index({s_idx}))"
                )
        else:
            lines.append(f"{bi}    mbarrier.expect(_bars.index(_ns), _tot_bytes)")
            for lb in loads:
                coords_s = ", ".join(_subst_ivar(c, ctx.loop_ivar, _k_expr(ctx, "_nxt")) for c in lb.phys_coords)
                lines.append(
                    f"{bi}    tma.async_copy_global_to_shared({lb.param_name}, [{coords_s}], _bars.index(_ns), _smem_{lb.node_id}.index(_ns))"
                )

    if S >= 2:
        if use_asym_1g:
            lines.extend(_emit_ring_step("_cs_e", "_ph_e", S_e, bi))
            lines.extend(_emit_ring_step("_cs_s", "_ph_s", S, bi))
            lines.extend([f"{bi}_ns_s = _ns_s + 1", f"{bi}if _ns_s == {S}:", f"{bi}    _ns_s = 0"])
        else:
            lines.extend(_emit_ring_step("_cs", "_ph", S, bi))
            lines.extend([f"{bi}_ns = _ns + 1", f"{bi}if _ns == {S}:", f"{bi}    _ns = 0"])

    if use_async:
        async_phis = [p.var_name for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in async_wgmmas]
        if async_phis:
            lines.append(_emit_async_wgmma_wait(async_phis, 0, ind))

    if use_asym_1g:
        lines.extend([f"{ind}for _s in gl.static_range({S_e}):", f"{ind}    mbarrier.invalidate(_bars_e.index(_s))"])
        lines.extend([f"{ind}for _s in gl.static_range({S}):", f"{ind}    mbarrier.invalidate(_bars_s.index(_s))"])
    else:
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
    )

    loads = sorted(ctx.inloop_loads.values(), key=lambda b: (b.first_use_rank, b.node_id))
    has_scratch = _has_inloop_scratch(ctx)
    smem_wgmma_loads = [lb for lb in loads if lb.is_smem_wgmma_operand]
    smem_wgmma_ids = {lb.node_id for lb in smem_wgmma_loads}
    async_wgmmas = [wid for wid, wi in ctx.wgmmas.items() if wi.can_be_async]
    use_delayed_async = (
        (not has_scratch) and bool(smem_wgmma_loads) and all(lb.depth >= 2 for lb in smem_wgmma_loads) and bool(async_wgmmas)
    )

    prod_nreg = _resolve_ws_worker_nregs(ctx, [40])[0]

    pro_1d_ptrs, load_desc_params, scalar_params, ret_phis = _ws_shared_param_lists(ctx, loads)
    ret_vars = [p.var_name for p in ret_phis]

    lines: list[str] = list(_GLUON_HEADER)

    # --- 1. Producer Partition ---
    prod_args: list[str] = list(load_desc_params)
    for lb in loads:
        prod_args.extend([f"_smem_{lb.node_id}", f"_full_{lb.node_id}", f"_empty_{lb.node_id}"])
    prod_args.extend(scalar_params + ["_num_iters"])

    lines.extend(["@gluon.jit", f"def {func_name}_prod({', '.join(prod_args)}):"])
    pi, pbi = "    ", "        "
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

    for lb in loads:
        pvar = f"_ps_{lb.node_id}" if (use_delayed_async and lb.node_id in smem_wgmma_ids) else None
        lines.extend(_emit_ring_init(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, ci, prev_var=pvar))

    lines.append(f"{ci}for _ki in range(_num_iters):")
    slot_map: dict[int, str] = {plb.node_id: f"_pro_smem_{plb.node_id}" for plb in ctx.prologue_2d_loads.values()}
    wait_map: dict[int, list[str]] = {}
    arrive_map: dict[int, list[str]] = {}
    for lb in loads:
        s_e, ph_e = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
        slot_map[lb.node_id] = f"_smem_{lb.node_id}.index({s_e})"
        wait_map[lb.node_id] = [f"{cbi}mbarrier.wait(_full_{lb.node_id}.index({s_e}), {ph_e})"]
        if lb.early_release:
            arrive_map[lb.node_id] = [f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)"]

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=cbi, pro_vars=pro_vars, slot_expr_for_load=slot_map,
        wait_before_load=wait_map, arrive_after_reg_load=arrive_map, is_async_wgmma=use_delayed_async,
    )
    lines.extend(body_lines)

    if use_delayed_async:
        lines.append(_emit_async_wgmma_wait([val_of[wid] for wid in async_wgmmas], len(async_wgmmas), cbi))
    for p in ctx.phis.values():
        if p.back_edge is not None:
            lines.append(f"{cbi}{p.var_name} = {val_of[p.back_edge.src_op]}")

    if use_delayed_async:
        lines.append(f"{cbi}if _ki > 0:")
        for lb in smem_wgmma_loads:
            lines.append(f"{cbi}    mbarrier.arrive(_empty_{lb.node_id}.index(_ps_{lb.node_id}), count=1)")
        for lb in loads:
            if (not lb.early_release) and (lb.node_id not in smem_wgmma_ids):
                s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                lines.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")
    else:
        for lb in loads:
            if not lb.early_release:
                s_e, _ = _slot_phase_exprs(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth)
                lines.append(f"{cbi}mbarrier.arrive(_empty_{lb.node_id}.index({s_e}), count=1)")

    for lb in loads:
        pvar = f"_ps_{lb.node_id}" if (use_delayed_async and lb.node_id in smem_wgmma_ids) else None
        lines.extend(_emit_ring_step(f"_s_{lb.node_id}", f"_ph_{lb.node_id}", lb.depth, cbi, prev_var=pvar))

    if use_delayed_async:
        async_phis = [p.var_name for p in ctx.phis.values() if p.back_edge is not None and p.back_edge.src_op in async_wgmmas]
        if async_phis:
            lines.append(_emit_async_wgmma_wait(async_phis, 0, ci))

    lines.append(f"{ci}return {', '.join(ret_vars)}")
    lines.append("")

    # --- 3. Top-Level Entry ---
    ind = "    "
    lines.extend(["@gluon.jit", f"def {func_name}({', '.join(ctx.runtime_params)}):"])
    for lvar, lexpr in ctx.layout_defs:
        lines.append(f"{ind}{lvar}: gl.constexpr = {lexpr}")
    pro2d_lines, _ = _emit_prologue_2d(ctx, ind)
    lines.extend(pro2d_lines)
    for lb in loads:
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
    lines.extend(_emit_ws_epilogue(ctx, ret_phis, ind))
    return "\n".join(lines) + "\n"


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

    is_split = (ctx.pipeline_plan.prep_mode == "producer_split")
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
    )

    S = max(1, int(ctx.pipeline_plan.num_stages))
    loads = sorted(ctx.inloop_loads.values(), key=lambda lb: lb.first_use_rank)
    pro_loads = list(ctx.prologue_2d_loads.values())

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

    # Pre-declare coalesced BlockedLayout & tile index ranges for every 2D pointer load
    for lb in pro_loads + loads:
        bh, bw = int(lb.phys_shape[0]), int(lb.phys_shape[1])
        blk_v = f"_ld_blk_{lb.node_id}"
        lines.append(f"{ind}{blk_v}: gl.constexpr = {_ampere_blocked_layout_expr((bh, bw), lb.elem_bits, ctx.num_warps)}")
        lines.append(f"{ind}_ld_r_{lb.node_id} = gl.arange(0, {bh}, layout=gl.SliceLayout(1, {blk_v}))")
        lines.append(f"{ind}_ld_c_{lb.node_id} = gl.arange(0, {bw}, layout=gl.SliceLayout(0, {blk_v}))")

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

    # In-loop SMEM ring buffers
    for lb in loads:
        lines.append(f"{ind}_sl_{lb.node_id}: gl.constexpr = {lb.smem_layout_expr}")
        lines.append(
            f"{ind}_smem_{lb.node_id} = gl.allocate_shared_memory("
            f"{_gl_dtype(lb.dtype)}, [{S}, {lb.phys_shape[0]}, {lb.phys_shape[1]}], _sl_{lb.node_id})"
        )
    lines.extend(_emit_scratch_allocs(ctx, ind))
    lines.append(_emit_num_iters(ctx, ind))

    # Prologue prefetch `S - 1` stages; wait for slot 0 + CTA barrier so slot 0 is visible to all warps
    if S >= 2 and loads:
        lines.append(f"{ind}for _p in gl.static_range({S - 1}):")
        lines.append(f"{ind}    if _p < _num_iters:")
        for lb in loads:
            lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_p)", "_p", ind + "        "))
        lines.append(f"{ind}    async_copy.commit_group()")
        lines.append(f"{ind}async_copy.wait_group({S - 2})")
        lines.append(f"{ind}gl.barrier()")

    lines.extend(_emit_phi_inits(ctx, pro_vars, ind))

    if S >= 2:
        lines.append(f"{ind}_cs = 0")
        lines.append(f"{ind}_ns = {S - 1}")

    lines.append(f"{ind}for _ki in range(_num_iters):")
    bi = ind + "    "
    slot_map: dict[int, str] = dict(pro2d_slots)
    if S == 1:
        if loads:
            for lb in loads:
                lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(0)", "_ki", bi))
            lines.append(f"{bi}async_copy.commit_group()")
            lines.append(f"{bi}async_copy.wait_group(0)")
            lines.append(f"{bi}gl.barrier()")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(0)"
    else:
        if loads:
            lines.append(f"{bi}_nxt = _ki + {S - 1}")
            lines.append(f"{bi}if _nxt < _num_iters:")
            for lb in loads:
                lines.extend(_emit_ampere_cp_async_issue(ctx, lb, f"_smem_{lb.node_id}.index(_ns)", "_nxt", bi + "    "))
            lines.append(f"{bi}    async_copy.commit_group()")
        for lb in loads:
            slot_map[lb.node_id] = f"_smem_{lb.node_id}.index(_cs)"

    body_lines, val_of = _emit_inloop_compute_body(
        ctx, indent=bi, pro_vars=pro_vars, slot_expr_for_load=slot_map, is_async_wgmma=False,
    )
    lines.extend(body_lines)

    for p in ctx.phis.values():
        if p.back_edge is not None:
            lines.append(f"{bi}{p.var_name} = {val_of[p.back_edge.src_op]}")

    if loads:
        if S >= 2:
            lines.append(f"{bi}if _nxt < _num_iters:")
            lines.append(f"{bi}    async_copy.wait_group({S - 2})")
            lines.append(f"{bi}else:")
            lines.append(f"{bi}    async_copy.wait_group(0)")
        lines.append(f"{bi}gl.barrier()")
    if S >= 2:
        lines.extend([
            f"{bi}_cs = _cs + 1",
            f"{bi}if _cs == {S}:",
            f"{bi}    _cs = 0",
            f"{bi}_ns = _ns + 1",
            f"{bi}if _ns == {S}:",
            f"{bi}    _ns = 0",
        ])

    phi_vars = {pid: p.var_name for pid, p in ctx.phis.items()}
    lines.extend(_emit_epilogue(ctx, phi_vars, pro_vars, ind))
    return "\n".join(lines) + "\n"


__all__ = [
    "emit_1group_kernel",
    "emit_ampere_1group_kernel",
    "emit_ws_consumer_kernel",
    "emit_ws_prep_offload_kernel",
]
