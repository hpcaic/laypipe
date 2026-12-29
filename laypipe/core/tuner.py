"""LayPipe Module 5b (`core/tuner.py`): Stratified shortlist + ptxas-First cliff pruning + R-amortization (100% DSL-agnostic).

Solves the Layout x Pipeline 2x2 discrete Nash trap without blind Cartesian blowup:
1. Expands each capability-partitioned Pareto layout Phi into ONLY its contract-legal conditional pipelines P(Phi)
2. Filters via 4 deterministic hard gates (`check_hard_gates`) at 0 GPU cost
3. Builds a stratified shortlist across `(tile, layout_family, pipe_mode)` using Roofline-aware loop-weighted scoring
4. Deduplicates lowered IRs by SHA-256 and runs `ptxas`-First hardware-cliff pruning + dynamic `setmaxnreg` feedback
5. Selects optimal `(u*, Phi*, P*)` under reuse-R amortization `J(R) = t_call + t_prep / R` (plus piecewise R table).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Any, Callable

from laypipe.core.ir import (
    ArchSpec,
    CarrierContract,
    Graph,
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    PtxasLedger,
    resource_key,
)
from laypipe.core.pipeline import (
    check_hard_gates,
    estimate_plan_smem_bytes,
    materialize_sched_graph,
    synthesize_pipelines,
)


# ---------------------------------------------------------------------------
# 1. Flat Tuning Result & Family Classification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TuneRecord:
    """Single compiled & measured candidate record."""

    plan: JointPlan
    ledger: PtxasLedger
    ir_sha256: str
    t_call_ms: float
    t_prep_ms: float = 0.0
    max_err: float = 0.0
    artifact: Any = None


@dataclass(frozen=True)
class TuneResult:
    """Final output of `ptxas_guided_tune`."""

    best: TuneRecord | None
    measured: tuple[TuneRecord, ...] = ()
    pruned_by_ptxas: int = 0
    deduped_ir: int = 0
    compile_failures: int = 0
    piecewise_r_schedule: tuple[tuple[float, float, TuneRecord], ...] = ()
    stats: dict[str, Any] = field(default_factory=dict)


def layout_family_tag(layout: LayoutPlan, graph: Graph | None = None) -> str:
    """Compact structural family label preserving distinct diagonal basins (dual / paired / prepack / RS / SS / G2R)."""
    if layout.native_equivalent:
        return "native"
    rws = sorted({rw.get("kind", "") for rw in layout.rewrites if rw.get("kind")})
    has_prep = any(c.prep_action is not None for c in layout.contracts.values())

    def _is_2d_inloop_g2r(eid: int, c: CarrierContract) -> bool:
        if c.loop_depth <= 0 or c.scope != "reg":
            return False
        if not ("g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action):
            return False
        if graph is not None and eid in graph.edges:
            src_n = graph.nodes[graph.edges[eid].src_op]
            return len(src_n.shape) >= 2
        return ("prepack_hbm_reg" in c.call_action) or (c.tile_bytes >= 1024)

    has_inloop_g2r = any(_is_2d_inloop_g2r(eid, c) for eid, c in layout.contracts.items())
    has_inloop_shared_bridge = any(
        c.loop_depth > 0
        and c.scope == "shared"
        and (c.bar_ops > 0 or "r2s" in c.call_action or "smem_" in c.call_action)
        for c in layout.contracts.values()
    )
    has_prod_trans_bridge = any(
        c.loop_depth > 0 and c.is_m_independent_bridge
        for c in layout.contracts.values()
    )
    has_dual_r2s_ss = any(
        c.loop_depth > 0 and c.call_action == "dual_r2s_wgmma_ss"
        for c in layout.contracts.values()
    )
    parts = rws if rws else ["base"]
    if has_prep:
        parts.append("prepack")
    if has_inloop_g2r:
        parts.append("g2r")
    elif has_prod_trans_bridge:
        parts.append("pt_br")
    elif has_inloop_shared_bridge:
        parts.append("smem_br")
    else:
        parts.append("rs_clean")
    if has_dual_r2s_ss:
        parts.append("ss_lhs")
    return "+".join(parts)


def _is_base_pipeline(jp: JointPlan) -> bool:
    """Return True iff `jp` is a clean non-speculative baseline pipeline (`1g_s{d}` or fused-barrier `ws_c_d{d}`)."""
    p = jp.pipeline
    return (
        p.num_consumer_groups == 1
        and (not p.ping_pong)
        and p.k_sub_stages == 1
        and (not p.async_wgmma_overlap)
        and (not p.cross_iter_compute_overlap)
        and (not p.per_buf_last_use_prefetch)
        and (not p.sync_edges)
        and p.prep_mode == "consumer"
        and jp.reg_profile is None
    )


def pipeline_mode_tag(pipe: PipelinePlan) -> str:
    """Compact human-readable structural tag for a `PipelinePlan`."""
    if pipe.warp_specialize:
        pm_short = {
            "consumer": "c",
            "producer_unified": "pu",
            "producer_split": "ps",
            "producer_transpose": "pt",
        }.get(pipe.prep_mode, "c")
        n_v = len(set(pipe.versions.values())) if pipe.versions else 1
        base = f"ws_{pm_short}_d{pipe.num_stages}_{n_v}v"
        if pipe.num_consumer_groups == 2:
            base += "_pp" if pipe.ping_pong else "_2c"
    else:
        n_v = len(set(pipe.versions.values())) if pipe.versions else 1
        base = f"1g_s{pipe.num_stages}" + (f"_{n_v}v" if n_v > 1 else "")
        if pipe.per_buf_last_use_prefetch:
            base += "_lu"
    if pipe.k_sub_stages > 1:
        base += f"_k{pipe.k_sub_stages}"
    elif pipe.cross_iter_compute_overlap:
        base += "_cm"
    elif pipe.async_wgmma_overlap:
        base += "_aw"
    if pipe.causal_mask_peel:
        base += "_cp"
    return base


# ---------------------------------------------------------------------------
# 2. Roofline-Aware Loop-Weighted Analytical Scoring & Dynamic setmaxnreg
# ---------------------------------------------------------------------------

def loop_weighted_score(
    graph: Graph,
    plan: JointPlan,
    arch: ArchSpec = H100_SPEC,
) -> tuple[float, ...]:
    """Roofline-aware loop-frequency weighted score (lower is better).

    Preserves strict monotonic `s=2 < s=3 < s=4` ordering within identical pipeline mode so
    `ptxas`-First spill/fake-async monotonicity pruning stays 100% sound, while rewarding:
    1. Minimal in-loop layout conflict overhead (`extra_smem`, `gmem_sectors`, `shfl_words`, `bar_ops`);
    2. Avoiding the 2-CTA/SM SMEM occupancy cliff (`smem > arch.smem_2cta_cliff_bytes`);
    3. True compute-compute overlap: 2-Consumer Split-M / Ping-Pong on heavy-SFU 8-warp loops,
       Async WGMMA overlap & Sub-K on pre-GEMM ALU / multi-GEMM loops, and Knapsack asymmetric depths!
    """
    sg = materialize_sched_graph(graph, plan.layout, arch)
    pipe = plan.pipeline
    smem = estimate_plan_smem_bytes(sg, pipe)
    # 8-warp+ WS (`4 prod + 8+ cons >= 12` warps = 384+ threads) is register-file-capped at 1 CTA/SM,
    # so the 2-CTA SMEM cliff only affects 1-Group kernels and 4-warp WS kernels (`<= 256` total threads).
    can_2cta_regs = not (pipe.warp_specialize and pipe.num_warps >= 8)
    over_2cta_cliff = 1 if (can_2cta_regs and smem > arch.smem_2cta_cliff_bytes) else 0

    in_smem, in_sec, in_shfl, in_bar, in_bc, out_smem, out_sec, out_shfl, out_bar = resource_key(plan.layout)
    trips = [lp.trip_count_est for lp in graph.loops.values() if lp.trip_count_est is not None]
    t_est = float(min(trips)) if trips else 32.0

    # Keep stage progression strictly monotonic (`0.05 * s`) within each structural pipeline mode
    stage_tiebreak = 0.05 * min(4, max(1, pipe.num_stages))
    prep_tiebreak = {
        "consumer": 0.0,
        "producer_transpose": -0.02,
        "producer_unified": 0.5,
        "producer_split": 0.6,
    }.get(
        pipe.prep_mode, 0.0
    )

    # Roofline overlap adjustments (magnitude strictly < 0.04 so stage monotonicity & layout dominance hold!)
    roofline_bonus = 0.0
    if pipe.warp_specialize and pipe.num_consumer_groups == 2:
        # 2-Consumer Split-M eliminates cross-WG sync and overlaps TC with SFU on heavy-SFU workloads
        if sg.has_heavy_sfu:
            roofline_bonus -= 0.032 if not pipe.ping_pong else 0.028
        else:
            roofline_bonus -= 0.012
    if pipe.cross_iter_compute_overlap and sg.can_cross_iter_compute_overlap:
        # Cross-iter modulo schedule overlaps GEMM1[k+1] || SFU[k] || GEMM2[k] with wait_wgmma(1)
        roofline_bonus -= 0.014 if pipe.num_consumer_groups == 1 else 0.006
    has_inloop_mech3 = any(c.loop_depth > 0 and "mech3" in c.call_action for c in plan.layout.contracts.values())
    if pipe.async_wgmma_overlap and sg.can_async_wgmma_overlap and pipe.k_sub_stages == 1:
        # Multi-GEMM async WGMMA overlap (`WGMMA(Cg) || dequant(Wu)`, `Q@K + Qpe@Kpe`) beats Sub-K on multi-GEMM!
        alu_ratio = min(1.0, sg.alu_cycles / max(1.0, sg.tc_cycles))
        roofline_bonus -= 0.024 + 0.010 * alu_ratio
    elif pipe.k_sub_stages > 1 and sg.sub_k_candidates:
        # Sub-K shrinks W_f register pressure & overlaps ALU(sub+1) || MMA(sub) most effectively when
        # 2-CTA occupancy / spill pressure is tight (`can_2cta_regs`, i.e. 1G or 4w WS at `s >= 3`)
        # or on large K-tiles (`BK >= 128`) without `mech3` SMEM-transpose barrier splitting.
        bk_tile = int(plan.tile.get("BK", 64))
        if (can_2cta_regs and pipe.num_stages >= 3) or (bk_tile >= 128 and not has_inloop_mech3):
            roofline_bonus -= 0.016 if pipe.k_sub_stages == 2 else 0.010
    if len(set(pipe.versions.values())) >= 2 and over_2cta_cliff == 0 and can_2cta_regs:
        # Knapsack asymmetric depths that keep SMEM under 2-CTA cliff while deepening critical buffers
        roofline_bonus -= 0.008
    if (
        (not pipe.warp_specialize)
        and pipe.per_buf_last_use_prefetch
        and (not has_inloop_mech3)
        and arch.backend_target != "hip"
    ):
        # Per-buffer `last_use` prefetch hides TMA latency in 1G loops without scratch-bridge reg pressure
        roofline_bonus -= 0.006
    if pipe.warp_specialize and any(bool(se.get("early_release", False)) for se in pipe.sync_edges):
        # Reward explicit Early_Release sync scheduling
        roofline_bonus -= 0.004
    elif (
        pipe.warp_specialize
        and (not pipe.sync_edges)
        and pipe.prep_mode == "consumer"
        and pipe.k_sub_stages == 1
        and (not pipe.async_wgmma_overlap)
    ):
        roofline_bonus -= 0.003
    if (not can_2cta_regs) and pipe.versions:
        # 8-warp+ WS is already register-bound to 1 CTA/SM up to 227KB SMEM; when both fit,
        # prefer fuller ring depths (e.g. `(3,3,3)` over needlessly shrunk `(3,2,2)`) to hide TMA latency.
        mean_v = sum(pipe.versions.values()) / float(len(pipe.versions))
        roofline_bonus -= 0.0005 * min(4.0, mean_v)

    in_trans_ops = sum(
        1 for c in plan.layout.contracts.values()
        if c.loop_depth > 0 and "trans" in c.call_action
    )
    in_scalar_lds = sum(
        1 for c in plan.layout.contracts.values()
        if c.loop_depth > 0 and "scalar_lds" in c.call_action
    )
    in_prep_ops = sum(
        1 for c in plan.layout.contracts.values()
        if c.loop_depth > 0 and c.prep_action is not None
    )
    layout_tiebreak = 0.01 * min(4, in_trans_ops) - 0.002 * min(8, in_prep_ops)
    in_g2r_cost = (64.0 * t_est) if (sg.has_inloop_g2r and (arch.supports_tma or arch.supports_ldmatrix)) else 0.0
    in_cost = t_est * (
        in_shfl * 2.0
        + in_bar * 256.0
        + (in_bc - 1) * 128.0
        + in_scalar_lds * 512.0
        + in_sec * 0.5
        + in_smem / 4096.0
    ) + in_g2r_cost
    out_cost = out_shfl * 2.0 + out_bar * 256.0 + out_sec * 0.5 + out_smem / 4096.0
    return (
        1 if plan.layout.native_equivalent else 0,
        over_2cta_cliff,
        in_cost + out_cost + stage_tiebreak + prep_tiebreak + roofline_bonus + layout_tiebreak,
        float(smem),
    )


def suggest_ws_reg_profile(
    plan: JointPlan,
    ledger: PtxasLedger,
    arch: ArchSpec = H100_SPEC,
    *,
    mode: str = "rescue",
) -> tuple[int, int] | None:
    """`ptxas`-Feedback Dynamic `setmaxnreg` Solver (Upgrade 5, 100% DSL-agnostic).

    Given a compiled WS plan and its observed `PtxasLedger`, computes a tight 8-register-aligned
    `(prod_nreg, cons_nreg)` satisfying `128 * prod_r + (num_warps * 32) * cons_r <= reg_budget`:
    - `mode="rescue"`: When a WS plan spilled (`spill_bytes > max_tolerable`), donate Producer down
      to `24` regs and grant Consumers maximum legal register headroom (e.g., `(24, 240)` / `(24, 232)`).
    - `mode="occupancy"`: When a non-spilling WS plan is stuck at `cta_per_sm == 1` even though
      `smem_bytes <= arch.smem_2cta_cliff_bytes`, tighten `cons_nreg` around `regs_per_thread` so
      `total_cta_regs <= arch.reg_file_per_sm // 2` — unlocking `2 CTA/SM`!
    """
    pipe = plan.pipeline
    if not (arch.supports_ws and pipe.warp_specialize and pipe.prep_mode in ("consumer", "producer_transpose")):
        return None
    cons_threads = pipe.num_warps * arch.warp_size
    prod_threads = 4 * arch.warp_size
    if cons_threads <= 0:
        return None

    min_prod_r = 56 if pipe.prep_mode == "producer_transpose" else 24
    if mode == "rescue":
        prod_r = min_prod_r
        max_cons = ((arch.reg_file_per_sm - prod_threads * prod_r) // cons_threads) // 8 * 8
        cons_r = min(240, max(64, max_cons))
        cand = (prod_r, cons_r)
        if plan.reg_profile == cand:
            return None
        return cand

    if mode == "occupancy":
        if ledger.spill_bytes > 0 or ledger.cta_per_sm >= 2:
            return None
        if ledger.smem_bytes > arch.smem_2cta_cliff_bytes:
            return None
        if ledger.regs_per_thread <= 0:
            return None
        # Need total CTA regs <= reg_file_per_sm // 2 to co-schedule 2 CTAs/SM
        half_file = arch.reg_file_per_sm // 2
        prod_r = min_prod_r
        max_2cta_cons = ((half_file - prod_threads * prod_r) // cons_threads) // 8 * 8
        need_cons = ((ledger.regs_per_thread + 7) // 8) * 8
        if need_cons > max_2cta_cons or max_2cta_cons < 48:
            return None
        cons_r = max(48, min(max_2cta_cons, max(need_cons, 96)))
        cand = (prod_r, cons_r)
        if plan.reg_profile == cand:
            return None
        return cand

    return None


def build_conditional_joint_pool(
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Graph, list[LayoutPlan]]],
    arch: ArchSpec = H100_SPEC,
    *,
    max_stages: int = 4,
    include_native: bool = True,
    include_ws_profiles: bool = True,
) -> list[JointPlan]:
    """Build contract-driven conditional JointPlan pool `(u, Phi, P)` passing all 4 physical hard gates."""
    pool: list[JointPlan] = []
    for tile_key, (g, layouts) in graph_by_tile.items():
        tile_dict = dict(tile_key)
        n_warps = int(g.attrs.get("num_warps", 4))
        cands_layouts = list(layouts)
        if include_native:
            cands_layouts.insert(0, LayoutPlan(tag="native_equivalent", native_equivalent=True))

        for lp in cands_layouts:
            if lp.native_equivalent:
                native_s_start = 1 if arch.mma_isa == "mfma" else 2
                pipes = [
                    PipelinePlan(num_stages=s, num_warps=n_warps, warp_specialize=ws)
                    for s in range(native_s_start, max_stages + 1)
                    for ws in ((False, True) if arch.supports_ws else (False,))
                ]
            else:
                pipes = synthesize_pipelines(g, lp, arch, max_stages=max_stages, num_warps=n_warps)

            sg = materialize_sched_graph(g, lp, arch)
            for pipe in pipes:
                profiles: list[tuple[int, int] | None] = [None]
                if include_ws_profiles and pipe.warp_specialize and pipe.sync_edges and arch.ws_reg_profiles and pipe.prep_mode != "producer_transpose":
                    cand_rp = arch.ws_reg_profiles[1] if len(arch.ws_reg_profiles) > 1 else arch.ws_reg_profiles[0]
                    # Only pre-attach a static tightened reg_profile when it can physically unlock 2 CTA/SM
                    # (`<= reg_file_per_sm // 2`); 8-warp+ WS is register-bound to 1 CTA/SM and relies on
                    # dynamic `ptxas`-feedback `mode="rescue"` instead of needless consumer-register squeezing.
                    if (4 * arch.warp_size * cand_rp[0] + pipe.num_warps * arch.warp_size * cand_rp[1]) <= (arch.reg_file_per_sm // 2):
                        profiles.append(cand_rp)
                for rp in profiles:
                    mode_tag = pipeline_mode_tag(pipe)
                    if rp is not None:
                        mode_tag += f"_r{rp[0]}_{rp[1]}"
                    jp = JointPlan(
                        tile=tile_dict,
                        layout=lp,
                        pipeline=pipe,
                        reg_profile=rp,
                        tag=f"{lp.tag[:44]}|{mode_tag}",
                    )
                    ok, _ = check_hard_gates(g, jp, arch, sgraph=sg)
                    if ok:
                        pool.append(jp)
    return pool


def stratified_shortlist(
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Graph, list[LayoutPlan]]],
    pool: list[JointPlan],
    arch: ArchSpec = H100_SPEC,
    *,
    per_bucket: int = 3,
    max_total: int = 32,
    prefer_steady_state: bool = True,
) -> list[JointPlan]:
    """Stratify by `(tile, layout_family, warp_specialize)` in tile-interleaved analytical score order
    so every primary diagonal basin (`RS`/`SS`, `Dual`/`Paired`/`Prepack`, `1-Group`/`WS`/`2-Consumer`/`Sub-K`)
    gets sampled without alphabetical bias or native/tail-family starvation.
    """
    buckets: dict[tuple, list[tuple[tuple[float, ...], JointPlan]]] = {}
    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    for jp in pool:
        tkey = tuple(sorted(jp.tile.items()))
        g = norm_graphs[tkey]
        if jp.layout.native_equivalent:
            bkey = (tkey, "native", False, ())
        else:
            wkey = tuple(sorted(jp.layout.warp_policies.items())) if jp.layout.warp_policies else ()
            if not arch.supports_tma:
                pro_reg = any(
                    c.loop_depth == 0
                    and c.scope == "reg"
                    and eid in g.edges
                    and g.nodes[g.edges[eid].src_op].kind == "load"
                    and len(g.nodes[g.edges[eid].src_op].shape) == 2
                    for eid, c in jp.layout.contracts.items()
                )
                bkey = (tkey, layout_family_tag(jp.layout, g), jp.pipeline.warp_specialize, wkey, pro_reg)
            else:
                bkey = (tkey, layout_family_tag(jp.layout, g), jp.pipeline.warp_specialize, wkey)
        sc = loop_weighted_score(g, jp, arch)
        buckets.setdefault(bkey, []).append((sc, jp))

    bucket_entries: dict[tuple, tuple[tuple[float, ...], list[JointPlan]]] = {}
    for bkey, raw_items in buckets.items():
        items = sorted(raw_items, key=lambda x: x[0])
        best_sc = items[0][0]
        # Tier 1 inside bucket: 1 best-scoring candidate per distinct `(ws, prep_mode, num_stages)`
        # so s=2, s=3, AND s=4 ALWAYS make the shortlist; ALSO guarantee the clean baseline (`_is_base_pipeline`:
        # plain `1g_s{d}` or fused-barrier `ws_c_d{d}`) isn't evicted by speculative micro-optimizations,
        # and Tier 2 adds complementary structural pipeline variants (2-Consumer / Ping-Pong / Sub-K / Async / Knapsack).
        chosen_depth: list[JointPlan] = []
        chosen_base: list[JointPlan] = []
        chosen_variant: list[JointPlan] = []
        deferred: list[JointPlan] = []
        seen_depth_sig: set[tuple[Any, ...]] = set()
        seen_base_stage: set[tuple[Any, ...]] = set()
        seen_pipe_sig: set[tuple[Any, ...]] = set()
        for _, jp in items:
            p = jp.pipeline
            dsig = (
                p.warp_specialize,
                p.prep_mode,
                p.num_stages,
            )
            is_base_pipe = _is_base_pipeline(jp)
            psig = (
                p.warp_specialize,
                p.prep_mode,
                p.num_consumer_groups,
                p.ping_pong,
                p.k_sub_stages,
                p.async_wgmma_overlap,
                p.cross_iter_compute_overlap,
                p.per_buf_last_use_prefetch,
                p.num_stages,
                tuple(sorted(p.versions.items())),
                tuple(sorted(
                    (se.get("buf_name", ""), se.get("depth", 0), bool(se.get("early_release", False)))
                    for se in p.sync_edges
                )),
                jp.reg_profile,
            )
            if dsig not in seen_depth_sig:
                seen_depth_sig.add(dsig)
                seen_pipe_sig.add(psig)
                if is_base_pipe:
                    seen_base_stage.add((p.warp_specialize, p.prep_mode, p.num_stages))
                chosen_depth.append(jp)
            elif is_base_pipe and (p.warp_specialize, p.prep_mode, p.num_stages) not in seen_base_stage:
                seen_base_stage.add((p.warp_specialize, p.prep_mode, p.num_stages))
                seen_pipe_sig.add(psig)
                chosen_base.append(jp)
            elif psig not in seen_pipe_sig:
                seen_pipe_sig.add(psig)
                chosen_variant.append(jp)
            else:
                deferred.append(jp)
        chosen = chosen_depth + chosen_base[:3] + chosen_variant + deferred
        bucket_entries[bkey] = (best_sc, chosen[:per_bucket])

    tile_keys = sorted({bk[0] for bk in bucket_entries})
    lead_by_tile: list[list[list[JointPlan]]] = []
    distinct_tail_by_tile: list[list[list[JointPlan]]] = []
    dominated_tail_by_tile: list[list[list[JointPlan]]] = []
    native_buckets: list[list[JointPlan]] = []

    def _strip_prepack(fam_tag: str) -> str:
        return "+".join(tok for tok in fam_tag.split("+") if tok != "prepack")

    for tkey in tile_keys:
        t_lp = [
            (sc, bk[1], bk[2], cands)
            for bk, (sc, cands) in bucket_entries.items()
            if bk[0] == tkey and bk[1] != "native"
        ]
        t_lp.sort(key=lambda x: x[0])
        lead: list[list[JointPlan]] = []
        lead_prepack_bases: set[tuple[bool, str]] = set()
        dist_tail: list[list[JointPlan]] = []
        dom_tail: list[list[JointPlan]] = []
        seen_ws: set[bool] = set()
        for _sc, fam_tag, ws_flag, cands in t_lp:
            if ws_flag not in seen_ws:
                seen_ws.add(ws_flag)
                lead.append(cands)
                if "prepack" in fam_tag.split("+"):
                    lead_prepack_bases.add((ws_flag, _strip_prepack(fam_tag)))
            else:
                # In steady-state tuning (`reuse_R is None`), a non-Prepack sibling with the exact same
                # rewrite & scope as an already-selected `+prepack` primary bucket is strictly dominated
                # on in-loop cost; defer it behind primary deepening instead of starving primary stages!
                is_dom_non_prepack = (
                    prefer_steady_state
                    and ("prepack" not in fam_tag.split("+"))
                    and ((ws_flag, _strip_prepack(fam_tag)) in lead_prepack_bases)
                )
                if is_dom_non_prepack:
                    dom_tail.append(cands)
                else:
                    dist_tail.append(cands)
        lead_by_tile.append(lead)
        distinct_tail_by_tile.append(dist_tail)
        dominated_tail_by_tile.append(dom_tail)
        nat = bucket_entries.get((tkey, "native", False, ()))
        if nat is not None:
            native_buckets.append(nat[1])

    def _interleave(groups: list[list[list[JointPlan]]]) -> list[list[JointPlan]]:
        out: list[list[JointPlan]] = []
        mlen = max((len(lst) for lst in groups), default=0)
        for idx in range(mlen):
            for lst in groups:
                if idx < len(lst):
                    out.append(lst[idx])
        return out

    primary = _interleave(lead_by_tile)
    distinct_tail = _interleave(distinct_tail_by_tile)
    dominated_tail = _interleave(dominated_tail_by_tile)
    primary_n = max(4, len(primary))

    shortlist: list[JointPlan] = []

    def _emit(bucket_list: list[list[JointPlan]], ranks: range) -> bool:
        for r in ranks:
            for b in bucket_list:
                if r < len(b):
                    shortlist.append(b[r])
                    if len(shortlist) >= max_total:
                        return True
        return False

    if _emit(primary, range(min(1, per_bucket))):
        return shortlist
    if _emit(native_buckets, range(min(1, per_bucket))):
        return shortlist
    if per_bucket > 1 and _emit(primary, range(1, min(3, per_bucket))):
        return shortlist
    # Sample rank-0 of genuinely distinct secondary Pareto layout families (e.g., Dual vs Mech3)
    if _emit(distinct_tail[:primary_n], range(min(1, per_bucket))):
        return shortlist
    if _emit(distinct_tail[primary_n:], range(min(1, per_bucket))):
        return shortlist
    if _emit(primary, range(min(3, per_bucket), per_bucket)):
        return shortlist
    if _emit(native_buckets + distinct_tail, range(min(1, per_bucket), per_bucket)):
        return shortlist
    _emit(dominated_tail, range(per_bucket))
    return shortlist


# ---------------------------------------------------------------------------
# 3. Reuse-R Amortization & Piecewise Optimal Schedule
# ---------------------------------------------------------------------------

def amortized_latency(rec: TuneRecord, reuse_R: float | None) -> float:
    """Exact amortized cost J(R) = t_call + t_prep / R (steady-state t_call when reuse_R is None/inf)."""
    if reuse_R is None or reuse_R <= 0 or rec.t_prep_ms <= 0:
        return rec.t_call_ms
    return rec.t_call_ms + rec.t_prep_ms / float(reuse_R)


def build_piecewise_r_schedule(records: list[TuneRecord]) -> tuple[tuple[float, float, TuneRecord], ...]:
    """Compute exact lower-envelope intervals `(R_lo, R_hi, winner)` where `winner` minimizes `t_call + t_prep / R`."""
    if not records:
        return ()
    ordered = sorted(records, key=lambda r: (r.t_call_ms, r.t_prep_ms))
    hull: list[tuple[float, TuneRecord]] = []  # (x_start, rec) where x = 1/R
    for rec in ordered:
        if hull and rec.t_prep_ms >= hull[-1][1].t_prep_ms:
            continue
        while hull:
            x_prev, r_prev = hull[-1]
            denom = r_prev.t_prep_ms - rec.t_prep_ms
            if denom <= 1e-12:
                x_int = float("inf")
            else:
                x_int = (rec.t_call_ms - r_prev.t_call_ms) / denom
            if x_int <= x_prev:
                hull.pop()
            else:
                hull.append((x_int, rec))
                break
        if not hull:
            hull.append((0.0, rec))

    intervals: list[tuple[float, float, TuneRecord]] = []
    for i, (x_lo, rec) in enumerate(hull):
        x_hi = hull[i + 1][0] if i + 1 < len(hull) else float("inf")
        r_lo = 0.0 if x_hi == float("inf") else (1.0 / x_hi)
        r_hi = float("inf") if x_lo <= 0.0 else (1.0 / x_lo)
        intervals.append((r_lo, r_hi, rec))
    intervals.sort(key=lambda iv: iv[0])
    return tuple(intervals)


# ---------------------------------------------------------------------------
# 4. Main `ptxas`-First Joint Tuner Entry (with Dynamic `setmaxnreg` Feedback)
# ---------------------------------------------------------------------------

def ptxas_guided_tune(
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Graph, list[LayoutPlan]]],
    compile_fn: Callable[[JointPlan], tuple[Any, PtxasLedger, str]],
    bench_fn: Callable[[Any, JointPlan], tuple[float, float, float, bool]],
    arch: ArchSpec = H100_SPEC,
    *,
    reuse_R: float | None = None,
    budget: int = 16,
    max_stages: int = 4,
    per_bucket: int = 3,
    include_native: bool = True,
    include_ws_profiles: bool = True,
    enable_dynamic_setmaxnreg: bool | None = None,
    compile_workers: int = 1,
) -> TuneResult:
    """Execute contract-driven conditional joint tuning with IR SHA-256 dedup, `ptxas`-First cliff pruning,
    `ptxas`-feedback dynamic `setmaxnreg` refinement (spill rescue + 2-CTA occupancy unlock), and optional
    parallel wave compilation (`compile_workers > 1`) with strictly serialized main-thread GPU timing.

    Callbacks (100% backend-agnostic):
    - `compile_fn(joint_plan) -> (artifact, ledger, ir_sha256)`
    - `bench_fn(artifact, joint_plan) -> (t_call_ms, t_prep_ms, max_err, ok)`
    """
    use_dyn_nreg = bool(include_ws_profiles) if enable_dynamic_setmaxnreg is None else bool(enable_dynamic_setmaxnreg)
    n_workers = max(1, int(compile_workers))
    pool = build_conditional_joint_pool(
        graph_by_tile, arch,
        max_stages=max_stages,
        include_native=include_native,
        include_ws_profiles=include_ws_profiles,
    )
    shortlist = stratified_shortlist(
        graph_by_tile, pool, arch,
        per_bucket=per_bucket,
        max_total=max(budget * 3, 24),
        prefer_steady_state=(reuse_R is None),
    )

    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    seen_ir: set[str] = set()
    attempted_base_keys: set[tuple] = set()
    killed_min_stage: dict[tuple, int] = {}
    measured: list[TuneRecord] = []
    spilled_fallback: list[tuple[JointPlan, Any, PtxasLedger, str]] = []
    killed_skipped: list[JointPlan] = []
    pruned_ptxas = 0
    deduped = 0
    compile_fails = 0
    reg_refinements = 0
    baseline_polish = 0
    tried_reg_refines: set[tuple] = set()
    compile_wall_s = 0.0

    def _family_key(jp: JointPlan) -> tuple:
        p = jp.pipeline
        tkey = tuple(sorted(jp.tile.items()))
        wkey = tuple(sorted(jp.layout.warp_policies.items())) if jp.layout.warp_policies else ()
        g = norm_graphs.get(tkey)
        # On non-TMA targets (e.g. A100 SM80), separate prologue-in-reg (`Q:reg`) vs prologue-in-SMEM (`Q:shared`)
        # so a register-spilling `Q:reg` variant never poisons `killed_min_stage` for `Q:shared`!
        pro_reg = False
        if (not arch.supports_tma) and (not jp.layout.native_equivalent) and g is not None:
            pro_reg = any(
                c.loop_depth == 0
                and c.scope == "reg"
                and eid in g.edges
                and g.nodes[g.edges[eid].src_op].kind == "load"
                and len(g.nodes[g.edges[eid].src_op].shape) >= 2
                for eid, c in jp.layout.contracts.items()
            )
        return (
            tkey,
            layout_family_tag(jp.layout, g),
            p.num_warps,
            p.warp_specialize,
            p.prep_mode,
            wkey,
            pro_reg,
        )

    def _base_stage_key(jp: JointPlan) -> tuple:
        return (
            tuple(sorted(jp.tile.items())),
            jp.layout.tag,
            jp.pipeline.warp_specialize,
            jp.pipeline.num_stages,
        )

    def _try_measure(jp: JointPlan, art: Any, ledger: PtxasLedger, ir_sha: str) -> TuneRecord | None:
        t_call, t_prep, err, ok = bench_fn(art, jp)
        if not ok:
            return None
        rec = TuneRecord(
            plan=jp, ledger=ledger, ir_sha256=ir_sha,
            t_call_ms=t_call, t_prep_ms=t_prep, max_err=err, artifact=art,
        )
        measured.append(rec)
        return rec

    def _safe_compile(jp: JointPlan) -> tuple[bool, Any]:
        try:
            return True, compile_fn(jp)
        except Exception as exc:
            return False, exc

    def _consume_compiled(jp: JointPlan, ok_c: bool, payload: Any) -> None:
        nonlocal pruned_ptxas, deduped, compile_fails, reg_refinements, compile_wall_s
        if not ok_c:
            compile_fails += 1
            return
        art, ledger, ir_sha = payload
        if ir_sha in seen_ir:
            deduped += 1
            return
        seen_ir.add(ir_sha)

        fam = _family_key(jp)
        if _is_base_pipeline(jp):
            attempted_base_keys.add(_base_stage_key(jp))
        # ptxas-First real hardware-cliff gate BEFORE GPU timing!
        is_occ_slim = (
            jp.reg_profile is not None
            and jp.pipeline.warp_specialize
            and (4 * arch.warp_size * jp.reg_profile[0] + jp.pipeline.num_warps * arch.warp_size * jp.reg_profile[1])
            <= (arch.reg_file_per_sm // 2)
        )
        if is_occ_slim and ledger.spill_bytes > 0:
            # Reject spilled 2-CTA occupancy slim-down WITHOUT poisoning `killed_min_stage[fam]`
            # for un-slimmed (`reg_profile=None`) WS stages in the same family!
            pruned_ptxas += 1
            return
        is_spill = ledger.spill_bytes > arch.max_tolerable_spill_bytes
        is_smem_oom = ledger.smem_bytes > arch.smem_cap_bytes
        is_fake_async = (
            (not jp.layout.native_equivalent)
            and bool(ledger.raw_ptx_sha256)
            and jp.pipeline.num_stages >= 3
            and jp.pipeline.warp_specialize
            and ledger.async_cp_count == 0
            and ledger.tma_cp_count == 0
        )

        # Dynamic setmaxnreg spill rescue before killing the WS family
        if (
            use_dyn_nreg
            and is_spill
            and (not is_smem_oom)
            and (not jp.layout.native_equivalent)
            and jp.pipeline.warp_specialize
        ):
            rp_rescue = suggest_ws_reg_profile(jp, ledger, arch, mode="rescue")
            rkey = (fam, pipeline_mode_tag(jp.pipeline), rp_rescue)
            if rp_rescue is not None and rkey not in tried_reg_refines:
                tried_reg_refines.add(rkey)
                jp_r = JointPlan(
                    tile=jp.tile, layout=jp.layout, pipeline=jp.pipeline,
                    reg_profile=rp_rescue, tag=f"{jp.tag}_r{rp_rescue[0]}_{rp_rescue[1]}",
                )
                t0 = time.perf_counter()
                ok_r, pay_r = _safe_compile(jp_r)
                compile_wall_s += time.perf_counter() - t0
                if ok_r:
                    art_r, led_r, sha_r = pay_r
                    if sha_r not in seen_ir:
                        seen_ir.add(sha_r)
                        if led_r.spill_bytes <= arch.max_tolerable_spill_bytes and led_r.smem_bytes <= arch.smem_cap_bytes:
                            reg_refinements += 1
                            _try_measure(jp_r, art_r, led_r, sha_r)
                            return
                        if led_r.smem_bytes <= arch.smem_cap_bytes and led_r.spill_bytes < ledger.spill_bytes:
                            spilled_fallback.append((jp_r, art_r, led_r, sha_r))
                else:
                    compile_fails += 1

        if is_smem_oom or ((not jp.layout.native_equivalent) and (is_spill or is_fake_async)):
            if (not is_smem_oom) and is_spill and (not is_fake_async):
                spilled_fallback.append((jp, art, ledger, ir_sha))
            # On non-TMA targets (A100 SM80), a tiny boundary spill (<= 32B) or `_lu` variant at `s=2` does not
            # monotonically guarantee `s=3` spills (e.g. `kv8_fa_causal`: `s=2 spill=8B` vs `s=3 spill=0B`).
            poison_higher_stages = (
                arch.supports_tma
                or is_smem_oom
                or is_fake_async
                or (ledger.spill_bytes > 32 and not jp.pipeline.per_buf_last_use_prefetch)
            )
            if poison_higher_stages:
                prev_min = killed_min_stage.get(fam, 10**9)
                killed_min_stage[fam] = min(prev_min, jp.pipeline.num_stages)
            pruned_ptxas += 1
            return

        rec = _try_measure(jp, art, ledger, ir_sha)

        # Dynamic setmaxnreg 2-CTA occupancy unlock when a clean WS candidate is stuck at 1 CTA/SM under 2-CTA SMEM cliff
        if (
            use_dyn_nreg
            and rec is not None
            and len(measured) < budget
            and (not jp.layout.native_equivalent)
            and jp.pipeline.warp_specialize
        ):
            rp_occ = suggest_ws_reg_profile(jp, ledger, arch, mode="occupancy")
            okey = (fam, pipeline_mode_tag(jp.pipeline), rp_occ)
            if rp_occ is not None and okey not in tried_reg_refines:
                tried_reg_refines.add(okey)
                jp_o = JointPlan(
                    tile=jp.tile, layout=jp.layout, pipeline=jp.pipeline,
                    reg_profile=rp_occ, tag=f"{jp.tag}_r{rp_occ[0]}_{rp_occ[1]}",
                )
                t0 = time.perf_counter()
                ok_o, pay_o = _safe_compile(jp_o)
                compile_wall_s += time.perf_counter() - t0
                if ok_o:
                    art_o, led_o, sha_o = pay_o
                    if (
                        sha_o not in seen_ir
                        and led_o.spill_bytes == 0
                        and led_o.smem_bytes <= arch.smem_cap_bytes
                    ):
                        seen_ir.add(sha_o)
                        reg_refinements += 1
                        _try_measure(jp_o, art_o, led_o, sha_o)
                else:
                    compile_fails += 1

    cursor = 0
    n_short = len(shortlist)

    def _eval_candidates(
        cands: list[JointPlan],
        limit: int,
        *,
        start_idx: int = 0,
        track_polish: bool = False,
    ) -> int:
        nonlocal pruned_ptxas, compile_wall_s, baseline_polish
        idx = start_idx
        n_c = len(cands)
        if n_workers <= 1:
            while idx < n_c and len(measured) < limit:
                jp = cands[idx]
                idx += 1
                fam = _family_key(jp)
                if jp.pipeline.num_stages >= killed_min_stage.get(fam, 10**9):
                    pruned_ptxas += 1
                    killed_skipped.append(jp)
                    continue
                before_m = len(measured)
                t0 = time.perf_counter()
                ok_c, pay_c = _safe_compile(jp)
                compile_wall_s += time.perf_counter() - t0
                _consume_compiled(jp, ok_c, pay_c)
                if track_polish and len(measured) > before_m:
                    baseline_polish += len(measured) - before_m
            return idx

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="lp-comp") as executor:
            while idx < n_c and len(measured) < limit:
                rem_budget = max(1, limit - len(measured))
                wave_cap = min(n_workers, rem_budget)
                wave: list[JointPlan] = []
                while idx < n_c and len(wave) < wave_cap:
                    jp = cands[idx]
                    idx += 1
                    fam = _family_key(jp)
                    if jp.pipeline.num_stages >= killed_min_stage.get(fam, 10**9):
                        pruned_ptxas += 1
                        killed_skipped.append(jp)
                        continue
                    wave.append(jp)
                if not wave:
                    break
                t0 = time.perf_counter()
                futs = [executor.submit(_safe_compile, jp) for jp in wave]
                wave_results = [f.result() for f in futs]
                compile_wall_s += time.perf_counter() - t0
                for jp, (ok_c, pay_c) in zip(wave, wave_results):
                    if len(measured) >= limit:
                        break
                    fam = _family_key(jp)
                    if jp.pipeline.num_stages >= killed_min_stage.get(fam, 10**9):
                        pruned_ptxas += 1
                        killed_skipped.append(jp)
                        continue
                    before_m = len(measured)
                    _consume_compiled(jp, ok_c, pay_c)
                    if track_polish and len(measured) > before_m:
                        baseline_polish += len(measured) - before_m
        return idx

    # Phase 1: Stratified exploration across all (tile, primary_layout, {1G, WS}) basins
    polish_reserve = min(4, budget // 6) if budget >= 12 else 0
    cursor = _eval_candidates(shortlist, max(1, budget - polish_reserve), start_idx=cursor)

    # Phase 2: Empirical Top-2 Basin Non-Regression Polish (strictly inside `budget`) —
    # Verify unmeasured clean baselines (`1g_s{d}` / fused-barrier `ws_c_d{d}`) on the Top-2
    # empirically fastest `(tile, layout, ws)` basins so speculative micro-opts never regress!
    if polish_reserve > 0 and measured and len(measured) < budget:
        best_by_basin: dict[tuple, TuneRecord] = {}
        for rec in measured:
            if rec.plan.layout.native_equivalent:
                continue
            bkey = (
                tuple(sorted(rec.plan.tile.items())),
                rec.plan.layout.tag,
                rec.plan.pipeline.warp_specialize,
            )
            prev = best_by_basin.get(bkey)
            rec_key = (amortized_latency(rec, reuse_R), -rec.plan.pipeline.num_stages)
            prev_key = (amortized_latency(prev, reuse_R), -prev.plan.pipeline.num_stages) if prev is not None else None
            if prev_key is None or rec_key < prev_key:
                best_by_basin[bkey] = rec
        top_basins = sorted(best_by_basin.items(), key=lambda kv: amortized_latency(kv[1], reuse_R))[:2]

        base_pool_by_key: dict[tuple, JointPlan] = {}
        for jp in pool:
            if (not jp.layout.native_equivalent) and _is_base_pipeline(jp):
                base_pool_by_key.setdefault(_base_stage_key(jp), jp)

        per_basin_cands: list[list[JointPlan]] = []
        for (tkey_b, lp_tag_b, ws_b), best_rec in top_basins:
            best_s = best_rec.plan.pipeline.num_stages
            stage_order: list[int] = []
            min_s = 1 if arch.mma_isa == "mfma" else 2
            cand_stages = (best_s, 2, 1, 3, 4) if arch.mma_isa == "mfma" else (best_s, 3, 4, 2)
            for st in cand_stages:
                if min_s <= st <= max_stages and st not in stage_order:
                    stage_order.append(st)
            bcands: list[JointPlan] = []
            for st in stage_order:
                bsk = (tkey_b, lp_tag_b, ws_b, st)
                if bsk in attempted_base_keys:
                    continue
                cand = base_pool_by_key.get(bsk)
                if cand is not None:
                    fam_c = _family_key(cand)
                    if cand.pipeline.num_stages < killed_min_stage.get(fam_c, 10**9):
                        bcands.append(cand)
            if bcands:
                per_basin_cands.append(bcands)

        polish_queue: list[JointPlan] = []
        if per_basin_cands:
            # Give #1 fastest basin its top 2 clean stages first, then interleave #2 and remaining stages of #1
            b0 = per_basin_cands[0]
            polish_queue.extend(b0[:2])
            if len(per_basin_cands) > 1:
                b1 = per_basin_cands[1]
                polish_queue.extend(b1[:1])
                polish_queue.extend(b0[2:])
                polish_queue.extend(b1[1:])
            else:
                polish_queue.extend(b0[2:])
        if polish_queue:
            _eval_candidates(polish_queue, budget, track_polish=True)

    # Phase 3: Spend any remaining budget continuing `shortlist[cursor:]`
    if len(measured) < budget and cursor < n_short:
        cursor = _eval_candidates(shortlist, budget, start_idx=cursor)

    # Inherent-spill fallback (e.g., DeepSeek-V3 MLA D=512 where `acc_o` alone occupies >=256 regs/thread,
    # making 0B spill physically impossible for every non-OOM plan): adaptively relax spill ceiling to
    # `min_base_spill + max(256, max_tolerable_spill_bytes)` and evaluate lowest-spill + deferred plans.
    if (not measured) and spilled_fallback:
        spilled_fallback.sort(key=lambda item: (item[2].spill_bytes, item[2].smem_bytes))
        base_spill = spilled_fallback[0][2].spill_bytes
        relaxed_cap = base_spill + max(256, arch.max_tolerable_spill_bytes)
        for jp_f, art_f, led_f, sha_f in spilled_fallback:
            if len(measured) >= budget:
                break
            if led_f.spill_bytes <= relaxed_cap or len(measured) < 4:
                _try_measure(jp_f, art_f, led_f, sha_f)
        for jp_k in killed_skipped:
            if len(measured) >= budget:
                break
            t0 = time.perf_counter()
            ok_k, pay_k = _safe_compile(jp_k)
            compile_wall_s += time.perf_counter() - t0
            if not ok_k:
                compile_fails += 1
                continue
            art_k, led_k, sha_k = pay_k
            if sha_k in seen_ir:
                deduped += 1
                continue
            seen_ir.add(sha_k)
            if led_k.smem_bytes <= arch.smem_cap_bytes and led_k.spill_bytes <= relaxed_cap:
                _try_measure(jp_k, art_k, led_k, sha_k)

    best = min(measured, key=lambda r: amortized_latency(r, reuse_R)) if measured else None
    pw = build_piecewise_r_schedule(measured)
    return TuneResult(
        best=best,
        measured=tuple(measured),
        pruned_by_ptxas=pruned_ptxas,
        deduped_ir=deduped,
        compile_failures=compile_fails,
        piecewise_r_schedule=pw,
        stats={
            "pool_size": len(pool),
            "shortlist_size": len(shortlist),
            "measured_count": len(measured),
            "killed_families": len(killed_min_stage),
            "reg_refinements": reg_refinements,
            "baseline_polish": baseline_polish,
            "compile_workers": n_workers,
            "compile_wall_s": round(compile_wall_s, 4),
        },
    )
