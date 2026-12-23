"""LayPipe Module 5b (`core/tuner.py`): Stratified shortlist + ptxas-First cliff pruning + R-amortization (100% DSL-agnostic).

Solves the Layout x Pipeline 2x2 discrete Nash trap without blind Cartesian blowup:
1. Expands each capability-partitioned Pareto layout Phi into ONLY its contract-legal conditional pipelines P(Phi)
2. Filters via 4 deterministic hard gates (`check_hard_gates`) at 0 GPU cost
3. Builds a stratified shortlist across `(tile, layout_family, warp_specialize)` using loop-weighted analytical scoring
4. Deduplicates lowered IRs by SHA-256 and runs `ptxas`-First hardware-cliff pruning (spill & fake-async dead-family kills)
5. Selects optimal `(u*, Phi*, P*)` under reuse-R amortization `J(R) = t_call + t_prep / R` (plus piecewise R table).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from laypipe.core.ir import (
    ArchSpec,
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


def layout_family_tag(layout: LayoutPlan) -> str:
    """Compact structural family label preserving distinct diagonal basins (dual / paired / prepack / RS / SS / G2R)."""
    if layout.native_equivalent:
        return "native"
    rws = sorted({rw.get("kind", "") for rw in layout.rewrites if rw.get("kind")})
    has_prep = any(c.prep_action is not None for c in layout.contracts.values())
    has_inloop_g2r = any(
        c.loop_depth > 0 and c.scope == "reg" and ("g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action)
        for c in layout.contracts.values()
    )
    has_inloop_shared_bridge = any(
        c.loop_depth > 0
        and c.scope == "shared"
        and (c.bar_ops > 0 or "r2s" in c.call_action or "smem_" in c.call_action)
        for c in layout.contracts.values()
    )
    parts = rws if rws else ["base"]
    if has_prep:
        parts.append("prepack")
    if has_inloop_g2r:
        parts.append("g2r")
    elif has_inloop_shared_bridge:
        parts.append("smem_br")
    else:
        parts.append("rs_clean")
    return "+".join(parts)


# ---------------------------------------------------------------------------
# 2. Loop-Weighted Analytical Scoring & Stratified Shortlist
# ---------------------------------------------------------------------------

def loop_weighted_score(
    graph: Graph,
    plan: JointPlan,
    arch: ArchSpec = H100_SPEC,
) -> tuple[float, ...]:
    """Zero-magic-number loop-frequency weighted score (lower is better).

    Prioritizes:
    1. Minimal in-loop runtime bottleneck (`extra_smem`, `gmem_sectors`, `shfl_words`, `bar_ops`) weighted by
       real loop trip count (defaults to 32 if dynamic) vs 1 for prologue/epilogue;
    2. Avoiding the 2-CTA/SM SMEM occupancy cliff (`smem > arch.smem_2cta_cliff_bytes`);
    3. Out-of-loop one-shot cost as tie-breaker.
    """
    sg = materialize_sched_graph(graph, plan.layout)
    smem = estimate_plan_smem_bytes(sg, plan.pipeline)
    over_2cta_cliff = 1 if smem > arch.smem_2cta_cliff_bytes else 0

    in_smem, in_sec, in_shfl, in_bar, in_bc, out_smem, out_sec, out_shfl, out_bar = resource_key(plan.layout)
    trips = [lp.trip_count_est for lp in graph.loops.values() if lp.trip_count_est is not None]
    t_est = float(min(trips)) if trips else 32.0

    # Hopper hardware physics: CTA barrier + SMEM round-trip (~256 cyc) >> single warp shfl word (~2 cyc).
    # Prefer shallower stages first within the same occupancy tier so monotonic ptxas-First spill/fake-async
    # pruning kills deeper stages zero-compile; prefer consumer WS over WG0 prep offload unless offload drops
    # SMEM below the 2-CTA occupancy cliff (which already wins via `over_2cta_cliff`).
    stage_tiebreak = 0.05 * min(4, max(1, plan.pipeline.num_stages))
    prep_tiebreak = {"consumer": 0.0, "producer_unified": 0.5, "producer_split": 0.6}.get(
        plan.pipeline.prep_mode, 0.0
    )
    # Within identical resource_key + stage, prefer layouts that eliminate in-loop transpose
    # (`ldsm_trans` -> offline `prepack`) and prepack all eligible static weights rather than a subset.
    # Magnitude (< 0.05) stays strictly below `stage_tiebreak` so monotonic s=2 < s=3 < s=4 order holds.
    in_trans_ops = sum(
        1 for c in plan.layout.contracts.values()
        if c.loop_depth > 0 and "trans" in c.call_action
    )
    in_prep_ops = sum(
        1 for c in plan.layout.contracts.values()
        if c.loop_depth > 0 and c.prep_action is not None
    )
    layout_tiebreak = 0.01 * min(4, in_trans_ops) - 0.002 * min(8, in_prep_ops)
    in_cost = t_est * (
        in_shfl * 2.0
        + in_bar * 256.0
        + (in_bc - 1) * 128.0
        + in_sec * 0.5
        + in_smem / 4096.0
    )
    out_cost = out_shfl * 2.0 + out_bar * 256.0 + out_sec * 0.5 + out_smem / 4096.0
    return (
        1 if plan.layout.native_equivalent else 0,
        over_2cta_cliff,
        in_cost + out_cost + stage_tiebreak + prep_tiebreak + layout_tiebreak,
        float(smem),
    )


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
                # Native baseline sweeps legal (stages, WS) under the same arch gates for fair floor comparison
                pipes = [
                    PipelinePlan(num_stages=s, num_warps=n_warps, warp_specialize=ws)
                    for s in range(2, max_stages + 1)
                    for ws in ((False, True) if arch.supports_ws else (False,))
                ]
            else:
                pipes = synthesize_pipelines(g, lp, arch, max_stages=max_stages, num_warps=n_warps)

            sg = materialize_sched_graph(g, lp)
            for pipe in pipes:
                profiles: list[tuple[int, int] | None] = [None]
                if include_ws_profiles and pipe.warp_specialize and pipe.sync_edges and arch.ws_reg_profiles:
                    # Add 1 balanced register profile alongside default (40, 232) to avoid explosion
                    profiles.append(arch.ws_reg_profiles[1] if len(arch.ws_reg_profiles) > 1 else arch.ws_reg_profiles[0])
                for rp in profiles:
                    pm_short = {"consumer": "c", "producer_unified": "pu", "producer_split": "ps"}.get(pipe.prep_mode, "c")
                    mode_tag = (
                        f"ws_{pm_short}_d{pipe.num_stages}_{len(set(pipe.versions.values()))}v"
                        if pipe.warp_specialize
                        else f"1g_s{pipe.num_stages}"
                    )
                    if rp is not None:
                        mode_tag += f"_r{rp[0]}_{rp[1]}"
                    jp = JointPlan(
                        tile=tile_dict,
                        layout=lp,
                        pipeline=pipe,
                        reg_profile=rp,
                        tag=f"{lp.tag[:48]}|{mode_tag}",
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
) -> list[JointPlan]:
    """Stratify by `(tile, layout_family, warp_specialize)` in tile-interleaved analytical score order
    so every primary diagonal basin (`RS`/`SS`, `Dual`/`Paired`/`Prepack`, `1-Group`/`2-Group WS`) gets
    sampled at both `s=2` and `s=3` without alphabetical bias or native/tail-family starvation.
    """
    buckets: dict[tuple, list[tuple[tuple[float, ...], JointPlan]]] = {}
    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    for jp in pool:
        tkey = tuple(sorted(jp.tile.items()))
        g = norm_graphs[tkey]
        if jp.layout.native_equivalent:
            bkey = (tkey, "native", False)
        else:
            bkey = (tkey, layout_family_tag(jp.layout), jp.pipeline.warp_specialize)
        sc = loop_weighted_score(g, jp, arch)
        buckets.setdefault(bkey, []).append((sc, jp))

    bucket_entries: dict[tuple, tuple[tuple[float, ...], list[JointPlan]]] = {}
    for bkey, raw_items in buckets.items():
        items = sorted(raw_items, key=lambda x: x[0])
        best_sc = items[0][0]
        # Tier 1 inside bucket: 1 best-scoring candidate per distinct `(ws, prep_mode, num_stages, reg_profile)`
        # so s=2, s=3 (asym), AND s=4 (asym) all get sampled before secondary symmetric variants at the same depth!
        chosen_depth: list[JointPlan] = []
        chosen_variant: list[JointPlan] = []
        deferred: list[JointPlan] = []
        seen_depth_sig: set[tuple[Any, ...]] = set()
        seen_pipe_sig: set[tuple[Any, ...]] = set()
        for _, jp in items:
            p = jp.pipeline
            dsig = (p.warp_specialize, p.prep_mode, p.num_stages, jp.reg_profile)
            psig = (
                p.warp_specialize,
                p.prep_mode,
                p.num_stages,
                tuple(sorted(
                    (se.get("buf_name", ""), se.get("depth", 0), bool(se.get("early_release", False)))
                    for se in p.sync_edges
                )),
                jp.reg_profile,
            )
            if dsig not in seen_depth_sig:
                seen_depth_sig.add(dsig)
                seen_pipe_sig.add(psig)
                chosen_depth.append(jp)
            elif psig not in seen_pipe_sig:
                seen_pipe_sig.add(psig)
                chosen_variant.append(jp)
            else:
                deferred.append(jp)
        chosen = chosen_depth + chosen_variant + deferred
        bucket_entries[bkey] = (best_sc, chosen[:per_bucket])

    # Sort LayPipe buckets within each tile by their best analytical score, then interleave across tiles
    # so smaller tiles (lower raw CTA bytes) never starve larger tiles.
    tile_keys = sorted({bk[0] for bk in bucket_entries})
    lp_by_tile: list[list[list[JointPlan]]] = []
    native_buckets: list[list[JointPlan]] = []
    for tkey in tile_keys:
        t_lp = [
            (sc, bk[2], cands)
            for bk, (sc, cands) in bucket_entries.items()
            if bk[0] == tkey and bk[1] != "native"
        ]
        t_lp.sort(key=lambda x: x[0])
        # Lead each tile with its best 1G (WS=False) AND best WS (WS=True) buckets so multi-tile spaces
        # never starve Hopper WS / Asymmetric Early_Release behind secondary 1G layout families!
        lead: list[list[JointPlan]] = []
        rest: list[list[JointPlan]] = []
        seen_ws: set[bool] = set()
        for _sc, ws_flag, cands in t_lp:
            if ws_flag not in seen_ws:
                seen_ws.add(ws_flag)
                lead.append(cands)
            else:
                rest.append(cands)
        lp_by_tile.append(lead + rest)
        nat = bucket_entries.get((tkey, "native", False))
        if nat is not None:
            native_buckets.append(nat[1])

    ordered_lp: list[list[JointPlan]] = []
    max_len = max((len(lst) for lst in lp_by_tile), default=0)
    for idx in range(max_len):
        for lst in lp_by_tile:
            if idx < len(lst):
                ordered_lp.append(lst[idx])

    # 3-Tier round-robin:
    # Tier 1: top primary LayPipe buckets (best 1G + best WS per tile) get ranks 0 & 1 (`s=2` + `s=3` / asym Early_Release)
    # Tier 2: mandatory Native safety floor gets rank 0 (always sampled within default budget!)
    # Tier 3: top primary LayPipe buckets get rank 2 (`s=4` / deep stages, monotonic after `s=2,3` for ptxas pruning!)
    # Tier 4: remaining tail LayPipe buckets get rank 0, then remaining ranks across all.
    primary_n = min(len(ordered_lp), max(4, 2 * len(tile_keys)))
    primary = ordered_lp[:primary_n]
    tail_lp = ordered_lp[primary_n:]

    shortlist: list[JointPlan] = []

    def _emit(bucket_list: list[list[JointPlan]], ranks: range) -> bool:
        for r in ranks:
            for b in bucket_list:
                if r < len(b):
                    shortlist.append(b[r])
                    if len(shortlist) >= max_total:
                        return True
        return False

    if _emit(primary, range(min(2, per_bucket))):
        return shortlist
    if _emit(native_buckets, range(min(1, per_bucket))):
        return shortlist
    if per_bucket > 2 and _emit(primary, range(2, min(3, per_bucket))):
        return shortlist
    if _emit(tail_lp, range(min(1, per_bucket))):
        return shortlist
    if _emit(primary, range(min(3, per_bucket), per_bucket)):
        return shortlist
    _emit(native_buckets + tail_lp, range(min(1, per_bucket), per_bucket))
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
    """Compute exact lower-envelope intervals `(R_lo, R_hi, winner)` where `winner` minimizes `t_call + t_prep / R`.

    In terms of `x = 1 / R >= 0`, each record is a line `y(x) = t_call + t_prep * x`.
    """
    if not records:
        return ()
    # Sort by descending slope (t_prep_ms) so lower envelope builds left-to-right in x = 1/R
    # Wait: small R = large x, large R = small x -> sort ascending t_call (x=0 value), then ascending t_prep!
    ordered = sorted(records, key=lambda r: (r.t_call_ms, r.t_prep_ms))
    hull: list[tuple[float, TuneRecord]] = []  # (x_start, rec) where x = 1/R
    for rec in ordered:
        if hull and rec.t_prep_ms >= hull[-1][1].t_prep_ms:
            # Strictly higher (or equal) intercept AND higher (or equal) slope -> dominated for all R > 0!
            continue
        while hull:
            x_prev, r_prev = hull[-1]
            # Intersection of r_prev and rec: t_call_prev + t_prep_prev * x = t_call + t_prep * x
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

    # Convert x = 1/R intervals [x_i, x_{i+1}] into R intervals [1/x_{i+1}, 1/x_i]
    intervals: list[tuple[float, float, TuneRecord]] = []
    for i, (x_lo, rec) in enumerate(hull):
        x_hi = hull[i + 1][0] if i + 1 < len(hull) else float("inf")
        r_lo = 0.0 if x_hi == float("inf") else (1.0 / x_hi)
        r_hi = float("inf") if x_lo <= 0.0 else (1.0 / x_lo)
        intervals.append((r_lo, r_hi, rec))
    intervals.sort(key=lambda iv: iv[0])
    return tuple(intervals)


# ---------------------------------------------------------------------------
# 4. Main `ptxas`-First Joint Tuner Entry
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
) -> TuneResult:
    """Execute contract-driven conditional joint tuning with IR SHA-256 dedup & `ptxas`-First cliff pruning.

    Callbacks (100% backend-agnostic):
    - `compile_fn(joint_plan) -> (artifact, ledger, ir_sha256)`
    - `bench_fn(artifact, joint_plan) -> (t_call_ms, t_prep_ms, max_err, ok)`
    """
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
    )

    seen_ir: set[str] = set()
    killed_min_stage: dict[tuple, int] = {}
    measured: list[TuneRecord] = []
    pruned_ptxas = 0
    deduped = 0
    compile_fails = 0

    for jp in shortlist:
        if len(measured) >= budget:
            break
        fam = (
            tuple(sorted(jp.tile.items())),
            layout_family_tag(jp.layout),
            jp.pipeline.num_warps,
            jp.pipeline.warp_specialize,
            jp.pipeline.prep_mode,
        )
        # Monotonicity: if stage s_bad hit spill/fake-async, any deeper stage s >= s_bad in the same family will too
        if jp.pipeline.num_stages >= killed_min_stage.get(fam, 10**9):
            pruned_ptxas += 1
            continue

        try:
            art, ledger, ir_sha = compile_fn(jp)
        except Exception:
            compile_fails += 1
            continue

        if ir_sha in seen_ir:
            deduped += 1
            continue
        seen_ir.add(ir_sha)

        # ptxas-First real hardware-cliff gate BEFORE GPU timing!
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
        if is_smem_oom or ((not jp.layout.native_equivalent) and (is_spill or is_fake_async)):
            prev_min = killed_min_stage.get(fam, 10**9)
            killed_min_stage[fam] = min(prev_min, jp.pipeline.num_stages)
            pruned_ptxas += 1
            continue

        t_call, t_prep, err, ok = bench_fn(art, jp)
        if not ok:
            continue
        measured.append(
            TuneRecord(
                plan=jp,
                ledger=ledger,
                ir_sha256=ir_sha,
                t_call_ms=t_call,
                t_prep_ms=t_prep,
                max_err=err,
                artifact=art,
            )
        )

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
        },
    )
