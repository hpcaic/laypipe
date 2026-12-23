"""Paper-Grade H100 Triton / Gluon Evaluation Suite (`eval_h100_triton.py`).

Evaluates 10 representative LLM / Transformer workloads on NVIDIA H100 through the EXACT same
Triton 3.7.1 LLVM / PTX / `ptxas` compiler backend across 3 experiments:
  Exp 1 (End-to-End vs Strongest Native Triton):
    - Sweeps unmodified `@triton.jit` with Hopper TMA (`TensorDescriptor`) over FULL
      (tile x num_stages={2,3,4} x num_warps={4,8} x WS={False,True}) + captures exact PTX counters.
  Exp 2 (Necessity of Joint Layout x Pipeline Co-Tuning — 4-Way Triton Ablation):
    [1] Native Triton Best          : Strongest tuned `@triton.jit` TMA across full sweep
    [2] Layout-First Greedy         : Pick best (tile, layout) under 1G s=2 -> tune pipeline on locked layout
    [3] LayPipe LayOnly + Sym-Pipe  : Best LayPipe layout + standard symmetric 1G s=2..4 pipelining (no WS / Early_Release / Offload)
    [4] LayPipe-Triton Full Joint   : Complete `@gluon.jit` co-tuned (Tile x Layout x {1G, WS, Asym Early_Release, Producer Offload})
  Exp 3 (Tuner Effectiveness, Wall-Clock Efficiency, Funnel, Convergence & Reuse-R):
    - Measures real wall-clock compile+bench time of Native Exhaustive Sweep vs Gluon Oracle vs
      LayPipe-Triton `ptxas`-First Joint Tuner, plus convergence across B=(1,2,4,6,8,12,16) and Reuse-R!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from typing import Any, Callable

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from laypipe.backends.triton import extract_graph, lower_and_compile
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan, PtxasLedger
from laypipe.core.tuner import (
    TuneRecord,
    build_conditional_joint_pool,
    build_piecewise_r_schedule,
    layout_family_tag,
    loop_weighted_score,
    ptxas_guided_tune,
    stratified_shortlist,
)
from laypipe.runtime.cache import StaticWeightCache

# Reuse exact verified @triton.jit kernels from bench_triton_gluon_2x2
from benchmarks.bench_triton_gluon_2x2 import (
    _bench_ms,
    fa_fp8_v_sd_kernel,
    fa_fp8_vt_kernel,
    fp8_dual_out_kernel,
    fp8_vtrans_kernel,
    gated_gemm_kernel,
    marlin_w8a16_kernel,
    mla_fp8_kernel,
    two_gemm_chained_kernel,
    w8a16_swiglu_kernel,
)


def _extract_ptx_counters(art: Any) -> dict[str, int]:
    """Extract exact hardware & PTX counters from a Triton / Gluon compiled artifact."""
    ptx = str(art.compiled.asm.get("ptx", "")) if getattr(art, "compiled", None) is not None else ""
    led: PtxasLedger = art.ledger
    return {
        "regs": int(led.regs_per_thread),
        "spill_bytes": int(led.spill_bytes),
        "smem_bytes": int(led.smem_bytes),
        "cta_per_sm": int(led.cta_per_sm),
        "wgmma": len(re.findall(r"wgmma\.mma_async", ptx)),
        "tma": len(re.findall(r"cp\.async\.bulk\.tensor", ptx)),
        "shfl": len(re.findall(r"shfl\.sync", ptx)),
        "prmt": len(re.findall(r"prmt\.b32", ptx)),
        "lds128": len(re.findall(r"ld\.shared\.v4", ptx)),
        "lds_scalar": len(re.findall(r"ld\.shared\.[su]16|ld\.shared\.b8", ptx)),
        "sts": len(re.findall(r"st\.shared\.", ptx)),
        "bar_sync": len(re.findall(r"bar\.sync|mbarrier\.try_wait", ptx)),
        "setmaxnreg": len(re.findall(r"setmaxnreg\.", ptx)),
    }


def _pack_triton_rec(
    ms: float,
    t_prep_ms: float,
    max_err: float,
    flops: float,
    art: Any,
    *,
    tile: dict[str, int],
    num_stages: int,
    num_warps: int,
    warp_specialize: bool,
    prep_mode: str,
    early_release: bool,
    layout_tag: str,
    rewrites: list[str],
    has_prepack: bool,
    cfg: str,
) -> dict[str, Any]:
    hw = _extract_ptx_counters(art)
    return {
        "ms": round(float(ms), 5),
        "t_prep_ms": round(float(t_prep_ms), 5),
        "tflops": round(flops / (max(1e-9, ms) * 1e9), 2),
        "max_err": round(float(max_err), 6),
        "tile": dict(tile),
        "layout_tag": layout_tag,
        "rewrites": rewrites,
        "has_prepack": has_prepack,
        "num_stages": int(num_stages),
        "num_warps": int(num_warps),
        "warp_specialize": bool(warp_specialize),
        "prep_mode": prep_mode,
        "early_release": bool(early_release),
        "cfg": cfg,
        **hw,
    }


def _sweep_native_triton_best(
    jit_fn, args_fn, tile_cfgs, grid_fn, base_ce, flops: float,
    *, verify_fn, max_err_tol: float = 0.1, safe_ws_fn=None,
) -> tuple[dict[str, Any], float, int]:
    """Exhaustive strongest Native Triton TMA baseline across (tile x stages=2..4 x warps=4/8 x WS=F/T)."""
    t0 = time.perf_counter()
    best_ms = 1e9
    best_pack: dict[str, Any] | None = None
    tested = 0
    seen_td: set[tuple[tuple[str, int], ...]] = set()
    for td in tile_cfgs:
        td_clean = {k: v for k, v in td.items() if k != "num_warps"}
        td_key = tuple(sorted(td_clean.items()))
        if td_key in seen_td:
            continue
        seen_td.add(td_key)
        t_args = args_fn(td_clean)
        g_t = grid_fn(td_clean)
        ws_opts = (False, True) if (safe_ws_fn is None or safe_ws_fn(td_clean)) else (False,)
        for ws in ws_opts:
            ce = {**base_ce, **td_clean, "WS": ws}
            for nw in (4, 8):
                for ns in (2, 3, 4):
                    jp = JointPlan(
                        td_clean, LayoutPlan(tag="native_equivalent", native_equivalent=True),
                        PipelinePlan(num_stages=ns, num_warps=nw, warp_specialize=False),
                    )
                    try:
                        art = lower_and_compile(jit_fn, jp, sample_args=t_args, constexprs=ce, grid=g_t)
                        fn = art.prepare_launch(*t_args, grid=g_t)
                        fn()
                        torch.cuda.synchronize()
                        err = float(verify_fn())
                        if not math.isfinite(err) or err > max_err_tol:
                            continue
                        tested += 1
                        ms = _bench_ms(fn, warmup=10, rep=40)
                        if ms < best_ms:
                            best_ms = ms
                            t_tag = f"{td_clean.get('BM', base_ce.get('BM'))}x{td_clean.get('BN', base_ce.get('BN', base_ce.get('D')))}x{td_clean.get('BK', base_ce.get('BK'))}"
                            best_pack = _pack_triton_rec(
                                ms, 0.0, err, flops, art,
                                tile=td_clean, num_stages=ns, num_warps=nw, warp_specialize=ws,
                                prep_mode="native_triton", early_release=False,
                                layout_tag="native_equivalent", rewrites=[], has_prepack=False,
                                cfg=f"{t_tag} s={ns} w={nw} ws={int(ws)}",
                            )
                    except Exception:
                        continue
    return best_pack, round(time.perf_counter() - t0, 2), tested


def _eval_triton_workload(
    short_id: str,
    name: str,
    flops: float,
    jit_fn: Any,
    args_fn: Callable[[dict[str, int]], tuple[Any, ...]],
    tile_cfgs: list[dict[str, int]],
    grid_fn: Callable[[dict[str, int]], tuple[int, ...]],
    base_ce: dict[str, Any],
    *,
    static_weights: tuple[str, ...] = (),
    verify_fn: Callable[[], float],
    max_err_tol: float = 0.1,
    safe_ws_fn: Callable[[dict[str, int]], bool] | None = None,
    max_stages: int = 4,
    joint_budget: int = 24,
) -> dict[str, Any]:
    print("\n" + "=" * 114)
    print(f"[Triton/Gluon] {name}")
    print("=" * 114)

    # [1] Strongest Native Triton Baseline (full TMA sweep)
    nat_pack, nat_sweep_s, nat_tested = _sweep_native_triton_best(
        jit_fn, args_fn, tile_cfgs, grid_fn, base_ce, flops,
        verify_fn=verify_fn, max_err_tol=max_err_tol, safe_ws_fn=safe_ws_fn,
    )

    # Build LayPipe graph_by_tile & All-TMA Pareto LayoutPlans
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    args_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, ...]] = {}
    for td in tile_cfgs:
        tkey = tuple(sorted(td.items()))
        ce_t = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
        t_args = args_fn(td)
        explicit_nw = int(td["num_warps"]) if "num_warps" in td else None
        g = extract_graph(
            jit_fn, t_args, ce_t, static_weights=static_weights, arch=H100_SPEC,
            grid=grid_fn(td), num_warps=(explicit_nw or 4),
        )
        if explicit_nw is None:
            max_mn = max(
                ((int(n.shape[0]), int(n.shape[1])) for n in g.nodes.values() if n.kind in ("wgmma", "mma") and len(n.shape) == 2),
                default=(64, 64),
                key=lambda s: s[0] * s[1],
            )
            if max_mn[0] >= 128 and max_mn[1] >= 128:
                g.attrs["num_warps"] = 8
        _, lplans = solve_graph_layouts(g, H100_SPEC)
        g2s_plans = [
            lp for lp in lplans
            if all(
                (c.scope == "shared" or not g.nodes[g.edges[eid].src_op].attrs.get("is_descriptor"))
                for eid, c in lp.contracts.items()
                if g.nodes[g.edges[eid].src_op].kind == "load"
            )
        ]
        graph_by_tile[tkey] = (g, g2s_plans if g2s_plans else lplans)
        args_by_tile[tkey] = t_args

    # Caching timed evaluator for Gluon pool
    wcache = StaticWeightCache()
    compile_cache: dict[tuple, tuple[Any, PtxasLedger, str, float]] = {}
    compile_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool, float]] = {}

    def _jp_key(jp: JointPlan) -> tuple:
        return (
            tuple(sorted(jp.tile.items())),
            jp.layout.native_equivalent,
            jp.layout.tag,
            jp.pipeline.num_stages,
            jp.pipeline.num_warps,
            jp.pipeline.warp_specialize,
            jp.pipeline.prep_mode,
            tuple(sorted(jp.pipeline.versions.items())),
        )

    def _compile_timed(jp: JointPlan) -> tuple[Any, PtxasLedger, str, float]:
        ck = _jp_key(jp)
        if ck in compile_fail:
            raise RuntimeError("cached fail")
        if ck not in compile_cache:
            t0 = time.perf_counter()
            tkey = tuple(sorted(jp.tile.items()))
            g_cur = graph_by_tile[tkey][0]
            t_args = args_by_tile[tkey]
            ce_t = {**base_ce, **{k: v for k, v in jp.tile.items() if k != "num_warps"}}
            try:
                art = lower_and_compile(
                    jit_fn, jp, graph=g_cur, sample_args=t_args, constexprs=ce_t,
                    grid=grid_fn(jp.tile), static_weights=static_weights, arch=H100_SPEC, weight_cache=wcache,
                )
            except Exception:
                compile_fail.add(ck)
                raise
            compile_cache[ck] = (art, art.ledger, art.ir_sha256, time.perf_counter() - t0)
        return compile_cache[ck]

    def _bench_timed(art: Any, jp: JointPlan) -> tuple[float, float, float, bool, float]:
        sha = art.ir_sha256
        if sha not in bench_cache:
            t0 = time.perf_counter()
            tkey = tuple(sorted(jp.tile.items()))
            t_args = args_by_tile[tkey]
            g_t = grid_fn(jp.tile)
            arg_names = list(getattr(jit_fn, "arg_names", ()))
            bound = {arg_names[i]: t_args[i] for i in range(min(len(arg_names), len(t_args)))}
            prepacked: dict[str, Any] = {}
            t_prep = 0.0
            if art.repack_fns:
                raw_map = {pn: (bound[pn].base if hasattr(bound[pn], "base") else bound[pn]) for pn in art.repack_fns}
                for pn, rfn in art.repack_fns.items():
                    prepacked[pn] = rfn(raw_map[pn])
                t_prep = _bench_ms(lambda: [rfn(raw_map[pn]) for pn, rfn in art.repack_fns.items()], warmup=1, rep=5)
            fn = art.prepare_launch(*t_args, grid=g_t, prepacked=prepacked)
            fn()
            torch.cuda.synchronize()
            err = float(verify_fn())
            if not math.isfinite(err) or err > max_err_tol:
                bench_cache[sha] = (1e9, t_prep, err, False, time.perf_counter() - t0)
            else:
                tc = _bench_ms(fn, warmup=10, rep=40)
                bench_cache[sha] = (tc, t_prep, err, True, time.perf_counter() - t0)
        return bench_cache[sha]

    # Run real LayPipe-Triton Joint Tuning (`ptxas_guided_tune`)
    t_lp0 = time.perf_counter()
    joint_res = ptxas_guided_tune(
        graph_by_tile,
        lambda jp: _compile_timed(jp)[:3],
        lambda art, jp: _bench_timed(art, jp)[:4],
        H100_SPEC,
        budget=joint_budget,
        max_stages=max_stages,
        per_bucket=3,
        include_native=False,
        include_ws_profiles=False,
    )
    t_lp_wall = time.perf_counter() - t_lp0

    # Also build full legal Gluon pool for exact Ablation (LayOnly+SymPipe, Layout-First Greedy) & Exp 3 Oracle/Convergence
    naive_cartesian = sum(len(lps) * max_stages * 2 * 3 * 2 for _, lps in graph_by_tile.values())
    pool = build_conditional_joint_pool(
        graph_by_tile, H100_SPEC, max_stages=max_stages, include_native=False, include_ws_profiles=False
    )

    oracle_recs: list[TuneRecord] = []
    seen_sha: set[str] = set()
    oracle_compile_s = 0.0
    oracle_bench_s = 0.0
    oracle_compiles = 0
    for jp in pool:
        try:
            art, led, sha, dt_c = _compile_timed(jp)
            oracle_compiles += 1
            oracle_compile_s += dt_c
        except Exception:
            continue
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        tc, tp, err, ok, dt_b = _bench_timed(art, jp)
        oracle_bench_s += dt_b
        if ok:
            oracle_recs.append(TuneRecord(jp, led, sha, tc, tp, err, art))

    # [2] LayPipe Layout-Only + Symmetric Static Pipeline (1G s=2..4, NO WS / NO Asym / NO Producer Offload)
    sym_1g_recs = [r for r in oracle_recs if not r.plan.pipeline.warp_specialize]
    layonly_sym_best = min(sym_1g_recs, key=lambda r: r.t_call_ms) if sym_1g_recs else joint_res.best

    # [3] Layout-First Greedy (pick best (tile, layout) at default 1G s=2 -> then tune pipeline ONLY on that (tile, layout)!)
    s2_1g_recs = [r for r in oracle_recs if (not r.plan.pipeline.warp_specialize) and r.plan.pipeline.num_stages == 2]
    if s2_1g_recs:
        greedy_seed = min(s2_1g_recs, key=lambda r: r.t_call_ms)
        seed_tkey = tuple(sorted(greedy_seed.plan.tile.items()))
        seed_ltag = greedy_seed.plan.layout.tag
        greedy_cands = [
            r for r in oracle_recs
            if tuple(sorted(r.plan.tile.items())) == seed_tkey and r.plan.layout.tag == seed_ltag
        ]
        layout_first_best = min(greedy_cands, key=lambda r: r.t_call_ms) if greedy_cands else greedy_seed
    else:
        layout_first_best = layonly_sym_best

    joint_best = joint_res.best
    oracle_best = min(oracle_recs, key=lambda r: r.t_call_ms) if oracle_recs else joint_best
    oracle_ms = oracle_best.t_call_ms if oracle_best is not None else joint_best.t_call_ms

    # Simulate convergence curves (B = 1, 2, 4, 6, 8, 12, 16) on Gluon pool
    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    global_scored = sorted(pool, key=lambda jp: loop_weighted_score(norm_graphs[tuple(sorted(jp.tile.items()))], jp, H100_SPEC))
    strat_order = stratified_shortlist(graph_by_tile, pool, H100_SPEC, per_bucket=3, max_total=len(pool))

    def _sim_triton(order: list[JointPlan], budget: int, use_ptxas: bool) -> dict[str, Any]:
        seen: set[str] = set()
        killed: dict[tuple, int] = {}
        meas: list[TuneRecord] = []
        pruned, deduped, comp = 0, 0, 0
        t_c, t_b = 0.0, 0.0
        for jp in order:
            if len(meas) >= budget:
                break
            fam = (
                tuple(sorted(jp.tile.items())),
                layout_family_tag(jp.layout),
                jp.pipeline.num_warps,
                jp.pipeline.warp_specialize,
                jp.pipeline.prep_mode,
            )
            if use_ptxas and jp.pipeline.num_stages >= killed.get(fam, 10**9):
                pruned += 1
                continue
            try:
                art, led, sha, dt_c = _compile_timed(jp)
                comp += 1
                t_c += dt_c
            except Exception:
                continue
            if sha in seen:
                deduped += 1
                continue
            seen.add(sha)
            is_spill = led.spill_bytes > H100_SPEC.max_tolerable_spill_bytes
            is_oom = led.smem_bytes > H100_SPEC.smem_cap_bytes
            if use_ptxas and (is_oom or is_spill):
                killed[fam] = min(killed.get(fam, 10**9), jp.pipeline.num_stages)
                pruned += 1
                continue
            tc, tp, err, ok, dt_b = _bench_timed(art, jp)
            t_b += dt_b
            if ok:
                meas.append(TuneRecord(jp, led, sha, tc, tp, err, art))
        best_ms = min((r.t_call_ms for r in meas), default=float("inf"))
        return {"best_ms": best_ms, "compiled": comp, "measured": len(meas), "pruned": pruned, "deduped": deduped, "total_s": t_c + t_b, "compile_s": t_c, "bench_s": t_b}

    budgets = (1, 2, 4, 6, 8, 12, 16)
    conv: dict[str, dict[str, Any]] = {}
    funnel_b16: dict[str, Any] = {}
    for b in budgets:
        rvals = []
        for seed in range(10):
            shuf = list(pool)
            random.Random(seed).shuffle(shuf)
            rvals.append(_sim_triton(shuf, b, False)["best_ms"])
        rm = sum(rvals) / len(rvals)
        rstd = math.sqrt(sum((v - rm) ** 2 for v in rvals) / len(rvals))
        sg = _sim_triton(global_scored, b, False)
        sn = _sim_triton(strat_order, b, False)
        sf = _sim_triton(strat_order, b, True)
        conv[str(b)] = {
            "random_ms": round(rm, 5),
            "random_std_ms": round(rstd, 5),
            "global_topk_ms": round(sg["best_ms"], 5),
            "strat_no_ptxas_ms": round(sn["best_ms"], 5),
            "laypipe_full_ms": round(sf["best_ms"], 5),
            "regret_pct": round((sf["best_ms"] - oracle_ms) / max(1e-9, oracle_ms) * 100.0, 3),
            "compiled_full": sf["compiled"],
            "pruned_ptxas": sf["pruned"],
            "laypipe_time_s": round(sf["total_s"], 2),
        }
        if b == budgets[-1]:
            oracle_total_s = oracle_compile_s + oracle_bench_s
            funnel_b16 = {
                "naive_cartesian": naive_cartesian,
                "after_4_hard_gates": len(pool),
                "unique_ir_oracle": len(seen_sha),
                "compiled_full": sf["compiled"],
                "pruned_by_ptxas": sf["pruned"],
                "deduped_ir": sf["deduped"],
                "gpu_measured": sf["measured"],
                "native_sweep_time_s": nat_sweep_s,
                "native_tested": nat_tested,
                "oracle_time_s": round(oracle_total_s, 2),
                "laypipe_time_s": round(sf["total_s"], 2),
                "laypipe_live_wall_s": round(t_lp_wall, 2),
                "speedup_vs_oracle_time": round(oracle_total_s / max(1e-6, sf["total_s"]), 2),
            }

    def _rec_to_pack(rec: TuneRecord) -> dict[str, Any]:
        p = rec.plan.pipeline
        td = rec.plan.tile
        t_tag = f"{td.get('BM', base_ce.get('BM'))}x{td.get('BN', base_ce.get('BN', base_ce.get('D')))}x{td.get('BK', base_ce.get('BK'))}"
        return _pack_triton_rec(
            rec.t_call_ms, rec.t_prep_ms, rec.max_err, flops, rec.artifact,
            tile=td, num_stages=p.num_stages, num_warps=p.num_warps,
            warp_specialize=p.warp_specialize, prep_mode=p.prep_mode,
            early_release=any(bool(se.get("early_release")) for se in p.sync_edges),
            layout_tag=rec.plan.layout.tag,
            rewrites=[rw.get("kind", "") for rw in rec.plan.layout.rewrites],
            has_prepack=bool(rec.plan.layout.repacks),
            cfg=f"{t_tag} s={p.num_stages} w={p.num_warps} ws={int(p.warp_specialize)} {p.prep_mode}",
        )

    lp_sym_pack = _rec_to_pack(layonly_sym_best)
    lp_lf_pack = _rec_to_pack(layout_first_best)
    lp_joint_pack = _rec_to_pack(joint_best)

    pw_r = build_piecewise_r_schedule(oracle_recs)
    r_break = 0.0
    if lp_joint_pack["t_prep_ms"] > 0 and nat_pack["ms"] > lp_joint_pack["ms"]:
        r_break = lp_joint_pack["t_prep_ms"] / (nat_pack["ms"] - lp_joint_pack["ms"])

    print(
        f"  [1] Native Triton Best   : {nat_pack['ms']:7.4f}ms ({nat_pack['tflops']:6.1f} TF) | "
        f"r={nat_pack['regs']:3d} sp={nat_pack['spill_bytes']:4d}B sm={nat_pack['smem_bytes']//1024:3d}K "
        f"shfl={nat_pack['shfl']:2d} prmt={nat_pack['prmt']:2d} lds128={nat_pack['lds128']:2d} lds16={nat_pack['lds_scalar']:2d} | {nat_pack['cfg']}"
    )
    print(
        f"  [2] Layout-First Greedy  : {lp_lf_pack['ms']:7.4f}ms ({lp_lf_pack['tflops']:6.1f} TF) | "
        f"r={lp_lf_pack['regs']:3d} sm={lp_lf_pack['smem_bytes']//1024:3d}K | {lp_lf_pack['cfg']}"
    )
    print(
        f"  [3] LayOnly + Sym-Pipe   : {lp_sym_pack['ms']:7.4f}ms ({lp_sym_pack['tflops']:6.1f} TF) | "
        f"r={lp_sym_pack['regs']:3d} sm={lp_sym_pack['smem_bytes']//1024:3d}K | {lp_sym_pack['cfg']}"
    )
    print(
        f"  [4] LayPipe-Triton Joint : {lp_joint_pack['ms']:7.4f}ms ({lp_joint_pack['tflops']:6.1f} TF) | "
        f"r={lp_joint_pack['regs']:3d} sp={lp_joint_pack['spill_bytes']:4d}B sm={lp_joint_pack['smem_bytes']//1024:3d}K "
        f"shfl={lp_joint_pack['shfl']:2d} prmt={lp_joint_pack['prmt']:2d} lds128={lp_joint_pack['lds128']:2d} lds16={lp_joint_pack['lds_scalar']:2d} | {lp_joint_pack['cfg']}"
    )
    print(
        f"  >>> Speedup: vs Native={nat_pack['ms']/lp_joint_pack['ms']:.3f}x | "
        f"LayGain={nat_pack['ms']/lp_sym_pack['ms']:.3f}x | PipeGain={lp_sym_pack['ms']/lp_joint_pack['ms']:.3f}x | "
        f"vs Lay1stGreedy={lp_lf_pack['ms']/lp_joint_pack['ms']:.3f}x | R_break={r_break:.1f}"
    )

    return {
        "id": short_id,
        "name": name,
        "flops": flops,
        "native_triton": nat_pack,
        "layout_first_greedy": lp_lf_pack,
        "layout_only_sym_pipe": lp_sym_pack,
        "laypipe_joint": lp_joint_pack,
        "speedup_vs_native": round(nat_pack["ms"] / lp_joint_pack["ms"], 4),
        "layout_gain": round(nat_pack["ms"] / lp_sym_pack["ms"], 4),
        "pipeline_gain": round(lp_sym_pack["ms"] / lp_joint_pack["ms"], 4),
        "speedup_vs_layout_first": round(lp_lf_pack["ms"] / lp_joint_pack["ms"], 4),
        "r_break": round(r_break, 2),
        "funnel": funnel_b16,
        "oracle_ms": round(oracle_ms, 5),
        "convergence": conv,
        "piecewise_r": [
            {
                "r_lo": round(float(r_lo), 2),
                "r_hi": ("inf" if math.isinf(r_hi) else round(float(r_hi), 2)),
                "t_call_ms": round(float(w.t_call_ms), 5),
                "t_prep_ms": round(float(w.t_prep_ms), 5),
                "tag": w.plan.tag,
                "layout_tag": w.plan.layout.tag,
            }
            for r_lo, r_hi, w in pw_r
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-Grade H100 Triton/Gluon Evaluation Suite")
    all_w = [
        "marlin", "llama3_ffn", "w8a16_swiglu", "gated_gemm",
        "fp8_vtrans", "fp8_dual_out", "two_gemm",
        "fp8_fa_vt", "fp8_fa_v_sd", "deepseek_mla",
    ]
    parser.add_argument("--workloads", nargs="+", default=all_w, choices=all_w)
    parser.add_argument("--save-json", type=str, default="results/H100/h100_triton_eval.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    print(f"H100 Triton/Gluon Paper Eval | GPU: {torch.cuda.get_device_name(0)} | Triton {triton.__version__}")

    results: list[dict[str, Any]] = []
    wanted = set(args.workloads)
    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)

    def _record(item: dict[str, Any]) -> None:
        results.append(item)
        with open(args.save_json, "w", encoding="utf-8") as fp:
            json.dump(
                {"gpu": torch.cuda.get_device_name(0), "triton_version": triton.__version__, "backend": "triton_gluon", "workloads": results},
                fp, indent=2,
            )

    M, N, K = 1024, 4096, 4096
    M2, N2, K2 = 2048, 4096, 4096
    tcfgs_64 = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
    tcfgs_fp8 = [{"BM": bm, "BN": bn, "BK": bk} for bm in (64, 128) for bn in (64, 128) for bk in (64, 128)]

    if "marlin" in wanted:
        x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
        wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sc = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        c = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (x.float() @ (wq.float() * sc.float()[None, :])).half()
        afn = lambda td: (
            TensorDescriptor.from_tensor(x, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wq, [td.get("BK", 64), td["BN"]]),
            sc,
            TensorDescriptor.from_tensor(c, [td["BM"], td["BN"]]),
            K,
        )
        _record(_eval_triton_workload(
            "marlin", "Marlin W8A16 (1024x4096x4096)", 2.0 * M * N * K,
            marlin_w8a16_kernel, afn, tcfgs_64, lambda td: (M // td["BM"], N // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=("wq_desc",),
            verify_fn=lambda: (c - ref).abs().max().item(),
        ))

    if "llama3_ffn" in wanted:
        M6, N6, K6 = 256, 14336, 4096
        x6 = torch.randn((M6, K6), dtype=torch.float16, device="cuda") * 0.1
        wq6 = (torch.randn((K6, N6), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sc6 = torch.rand((N6,), dtype=torch.float16, device="cuda") + 0.5
        c6 = torch.empty((M6, N6), dtype=torch.float16, device="cuda")
        ref6 = (x6.float() @ (wq6.float() * sc6.float()[None, :])).half()
        afn6 = lambda td: (
            TensorDescriptor.from_tensor(x6, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wq6, [td.get("BK", 64), td["BN"]]),
            sc6,
            TensorDescriptor.from_tensor(c6, [td["BM"], td["BN"]]),
            K6,
        )
        _record(_eval_triton_workload(
            "llama3_ffn", "Llama3-70B FFN (256x14336x4096)", 2.0 * M6 * N6 * K6,
            marlin_w8a16_kernel, afn6, tcfgs_64, lambda td: (M6 // td["BM"], N6 // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=("wq_desc",),
            verify_fn=lambda: (c6[:64, :64] - ref6[:64, :64]).abs().max().item(),
        ))

    if "w8a16_swiglu" in wanted:
        x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
        wg = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        wu = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sg = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        su = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        ys = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ag_r = x.float() @ (wg.float() * sg.float()[:, None]).T
        au_r = x.float() @ (wu.float() * su.float()[:, None]).T
        refs = (ag_r * torch.sigmoid(ag_r) * au_r).half()
        afn3 = lambda td: (
            TensorDescriptor.from_tensor(x, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wg, [td["BN"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wu, [td["BN"], td.get("BK", 64)]),
            sg, su,
            TensorDescriptor.from_tensor(ys, [td["BM"], td["BN"]]),
            K,
        )
        _record(_eval_triton_workload(
            "w8a16_swiglu", "W8A16 SwiGLU (1024x4096x4096)", 4.0 * M * N * K,
            w8a16_swiglu_kernel, afn3, tcfgs_64, lambda td: (M // td["BM"], N // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=("wg_desc", "wu_desc"),
            verify_fn=lambda: (ys[:64, :64] - refs[:64, :64]).abs().max().item(),
        ))

    if "gated_gemm" in wanted:
        xg = torch.randn((M2, K2), dtype=torch.float16, device="cuda") * 0.1
        gt = torch.randn((K2, M2), dtype=torch.float16, device="cuda") * 0.2
        wnk = torch.randn((N2, K2), dtype=torch.float16, device="cuda") * 0.2
        yg = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        refg = ((xg[:64].float() * gt[:, :64].float().T) @ wnk[:64].float().T).half()
        afn4 = lambda td: (
            TensorDescriptor.from_tensor(xg, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(gt, [td.get("BK", 64), td["BM"]]),
            TensorDescriptor.from_tensor(wnk, [td["BN"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(yg, [td["BM"], td["BN"]]),
            K2,
        )
        _record(_eval_triton_workload(
            "gated_gemm", "Gated GEMM (2048x4096x4096)", 2.0 * M2 * N2 * K2,
            gated_gemm_kernel, afn4, tcfgs_64, lambda td: (M2 // td["BM"], N2 // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=("g_desc", "w_desc"),
            verify_fn=lambda: (yg[:64, :64] - refg).abs().max().item(),
        ))

    if "fp8_vtrans" in wanted:
        a8 = (torch.randn((M2, K2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        v8 = (torch.randn((K2, N2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        c2 = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        ref2 = (a8.float() @ v8.float()).half()
        afn2 = lambda td: (
            TensorDescriptor.from_tensor(a8, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(v8, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(c2, [td["BM"], td["BN"]]),
            K2,
        )
        _record(_eval_triton_workload(
            "fp8_vtrans", "FP8 VTrans R=1 (2048x4096x4096)", 2.0 * M2 * N2 * K2,
            fp8_vtrans_kernel, afn2, tcfgs_fp8, lambda td: (M2 // td["BM"], N2 // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=(),
            verify_fn=lambda: (c2[:64, :64] - ref2[:64, :64]).abs().max().item(),
            safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
        ))

    if "fp8_dual_out" in wanted:
        a8 = (torch.randn((M2, K2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        v8 = (torch.randn((K2, N2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        v8b = (torch.randn((K2, N2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        c2 = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        c2b = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        ref2 = (a8[:64].float() @ v8[:, :64].float()).half()
        ref2b = (a8[:64].float() @ v8b[:, :64].float()).half()
        afn5 = lambda td: (
            TensorDescriptor.from_tensor(a8, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(v8, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(v8b, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(c2, [td["BM"], td["BN"]]),
            TensorDescriptor.from_tensor(c2b, [td["BM"], td["BN"]]),
            K2,
        )
        _record(_eval_triton_workload(
            "fp8_dual_out", "FP8 Dual-Out R=1 (2048x4096x4096)", 4.0 * M2 * N2 * K2,
            fp8_dual_out_kernel, afn5, tcfgs_fp8, lambda td: (M2 // td["BM"], N2 // td["BN"]),
            {"BM": 64, "BN": 64, "BK": 64}, static_weights=(),
            verify_fn=lambda: max((c2[:64, :64] - ref2).abs().max().item(), (c2b[:64, :64] - ref2b).abs().max().item()),
            safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
        ))

    if "two_gemm" in wanted:
        B_2g, STEPS_2g, BM_2g, BN_2g, BK_2g = 256, 32, 64, 128, 64
        A_2g = torch.randn((STEPS_2g * BM_2g, BK_2g), dtype=torch.float16, device="cuda") * 0.1
        B_2g_t = torch.randn((STEPS_2g * BK_2g, BN_2g), dtype=torch.float16, device="cuda") * 0.1
        D_2g = torch.randn((STEPS_2g * BM_2g, BN_2g), dtype=torch.float16, device="cuda") * 0.1
        Y_2g = torch.empty((B_2g * BN_2g, BN_2g), dtype=torch.float16, device="cuda")
        ref_2g = sum(
            torch.relu(A_2g[t * BM_2g:(t + 1) * BM_2g].float() @ B_2g_t[t * BK_2g:(t + 1) * BK_2g].float()).T @ D_2g[t * BM_2g:(t + 1) * BM_2g].float()
            for t in range(STEPS_2g)
        ).half()
        ce_2g = {"BM": BM_2g, "BN": BN_2g, "BK": BK_2g}
        args_2g = (
            TensorDescriptor.from_tensor(A_2g, [BM_2g, BK_2g]),
            TensorDescriptor.from_tensor(B_2g_t, [BK_2g, BN_2g]),
            TensorDescriptor.from_tensor(D_2g, [BM_2g, BN_2g]),
            TensorDescriptor.from_tensor(Y_2g, [BN_2g, BN_2g]),
            STEPS_2g,
        )
        flops_2g = float(B_2g * STEPS_2g * (2 * BM_2g * BN_2g * BK_2g + 2 * BN_2g * BN_2g * BM_2g))
        _record(_eval_triton_workload(
            "two_gemm", "Two-GEMM Chained R=1 (256x32)", flops_2g,
            two_gemm_chained_kernel, lambda _td: args_2g, [{"num_warps": 4}, {"num_warps": 8}],
            lambda _td: (B_2g,), ce_2g, static_weights=(),
            verify_fn=lambda: (Y_2g[:BN_2g] - ref_2g).abs().max().item(),
            max_stages=3, joint_budget=16,
        ))

    if wanted & {"fp8_fa_vt", "fp8_fa_v_sd", "deepseek_mla"}:
        H_a, S_a, D_a, DPE_a = 8192, 4096, 128, 64
        scale_fa = 1.4426950408889634 / math.sqrt(D_a)
        Q_a = (torch.randn((H_a, D_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
        K_a = (torch.randn((S_a, D_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
        V_a = (torch.randn((S_a, D_a), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        VT_a = V_a.T.contiguous()
        O_a = torch.empty((H_a, D_a), dtype=torch.float16, device="cuda")
        ref_fa = (torch.softmax((Q_a[:256].float() @ K_a.float().T) / math.sqrt(D_a), dim=-1) @ V_a.float()).half()
        ce_fa = {"SCALE": scale_fa, "BM": 64, "BK": 64, "D": D_a}
        tcfgs_fa = [{"BM": bm, "BK": bk} for bm in (64, 128) for bk in (64, 128)]
        gfn_fa = lambda td: (H_a // td.get("BM", 64),)

        if "fp8_fa_vt" in wanted:
            afn_vt = lambda td: (
                TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
                TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
                TensorDescriptor.from_tensor(VT_a, [D_a, td.get("BK", 64)]),
                TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
                S_a,
            )
            _record(_eval_triton_workload(
                "fp8_fa_vt", "FP8 FA VT:(D,S) (8192x4096x128)", float(4 * H_a * S_a * D_a),
                fa_fp8_vt_kernel, afn_vt, tcfgs_fa, gfn_fa, ce_fa, static_weights=("vt_desc",),
                verify_fn=lambda: (O_a[:256] - ref_fa).abs().max().item(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
            ))

        if "fp8_fa_v_sd" in wanted:
            afn_sd = lambda td: (
                TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
                TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
                TensorDescriptor.from_tensor(V_a, [td.get("BK", 64), D_a]),
                TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
                S_a,
            )
            _record(_eval_triton_workload(
                "fp8_fa_v_sd", "FP8 FA V:(S,D) (8192x4096x128)", float(4 * H_a * S_a * D_a),
                fa_fp8_v_sd_kernel, afn_sd, tcfgs_fa, gfn_fa, ce_fa, static_weights=("v_desc",),
                verify_fn=lambda: (O_a[:256] - ref_fa).abs().max().item(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
            ))

        if "deepseek_mla" in wanted:
            scale_mla = 1.4426950408889634 / math.sqrt(D_a + DPE_a)
            QP_a = (torch.randn((H_a, DPE_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
            KP_a = (torch.randn((S_a, DPE_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
            ref_mla = (torch.softmax((Q_a[:256].float() @ K_a.float().T + QP_a[:256].float() @ KP_a.float().T) / math.sqrt(D_a + DPE_a), dim=-1) @ V_a.float()).half()
            ce_mla = {"SCALE": scale_mla, "BM": 64, "BK": 64, "D": D_a, "DPE": DPE_a}
            afn_mla = lambda td: (
                TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
                TensorDescriptor.from_tensor(QP_a, [td.get("BM", 64), DPE_a]),
                TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
                TensorDescriptor.from_tensor(KP_a, [td.get("BK", 64), DPE_a]),
                TensorDescriptor.from_tensor(VT_a, [D_a, td.get("BK", 64)]),
                TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
                S_a,
            )
            _record(_eval_triton_workload(
                "deepseek_mla", "DeepSeek-V3 FP8 MLA (D=128, Dpe=64)", float(2 * H_a * S_a * (2 * D_a + DPE_a)),
                mla_fp8_kernel, afn_mla, tcfgs_fa, gfn_fa, ce_mla, static_weights=("vt_desc",),
                verify_fn=lambda: (O_a[:256] - ref_mla).abs().max().item(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
            ))

    # Print final summary table
    print("\n" + "#" * 124)
    print(f"{'Workload':<36} | {'Native':>8} | {'Lay1stGr':>8} | {'Lay+SymP':>8} | {'LP Joint':>8} | {'vsNat':>6} | {'LayGn':>6} | {'PipGn':>6} | {'Regret':>6}")
    print("-" * 124)
    g_nat, g_lay, g_pip, g_lf = 1.0, 1.0, 1.0, 1.0
    for r in results:
        n = r["native_triton"]["ms"]
        lf = r["layout_first_greedy"]["ms"]
        ls = r["layout_only_sym_pipe"]["ms"]
        j = r["laypipe_joint"]["ms"]
        reg = r["convergence"]["16"]["regret_pct"]
        g_nat *= n / j
        g_lay *= n / ls
        g_pip *= ls / j
        g_lf *= lf / j
        print(
            f"{r['name'][:36]:<36} | {n:7.4f} | {lf:7.4f} | {ls:7.4f} | {j:7.4f} | "
            f"{n/j:5.2f}x | {n/ls:5.2f}x | {ls/j:5.2f}x | {reg:5.2f}%"
        )
    k = len(results)
    print("-" * 124)
    print(
        f"GEOMEAN ({k} workloads): vs Native={g_nat**(1/k):.3f}x | LayoutGain={g_lay**(1/k):.3f}x | "
        f"PipeGain={g_pip**(1/k):.3f}x | vs Lay1stGreedy={g_lf**(1/k):.3f}x"
    )

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "triton_version": triton.__version__,
        "backend": "triton_gluon",
        "workloads": results,
    }
    with open(args.save_json, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"Saved Triton/Gluon evaluation JSON -> {args.save_json}")


if __name__ == "__main__":
    main()
