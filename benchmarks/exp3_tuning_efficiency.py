"""Experiment 3: Tuning Effectiveness, Wall-Clock Efficiency, Search-Space Funnel, and Reuse-R Schedule
on A100-SXM4-80GB across BOTH TileLang and Triton/Gluon backends.

Evaluates 4 multi-tile workloads per backend (8 total):
  TileLang: Marlin W8A16 INT8, Marlin W4A16 UINT4, W8A16 SwiGLU INT8, Gated GEMM FP16
  Triton  : Marlin W8A16 INT8, Llama3-70B FFN INT8, W8A16 SwiGLU INT8, Gated GEMM FP16

For each workload, measures REAL per-candidate cold `compile_s`, `ptxas` ledger, IR SHA-256,
GPU `bench_s`, steady-state `t_call_ms`, and GPU repack `t_prep_ms` over the entire legal
conditional joint pool, then evaluates deterministically (zero timing-noise drift across arms):
  1. Exhaustive Grid Search (Oracle)
  2. Random Search (30 seeds: mean, median, p90 latency + mean wall-clock seconds)
  3. Global-Score Top-K (no stratification, no ptxas-pruning)
  4. Stratified w/o ptxas-Pruning & IR-Dedup
  5. LayPipe Full (Stratified + ptxas-First Monotonic Spill/OOM Pruning + SHA-256 IR-Dedup)
Plus:
  - Exact 4-Stage Search-Space Funnel (Naive Cartesian -> 4 Hard Gates -> Unique IR / ptxas Pruned -> Measured)
  - Exact Reuse-R Piecewise Lower Envelope `J(R) = t_call + t_prep / R` with measured `t_prep_ms` & crossover `R*`.
"""

import argparse
import json
import math
import os
import random
import time
from typing import Any, Callable

import torch

from laypipe import (
    A100_SPEC,
    JointPlan,
    LayoutPlan,
    TuneRecord,
    build_conditional_joint_pool,
    build_piecewise_r_schedule,
    layout_family_tag,
    loop_weighted_score,
    solve_graph_layouts,
    stratified_shortlist,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.backends.tilelang.driver import _substitute_tilelang_repacks
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
)
from laypipe.backends.triton import driver as tr_driver
from laypipe.runtime.repack import _pack_subbyte_last_dim

from benchmarks.exp1_e2e_strongest_baselines import (
    _tl_gated_pf,
    _tl_marlin_pf,
    _tl_swiglu_pf,
    bench_ms,
)
from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
)


def _is_all_g2s_tl(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        if c.loop_depth > 0 and c.scope == "reg":
            e = g.edges.get(eid)
            if e is not None and g.nodes[e.src_op].kind == "load":
                return False
            if "g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action:
                return False
    return True


def _is_all_g2s_tr(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        src_n = g.nodes[g.edges[eid].src_op]
        if src_n.kind == "load" and src_n.loop_id is not None and len(src_n.shape) == 2 and c.scope == "reg":
            return False
    return True


def _run_tuner_study(
    backend: str,
    name: str,
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]],
    raw_layout_counts: dict[tuple[tuple[str, int], ...], int],
    compile_and_bench_fn: Callable[[JointPlan, set[str]], dict[str, Any]],
    *,
    max_stages: int = 4,
    budgets: tuple[int, ...] = (2, 4, 6, 8, 12, 16, 20, 24),
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"[Exp3 Tuning Efficiency | {backend}] {name}")
    print("=" * 116)

    # Naive Cartesian product before LayPipe's 4 physical hard gates:
    # sum_tiles (all_raw_layouts * stages(1..max) * warp_choices(2) * prep_modes(3) * ws_flag(2))
    # On A100 (no WS), still compare against naive full Cartesian (tiles x layouts x stages x 2 warps x 3 prep = 6x per stage, or 12x with ws/asym)
    naive_cartesian_full = sum(cnt * max_stages * 2 * 3 * 2 for cnt in raw_layout_counts.values())
    naive_cartesian_a100 = sum(cnt * max_stages * 2 for cnt in raw_layout_counts.values())

    pool = build_conditional_joint_pool(
        graph_by_tile, A100_SPEC, max_stages=max_stages, include_native=True, include_ws_profiles=False,
    )
    print(f"  Pool size: naive_full={naive_cartesian_full}, naive_a100={naive_cartesian_a100}, after_4_hard_gates={len(pool)}")

    # Evaluate every candidate in `pool` ONCE to record real compile_s, bench_s, ledger, sha256, t_call_ms, t_prep_ms
    # (Re-using bench_ms per unique SHA-256 only for oracle records, while keeping exact compile_s & bench_s per candidate!)
    cand_data: list[dict[str, Any]] = []
    seen_sha_oracle: set[str] = set()
    sha_bench_cache: dict[str, tuple[float, float, float, bool, float]] = {}

    for idx, jp in enumerate(pool):
        info = compile_and_bench_fn(jp, seen_sha_oracle)
        sha = info.get("sha", "")
        if info["compiled_ok"]:
            if sha in sha_bench_cache:
                tc, tp, err, ok, bs = sha_bench_cache[sha]
                info["t_call_ms"] = tc
                info["t_prep_ms"] = tp
                info["max_err"] = err
                info["valid"] = ok
                info["bench_s_if_run"] = bs
            else:
                sha_bench_cache[sha] = (
                    info["t_call_ms"], info["t_prep_ms"], info["max_err"], info["valid"], info["bench_s_if_run"]
                )
                seen_sha_oracle.add(sha)
        cand_data.append(info)

    # Build index map by id(jp)
    by_id = {id(jp): cand_data[i] for i, jp in enumerate(pool)}

    valid_oracle_recs: list[TuneRecord] = []
    seen_for_rec: set[str] = set()
    for jp, cd in zip(pool, cand_data):
        if cd["compiled_ok"] and cd["valid"] and cd["sha"] not in seen_for_rec:
            seen_for_rec.add(cd["sha"])
            valid_oracle_recs.append(TuneRecord(
                plan=jp,
                ledger=cd["ledger"],
                ir_sha256=cd["sha"],
                t_call_ms=cd["t_call_ms"],
                t_prep_ms=cd["t_prep_ms"],
                max_err=cd["max_err"],
                artifact=None,
            ))

    assert valid_oracle_recs, f"No valid oracle records for {name}"
    oracle_best = min(valid_oracle_recs, key=lambda r: r.t_call_ms)
    oracle_ms = oracle_best.t_call_ms
    native_recs = [r for r in valid_oracle_recs if r.plan.layout.native_equivalent]
    native_best_ms = min((r.t_call_ms for r in native_recs), default=float("inf"))

    # Exhaustive wall-clock time: compiling EVERY candidate in pool + benchmarking every unique IR
    exhaustive_compile_s = sum(cd["compile_s"] for cd in cand_data)
    exhaustive_bench_s = sum(v[4] for v in sha_bench_cache.values())
    exhaustive_total_s = exhaustive_compile_s + exhaustive_bench_s
    # Naive Cartesian wall-clock estimate if no 4 hard gates: avg_compile_s * naive_cartesian_a100
    avg_compile_s = exhaustive_compile_s / max(1, len(pool))
    avg_bench_s = exhaustive_bench_s / max(1, len(sha_bench_cache))

    # Replay simulator with exact real compile_s and bench_s
    def _simulate(
        order: list[JointPlan],
        budget: int,
        *,
        use_ptxas_prune: bool,
        use_ir_dedup: bool,
    ) -> dict[str, Any]:
        seen_shas: set[str] = set()
        killed: dict[tuple[Any, ...], int] = {}
        measured_ms: list[float] = []
        wall_compile_s = 0.0
        wall_bench_s = 0.0
        compiled_cnt = 0
        pruned_precompile = 0
        pruned_ptxas = 0
        dedup_cnt = 0
        for jp in order:
            if len(measured_ms) >= budget:
                break
            cd = by_id[id(jp)]
            fam = (
                tuple(sorted(jp.tile.items())),
                layout_family_tag(jp.layout),
                jp.pipeline.num_warps,
                jp.pipeline.warp_specialize,
                jp.pipeline.prep_mode,
            )
            if use_ptxas_prune and jp.pipeline.num_stages >= killed.get(fam, 10**9):
                pruned_precompile += 1
                continue
            wall_compile_s += cd["compile_s"]
            compiled_cnt += 1
            if not cd["compiled_ok"]:
                continue
            sha = cd["sha"]
            if use_ir_dedup and sha in seen_shas:
                dedup_cnt += 1
                continue
            seen_shas.add(sha)
            led = cd["ledger"]
            is_spill = led.spill_bytes > A100_SPEC.max_tolerable_spill_bytes
            is_smem_oom = led.smem_bytes > A100_SPEC.smem_cap_bytes
            if use_ptxas_prune and (is_smem_oom or ((not jp.layout.native_equivalent) and is_spill)):
                killed[fam] = min(killed.get(fam, 10**9), jp.pipeline.num_stages)
                pruned_ptxas += 1
                continue
            wall_bench_s += cd["bench_s_if_run"]
            if cd["valid"]:
                measured_ms.append(cd["t_call_ms"])
        best_ms = min(measured_ms) if measured_ms else float("inf")
        return {
            "best_ms": best_ms,
            "pct_oracle": (oracle_ms / best_ms * 100.0) if math.isfinite(best_ms) and best_ms > 0 else 0.0,
            "regret_pct": ((best_ms - oracle_ms) / oracle_ms * 100.0) if math.isfinite(best_ms) else 100.0,
            "wall_s": wall_compile_s + wall_bench_s,
            "compile_s": wall_compile_s,
            "bench_s": wall_bench_s,
            "compiled_cnt": compiled_cnt,
            "measured_cnt": len(measured_ms),
            "pruned_precompile": pruned_precompile,
            "pruned_ptxas": pruned_ptxas,
            "dedup_cnt": dedup_cnt,
        }

    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    global_order = sorted(
        pool, key=lambda jp: loop_weighted_score(norm_graphs[tuple(sorted(jp.tile.items()))], jp, A100_SPEC)
    )
    strat_order = stratified_shortlist(graph_by_tile, pool, A100_SPEC, per_bucket=4, max_total=len(pool))

    convergence: dict[str, Any] = {}
    for b in budgets:
        # 30-seed random search over legal pool (no ptxas pruning, no IR dedup)
        rand_ms_list = []
        rand_wall_list = []
        for seed in range(30):
            shuf = list(pool)
            random.Random(seed).shuffle(shuf)
            sr = _simulate(shuf, b, use_ptxas_prune=False, use_ir_dedup=False)
            rand_ms_list.append(sr["best_ms"])
            rand_wall_list.append(sr["wall_s"])
        rand_ms_sorted = sorted(rand_ms_list)
        rand_mean_ms = sum(rand_ms_list) / len(rand_ms_list)
        rand_p90_ms = rand_ms_sorted[int(0.9 * len(rand_ms_sorted))]
        rand_mean_wall = sum(rand_wall_list) / len(rand_wall_list)

        glob_r = _simulate(global_order, b, use_ptxas_prune=False, use_ir_dedup=False)
        noprune_r = _simulate(strat_order, b, use_ptxas_prune=False, use_ir_dedup=False)
        full_r = _simulate(strat_order, b, use_ptxas_prune=True, use_ir_dedup=True)

        convergence[str(b)] = {
            "budget": b,
            "random_mean_ms": rand_mean_ms,
            "random_p90_ms": rand_p90_ms,
            "random_pct_oracle": oracle_ms / rand_mean_ms * 100.0 if math.isfinite(rand_mean_ms) else 0.0,
            "random_wall_s": rand_mean_wall,
            "global_topk": glob_r,
            "strat_no_prune": noprune_r,
            "laypipe_full": full_r,
        }

    # Exact Reuse-R piecewise lower envelope
    sched = build_piecewise_r_schedule(valid_oracle_recs)
    r_segments = []
    for r_lo, r_hi, rec in sched:
        r_segments.append({
            "r_lo": r_lo,
            "r_hi": None if math.isinf(r_hi) else r_hi,
            "t_call_ms": rec.t_call_ms,
            "t_prep_ms": rec.t_prep_ms,
            "tile": dict(rec.plan.tile),
            "stages": rec.plan.pipeline.num_stages,
            "warps": rec.plan.pipeline.num_warps,
            "tag": rec.plan.tag,
            "has_repack": rec.t_prep_ms > 0.0,
            "native_equivalent": rec.plan.layout.native_equivalent,
        })

    online_recs = [r for r in valid_oracle_recs if r.t_prep_ms <= 0.0 and not r.plan.layout.native_equivalent]
    repack_recs = [r for r in valid_oracle_recs if r.t_prep_ms > 0.0]
    best_online = min(online_recs, key=lambda r: r.t_call_ms) if online_recs else None
    best_repack = min(repack_recs, key=lambda r: r.t_call_ms) if repack_recs else None

    r_grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    r_curves = {
        "R": r_grid,
        "native_ms": [native_best_ms] * len(r_grid),
        "best_online_ms": [best_online.t_call_ms] * len(r_grid) if best_online else None,
        "best_repack_ms": [best_repack.t_call_ms + best_repack.t_prep_ms / R for R in r_grid] if best_repack else None,
        "envelope_ms": [
            min(r.t_call_ms + r.t_prep_ms / R for r in valid_oracle_recs) for R in r_grid
        ],
    }

    b12 = convergence["12"]
    b16 = convergence["16"]
    funnel = {
        "naive_cartesian_full": naive_cartesian_full,
        "naive_cartesian_a100": naive_cartesian_a100,
        "after_4_hard_gates": len(pool),
        "unique_ir_in_pool": len(seen_sha_oracle),
        "valid_unique_ir": len(valid_oracle_recs),
        "b12_compiled": b12["laypipe_full"]["compiled_cnt"],
        "b12_pruned_total": b12["laypipe_full"]["pruned_precompile"] + b12["laypipe_full"]["pruned_ptxas"],
        "b12_deduped": b12["laypipe_full"]["dedup_cnt"],
        "b12_measured": b12["laypipe_full"]["measured_cnt"],
        "b16_compiled": b16["laypipe_full"]["compiled_cnt"],
        "b16_pruned_total": b16["laypipe_full"]["pruned_precompile"] + b16["laypipe_full"]["pruned_ptxas"],
        "b16_deduped": b16["laypipe_full"]["dedup_cnt"],
        "b16_measured": b16["laypipe_full"]["measured_cnt"],
    }

    print(f"  Oracle={oracle_ms:.4f}ms | Native={native_best_ms:.4f}ms | Exhaustive wall={exhaustive_total_s:.1f}s ({len(pool)} compiles, {len(seen_sha_oracle)} unique IRs)")
    for b in (4, 8, 12, 16):
        c = convergence[str(b)]
        lf = c["laypipe_full"]
        np = c["strat_no_prune"]
        gl = c["global_topk"]
        print(
            f"    B={b:2d} | Rand={c['random_mean_ms']:.4f}ms ({c['random_pct_oracle']:5.1f}%) "
            f"| Glob={gl['best_ms']:.4f}ms ({gl['pct_oracle']:5.1f}%) "
            f"| NoPrune={np['best_ms']:.4f}ms ({np['wall_s']:5.1f}s) "
            f"| LayPipe={lf['best_ms']:.4f}ms ({lf['pct_oracle']:5.1f}%, reg={lf['regret_pct']:4.2f}%, {lf['wall_s']:5.1f}s, "
            f"speedup={exhaustive_total_s / max(0.01, lf['wall_s']):.2f}x)"
        )
    if r_segments:
        print("  Reuse-R Lower Envelope:")
        for seg in r_segments:
            hi_s = "inf" if seg["r_hi"] is None else f"{seg['r_hi']:.1f}"
            print(f"    R in [{seg['r_lo']:.1f}, {hi_s}): t_call={seg['t_call_ms']:.4f}ms, t_prep={seg['t_prep_ms']:.4f}ms | {seg['tile']} s={seg['stages']} {seg['tag'][:42]}")

    return {
        "backend": backend,
        "name": name,
        "oracle_ms": oracle_ms,
        "oracle_tag": oracle_best.plan.tag,
        "oracle_tile": dict(oracle_best.plan.tile),
        "native_best_ms": native_best_ms,
        "exhaustive_compile_s": exhaustive_compile_s,
        "exhaustive_bench_s": exhaustive_bench_s,
        "exhaustive_total_s": exhaustive_total_s,
        "avg_compile_s": avg_compile_s,
        "avg_bench_s": avg_bench_s,
        "funnel": funnel,
        "convergence": convergence,
        "r_segments": r_segments,
        "r_curves": r_curves,
    }


# ===========================================================================
# TileLang Workload Runners (GPU 2)
# ===========================================================================

def run_tl_tuning_study() -> list[dict[str, Any]]:
    out = []
    tiles4 = [
        {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
    ]

    def _run_tl_one(
        name: str,
        pf_factory: Callable[..., Any],
        sample_args: tuple[Any, ...],
        static_weights: tuple[str, ...],
        verify_fn: Callable[[], float],
        max_stages: int = 4,
    ) -> dict[str, Any]:
        pfs = {}
        graph_by_tile = {}
        raw_cnts = {}
        for td in tiles4:
            tkey = tuple(sorted(td.items()))
            pf = pf_factory(**td)
            g = tl_extract_graph(pf, static_weights=static_weights, arch=A100_SPEC)
            _, lps = solve_graph_layouts(g, A100_SPEC)
            raw_cnts[tkey] = len(lps)
            g2s = [p for p in lps if _is_all_g2s_tl(g, p)]
            pfs[tkey] = pf
            graph_by_tile[tkey] = (g, g2s if g2s else lps)

        def _cb(jp: JointPlan, seen_sha: set[str]) -> dict[str, Any]:
            tkey = tuple(sorted(jp.tile.items()))
            pf = pfs[tkey]
            g = graph_by_tile[tkey][0]
            t0 = time.perf_counter()
            try:
                art = tl_lower_and_compile(
                    pf, jp, graph=g, static_weights=static_weights, arch=A100_SPEC, extract_ptx=True,
                )
                comp_s = time.perf_counter() - t0
            except Exception:
                return {"compiled_ok": False, "compile_s": time.perf_counter() - t0, "sha": ""}

            sha = art.ir_sha256
            if sha in seen_sha:
                return {"compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger}

            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                return {
                    "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                    "t_call_ms": float("inf"), "t_prep_ms": 0.0, "max_err": float("inf"),
                    "valid": False, "bench_s_if_run": 0.0,
                }

            tb0 = time.perf_counter()
            try:
                exec_args, t_prep_first = _substitute_tilelang_repacks(pf, sample_args, art.repack_fns)
                # Measure clean steady GPU repack time if any repack_fn exists
                t_prep_ms = 0.0
                if art.repack_fns:
                    for idx_p, p in enumerate(pf.params):
                        if idx_p >= len(sample_args):
                            break
                        bn = str(pf.buffer_map[p].name) if p in pf.buffer_map else str(p.name)
                        kn = bn if bn in art.repack_fns else (str(p.name) if str(p.name) in art.repack_fns else None)
                        if kn is not None:
                            t_prep_ms += bench_ms(lambda _fn=art.repack_fns[kn], _a=sample_args[idx_p]: _fn(_a), warmup=3, rep=10)
                art.kernel(*exec_args)
                torch.cuda.synchronize()
                err = float(verify_fn())
                ok = math.isfinite(err) and err <= 0.25
                tc = bench_ms(lambda: art.kernel(*exec_args), warmup=10, rep=40) if ok else float("inf")
                bench_s = time.perf_counter() - tb0
            except Exception:
                return {
                    "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                    "t_call_ms": float("inf"), "t_prep_ms": 0.0, "max_err": float("inf"),
                    "valid": False, "bench_s_if_run": time.perf_counter() - tb0,
                }
            return {
                "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                "t_call_ms": tc, "t_prep_ms": t_prep_ms, "max_err": err,
                "valid": ok, "bench_s_if_run": bench_s,
            }

        return _run_tuner_study("tilelang", name, graph_by_tile, raw_cnts, _cb, max_stages=max_stages)

    # 1. Marlin W8A16 INT8
    torch.manual_seed(0)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
    out.append(_run_tl_one(
        "Marlin W8A16 INT8 (1024x4096x4096)",
        lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, "int8"),
        (X, Wq, S, Y), ("Wq_t", "S_t"), lambda: (Y - ref).abs().max().item(), max_stages=4,
    ))

    # 2. Marlin W4A16 UINT4
    wq_raw = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    Wq4 = _pack_subbyte_last_dim(wq_raw, 4)
    ref4 = (X.float() @ (wq_raw.float() * S.float()[None, :])).half()
    out.append(_run_tl_one(
        "Marlin W4A16 UINT4 (1024x4096x4096)",
        lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, "uint4"),
        (X, Wq4, S, Y), ("Wq_t", "S_t"), lambda: (Y - ref4).abs().max().item(), max_stages=4,
    ))

    # 3. W8A16 SwiGLU INT8
    torch.manual_seed(2)
    Xs = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    ref_sw = (torch.nn.functional.silu(Xs.float() @ (Wg.float() * Sg.float()[None, :])) * (Xs.float() @ (Wu.float() * Su.float()[None, :]))).half()
    out.append(_run_tl_one(
        "W8A16 SwiGLU INT8 (1024x4096x4096)",
        lambda BM, BN, BK, threads: _tl_swiglu_pf(M, N, K, BM, BN, BK, threads),
        (Xs, Wg, Sg, Wu, Su, Y), ("Wg_t", "Wu_t", "Sg_t", "Su_t"), lambda: (Y - ref_sw).abs().max().item(), max_stages=3,
    ))

    # 4. Gated GEMM FP16
    torch.manual_seed(3)
    Mg, Ng, Kg = 2048, 4096, 4096
    Xg = torch.randn((Mg, Kg), dtype=torch.float16, device="cuda") * 0.08
    Gg = torch.randn((Kg, Mg), dtype=torch.float16, device="cuda") * 0.08
    Wg_f = torch.randn((Kg, Ng), dtype=torch.float16, device="cuda") * 0.08
    Yg = torch.empty((Mg, Ng), dtype=torch.float16, device="cuda")
    ref_g = ((Xg.float() * Gg.float().t()) @ Wg_f.float()).half()
    out.append(_run_tl_one(
        "Gated GEMM FP16 (2048x4096x4096)",
        lambda BM, BN, BK, threads: _tl_gated_pf(Mg, Ng, Kg, BM, BN, BK, threads),
        (Xg, Gg, Wg_f, Yg), ("G_t",), lambda: (Yg - ref_g).abs().max().item(), max_stages=4,
    ))
    return out


# ===========================================================================
# Triton/Gluon Workload Runners (GPU 3)
# ===========================================================================

def run_tr_tuning_study() -> list[dict[str, Any]]:
    out = []
    tcfgs = [
        {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
        {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
        {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
    ]

    def _run_tr_one(
        name: str,
        jit_fn: Any,
        sample_args: tuple[Any, ...],
        base_ce: dict[str, Any],
        grid_fn: Callable[[dict[str, int]], tuple[int, ...]],
        static_weights: tuple[str, ...],
        verify_fn: Callable[[], float],
        max_stages: int = 4,
    ) -> dict[str, Any]:
        graph_by_tile = {}
        raw_cnts = {}
        for td in tcfgs:
            tkey = tuple(sorted(td.items()))
            ce = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
            g = tr_extract_graph(
                jit_fn, sample_args, ce, static_weights=static_weights, arch=A100_SPEC,
                grid=grid_fn(td), num_warps=int(td["num_warps"]),
            )
            _, lps = solve_graph_layouts(g, A100_SPEC)
            raw_cnts[tkey] = len(lps)
            g2s = [p for p in lps if _is_all_g2s_tr(g, p)]
            graph_by_tile[tkey] = (g, g2s if g2s else lps)

        anames = list(getattr(jit_fn, "arg_names", ()))
        amap = {anames[i]: sample_args[i] for i in range(min(len(anames), len(sample_args)))}

        def _cb(jp: JointPlan, seen_sha: set[str]) -> dict[str, Any]:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            ce = {**base_ce, **{k: v for k, v in jp.tile.items() if k != "num_warps"}}
            g_t = grid_fn(jp.tile)
            # Clear in-process compile cache so compile_s measures real compiler invocation latency
            tr_driver._COMPILE_CACHE.clear()
            t0 = time.perf_counter()
            try:
                art = tr_lower_and_compile(
                    jit_fn, jp, graph=g, sample_args=sample_args, constexprs=ce, grid=g_t,
                    static_weights=static_weights, arch=A100_SPEC,
                )
                comp_s = time.perf_counter() - t0
            except Exception:
                return {"compiled_ok": False, "compile_s": time.perf_counter() - t0, "sha": ""}

            sha = art.ir_sha256
            if sha in seen_sha:
                return {"compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger}

            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                return {
                    "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                    "t_call_ms": float("inf"), "t_prep_ms": 0.0, "max_err": float("inf"),
                    "valid": False, "bench_s_if_run": 0.0,
                }

            tb0 = time.perf_counter()
            try:
                pre = {}
                t_prep_ms = 0.0
                if art.repack_fns:
                    for pn, rfn in art.repack_fns.items():
                        pre[pn] = rfn(amap[pn])
                        t_prep_ms += bench_ms(lambda _fn=rfn, _a=amap[pn]: _fn(_a), warmup=3, rep=10)
                fn = art.prepare_launch(*sample_args, grid=g_t, prepacked=pre)
                fn()
                torch.cuda.synchronize()
                err = float(verify_fn())
                ok = math.isfinite(err) and err <= 0.25
                tc = bench_ms(fn, warmup=10, rep=40) if ok else float("inf")
                bench_s = time.perf_counter() - tb0
            except Exception:
                return {
                    "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                    "t_call_ms": float("inf"), "t_prep_ms": 0.0, "max_err": float("inf"),
                    "valid": False, "bench_s_if_run": time.perf_counter() - tb0,
                }
            return {
                "compiled_ok": True, "compile_s": comp_s, "sha": sha, "ledger": art.ledger,
                "t_call_ms": tc, "t_prep_ms": t_prep_ms, "max_err": err,
                "valid": ok, "bench_s_if_run": bench_s,
            }

        return _run_tuner_study("triton", name, graph_by_tile, raw_cnts, _cb, max_stages=max_stages)

    # 1. Marlin W8A16 INT8
    torch.manual_seed(0)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
    out.append(_run_tr_one(
        "Marlin W8A16 INT8 (1024x4096x4096)", marlin_int8_kernel, (X, Wq, S, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, lambda td: (M // td["BM"], N // td["BN"]),
        ("Wq_ptr", "S_ptr"), lambda: (Y - ref).abs().max().item(), max_stages=4,
    ))

    # 2. Llama3-70B FFN INT8
    torch.manual_seed(1)
    Ml, Nl, Kl = 256, 14336, 4096
    Xl = torch.randn((Ml, Kl), dtype=torch.float16, device="cuda") * 0.04
    Wql = torch.randint(-8, 8, (Kl, Nl), dtype=torch.int8, device="cuda")
    Sl = torch.rand((Nl,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Yl = torch.empty((Ml, Nl), dtype=torch.float16, device="cuda")
    refl = (Xl.float() @ (Wql.float() * Sl.float()[None, :])).half()
    out.append(_run_tr_one(
        "Llama3-70B FFN INT8 (256x14336x4096)", marlin_int8_kernel, (Xl, Wql, Sl, Yl, Ml, Nl, Kl),
        {"BM": 64, "BN": 64, "BK": 64}, lambda td: (Ml // td["BM"], Nl // td["BN"]),
        ("Wq_ptr", "S_ptr"), lambda: (Yl - refl).abs().max().item(), max_stages=4,
    ))

    # 3. W8A16 SwiGLU INT8
    torch.manual_seed(2)
    Xs = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    ref_sw = (torch.nn.functional.silu(Xs.float() @ (Wg.float() * Sg.float()[None, :])) * (Xs.float() @ (Wu.float() * Su.float()[None, :]))).half()
    out.append(_run_tr_one(
        "W8A16 SwiGLU INT8 (1024x4096x4096)", swiglu_int8_kernel, (Xs, Wg, Wu, Sg, Su, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, lambda td: (M // td["BM"], N // td["BN"]),
        ("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), lambda: (Y - ref_sw).abs().max().item(), max_stages=3,
    ))

    # 4. Gated GEMM FP16
    torch.manual_seed(3)
    Mg, Ng, Kg = 2048, 4096, 4096
    Xg = torch.randn((Mg, Kg), dtype=torch.float16, device="cuda") * 0.08
    Gg = torch.randn((Kg, Mg), dtype=torch.float16, device="cuda") * 0.08
    Wg_f = torch.randn((Kg, Ng), dtype=torch.float16, device="cuda") * 0.08
    Yg = torch.empty((Mg, Ng), dtype=torch.float16, device="cuda")
    ref_g = ((Xg.float() * Gg.float().t()) @ Wg_f.float()).half()
    out.append(_run_tr_one(
        "Gated GEMM FP16 (2048x4096x4096)", gated_gemm_kernel, (Xg, Gg, Wg_f, Yg, Mg, Ng, Kg),
        {"BM": 64, "BN": 64, "BK": 64}, lambda td: (Mg // td["BM"], Ng // td["BN"]),
        ("G_ptr",), lambda: (Yg - ref_g).abs().max().item(), max_stages=4,
    ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tilelang", "triton"], required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res = run_tl_tuning_study() if args.backend == "tilelang" else run_tr_tuning_study()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {len(res)} tuning study records to {args.out}")


if __name__ == "__main__":
    main()
