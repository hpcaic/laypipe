"""Paper-Grade H100 TileLang Evaluation Suite (`eval_h100_tilelang.py`).

Evaluates 10 representative LLM / Transformer workloads on NVIDIA H100 across 3 experiments:
  Exp 1 (End-to-End vs Strongest Native TileLang):
    - Sweeps Native TileLang across FULL (tile x threads x num_stages={2,3,4} x WS={F,T} x buffer_hierarchy={SS,RS})
      using Hopper TMA (`T.alloc_shared` + `T.copy`) so the baseline is maximally tuned.
  Exp 2 (Necessity of Joint Layout x Pipeline Co-Tuning — 6-Way Ablation):
    [1] Native TL Best         : Strongest native layout + native TileLang pipeline pass (SS & RS)
    [2] Pipeline-First         : Lock Native best (tile*, s*, ws*) -> optimize LayPipe layout
    [3] Layout-Only + NatPipe  : Algebraically minimal All-TMA layout Phi* -> Native TileLang pipeline pass ONLY
    [4] BestLay + NatPipe      : Oracle Joint layout Phi_joint -> Native TileLang pipeline pass ONLY (upper bound)
    [5] Alternating CD         : 3-iter coordinate descent alternating Layout <-> Pipeline
    [6] LayPipe Full Joint     : Complete LayPipe Module 5 co-tuning (Pareto x Conditional P(Phi) x ptxas-First)
  Exp 3 (Tuner Effectiveness, Wall-Clock Efficiency, Funnel, Convergence & Reuse-R):
    - Measures real wall-clock compile_s & bench_s per unique IR, comparing Exhaustive Oracle vs
      Random (10 seeds), Global-Score Top-K, Stratified w/o ptxas-First, and LayPipe Full across
      budgets B = (1, 2, 4, 6, 8, 12, 16), plus Reuse-R piecewise lower-envelope amortization.
"""

import argparse
import json
import math
import os
import random
import re
import time
from typing import Any, Callable

import torch
import tilelang.language as T

from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan, PtxasLedger, resource_key
from laypipe.core.pipeline import synthesize_pipelines
from laypipe.core.tuner import (
    TuneRecord,
    build_conditional_joint_pool,
    build_piecewise_r_schedule,
    layout_family_tag,
    loop_weighted_score,
    ptxas_guided_tune,
    stratified_shortlist,
)

# Reuse exact verified TileLang kernel builders from bench_joint_ablation
from benchmarks.bench_joint_ablation import (
    _make_fp8_dual_out_pf,
    _make_fp8_fa_online_v_pf,
    _make_fp8_fa_pf,
    _make_fp8_mla_pf,
    _make_fp8_vtrans_pf,
    _make_gated_gemm_pf,
    _make_marlin_pf,
    _make_two_gemm_pf,
    _make_w8a16_swiglu_pf,
    _plan_cache_key,
    bench_ms,
    is_all_g2s_tma_layout,
)


# ---------------------------------------------------------------------------
# 1. Native RS Buffer-Hierarchy Factories (ensures Native TileLang tunes SS vs RS!)
# ---------------------------------------------------------------------------

def _make_gated_gemm_rs_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    """Native TileLang RS variant: keeps gated A_f in registers directly into T.gemm(A_f, W_s, C_f) (no A_s)."""
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        G_t: T.Tensor((K, M), "float16"),
        W_t: T.Tensor((K, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            G_s = T.alloc_shared((BK, BM), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            A_f = T.alloc_fragment((BM, BK), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.gemm(A_f, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def _make_fp8_fa_rs_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    """Native TileLang RS variant: keeps FP8 softmax S_f in registers directly into T.gemm(S_f, VT_s, acc_o)."""
    scale_fa = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def main(
        Q_t: T.Tensor((B, H, D), "float8_e4m3fn"),
        K_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        VT_t: T.Tensor((B, D, S), "float8_e4m3fn"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            S_f = T.alloc_fragment((BM, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_o = T.alloc_fragment((BM, D), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            m_max = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            s_sum = T.alloc_fragment((BM,), "float32")
            logsum = T.alloc_fragment((BM,), "float32")
            T.copy(Q_t[by, bx * BM:(bx + 1) * BM, :], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(logsum, 0.0)
            T.fill(m_max, -1e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(K_t[by, k * BK:(k + 1) * BK, :], K_s)
                T.copy(VT_t[by, :, k * BK:(k + 1) * BK], VT_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                T.copy(m_max, m_prev)
                T.reduce_max(acc_s, m_max, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_max[i]) * scale_fa)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_max[i]) * scale_fa)
                T.reduce_sum(acc_s, s_sum, dim=1)
                for i in T.Parallel(BM):
                    logsum[i] = logsum[i] * m_scale[i] + s_sum[i]
                T.copy(acc_s, S_f)
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] *= m_scale[i]
                T.gemm(S_f, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM:(bx + 1) * BM, :])

    return main


def _make_fp8_fa_online_v_rs_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    """Native TileLang RS variant for online dynamic V-transpose FA3 (keeps S_f in registers)."""
    scale_fa = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def main(
        Q_t: T.Tensor((B, H, D), "float8_e4m3fn"),
        K_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        V_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            S_f = T.alloc_fragment((BM, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_o = T.alloc_fragment((BM, D), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            m_max = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            s_sum = T.alloc_fragment((BM,), "float32")
            logsum = T.alloc_fragment((BM,), "float32")
            T.copy(Q_t[by, bx * BM:(bx + 1) * BM, :], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(logsum, 0.0)
            T.fill(m_max, -1e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(K_t[by, k * BK:(k + 1) * BK, :], K_s)
                T.copy(V_t[by, k * BK:(k + 1) * BK, :], V_s)
                for i, j in T.Parallel(D, BK):
                    VT_s[i, j] = V_s[j, i]
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                T.copy(m_max, m_prev)
                T.reduce_max(acc_s, m_max, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_max[i]) * scale_fa)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_max[i]) * scale_fa)
                T.reduce_sum(acc_s, s_sum, dim=1)
                for i in T.Parallel(BM):
                    logsum[i] = logsum[i] * m_scale[i] + s_sum[i]
                T.copy(acc_s, S_f)
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] *= m_scale[i]
                T.gemm(S_f, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM:(bx + 1) * BM, :])

    return main


def _make_fp8_mla_rs_pf(B: int, H: int, S: int, D: int, D_pe: int, BM: int, BK: int, threads: int):
    """Native TileLang RS variant for DeepSeek-V3 FP8 MLA (keeps S_f in registers)."""
    scale_mla = 1.4426950408889634 / math.sqrt(D + D_pe)

    @T.prim_func
    def main(
        Q_t: T.Tensor((B, H, D), "float8_e4m3fn"),
        Qpe_t: T.Tensor((B, H, D_pe), "float8_e4m3fn"),
        K_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        Kpe_t: T.Tensor((B, S, D_pe), "float8_e4m3fn"),
        VT_t: T.Tensor((B, D, S), "float8_e4m3fn"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            Qpe_s = T.alloc_shared((BM, D_pe), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            Kpe_s = T.alloc_shared((BK, D_pe), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            S_f = T.alloc_fragment((BM, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_o = T.alloc_fragment((BM, D), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            m_max = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            s_sum = T.alloc_fragment((BM,), "float32")
            logsum = T.alloc_fragment((BM,), "float32")
            T.copy(Q_t[by, bx * BM:(bx + 1) * BM, :], Q_s)
            T.copy(Qpe_t[by, bx * BM:(bx + 1) * BM, :], Qpe_s)
            T.fill(acc_o, 0.0)
            T.fill(logsum, 0.0)
            T.fill(m_max, -1e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(K_t[by, k * BK:(k + 1) * BK, :], K_s)
                T.copy(Kpe_t[by, k * BK:(k + 1) * BK, :], Kpe_s)
                T.copy(VT_t[by, :, k * BK:(k + 1) * BK], VT_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                T.gemm(Qpe_s, Kpe_s, acc_s, transpose_B=True)
                T.copy(m_max, m_prev)
                T.reduce_max(acc_s, m_max, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_max[i]) * scale_mla)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_max[i]) * scale_mla)
                T.reduce_sum(acc_s, s_sum, dim=1)
                for i in T.Parallel(BM):
                    logsum[i] = logsum[i] * m_scale[i] + s_sum[i]
                T.copy(acc_s, S_f)
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] *= m_scale[i]
                T.gemm(S_f, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM:(bx + 1) * BM, :])

    return main


# ---------------------------------------------------------------------------
# 2. Timed Evaluator + Hardware Counter Extractor
# ---------------------------------------------------------------------------

def _extract_cuda_counters(art: Any) -> dict[str, int]:
    """Extract hardware instruction & synchronization counters from TileLang artifact ledger + CUDA source."""
    led: PtxasLedger = art.ledger
    src = str(getattr(art, "cuda_source", "") or "")
    return {
        "regs": int(led.regs_per_thread),
        "spill_bytes": int(led.spill_bytes),
        "smem_bytes": int(led.smem_bytes),
        "cta_per_sm": int(led.cta_per_sm),
        "wgmma": int(led.wgmma_count),
        "tma": int(led.tma_cp_count),
        "async_cp": int(led.async_cp_count),
        "shfl": int(led.shfl_count),
        "prmt_src": len(re.findall(r"__byte_perm|prmt\.b32", src)),
        "vec128_src": len(re.findall(r"uint4|int4|float4|ldmatrix|stmatrix", src)),
        "mbarrier_src": len(re.findall(r"mbarrier_", src)),
        "syncthreads_src": len(re.findall(r"__syncthreads\s*\(", src)),
        "setmaxnreg_src": len(re.findall(r"warpgroup_reg_(?:alloc|dealloc)", src)),
    }


def _pack_record(rec: TuneRecord | None, flops: float) -> dict[str, Any] | None:
    if rec is None:
        return None
    hw = _extract_cuda_counters(rec.artifact) if rec.artifact is not None else {
        "regs": int(rec.ledger.regs_per_thread),
        "spill_bytes": int(rec.ledger.spill_bytes),
        "smem_bytes": int(rec.ledger.smem_bytes),
        "cta_per_sm": int(rec.ledger.cta_per_sm),
        "wgmma": int(rec.ledger.wgmma_count),
        "tma": int(rec.ledger.tma_cp_count),
        "async_cp": int(rec.ledger.async_cp_count),
        "shfl": int(rec.ledger.shfl_count),
    }
    return {
        "ms": round(float(rec.t_call_ms), 5),
        "t_prep_ms": round(float(rec.t_prep_ms), 5),
        "tflops": round(flops / (max(1e-9, rec.t_call_ms) * 1e9), 2),
        "max_err": round(float(rec.max_err), 6),
        "tile": dict(rec.plan.tile),
        "layout_tag": rec.plan.layout.tag,
        "layout_family": layout_family_tag(rec.plan.layout),
        "rewrites": [rw.get("kind", "") for rw in rec.plan.layout.rewrites],
        "has_prepack": bool(rec.plan.layout.repacks),
        "num_stages": int(rec.plan.pipeline.num_stages),
        "num_warps": int(rec.plan.pipeline.num_warps),
        "warp_specialize": bool(rec.plan.pipeline.warp_specialize),
        "prep_mode": rec.plan.pipeline.prep_mode,
        "early_release": any(bool(se.get("early_release")) for se in rec.plan.pipeline.sync_edges),
        "cfg": f"{rec.plan.tile} {rec.plan.tag}",
        **hw,
    }


class TimedWorkloadEvaluator:
    """Caching compiler + GPU benchmarker recording exact first-run compile_s & bench_s per unique IR."""

    def __init__(
        self,
        raw_compile_fn: Callable[[JointPlan], tuple[Any, PtxasLedger, str]],
        raw_bench_fn: Callable[[Any, JointPlan], tuple[float, float, float, bool]],
    ) -> None:
        self._raw_compile = raw_compile_fn
        self._raw_bench = raw_bench_fn
        self._compile_cache: dict[tuple[Any, ...], tuple[Any, PtxasLedger, str, float]] = {}
        self._compile_fail: set[tuple[Any, ...]] = set()
        self._bench_cache: dict[str, tuple[float, float, float, bool, float]] = {}

    def compile_timed(self, jp: JointPlan) -> tuple[Any, PtxasLedger, str, float]:
        ck = _plan_cache_key(jp)
        if ck in self._compile_fail:
            raise RuntimeError("cached compile failure")
        if ck not in self._compile_cache:
            t0 = time.perf_counter()
            try:
                art, led, sha = self._raw_compile(jp)
            except Exception:
                self._compile_fail.add(ck)
                raise
            dt = time.perf_counter() - t0
            self._compile_cache[ck] = (art, led, sha, dt)
        return self._compile_cache[ck]

    def compile(self, jp: JointPlan) -> tuple[Any, PtxasLedger, str]:
        art, led, sha, _ = self.compile_timed(jp)
        return art, led, sha

    def bench_timed(self, art: Any, jp: JointPlan) -> tuple[float, float, float, bool, float]:
        sha = getattr(art, "ir_sha256", str(id(art)))
        if sha not in self._bench_cache:
            t0 = time.perf_counter()
            if getattr(art, "ledger", None) is not None and art.ledger.smem_bytes > H100_SPEC.smem_cap_bytes:
                self._bench_cache[sha] = (1e9, 0.0, float("inf"), False, 0.0)
                return self._bench_cache[sha]
            try:
                tc, tp, err, ok = self._raw_bench(art, jp)
            except Exception:
                tc, tp, err, ok = 1e9, 0.0, float("inf"), False
            dt = time.perf_counter() - t0
            self._bench_cache[sha] = (tc, tp, err, ok, dt)
        return self._bench_cache[sha]

    def bench(self, art: Any, jp: JointPlan) -> tuple[float, float, float, bool]:
        tc, tp, err, ok, _ = self.bench_timed(art, jp)
        return tc, tp, err, ok

    def eval_record(self, jp: JointPlan) -> TuneRecord | None:
        try:
            art, led, sha = self.compile(jp)
        except Exception:
            return None
        tc, tp, err, ok = self.bench(art, jp)
        if not ok:
            return None
        return TuneRecord(jp, led, sha, tc, tp, err, art)


# ---------------------------------------------------------------------------
# 3. Exp 3: Tuner Funnel, Convergence Curves & Real Wall-Clock Timing Study
# ---------------------------------------------------------------------------

def _run_tuner_study(
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]],
    evaluator: TimedWorkloadEvaluator,
    *,
    max_stages: int,
    budgets: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16),
) -> dict[str, Any]:
    naive_cartesian = sum(len(lps) * max_stages * 2 * 3 * 2 for _, lps in graph_by_tile.values())
    pool = build_conditional_joint_pool(
        graph_by_tile, H100_SPEC, max_stages=max_stages, include_native=True, include_ws_profiles=False
    )

    oracle_recs: list[TuneRecord] = []
    seen_sha: set[str] = set()
    oracle_compile_s = 0.0
    oracle_bench_s = 0.0
    oracle_compiles = 0
    for jp in pool:
        try:
            art, led, sha, dt_c = evaluator.compile_timed(jp)
            oracle_compiles += 1
            oracle_compile_s += dt_c
        except Exception:
            continue
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        tc, tp, err, ok, dt_b = evaluator.bench_timed(art, jp)
        oracle_bench_s += dt_b
        if ok:
            oracle_recs.append(TuneRecord(jp, led, sha, tc, tp, err, art))

    oracle_best = min(oracle_recs, key=lambda r: r.t_call_ms) if oracle_recs else None
    oracle_ms = oracle_best.t_call_ms if oracle_best is not None else float("inf")
    oracle_total_s = oracle_compile_s + oracle_bench_s

    def _sim_order(order: list[JointPlan], budget: int, use_ptxas_prune: bool) -> dict[str, Any]:
        seen: set[str] = set()
        killed: dict[tuple, int] = {}
        measured: list[TuneRecord] = []
        pruned = 0
        deduped = 0
        compiled = 0
        t_comp = 0.0
        t_bench = 0.0
        for jp in order:
            if len(measured) >= budget:
                break
            fam = (
                tuple(sorted(jp.tile.items())),
                layout_family_tag(jp.layout),
                jp.pipeline.num_warps,
                jp.pipeline.warp_specialize,
                jp.pipeline.prep_mode,
            )
            if use_ptxas_prune and jp.pipeline.num_stages >= killed.get(fam, 10**9):
                pruned += 1
                continue
            try:
                art, led, sha, dt_c = evaluator.compile_timed(jp)
                compiled += 1
                t_comp += dt_c
            except Exception:
                continue
            if sha in seen:
                deduped += 1
                continue
            seen.add(sha)
            is_spill = led.spill_bytes > H100_SPEC.max_tolerable_spill_bytes
            is_smem_oom = led.smem_bytes > H100_SPEC.smem_cap_bytes
            is_fake = (
                (not jp.layout.native_equivalent)
                and bool(led.raw_ptx_sha256)
                and jp.pipeline.num_stages >= 3
                and jp.pipeline.warp_specialize
                and led.async_cp_count == 0
                and led.tma_cp_count == 0
            )
            if use_ptxas_prune and (is_smem_oom or ((not jp.layout.native_equivalent) and (is_spill or is_fake))):
                killed[fam] = min(killed.get(fam, 10**9), jp.pipeline.num_stages)
                pruned += 1
                continue
            tc, tp, err, ok, dt_b = evaluator.bench_timed(art, jp)
            t_bench += dt_b
            if ok:
                measured.append(TuneRecord(jp, led, sha, tc, tp, err, art))
        best_ms = min((r.t_call_ms for r in measured), default=float("inf"))
        return {
            "best_ms": best_ms,
            "compiled": compiled,
            "measured": len(measured),
            "pruned": pruned,
            "deduped": deduped,
            "compile_s": t_comp,
            "bench_s": t_bench,
            "total_s": t_comp + t_bench,
        }

    norm_graphs = {tuple(sorted(k)): v[0] for k, v in graph_by_tile.items()}
    global_scored = sorted(
        pool,
        key=lambda jp: loop_weighted_score(norm_graphs[tuple(sorted(jp.tile.items()))], jp, H100_SPEC),
    )
    strat_order = stratified_shortlist(graph_by_tile, pool, H100_SPEC, per_bucket=4, max_total=len(pool))

    conv: dict[str, dict[str, Any]] = {}
    funnel_b16: dict[str, Any] = {}
    for b in budgets:
        rng_vals = []
        for seed in range(10):
            shuffled = list(pool)
            random.Random(seed).shuffle(shuffled)
            rng_vals.append(_sim_order(shuffled, b, use_ptxas_prune=False)["best_ms"])
        ms_rand = sum(rng_vals) / len(rng_vals)
        std_rand = math.sqrt(sum((v - ms_rand) ** 2 for v in rng_vals) / len(rng_vals))
        s_glob = _sim_order(global_scored, b, use_ptxas_prune=False)
        s_noptx = _sim_order(strat_order, b, use_ptxas_prune=False)
        s_full = _sim_order(strat_order, b, use_ptxas_prune=True)
        conv[str(b)] = {
            "random_ms": round(ms_rand, 5),
            "random_std_ms": round(std_rand, 5),
            "global_topk_ms": round(s_glob["best_ms"], 5),
            "strat_no_ptxas_ms": round(s_noptx["best_ms"], 5),
            "laypipe_full_ms": round(s_full["best_ms"], 5),
            "regret_pct": round((s_full["best_ms"] - oracle_ms) / max(1e-9, oracle_ms) * 100.0, 3),
            "compiled_full": s_full["compiled"],
            "compiled_no_ptxas": s_noptx["compiled"],
            "pruned_ptxas": s_full["pruned"],
            "deduped_ir": s_full["deduped"],
            "laypipe_time_s": round(s_full["total_s"], 2),
        }
        if b == budgets[-1]:
            # Estimate naive Cartesian time linearly from avg compile+bench cost per legal plan
            avg_c = oracle_compile_s / max(1, oracle_compiles)
            avg_b = oracle_bench_s / max(1, len(seen_sha))
            funnel_b16 = {
                "naive_cartesian": naive_cartesian,
                "after_4_hard_gates": len(pool),
                "unique_ir_oracle": len(seen_sha),
                "compiled_full": s_full["compiled"],
                "pruned_by_ptxas": s_full["pruned"],
                "deduped_ir": s_full["deduped"],
                "gpu_measured": s_full["measured"],
                "oracle_time_s": round(oracle_total_s, 2),
                "oracle_compile_s": round(oracle_compile_s, 2),
                "oracle_bench_s": round(oracle_bench_s, 2),
                "laypipe_time_s": round(s_full["total_s"], 2),
                "laypipe_compile_s": round(s_full["compile_s"], 2),
                "laypipe_bench_s": round(s_full["bench_s"], 2),
                "speedup_vs_oracle_time": round(oracle_total_s / max(1e-6, s_full["total_s"]), 2),
                "est_naive_cartesian_s": round(naive_cartesian * (avg_c + avg_b), 1),
            }

    return {
        "oracle_ms": round(oracle_ms, 5),
        "oracle_tag": oracle_best.plan.tag if oracle_best else "",
        "oracle_records": oracle_recs,
        "funnel": funnel_b16,
        "convergence": conv,
    }


# ---------------------------------------------------------------------------
# 4. Unified Workload Runner (Strongest Native SS+RS + 6-Way Ablation + Exp 3)
# ---------------------------------------------------------------------------

_ORACLE_IDS: set[str] | None = None


def run_tilelang_workload(
    short_id: str,
    name: str,
    flops: float,
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]],
    evaluator: TimedWorkloadEvaluator,
    *,
    extra_native_records: list[TuneRecord] | None = None,
    max_stages: int = 4,
    joint_budget: int = 16,
    run_exhaustive_oracle: bool | None = None,
) -> dict[str, Any]:
    do_oracle = (short_id in _ORACLE_IDS) if (run_exhaustive_oracle is None and _ORACLE_IDS is not None) else bool(True if run_exhaustive_oracle is None else run_exhaustive_oracle)
    print("\n" + "=" * 114)
    print(f"[TileLang] {name}")
    print("=" * 114)

    all_tma_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    for tkey, (g, lps) in graph_by_tile.items():
        g2s_lps = [lp for lp in lps if is_all_g2s_tma_layout(g, lp)]
        all_tma_by_tile[tkey] = (g, g2s_lps if g2s_lps else lps)

    # [1] Strongest Native TileLang Best across ALL tiles x stages(2..max) x WS(F/T) x {SS, RS}
    native_recs: list[TuneRecord] = list(extra_native_records or [])
    for tkey, (g, _) in all_tma_by_tile.items():
        td = dict(tkey)
        nw = int(g.attrs.get("num_warps", td.get("threads", 128) // 32))
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(
                    td, LayoutPlan("native_equivalent", native_equivalent=True),
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws),
                    tag=f"native_ss_s{stg}_ws{int(ws)}",
                )
                rec = evaluator.eval_record(jp)
                if rec is not None:
                    native_recs.append(rec)
    native_best = min(native_recs, key=lambda r: r.t_call_ms)

    # [2] Pipeline-First: lock Native best (tile*, stages*, ws*), sweep ALL LayPipe All-TMA layouts!
    nat_tkey = tuple(sorted(native_best.plan.tile.items()))
    nat_pipe = native_best.plan.pipeline
    pf_recs: list[TuneRecord] = [native_best]
    if nat_tkey in all_tma_by_tile:
        for lp in all_tma_by_tile[nat_tkey][1]:
            jp = JointPlan(
                dict(nat_tkey), lp,
                PipelinePlan(num_stages=nat_pipe.num_stages, num_warps=nat_pipe.num_warps, warp_specialize=nat_pipe.warp_specialize),
                tag=f"pf|{lp.tag[:32]}",
            )
            rec = evaluator.eval_record(jp)
            if rec is not None:
                pf_recs.append(rec)
    pipeline_first_best = min(pf_recs, key=lambda r: r.t_call_ms)

    # [3] Layout-Only + Native TileLang Pipeline Pass (STRICTLY DECOUPLED):
    #     Pick 9D-minimal All-TMA layout Phi* per tile, then hand ONLY to Native TileLang's pipeline pass
    #     (`s=2..max x WS=F/T`, ZERO LayPipe WSSchedule / Early_Release / Split-WG0 / issue_prio)!
    lo_natpipe_recs: list[TuneRecord] = []
    # Also track Layout-First + LayPipe Pipeline (to separate layout-trap from pipeline-pass gain)
    lf_lppipe_recs: list[TuneRecord] = []
    for tkey, (g, lps) in all_tma_by_tile.items():
        if not lps:
            continue
        td = dict(tkey)
        nw = int(g.attrs.get("num_warps", td.get("threads", 128) // 32))
        phi_star = sorted(lps, key=resource_key)[0]
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(
                    td, phi_star,
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws),
                    tag=f"lo_natpipe|{phi_star.tag[:24]}|s{stg}_ws{int(ws)}",
                )
                rec = evaluator.eval_record(jp)
                if rec is not None:
                    lo_natpipe_recs.append(rec)
        for pipe in synthesize_pipelines(g, phi_star, H100_SPEC, max_stages=max_stages, num_warps=nw):
            jp = JointPlan(td, phi_star, pipe, tag=f"lf|{phi_star.tag[:24]}|{pipe.prep_mode}_s{pipe.num_stages}")
            rec = evaluator.eval_record(jp)
            if rec is not None:
                lf_lppipe_recs.append(rec)
    layout_only_natpipe_best = min(lo_natpipe_recs, key=lambda r: r.t_call_ms) if lo_natpipe_recs else native_best
    layout_first_best = min(lf_lppipe_recs, key=lambda r: r.t_call_ms) if lf_lppipe_recs else native_best

    # [4] Alternating Coordinate Descent (3 iters) starting from Native Best (tile*, L_nat, P*)
    alt_cur = native_best
    alt_tkey = tuple(sorted(alt_cur.plan.tile.items()))
    if alt_tkey in all_tma_by_tile:
        alt_g, alt_lps = all_tma_by_tile[alt_tkey]
        alt_all_lps = [LayoutPlan("native_equivalent", native_equivalent=True)] + list(alt_lps)
        for _ in range(3):
            cur_p = alt_cur.plan.pipeline
            cand_a = [alt_cur]
            for lp in alt_all_lps:
                rec = evaluator.eval_record(JointPlan(dict(alt_tkey), lp, cur_p, tag=f"alt_L|{lp.tag[:24]}"))
                if rec is not None:
                    cand_a.append(rec)
            best_a = min(cand_a, key=lambda r: r.t_call_ms)
            cur_l = best_a.plan.layout
            nw = int(alt_g.attrs.get("num_warps", dict(alt_tkey).get("threads", 128) // 32))
            pipes_b = (
                [PipelinePlan(num_stages=s, num_warps=nw, warp_specialize=ws) for s in range(2, max_stages + 1) for ws in (False, True)]
                if cur_l.native_equivalent
                else synthesize_pipelines(alt_g, cur_l, H100_SPEC, max_stages=max_stages, num_warps=nw)
            )
            cand_b = [best_a]
            for pipe in pipes_b:
                rec = evaluator.eval_record(JointPlan(dict(alt_tkey), cur_l, pipe, tag=f"alt_P|{pipe.prep_mode}_s{pipe.num_stages}"))
                if rec is not None:
                    cand_b.append(rec)
            next_cur = min(cand_b, key=lambda r: r.t_call_ms)
            if next_cur.t_call_ms >= alt_cur.t_call_ms - 1e-6:
                alt_cur = next_cur
                break
            alt_cur = next_cur
    alt_cd_best = alt_cur

    # [5] LayPipe Full Joint (`ptxas_guided_tune` over Capability Pareto x Conditional P(Phi))
    joint_res = ptxas_guided_tune(
        all_tma_by_tile,
        evaluator.compile,
        evaluator.bench,
        H100_SPEC,
        budget=joint_budget,
        max_stages=max_stages,
        per_bucket=4,
        include_native=True,
        include_ws_profiles=False,
    )
    joint_best = joint_res.best

    # [6] Best-Layout + Native TileLang Pipeline Pass (upper bound on Layout-Only + Native Pipeline!):
    #     Even given the Joint-optimal (tile, layout), feed ONLY to Native TileLang's symmetric pipeline pass!
    best_lay_natpipe_recs: list[TuneRecord] = []
    if joint_best is not None and not joint_best.plan.layout.native_equivalent:
        jtkey = tuple(sorted(joint_best.plan.tile.items()))
        jlp = joint_best.plan.layout
        nw = joint_best.plan.pipeline.num_warps
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(dict(jtkey), jlp, PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws), tag=f"bestlay_natpipe_s{stg}_ws{int(ws)}")
                rec = evaluator.eval_record(jp)
                if rec is not None:
                    best_lay_natpipe_recs.append(rec)
    best_lay_natpipe = min(best_lay_natpipe_recs, key=lambda r: r.t_call_ms) if best_lay_natpipe_recs else joint_best

    # [7] Exp 3: Tuner Funnel, Convergence Curves, Wall-Clock Time & Reuse-R Lower Envelope
    if do_oracle:
        tuner_study = _run_tuner_study(
            all_tma_by_tile, evaluator, max_stages=max_stages, budgets=(1, 2, 4, 6, 8, 12, 16)
        )
        all_r_recs = list({r.ir_sha256: r for r in (native_recs + list(tuner_study["oracle_records"]))}.values())
    else:
        naive_cartesian = sum(len(lps) * max_stages * 2 * 3 * 2 for _, lps in all_tma_by_tile.values())
        pool = build_conditional_joint_pool(
            all_tma_by_tile, H100_SPEC, max_stages=max_stages, include_native=True, include_ws_profiles=False
        )
        obs_recs = list({
            r.ir_sha256: r
            for r in (native_recs + pf_recs + lo_natpipe_recs + lf_lppipe_recs + best_lay_natpipe_recs + list(joint_res.measured))
        }.values())
        best_obs = min((r.t_call_ms for r in obs_recs), default=joint_best.t_call_ms)
        lp_time = sum(evaluator._compile_cache[_plan_cache_key(r.plan)][3] for r in joint_res.measured if _plan_cache_key(r.plan) in evaluator._compile_cache)
        lp_bench = sum(evaluator._bench_cache[r.ir_sha256][4] for r in joint_res.measured if r.ir_sha256 in evaluator._bench_cache)
        tuner_study = {
            "oracle_ms": round(best_obs, 5),
            "oracle_records": obs_recs,
            "funnel": {
                "naive_cartesian": naive_cartesian,
                "after_4_hard_gates": len(pool),
                "unique_ir_oracle": len(obs_recs),
                "compiled_full": len(joint_res.measured) + joint_res.pruned_by_ptxas,
                "pruned_by_ptxas": joint_res.pruned_by_ptxas,
                "deduped_ir": joint_res.deduped_ir,
                "gpu_measured": len(joint_res.measured),
                "oracle_time_s": 0.0,
                "laypipe_time_s": round(lp_time + lp_bench, 2),
                "speedup_vs_oracle_time": 0.0,
                "exhaustive_oracle_run": False,
            },
            "convergence": {
                "16": {
                    "laypipe_full_ms": round(joint_best.t_call_ms, 5),
                    "regret_pct": round((joint_best.t_call_ms - best_obs) / max(1e-9, best_obs) * 100.0, 3),
                }
            },
        }
        all_r_recs = obs_recs
    pw_r = build_piecewise_r_schedule(all_r_recs)

    def _p(label: str, rec: TuneRecord | None) -> None:
        if rec is None:
            print(f"  {label:<28}: N/A")
            return
        l = rec.ledger
        tf = flops / (max(1e-9, rec.t_call_ms) * 1e9)
        print(
            f"  {label:<28}: {rec.t_call_ms:7.4f}ms ({tf:6.1f} TF) | r={l.regs_per_thread:3d} sp={l.spill_bytes:4d}B "
            f"sm={l.smem_bytes//1024:3d}K cta={l.cta_per_sm} shfl={l.shfl_count:2d} | {rec.plan.tile} {rec.plan.tag[:38]}"
        )

    _p("[1] Native TL Best (SS+RS)", native_best)
    _p("[2] Pipeline-First", pipeline_first_best)
    _p("[3] LayOnly + Native Pipe", layout_only_natpipe_best)
    _p("[4] BestLay + Native Pipe", best_lay_natpipe)
    _p("[5] Layout-First (LP Pipe)", layout_first_best)
    _p("[6] Alternating CD", alt_cd_best)
    _p("[7] LayPipe Full Joint", joint_best)
    f = tuner_study["funnel"]
    print(
        f"  >>> Speedup: vs Native={native_best.t_call_ms/joint_best.t_call_ms:.3f}x | "
        f"vs LayOnly+NatPipe={layout_only_natpipe_best.t_call_ms/joint_best.t_call_ms:.3f}x | "
        f"vs BestLay+NatPipe={best_lay_natpipe.t_call_ms/joint_best.t_call_ms:.3f}x | "
        f"vs AltCD={alt_cd_best.t_call_ms/joint_best.t_call_ms:.3f}x"
    )
    print(
        f"  >>> Tuner: Naive={f['naive_cartesian']} -> Gates={f['after_4_hard_gates']} -> Uniq={f['unique_ir_oracle']} "
        f"-> Meas={f['gpu_measured']} (ptxas_pruned={f['pruned_by_ptxas']}) | "
        f"Time: {f['oracle_time_s']:.1f}s -> {f['laypipe_time_s']:.1f}s ({f['speedup_vs_oracle_time']:.2f}x) | "
        f"Regret@16={tuner_study['convergence']['16']['regret_pct']:.2f}%"
    )

    return {
        "id": short_id,
        "name": name,
        "flops": flops,
        "native_tl": _pack_record(native_best, flops),
        "pipeline_first": _pack_record(pipeline_first_best, flops),
        "layout_only_natpipe": _pack_record(layout_only_natpipe_best, flops),
        "best_lay_natpipe": _pack_record(best_lay_natpipe, flops),
        "layout_first": _pack_record(layout_first_best, flops),
        "alternating_cd": _pack_record(alt_cd_best, flops),
        "laypipe_joint": _pack_record(joint_best, flops),
        "speedup_vs_native": round(native_best.t_call_ms / joint_best.t_call_ms, 4),
        "speedup_vs_layonly_natpipe": round(layout_only_natpipe_best.t_call_ms / joint_best.t_call_ms, 4),
        "speedup_vs_bestlay_natpipe": round(best_lay_natpipe.t_call_ms / joint_best.t_call_ms, 4),
        "speedup_vs_pipe_first": round(pipeline_first_best.t_call_ms / joint_best.t_call_ms, 4),
        "speedup_vs_alt_cd": round(alt_cd_best.t_call_ms / joint_best.t_call_ms, 4),
        "funnel": tuner_study["funnel"],
        "oracle_ms": tuner_study["oracle_ms"],
        "convergence": tuner_study["convergence"],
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


def _eval_native_rs_records(
    rs_pfs: list[tuple[dict[str, int], Any]],
    bench_fn: Callable[[Any, JointPlan], tuple[float, float, float, bool]],
    *,
    max_stages: int,
    static_weights: tuple[str, ...] = (),
) -> list[TuneRecord]:
    """Sweep Native TileLang RS buffer-hierarchy kernels across all tiles x stages x WS."""
    recs: list[TuneRecord] = []
    for td, pf in rs_pfs:
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(
                    td, LayoutPlan("native_equivalent", native_equivalent=True),
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws),
                    tag=f"native_rs_s{stg}_ws{int(ws)}",
                )
                try:
                    art = tl_lower_and_compile(pf, jp, static_weights=static_weights, arch=H100_SPEC, extract_ptx=True)
                    tc, tp, err, ok = bench_fn(art, jp)
                    if ok:
                        recs.append(TuneRecord(jp, art.ledger, art.ir_sha256, tc, tp, err, art))
                except Exception:
                    continue
    return recs


# ---------------------------------------------------------------------------
# 5. Ten Paper-Grade Workloads (Expanded Full Tile Spaces + Native SS/RS)
# ---------------------------------------------------------------------------

def eval_marlin() -> dict[str, Any]:
    M, N, K = 1024, 4096, 4096
    tile_configs = [(64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_marlin_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        if "Wq_t" in art.repack_fns:
            wq_in = art.repack_fns["Wq_t"](Wq)
            t_prep = bench_ms(lambda: art.repack_fns["Wq_t"](Wq), warmup=2, rep=10)
        else:
            t_prep, wq_in = 0.0, Wq
        Y.fill_(float("nan"))
        art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        err = (Y - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, wq_in, S, Y)), t_prep, err, True

    return run_tilelang_workload(
        "marlin", "Marlin W8A16 (1024x4096x4096)", 2.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench), max_stages=4, joint_budget=16,
    )


def eval_llama3_ffn() -> dict[str, Any]:
    M, N, K = 256, 14336, 4096
    tile_configs = [(64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (X[:64].float() @ (Wq[:, :64].float() * S[:64].float()[None, :])).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_marlin_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, [p for p in plans if is_all_g2s_tma_layout(g, p)])

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        if "Wq_t" in art.repack_fns:
            wq_in = art.repack_fns["Wq_t"](Wq)
            t_prep = bench_ms(lambda: art.repack_fns["Wq_t"](Wq), warmup=2, rep=10)
        else:
            t_prep, wq_in = 0.0, Wq
        Y.fill_(float("nan"))
        art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, wq_in, S, Y)), t_prep, err, True

    return run_tilelang_workload(
        "llama3_ffn", "Llama3-70B FFN (256x14336x4096)", 2.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench), max_stages=4, joint_budget=16,
    )


def eval_w8a16_swiglu() -> dict[str, Any]:
    M, N, K = 1024, 4096, 4096
    tile_configs = [(64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(1)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wgq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Wuq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Sg = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Su = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    cg_r = X[:64].float() @ (Wgq[:, :64].float() * Sg[:64].float()[None, :])
    cu_r = X[:64].float() @ (Wuq[:, :64].float() * Su[:64].float()[None, :])
    ref = (torch.nn.functional.silu(cg_r) * cu_r).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_w8a16_swiglu_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, [p for p in plans if is_all_g2s_tma_layout(g, p)])

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        t_prep = 0.0
        wg_in, wu_in = Wgq, Wuq
        if "Wgq_t" in art.repack_fns:
            wg_in = art.repack_fns["Wgq_t"](Wgq)
            t_prep += bench_ms(lambda: art.repack_fns["Wgq_t"](Wgq), warmup=2, rep=10)
        if "Wuq_t" in art.repack_fns:
            wu_in = art.repack_fns["Wuq_t"](Wuq)
            t_prep += bench_ms(lambda: art.repack_fns["Wuq_t"](Wuq), warmup=2, rep=10)
        Y.fill_(float("nan"))
        art.kernel(X, wg_in, Sg, wu_in, Su, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.1:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, wg_in, Sg, wu_in, Su, Y)), t_prep, err, True

    return run_tilelang_workload(
        "w8a16_swiglu", "W8A16 SwiGLU (1024x4096x4096)", 4.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench), max_stages=4, joint_budget=28,
    )


def eval_gated_gemm() -> dict[str, Any]:
    M, N, K = 2048, 4096, 4096
    tile_configs = [(64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.1
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = ((X[:64].float() * G[:, :64].float().t()) @ W[:, :64].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    rs_pfs = []
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_gated_gemm_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, static_weights=("G_t",), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)
        rs_pfs.append(({"BM": BM, "BN": BN, "BK": BK, "threads": threads}, _make_gated_gemm_rs_pf(M, N, K, BM, BN, BK, threads)))

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("G_t",), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        if "G_t" in art.repack_fns:
            g_in = art.repack_fns["G_t"](G)
            t_prep = bench_ms(lambda: art.repack_fns["G_t"](G), warmup=2, rep=10)
        else:
            t_prep, g_in = 0.0, G
        Y.fill_(float("nan"))
        art.kernel(X, g_in, W, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, g_in, W, Y)), t_prep, err, True

    extra_rs = _eval_native_rs_records(rs_pfs, _bench, max_stages=4, static_weights=("G_t",))
    return run_tilelang_workload(
        "gated_gemm", "Gated GEMM (2048x4096x4096)", 2.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench),
        extra_native_records=extra_rs, max_stages=4, joint_budget=16,
    )


def eval_fp8_vtrans() -> dict[str, Any]:
    M, N, K = 2048, 4096, 4096
    tile_configs = [
        (64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128),
        (128, 128, 64, 256), (128, 128, 128, 256),
    ]
    torch.manual_seed(7)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1).to(torch.float8_e4m3fn)
    V = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1).to(torch.float8_e4m3fn)
    C = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (A[:64].float() @ V[:, :64].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_fp8_vtrans_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        C.fill_(float("nan"))
        art.kernel(A, V, C)
        torch.cuda.synchronize()
        err = (C[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.1:
            return 1e9, 0.0, err, False
        return bench_ms(lambda: art.kernel(A, V, C)), 0.0, err, True

    return run_tilelang_workload(
        "fp8_vtrans", "FP8 VTrans R=1 (2048x4096x4096)", 2.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench), max_stages=4, joint_budget=28,
    )


def eval_fp8_dual_out() -> dict[str, Any]:
    M, N, K = 2048, 4096, 4096
    tile_configs = [(64, 64, 128, 128), (64, 128, 128, 128), (128, 64, 128, 128), (128, 128, 128, 256)]
    torch.manual_seed(7)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V1 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V2 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    C1 = torch.empty((M, N), device="cuda", dtype=torch.float16)
    C2 = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref1 = (A[:64].float() @ V1[:, :64].float()).to(torch.float16)
    ref2 = (A[:64].float() @ V2[:, :64].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_fp8_dual_out_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, [p for p in plans if is_all_g2s_tma_layout(g, p)])

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        C1.fill_(float("nan"))
        C2.fill_(float("nan"))
        art.kernel(A, V1, V2, C1, C2)
        torch.cuda.synchronize()
        err = max((C1[:64, :64] - ref1).abs().max().item(), (C2[:64, :64] - ref2).abs().max().item())
        if not math.isfinite(err) or err > 0.1:
            return 1e9, 0.0, err, False
        return bench_ms(lambda: art.kernel(A, V1, V2, C1, C2)), 0.0, err, True

    return run_tilelang_workload(
        "fp8_dual_out", "FP8 Dual-Out R=1 (2048x4096x4096)", 4.0 * M * N * K,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench), max_stages=4, joint_budget=16,
    )


def eval_two_gemm() -> dict[str, Any]:
    BATCH, STEPS, M, N, K = 512, 16, 128, 128, 64
    torch.manual_seed(2)
    A = torch.randn(BATCH, STEPS, M, K, device="cuda", dtype=torch.float16) * 0.1
    B = torch.randn(BATCH, STEPS, K, N, device="cuda", dtype=torch.float16) * 0.1
    D = torch.randn(BATCH, STEPS, M, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty((BATCH, N, N), device="cuda", dtype=torch.float16)
    ref = torch.zeros((1, N, N), device="cuda", dtype=torch.float32)
    for t in range(STEPS):
        s_ref = torch.relu(A[0, t].float() @ B[0, t].float()).to(torch.float16).float()
        ref[0] += s_ref.t() @ D[0, t].float()
    ref = ref.to(torch.float16)

    pfs, graph_by_tile = {}, {}
    for threads in (128, 256):
        tkey = (("threads", threads),)
        pf = _make_two_gemm_pf(BATCH, STEPS, M, N, K, threads)
        g = tl_extract_graph(pf, arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        Y.fill_(float("nan"))
        art.kernel(A, B, D, Y)
        torch.cuda.synchronize()
        err = (Y[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, 0.0, err, False
        return bench_ms(lambda: art.kernel(A, B, D, Y)), 0.0, err, True

    flops = float(BATCH * STEPS * (2 * M * N * K + 2 * N * N * M))
    ev = TimedWorkloadEvaluator(_compile, _bench)
    res = run_tilelang_workload(
        "two_gemm", "Two-GEMM Chained R=1 (512x16)", flops,
        graph_by_tile, ev, max_stages=3, joint_budget=16,
    )
    # Also save explicit 2x2 discrete Nash spill matrix (128t vs 256t x Native vs Dual-RS)
    nash = {}
    for th in (128, 256):
        g, lps = graph_by_tile[(("threads", th),)]
        dual_lp = [p for p in lps if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)][0]
        r_nat = ev.eval_record(JointPlan({"threads": th}, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=2, num_warps=th // 32, warp_specialize=True)))
        r_dual = ev.eval_record(JointPlan({"threads": th}, dual_lp, PipelinePlan(num_stages=2, num_warps=th // 32, warp_specialize=True)))
        nash[f"t{th}"] = {
            "native": _pack_record(r_nat, flops),
            "dual_rs": _pack_record(r_dual, flops),
        }
    res["nash_2x2"] = nash
    return res


def eval_fp8_fa_vt() -> dict[str, Any]:
    B, H, S, D = 16, 64, 4096, 128
    tile_configs = [(64, 64, 128), (64, 128, 128)]
    torch.manual_seed(0)
    Q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    K = (torch.randn(B, S, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    VT = K.transpose(-1, -2).contiguous()
    O = torch.empty((B, H, D), device="cuda", dtype=torch.float16)
    ref = (torch.softmax((Q[:1].float() @ K[:1].float().transpose(-1, -2)) / math.sqrt(D), dim=-1) @ K[:1].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    rs_pfs = []
    for BM, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("threads", threads))
        pf = _make_fp8_fa_pf(B, H, S, D, BM, BK, threads)
        g = tl_extract_graph(pf, static_weights=("VT_t",), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pk_p = [p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s_tma_layout(g, p)][:2]
        non_p = [p for p in plans if not any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s_tma_layout(g, p)][:2]
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, pk_p + non_p)
        rs_pfs.append(({"BM": BM, "BK": BK, "threads": threads}, _make_fp8_fa_rs_pf(B, H, S, D, BM, BK, threads)))

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("VT_t",), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        if "VT_t" in art.repack_fns:
            vt_in = art.repack_fns["VT_t"](VT)
            t_prep = bench_ms(lambda: art.repack_fns["VT_t"](VT), warmup=2, rep=10)
        else:
            t_prep, vt_in = 0.0, VT
        O.fill_(float("nan"))
        art.kernel(Q, K, vt_in, O)
        torch.cuda.synchronize()
        err = (O[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(Q, K, vt_in, O)), t_prep, err, True

    extra_rs = _eval_native_rs_records(rs_pfs, _bench, max_stages=4, static_weights=("VT_t",))
    flops = float(B * 4 * H * S * D)
    return run_tilelang_workload(
        "fp8_fa_vt", "FP8 FA VT:(D,S) (16x64x4096x128)", flops,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench),
        extra_native_records=extra_rs, max_stages=4, joint_budget=28,
    )


def eval_fp8_fa_online_v() -> dict[str, Any]:
    B, H, S, D = 32, 64, 4096, 128
    tile_configs = [(64, 64, 128), (64, 128, 128)]
    torch.manual_seed(0)
    Q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    K = (torch.randn(B, S, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V = (torch.randn(B, S, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    O = torch.empty((B, H, D), device="cuda", dtype=torch.float16)
    ref = (torch.softmax((Q[:1].float() @ K[:1].float().transpose(-1, -2)) / math.sqrt(D), dim=-1) @ V[:1].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    rs_pfs = []
    for BM, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("threads", threads))
        pf = _make_fp8_fa_online_v_pf(B, H, S, D, BM, BK, threads)
        g = tl_extract_graph(pf, arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, [p for p in plans if is_all_g2s_tma_layout(g, p)][:3])
        rs_pfs.append(({"BM": BM, "BK": BK, "threads": threads}, _make_fp8_fa_online_v_rs_pf(B, H, S, D, BM, BK, threads)))

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        O.fill_(float("nan"))
        art.kernel(Q, K, V, O)
        torch.cuda.synchronize()
        err = (O[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.1:
            return 1e9, 0.0, err, False
        return bench_ms(lambda: art.kernel(Q, K, V, O)), 0.0, err, True

    extra_rs = _eval_native_rs_records(rs_pfs, _bench, max_stages=3)
    flops = float(B * 4 * H * S * D)
    return run_tilelang_workload(
        "fp8_fa_online_v", "FP8 FA V:(S,D) R=1 (32x64x4096)", flops,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench),
        extra_native_records=extra_rs, max_stages=3, joint_budget=16,
    )


def eval_deepseek_mla() -> dict[str, Any]:
    B, H, S, D, D_pe, BM, BK = 32, 128, 4096, 512, 64, 64, 64
    thread_opts = (128, 256)
    torch.manual_seed(0)
    Q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.12).to(torch.float8_e4m3fn)
    Qpe = (torch.randn(B, H, D_pe, device="cuda", dtype=torch.float16) * 0.12).to(torch.float8_e4m3fn)
    K = (torch.randn(B, S, D, device="cuda", dtype=torch.float16) * 0.12).to(torch.float8_e4m3fn)
    Kpe = (torch.randn(B, S, D_pe, device="cuda", dtype=torch.float16) * 0.12).to(torch.float8_e4m3fn)
    VT = K.transpose(-1, -2).contiguous()
    O = torch.empty((B, H, D), device="cuda", dtype=torch.float16)
    ref = (torch.softmax((Q[:1].float() @ K[:1].float().transpose(-1, -2) + Qpe[:1].float() @ Kpe[:1].float().transpose(-1, -2)) / math.sqrt(D + D_pe), dim=-1) @ K[:1].float()).to(torch.float16)

    pfs, graph_by_tile = {}, {}
    rs_pfs = []
    for th in thread_opts:
        tkey = (("BK", BK), ("BM", BM), ("threads", th))
        pf = _make_fp8_mla_pf(B, H, S, D, D_pe, BM, BK, th)
        g = tl_extract_graph(pf, static_weights=("VT_t",), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pk = [p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s_tma_layout(g, p)][:2]
        non = [p for p in plans if not any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s_tma_layout(g, p)][:1]
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, pk + non)
        rs_pfs.append(({"BM": BM, "BK": BK, "threads": th}, _make_fp8_mla_rs_pf(B, H, S, D, D_pe, BM, BK, th)))

    def _compile(jp: JointPlan):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("VT_t",), arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        if "VT_t" in art.repack_fns:
            vt_in = art.repack_fns["VT_t"](VT)
            t_prep = bench_ms(lambda: art.repack_fns["VT_t"](VT), warmup=2, rep=10)
        else:
            t_prep, vt_in = 0.0, VT
        O.fill_(float("nan"))
        art.kernel(Q, Qpe, K, Kpe, vt_in, O)
        torch.cuda.synchronize()
        err = (O[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.1:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(Q, Qpe, K, Kpe, vt_in, O)), t_prep, err, True

    extra_rs = _eval_native_rs_records(rs_pfs, _bench, max_stages=3, static_weights=("VT_t",))
    flops = float(B * 2 * H * S * (2 * D + D_pe))
    return run_tilelang_workload(
        "deepseek_mla", "DeepSeek-V3 FP8 MLA (D=512, Dpe=64)", flops,
        graph_by_tile, TimedWorkloadEvaluator(_compile, _bench),
        extra_native_records=extra_rs, max_stages=3, joint_budget=16,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-Grade H100 TileLang Evaluation Suite")
    all_w = [
        "marlin", "llama3_ffn", "w8a16_swiglu", "gated_gemm",
        "fp8_vtrans", "fp8_dual_out", "two_gemm",
        "fp8_fa_vt", "fp8_fa_online_v", "deepseek_mla",
    ]
    parser.add_argument("--workloads", nargs="+", default=all_w, choices=all_w)
    parser.add_argument(
        "--oracle-workloads", nargs="*", default=None, choices=all_w,
        help="Subset of workloads to run exhaustive nvcc Oracle convergence study on (default: all).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip workloads already saved in --save-json.")
    parser.add_argument("--save-json", type=str, default="results/H100/h100_tilelang_eval.json")
    args = parser.parse_args()
    global _ORACLE_IDS
    _ORACLE_IDS = set(args.oracle_workloads) if args.oracle_workloads is not None else None

    dispatch = {
        "marlin": eval_marlin,
        "llama3_ffn": eval_llama3_ffn,
        "w8a16_swiglu": eval_w8a16_swiglu,
        "gated_gemm": eval_gated_gemm,
        "fp8_vtrans": eval_fp8_vtrans,
        "fp8_dual_out": eval_fp8_dual_out,
        "two_gemm": eval_two_gemm,
        "fp8_fa_vt": eval_fp8_fa_vt,
        "fp8_fa_online_v": eval_fp8_fa_online_v,
        "deepseek_mla": eval_deepseek_mla,
    }
    print(f"H100 TileLang Paper Eval | GPU: {torch.cuda.get_device_name(0)} | Oracle subset: {_ORACLE_IDS or 'ALL'}")
    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    results: list[dict[str, Any]] = []
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and os.path.exists(args.save_json):
        prev = json.load(open(args.save_json, encoding="utf-8"))
        for item in prev.get("workloads", []):
            done_by_id[item["id"]] = item
    for w in args.workloads:
        if w in done_by_id:
            print(f"[RESUME] Keeping cached result for {w}")
            results.append(done_by_id[w])
        else:
            results.append(dispatch[w]())
        with open(args.save_json, "w", encoding="utf-8") as fp:
            json.dump({"gpu": torch.cuda.get_device_name(0), "backend": "tilelang", "workloads": results}, fp, indent=2)

    # Print final summary table
    print("\n" + "#" * 130)
    print(f"{'Workload':<36} | {'Native':>8} | {'Pipe1st':>8} | {'Lay+NatP':>8} | {'BLay+NP':>8} | {'AltCD':>8} | {'LP Joint':>8} | {'vsNat':>6} | {'vsL+NP':>6} | {'Regret':>6}")
    print("-" * 130)
    g_nat, g_lnp, g_bnp = 1.0, 1.0, 1.0
    for r in results:
        n = r["native_tl"]["ms"]
        p = r["pipeline_first"]["ms"]
        lnp = r["layout_only_natpipe"]["ms"]
        bnp = r["best_lay_natpipe"]["ms"]
        acd = r["alternating_cd"]["ms"]
        j = r["laypipe_joint"]["ms"]
        reg = r["convergence"]["16"]["regret_pct"]
        g_nat *= n / j
        g_lnp *= lnp / j
        g_bnp *= bnp / j
        print(
            f"{r['name'][:36]:<36} | {n:7.4f} | {p:7.4f} | {lnp:7.4f} | {bnp:7.4f} | {acd:7.4f} | {j:7.4f} | "
            f"{n/j:5.2f}x | {lnp/j:5.2f}x | {reg:5.2f}%"
        )
    k = len(results)
    print("-" * 130)
    print(f"GEOMEAN ({k} workloads): vs Native={g_nat**(1/k):.3f}x | vs LayOnly+NatPipe={g_lnp**(1/k):.3f}x | vs BestLay+NatPipe={g_bnp**(1/k):.3f}x")

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "backend": "tilelang",
        "workloads": results,
    }
    with open(args.save_json, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"Saved TileLang evaluation JSON -> {args.save_json}")


if __name__ == "__main__":
    main()
