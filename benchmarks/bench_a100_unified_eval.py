"""Unified A100 (SM80) Paper-Grade Evaluation (`benchmarks/bench_a100_unified_eval.py`).

Evaluates the latest upgraded LayPipe system (TileLang + Triton/Gluon backends) under `A100_SPEC`
(`sm_80`, `mma.sync`, `cp.async`, 163KB SMEM cap, 83KB 2-CTA occupancy cliff) on curated mainstream LLM
workloads and shapes across the EXACT same 3-way comparison as `bench_h100_unified_eval.py`:
  [1] Native Best            : Strongest native TileLang (SS + RS, tiles x s=2..4, cp.async)
                               or native pointer-based Triton (`@triton.jit`, tiles x s=2..4 x nw={4,8})
  [1b] Pipeline-First        : Lock Native best `(tile*, stages*, nw*)`, sweep LayPipe All-G2S Pareto layouts
  [2] Layout-Only + NatPipe  : Strictly decoupled 2-stage:
                                 (a) Tune (tile, layout) via LayPipe Layout-Only under default 1G s=2
                                 (b) Lock (tile_L*, layout_L*) and sweep ONLY native symmetric 1G
                                     pipeline pass (s=2..max, zero Early-Slot Reuse / Sub-K / 1G last_use)
  [3] LayPipe Full Joint     : Complete upgraded A100 LayPipe joint co-tuning of Tile x Layout x Pipeline
                               (Ampere FIFO Early-Slot Reuse `(V_early=S-1, V_non_early=S)`, LHS/RHS Sub-K,
                                1G `last_use` prefetch, Causal Mask Peeling, GF(2) 128b swizzle,
                                PrepackHBM, Dual-RS, Paired-K, W4A16 g=128 group-wise dequant)

Timing Discipline (Gold-Standard A100 Protocol):
  - 300ms continuous kernel self-warm (stabilizes A100 SM clock to steady 1380-1410 MHz, eliminating 1.22x drift)
  - 256MB L2-flushed median timing via `triton.testing.do_bench(..., return_mode="median")`
  - 15-retry exclusive-GPU `nvidia-smi` foreign-PID guard + per-measurement SM clock logging (`clk_mhz`)

Usage on an A100 machine:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=".:/path/to/tilelang" python -u benchmarks/bench_a100_unified_eval.py \
      --save-json results/A100/a100_unified_eval.json

Supports `--backends tilelang triton`, `--workloads ...`, `--curated`, `--resume`, and `--smoke`.
"""

import argparse
import json
import math
import os
import subprocess
import time
from typing import Any, Callable

import torch
import tilelang.language as T
import triton
import triton.language as tl

from benchmarks.bench_a100_joint_ablation import _make_marlin_pf
from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    int8_fa_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
)
from benchmarks.bench_joint_ablation import (
    _make_gated_gemm_pf,
    _make_two_gemm_pf,
)
from benchmarks.eval_h100_tilelang import _make_gated_gemm_rs_pf
from benchmarks.bench_h100_unified_eval import (
    _make_marlin_w4_g128_pf,
    _make_w4a16_swiglu_pf,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import A100_SPEC, JointPlan, LayoutPlan, PipelinePlan, resource_key
from laypipe.core.tuner import layout_family_tag, pipeline_mode_tag, ptxas_guided_tune
from laypipe.runtime.cache import StaticWeightCache
from laypipe.runtime.repack import _pack_subbyte_last_dim


# ---------------------------------------------------------------------------
# Gold-Standard A100 Timing (1410 MHz Clock-Stabilized + 256MB L2 Flush + Guard)
# ---------------------------------------------------------------------------

_PHYS_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
_LAST_CLOCK_MHZ: int = 0
_CONTENTION_EVENTS: int = 0


def _query_sm_clock_mhz() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits", "-i", _PHYS_GPU_ID],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def _other_gpu_pids() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i", _PHYS_GPU_ID],
            text=True,
            timeout=5,
        ).strip()
        me = os.getpid()
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit() and int(x.strip()) != me]
    except Exception:
        return []


def last_clock_mhz() -> int:
    return _LAST_CLOCK_MHZ


def bench_ms_a100(fn: Callable[[], Any], *, warmup: int = 60, rep: int = 120, smoke: bool = False) -> float:
    """Self-warmed (300ms -> steady 1380-1410 MHz), 256MB L2-flushed median latency via
    `triton.testing.do_bench`, guarded against foreign processes on the active physical GPU.
    """
    global _LAST_CLOCK_MHZ, _CONTENTION_EVENTS
    if smoke:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        _LAST_CLOCK_MHZ = _query_sm_clock_mhz()
        return float(s.elapsed_time(e))

    w_ms = max(60, int(warmup))
    r_ms = max(120, int(rep))
    for attempt in range(15):
        others_pre = _other_gpu_pids()
        if others_pre:
            _CONTENTION_EVENTS += 1
            if attempt in (0, 5, 14):
                print(
                    f"  [WARN][GPU {_PHYS_GPU_ID} CONTENTION] External PIDs before bench: "
                    f"{others_pre} (attempt {attempt + 1}/15)",
                    flush=True,
                )
            time.sleep(2.0)
            continue
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.30:
            fn()
        torch.cuda.synchronize()
        ms = float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median"))
        clk = _query_sm_clock_mhz()
        others_post = _other_gpu_pids()
        if others_post:
            _CONTENTION_EVENTS += 1
            print(
                f"  [WARN][GPU {_PHYS_GPU_ID} CONTENTION] External PIDs during bench: "
                f"{others_post} (attempt {attempt + 1})",
                flush=True,
            )
            time.sleep(2.0)
            continue
        _LAST_CLOCK_MHZ = clk
        return ms
    _LAST_CLOCK_MHZ = _query_sm_clock_mhz()
    return float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median"))


# ---------------------------------------------------------------------------
# A100 TileLang Kernel Builders (SM80 `mma.sync` + `cp.async`)
# ---------------------------------------------------------------------------

def _make_swiglu_int8_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), "int8"),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), "int8"),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wgq_s = T.alloc_shared((BK, BN), "int8")
            Wuq_s = T.alloc_shared((BK, BN), "int8")
            Wg_f = T.alloc_fragment((BK, BN), "float16")
            Wu_f = T.alloc_fragment((BK, BN), "float16")
            Wg_s = T.alloc_shared((BK, BN), "float16")
            Wu_s = T.alloc_shared((BK, BN), "float16")
            Sg_f = T.alloc_fragment((BN,), "float16")
            Su_f = T.alloc_fragment((BN,), "float16")
            Cg_f = T.alloc_fragment((BM, BN), "float32")
            Cu_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(Sg_t[bx * BN:(bx + 1) * BN], Sg_f)
            T.copy(Su_t[bx * BN:(bx + 1) * BN], Su_f)
            T.clear(Cg_f)
            T.clear(Cu_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wgq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wgq_s)
                T.copy(Wuq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wuq_s)
                for i, j in T.Parallel(BK, BN):
                    Wg_f[i, j] = T.Cast("float16", Wgq_s[i, j]) * Sg_f[j]
                T.copy(Wg_f, Wg_s)
                T.gemm(X_s, Wg_s, Cg_f)
                for i, j in T.Parallel(BK, BN):
                    Wu_f[i, j] = T.Cast("float16", Wuq_s[i, j]) * Su_f[j]
                T.copy(Wu_f, Wu_s)
                T.gemm(X_s, Wu_s, Cu_f)
            for i, j in T.Parallel(BM, BN):
                g_val = Cg_f[i, j]
                C_s[i, j] = T.Cast("float16", (g_val / (T.float32(1.0) + T.exp(-g_val))) * Cu_f[i, j])
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def _make_w8a16_qkv_int8_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_w8a16_qkv_int8_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "int8"),
        Sq_t: T.Tensor((N,), "float16"),
        Wk_t: T.Tensor((K, N), "int8"),
        Sk_t: T.Tensor((N,), "float16"),
        Wv_t: T.Tensor((K, N), "int8"),
        Sv_t: T.Tensor((N,), "float16"),
        Yq_t: T.Tensor((M, N), "float16"),
        Yk_t: T.Tensor((M, N), "float16"),
        Yv_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "int8")
            Wk_s = T.alloc_shared((BK, BN), "int8")
            Wv_s = T.alloc_shared((BK, BN), "int8")
            Wq_f = T.alloc_fragment((BK, BN), "float16")
            Wk_f = T.alloc_fragment((BK, BN), "float16")
            Wv_f = T.alloc_fragment((BK, BN), "float16")
            Wq_d = T.alloc_shared((BK, BN), "float16")
            Wk_d = T.alloc_shared((BK, BN), "float16")
            Wv_d = T.alloc_shared((BK, BN), "float16")
            Sq_f = T.alloc_fragment((BN,), "float16")
            Sk_f = T.alloc_fragment((BN,), "float16")
            Sv_f = T.alloc_fragment((BN,), "float16")
            Cq_f = T.alloc_fragment((BM, BN), "float32")
            Ck_f = T.alloc_fragment((BM, BN), "float32")
            Cv_f = T.alloc_fragment((BM, BN), "float32")
            Cq_s = T.alloc_shared((BM, BN), "float16")
            Ck_s = T.alloc_shared((BM, BN), "float16")
            Cv_s = T.alloc_shared((BM, BN), "float16")
            T.copy(Sq_t[bx * BN:(bx + 1) * BN], Sq_f)
            T.copy(Sk_t[bx * BN:(bx + 1) * BN], Sk_f)
            T.copy(Sv_t[bx * BN:(bx + 1) * BN], Sv_f)
            T.clear(Cq_f)
            T.clear(Ck_f)
            T.clear(Cv_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM, k * BK], X_s)
                T.copy(Wq_t[k * BK, bx * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    Wq_f[i, j] = T.cast(Wq_s[i, j], "float16") * Sq_f[j]
                T.copy(Wq_f, Wq_d)
                T.gemm(X_s, Wq_d, Cq_f)
                T.copy(Wk_t[k * BK, bx * BN], Wk_s)
                for i, j in T.Parallel(BK, BN):
                    Wk_f[i, j] = T.cast(Wk_s[i, j], "float16") * Sk_f[j]
                T.copy(Wk_f, Wk_d)
                T.gemm(X_s, Wk_d, Ck_f)
                T.copy(Wv_t[k * BK, bx * BN], Wv_s)
                for i, j in T.Parallel(BK, BN):
                    Wv_f[i, j] = T.cast(Wv_s[i, j], "float16") * Sv_f[j]
                T.copy(Wv_f, Wv_d)
                T.gemm(X_s, Wv_d, Cv_f)
            T.copy(Cq_f, Cq_s)
            T.copy(Cq_s, Yq_t[by * BM, bx * BN])
            T.copy(Ck_f, Ck_s)
            T.copy(Ck_s, Yk_t[by * BM, bx * BN])
            T.copy(Cv_f, Cv_s)
            T.copy(Cv_s, Yv_t[by * BM, bx * BN])

    return _tl_w8a16_qkv_int8_pf


def _make_fp16_fa_causal_a100_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def _tl_fp16_fa_causal_a100_pf(
        Q_t: T.Tensor((B, H, D), "float16"),
        K_t: T.Tensor((B, S, D), "float16"),
        V_t: T.Tensor((B, S, D), "float16"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            K_s = T.alloc_shared((BK, D), "float16")
            V_s = T.alloc_shared((BK, D), "float16")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.copy(V_t[by, k * BK, 0], V_s)
                T.gemm(acc_p, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_fp16_fa_causal_a100_pf


def _make_fp16_gqa_causal_pf(HQ: int, HKV: int, S: int, D: int, BM: int, BK: int, threads: int):
    gqa = HQ // HKV
    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def _tl_fp16_gqa_causal_pf(
        Q_t: T.Tensor((HQ, S, D), "float16"),
        K_t: T.Tensor((HKV, S, D), "float16"),
        V_t: T.Tensor((HKV, S, D), "float16"),
        O_t: T.Tensor((HQ, S, D), "float16"),
    ):
        with T.Kernel(S // BM, HQ, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            K_s = T.alloc_shared((BK, D), "float16")
            V_s = T.alloc_shared((BK, D), "float16")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by // gqa, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.copy(V_t[by // gqa, k * BK, 0], V_s)
                T.gemm(acc_p, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_fp16_gqa_causal_pf


def _make_deepseek_mla_shared_fp16_pf(B: int, H: int, S: int, D: int, Dpe: int, BM: int, BK: int, threads: int):
    sc = 1.4426950408889634 / math.sqrt(D + Dpe)

    @T.prim_func
    def _tl_mla_shared_fp16_pf(
        Q_t: T.Tensor((B, H, D), "float16"),
        Qpe_t: T.Tensor((B, H, Dpe), "float16"),
        C_t: T.Tensor((B, S, D), "float16"),
        Kpe_t: T.Tensor((B, S, Dpe), "float16"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            Qpe_s = T.alloc_shared((BM, Dpe), "float16")
            C_s = T.alloc_shared((BK, D), "float16")
            Kpe_s = T.alloc_shared((BK, Dpe), "float16")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.copy(Qpe_t[by, bx * BM, 0], Qpe_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(C_t[by, k * BK, 0], C_s)
                T.copy(Kpe_t[by, k * BK, 0], Kpe_s)
                T.gemm(Q_s, C_s, acc_s, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(Qpe_s, Kpe_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_i[i]) * sc)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_i[i]) * sc)
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.gemm(acc_p, C_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_mla_shared_fp16_pf


def _make_int8_fa_pf(B: int, H: int, S: int, D: int, BM: int, BN: int, threads: int, scale_val: float):
    @T.prim_func
    def main(
        Q_t: T.Tensor((B, H, D), "int8"),
        K_t: T.Tensor((B, S, D), "int8"),
        VT_t: T.Tensor((B, D, S), "int8"),
        Out_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "int8")
            K_s = T.alloc_shared((BN, D), "int8")
            VT_s = T.alloc_shared((D, BN), "int8")
            acc_s = T.alloc_fragment((BM, BN), "int32")
            acc_sf = T.alloc_fragment((BM, BN), "float32")
            S_s = T.alloc_shared((BM, BN), "int8")
            acc_o = T.alloc_fragment((BM, D), "int32")
            acc_of = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            row_sum = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM:(bx + 1) * BM, 0:D], Q_s)
            T.fill(m_i, -1e9)
            T.fill(l_i, 0.0)
            T.fill(acc_of, 0.0)
            for k in T.Pipelined(S // BN, num_stages=2):
                T.copy(K_t[by, k * BN:(k + 1) * BN, 0:D], K_s)
                T.copy(VT_t[by, 0:D, k * BN:(k + 1) * BN], VT_s)
                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m_i, m_prev)
                for i, j in T.Parallel(BM, BN):
                    acc_sf[i, j] = T.Cast("float32", acc_s[i, j]) * T.float32(scale_val)
                T.reduce_max(acc_sf, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BN):
                    acc_sf[i, j] = T.exp2(acc_sf[i, j] - m_i[i])
                T.reduce_sum(acc_sf, row_sum, dim=1)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + row_sum[i]
                for i, j in T.Parallel(BM, BN):
                    S_s[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] * m_scale[i]
                T.clear(acc_o)
                T.gemm(S_s, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
            for i, d in T.Parallel(BM, D):
                O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
            T.copy(O_s, Out_t[by, bx * BM:(bx + 1) * BM, 0:D])

    return main


def _make_int8_fa_v_sd_pf(B: int, H: int, S: int, D: int, BM: int, BN: int, threads: int, scale_val: float):
    @T.prim_func
    def main(
        Q_t: T.Tensor((B, H, D), "int8"),
        K_t: T.Tensor((B, S, D), "int8"),
        V_t: T.Tensor((B, S, D), "int8"),
        Out_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "int8")
            K_s = T.alloc_shared((BN, D), "int8")
            V_s = T.alloc_shared((BN, D), "int8")
            VT_s = T.alloc_shared((D, BN), "int8")
            acc_s = T.alloc_fragment((BM, BN), "int32")
            acc_sf = T.alloc_fragment((BM, BN), "float32")
            S_s = T.alloc_shared((BM, BN), "int8")
            acc_o = T.alloc_fragment((BM, D), "int32")
            acc_of = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            row_sum = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM:(bx + 1) * BM, 0:D], Q_s)
            T.fill(m_i, -1e9)
            T.fill(l_i, 0.0)
            T.fill(acc_of, 0.0)
            for k in T.Pipelined(S // BN, num_stages=2):
                T.copy(K_t[by, k * BN:(k + 1) * BN, 0:D], K_s)
                T.copy(V_t[by, k * BN:(k + 1) * BN, 0:D], V_s)
                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m_i, m_prev)
                for i, j in T.Parallel(BM, BN):
                    acc_sf[i, j] = T.Cast("float32", acc_s[i, j]) * T.float32(scale_val)
                T.reduce_max(acc_sf, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BN):
                    acc_sf[i, j] = T.exp2(acc_sf[i, j] - m_i[i])
                T.reduce_sum(acc_sf, row_sum, dim=1)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + row_sum[i]
                for i, j in T.Parallel(BM, BN):
                    S_s[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] * m_scale[i]
                for d, j in T.Parallel(D, BN):
                    VT_s[d, j] = V_s[j, d]
                T.clear(acc_o)
                T.gemm(S_s, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
            for i, d in T.Parallel(BM, D):
                O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
            T.copy(O_s, Out_t[by, bx * BM:(bx + 1) * BM, 0:D])

    return main


# ---------------------------------------------------------------------------
# A100 Pointer-Based Triton Kernels (SM80 `ampere.mma_v2` + `ampere.async_copy`)
# ---------------------------------------------------------------------------

@triton.jit
def _tr_w4_g128_ptr(
    X_ptr, Wq_ptr, S_ptr, Y_ptr, M_d, N_d, K_dim,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_np = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(0, K_dim, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X_ptr + offs_m[:, None] * K_dim + offs_k[None, :])
        wq = tl.load(Wq_ptr + offs_k[:, None] * (N_d // 2) + offs_np[None, :])
        w = tl.interleave((wq & 0x0F).to(tl.float16) - 8.0, ((wq >> 4) & 0x0F).to(tl.float16) - 8.0)
        s = tl.load(S_ptr + (k // G) * N_d + offs_n)
        acc = tl.dot(x, w * s[None, :], acc=acc)
    tl.store(Y_ptr + offs_m[:, None] * N_d + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _tr_w4a16_swiglu_ptr(
    X_ptr, Wg_ptr, Wu_ptr, Sg_ptr, Su_ptr, Y_ptr, M_d, N_d, K_dim,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_np = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    cg = tl.zeros([BM, BN], dtype=tl.float32)
    cu = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(0, K_dim, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X_ptr + offs_m[:, None] * K_dim + offs_k[None, :])
        wgq = tl.load(Wg_ptr + offs_k[:, None] * (N_d // 2) + offs_np[None, :])
        wg = tl.interleave((wgq & 0x0F).to(tl.float16) - 8.0, ((wgq >> 4) & 0x0F).to(tl.float16) - 8.0)
        sg = tl.load(Sg_ptr + (k // G) * N_d + offs_n)
        cg = tl.dot(x, wg * sg[None, :], acc=cg)
        wuq = tl.load(Wu_ptr + offs_k[:, None] * (N_d // 2) + offs_np[None, :])
        wu = tl.interleave((wuq & 0x0F).to(tl.float16) - 8.0, ((wuq >> 4) & 0x0F).to(tl.float16) - 8.0)
        su = tl.load(Su_ptr + (k // G) * N_d + offs_n)
        cu = tl.dot(x, wu * su[None, :], acc=cu)
    out = cg * tl.sigmoid(cg) * cu
    tl.store(Y_ptr + offs_m[:, None] * N_d + offs_n[None, :], out.to(tl.float16))


@triton.jit
def _tr_w8a16_qkv_int8_ptr(
    X_ptr, Wq_ptr, Wk_ptr, Wv_ptr, Sq_ptr, Sk_ptr, Sv_ptr,
    Yq_ptr, Yk_ptr, Yv_ptr, M_d, N_d, K_dim,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    sq = tl.load(Sq_ptr + offs_n)
    sk = tl.load(Sk_ptr + offs_n)
    sv = tl.load(Sv_ptr + offs_n)
    cq = tl.zeros([BM, BN], dtype=tl.float32)
    ck = tl.zeros([BM, BN], dtype=tl.float32)
    cv = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(0, K_dim, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X_ptr + offs_m[:, None] * K_dim + offs_k[None, :])
        wq = tl.load(Wq_ptr + offs_k[:, None] * N_d + offs_n[None, :]).to(tl.float16) * sq[None, :]
        cq = tl.dot(x, wq, acc=cq)
        wk = tl.load(Wk_ptr + offs_k[:, None] * N_d + offs_n[None, :]).to(tl.float16) * sk[None, :]
        ck = tl.dot(x, wk, acc=ck)
        wv = tl.load(Wv_ptr + offs_k[:, None] * N_d + offs_n[None, :]).to(tl.float16) * sv[None, :]
        cv = tl.dot(x, wv, acc=cv)
    tl.store(Yq_ptr + offs_m[:, None] * N_d + offs_n[None, :], cq.to(tl.float16))
    tl.store(Yk_ptr + offs_m[:, None] * N_d + offs_n[None, :], ck.to(tl.float16))
    tl.store(Yv_ptr + offs_m[:, None] * N_d + offs_n[None, :], cv.to(tl.float16))


@triton.jit
def _tr_two_gemm_ptr(
    A_ptr, B_ptr, D_ptr, Out_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr,
):
    bid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BN, BN), dtype=tl.float32)
    for s in range(0, STEPS):
        base_a = bid * STEPS * BM * BK + s * BM * BK
        base_b = bid * STEPS * BK * BN + s * BK * BN
        base_d = bid * STEPS * BM * BN + s * BM * BN
        a = tl.load(A_ptr + base_a + offs_m[:, None] * BK + offs_k[None, :])
        b = tl.load(B_ptr + base_b + offs_k[:, None] * BN + offs_n[None, :])
        d = tl.load(D_ptr + base_d + offs_m[:, None] * BN + offs_n[None, :])
        s_mat = tl.maximum(tl.dot(a, b), 0.0).to(tl.float16)
        acc = tl.dot(tl.trans(s_mat), d, acc=acc)
    tl.store(Out_ptr + bid * BN * BN + offs_n[:, None] * BN + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _tr_fp16_fa_causal_ptr(
    Q_ptr, K_ptr, V_ptr, O_ptr, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + pid_bh * S_len * D + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    k_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k in range(0, k_end, BN):
        offs_n = k + tl.arange(0, BN)
        k_t = tl.load(K_ptr + pid_bh * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k_t)) * SCALE
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(V_ptr + pid_bh * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_ij
    acc = acc / l_i[:, None]
    tl.store(O_ptr + pid_bh * S_len * D + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16))


@triton.jit
def _tr_fp16_gqa_causal_ptr(
    Q_ptr, K_ptr, V_ptr, O_ptr, S_len,
    GQA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bid = tl.program_id(1)
    kv_bid = bid // GQA
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + bid * S_len * D + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    k_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k in range(0, k_end, BN):
        offs_n = k + tl.arange(0, BN)
        k_t = tl.load(K_ptr + kv_bid * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k_t)) * SCALE
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(V_ptr + kv_bid * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_ij
    acc = acc / l_i[:, None]
    tl.store(O_ptr + bid * S_len * D + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16))


@triton.jit
def _tr_mla_shared_fp16_ptr(
    Q_ptr, Qpe_ptr, C_ptr, Kpe_ptr, O_ptr, H_len, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bid = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_p = tl.arange(0, DPE)
    q = tl.load(Q_ptr + bid * H_len * D + offs_m[:, None] * D + offs_d[None, :])
    qpe = tl.load(Qpe_ptr + bid * H_len * DPE + offs_m[:, None] * DPE + offs_p[None, :])
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    for k in range(0, S_len, BN):
        offs_n = k + tl.arange(0, BN)
        c = tl.load(C_ptr + bid * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        kpe = tl.load(Kpe_ptr + bid * S_len * DPE + offs_n[:, None] * DPE + offs_p[None, :])
        qk = tl.dot(q, tl.trans(c))
        qk = tl.dot(qpe, tl.trans(kpe), acc=qk)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), c)
    tl.store(O_ptr + bid * H_len * D + offs_m[:, None] * D + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_int8_fa_v_sd_ptr(
    Q_ptr, K_ptr, V_ptr, Out_ptr, S_LEN,
    Q_LEN: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SCALE_VAL: tl.constexpr,
):
    bx = tl.program_id(0)
    by = tl.program_id(1)
    offs_m = bx * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    q = tl.load(Q_ptr + by * Q_LEN * D + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    for k in range(0, S_LEN, BN):
        k_t = tl.load(K_ptr + by * S_LEN * D + (k + offs_n)[:, None] * D + offs_d[None, :])
        v_t = tl.load(V_ptr + by * S_LEN * D + (k + offs_n)[:, None] * D + offs_d[None, :])
        s_i32 = tl.dot(q, tl.trans(k_t), out_dtype=tl.int32)
        s_f = s_i32.to(tl.float32) * SCALE_VAL
        m_new = tl.maximum(m_i, tl.max(s_f, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s_f - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_i8 = (p * 127.0).to(tl.int8)
        o_i32 = tl.dot(p_i8, v_t, out_dtype=tl.int32)
        acc_o = acc_o * alpha[:, None] + o_i32.to(tl.float32)
    out = (acc_o / (l_i[:, None] * 127.0 + 1e-6)).to(tl.float16)
    tl.store(Out_ptr + by * Q_LEN * D + offs_m[:, None] * D + offs_d[None, :], out)


@triton.jit
def _tr_w8a8_swiglu_sq_ptr(
    X_ptr, Wg_ptr, Wu_ptr, Sx_ptr, Sg_ptr, Su_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sx = tl.load(Sx_ptr + pm)
    sg = tl.load(Sg_ptr + pn)
    su = tl.load(Su_ptr + pn)
    acc_g = tl.zeros((BM, BN), dtype=tl.int32)
    acc_u = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wg = tl.load(Wg_ptr + pk[:, None] * N + pn[None, :])
        wu = tl.load(Wu_ptr + pk[:, None] * N + pn[None, :])
        acc_g = tl.dot(x, wg, acc=acc_g)
        acc_u = tl.dot(x, wu, acc=acc_u)
    g = acc_g.to(tl.float32) * sx[:, None] * sg[None, :]
    u = acc_u.to(tl.float32) * sx[:, None] * su[None, :]
    y = (g * tl.sigmoid(g) * u).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], y)


def _make_w8a8_swiglu_sq_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_w8a8_swiglu_sq_pf(
        X: T.Tensor((M, K), "int8"),
        Wg: T.Tensor((K, N), "int8"),
        Wu: T.Tensor((K, N), "int8"),
        Sx: T.Tensor((M,), "float32"),
        Sg: T.Tensor((N,), "float32"),
        Su: T.Tensor((N,), "float32"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            Xs = T.alloc_shared((BM, BK), "int8")
            Wgs = T.alloc_shared((BK, BN), "int8")
            Wus = T.alloc_shared((BK, BN), "int8")
            Cg = T.alloc_fragment((BM, BN), "int32")
            Cu = T.alloc_fragment((BM, BN), "int32")
            sx_r = T.alloc_fragment((BM,), "float32")
            sg_r = T.alloc_fragment((BN,), "float32")
            su_r = T.alloc_fragment((BN,), "float32")
            Out = T.alloc_fragment((BM, BN), "float16")
            T.clear(Cg)
            T.clear(Cu)
            T.copy(Sx[by * BM], sx_r)
            T.copy(Sg[bx * BN], sg_r)
            T.copy(Su[bx * BN], su_r)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(X[by * BM, k * BK], Xs)
                T.copy(Wg[k * BK, bx * BN], Wgs)
                T.copy(Wu[k * BK, bx * BN], Wus)
                T.gemm(Xs, Wgs, Cg, policy=T.GemmWarpPolicy.Square)
                T.gemm(Xs, Wus, Cu, policy=T.GemmWarpPolicy.Square)
            for i, j in T.Parallel(BM, BN):
                gv = T.cast(Cg[i, j], "float32") * sx_r[i] * sg_r[j]
                uv = T.cast(Cu[i, j], "float32") * sx_r[i] * su_r[j]
                Out[i, j] = T.cast((gv / (1.0 + T.exp(-gv))) * uv, "float16")
            T.copy(Out, Y[by * BM, bx * BN])
    return _tl_w8a8_swiglu_sq_pf


def _make_deepseek_mla_prefill_fp16_pf(B: int, H: int, S: int, D: int, Dpe: int, BM: int, BK: int, threads: int):
    sc = (1.0 / math.sqrt(D + Dpe)) * 1.4426950408889634

    @T.prim_func
    def _tl_mla_prefill_fp16_pf(
        Q: T.Tensor((B, H, D), "float16"),
        Qpe: T.Tensor((B, H, Dpe), "float16"),
        K: T.Tensor((B, S, D), "float16"),
        Kpe: T.Tensor((B, S, Dpe), "float16"),
        V: T.Tensor((B, S, D), "float16"),
        O: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(T.ceildiv(H, BM), B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            Qp_s = T.alloc_shared((BM, Dpe), "float16")
            K_s = T.alloc_shared((BK, D), "float16")
            Kp_s = T.alloc_shared((BK, Dpe), "float16")
            V_s = T.alloc_shared((BK, D), "float16")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_cur = T.alloc_fragment((BM,), "float32")
            l_prev = T.alloc_fragment((BM,), "float32")
            r_sum = T.alloc_fragment((BM,), "float32")
            alpha = T.alloc_fragment((BM,), "float32")
            T.copy(Q[by, bx * BM : (bx + 1) * BM, :], Q_s)
            T.copy(Qpe[by, bx * BM : (bx + 1) * BM, :], Qp_s)
            T.fill(acc_o, 0.0)
            T.fill(m_prev, -1e9)
            T.fill(l_prev, 0.0)
            n_loop = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(n_loop, num_stages=2):
                T.copy(K[by, k * BK : (k + 1) * BK, :], K_s)
                T.copy(Kpe[by, k * BK : (k + 1) * BK, :], Kp_s)
                T.copy(V[by, k * BK : (k + 1) * BK, :], V_s)
                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(Qp_s, Kp_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1e9)
                T.reduce_max(acc_s, m_cur, dim=1)
                for i in T.Parallel(BM):
                    m_cur[i] = T.max(m_prev[i], m_cur[i])
                    alpha[i] = T.exp2(m_prev[i] - m_cur[i])
                    m_prev[i] = m_cur[i]
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_cur[i])
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.reduce_sum(acc_s, r_sum, dim=1)
                for i in T.Parallel(BM):
                    l_prev[i] = l_prev[i] * alpha[i] + r_sum[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * alpha[i]
                T.gemm(acc_p, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_prev[i]
            T.copy(acc_o, O[by, bx * BM : (bx + 1) * BM, :])
    return _tl_mla_prefill_fp16_pf


@triton.jit
def _tr_mla_prefill_fp16_ptr(
    Q_ptr, Qpe_ptr, K_ptr, Kpe_ptr, V_ptr, O_ptr, H_len, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, DPE)
    q = tl.load(Q_ptr + pid_b * H_len * D + offs_m[:, None] * D + offs_d[None, :])
    qpe = tl.load(Qpe_ptr + pid_b * H_len * DPE + offs_m[:, None] * DPE + offs_dp[None, :])
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    n_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k_start in range(0, n_end, BN):
        offs_n = k_start + tl.arange(0, BN)
        k = tl.load(K_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        kpe = tl.load(Kpe_ptr + pid_b * S_len * DPE + offs_n[:, None] * DPE + offs_dp[None, :])
        v = tl.load(V_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k))
        qk = tl.dot(qpe, tl.trans(kpe), acc=qk) * SCALE
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc=acc)
        m_i = m_new
    tl.store(O_ptr + pid_b * H_len * D + offs_m[:, None] * D + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


def _make_kv8_fa_causal_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    sc = (1.0 / math.sqrt(D)) * 1.4426950408889634

    @T.prim_func
    def _tl_kv8_fa_causal_pf(
        Q: T.Tensor((B, H, D), "float16"),
        Kq: T.Tensor((B, S, D), "int8"),
        Vq: T.Tensor((B, S, D), "int8"),
        Ks: T.Tensor((B, S), "float32"),
        Vs: T.Tensor((B, S), "float32"),
        O: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(T.ceildiv(H, BM), B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            Kq_s = T.alloc_shared((BK, D), "int8")
            Vq_s = T.alloc_shared((BK, D), "int8")
            Kf_r = T.alloc_fragment((BK, D), "float16")
            Vf_r = T.alloc_fragment((BK, D), "float16")
            ks_r = T.alloc_fragment((BK,), "float32")
            vs_r = T.alloc_fragment((BK,), "float32")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_cur = T.alloc_fragment((BM,), "float32")
            l_prev = T.alloc_fragment((BM,), "float32")
            r_sum = T.alloc_fragment((BM,), "float32")
            alpha = T.alloc_fragment((BM,), "float32")
            T.copy(Q[by, bx * BM : (bx + 1) * BM, :], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(m_prev, -1e9)
            T.fill(l_prev, 0.0)
            n_loop = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(n_loop, num_stages=2):
                T.copy(Kq[by, k * BK : (k + 1) * BK, :], Kq_s)
                T.copy(Vq[by, k * BK : (k + 1) * BK, :], Vq_s)
                T.copy(Ks[by, k * BK : (k + 1) * BK], ks_r)
                T.copy(Vs[by, k * BK : (k + 1) * BK], vs_r)
                for i, j in T.Parallel(BK, D):
                    Kf_r[i, j] = T.cast(Kq_s[i, j], "float16")
                T.clear(acc_s)
                T.gemm(Q_s, Kf_r, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * ks_r[j] * sc, -1e9)
                T.reduce_max(acc_s, m_cur, dim=1)
                for i in T.Parallel(BM):
                    m_cur[i] = T.max(m_prev[i], m_cur[i])
                    alpha[i] = T.exp2(m_prev[i] - m_cur[i])
                    m_prev[i] = m_cur[i]
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_cur[i])
                    acc_p[i, j] = T.cast(acc_s[i, j] * vs_r[j], "float16")
                T.reduce_sum(acc_s, r_sum, dim=1)
                for i in T.Parallel(BM):
                    l_prev[i] = l_prev[i] * alpha[i] + r_sum[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * alpha[i]
                for i, j in T.Parallel(BK, D):
                    Vf_r[i, j] = T.cast(Vq_s[i, j], "float16")
                T.gemm(acc_p, Vf_r, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_prev[i]
            T.copy(acc_o, O[by, bx * BM : (bx + 1) * BM, :])
    return _tl_kv8_fa_causal_pf


@triton.jit
def _tr_kv8_fa_causal_ptr(
    Q_ptr, Kq_ptr, Vq_ptr, Ks_ptr, Vs_ptr, O_ptr, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + pid_b * S_len * D + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    n_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k_start in range(0, n_end, BN):
        offs_n = k_start + tl.arange(0, BN)
        kq = tl.load(Kq_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        vq = tl.load(Vq_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        ks = tl.load(Ks_ptr + pid_b * S_len + offs_n)
        vs = tl.load(Vs_ptr + pid_b * S_len + offs_n)
        kf = kq.to(tl.float16)
        qk = tl.dot(q, tl.trans(kf)) * (ks[None, :] * SCALE)
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        vf = vq.to(tl.float16)
        acc = tl.dot((p * vs[None, :]).to(tl.float16), vf, acc=acc)
        m_i = m_new
    tl.store(O_ptr + pid_b * S_len * D + offs_m[:, None] * D + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


def _make_sage_attn_int8_qk_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    sc = (1.0 / math.sqrt(D)) * 1.4426950408889634

    @T.prim_func
    def _tl_sage_attn_int8_qk_pf(
        Qi: T.Tensor((B, H, D), "int8"),
        Ki: T.Tensor((B, S, D), "int8"),
        Vf: T.Tensor((B, S, D), "float16"),
        Qs: T.Tensor((B, H), "float32"),
        Ks: T.Tensor((B, S), "float32"),
        O: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(T.ceildiv(H, BM), B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "int8")
            K_s = T.alloc_shared((BK, D), "int8")
            V_s = T.alloc_shared((BK, D), "float16")
            qs_r = T.alloc_fragment((BM,), "float32")
            ks_r = T.alloc_fragment((BK,), "float32")
            acc_s_i32 = T.alloc_fragment((BM, BK), "int32")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            m_cur = T.alloc_fragment((BM,), "float32")
            l_prev = T.alloc_fragment((BM,), "float32")
            r_sum = T.alloc_fragment((BM,), "float32")
            alpha = T.alloc_fragment((BM,), "float32")
            T.copy(Qi[by, bx * BM : (bx + 1) * BM, :], Q_s)
            T.copy(Qs[by, bx * BM : (bx + 1) * BM], qs_r)
            T.fill(acc_o, 0.0)
            T.fill(m_prev, -1e9)
            T.fill(l_prev, 0.0)
            n_loop = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(n_loop, num_stages=2):
                T.copy(Ki[by, k * BK : (k + 1) * BK, :], K_s)
                T.copy(Vf[by, k * BK : (k + 1) * BK, :], V_s)
                T.copy(Ks[by, k * BK : (k + 1) * BK], ks_r)
                T.clear(acc_s_i32)
                T.gemm(Q_s, K_s, acc_s_i32, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(
                        bx * BM + i >= k * BK + j,
                        T.cast(acc_s_i32[i, j], "float32") * qs_r[i] * ks_r[j] * sc,
                        -1e9,
                    )
                T.reduce_max(acc_s, m_cur, dim=1)
                for i in T.Parallel(BM):
                    m_cur[i] = T.max(m_prev[i], m_cur[i])
                    alpha[i] = T.exp2(m_prev[i] - m_cur[i])
                    m_prev[i] = m_cur[i]
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_cur[i])
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.reduce_sum(acc_s, r_sum, dim=1)
                for i in T.Parallel(BM):
                    l_prev[i] = l_prev[i] * alpha[i] + r_sum[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * alpha[i]
                T.gemm(acc_p, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_prev[i]
            T.copy(acc_o, O[by, bx * BM : (bx + 1) * BM, :])
    return _tl_sage_attn_int8_qk_pf


@triton.jit
def _tr_sage_attn_int8_qk_ptr(
    Qi_ptr, Ki_ptr, Vf_ptr, Qs_ptr, Ks_ptr, O_ptr, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Qi_ptr + pid_b * S_len * D + offs_m[:, None] * D + offs_d[None, :])
    qs = tl.load(Qs_ptr + pid_b * S_len + offs_m)
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    n_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k_start in range(0, n_end, BN):
        offs_n = k_start + tl.arange(0, BN)
        k = tl.load(Ki_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(Vf_ptr + pid_b * S_len * D + offs_n[:, None] * D + offs_d[None, :])
        ks = tl.load(Ks_ptr + pid_b * S_len + offs_n)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * (qs[:, None] * ks[None, :] * SCALE)
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc=acc)
        m_i = m_new
    tl.store(O_ptr + pid_b * S_len * D + offs_m[:, None] * D + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


def _make_mamba2_ssd_causal_pf(B: int, S: int, Dn: int, Dh: int, BM: int, BK: int, threads: int):
    @T.prim_func
    def _tl_mamba2_ssd_causal_pf(
        C: T.Tensor((B, S, Dn), "float16"),
        Bm: T.Tensor((B, S, Dn), "float16"),
        X: T.Tensor((B, S, Dh), "float16"),
        G: T.Tensor((B, S), "float32"),
        Y: T.Tensor((B, S, Dh), "float16"),
    ):
        with T.Kernel(T.ceildiv(S, BM), B, threads=threads) as (bx, by):
            C_s = T.alloc_shared((BM, Dn), "float16")
            B_s = T.alloc_shared((BK, Dn), "float16")
            X_s = T.alloc_shared((BK, Dh), "float16")
            gq_r = T.alloc_fragment((BM,), "float32")
            gk_r = T.alloc_fragment((BK,), "float32")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_m = T.alloc_fragment((BM, BK), "float16")
            acc_y = T.alloc_fragment((BM, Dh), "float32")
            T.copy(C[by, bx * BM : (bx + 1) * BM, :], C_s)
            T.copy(G[by, bx * BM : (bx + 1) * BM], gq_r)
            T.fill(acc_y, 0.0)
            n_loop = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(n_loop, num_stages=2):
                T.copy(Bm[by, k * BK : (k + 1) * BK, :], B_s)
                T.copy(X[by, k * BK : (k + 1) * BK, :], X_s)
                T.copy(G[by, k * BK : (k + 1) * BK], gk_r)
                T.clear(acc_s)
                T.gemm(C_s, B_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BM, BK):
                    d_val = T.if_then_else(bx * BM + i >= k * BK + j, T.exp2(gq_r[i] - gk_r[j]), 0.0)
                    acc_m[i, j] = T.cast(acc_s[i, j] * d_val, "float16")
                T.gemm(acc_m, X_s, acc_y, policy=T.GemmWarpPolicy.FullRow)
            T.copy(acc_y, Y[by, bx * BM : (bx + 1) * BM, :])
    return _tl_mamba2_ssd_causal_pf


@triton.jit
def _tr_mamba2_ssd_causal_ptr(
    C_ptr, B_ptr, X_ptr, G_ptr, Y_ptr, S_len,
    BM: tl.constexpr, BN: tl.constexpr, DN: tl.constexpr, DH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_dn = tl.arange(0, DN)
    offs_dh = tl.arange(0, DH)
    c = tl.load(C_ptr + pid_b * S_len * DN + offs_m[:, None] * DN + offs_dn[None, :])
    gq = tl.load(G_ptr + pid_b * S_len + offs_m)
    acc = tl.zeros((BM, DH), dtype=tl.float32)
    n_end = tl.minimum(S_len, (pid_m + 1) * BM)
    for k_start in range(0, n_end, BN):
        offs_n = k_start + tl.arange(0, BN)
        bm = tl.load(B_ptr + pid_b * S_len * DN + offs_n[:, None] * DN + offs_dn[None, :])
        x = tl.load(X_ptr + pid_b * S_len * DH + offs_n[:, None] * DH + offs_dh[None, :])
        gk = tl.load(G_ptr + pid_b * S_len + offs_n)
        s = tl.dot(c, tl.trans(bm))
        diff = tl.where(offs_m[:, None] >= offs_n[None, :], gq[:, None] - gk[None, :], -1e9)
        m = (s * tl.exp2(diff)).to(tl.float16)
        acc = tl.dot(m, x, acc=acc)
    tl.store(Y_ptr + pid_b * S_len * DH + offs_m[:, None] * DH + offs_dh[None, :], acc.to(tl.float16))


def _make_w8a8_qkv_sq_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_w8a8_qkv_sq_pf(
        X: T.Tensor((M, K), "int8"),
        Wq: T.Tensor((K, N), "int8"),
        Wk: T.Tensor((K, N), "int8"),
        Wv: T.Tensor((K, N), "int8"),
        Sx: T.Tensor((M,), "float32"),
        Sq: T.Tensor((N,), "float32"),
        Sk: T.Tensor((N,), "float32"),
        Sv: T.Tensor((N,), "float32"),
        Yq: T.Tensor((M, N), "float16"),
        Yk: T.Tensor((M, N), "float16"),
        Yv: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            Xs = T.alloc_shared((BM, BK), "int8")
            Wqs = T.alloc_shared((BK, BN), "int8")
            Wks = T.alloc_shared((BK, BN), "int8")
            Wvs = T.alloc_shared((BK, BN), "int8")
            Cq = T.alloc_fragment((BM, BN), "int32")
            Ck = T.alloc_fragment((BM, BN), "int32")
            Cv = T.alloc_fragment((BM, BN), "int32")
            sx_r = T.alloc_fragment((BM,), "float32")
            sq_r = T.alloc_fragment((BN,), "float32")
            sk_r = T.alloc_fragment((BN,), "float32")
            sv_r = T.alloc_fragment((BN,), "float32")
            Oq = T.alloc_fragment((BM, BN), "float16")
            Ok = T.alloc_fragment((BM, BN), "float16")
            Ov = T.alloc_fragment((BM, BN), "float16")
            T.clear(Cq)
            T.clear(Ck)
            T.clear(Cv)
            T.copy(Sx[by * BM], sx_r)
            T.copy(Sq[bx * BN], sq_r)
            T.copy(Sk[bx * BN], sk_r)
            T.copy(Sv[bx * BN], sv_r)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(X[by * BM, k * BK], Xs)
                T.copy(Wq[k * BK, bx * BN], Wqs)
                T.copy(Wk[k * BK, bx * BN], Wks)
                T.copy(Wv[k * BK, bx * BN], Wvs)
                T.gemm(Xs, Wqs, Cq, policy=T.GemmWarpPolicy.Square)
                T.gemm(Xs, Wks, Ck, policy=T.GemmWarpPolicy.Square)
                T.gemm(Xs, Wvs, Cv, policy=T.GemmWarpPolicy.Square)
            for i, j in T.Parallel(BM, BN):
                Oq[i, j] = T.cast(T.cast(Cq[i, j], "float32") * sx_r[i] * sq_r[j], "float16")
                Ok[i, j] = T.cast(T.cast(Ck[i, j], "float32") * sx_r[i] * sk_r[j], "float16")
                Ov[i, j] = T.cast(T.cast(Cv[i, j], "float32") * sx_r[i] * sv_r[j], "float16")
            T.copy(Oq, Yq[by * BM, bx * BN])
            T.copy(Ok, Yk[by * BM, bx * BN])
            T.copy(Ov, Yv[by * BM, bx * BN])
    return _tl_w8a8_qkv_sq_pf


@triton.jit
def _tr_w8a8_qkv_sq_ptr(
    X_ptr, Wq_ptr, Wk_ptr, Wv_ptr, Sx_ptr, Sq_ptr, Sk_ptr, Sv_ptr,
    Yq_ptr, Yk_ptr, Yv_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sx = tl.load(Sx_ptr + pm)
    sq = tl.load(Sq_ptr + pn)
    sk = tl.load(Sk_ptr + pn)
    sv = tl.load(Sv_ptr + pn)
    cq = tl.zeros((BM, BN), dtype=tl.int32)
    ck = tl.zeros((BM, BN), dtype=tl.int32)
    cv = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * N + pn[None, :])
        wk = tl.load(Wk_ptr + pk[:, None] * N + pn[None, :])
        wv = tl.load(Wv_ptr + pk[:, None] * N + pn[None, :])
        cq = tl.dot(x, wq, acc=cq)
        ck = tl.dot(x, wk, acc=ck)
        cv = tl.dot(x, wv, acc=cv)
    tl.store(Yq_ptr + pm[:, None] * N + pn[None, :], (cq.to(tl.float32) * sx[:, None] * sq[None, :]).to(tl.float16))
    tl.store(Yk_ptr + pm[:, None] * N + pn[None, :], (ck.to(tl.float32) * sx[:, None] * sk[None, :]).to(tl.float16))
    tl.store(Yv_ptr + pm[:, None] * N + pn[None, :], (cv.to(tl.float32) * sx[:, None] * sv[None, :]).to(tl.float16))


def _make_w8a8_gemm_sq_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_w8a8_gemm_sq_pf(
        X: T.Tensor((M, K), "int8"),
        W: T.Tensor((K, N), "int8"),
        Sx: T.Tensor((M,), "float32"),
        Sw: T.Tensor((N,), "float32"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            Xs = T.alloc_shared((BM, BK), "int8")
            Ws = T.alloc_shared((BK, BN), "int8")
            C = T.alloc_fragment((BM, BN), "int32")
            sx_r = T.alloc_fragment((BM,), "float32")
            sw_r = T.alloc_fragment((BN,), "float32")
            Out = T.alloc_fragment((BM, BN), "float16")
            T.clear(C)
            T.copy(Sx[by * BM], sx_r)
            T.copy(Sw[bx * BN], sw_r)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(X[by * BM, k * BK], Xs)
                T.copy(W[k * BK, bx * BN], Ws)
                T.gemm(Xs, Ws, C, policy=T.GemmWarpPolicy.Square)
            for i, j in T.Parallel(BM, BN):
                Out[i, j] = T.cast(T.cast(C[i, j], "float32") * sx_r[i] * sw_r[j], "float16")
            T.copy(Out, Y[by * BM, bx * BN])
    return _tl_w8a8_gemm_sq_pf


@triton.jit
def _tr_w8a8_gemm_sq_ptr(
    X_ptr, W_ptr, Sx_ptr, Sw_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sx = tl.load(Sx_ptr + pm)
    sw = tl.load(Sw_ptr + pn)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        w = tl.load(W_ptr + pk[:, None] * N + pn[None, :])
        acc = tl.dot(x, w, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.float16))


def _make_qserve_w4a8_pf(M: int, N: int, K: int, G: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_qserve_w4a8_pf(
        X: T.Tensor((M, K), "int8"),
        Wq: T.Tensor((K, N), "uint4"),
        Sg: T.Tensor((K // G, N), "int8"),
        Sx: T.Tensor((M,), "float32"),
        Sch: T.Tensor((N,), "float32"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            Xs = T.alloc_shared((BM, BK), "int8")
            Wqs = T.alloc_shared((BK, BN), "uint4")
            Wf = T.alloc_fragment((BK, BN), "int8")
            Ws = T.alloc_shared((BK, BN), "int8")
            C = T.alloc_fragment((BM, BN), "int32")
            sx_r = T.alloc_fragment((BM,), "float32")
            sch_r = T.alloc_fragment((BN,), "float32")
            Out = T.alloc_fragment((BM, BN), "float16")
            T.clear(C)
            T.copy(Sx[by * BM], sx_r)
            T.copy(Sch[bx * BN], sch_r)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(X[by * BM, k * BK], Xs)
                T.copy(Wq[k * BK, bx * BN], Wqs)
                for i, j in T.Parallel(BK, BN):
                    Wf[i, j] = (T.cast(Wqs[i, j], "int8") - T.int8(8)) * Sg[(k * BK) // G, bx * BN + j]
                T.copy(Wf, Ws)
                T.gemm(Xs, Ws, C, policy=T.GemmWarpPolicy.Square)
            for i, j in T.Parallel(BM, BN):
                Out[i, j] = T.cast(T.cast(C[i, j], "float32") * sx_r[i] * sch_r[j], "float16")
            T.copy(Out, Y[by * BM, bx * BN])
    return _tl_qserve_w4a8_pf


def _make_qserve_w4a8_sr_pf(M: int, N: int, K: int, G: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def _tl_qserve_w4a8_sr_pf(
        X: T.Tensor((M, K), "int8"),
        Wq: T.Tensor((K, N), "uint4"),
        Sg: T.Tensor((K // G, N), "int8"),
        Sx: T.Tensor((M,), "float32"),
        Sch: T.Tensor((N,), "float32"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            Xs = T.alloc_shared((BM, BK), "int8")
            Wqs = T.alloc_shared((BK, BN), "uint4")
            Wf = T.alloc_fragment((BK, BN), "int8")
            C = T.alloc_fragment((BM, BN), "int32")
            sx_r = T.alloc_fragment((BM,), "float32")
            sch_r = T.alloc_fragment((BN,), "float32")
            Out = T.alloc_fragment((BM, BN), "float16")
            T.clear(C)
            T.copy(Sx[by * BM], sx_r)
            T.copy(Sch[bx * BN], sch_r)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(X[by * BM, k * BK], Xs)
                T.copy(Wq[k * BK, bx * BN], Wqs)
                for i, j in T.Parallel(BK, BN):
                    Wf[i, j] = (T.cast(Wqs[i, j], "int8") - T.int8(8)) * Sg[(k * BK) // G, bx * BN + j]
                T.gemm(Xs, Wf, C, policy=T.GemmWarpPolicy.Square)
            for i, j in T.Parallel(BM, BN):
                Out[i, j] = T.cast(T.cast(C[i, j], "float32") * sx_r[i] * sch_r[j], "float16")
            T.copy(Out, Y[by * BM, bx * BN])
    return _tl_qserve_w4a8_sr_pf


@triton.jit
def _tr_qserve_w4a8_ptr(
    X_ptr, Wq_ptr, Sg_ptr, Sx_ptr, Sch_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    pnp = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    sx = tl.load(Sx_ptr + pm)
    sch = tl.load(Sch_ptr + pn)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * (N // 2) + pnp[None, :])
        w_f = tl.interleave((wq & 0x0F).to(tl.float16) - 8.0, ((wq >> 4) & 0x0F).to(tl.float16) - 8.0)
        sg = tl.load(Sg_ptr + (k // G) * N + pn)
        w8 = (w_f * sg[None, :]).to(tl.int8)
        acc = tl.dot(x, w8, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], (acc.to(tl.float32) * sx[:, None] * sch[None, :]).to(tl.float16))


CURATED_A100_WORKLOADS: tuple[str, ...] = (
    "llama3_70b_ffn_int8",
    "marlin_w4_g128",
    "w8a16_swiglu_int8",
    "w4a16_swiglu",
    "w8a16_qkv",
    "w8a8_llama3_ffn_sq",
    "w8a8_swiglu_sq",
    "w8a8_qkv_sq",
    "qserve_w4a8_gemm",
    "fp16_fa_causal",
    "deepseek_mla_prefill_fp16",
    "kv8_fa_causal",
    "sage_attn_int8_qk",
)


# ---------------------------------------------------------------------------
# Common Filtering, Cache Key & Reporting Helpers
# ---------------------------------------------------------------------------

def _is_all_g2s(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        if c.loop_depth > 0 and c.scope == "reg":
            e = g.edges.get(eid)
            if e is not None:
                sn = g.nodes[e.src_op]
                if sn.kind == "load" and len(sn.shape) >= 2:
                    return False
                if len(sn.shape) < 2:
                    continue
            if "g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action:
                return False
    return True


def _filter_representative_layouts(g: Any, lps: list[LayoutPlan], max_per_family: int = 1) -> list[LayoutPlan]:
    """Keep All-G2S Pareto layouts across every distinct (rewrite, layout_family, warp_policy) group."""
    g2s = [lp for lp in lps if _is_all_g2s(g, lp)]
    base = g2s if g2s else list(lps)

    def _lp_rank(lp: LayoutPlan) -> tuple:
        in_trans = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and "trans" in c.call_action)
        in_prep = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and c.prep_action is not None)
        return (resource_key(lp), in_trans, -in_prep)

    by_sig: dict[tuple[Any, ...], list[LayoutPlan]] = {}
    for lp in sorted(base, key=_lp_rank):
        wkey = tuple(sorted(lp.warp_policies.items())) if lp.warp_policies else ()
        pro_scopes = tuple(
            (eid, c.scope)
            for eid, c in sorted(lp.contracts.items())
            if g.nodes[g.edges[eid].src_op].kind == "load"
            and g.nodes[g.edges[eid].src_op].loop_id is None
            and len(g.nodes[g.edges[eid].src_op].shape) == 2
        )
        sig = (tuple(sorted(rw.get("kind", "") for rw in lp.rewrites)), layout_family_tag(lp, g), wkey, pro_scopes)
        by_sig.setdefault(sig, [])
        if len(by_sig[sig]) < max_per_family:
            by_sig[sig].append(lp)
    out: list[LayoutPlan] = []
    for lst in by_sig.values():
        out.extend(lst)
    return out


def _jp_cache_key(jp: JointPlan) -> tuple:
    p = jp.pipeline
    return (
        tuple(sorted(jp.tile.items())),
        jp.layout.native_equivalent,
        jp.layout.tag,
        tuple(sorted(rw.get("kind", "") for rw in jp.layout.rewrites)),
        pipeline_mode_tag(p),
        p.num_warps,
        tuple(sorted(p.versions.items())),
    )


def _pack_result(
    backend: str,
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    nat_ms: float,
    nat_cfg: str,
    nat_clk: int,
    pf_ms: float,
    pf_cfg: str,
    lo_np_ms: float,
    lo_np_cfg: str,
    bl_np_ms: float,
    bl_np_cfg: str,
    jnt_ms: float,
    jnt_cfg: str,
    jnt_clk: int,
    jnt_meta: dict[str, Any],
    err: float,
    wall_s: float,
) -> dict[str, Any]:
    nat_tf = flops / (max(1e-9, nat_ms) * 1e9)
    pf_tf = flops / (max(1e-9, pf_ms) * 1e9)
    lo_tf = flops / (max(1e-9, lo_np_ms) * 1e9)
    bl_tf = flops / (max(1e-9, bl_np_ms) * 1e9)
    jnt_tf = flops / (max(1e-9, jnt_ms) * 1e9)
    sp_nat = nat_ms / max(1e-9, jnt_ms)
    sp_pf = pf_ms / max(1e-9, jnt_ms)
    sp_lo = lo_np_ms / max(1e-9, jnt_ms)
    sp_bl = bl_np_ms / max(1e-9, jnt_ms)
    print(
        f"[{backend:<8}] {name:<25} ({shape_str:<21}) | "
        f"Native={nat_ms:7.4f}ms ({nat_tf:5.1f}TF,{nat_clk}MHz) | "
        f"Pipe1st={pf_ms:7.4f}ms | "
        f"Lay1st+NP={lo_np_ms:7.4f}ms | "
        f"Joint={jnt_ms:7.4f}ms ({jnt_tf:5.1f}TF,{jnt_clk}MHz) | "
        f"vsNat={sp_nat:5.2f}x | vsPF={sp_pf:5.2f}x | vsLayNP={sp_lo:5.2f}x | "
        f"err={err:.4f} | {wall_s:.1f}s",
        flush=True,
    )
    print(f"    Native   : {nat_cfg}", flush=True)
    print(f"    PipeFirst: {pf_cfg}", flush=True)
    print(f"    LayOnlyNP: {lo_np_cfg}", flush=True)
    print(f"    BestLayNP: {bl_np_cfg}", flush=True)
    print(f"    Joint    : {jnt_cfg}", flush=True)
    return {
        "backend": backend,
        "id": wid,
        "name": name,
        "shape": shape_str,
        "flops": flops,
        "native_ms": round(nat_ms, 5),
        "native_tf": round(nat_tf, 1),
        "native_clk_mhz": int(nat_clk),
        "native_cfg": nat_cfg,
        "pipefirst_ms": round(pf_ms, 5),
        "pipefirst_tf": round(pf_tf, 1),
        "pipefirst_cfg": pf_cfg,
        "layonly_natpipe_ms": round(lo_np_ms, 5),
        "layonly_natpipe_tf": round(lo_tf, 1),
        "layonly_natpipe_cfg": lo_np_cfg,
        "bestlay_natpipe_ms": round(bl_np_ms, 5),
        "bestlay_natpipe_tf": round(bl_tf, 1),
        "bestlay_natpipe_cfg": bl_np_cfg,
        "joint_ms": round(jnt_ms, 5),
        "joint_tf": round(jnt_tf, 1),
        "joint_clk_mhz": int(jnt_clk),
        "joint_cfg": jnt_cfg,
        "joint_meta": jnt_meta,
        "speedup_vs_native": round(sp_nat, 4),
        "speedup_vs_pipefirst": round(sp_pf, 4),
        "speedup_vs_layonly_natpipe": round(sp_lo, 4),
        "speedup_vs_bestlay_natpipe": round(sp_bl, 4),
        "max_err": round(err, 6),
        "wall_s": round(wall_s, 1),
        "contention_events": int(_CONTENTION_EVENTS),
    }


# ---------------------------------------------------------------------------
# A100 TileLang Unified 3-Way Evaluator
# ---------------------------------------------------------------------------

def eval_tl_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    tile_configs: list[dict[str, Any]],
    make_pf_fn: Callable[[dict[str, Any]], Any],
    run_args_fn: Callable[[Any], tuple[Callable[[], None], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    make_rs_pf_fn: Callable[[dict[str, Any]], Any] | None = None,
    err_tol: float = 0.15,
    max_stages: int = 4,
    budget: int = 28,
    per_bucket: int = 4,
    warmup: int = 60,
    rep: int = 120,
    smoke: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    pf_by_tile: dict[tuple[tuple[str, int], ...], Any] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        pf = make_pf_fn(tc)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=A100_SPEC)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        pf_by_tile[tkey] = pf

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}
    clk_cache: dict[str, int] = {}

    def _compile(jp: JointPlan, *, extract_ptx: bool = True):
        ck = (_jp_cache_key(jp), extract_ptx)
        if ck in comp_fail:
            raise RuntimeError("cached fail")
        if ck not in comp_cache:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            try:
                art = tl_lower_and_compile(
                    pf_by_tile[tkey], jp, graph=g, static_weights=static_weights,
                    arch=A100_SPEC, extract_ptx=extract_ptx,
                )
            except Exception:
                comp_fail.add(ck)
                raise
            comp_cache[ck] = (art, art.ledger, art.ir_sha256)
        return comp_cache[ck]

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                bench_cache[sha] = (1e9, 0.0, 1e9, False)
                clk_cache[sha] = 0
            else:
                launch, clear_fn, err_fn = run_args_fn(art)
                clear_fn()
                launch()
                torch.cuda.synchronize()
                err = float(err_fn())
                if not math.isfinite(err) or err > err_tol:
                    bench_cache[sha] = (1e9, 0.0, err, False)
                    clk_cache[sha] = 0
                else:
                    ms = bench_ms_a100(launch, warmup=warmup, rep=rep, smoke=smoke)
                    bench_cache[sha] = (ms, 0.0, err, True)
                    clk_cache[sha] = last_clock_mhz()
        return bench_cache[sha]

    def _eval_one(jp: JointPlan, *, extract_ptx: bool = False) -> tuple[float, float, Any, int] | None:
        try:
            art, _, _ = _compile(jp, extract_ptx=extract_ptx)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art, clk_cache.get(art.ir_sha256, 0))
        except Exception:
            pass
        return None

    # [1] Strongest Native TileLang on A100 (SS + optional RS across tiles x stages=2..max)
    nat_best = (1e9, "N/A", 0.0, 0)
    nat_meta: tuple[dict[str, int], int, int] | None = None
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
            r = _eval_one(jp, extract_ptx=False)
            if r is not None and r[0] < nat_best[0]:
                nat_best = (r[0], f"SS {td} s={stg}", r[1], r[3])
                nat_meta = (td, stg, nw)
        if make_rs_pf_fn is not None:
            pf_rs = make_rs_pf_fn(td)
            for stg in range(2, max_stages + 1):
                jp_rs = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
                try:
                    art_rs = tl_lower_and_compile(pf_rs, jp_rs, static_weights=static_weights, arch=A100_SPEC, extract_ptx=False)
                    ms, _, err, ok = _bench(art_rs, jp_rs)
                    if ok and ms < nat_best[0]:
                        nat_best = (ms, f"RS {td} s={stg}", err, clk_cache.get(art_rs.ir_sha256, 0))
                        nat_meta = (td, stg, nw)
                except Exception:
                    pass

    # [1b] Pipeline-First: Lock Native best `(tile*, stages*)`, sweep LayPipe All-G2S Pareto layouts
    pf_best = (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    if nat_meta is not None:
        td_p, stg_p, nw_p = nat_meta
        tkey_p = tuple(sorted(td_p.items()))
        if tkey_p in graph_by_tile:
            p_locked = PipelinePlan(num_stages=stg_p, num_warps=nw_p, warp_specialize=False)
            for lp in graph_by_tile[tkey_p][1]:
                r = _eval_one(JointPlan(td_p, lp, p_locked), extract_ptx=False)
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_p} {lp.tag[:32]} pf_s{stg_p}", r[1])

    # [2] Strictly Decoupled Layout-Only + Native TileLang Symmetric Pipeline Pass
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        p_def = PipelinePlan(num_stages=2, num_warps=nw, warp_specialize=False)
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def), extract_ptx=False)
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    lo_np_best = (1e9, "N/A", 0.0)
    if seed_best is not None:
        _, td_l, lp_l = seed_best
        nw_l = int(td_l.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            jp = JointPlan(td_l, lp_l, PipelinePlan(num_stages=stg, num_warps=nw_l, warp_specialize=False))
            r = _eval_one(jp, extract_ptx=False)
            if r is not None and r[0] < lo_np_best[0]:
                lo_np_best = (r[0], f"{td_l} {lp_l.tag[:32]} natpipe_s{stg}", r[1])

    # [3] LayPipe Full Joint (`ptxas_guided_tune` on A100_SPEC with parallel cold compile)
    res = ptxas_guided_tune(
        graph_by_tile, lambda jp: _compile(jp, extract_ptx=True), _bench, A100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=per_bucket,
        include_native=False, include_ws_profiles=False,
        compile_workers=1 if smoke else 4,
    )
    jnt = res.best
    assert jnt is not None, f"No valid LayPipe TileLang candidate for {wid}"

    bl_np_best = (1e9, "N/A", 0.0)
    td_j, lp_j = dict(jnt.plan.tile), jnt.plan.layout
    nw_j = int(td_j.get("threads", 128)) // 32
    for stg in range(2, max_stages + 1):
        jp = JointPlan(td_j, lp_j, PipelinePlan(num_stages=stg, num_warps=nw_j, warp_specialize=False))
        r = _eval_one(jp, extract_ptx=False)
        if r is not None and r[0] < bl_np_best[0]:
            bl_np_best = (r[0], f"{td_j} {lp_j.tag[:32]} natpipe_s{stg}", r[1])

    jnt_plan, jnt_led = jnt.plan, jnt.ledger
    jnt_clk = clk_cache.get(jnt.ir_sha256, 0)
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)} vers={dict(jnt_plan.pipeline.versions)}"
    )
    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "causal_mask_peel": bool(jnt_plan.pipeline.causal_mask_peel),
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    return _pack_result(
        "TileLang", wid, name, shape_str, flops,
        nat_best[0], nat_best[1], nat_best[3],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt.t_call_ms, jnt_cfg, jnt_clk, jnt_meta, jnt.max_err, time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# A100 Triton / Gluon Unified 3-Way Evaluator (Pointer-Based SM80)
# ---------------------------------------------------------------------------

def eval_tr_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    jit_fn: Any,
    tile_configs: list[dict[str, Any]],
    make_ctx_fn: Callable[[dict[str, Any]], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    err_tol: float = 0.15,
    max_stages: int = 4,
    budget: int = 28,
    per_bucket: int = 4,
    warmup: int = 60,
    rep: int = 120,
    smoke: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    wcache = StaticWeightCache()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    ctx_by_tile: dict[tuple[tuple[str, int], ...], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        args, ce, grid, clear_fn, err_fn = make_ctx_fn(tc)
        nw = int(tc.get("num_warps", 4))
        g = tr_extract_graph(jit_fn, args, ce, static_weights=static_weights, arch=A100_SPEC, grid=grid, num_warps=nw)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        ctx_by_tile[tkey] = (args, ce, grid, clear_fn, err_fn)

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}
    clk_cache: dict[str, int] = {}

    def _compile(jp: JointPlan):
        ck = _jp_cache_key(jp)
        if ck in comp_fail:
            raise RuntimeError("cached fail")
        if ck not in comp_cache:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            args, ce, grid, _, _ = ctx_by_tile[tkey]
            try:
                art = tr_lower_and_compile(
                    jit_fn, jp, sample_args=args, constexprs=ce, graph=g,
                    static_weights=static_weights, arch=A100_SPEC, grid=grid, weight_cache=wcache,
                )
            except Exception:
                comp_fail.add(ck)
                raise
            comp_cache[ck] = (art, art.ledger, art.ir_sha256)
        return comp_cache[ck]

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                bench_cache[sha] = (1e9, 0.0, 1e9, False)
                clk_cache[sha] = 0
            else:
                tkey = tuple(sorted(jp.tile.items()))
                args, _, grid, clear_fn, err_fn = ctx_by_tile[tkey]
                arg_names = list(getattr(jit_fn, "arg_names", ()))
                bound = {arg_names[i]: args[i] for i in range(min(len(arg_names), len(args)))}
                prepacked: dict[str, Any] = {}
                if art.repack_fns:
                    for pn, rfn in art.repack_fns.items():
                        raw = bound[pn].base if hasattr(bound[pn], "base") else bound[pn]
                        prepacked[pn] = rfn(raw)
                launch = art.prepare_launch(*args, grid=grid, prepacked=prepacked)
                clear_fn()
                launch()
                torch.cuda.synchronize()
                err = float(err_fn())
                if not math.isfinite(err) or err > err_tol:
                    bench_cache[sha] = (1e9, 0.0, err, False)
                    clk_cache[sha] = 0
                else:
                    ms = bench_ms_a100(launch, warmup=warmup, rep=rep, smoke=smoke)
                    bench_cache[sha] = (ms, 0.0, err, True)
                    clk_cache[sha] = last_clock_mhz()
        return bench_cache[sha]

    def _eval_one(jp: JointPlan) -> tuple[float, float, Any, int] | None:
        try:
            art, _, _ = _compile(jp)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art, clk_cache.get(art.ir_sha256, 0))
        except Exception:
            pass
        return None

    # [1] Strongest Native Pointer-Based Triton on A100 (tiles x stages=2..max x nw={4,8})
    nat_best = (1e9, "N/A", 0.0, 0)
    nat_meta: tuple[dict[str, int], int, int] | None = None
    seen_nat_tile: set[tuple[tuple[str, int], ...]] = set()
    for tkey in graph_by_tile:
        td_clean = {k: v for k, v in dict(tkey).items() if k != "num_warps"}
        ntk = tuple(sorted(td_clean.items()))
        if ntk in seen_nat_tile:
            continue
        seen_nat_tile.add(ntk)
        args, ce, grid, clear_fn, err_fn = ctx_by_tile[tkey]
        for nw in (4, 8):
            for stg in range(2, max_stages + 1):
                jp_n = JointPlan(
                    td_clean, LayoutPlan("native_equivalent", native_equivalent=True),
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False),
                )
                try:
                    art = tr_lower_and_compile(jit_fn, jp_n, sample_args=args, constexprs=ce, grid=grid, arch=A100_SPEC)
                    if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                        continue
                    fn = art.prepare_launch(*args, grid=grid)
                    clear_fn()
                    fn()
                    torch.cuda.synchronize()
                    err = float(err_fn())
                    if not math.isfinite(err) or err > err_tol:
                        continue
                    ms = bench_ms_a100(fn, warmup=warmup, rep=rep, smoke=smoke)
                    if ms < nat_best[0]:
                        nat_best = (ms, f"{td_clean} s={stg} w={nw}", err, last_clock_mhz())
                        nat_meta = (td_clean, stg, nw)
                except Exception:
                    pass

    # [1b] Pipeline-First: Lock Native best `(tile*, s*, nw*)`, sweep LayPipe All-G2S Pareto layouts
    pf_best = (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    if nat_meta is not None:
        td_clean_p, stg_p, nw_p = nat_meta
        td_pf = {**td_clean_p, "num_warps": nw_p}
        tkey_pf = tuple(sorted(td_pf.items()))
        if tkey_pf not in graph_by_tile:
            try:
                args_pf, ce_pf, grid_pf, clr_pf, err_pf = make_ctx_fn(td_pf)
                g_pf = tr_extract_graph(jit_fn, args_pf, ce_pf, static_weights=static_weights, arch=A100_SPEC, grid=grid_pf, num_warps=nw_p)
                _, lps_pf = solve_graph_layouts(g_pf, A100_SPEC)
                graph_by_tile[tkey_pf] = (g_pf, _filter_representative_layouts(g_pf, lps_pf))
                ctx_by_tile[tkey_pf] = (args_pf, ce_pf, grid_pf, clr_pf, err_pf)
            except Exception:
                tkey_pf = ()
        if tkey_pf in graph_by_tile:
            p_locked = PipelinePlan(
                num_stages=stg_p, num_warps=nw_p, warp_specialize=False,
                num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                prep_mode="consumer", sync_edges=(), versions={},
            )
            for lp in graph_by_tile[tkey_pf][1]:
                r = _eval_one(JointPlan(td_pf, lp, p_locked))
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_pf} {lp.tag[:32]} pf_s{stg_p}", r[1])

    def _sweep_native_sym_pipe(td: dict[str, int], lp: LayoutPlan) -> tuple[float, str, float]:
        best = (1e9, "N/A", 0.0)
        nw = int(td.get("num_warps", 4))
        for stg in range(2, max_stages + 1):
            p_sym = PipelinePlan(
                num_stages=stg, num_warps=nw, warp_specialize=False,
                num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                prep_mode="consumer", sync_edges=(), versions={},
            )
            r = _eval_one(JointPlan(td, lp, p_sym))
            if r is not None and r[0] < best[0]:
                best = (r[0], f"{td} {lp.tag[:32]} sym_s{stg}", r[1])
        return best

    # [2] Strictly Decoupled Layout-Only + Symmetric Static Pipeline
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("num_warps", 4))
        p_def = PipelinePlan(
            num_stages=2, num_warps=nw, warp_specialize=False,
            num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
            async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
            prep_mode="consumer", sync_edges=(), versions={},
        )
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def))
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    lo_np_best = _sweep_native_sym_pipe(seed_best[1], seed_best[2]) if seed_best is not None else (1e9, "N/A", 0.0)

    # [3] LayPipe Full Joint (`ptxas_guided_tune` on A100_SPEC)
    res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, A100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=per_bucket,
        include_native=False, include_ws_profiles=False,
    )
    jnt = res.best
    assert jnt is not None, f"No valid LayPipe Triton candidate for {wid}"

    bl_np_best = _sweep_native_sym_pipe(dict(jnt.plan.tile), jnt.plan.layout)

    jnt_plan, jnt_led = jnt.plan, jnt.ledger
    jnt_clk = clk_cache.get(jnt.ir_sha256, 0)
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)} vers={dict(jnt_plan.pipeline.versions)}"
    )
    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "causal_mask_peel": bool(jnt_plan.pipeline.causal_mask_peel),
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    return _pack_result(
        "Triton", wid, name, shape_str, flops,
        nat_best[0], nat_best[1], nat_best[3],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt.t_call_ms, jnt_cfg, jnt_clk, jnt_meta, jnt.max_err, time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Main Suite: Curated Mainstream LLM Workloads on A100 (SM80, Dual-Backend)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified A100 (SM80) Evaluation (Latest LayPipe System)")
    parser.add_argument("--backends", nargs="+", default=["tilelang", "triton"], choices=["tilelang", "triton"])
    parser.add_argument("--workloads", nargs="+", default=None)
    parser.add_argument("--curated", action="store_true", help="Run the full curated A100 workload set.")
    parser.add_argument("--save-json", type=str, default="results/A100/a100_unified_eval.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast E2E compile+accuracy smoke check across all workloads.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and os.path.exists(args.save_json):
        prev = json.load(open(args.save_json, encoding="utf-8"))
        for r in prev.get("workloads", []):
            results.append(r)
            done_keys.add((r["backend"].lower(), r["id"]))

    def _save() -> None:
        if args.smoke:
            return
        with open(args.save_json, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "gpu": torch.cuda.get_device_name(0),
                    "arch_spec": A100_SPEC.name,
                    "torch_version": torch.__version__,
                    "triton_version": triton.__version__,
                    "timing_protocol": "300ms_self_warm_1410MHz+256MB_L2_flush_median+exclusive_gpu_guard",
                    "workloads": results,
                },
                fp,
                indent=2,
            )

    selected = set(args.workloads) if args.workloads is not None else set(CURATED_A100_WORKLOADS)

    def _should_run(backend: str, wid: str) -> bool:
        if backend not in args.backends:
            return False
        if wid not in selected:
            return False
        if (backend, wid) in done_keys:
            print(f"[RESUME] Skipping {backend}:{wid}")
            return False
        return True

    bw = 2 if args.smoke else 60
    br = 4 if args.smoke else 120
    bdg = 6 if args.smoke else 28
    pb = 2 if args.smoke else 4

    torch.manual_seed(0)
    print("=" * 144, flush=True)
    print(
        f"A100 (SM80) UNIFIED EVALUATION | GPU {_PHYS_GPU_ID}: {torch.cuda.get_device_name(0)} | "
        f"torch {torch.__version__} | Triton {triton.__version__} | smoke={args.smoke}",
        flush=True,
    )
    print("=" * 144, flush=True)

    # =========================================================================
    # Shared 2048x4096x4096 GEMM-family Tensors (Smoke uses 256x256x256)
    # =========================================================================
    M, N, K = (256, 256, 256) if args.smoke else (2048, 4096, 4096)
    tl_gemm_tiles = (
        [{"BM": 64, "BN": 128, "BK": 64, "threads": 128}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
        ]
    )
    tr_gemm_tiles = (
        [{"BM": 64, "BN": 128, "BK": 64, "num_warps": 4}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
        ]
    )

    if any(_should_run(b, w) for b in ("tilelang", "triton") for w in ("marlin_int8", "w8a16_swiglu_int8", "gated_gemm")):
        X16 = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.05
        Y16 = torch.empty(M, N, device="cuda", dtype=torch.float16)

        # 1. Marlin W8A16 INT8 (2048x4096x4096)
        if _should_run("tilelang", "marlin_int8") or _should_run("triton", "marlin_int8"):
            Wq_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
            S16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.25 + 0.25
            ref_i8 = (X16[:128].float() @ (Wq_i8[:, :128].float() * S16[:128].float()[None, :])).half()
            if _should_run("tilelang", "marlin_int8"):
                results.append(eval_tl_workload(
                    "marlin_int8", "Marlin W8A16 INT8", f"{M}x{N}x{K}", 2.0 * M * N * K,
                    tl_gemm_tiles,
                    lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
                    lambda art: (
                        (lambda wp: (lambda: art.kernel(X16, wp, S16, Y16)))(art.repack_fns["Wq_t"](Wq_i8) if "Wq_t" in art.repack_fns else Wq_i8),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_i8).abs().max().item(),
                    ),
                    static_weights=("Wq_t", "S_t"),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "marlin_int8"):
                results.append(eval_tr_workload(
                    "marlin_int8", "Marlin W8A16 INT8", f"{M}x{N}x{K}", 2.0 * M * N * K,
                    marlin_int8_kernel,
                    tr_gemm_tiles,
                    lambda tc: (
                        (X16, Wq_i8, S16, Y16, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_i8).abs().max().item(),
                    ),
                    static_weights=("Wq_ptr",),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            del Wq_i8, S16, ref_i8

        # 4. W8A16 SwiGLU INT8 (2048x4096x4096)
        if _should_run("tilelang", "w8a16_swiglu_int8") or _should_run("triton", "w8a16_swiglu_int8"):
            X_sw = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.02
            Wg_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
            Wu_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
            Sg16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
            Su16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
            cg_r = X_sw[:128].float() @ (Wg_i8[:, :128].float() * Sg16[:128].float()[None, :])
            cu_r = X_sw[:128].float() @ (Wu_i8[:, :128].float() * Su16[:128].float()[None, :])
            ref_sw = (torch.nn.functional.silu(cg_r) * cu_r).half()
            if _should_run("tilelang", "w8a16_swiglu_int8"):
                results.append(eval_tl_workload(
                    "w8a16_swiglu_int8", "W8A16 SwiGLU INT8", f"{M}x{N}x{K}", 4.0 * M * N * K,
                    tl_gemm_tiles,
                    lambda tc: _make_swiglu_int8_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                    lambda art: (
                        (lambda wgp, wup: (lambda: art.kernel(X_sw, wgp, Sg16, wup, Su16, Y16)))(
                            art.repack_fns["Wgq_t"](Wg_i8) if "Wgq_t" in art.repack_fns else Wg_i8,
                            art.repack_fns["Wuq_t"](Wu_i8) if "Wuq_t" in art.repack_fns else Wu_i8,
                        ),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                    ),
                    static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "w8a16_swiglu_int8"):
                results.append(eval_tr_workload(
                    "w8a16_swiglu_int8", "W8A16 SwiGLU INT8", f"{M}x{N}x{K}", 4.0 * M * N * K,
                    swiglu_int8_kernel,
                    tr_gemm_tiles,
                    lambda tc: (
                        (X_sw, Wg_i8, Wu_i8, Sg16, Su16, Y16, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                    ),
                    static_weights=("Wg_ptr", "Wu_ptr"),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            del X_sw, Wg_i8, Wu_i8, Sg16, Su16, ref_sw

        # 7. Gated GEMM FP16 (2048x4096x4096) — Native TileLang sweeps SS + RS!
        if _should_run("tilelang", "gated_gemm") or _should_run("triton", "gated_gemm"):
            G16 = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
            W16 = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
            ref_gg = ((X16[:128].float() * G16[:, :128].float().T) @ W16[:, :128].float()).half()
            if _should_run("tilelang", "gated_gemm"):
                results.append(eval_tl_workload(
                    "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", 2.0 * M * N * K,
                    tl_gemm_tiles,
                    lambda tc: _make_gated_gemm_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                    lambda art: (
                        (lambda gp: (lambda: art.kernel(X16, gp, W16, Y16)))(art.repack_fns["G_t"](G16) if "G_t" in art.repack_fns else G16),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                    ),
                    static_weights=("G_t",),
                    make_rs_pf_fn=lambda tc: _make_gated_gemm_rs_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "gated_gemm"):
                results.append(eval_tr_workload(
                    "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", 2.0 * M * N * K,
                    gated_gemm_kernel,
                    tr_gemm_tiles,
                    lambda tc: (
                        (X16, G16, W16, Y16, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y16[:128, :128].zero_(),
                        lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                    ),
                    static_weights=("G_ptr",),
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            del G16, W16, ref_gg

        del X16, Y16
        torch.cuda.empty_cache()

    # 2. Llama-3 70B FFN INT8 (512x14336x8192, non-pow2 N=14336)
    M70, N70, K70 = (128, 384, 256) if args.smoke else (512, 14336, 8192)
    if _should_run("tilelang", "llama3_70b_ffn_int8") or _should_run("triton", "llama3_70b_ffn_int8"):
        X70 = torch.randn(M70, K70, device="cuda", dtype=torch.float16) * 0.03
        S70 = torch.rand(N70, device="cuda", dtype=torch.float16) * 0.15 + 0.1
        Y70 = torch.empty(M70, N70, device="cuda", dtype=torch.float16)
        Wq70_i8 = torch.randint(-8, 8, (K70, N70), device="cuda", dtype=torch.int8)
        ref70_i8 = (X70[:128].float() @ (Wq70_i8[:, :128].float() * S70[:128].float()[None, :])).half()
        if _should_run("tilelang", "llama3_70b_ffn_int8"):
            results.append(eval_tl_workload(
                "llama3_70b_ffn_int8", "Llama-3 70B FFN INT8", f"{M70}x{N70}x{K70}", 2.0 * M70 * N70 * K70,
                tl_gemm_tiles,
                lambda tc: _make_marlin_pf(M70, N70, K70, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(X70, wp, S70, Y70)))(art.repack_fns["Wq_t"](Wq70_i8) if "Wq_t" in art.repack_fns else Wq70_i8),
                    lambda: Y70[:128, :128].zero_(),
                    lambda: (Y70[:128, :128] - ref70_i8).abs().max().item(),
                ),
                static_weights=("Wq_t", "S_t"),
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "llama3_70b_ffn_int8"):
            results.append(eval_tr_workload(
                "llama3_70b_ffn_int8", "Llama-3 70B FFN INT8", f"{M70}x{N70}x{K70}", 2.0 * M70 * N70 * K70,
                marlin_int8_kernel,
                tr_gemm_tiles,
                lambda tc: (
                    (X70, Wq70_i8, S70, Y70, M70, N70, K70),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M70 // tc["BM"], N70 // tc["BN"]),
                    lambda: Y70[:128, :128].zero_(),
                    lambda: (Y70[:128, :128] - ref70_i8).abs().max().item(),
                ),
                static_weights=("Wq_ptr",),
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del X70, S70, Y70, Wq70_i8, ref70_i8
        torch.cuda.empty_cache()

    # 3. Marlin W4A16 Group-Wise g=128 (256x4096x4096, TileLang + Triton; matches TinyGEMM!)
    Mw, Nw, Kw, Gw = (128, 256, 256, 128) if args.smoke else (256, 4096, 4096, 128)
    if _should_run("tilelang", "marlin_w4_g128") or _should_run("triton", "marlin_w4_g128"):
        Xw = torch.randn(Mw, Kw, device="cuda", dtype=torch.float16) * 0.1
        Wqu = torch.randint(0, 16, (Kw, Nw), device="cuda", dtype=torch.uint8)
        Wqp = _pack_subbyte_last_dim(Wqu, 4).contiguous()
        Sgw = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Yw = torch.empty(Mw, Nw, device="cuda", dtype=torch.float16)
        ref_w4 = (Xw[:128].float() @ ((Wqu[:, :128].float() - 8.0) * Sgw[:, :128].float().repeat_interleave(Gw, dim=0))).half()
        flops_w4 = 2.0 * Mw * Nw * Kw
        tl_w4_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
            ]
        )
        tr_w4_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
            ]
        )
        if _should_run("tilelang", "marlin_w4_g128"):
            results.append(eval_tl_workload(
                "marlin_w4_g128", "Marlin W4A16 g=128", f"{Mw}x{Nw}x{Kw}", flops_w4,
                tl_w4_tiles,
                lambda tc: _make_marlin_w4_g128_pf(Mw, Nw, Kw, Gw, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(Xw, wp, Sgw, Yw)))(art.repack_fns["Wq_t"](Wqp) if "Wq_t" in art.repack_fns else Wqp),
                    lambda: Yw[:128, :128].zero_(),
                    lambda: (Yw[:128, :128] - ref_w4).abs().max().item(),
                ),
                static_weights=("Wq_t",),
                err_tol=0.2, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "marlin_w4_g128"):
            results.append(eval_tr_workload(
                "marlin_w4_g128", "Marlin W4A16 g=128", f"{Mw}x{Nw}x{Kw}", flops_w4,
                _tr_w4_g128_ptr,
                tr_w4_tiles,
                lambda tc: (
                    (Xw, Wqp, Sgw, Yw, Mw, Nw, Kw),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": Gw},
                    (Mw // tc["BM"], Nw // tc["BN"]),
                    lambda: Yw[:128, :128].zero_(),
                    lambda: (Yw[:128, :128] - ref_w4).abs().max().item(),
                ),
                static_weights=("Wq_ptr",),
                err_tol=0.2, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xw, Wqu, Wqp, Sgw, Yw, ref_w4
        torch.cuda.empty_cache()

    # 5. W4A16 g=128 SwiGLU Fused MLP (512x4096x4096, TileLang + Triton)
    M4s, N4s, K4s, G4s = (128, 256, 256, 128) if args.smoke else (512, 4096, 4096, 128)
    if _should_run("tilelang", "w4a16_swiglu") or _should_run("triton", "w4a16_swiglu"):
        X4s = torch.randn(M4s, K4s, device="cuda", dtype=torch.float16) * 0.015
        Wgu4 = torch.randint(0, 16, (K4s, N4s), device="cuda", dtype=torch.uint8)
        Wuu4 = torch.randint(0, 16, (K4s, N4s), device="cuda", dtype=torch.uint8)
        Wgp4 = _pack_subbyte_last_dim(Wgu4, 4).contiguous()
        Wup4 = _pack_subbyte_last_dim(Wuu4, 4).contiguous()
        Sg4 = torch.rand(K4s // G4s, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Su4 = torch.rand(K4s // G4s, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Y4s = torch.empty(M4s, N4s, device="cuda", dtype=torch.float16)
        cg4_r = X4s[:128].float() @ ((Wgu4[:, :128].float() - 8.0) * Sg4[:, :128].float().repeat_interleave(G4s, dim=0))
        cu4_r = X4s[:128].float() @ ((Wuu4[:, :128].float() - 8.0) * Su4[:, :128].float().repeat_interleave(G4s, dim=0))
        ref_w4sw = (torch.nn.functional.silu(cg4_r) * cu4_r).half()
        flops_w4sw = 4.0 * M4s * N4s * K4s
        tl_w4s_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
            ]
        )
        tr_w4s_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
            ]
        )
        if _should_run("tilelang", "w4a16_swiglu"):
            results.append(eval_tl_workload(
                "w4a16_swiglu", "W4A16 g=128 SwiGLU MLP", f"{M4s}x{N4s}x{K4s}", flops_w4sw,
                tl_w4s_tiles,
                lambda tc: _make_w4a16_swiglu_pf(M4s, N4s, K4s, G4s, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wgp, wup: (lambda: art.kernel(X4s, wgp, Sg4, wup, Su4, Y4s)))(
                        art.repack_fns["Wgq_t"](Wgp4) if "Wgq_t" in art.repack_fns else Wgp4,
                        art.repack_fns["Wuq_t"](Wup4) if "Wuq_t" in art.repack_fns else Wup4,
                    ),
                    lambda: Y4s[:128, :128].zero_(),
                    lambda: (Y4s[:128, :128] - ref_w4sw).abs().max().item(),
                ),
                static_weights=("Wgq_t", "Wuq_t"),
                err_tol=0.2, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w4a16_swiglu"):
            results.append(eval_tr_workload(
                "w4a16_swiglu", "W4A16 g=128 SwiGLU MLP", f"{M4s}x{N4s}x{K4s}", flops_w4sw,
                _tr_w4a16_swiglu_ptr,
                tr_w4s_tiles,
                lambda tc: (
                    (X4s, Wgp4, Wup4, Sg4, Su4, Y4s, M4s, N4s, K4s),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": G4s},
                    (M4s // tc["BM"], N4s // tc["BN"]),
                    lambda: Y4s[:128, :128].zero_(),
                    lambda: (Y4s[:128, :128] - ref_w4sw).abs().max().item(),
                ),
                static_weights=("Wg_ptr", "Wu_ptr"),
                err_tol=0.2, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del X4s, Wgu4, Wuu4, Wgp4, Wup4, Sg4, Su4, Y4s, ref_w4sw, cg4_r, cu4_r
        torch.cuda.empty_cache()

    # 6. W8A16 Fused QKV Projection (512x4096x4096, 3-weight INT8, TileLang + Triton)
    Mq, Nq, Kq = (128, 256, 256) if args.smoke else (512, 4096, 4096)
    if _should_run("tilelang", "w8a16_qkv") or _should_run("triton", "w8a16_qkv"):
        Xq = torch.randn(Mq, Kq, device="cuda", dtype=torch.float16) * 0.04
        Wq_q = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Wk_q = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Wv_q = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Sqq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Skq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Svq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Yq = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Yk = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Yv = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        ref_qq = (Xq[:128].float() @ (Wq_q[:, :128].float() * Sqq[:128].float()[None, :])).half()
        ref_kq = (Xq[:128].float() @ (Wk_q[:, :128].float() * Skq[:128].float()[None, :])).half()
        ref_vq = (Xq[:128].float() @ (Wv_q[:, :128].float() * Svq[:128].float()[None, :])).half()
        flops_qkv = 6.0 * Mq * Nq * Kq

        def _clear_qkv() -> None:
            Yq[:128, :128].zero_()
            Yk[:128, :128].zero_()
            Yv[:128, :128].zero_()

        def _err_qkv() -> float:
            return max(
                (Yq[:128, :128] - ref_qq).abs().max().item(),
                (Yk[:128, :128] - ref_kq).abs().max().item(),
                (Yv[:128, :128] - ref_vq).abs().max().item(),
            )

        tl_qkv_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
            ]
        )
        tr_qkv_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
            ]
        )
        if _should_run("tilelang", "w8a16_qkv"):
            results.append(eval_tl_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", f"{Mq}x{Nq}x{Kq}", flops_qkv,
                tl_qkv_tiles,
                lambda tc: _make_w8a16_qkv_int8_pf(Mq, Nq, Kq, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wqp, wkp, wvp: (lambda: art.kernel(Xq, wqp, Sqq, wkp, Skq, wvp, Svq, Yq, Yk, Yv)))(
                        art.repack_fns["Wq_t"](Wq_q) if "Wq_t" in art.repack_fns else Wq_q,
                        art.repack_fns["Wk_t"](Wk_q) if "Wk_t" in art.repack_fns else Wk_q,
                        art.repack_fns["Wv_t"](Wv_q) if "Wv_t" in art.repack_fns else Wv_q,
                    ),
                    _clear_qkv,
                    _err_qkv,
                ),
                static_weights=("Wq_t", "Wk_t", "Wv_t", "Sq_t", "Sk_t", "Sv_t"),
                err_tol=0.15, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w8a16_qkv"):
            results.append(eval_tr_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", f"{Mq}x{Nq}x{Kq}", flops_qkv,
                _tr_w8a16_qkv_int8_ptr,
                tr_qkv_tiles,
                lambda tc: (
                    (Xq, Wq_q, Wk_q, Wv_q, Sqq, Skq, Svq, Yq, Yk, Yv, Mq, Nq, Kq),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Mq // tc["BM"], Nq // tc["BN"]),
                    _clear_qkv,
                    _err_qkv,
                ),
                static_weights=("Wq_ptr", "Wk_ptr", "Wv_ptr"),
                err_tol=0.15, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xq, Wq_q, Wk_q, Wv_q, Sqq, Skq, Svq, Yq, Yk, Yv, ref_qq, ref_kq, ref_vq
        torch.cuda.empty_cache()

    # 7. W8A8 SmoothQuant Fused SwiGLU MLP (2048x4096x4096, A100 624 TOPS INT8 Tensor Cores!)
    if _should_run("tilelang", "w8a8_swiglu_sq") or _should_run("triton", "w8a8_swiglu_sq"):
        Ms, Ns, Ks = (256, 256, 256) if args.smoke else (2048, 4096, 4096)
        Xs_i8 = torch.randint(-8, 8, (Ms, Ks), dtype=torch.int8, device="cuda")
        Wg_i8 = torch.randint(-8, 8, (Ks, Ns), dtype=torch.int8, device="cuda")
        Wu_i8 = torch.randint(-8, 8, (Ks, Ns), dtype=torch.int8, device="cuda")
        Sx_sq = torch.rand(Ms, dtype=torch.float32, device="cuda") * 0.05 + 0.01
        Sg_sq = torch.rand(Ns, dtype=torch.float32, device="cuda") * 0.05 + 0.01
        Su_sq = torch.rand(Ns, dtype=torch.float32, device="cuda") * 0.05 + 0.01
        Ys_sq = torch.empty((Ms, Ns), dtype=torch.float16, device="cuda")
        gv_ref = (Xs_i8[:128].float() @ Wg_i8[:, :128].float()) * Sx_sq[:128, None] * Sg_sq[None, :128]
        uv_ref = (Xs_i8[:128].float() @ Wu_i8[:, :128].float()) * Sx_sq[:128, None] * Su_sq[None, :128]
        ref_sq = (torch.nn.functional.silu(gv_ref) * uv_ref).half()
        flops_sq = 4.0 * Ms * Ns * Ks
        tl_sq_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 128, "threads": 256},
            ]
        )
        tr_sq_tiles = (
            [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
            if args.smoke else
            [
                {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
            ]
        )
        if _should_run("tilelang", "w8a8_swiglu_sq"):
            results.append(eval_tl_workload(
                "w8a8_swiglu_sq", "W8A8 SmoothQuant SwiGLU", f"{Ms}x{Ns}x{Ks}", flops_sq,
                tl_sq_tiles,
                lambda tc: _make_w8a8_swiglu_sq_pf(Ms, Ns, Ks, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wgp, wup: (lambda: art.kernel(Xs_i8, wgp, wup, Sx_sq, Sg_sq, Su_sq, Ys_sq)))(
                        art.repack_fns["Wg"](Wg_i8) if "Wg" in art.repack_fns else Wg_i8,
                        art.repack_fns["Wu"](Wu_i8) if "Wu" in art.repack_fns else Wu_i8,
                    ),
                    lambda: Ys_sq[:128, :128].zero_(),
                    lambda: (Ys_sq[:128, :128] - ref_sq).abs().max().item(),
                ),
                static_weights=("Wg", "Wu"),
                err_tol=0.15, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w8a8_swiglu_sq"):
            results.append(eval_tr_workload(
                "w8a8_swiglu_sq", "W8A8 SmoothQuant SwiGLU", f"{Ms}x{Ns}x{Ks}", flops_sq,
                _tr_w8a8_swiglu_sq_ptr,
                tr_sq_tiles,
                lambda tc: (
                    (Xs_i8, Wg_i8, Wu_i8, Sx_sq, Sg_sq, Su_sq, Ys_sq, Ms, Ns, Ks),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Ms // tc["BM"], Ns // tc["BN"]),
                    lambda: Ys_sq[:128, :128].zero_(),
                    lambda: (Ys_sq[:128, :128] - ref_sq).abs().max().item(),
                ),
                static_weights=("Wg_ptr", "Wu_ptr"),
                err_tol=0.15, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xs_i8, Wg_i8, Wu_i8, Sx_sq, Sg_sq, Su_sq, Ys_sq, ref_sq
        torch.cuda.empty_cache()

    # 8. Two-GEMM Chained FP16 (R=1, 256x32x64x128x64 — hits A100 83KB 2-CTA cliff!)
    if _should_run("tilelang", "two_gemm") or _should_run("triton", "two_gemm"):
        B2, S2, M2, N2, K2 = (8, 4, 64, 128, 64) if args.smoke else (256, 32, 64, 128, 64)
        A2 = torch.randn(B2, S2, M2, K2, device="cuda", dtype=torch.float16) * 0.1
        B2_t = torch.randn(B2, S2, K2, N2, device="cuda", dtype=torch.float16) * 0.1
        D2 = torch.randn(B2, S2, M2, N2, device="cuda", dtype=torch.float16) * 0.1
        Y2 = torch.empty((B2, N2, N2), device="cuda", dtype=torch.float16)
        flops_2g = float(B2 * S2 * (2 * M2 * N2 * K2 + 2 * N2 * N2 * M2))
        ref2 = torch.zeros((1, N2, N2), device="cuda", dtype=torch.float32)
        for step in range(S2):
            s_ref = torch.relu(A2[0, step].float() @ B2_t[0, step].float()).to(torch.float16).float()
            ref2[0] += s_ref.t() @ D2[0, step].float()
        ref2 = ref2.to(torch.float16)

        if _should_run("tilelang", "two_gemm"):
            results.append(eval_tl_workload(
                "two_gemm", "Two-GEMM Chained (R=1)", f"{B2}x{S2}x{M2}x{N2}x{K2}", flops_2g,
                [{"threads": 128}] if args.smoke else [{"threads": 128}, {"threads": 256}],
                lambda tc: _make_two_gemm_pf(B2, S2, M2, N2, K2, tc["threads"]),
                lambda art: (
                    lambda: art.kernel(A2, B2_t, D2, Y2),
                    lambda: Y2[:1].zero_(),
                    lambda: (Y2[:1] - ref2).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=min(bdg, 20), per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()

        if _should_run("triton", "two_gemm"):
            results.append(eval_tr_workload(
                "two_gemm", "Two-GEMM Chained (R=1)", f"{B2}x{S2}x{M2}x{N2}x{K2}", flops_2g,
                _tr_two_gemm_ptr,
                [{"num_warps": 4}] if args.smoke else [{"num_warps": 4}, {"num_warps": 8}],
                lambda _tc: (
                    (A2, B2_t, D2, Y2),
                    {"BM": M2, "BN": N2, "BK": K2, "STEPS": S2},
                    (B2,),
                    lambda: Y2[:1].zero_(),
                    lambda: (Y2[:1] - ref2).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=min(bdg, 20), per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del A2, B2_t, D2, Y2, ref2
        torch.cuda.empty_cache()

    # 9. FP16 Causal FlashAttention (16x4096x4096x128, causal_mask_peel; matches FA2/cuDNN/CUTLASS!)
    Ba, Ha, Sa, Da = (2, 256, 256, 128) if args.smoke else (16, 4096, 4096, 128)
    if _should_run("tilelang", "fp16_fa_causal") or _should_run("triton", "fp16_fa_causal"):
        sc_fa16 = 1.4426950408889634 / math.sqrt(Da)
        Qc = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
        Kc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        Vc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        Oc = torch.empty(Ba, Ha, Da, device="cuda", dtype=torch.float16)
        q_chk = min(Ha, 256)
        qi = torch.arange(q_chk, device="cuda")[:, None]
        ki = torch.arange(Sa, device="cuda")[None, :]
        ref_fac = (
            torch.softmax(((Qc[0, :q_chk].float() @ Kc[0].float().T) / math.sqrt(Da)).masked_fill(qi < ki, float("-inf")), dim=-1)
            @ Vc[0].float()
        ).half()
        flops_fac = 2.0 * Ba * Ha * Sa * Da
        if _should_run("tilelang", "fp16_fa_causal"):
            results.append(eval_tl_workload(
                "fp16_fa_causal", "FP16 Causal FA", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fac,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_fp16_fa_causal_a100_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qc, Kc, Vc, Oc),
                    lambda: Oc[0, :q_chk].zero_(),
                    lambda: (Oc[0, :q_chk] - ref_fac).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "fp16_fa_causal"):
            results.append(eval_tr_workload(
                "fp16_fa_causal", "FP16 Causal FA", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fac,
                _tr_fp16_fa_causal_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qc, Kc, Vc, Oc, Sa),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Da, "SCALE": sc_fa16},
                    (Ha // tc["BM"], Ba),
                    lambda: Oc[0, :q_chk].zero_(),
                    lambda: (Oc[0, :q_chk] - ref_fac).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qc, Kc, Vc, Oc, ref_fac
        torch.cuda.empty_cache()

    # 10. FP16 Causal 8:1 GQA FlashAttention (32x4096x4096x128; matches FA2/cuDNN/CUTLASS GQA!)
    HQg, HKVg, Sg, Dg = (8, 2, 256, 128) if args.smoke else (32, 4, 4096, 128)
    if _should_run("tilelang", "fp16_gqa_causal") or _should_run("triton", "fp16_gqa_causal"):
        GQA_r = HQg // HKVg
        sc_gqa = 1.4426950408889634 / math.sqrt(Dg)
        Qg = torch.randn(HQg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
        Kg = torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
        Vg = torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
        Og = torch.empty(HQg, Sg, Dg, device="cuda", dtype=torch.float16)
        q_chk = min(Sg, 256)
        chk_h = min(9, HQg - 1)
        chk_kv = chk_h // GQA_r
        qig = torch.arange(q_chk, device="cuda")[:, None]
        kig = torch.arange(Sg, device="cuda")[None, :]
        ref_gqa = (
            torch.softmax(((Qg[chk_h, :q_chk].float() @ Kg[chk_kv].float().T) / math.sqrt(Dg)).masked_fill(qig < kig, float("-inf")), dim=-1)
            @ Vg[chk_kv].float()
        ).half()
        flops_gqa = 2.0 * HQg * Sg * Sg * Dg
        if _should_run("tilelang", "fp16_gqa_causal"):
            results.append(eval_tl_workload(
                "fp16_gqa_causal", "FP16 Causal GQA (8:1)", f"{HQg}x{Sg}x{Sg}x{Dg}", flops_gqa,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_fp16_gqa_causal_pf(HQg, HKVg, Sg, Dg, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qg, Kg, Vg, Og),
                    lambda: Og[chk_h, :q_chk].zero_(),
                    lambda: (Og[chk_h, :q_chk] - ref_gqa).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "fp16_gqa_causal"):
            results.append(eval_tr_workload(
                "fp16_gqa_causal", "FP16 Causal GQA (8:1)", f"{HQg}x{Sg}x{Sg}x{Dg}", flops_gqa,
                _tr_fp16_gqa_causal_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qg, Kg, Vg, Og, Sg),
                    {"GQA": GQA_r, "BM": tc["BM"], "BN": tc["BN"], "D": Dg, "SCALE": sc_gqa},
                    (Sg // tc["BM"], HQg),
                    lambda: Og[chk_h, :q_chk].zero_(),
                    lambda: (Og[chk_h, :q_chk] - ref_gqa).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qg, Kg, Vg, Og, ref_gqa
        torch.cuda.empty_cache()

    # 11. DeepSeek-V3 FP16 Shared-KV MLA (16x4096x4096 D128+64; matches CUTLASS/FA2 MLA!)
    Bms, Hms, Sms, Dms, Dpems = (2, 256, 256, 128, 64) if args.smoke else (16, 4096, 4096, 128, 64)
    if _should_run("tilelang", "deepseek_mla_shared_fp16") or _should_run("triton", "deepseek_mla_shared_fp16"):
        sc_ms = 1.4426950408889634 / math.sqrt(Dms + Dpems)
        Qms = torch.randn(Bms, Hms, Dms, device="cuda", dtype=torch.float16) * 0.25
        Qpms = torch.randn(Bms, Hms, Dpems, device="cuda", dtype=torch.float16) * 0.25
        Cms = torch.randn(Bms, Sms, Dms, device="cuda", dtype=torch.float16) * 0.25
        Kpms = torch.randn(Bms, Sms, Dpems, device="cuda", dtype=torch.float16) * 0.25
        Oms = torch.empty(Bms, Hms, Dms, device="cuda", dtype=torch.float16)
        q_chk = min(Hms, 256)
        ref_ms = (
            torch.softmax(
                (Qms[0, :q_chk].float() @ Cms[0].float().T + Qpms[0, :q_chk].float() @ Kpms[0].float().T)
                / math.sqrt(Dms + Dpems),
                dim=-1,
            )
            @ Cms[0].float()
        ).half()
        flops_ms = 2.0 * Bms * Hms * Sms * (2 * Dms + Dpems)
        if _should_run("tilelang", "deepseek_mla_shared_fp16"):
            results.append(eval_tl_workload(
                "deepseek_mla_shared_fp16", "DeepSeek Shared-KV MLA", f"{Bms}x{Hms}x{Sms} D{Dms}+{Dpems}", flops_ms,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_deepseek_mla_shared_fp16_pf(Bms, Hms, Sms, Dms, Dpems, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qms, Qpms, Cms, Kpms, Oms),
                    lambda: Oms[0, :q_chk].zero_(),
                    lambda: (Oms[0, :q_chk] - ref_ms).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "deepseek_mla_shared_fp16"):
            results.append(eval_tr_workload(
                "deepseek_mla_shared_fp16", "DeepSeek Shared-KV MLA", f"{Bms}x{Hms}x{Sms} D{Dms}+{Dpems}", flops_ms,
                _tr_mla_shared_fp16_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qms, Qpms, Cms, Kpms, Oms, Hms, Sms),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Dms, "DPE": Dpems, "SCALE": sc_ms},
                    (Hms // tc["BM"], Bms),
                    lambda: Oms[0, :q_chk].zero_(),
                    lambda: (Oms[0, :q_chk] - ref_ms).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qms, Qpms, Cms, Kpms, Oms, ref_ms
        torch.cuda.empty_cache()

    # 12 & 13. INT8 FlashAttention (VT Prefix-Cache + V:(S,D) Dynamic R=1, SM80 m16n8k32)
    if any(_should_run(b, w) for b in ("tilelang", "triton") for w in ("int8_fa", "int8_fa_v_sd")):
        scale_val = (1.0 / (Da ** 0.5)) * 1.44269504 * 0.01
        Q_i8 = torch.randint(-8, 8, (Ba, Ha, Da), dtype=torch.int8, device="cuda")
        K_i8 = torch.randint(-8, 8, (Ba, Sa, Da), dtype=torch.int8, device="cuda")
        V_i8 = torch.randint(-8, 8, (Ba, Sa, Da), dtype=torch.int8, device="cuda")
        VT_i8 = V_i8.transpose(-1, -2).contiguous()
        O_fa = torch.empty((Ba, Ha, Da), dtype=torch.float16, device="cuda")
        q_chk = min(Ha, 256)
        s_ref_f = (Q_i8[0, :q_chk].float() @ K_i8[0].float().T) * scale_val
        p_ref = torch.exp2(s_ref_f - s_ref_f.max(dim=-1, keepdim=True).values)
        l_ref = p_ref.sum(dim=-1, keepdim=True)
        p_ref_i8 = (p_ref * 127.0).to(torch.int8).float()
        ref_fa = ((p_ref_i8 @ V_i8[0].float()) / (l_ref * 127.0 + 1e-6)).half()
        flops_fa = float(4 * Ba * Ha * Sa * Da)

        if _should_run("tilelang", "int8_fa"):
            results.append(eval_tl_workload(
                "int8_fa", "INT8 FA VT:(D,S)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                [{"BM": 64, "BN": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BN": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "threads": 128},
                ],
                lambda tc: _make_int8_fa_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BN"], tc["threads"], scale_val),
                lambda art: (
                    (lambda vp: (lambda: art.kernel(Q_i8, K_i8, vp, O_fa)))(art.repack_fns["VT_t"](VT_i8) if "VT_t" in art.repack_fns else VT_i8),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=("VT_t",),
                err_tol=0.35, max_stages=4,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()

        if _should_run("triton", "int8_fa"):
            results.append(eval_tr_workload(
                "int8_fa", "INT8 FA VT:(D,S)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                int8_fa_kernel,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Q_i8, K_i8, VT_i8, O_fa, Sa),
                    {"Q_LEN": Ha, "D": Da, "BM": tc["BM"], "BN": tc["BN"], "SCALE_VAL": scale_val},
                    (Ha // tc["BM"], Ba),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=("VT_ptr",),
                err_tol=0.35, max_stages=4,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()

        if _should_run("tilelang", "int8_fa_v_sd"):
            results.append(eval_tl_workload(
                "int8_fa_v_sd", "INT8 FA V:(S,D) (R=1)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                [{"BM": 64, "BN": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BN": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "threads": 128},
                ],
                lambda tc: _make_int8_fa_v_sd_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BN"], tc["threads"], scale_val),
                lambda art: (
                    lambda: art.kernel(Q_i8, K_i8, V_i8, O_fa),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=(),
                err_tol=0.35, max_stages=4,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()

        if _should_run("triton", "int8_fa_v_sd"):
            results.append(eval_tr_workload(
                "int8_fa_v_sd", "INT8 FA V:(S,D) (R=1)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                _tr_int8_fa_v_sd_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Q_i8, K_i8, V_i8, O_fa, Sa),
                    {"Q_LEN": Ha, "D": Da, "BM": tc["BM"], "BN": tc["BN"], "SCALE_VAL": scale_val},
                    (Ha // tc["BM"], Ba),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=(),
                err_tol=0.35, max_stages=4,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()

        del Q_i8, K_i8, V_i8, VT_i8, O_fa, ref_fa
        torch.cuda.empty_cache()

    # 10b. DeepSeek-V3 Exact Causal Prefill MLA (16x4096x4096, D_nope=128, D_pe=64, D_v=128; vs FA2/CUTLASS!)
    if _should_run("tilelang", "deepseek_mla_prefill_fp16") or _should_run("triton", "deepseek_mla_prefill_fp16"):
        Bmp, Hmp, Smp, Dmp, Dpemp = (2, 256, 256, 128, 64) if args.smoke else (16, 4096, 4096, 128, 64)
        sc_mp = 1.4426950408889634 / math.sqrt(Dmp + Dpemp)
        Qmp = torch.randn(Bmp, Hmp, Dmp, device="cuda", dtype=torch.float16) * 0.25
        Qpmp = torch.randn(Bmp, Hmp, Dpemp, device="cuda", dtype=torch.float16) * 0.25
        Kmp = torch.randn(Bmp, Smp, Dmp, device="cuda", dtype=torch.float16) * 0.25
        Kpmp = torch.randn(Bmp, Smp, Dpemp, device="cuda", dtype=torch.float16) * 0.25
        Vmp = torch.randn(Bmp, Smp, Dmp, device="cuda", dtype=torch.float16) * 0.25
        Omp = torch.empty(Bmp, Hmp, Dmp, device="cuda", dtype=torch.float16)
        q_chk = min(Hmp, 256)
        qimp = torch.arange(q_chk, device="cuda")[:, None]
        kimp = torch.arange(Smp, device="cuda")[None, :]
        ref_mp = (
            torch.softmax(
                ((Qmp[0, :q_chk].float() @ Kmp[0].float().T + Qpmp[0, :q_chk].float() @ Kpmp[0].float().T)
                 / math.sqrt(Dmp + Dpemp)).masked_fill(qimp < kimp, float("-inf")),
                dim=-1,
            )
            @ Vmp[0].float()
        ).half()
        flops_mp = 1.0 * Bmp * Hmp * Smp * (2 * Dmp + Dpemp)  # causal = 0.5 * 2 * ...
        if _should_run("tilelang", "deepseek_mla_prefill_fp16"):
            results.append(eval_tl_workload(
                "deepseek_mla_prefill_fp16", "DeepSeek-V3 Prefill MLA", f"{Bmp}x{Hmp}x{Smp} D128+64->128", flops_mp,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_deepseek_mla_prefill_fp16_pf(Bmp, Hmp, Smp, Dmp, Dpemp, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp),
                    lambda: Omp[0, :q_chk].zero_(),
                    lambda: (Omp[0, :q_chk] - ref_mp).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "deepseek_mla_prefill_fp16"):
            results.append(eval_tr_workload(
                "deepseek_mla_prefill_fp16", "DeepSeek-V3 Prefill MLA", f"{Bmp}x{Hmp}x{Smp} D128+64->128", flops_mp,
                _tr_mla_prefill_fp16_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp, Hmp, Smp),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Dmp, "DPE": Dpemp, "SCALE": sc_mp},
                    (Hmp // tc["BM"], Bmp),
                    lambda: Omp[0, :q_chk].zero_(),
                    lambda: (Omp[0, :q_chk] - ref_mp).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp, ref_mp
        torch.cuda.empty_cache()

    # 11. INT8 KV-Cache Causal FlashAttention (16x4096x4096x128; dynamic R=1 online dequant!)
    if _should_run("tilelang", "kv8_fa_causal") or _should_run("triton", "kv8_fa_causal"):
        sc_kv8 = 1.4426950408889634 / math.sqrt(Da)
        Qkv = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
        Kkv = torch.randint(-64, 64, (Ba, Sa, Da), device="cuda", dtype=torch.int8)
        Vkv = torch.randint(-64, 64, (Ba, Sa, Da), device="cuda", dtype=torch.int8)
        Kskv = torch.rand(Ba, Sa, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Vskv = torch.rand(Ba, Sa, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Okv = torch.empty(Ba, Ha, Da, device="cuda", dtype=torch.float16)
        q_chk = min(Ha, 256)
        qikv = torch.arange(q_chk, device="cuda")[:, None]
        kikv = torch.arange(Sa, device="cuda")[None, :]
        ref_kv8 = (
            torch.softmax(
                ((Qkv[0, :q_chk].float() @ (Kkv[0].float() * Kskv[0, :, None]).T) / math.sqrt(Da)).masked_fill(qikv < kikv, float("-inf")),
                dim=-1,
            )
            @ (Vkv[0].float() * Vskv[0, :, None])
        ).half()
        flops_kv8 = 2.0 * Ba * Ha * Sa * Da
        if _should_run("tilelang", "kv8_fa_causal"):
            results.append(eval_tl_workload(
                "kv8_fa_causal", "INT8 KV-Cache Causal FA", f"{Ba}x{Ha}x{Sa}x{Da}", flops_kv8,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_kv8_fa_causal_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qkv, Kkv, Vkv, Kskv, Vskv, Okv),
                    lambda: Okv[0, :q_chk].zero_(),
                    lambda: (Okv[0, :q_chk] - ref_kv8).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "kv8_fa_causal"):
            results.append(eval_tr_workload(
                "kv8_fa_causal", "INT8 KV-Cache Causal FA", f"{Ba}x{Ha}x{Sa}x{Da}", flops_kv8,
                _tr_kv8_fa_causal_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qkv, Kkv, Vkv, Kskv, Vskv, Okv, Sa),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Da, "SCALE": sc_kv8},
                    (Ha // tc["BM"], Ba),
                    lambda: Okv[0, :q_chk].zero_(),
                    lambda: (Okv[0, :q_chk] - ref_kv8).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qkv, Kkv, Vkv, Kskv, Vskv, Okv, ref_kv8
        torch.cuda.empty_cache()

    # 12. SageAttention (ICLR 2025: INT8 Q@K^T (624 TOPS) + FP16 P@V, Causal, 16x4096x4096x128)
    if _should_run("tilelang", "sage_attn_int8_qk") or _should_run("triton", "sage_attn_int8_qk"):
        sc_sg = 1.4426950408889634 / math.sqrt(Da)
        Qsg = torch.randint(-64, 64, (Ba, Ha, Da), device="cuda", dtype=torch.int8)
        Ksg = torch.randint(-64, 64, (Ba, Sa, Da), device="cuda", dtype=torch.int8)
        Vsg = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        Qssg = torch.rand(Ba, Ha, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Kssg = torch.rand(Ba, Sa, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Osg = torch.empty(Ba, Ha, Da, device="cuda", dtype=torch.float16)
        q_chk = min(Ha, 256)
        qisg = torch.arange(q_chk, device="cuda")[:, None]
        kisg = torch.arange(Sa, device="cuda")[None, :]
        ref_sg = (
            torch.softmax(
                ((Qsg[0, :q_chk].float() @ Ksg[0].float().T) * (Qssg[0, :q_chk, None] * Kssg[0, None, :] / math.sqrt(Da))).masked_fill(qisg < kisg, float("-inf")),
                dim=-1,
            )
            @ Vsg[0].float()
        ).half()
        flops_sg = 2.0 * Ba * Ha * Sa * Da
        if _should_run("tilelang", "sage_attn_int8_qk"):
            results.append(eval_tl_workload(
                "sage_attn_int8_qk", "SageAttention (INT8 QK+FP16 PV)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_sg,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_sage_attn_int8_qk_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qsg, Ksg, Vsg, Qssg, Kssg, Osg),
                    lambda: Osg[0, :q_chk].zero_(),
                    lambda: (Osg[0, :q_chk] - ref_sg).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "sage_attn_int8_qk"):
            results.append(eval_tr_workload(
                "sage_attn_int8_qk", "SageAttention (INT8 QK+FP16 PV)", f"{Ba}x{Ha}x{Sa}x{Da}", flops_sg,
                _tr_sage_attn_int8_qk_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Qsg, Ksg, Vsg, Qssg, Kssg, Osg, Sa),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Da, "SCALE": sc_sg},
                    (Ha // tc["BM"], Ba),
                    lambda: Osg[0, :q_chk].zero_(),
                    lambda: (Osg[0, :q_chk] - ref_sg).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qsg, Ksg, Vsg, Qssg, Kssg, Osg, ref_sg
        torch.cuda.empty_cache()

    # 13. Mamba-2 / RetNet Causal Decay Dual-Form SSD (ICML 2024: 16x4096x4096 D64->128)
    if _should_run("tilelang", "mamba2_ssd_causal") or _should_run("triton", "mamba2_ssd_causal"):
        Dn_m, Dh_m = 64, 128
        C_m = torch.randn(Ba, Sa, Dn_m, device="cuda", dtype=torch.float16) * 0.2
        B_m = torch.randn(Ba, Sa, Dn_m, device="cuda", dtype=torch.float16) * 0.2
        X_m = torch.randn(Ba, Sa, Dh_m, device="cuda", dtype=torch.float16) * 0.2
        dA_m = -torch.rand(Ba, Sa, device="cuda", dtype=torch.float32) * 0.08 - 0.01
        G_m = torch.cumsum(dA_m, dim=-1)
        Y_m = torch.empty(Ba, Sa, Dh_m, device="cuda", dtype=torch.float16)
        q_chk = min(Sa, 256)
        qim = torch.arange(q_chk, device="cuda")[:, None]
        kim = torch.arange(Sa, device="cuda")[None, :]
        decay_m = torch.where(qim >= kim, torch.exp2(G_m[0, :q_chk, None] - G_m[0, None, :]), torch.zeros(q_chk, Sa, device="cuda"))
        ref_m2 = (((C_m[0, :q_chk].float() @ B_m[0].float().T) * decay_m) @ X_m[0].float()).half()
        flops_m2 = 1.0 * Ba * Sa * Sa * (Dn_m + Dh_m)  # causal = 0.5 * 2 * ...
        if _should_run("tilelang", "mamba2_ssd_causal"):
            results.append(eval_tl_workload(
                "mamba2_ssd_causal", "Mamba-2 Causal Decay SSD", f"{Ba}x{Sa}x{Sa} D{Dn_m}->{Dh_m}", flops_m2,
                [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_mamba2_ssd_causal_pf(Ba, Sa, Dn_m, Dh_m, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(C_m, B_m, X_m, G_m, Y_m),
                    lambda: Y_m[0, :q_chk].zero_(),
                    lambda: (Y_m[0, :q_chk] - ref_m2).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "mamba2_ssd_causal"):
            results.append(eval_tr_workload(
                "mamba2_ssd_causal", "Mamba-2 Causal Decay SSD", f"{Ba}x{Sa}x{Sa} D{Dn_m}->{Dh_m}", flops_m2,
                _tr_mamba2_ssd_causal_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (C_m, B_m, X_m, G_m, Y_m, Sa),
                    {"BM": tc["BM"], "BN": tc["BN"], "DN": Dn_m, "DH": Dh_m},
                    (Sa // tc["BM"], Ba),
                    lambda: Y_m[0, :q_chk].zero_(),
                    lambda: (Y_m[0, :q_chk] - ref_m2).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del C_m, B_m, X_m, dA_m, G_m, Y_m, decay_m, ref_m2
        torch.cuda.empty_cache()

    # 14-16. Real 624-TOPS A100 INT8 / W4A8 LLM Production Kernels (SmoothQuant QKV, SmoothQuant Llama-3 70B FFN, QServe W4A8)
    tl_i8_sq_tiles = (
        [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 128, "BK": 128, "threads": 256},
        ]
    )
    tr_i8_sq_tiles = (
        [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
        ]
    )

    if _should_run("tilelang", "w8a8_qkv_sq") or _should_run("triton", "w8a8_qkv_sq"):
        Mq8, Nq8, Kq8 = (128, 256, 256) if args.smoke else (512, 4096, 4096)
        Xq8 = torch.randint(-8, 8, (Mq8, Kq8), device="cuda", dtype=torch.int8)
        Wq8 = torch.randint(-8, 8, (Kq8, Nq8), device="cuda", dtype=torch.int8)
        Wk8 = torch.randint(-8, 8, (Kq8, Nq8), device="cuda", dtype=torch.int8)
        Wv8 = torch.randint(-8, 8, (Kq8, Nq8), device="cuda", dtype=torch.int8)
        Sx8 = torch.rand(Mq8, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        Sq8 = torch.rand(Nq8, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        Sk8 = torch.rand(Nq8, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        Sv8 = torch.rand(Nq8, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        Yq8 = torch.empty(Mq8, Nq8, device="cuda", dtype=torch.float16)
        Yk8 = torch.empty(Mq8, Nq8, device="cuda", dtype=torch.float16)
        Yv8 = torch.empty(Mq8, Nq8, device="cuda", dtype=torch.float16)
        rq8 = ((Xq8[:128].float() @ Wq8[:, :128].float()) * Sx8[:128, None] * Sq8[None, :128]).half()
        rk8 = ((Xq8[:128].float() @ Wk8[:, :128].float()) * Sx8[:128, None] * Sk8[None, :128]).half()
        rv8 = ((Xq8[:128].float() @ Wv8[:, :128].float()) * Sx8[:128, None] * Sv8[None, :128]).half()
        flops_q8 = 6.0 * Mq8 * Nq8 * Kq8
        if _should_run("tilelang", "w8a8_qkv_sq"):
            results.append(eval_tl_workload(
                "w8a8_qkv_sq", "W8A8 SmoothQuant QKV", f"{Mq8}x{Nq8}x{Kq8}", flops_q8,
                tl_i8_sq_tiles,
                lambda tc: _make_w8a8_qkv_sq_pf(Mq8, Nq8, Kq8, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wqp, wkp, wvp: (lambda: art.kernel(Xq8, wqp, wkp, wvp, Sx8, Sq8, Sk8, Sv8, Yq8, Yk8, Yv8)))(
                        art.repack_fns["Wq"](Wq8) if "Wq" in art.repack_fns else Wq8,
                        art.repack_fns["Wk"](Wk8) if "Wk" in art.repack_fns else Wk8,
                        art.repack_fns["Wv"](Wv8) if "Wv" in art.repack_fns else Wv8,
                    ),
                    lambda: (Yq8[:128, :128].zero_(), Yk8[:128, :128].zero_(), Yv8[:128, :128].zero_()),
                    lambda: max(
                        (Yq8[:128, :128] - rq8).abs().max().item(),
                        (Yk8[:128, :128] - rk8).abs().max().item(),
                        (Yv8[:128, :128] - rv8).abs().max().item(),
                    ),
                ),
                static_weights=("Wq", "Wk", "Wv", "Sq", "Sk", "Sv"),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w8a8_qkv_sq"):
            results.append(eval_tr_workload(
                "w8a8_qkv_sq", "W8A8 SmoothQuant QKV", f"{Mq8}x{Nq8}x{Kq8}", flops_q8,
                _tr_w8a8_qkv_sq_ptr,
                tr_i8_sq_tiles,
                lambda tc: (
                    (Xq8, Wq8, Wk8, Wv8, Sx8, Sq8, Sk8, Sv8, Yq8, Yk8, Yv8, Mq8, Nq8, Kq8),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Mq8 // tc["BM"], Nq8 // tc["BN"]),
                    lambda: (Yq8[:128, :128].zero_(), Yk8[:128, :128].zero_(), Yv8[:128, :128].zero_()),
                    lambda: max(
                        (Yq8[:128, :128] - rq8).abs().max().item(),
                        (Yk8[:128, :128] - rk8).abs().max().item(),
                        (Yv8[:128, :128] - rv8).abs().max().item(),
                    ),
                ),
                static_weights=("Wq_ptr", "Wk_ptr", "Wv_ptr"),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xq8, Wq8, Wk8, Wv8, Sx8, Sq8, Sk8, Sv8, Yq8, Yk8, Yv8, rq8, rk8, rv8
        torch.cuda.empty_cache()

    if _should_run("tilelang", "w8a8_llama3_ffn_sq") or _should_run("triton", "w8a8_llama3_ffn_sq"):
        Ml8, Nl8, Kl8 = (128, 384, 256) if args.smoke else (512, 14336, 8192)
        Xl8 = torch.randint(-8, 8, (Ml8, Kl8), device="cuda", dtype=torch.int8)
        Wl8 = torch.randint(-8, 8, (Kl8, Nl8), device="cuda", dtype=torch.int8)
        Sxl8 = torch.rand(Ml8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Swl8 = torch.rand(Nl8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Yl8 = torch.empty(Ml8, Nl8, device="cuda", dtype=torch.float16)
        refl8 = ((Xl8[:128].float() @ Wl8[:, :128].float()) * Sxl8[:128, None] * Swl8[None, :128]).half()
        flops_l8 = 2.0 * Ml8 * Nl8 * Kl8
        if _should_run("tilelang", "w8a8_llama3_ffn_sq"):
            results.append(eval_tl_workload(
                "w8a8_llama3_ffn_sq", "W8A8 Llama-3 70B FFN", f"{Ml8}x{Nl8}x{Kl8}", flops_l8,
                tl_i8_sq_tiles,
                lambda tc: _make_w8a8_gemm_sq_pf(Ml8, Nl8, Kl8, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(Xl8, wp, Sxl8, Swl8, Yl8)))(
                        art.repack_fns["W"](Wl8) if "W" in art.repack_fns else Wl8,
                    ),
                    lambda: Yl8[:128, :128].zero_(),
                    lambda: (Yl8[:128, :128] - refl8).abs().max().item(),
                ),
                static_weights=("W", "Sw"),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w8a8_llama3_ffn_sq"):
            results.append(eval_tr_workload(
                "w8a8_llama3_ffn_sq", "W8A8 Llama-3 70B FFN", f"{Ml8}x{Nl8}x{Kl8}", flops_l8,
                _tr_w8a8_gemm_sq_ptr,
                tr_i8_sq_tiles,
                lambda tc: (
                    (Xl8, Wl8, Sxl8, Swl8, Yl8, Ml8, Nl8, Kl8),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Ml8 // tc["BM"], Nl8 // tc["BN"]),
                    lambda: Yl8[:128, :128].zero_(),
                    lambda: (Yl8[:128, :128] - refl8).abs().max().item(),
                ),
                static_weights=("W_ptr",),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xl8, Wl8, Sxl8, Swl8, Yl8, refl8
        torch.cuda.empty_cache()

    if _should_run("tilelang", "qserve_w4a8_gemm") or _should_run("triton", "qserve_w4a8_gemm"):
        M48, N48, K48, G48 = (128, 256, 256, 128) if args.smoke else (512, 4096, 4096, 128)
        X48 = torch.randint(-8, 8, (M48, K48), device="cuda", dtype=torch.int8)
        Wqu48 = torch.randint(0, 16, (K48, N48), device="cuda", dtype=torch.uint8)
        Wqp48 = _pack_subbyte_last_dim(Wqu48, 4).contiguous()
        Sg48 = torch.randint(1, 5, (K48 // G48, N48), device="cuda", dtype=torch.int8)
        Sx48 = torch.rand(M48, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Sch48 = torch.rand(N48, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Y48 = torch.empty(M48, N48, device="cuda", dtype=torch.float16)
        Weff48 = ((Wqu48[:, :128].to(torch.int16) - 8) * Sg48[:, :128].to(torch.int16).repeat_interleave(G48, dim=0)).float()
        ref48 = ((X48[:128].float() @ Weff48) * Sx48[:128, None] * Sch48[None, :128]).half()
        flops_48 = 2.0 * M48 * N48 * K48
        if _should_run("tilelang", "qserve_w4a8_gemm"):
            results.append(eval_tl_workload(
                "qserve_w4a8_gemm", "QServe W4A8 g=128 GEMM", f"{M48}x{N48}x{K48}", flops_48,
                tl_i8_sq_tiles,
                lambda tc: _make_qserve_w4a8_pf(M48, N48, K48, G48, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(X48, wp, Sg48, Sx48, Sch48, Y48)))(
                        art.repack_fns["Wq"](Wqp48) if "Wq" in art.repack_fns else Wqp48,
                    ),
                    lambda: Y48[:128, :128].zero_(),
                    lambda: (Y48[:128, :128] - ref48).abs().max().item(),
                ),
                static_weights=("Wq", "Sg", "Sch"),
                make_rs_pf_fn=lambda tc: _make_qserve_w4a8_sr_pf(M48, N48, K48, G48, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "qserve_w4a8_gemm"):
            Sg48_f16 = Sg48.to(torch.float16)
            results.append(eval_tr_workload(
                "qserve_w4a8_gemm", "QServe W4A8 g=128 GEMM", f"{M48}x{N48}x{K48}", flops_48,
                _tr_qserve_w4a8_ptr,
                tr_i8_sq_tiles,
                lambda tc: (
                    (X48, Wqp48, Sg48_f16, Sx48, Sch48, Y48, M48, N48, K48),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": G48},
                    (M48 // tc["BM"], N48 // tc["BN"]),
                    lambda: Y48[:128, :128].zero_(),
                    lambda: (Y48[:128, :128] - ref48).abs().max().item(),
                ),
                static_weights=("Wq_ptr",),
                max_stages=4, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del X48, Wqu48, Wqp48, Sg48, Sx48, Sch48, Y48, Weff48, ref48
        torch.cuda.empty_cache()

    # Final Summary Print
    print("\n" + "#" * 156, flush=True)
    print(
        f"{'Backend':<8} | {'Workload':<25} | {'Shape':<21} | {'Native ms':>9} | {'Pipe1st':>9} | "
        f"{'Lay+NP ms':>9} | {'Joint ms':>9} | {'vsNat':>6} | {'vsPF':>6} | {'vsLayNP':>7} | {'Clk':>5}",
        flush=True,
    )
    print("-" * 156, flush=True)
    for b_filter in ("TileLang", "Triton", None):
        sub = [r for r in results if (b_filter is None or r["backend"] == b_filter)]
        if not sub:
            continue
        if b_filter is not None:
            for r in sub:
                pf_v = r.get("pipefirst_ms", r["native_ms"])
                sp_pf = r.get("speedup_vs_pipefirst", r["speedup_vs_native"])
                print(
                    f"{r['backend']:<8} | {r['name']:<25} | {r['shape']:<21} | "
                    f"{r['native_ms']:9.4f} | {pf_v:9.4f} | {r['layonly_natpipe_ms']:9.4f} | {r['joint_ms']:9.4f} | "
                    f"{r['speedup_vs_native']:5.2f}x | {sp_pf:5.2f}x | {r['speedup_vs_layonly_natpipe']:6.2f}x | "
                    f"{r.get('joint_clk_mhz', 0):5d}",
                    flush=True,
                )
        gm_nat = math.exp(sum(math.log(r["speedup_vs_native"]) for r in sub) / len(sub))
        gm_pf = math.exp(sum(math.log(r.get("speedup_vs_pipefirst", r["speedup_vs_native"])) for r in sub) / len(sub))
        gm_lo = math.exp(sum(math.log(r["speedup_vs_layonly_natpipe"]) for r in sub) / len(sub))
        lbl = f"GEOMEAN ({b_filter or 'ALL'}, n={len(sub)})"
        print(f"{lbl:<60} | {'':>9} | {'':>9} | {'':>9} | {'':>9} | {gm_nat:5.2f}x | {gm_pf:5.2f}x | {gm_lo:6.2f}x |", flush=True)
        print("-" * 156, flush=True)
    if not args.smoke:
        print(f"Saved unified A100 evaluation JSON -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
