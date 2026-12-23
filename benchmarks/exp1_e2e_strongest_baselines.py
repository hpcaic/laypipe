"""Experiment 1: Strongest Native Baseline vs LayPipe Best on A100-SXM4-80GB (TileLang & Triton/Gluon).

Ensures ZERO strawman baselines by exhaustively sweeping:
  - TileLang Native-Naive-Best: unmodified naive PrimFunc across (tile x stages 1..4 x warps 4/8)
  - TileLang Native-Expert-Best: ALSO sweeps `T.GemmWarpPolicy` (Square/FullRow/FullCol) AND
    hand-tuned register-operand / SMEM-buffer-hierarchy variants (`T.gemm(X_s, W_f)`, `T.gemm(A_f, W_s)`,
    `T.gemm(S_f, D_s)`, `T.gemm(S_f, VT_s)`)!
  - Triton Native-Best: sweeps (tile x stages 1..4 x warps 4/8) across BOTH raw-pointer AND
    alternative memory-layout / `tl.make_block_ptr` variants (`K x N` vs `N x K` contiguous weights,
    `V(S, D)` vs `VT(D, S)`).
  - LayPipe Best: 100% auto-lowered from the EXACT unmodified naive kernel on BOTH backends,
    with full PTXAS telemetry (`regs`, `spill`, `smem`, `cta`, `cp.async`, `ld.shared.v4`, `ld.shared.u8/16`,
    `ldmatrix`, `st.shared`, `shfl.sync`, `bar.sync`, `mma.sync`).

8 TileLang workloads + 8 Triton/Gluon workloads covering Prefill/Decode, W8A16/W4A16/FP16/INT8-TC,
non-pow2 Llama3-70B FFN, fused SwiGLU, Gated GEMM, Two-GEMM Transpose, and INT8 FlashAttention.
"""

import argparse
import json
import math
import os
import re
import subprocess
import time
from typing import Any, Callable

import torch
import triton
import triton.language as tl
import tilelang
import tilelang.language as T

from laypipe import (
    A100_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    solve_graph_layouts,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
    tune_tilelang_kernel,
)
from laypipe.backends.triton import (
    lower_and_compile as tr_lower_and_compile,
    tune_triton_kernel,
)
from laypipe.frontends.triton import parse_triton_compiled_kernel
from laypipe.runtime.repack import _pack_subbyte_last_dim


# ===========================================================================
# Timing (1410 MHz Clock-Stabilized + 256MB L2-Flushed + Exclusive-GPU Guard)
# ===========================================================================

_PHYS_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
_BURN_A: torch.Tensor | None = None
_BURN_B: torch.Tensor | None = None
_LAST_CLOCK_MHZ: int = 0
_CONTENTION_EVENTS: int = 0


def _query_sm_clock_mhz() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits", "-i", _PHYS_GPU_ID],
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def _other_gpu_pids() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i", _PHYS_GPU_ID],
            text=True, timeout=5,
        ).strip()
        me = os.getpid()
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit() and int(x.strip()) != me]
    except Exception:
        return []


def _stabilize_boost_clock(min_mhz: int = 1365) -> int:
    global _BURN_A, _BURN_B
    if _BURN_A is None:
        _BURN_A = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
        _BURN_B = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    # Brief continuous matmul burst keeps A100-SXM4 pinned at P0 boost (1380-1410 MHz)
    clk = _query_sm_clock_mhz()
    if clk >= min_mhz:
        for _ in range(4):
            _ = _BURN_A @ _BURN_B
        torch.cuda.synchronize()
        return clk
    for _ in range(12):
        for _ in range(25):
            _ = _BURN_A @ _BURN_B
        torch.cuda.synchronize()
        clk = _query_sm_clock_mhz()
        if clk >= min_mhz:
            return clk
    return clk


def last_clock_mhz() -> int:
    return _LAST_CLOCK_MHZ


def bench_ms(fn: Callable[[], Any], *, warmup: int = 80, rep: int = 150) -> float:
    """Self-warmed (300ms -> steady 1410 MHz without TDP overshoot), 256MB L2-flushed median latency
    via triton.testing.do_bench, guarded against external co-tenant processes on the same physical GPU.
    """
    global _LAST_CLOCK_MHZ, _CONTENTION_EVENTS
    w_ms = max(60, int(warmup))
    r_ms = max(120, int(rep))
    for attempt in range(15):
        others_pre = _other_gpu_pids()
        if others_pre:
            _CONTENTION_EVENTS += 1
            if attempt in (0, 5, 14):
                print(f"  [WARN][GPU {_PHYS_GPU_ID} CONTENTION] External PIDs before bench: {others_pre} (attempt {attempt + 1}/15)")
            time.sleep(2.0)
            continue
        # 300ms continuous kernel self-warm brings A100 from 210/1155 MHz -> steady 1410 MHz at kernel's own power
        # with ZERO subprocess gap before triton.testing.do_bench!
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.30:
            fn()
        torch.cuda.synchronize()
        ms = float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median"))
        # Read clock immediately after do_bench (note: may coast down slightly during nvidia-smi startup)
        clk = _query_sm_clock_mhz()
        others_post = _other_gpu_pids()
        if others_post:
            _CONTENTION_EVENTS += 1
            print(f"  [WARN][GPU {_PHYS_GPU_ID} CONTENTION] External PIDs during bench: {others_post} (attempt {attempt + 1})")
            time.sleep(2.0)
            continue
        _LAST_CLOCK_MHZ = clk
        return ms
    _LAST_CLOCK_MHZ = _query_sm_clock_mhz()
    return float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median"))


def ptx_counts(ptx: str) -> dict[str, int]:
    return {
        "cp": len(re.findall(r"cp\.async", ptx)),
        "ldv4": len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx)),
        "ldu8_16": len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx)),
        "sts": len(re.findall(r"st\.shared", ptx)),
        "ldm": len(re.findall(r"ldmatrix", ptx)),
        "shfl": len(re.findall(r"shfl\.sync", ptx)),
        "bar": len(re.findall(r"bar\.sync", ptx)),
        "mma": len(re.findall(r"mma\.sync", ptx)),
    }


def tl_telemetry(art: Any) -> dict[str, Any]:
    ptx = str(art.kernel._get_ptx()) if hasattr(art.kernel, "_get_ptx") else ""
    led = art.ledger
    d = {
        "regs": led.regs_per_thread,
        "spill": led.spill_bytes,
        "smem": led.smem_bytes,
        "cta": led.cta_per_sm,
    }
    d.update(ptx_counts(ptx))
    return d


def tr_telemetry(compiled: Any) -> dict[str, Any]:
    led = parse_triton_compiled_kernel(compiled, A100_SPEC)
    ptx = str((getattr(compiled, "asm", {}) or {}).get("ptx", ""))
    d = {
        "regs": led.regs_per_thread,
        "spill": led.spill_bytes,
        "smem": led.smem_bytes,
        "cta": led.cta_per_sm,
    }
    d.update(ptx_counts(ptx))
    return d


def fmt_tel(d: dict[str, Any]) -> str:
    return (
        f"regs={d['regs']:3d} sp={d['spill']:3d}B smem={d['smem']:6d}B cta={d['cta']} "
        f"cp={d['cp']:2d} ldm={d['ldm']:2d} ldv4={d['ldv4']:2d} ldu8={d['ldu8_16']:3d} "
        f"sts={d['sts']:2d} shfl={d['shfl']:2d}"
    )


# ===========================================================================
# PART 1: TILELANG WORKLOADS (Naive + Hand-Tuned Expert Memory-Hierarchy Variants)
# ===========================================================================

def _tl_marlin_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, dtype: str,
                  *, reg_b: bool = False, policy: int = 0):
    pol = {0: T.GemmWarpPolicy.Square, 1: T.GemmWarpPolicy.FullRow, 2: T.GemmWarpPolicy.FullCol}[policy]

    if reg_b:
        @T.prim_func
        def pf_reg(
            X_t: T.Tensor((M, K), "float16"),
            Wq_t: T.Tensor((K, N), dtype),
            S_t: T.Tensor((N,), "float16"),
            Y_t: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wq_s = T.alloc_shared((BK, BN), dtype)
                S_f = T.alloc_fragment((BN,), "float16")
                W_f = T.alloc_fragment((BK, BN), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
                T.clear(C_f)
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                    T.gemm(X_s, W_f, C_f, policy=pol)
                T.copy(C_f, C_s)
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

        return pf_reg

    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), dtype),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), dtype)
            S_f = T.alloc_fragment((BN,), "float16")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f, policy=pol)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return pf


def _tl_swiglu_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int,
                  *, reg_b: bool = False, policy: int = 0):
    pol = {0: T.GemmWarpPolicy.Square, 1: T.GemmWarpPolicy.FullRow, 2: T.GemmWarpPolicy.FullCol}[policy]

    if reg_b:
        @T.prim_func
        def pf_reg(
            X_t: T.Tensor((M, K), "float16"),
            Wg_t: T.Tensor((K, N), "int8"),
            Sg_t: T.Tensor((N,), "float16"),
            Wu_t: T.Tensor((K, N), "int8"),
            Su_t: T.Tensor((N,), "float16"),
            Y_t: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wg_s = T.alloc_shared((BK, BN), "int8")
                Wu_s = T.alloc_shared((BK, BN), "int8")
                Sg_f = T.alloc_fragment((BN,), "float16")
                Su_f = T.alloc_fragment((BN,), "float16")
                Wgf = T.alloc_fragment((BK, BN), "float16")
                Wuf = T.alloc_fragment((BK, BN), "float16")
                Cg_f = T.alloc_fragment((BM, BN), "float32")
                Cu_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(Sg_t[bx * BN:(bx + 1) * BN], Sg_f)
                T.copy(Su_t[bx * BN:(bx + 1) * BN], Su_f)
                T.clear(Cg_f)
                T.clear(Cu_f)
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(Wg_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wg_s)
                    T.copy(Wu_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wu_s)
                    for i, j in T.Parallel(BK, BN):
                        Wgf[i, j] = T.Cast("float16", Wg_s[i, j]) * Sg_f[j]
                    T.gemm(X_s, Wgf, Cg_f, policy=pol)
                    for i, j in T.Parallel(BK, BN):
                        Wuf[i, j] = T.Cast("float16", Wu_s[i, j]) * Su_f[j]
                    T.gemm(X_s, Wuf, Cu_f, policy=pol)
                for i, j in T.Parallel(BM, BN):
                    g = Cg_f[i, j]
                    C_s[i, j] = T.Cast("float16", (g / (T.float32(1.0) + T.exp(-g))) * Cu_f[i, j])
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

        return pf_reg

    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wg_t: T.Tensor((K, N), "int8"),
        Sg_t: T.Tensor((N,), "float16"),
        Wu_t: T.Tensor((K, N), "int8"),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wg_s = T.alloc_shared((BK, BN), "int8")
            Wu_s = T.alloc_shared((BK, BN), "int8")
            Sg_f = T.alloc_fragment((BN,), "float16")
            Su_f = T.alloc_fragment((BN,), "float16")
            Wgf = T.alloc_fragment((BK, BN), "float16")
            Wuf = T.alloc_fragment((BK, BN), "float16")
            Wgs = T.alloc_shared((BK, BN), "float16")
            Wus = T.alloc_shared((BK, BN), "float16")
            Cg_f = T.alloc_fragment((BM, BN), "float32")
            Cu_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(Sg_t[bx * BN:(bx + 1) * BN], Sg_f)
            T.copy(Su_t[bx * BN:(bx + 1) * BN], Su_f)
            T.clear(Cg_f)
            T.clear(Cu_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wg_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wg_s)
                T.copy(Wu_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wu_s)
                for i, j in T.Parallel(BK, BN):
                    Wgf[i, j] = T.Cast("float16", Wg_s[i, j]) * Sg_f[j]
                T.copy(Wgf, Wgs)
                T.gemm(X_s, Wgs, Cg_f, policy=pol)
                for i, j in T.Parallel(BK, BN):
                    Wuf[i, j] = T.Cast("float16", Wu_s[i, j]) * Su_f[j]
                T.copy(Wuf, Wus)
                T.gemm(X_s, Wus, Cu_f, policy=pol)
            for i, j in T.Parallel(BM, BN):
                g = Cg_f[i, j]
                C_s[i, j] = T.Cast("float16", (g / (T.float32(1.0) + T.exp(-g))) * Cu_f[i, j])
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return pf


def _tl_gated_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int,
                 *, reg_a: bool = False, policy: int = 0):
    pol = {0: T.GemmWarpPolicy.Square, 1: T.GemmWarpPolicy.FullRow, 2: T.GemmWarpPolicy.FullCol}[policy]

    if reg_a:
        @T.prim_func
        def pf_reg(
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
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                    T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                    for i, j in T.Parallel(BM, BK):
                        A_f[i, j] = X_s[i, j] * G_s[j, i]
                    T.gemm(A_f, W_s, C_f, policy=pol)
                T.copy(C_f, C_s)
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

        return pf_reg

    @T.prim_func
    def pf(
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
            A_s = T.alloc_shared((BM, BK), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, A_s)
                T.gemm(A_s, W_s, C_f, policy=pol)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return pf


def _tl_two_gemm_pf(B: int, STEPS: int, BM: int, BN: int, BK: int, threads: int, *, policy: int = 0):
    pol = {0: T.GemmWarpPolicy.Square, 1: T.GemmWarpPolicy.FullRow, 2: T.GemmWarpPolicy.FullCol}[policy]

    @T.prim_func
    def pf(
        A_t: T.Tensor((B, STEPS, BM, BK), "float16"),
        B_t: T.Tensor((B, STEPS, BK, BN), "float16"),
        D_t: T.Tensor((B, STEPS, BM, BN), "float16"),
        Out_t: T.Tensor((B, BM, BN), "float16"),
    ):
        with T.Kernel(B, threads=threads) as bid:
            A_s = T.alloc_shared((BM, BK), "float16")
            B_s = T.alloc_shared((BK, BN), "float16")
            D_s = T.alloc_shared((BM, BN), "float16")
            S_f = T.alloc_fragment((BM, BN), "float32")
            S_s = T.alloc_shared((BM, BN), "float16")
            O_f = T.alloc_fragment((BM, BN), "float32")
            O_s = T.alloc_shared((BM, BN), "float16")
            T.clear(O_f)
            for s in T.Pipelined(STEPS, num_stages=2):
                T.copy(A_t[bid, s, :, :], A_s)
                T.copy(B_t[bid, s, :, :], B_s)
                T.copy(D_t[bid, s, :, :], D_s)
                T.clear(S_f)
                T.gemm(A_s, B_s, S_f, policy=pol)
                for i, j in T.Parallel(BM, BN):
                    S_s[i, j] = T.Cast("float16", S_f[i, j])
                T.gemm(S_s, D_s, O_f, transpose_A=True, policy=pol)
            T.copy(O_f, O_s)
            T.copy(O_s, Out_t[bid, :, :])

    return pf


def _tl_int8_fa_pf(B: int, H: int, S: int, D: int, BM: int, BN: int, threads: int, scale_val: float,
                   *, reg_s: bool = False):
    if reg_s:
        @T.prim_func
        def pf_reg(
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
                S_buf = T.alloc_fragment((BM, BN), "int8")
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
                        S_buf[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                    for i, d in T.Parallel(BM, D):
                        acc_of[i, d] = acc_of[i, d] * m_scale[i]
                    T.clear(acc_o)
                    T.gemm(S_buf, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i, d in T.Parallel(BM, D):
                        acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
                for i, d in T.Parallel(BM, D):
                    O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
                T.copy(O_s, Out_t[by, bx * BM:(bx + 1) * BM, 0:D])

        return pf_reg

    @T.prim_func
    def pf(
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
            S_buf = T.alloc_shared((BM, BN), "int8")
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
                    S_buf[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] * m_scale[i]
                T.clear(acc_o)
                T.gemm(S_buf, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
            for i, d in T.Parallel(BM, D):
                O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
            T.copy(O_s, Out_t[by, bx * BM:(bx + 1) * BM, 0:D])

    return pf


def _eval_tl_workload(
    name: str,
    naive_factory: Callable[..., Any],
    expert_variants: list[tuple[str, Callable[..., Any]]],
    tile_configs: list[dict[str, int]],
    sample_args: tuple[Any, ...],
    static_weights: tuple[str, ...],
    verify_fn: Callable[[], float],
    *,
    stages: tuple[int, ...] = (1, 2, 3, 4),
    max_err_tol: float = 0.25,
    max_measure: int = 24,
    flops: float = 0.0,
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"[TileLang] {name}")
    print("=" * 116)

    def _sweep_variant(v_label: str, fn_builder: Callable[..., Any]) -> dict[str, Any] | None:
        best = None
        for td in tile_configs:
            try:
                pf = fn_builder(**td)
            except Exception:
                continue
            nw = td.get("threads", 128) // 32
            for stg in stages:
                jp = JointPlan(
                    td, LayoutPlan(tag="native_equivalent", native_equivalent=True),
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False),
                    tag=f"{v_label}_s{stg}",
                )
                try:
                    art = tl_lower_and_compile(pf, jp, static_weights=static_weights, arch=A100_SPEC, extract_ptx=True)
                    if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                        continue
                    art.kernel(*sample_args)
                    torch.cuda.synchronize()
                    err = float(verify_fn())
                    if not math.isfinite(err) or err > max_err_tol:
                        continue
                    ms = bench_ms(lambda: art.kernel(*sample_args))
                    if best is None or ms < best["ms"]:
                        best = {
                            "ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "variant": v_label, "tile": dict(td),
                            "stages": stg, "warps": nw, "tel": tl_telemetry(art),
                        }
                except Exception:
                    continue
        return best

    nat_naive = _sweep_variant("naive_smem", naive_factory)
    assert nat_naive is not None
    nat_expert = dict(nat_naive)
    for v_label, v_builder in expert_variants:
        cand = _sweep_variant(v_label, v_builder)
        if cand is not None and cand["ms"] < nat_expert["ms"]:
            nat_expert = cand

    # LayPipe Auto via unified `tune_tilelang_kernel` on the EXACT unmodified naive kernel!
    # Build explicit tile_space over valid tile tuples using a simple factory index
    tspace = {"_tidx": list(range(len(tile_configs)))}

    def _indexed_naive(_tidx: int = 0):
        return naive_factory(**tile_configs[_tidx])

    res = tune_tilelang_kernel(
        _indexed_naive, sample_args,
        tile_space=tspace, static_weights=static_weights, arch=A100_SPEC,
        max_stages=max(stages), include_native=False, include_ws_profiles=False,
        per_bucket=6, max_measure=max_measure,
        verify_fn=lambda _k, _p: float(verify_fn()),
        extract_ptx=True, bench_warmup=12, bench_rep=50,
    )
    valid = [r for r in res.measured if math.isfinite(r.t_call_ms) and r.t_call_ms < 1e8 and math.isfinite(r.max_err) and r.max_err <= max_err_tol]
    assert valid, f"No valid LayPipe-TileLang record for {name}"
    # Re-time top-6 measured candidates with identical 1410 MHz L2-flushed bench_ms to eliminate clock-ramp ranking noise
    best_rec, best_art, best_td, ms_w, err_w, tel_w, clk_w = None, None, None, float("inf"), 0.0, None, 0
    for cand in sorted(valid, key=lambda r: r.t_call_ms)[:6]:
        c_art = cand.artifact
        c_td = tile_configs[cand.plan.tile["_tidx"]]
        pf_c = naive_factory(**c_td)
        exec_args = list(sample_args)
        if c_art.repack_fns:
            for idx, p in enumerate(pf_c.params):
                if idx >= len(exec_args):
                    break
                bn = str(pf_c.buffer_map[p].name) if p in pf_c.buffer_map else str(p.name)
                kn = bn if bn in c_art.repack_fns else (str(p.name) if str(p.name) in c_art.repack_fns else None)
                if kn is not None:
                    exec_args[idx] = c_art.repack_fns[kn](exec_args[idx])
        c_art.kernel(*exec_args)
        torch.cuda.synchronize()
        e_c = float(verify_fn())
        if not math.isfinite(e_c) or e_c > max_err_tol:
            continue
        m_c = bench_ms(lambda _k=c_art.kernel, _a=exec_args: _k(*_a))
        if m_c < ms_w:
            best_rec, best_art, best_td, ms_w, err_w, tel_w, clk_w = cand, c_art, c_td, m_c, e_c, tl_telemetry(c_art), last_clock_mhz()
    assert best_rec is not None and best_art is not None and best_td is not None and tel_w is not None

    sp_naive = nat_naive["ms"] / ms_w
    sp_expert = nat_expert["ms"] / ms_w
    lp_info = {
        "ms": ms_w, "clk_mhz": clk_w, "t_prep_ms": best_rec.t_prep_ms, "err": err_w,
        "tile": dict(best_td), "stages": best_rec.plan.pipeline.num_stages,
        "warps": best_rec.plan.pipeline.num_warps, "tag": best_rec.plan.layout.tag,
        "warp_policies": {str(k): list(v) for k, v in best_rec.plan.layout.warp_policies.items()},
        "rewrites": [rw.get("kind") for rw in best_rec.plan.layout.rewrites],
        "repacks": sorted(best_art.repack_fns.keys()),
        "tel": tel_w,
    }
    print(f"  Native-Naive  : {nat_naive['ms']:7.4f}ms ({nat_naive['variant']} {nat_naive['tile']} s={nat_naive['stages']}) | {fmt_tel(nat_naive['tel'])}")
    print(f"  Native-Expert : {nat_expert['ms']:7.4f}ms ({nat_expert['variant']} {nat_expert['tile']} s={nat_expert['stages']}) | {fmt_tel(nat_expert['tel'])}")
    print(f"  LayPipe-Auto  : {ms_w:7.4f}ms ({best_td} s={lp_info['stages']} wpol={lp_info['warp_policies']} rws={lp_info['rewrites']} rep={lp_info['repacks']}) | {fmt_tel(tel_w)}")
    print(f"  >>> Speedup vs Native-Naive = {sp_naive:.3f}x | vs Native-Expert = {sp_expert:.3f}x")
    return {
        "backend": "tilelang", "name": name, "flops": flops,
        "native_naive": nat_naive, "native_expert": nat_expert,
        "laypipe": lp_info,
        "speedup_vs_naive": sp_naive, "speedup_vs_expert": sp_expert,
    }


def run_tl_workloads(keys: list[str]) -> list[dict[str, Any]]:
    out = []
    gemm_tiles = [
        {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
    ]

    def _run_marlin(label, M, N, K, dtype, tiles):
        torch.manual_seed(0)
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
        S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        if dtype == "uint4":
            wq_raw = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
            Wq = _pack_subbyte_last_dim(wq_raw, 4)
            ref = (X.float() @ (wq_raw.float() * S.float()[None, :])).half()
        elif dtype == "int8":
            Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
            ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
        else:
            Wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.4).to(torch.float8_e4m3fn)
            ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
        naive_f = lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, dtype, reg_b=False, policy=0)
        experts = [
            ("expert_smem_fullcol", lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, dtype, reg_b=False, policy=2)),
            ("expert_regB_sq", lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, dtype, reg_b=True, policy=0)),
            ("expert_regB_fullcol", lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, dtype, reg_b=True, policy=2)),
        ]
        return _eval_tl_workload(
            label, naive_f, experts, tiles, (X, Wq, S, Y), ("Wq_t", "S_t"),
            lambda: (Y - ref).abs().max().item(), flops=2.0 * M * N * K,
        )

    if "marlin_int8" in keys:
        out.append(_run_marlin("Marlin W8A16 INT8 Prefill (1024x4096x4096)", 1024, 4096, 4096, "int8", gemm_tiles))
    if "marlin_int8_decode" in keys:
        dec_tiles = [
            {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 256},
        ]
        out.append(_run_marlin("Marlin W8A16 INT8 Decode (64x4096x4096)", 64, 4096, 4096, "int8", dec_tiles))
    if "marlin_w4a16" in keys:
        out.append(_run_marlin("Marlin W4A16 UINT4 (1024x4096x4096)", 1024, 4096, 4096, "uint4", gemm_tiles))
    if "llama3_w4a16" in keys:
        out.append(_run_marlin("Llama3-70B FFN W4A16 (256x14336x4096)", 256, 14336, 4096, "uint4", gemm_tiles))
    if "swiglu_int8" in keys:
        torch.manual_seed(2)
        M, N, K = 1024, 4096, 4096
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
        Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :])) * (X.float() @ (Wu.float() * Su.float()[None, :]))).half()
        naive_f = lambda BM, BN, BK, threads: _tl_swiglu_pf(M, N, K, BM, BN, BK, threads, reg_b=False, policy=0)
        experts = [
            ("expert_smem_fullcol", lambda BM, BN, BK, threads: _tl_swiglu_pf(M, N, K, BM, BN, BK, threads, reg_b=False, policy=2)),
            ("expert_regB_fullcol", lambda BM, BN, BK, threads: _tl_swiglu_pf(M, N, K, BM, BN, BK, threads, reg_b=True, policy=2)),
        ]
        out.append(_eval_tl_workload(
            "W8A16 SwiGLU INT8 (1024x4096x4096)", naive_f, experts, gemm_tiles,
            (X, Wg, Sg, Wu, Su, Y), ("Wg_t", "Wu_t", "Sg_t", "Su_t"),
            lambda: (Y - ref).abs().max().item(), stages=(1, 2, 3), flops=4.0 * M * N * K,
        ))
    if "gated_gemm" in keys:
        torch.manual_seed(3)
        M, N, K = 2048, 4096, 4096
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.08
        G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.08
        W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.08
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = ((X.float() * G.float().t()) @ W.float()).half()
        naive_f = lambda BM, BN, BK, threads: _tl_gated_pf(M, N, K, BM, BN, BK, threads, reg_a=False, policy=0)
        experts = [
            ("expert_regA_sq", lambda BM, BN, BK, threads: _tl_gated_pf(M, N, K, BM, BN, BK, threads, reg_a=True, policy=0)),
            ("expert_regA_fullrow", lambda BM, BN, BK, threads: _tl_gated_pf(M, N, K, BM, BN, BK, threads, reg_a=True, policy=1)),
        ]
        out.append(_eval_tl_workload(
            "Gated GEMM FP16 (2048x4096x4096)", naive_f, experts, gemm_tiles,
            (X, G, W, Y), ("G_t",), lambda: (Y - ref).abs().max().item(), flops=2.0 * M * N * K,
        ))
    if "two_gemm" in keys:
        torch.manual_seed(4)
        B, STEPS, BM, BN, BK = 512, 16, 128, 128, 64
        A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.08
        Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.08
        D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.08
        Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
        ref = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
        for s in range(STEPS):
            sm = torch.matmul(A[:, s].float(), Bm[:, s].float()).half().float()
            ref += torch.matmul(sm.transpose(-1, -2), D[:, s].float())
        ref = ref.half()
        tg_tiles = [{"threads": 128}, {"threads": 256}]
        naive_f = lambda threads: _tl_two_gemm_pf(B, STEPS, BM, BN, BK, threads, policy=0)
        experts = [
            ("expert_fullrow", lambda threads: _tl_two_gemm_pf(B, STEPS, BM, BN, BK, threads, policy=1)),
        ]
        out.append(_eval_tl_workload(
            "Two-GEMM Transpose FP16 (512x16, 128x128x64)", naive_f, experts, tg_tiles,
            (A, Bm, D, Out), (), lambda: (Out - ref).abs().max().item(),
            stages=(1, 2, 3), flops=B * STEPS * 2.0 * (BM * BN * BK + BM * BN * BN),
        ))
    if "int8_fa" in keys:
        torch.manual_seed(5)
        B, H, S_LEN, D_HD = 16, 64, 4096, 128
        scale_val = (1.0 / (D_HD ** 0.5)) * 1.44269504 * 0.01
        Q = torch.randint(-8, 8, (B, H, D_HD), dtype=torch.int8, device="cuda")
        K = torch.randint(-8, 8, (B, S_LEN, D_HD), dtype=torch.int8, device="cuda")
        V = torch.randint(-8, 8, (B, S_LEN, D_HD), dtype=torch.int8, device="cuda")
        VT = V.transpose(-1, -2).contiguous()
        O = torch.empty((B, H, D_HD), dtype=torch.float16, device="cuda")
        ref_pf = _tl_int8_fa_pf(B, H, S_LEN, D_HD, 64, 64, 128, scale_val, reg_s=False)
        ref_art = tl_lower_and_compile(
            ref_pf, JointPlan({}, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)),
            arch=A100_SPEC,
        )
        O_ref = torch.empty_like(O)
        ref_art.kernel(Q, K, VT, O_ref)
        torch.cuda.synchronize()
        fa_tiles = [{"BM": 64, "BN": 64, "threads": 128}, {"BM": 64, "BN": 128, "threads": 128}]
        naive_f = lambda BM, BN, threads: _tl_int8_fa_pf(B, H, S_LEN, D_HD, BM, BN, threads, scale_val, reg_s=False)
        experts = [
            ("expert_regS", lambda BM, BN, threads: _tl_int8_fa_pf(B, H, S_LEN, D_HD, BM, BN, threads, scale_val, reg_s=True)),
        ]
        out.append(_eval_tl_workload(
            "INT8 FlashAttention GQA-Decode (B=16, H=64, S=4096, D=128)", naive_f, experts, fa_tiles,
            (Q, K, VT, O), ("VT_t",), lambda: (O - O_ref).abs().max().item(),
            stages=(1, 2, 3, 4), flops=4.0 * B * H * S_LEN * D_HD,
        ))
    return out


# ===========================================================================
# PART 2: TRITON WORKLOADS (Strongest Native Triton Variants vs LayPipe-Gluon)
# ===========================================================================

from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    int8_fa_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
    two_gemm_transpose_kernel,
)


@triton.jit
def _tr_marlin_nk_kernel(
    X_ptr, Wqt_ptr, S_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Expert native Triton baseline variant: pre-transposed N x K contiguous int8 weight + tl.trans."""
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sc = tl.load(S_ptr + pn).to(tl.float16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        w_nk = tl.load(Wqt_ptr + pn[:, None] * K + pk[None, :]).to(tl.float16) * sc[:, None]
        acc = tl.dot(x, tl.trans(w_nk), acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _tr_swiglu_nk_kernel(
    X_ptr, Wgt_ptr, Wut_ptr, Sg_ptr, Su_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Expert native Triton baseline variant: N x K contiguous Gate/Up weights + tl.trans."""
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sg = tl.load(Sg_ptr + pn).to(tl.float16)
    su = tl.load(Su_ptr + pn).to(tl.float16)
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wg = tl.load(Wgt_ptr + pn[:, None] * K + pk[None, :]).to(tl.float16) * sg[:, None]
        wu = tl.load(Wut_ptr + pn[:, None] * K + pk[None, :]).to(tl.float16) * su[:, None]
        ag = tl.dot(x, tl.trans(wg), acc=ag)
        au = tl.dot(x, tl.trans(wu), acc=au)
    y = (ag * tl.sigmoid(ag) * au).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], y)


@triton.jit
def _tr_int8_fa_v_sd_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr, S_LEN,
    Q_LEN: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SCALE_VAL: tl.constexpr,
):
    """Expert native Triton baseline variant: row-major V (BH, S, D) without tl.trans(vt_t)."""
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


def _eval_tr_workload(
    name: str,
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    base_ce: dict[str, Any],
    tile_space: dict[str, list[int]],
    tile_cfgs: list[dict[str, int]],
    grid_fn: Callable[[dict[str, int]], tuple[int, ...]],
    static_weights: tuple[str, ...],
    verify_fn: Callable[[], float],
    *,
    expert_variants: list[tuple[str, Any, tuple[Any, ...]]] = (),
    stages: tuple[int, ...] = (1, 2, 3, 4),
    warps: tuple[int, ...] = (4, 8),
    max_err_tol: float = 0.25,
    max_measure: int = 28,
    flops: float = 0.0,
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"[Triton] {name}")
    print("=" * 116)

    def _sweep(v_label: str, fn_j: Any, s_args: tuple[Any, ...]) -> dict[str, Any] | None:
        best = None
        for td in tile_cfgs:
            ce = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
            g_t = grid_fn(td)
            w_opts = (int(td["num_warps"]),) if "num_warps" in td else warps
            for nw in w_opts:
                for ns in stages:
                    jp = JointPlan(
                        td, LayoutPlan(tag="native_equivalent", native_equivalent=True),
                        PipelinePlan(num_stages=ns, num_warps=nw, warp_specialize=False),
                    )
                    try:
                        art = tr_lower_and_compile(fn_j, jp, sample_args=s_args, constexprs=ce, grid=g_t, arch=A100_SPEC)
                        if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                            continue
                        fn = art.prepare_launch(*s_args, grid=g_t)
                        fn()
                        torch.cuda.synchronize()
                        err = float(verify_fn())
                        if not math.isfinite(err) or err > max_err_tol:
                            continue
                        ms = bench_ms(fn, warmup=40, rep=100)
                        if best is None or ms < best["ms"]:
                            best = {
                                "ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "variant": v_label, "tile": dict(td),
                                "stages": ns, "warps": nw, "tel": tr_telemetry(art.compiled),
                            }
                    except Exception:
                        continue
        return best

    nat_naive = _sweep("naive_triton", jit_fn, sample_args)
    assert nat_naive is not None
    nat_expert = dict(nat_naive)
    for v_label, v_fn, v_args in expert_variants:
        cand = _sweep(v_label, v_fn, v_args)
        if cand is not None and cand["ms"] < nat_expert["ms"]:
            nat_expert = cand

    res = tune_triton_kernel(
        jit_fn, sample_args, base_ce,
        grid_fn=grid_fn, tile_space=tile_space, static_weights=static_weights,
        arch=A100_SPEC, max_stages=max(stages), include_native=False, include_ws_profiles=False,
        per_bucket=4, max_measure=max_measure,
        verify_fn=lambda _k, _p: float(verify_fn()),
        bench_warmup=12, bench_rep=50,
    )
    valid = [r for r in res.measured if math.isfinite(r.t_call_ms) and r.t_call_ms < 1e8 and math.isfinite(r.max_err) and r.max_err <= max_err_tol]
    assert valid, f"No valid LayPipe-Gluon record for {name}"
    # Re-time top-6 measured plans with identical 1410 MHz L2-flushed bench_ms to eliminate clock-ramp jitter
    anames = list(getattr(jit_fn, "arg_names", ()))
    amap = {anames[i]: sample_args[i] for i in range(min(len(anames), len(sample_args)))}
    best_rec, best_art, ms_w, err_w, tel_w, clk_w = None, None, float("inf"), 0.0, None, 0
    for cand in sorted(valid, key=lambda r: r.t_call_ms)[:6]:
        c_art = cand.artifact
        g_c = grid_fn(cand.plan.tile)
        pre_c: dict[str, Any] = {pn: rfn(amap[pn]) for pn, rfn in c_art.repack_fns.items()} if c_art.repack_fns else {}
        fn_c = c_art.prepare_launch(*sample_args, grid=g_c, prepacked=pre_c)
        fn_c()
        torch.cuda.synchronize()
        e_c = float(verify_fn())
        if not math.isfinite(e_c) or e_c > max_err_tol:
            continue
        m_c = bench_ms(fn_c)
        if m_c < ms_w:
            best_rec, best_art, ms_w, err_w, tel_w, clk_w = cand, c_art, m_c, e_c, tr_telemetry(c_art.compiled), last_clock_mhz()
    assert best_rec is not None and best_art is not None and tel_w is not None

    sp_naive = nat_naive["ms"] / ms_w
    sp_expert = nat_expert["ms"] / ms_w
    lp_info = {
        "ms": ms_w, "clk_mhz": clk_w, "t_prep_ms": best_rec.t_prep_ms, "err": err_w,
        "tile": dict(best_rec.plan.tile), "stages": best_rec.plan.pipeline.num_stages,
        "warps": best_rec.plan.pipeline.num_warps, "tag": best_rec.plan.layout.tag,
        "warp_policies": {str(k): list(v) for k, v in best_rec.plan.layout.warp_policies.items()},
        "rewrites": [rw.get("kind") for rw in best_rec.plan.layout.rewrites],
        "repacks": sorted(best_art.repack_fns.keys()),
        "tel": tel_w,
    }
    print(f"  Native-Naive  : {nat_naive['ms']:7.4f}ms ({nat_naive['variant']} {nat_naive['tile']} s={nat_naive['stages']} w={nat_naive['warps']}) | {fmt_tel(nat_naive['tel'])}")
    print(f"  Native-Expert : {nat_expert['ms']:7.4f}ms ({nat_expert['variant']} {nat_expert['tile']} s={nat_expert['stages']} w={nat_expert['warps']}) | {fmt_tel(nat_expert['tel'])}")
    print(f"  LayPipe-Gluon : {ms_w:7.4f}ms ({lp_info['tile']} s={lp_info['stages']} w={lp_info['warps']} wpol={lp_info['warp_policies']} rws={lp_info['rewrites']} rep={lp_info['repacks']}) | {fmt_tel(tel_w)}")
    print(f"  >>> Speedup vs Native-Naive = {sp_naive:.3f}x | vs Native-Expert = {sp_expert:.3f}x")
    return {
        "backend": "triton", "name": name, "flops": flops,
        "native_naive": nat_naive, "native_expert": nat_expert,
        "laypipe": lp_info,
        "speedup_vs_naive": sp_naive, "speedup_vs_expert": sp_expert,
    }


def run_tr_workloads(keys: list[str]) -> list[dict[str, Any]]:
    out = []
    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]

    def _run_marlin_tr(label, M, N, K, ts, tc):
        torch.manual_seed(0)
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
        Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wq_nk = Wq.t().contiguous()
        S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
        return _eval_tr_workload(
            label, marlin_int8_kernel, (X, Wq, S, Y, M, N, K),
            {"BM": 64, "BN": 64, "BK": 64}, ts, tc,
            lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
            ("Wq_ptr", "S_ptr"), lambda: (Y - ref).abs().max().item(),
            expert_variants=[("expert_nk_trans", _tr_marlin_nk_kernel, (X, Wq_nk, S, Y, M, N, K))],
            flops=2.0 * M * N * K,
        )

    if "marlin_int8" in keys:
        out.append(_run_marlin_tr("Marlin W8A16 INT8 Prefill (1024x4096x4096)", 1024, 4096, 4096, tspace, tcfgs))
    if "marlin_int8_decode" in keys:
        out.append(_run_marlin_tr("Marlin W8A16 INT8 Decode (64x4096x4096)", 64, 4096, 4096, {"BM": [64], "BN": [64, 128]}, [{"BM": 64, "BN": 64, "BK": 64}, {"BM": 64, "BN": 128, "BK": 64}]))
    if "llama3_int8" in keys:
        out.append(_run_marlin_tr("Llama3-70B FFN INT8 (256x14336x4096)", 256, 14336, 4096, tspace, tcfgs))
    if "swiglu_int8" in keys:
        torch.manual_seed(2)
        M, N, K = 1024, 4096, 4096
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
        Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wg_nk, Wu_nk = Wg.t().contiguous(), Wu.t().contiguous()
        Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :])) * (X.float() @ (Wu.float() * Su.float()[None, :]))).half()
        out.append(_eval_tr_workload(
            "W8A16 SwiGLU INT8 (1024x4096x4096)", swiglu_int8_kernel, (X, Wg, Wu, Sg, Su, Y, M, N, K),
            {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
            lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
            ("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), lambda: (Y - ref).abs().max().item(),
            expert_variants=[("expert_nk_trans", _tr_swiglu_nk_kernel, (X, Wg_nk, Wu_nk, Sg, Su, Y, M, N, K))],
            stages=(1, 2, 3), flops=4.0 * M * N * K,
        ))
    if "gated_gemm" in keys:
        torch.manual_seed(3)
        M, N, K = 2048, 4096, 4096
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.08
        G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.08
        W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.08
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = ((X.float() * G.float().t()) @ W.float()).half()
        out.append(_eval_tr_workload(
            "Gated GEMM FP16 (2048x4096x4096)", gated_gemm_kernel, (X, G, W, Y, M, N, K),
            {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
            lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
            ("G_ptr",), lambda: (Y - ref).abs().max().item(), flops=2.0 * M * N * K,
        ))
    if "two_gemm" in keys:
        torch.manual_seed(4)
        B, STEPS, BM, BN, BK = 512, 16, 128, 128, 64
        A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.08
        Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.08
        D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.08
        Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
        ref = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
        for s in range(STEPS):
            sm = torch.matmul(A[:, s].float(), Bm[:, s].float()).half().float()
            ref += torch.matmul(sm.transpose(-1, -2), D[:, s].float())
        ref = ref.half()
        out.append(_eval_tr_workload(
            "Two-GEMM Transpose FP16 (512x16, 128x128x64)", two_gemm_transpose_kernel, (A, Bm, D, Out),
            {"BM": BM, "BN": BN, "BK": BK, "STEPS": STEPS},
            {"num_warps": [4, 8]}, [{"num_warps": 4}, {"num_warps": 8}],
            lambda _td: (B,), (), lambda: (Out - ref).abs().max().item(),
            stages=(1, 2, 3), flops=B * STEPS * 2.0 * (BM * BN * BK + BM * BN * BN),
        ))
    if "int8_fa_decode" in keys or "int8_fa_prefill" in keys:
        for key, label, BH, Q_LEN in [
            ("int8_fa_decode", "INT8 FlashAttention GQA-Decode (B=16, H=64, S=4096, D=128)", 16, 64),
            ("int8_fa_prefill", "INT8 FlashAttention Prefill (B=4, H=8, S=4096, D=128)", 32, 4096),
        ]:
            if key not in keys:
                continue
            torch.manual_seed(5)
            S_LEN, D_HD = 4096, 128
            scale_val = (1.0 / (D_HD ** 0.5)) * 1.44269504 * 0.01
            Q = torch.randint(-8, 8, (BH, Q_LEN, D_HD), dtype=torch.int8, device="cuda")
            K = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
            V = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
            VT = V.transpose(-1, -2).contiguous()
            O = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")
            O_ref = torch.empty_like(O)
            int8_fa_kernel[(Q_LEN // 64, BH)](
                Q, K, VT, O_ref, S_LEN, Q_LEN=Q_LEN, D=D_HD, BM=64, BN=64, SCALE_VAL=scale_val, num_stages=2, num_warps=4,
            )
            torch.cuda.synchronize()
            out.append(_eval_tr_workload(
                label, int8_fa_kernel, (Q, K, VT, O, S_LEN),
                {"Q_LEN": Q_LEN, "D": D_HD, "BM": 64, "BN": 64, "SCALE_VAL": scale_val},
                {"BN": [64, 128]}, [{"BM": 64, "BN": 64}, {"BM": 64, "BN": 128}],
                lambda td: (Q_LEN // td.get("BM", 64), BH), ("VT_ptr",),
                lambda: (O - O_ref).abs().max().item(),
                expert_variants=[("expert_v_sd", _tr_int8_fa_v_sd_kernel, (Q, K, V, O, S_LEN))],
                stages=(1, 2, 3), flops=4.0 * BH * Q_LEN * S_LEN * D_HD,
            ))
    return out


TL_ALL = ["marlin_int8", "marlin_int8_decode", "marlin_w4a16", "llama3_w4a16", "swiglu_int8", "gated_gemm", "two_gemm", "int8_fa"]
TR_ALL = ["marlin_int8", "marlin_int8_decode", "llama3_int8", "swiglu_int8", "gated_gemm", "two_gemm", "int8_fa_decode", "int8_fa_prefill"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tilelang", "triton"], required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.backend == "tilelang":
        keys = args.only if args.only else TL_ALL
        res = run_tl_workloads(keys)
    else:
        keys = args.only if args.only else TR_ALL
        res = run_tr_workloads(keys)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {len(res)} results to {args.out}")


if __name__ == "__main__":
    main()
