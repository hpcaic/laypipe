"""Fair 3-Way A100 (SM80) Layout-Only Benchmark Suite:
  Native TileLang (same-host)  vs  LayPipe-Auto (TileLang, A100_SPEC)  vs  Native Triton (pointer-based SM80)

INTEGRITY GUARANTEE:
- ZERO hand-written rewritten TileLang kernels: every LayPipe-Auto kernel is 100% automatically lowered
  from the exact unmodified naive `@T.prim_func` via `extract_graph -> solve_graph_layouts -> lower_and_compile`.
- Strictly locks `(tile, num_stages, threads/warps)` across all 3 columns so speedup vs Native TileLang
  comes purely from LayPipe's algebraic layout propagation, GF(2) 128b PrepackHBM, RS/SR promotion, and swizzle.

Workloads:
  [H100-Ported (SM80-compatible)]
    1. Marlin W8A16 (float8_e4m3fn stored -> fp16 MMA): Decode 64x4k, Prefill 1024x4k (64x64 & 128x128)
    2. Fused Two-GEMM w/ Transpose (512x16, 128x128x64, fp16): t128 s2 & t256 s2
    3. Gated GEMM (X * G^T) @ W (fp16): 1024x4k (64x64) & 2048x4k (64x64 & 128x128)
    (Skipped: FP8 FlashAttention — SM80 lacks FP8 mma.sync atoms)
  [A100-Native Quantized / SM80 Tensor Core Workloads]
    4. Marlin W8A16 (int8 stored -> fp16 MMA): Decode 64x4k, Prefill 1024x4k (64x64 & 128x128)
    5. Marlin W4A16 (uint4 stored -> fp16 MMA): Decode 64x4k, Prefill 1024x4k (64x64 & 128x128), Llama3-FFN 256x14336x4k
    6. W8A16 SwiGLU (int8 & fp8 stored -> fp16 MMA): 1024x4096x4096 (64x64 t128 s3)
    7. INT8 FlashAttention (int8 m16n8k32, 624 TOPS): GQA-Decode (B=16,H=64,S=4096,D=128) & Prefill (B=4,H=8,S=4096,D=128)
"""

import json
import math
import os
import re
from typing import Any

import torch
import triton
import triton.language as tl
import tilelang
import tilelang.language as T

from laypipe import A100_SPEC, JointPlan, LayoutPlan, PipelinePlan, solve_graph_layouts
from laypipe.backends.tilelang import extract_graph as tl_extract_graph
from laypipe.backends.tilelang import lower_and_compile as tl_lower_and_compile
from laypipe.frontends.triton import parse_triton_compiled_kernel
from laypipe.runtime.repack import _pack_subbyte_last_dim


def bench_ms(fn, *, warmup: int = 20, rep: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def is_all_g2s(g, lp: LayoutPlan) -> bool:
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


def tl_ptx_telemetry(art) -> dict[str, Any]:
    ptx = str(art.kernel._get_ptx())
    led = art.ledger
    return {
        "regs": led.regs_per_thread,
        "smem": led.smem_bytes,
        "spill": led.spill_bytes,
        "cta": led.cta_per_sm,
        "cp": len(re.findall(r"\bcp\.async\b", ptx)),
        "ldv4": len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx)),
        "ldu8_16": len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx)),
        "sts": len(re.findall(r"\bst\.shared\b", ptx)),
        "ldm": len(re.findall(r"\bldmatrix\b", ptx)),
        "bar": len(re.findall(r"\bbar\.sync\b", ptx)),
        "mma": len(re.findall(r"\bmma\.sync\b", ptx)),
    }


def fmt_tel(d: dict[str, Any]) -> str:
    return (
        f"regs={d['regs']:3d} smem={d['smem']:6d}B sp={d['spill']:3d}B cta={d['cta']} "
        f"sts={d['sts']:3d} ldm={d['ldm']:3d} ldv4={d['ldv4']:2d} ldu8={d['ldu8_16']:3d} bar={d['bar']:2d}"
    )


def auto_select_a100(
    naive_pf,
    *,
    static_weights: tuple[str, ...],
    num_stages: int,
    num_warps: int,
    run_fn_factory,
    verify_fn,
    candidate_filter=None,
    max_candidates: int = 12,
):
    g = tl_extract_graph(naive_pf, static_weights=static_weights, arch=A100_SPEC)
    conflicts, plans = solve_graph_layouts(g, A100_SPEC)
    pipe = PipelinePlan(num_stages=num_stages, num_warps=num_warps, warp_specialize=False)

    art_nat = tl_lower_and_compile(
        naive_pf,
        JointPlan({}, LayoutPlan(tag="native", native_equivalent=True), pipe, tag="native"),
        graph=g, static_weights=static_weights, arch=A100_SPEC, extract_ptx=True,
    )
    run_nat = run_fn_factory(art_nat)
    run_nat()
    torch.cuda.synchronize()
    err_nat = verify_fn(art_nat)
    ms_nat = bench_ms(run_nat)

    matched = [p for p in plans if is_all_g2s(g, p) and (candidate_filter is None or candidate_filter(p, g))]
    best = None
    seen_sha = {art_nat.ir_sha256}
    for lp in matched[:max_candidates]:
        try:
            art = tl_lower_and_compile(
                naive_pf,
                JointPlan({}, lp, pipe, tag=lp.tag),
                graph=g, static_weights=static_weights, arch=A100_SPEC, extract_ptx=True,
            )
            if art.ir_sha256 in seen_sha or art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                continue
            seen_sha.add(art.ir_sha256)
            run_lp = run_fn_factory(art)
            run_lp()
            torch.cuda.synchronize()
            err = verify_fn(art)
            if not math.isfinite(err) or err > 0.15:
                continue
            ms = bench_ms(run_lp)
            if best is None or ms < best[0]:
                best = (ms, err, art, lp)
        except Exception:
            continue
    return (ms_nat, err_nat, art_nat), best


# ===========================================================================
# Pointer-Based A100 Native Triton Baselines (exact same tile / stages / warps)
# ===========================================================================

@triton.jit
def _triton_marlin_w8a16(
    X, W_q, Scale, Y, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    s = tl.load(Scale + pn)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X + pm[:, None] * K + pk[None, :])
        wq = tl.load(W_q + pk[:, None] * N + pn[None, :])
        w = wq.to(tl.float16) * s[None, :]
        acc = tl.dot(x, w, acc)
    tl.store(Y + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _triton_marlin_w4a16(
    X, W_q_u8, Scale, Y, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn_half = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    s = tl.load(Scale + pn)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    N_half = N // 2
    for k in tl.range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X + pm[:, None] * K + pk[None, :])
        packed = tl.load(W_q_u8 + pk[:, None] * N_half + pn_half[None, :])
        lo = (packed & 0xF).to(tl.float16) - 8.0
        hi = ((packed >> 4) & 0xF).to(tl.float16) - 8.0
        w = tl.interleave(lo, hi) * s[None, :]
        acc = tl.dot(x, w, acc)
    tl.store(Y + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _triton_swiglu_w8a16(
    X, Wg_q, Sg, Wu_q, Su, Y, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sg = tl.load(Sg + pn)
    su = tl.load(Su + pn)
    cg = tl.zeros((BM, BN), dtype=tl.float32)
    cu = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X + pm[:, None] * K + pk[None, :])
        wg = tl.load(Wg_q + pk[:, None] * N + pn[None, :]).to(tl.float16) * sg[None, :]
        wu = tl.load(Wu_q + pk[:, None] * N + pn[None, :]).to(tl.float16) * su[None, :]
        cg = tl.dot(x, wg, cg)
        cu = tl.dot(x, wu, cu)
    y = (cg * tl.sigmoid(cg)) * cu
    tl.store(Y + pm[:, None] * N + pn[None, :], y.to(tl.float16))


@triton.jit
def _triton_two_gemm(
    A, B, D, Y,
    STEPS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    bid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN, BN), dtype=tl.float32)
    for t in tl.range(0, STEPS):
        base_a = (bid * STEPS + t) * BM * BK
        base_b = (bid * STEPS + t) * BK * BN
        base_d = (bid * STEPS + t) * BM * BN
        a = tl.load(A + base_a + rm[:, None] * BK + rk[None, :])
        b = tl.load(B + base_b + rk[:, None] * BN + rn[None, :])
        d = tl.load(D + base_d + rm[:, None] * BN + rn[None, :])
        c1 = tl.dot(a, b)
        s = tl.maximum(c1, 0.0).to(tl.float16)
        acc = tl.dot(tl.trans(s), d, acc)
    tl.store(Y + bid * BN * BN + rn[:, None] * BN + rn[None, :], acc.to(tl.float16))


@triton.jit
def _triton_gated_gemm(
    X, G, W, Y, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X + pm[:, None] * K + pk[None, :])
        g = tl.load(G + pk[:, None] * M + pm[None, :])
        w = tl.load(W + pk[:, None] * N + pn[None, :])
        a = x * tl.trans(g)
        acc = tl.dot(a, w, acc)
    tl.store(Y + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _triton_int8_fa(
    Q, K, VT, Out, S,
    Q_LEN: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    SCALE_VAL: tl.constexpr,
):
    pid = tl.program_id(0)
    n_q_blks = Q_LEN // BM
    bh = pid // n_q_blks
    qm = (pid % n_q_blks) * BM + tl.arange(0, BM)
    ds = tl.arange(0, D)
    q = tl.load(Q + (bh * Q_LEN + qm[:, None]) * D + ds[None, :])
    acc = tl.zeros((BM, D), dtype=tl.float32)
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    for k_off in tl.range(0, S, BN):
        kn = k_off + tl.arange(0, BN)
        k_t = tl.load(K + (bh * S + kn[:, None]) * D + ds[None, :])
        vt = tl.load(VT + (bh * D + ds[:, None]) * S + kn[None, :])
        sc = tl.dot(q, tl.trans(k_t)).to(tl.float32) * SCALE_VAL
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        s_i8 = (p * 127.0).to(tl.int8)
        acc = acc + tl.dot(s_i8, tl.trans(vt)).to(tl.float32)
        m_i = m_new
    out = (acc / (l_i[:, None] * 127.0 + 1e-6)).to(tl.float16)
    tl.store(Out + (bh * Q_LEN + qm[:, None]) * D + ds[None, :], out)


# ===========================================================================
# Benchmark Runners
# ===========================================================================

def run_marlin_w8a16(label: str, w_dtype: str, M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), w_dtype),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), w_dtype)
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    torch.manual_seed(0)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    if w_dtype == "int8":
        Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    else:
        Wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.5 + 0.5
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X[:BM].float() @ (Wq[:, :BN].float() * S[:BN].float()[None, :])).to(torch.float16)

    def _run_fac(art):
        wq_in = art.repack_fns["Wq_t"](Wq) if "Wq_t" in art.repack_fns else Wq
        return lambda: art.kernel(X, wq_in, S, Y)

    nat, best = auto_select_a100(
        pf, static_weights=("Wq_t", "S_t"), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=_run_fac,
        verify_fn=lambda art: (Y[:BM, :BN] - ref).abs().max().item(),
    )

    tr_ms, tr_note = float("nan"), ""
    Y_tr = torch.empty((M, N), dtype=torch.float16, device="cuda")
    try:
        comp = _triton_marlin_w8a16[(M // BM, N // BN)](
            X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
        )
        torch.cuda.synchronize()
        err_tr = (Y_tr[:BM, :BN] - ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.15:
            tr_ms = bench_ms(lambda: _triton_marlin_w8a16[(M // BM, N // BN)](
                X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def run_marlin_w4a16(label: str, M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "uint4"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "uint4")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = (T.Cast("float16", Wq_s[i, j]) - T.float16(8.0)) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    torch.manual_seed(0)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    wq_log = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    wq_packed = _pack_subbyte_last_dim(wq_log, 4).contiguous()
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X[:BM].float() @ ((wq_log[:, :BN].float() - 8.0) * S[:BN].float()[None, :])).to(torch.float16)

    def _run_fac(art):
        wq_in = art.repack_fns["Wq_t"](wq_packed) if "Wq_t" in art.repack_fns else wq_packed
        return lambda: art.kernel(X, wq_in, S, Y)

    nat, best = auto_select_a100(
        pf, static_weights=("Wq_t", "S_t"), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=_run_fac,
        verify_fn=lambda art: (Y[:BM, :BN] - ref).abs().max().item(),
    )

    tr_ms, tr_note = float("nan"), ""
    Y_tr = torch.empty((M, N), dtype=torch.float16, device="cuda")
    try:
        comp = _triton_marlin_w4a16[(M // BM, N // BN)](
            X, wq_packed, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
        )
        torch.cuda.synchronize()
        err_tr = (Y_tr[:BM, :BN] - ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.15:
            tr_ms = bench_ms(lambda: _triton_marlin_w4a16[(M // BM, N // BN)](
                X, wq_packed, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def run_swiglu(label: str, w_dtype: str, M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), w_dtype),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), w_dtype),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wgq_s = T.alloc_shared((BK, BN), w_dtype)
            Wuq_s = T.alloc_shared((BK, BN), w_dtype)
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
            for k in T.Pipelined(K // BK, num_stages=stages):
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

    torch.manual_seed(1)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    if w_dtype == "int8":
        Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    else:
        Wg = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        Wu = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    cg_r = X[:BM].float() @ (Wg[:, :BN].float() * Sg[:BN].float()[None, :])
    cu_r = X[:BM].float() @ (Wu[:, :BN].float() * Su[:BN].float()[None, :])
    ref = (torch.nn.functional.silu(cg_r) * cu_r).to(torch.float16)

    def _run_fac(art):
        wg_in = art.repack_fns["Wgq_t"](Wg) if "Wgq_t" in art.repack_fns else Wg
        wu_in = art.repack_fns["Wuq_t"](Wu) if "Wuq_t" in art.repack_fns else Wu
        return lambda: art.kernel(X, wg_in, Sg, wu_in, Su, Y)

    nat, best = auto_select_a100(
        pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=_run_fac,
        verify_fn=lambda art: (Y[:BM, :BN] - ref).abs().max().item(),
    )

    tr_ms, tr_note = float("nan"), ""
    Y_tr = torch.empty((M, N), dtype=torch.float16, device="cuda")
    try:
        comp = _triton_swiglu_w8a16[(M // BM, N // BN)](
            X, Wg, Sg, Wu, Su, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
        )
        torch.cuda.synchronize()
        err_tr = (Y_tr[:BM, :BN] - ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.15:
            tr_ms = bench_ms(lambda: _triton_swiglu_w8a16[(M // BM, N // BN)](
                X, Wg, Sg, Wu, Su, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def run_two_gemm(label: str, threads: int, stages: int, M: int = 128, N: int = 128, K: int = 64):
    BATCH, STEPS = 512, 16

    @T.prim_func
    def pf(
        A_t: T.Tensor((BATCH, STEPS, M, K), "float16"),
        B_t: T.Tensor((BATCH, STEPS, K, N), "float16"),
        D_t: T.Tensor((BATCH, STEPS, M, N), "float16"),
        Y_t: T.Tensor((BATCH, N, N), "float16"),
    ):
        with T.Kernel(BATCH, threads=threads) as (bx,):
            A_s = T.alloc_shared((M, K), "float16")
            B_s = T.alloc_shared((K, N), "float16")
            D_s = T.alloc_shared((M, N), "float16")
            C1_f = T.alloc_fragment((M, N), "float32")
            S_s = T.alloc_shared((M, N), "float16")
            C2_f = T.alloc_fragment((N, N), "float32")
            Y_s = T.alloc_shared((N, N), "float16")
            T.clear(C2_f)
            for step in T.Pipelined(STEPS, num_stages=stages):
                T.copy(A_t[bx, step, 0:M, 0:K], A_s)
                T.copy(B_t[bx, step, 0:K, 0:N], B_s)
                T.copy(D_t[bx, step, 0:M, 0:N], D_s)
                T.gemm(A_s, B_s, C1_f, clear_accum=True)
                for i, j in T.Parallel(M, N):
                    S_s[i, j] = T.Cast("float16", T.max(C1_f[i, j], T.float32(0.0)))
                T.gemm(S_s, D_s, C2_f, transpose_A=True)
            T.copy(C2_f, Y_s)
            T.copy(Y_s, Y_t[bx, 0:N, 0:N])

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

    nat, best = auto_select_a100(
        pf, static_weights=(), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=lambda art: (lambda: art.kernel(A, B, D, Y)),
        verify_fn=lambda art: (Y[:1] - ref).abs().max().item(),
        candidate_filter=lambda p, g: any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites),
    )

    tr_ms, tr_note = float("nan"), ""
    Y_tr = torch.empty((BATCH, N, N), device="cuda", dtype=torch.float16)
    try:
        comp = _triton_two_gemm[(BATCH,)](
            A, B, D, Y_tr, STEPS=STEPS, BM=M, BN=N, BK=K, num_stages=stages, num_warps=threads // 32
        )
        torch.cuda.synchronize()
        err_tr = (Y_tr[:1] - ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.1:
            tr_ms = bench_ms(lambda: _triton_two_gemm[(BATCH,)](
                A, B, D, Y_tr, STEPS=STEPS, BM=M, BN=N, BK=K, num_stages=stages, num_warps=threads // 32
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def run_gated_gemm(label: str, M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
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
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, A_s)
                T.gemm(A_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.1
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = ((X[:BM].float() * G[:, :BM].float().t()) @ W[:, :BN].float()).to(torch.float16)

    def _run_fac(art):
        g_in = art.repack_fns["G_t"](G) if "G_t" in art.repack_fns else G
        return lambda: art.kernel(X, g_in, W, Y)

    nat, best = auto_select_a100(
        pf, static_weights=("G_t",), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=_run_fac,
        verify_fn=lambda art: (Y[:BM, :BN] - ref).abs().max().item(),
    )

    tr_ms, tr_note = float("nan"), ""
    Y_tr = torch.empty((M, N), device="cuda", dtype=torch.float16)
    try:
        comp = _triton_gated_gemm[(M // BM, N // BN)](
            X, G, W, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
        )
        torch.cuda.synchronize()
        err_tr = (Y_tr[:BM, :BN] - ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.1:
            tr_ms = bench_ms(lambda: _triton_gated_gemm[(M // BM, N // BN)](
                X, G, W, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stages, num_warps=threads // 32
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def run_int8_fa(label: str, BH: int, Q_LEN: int, S: int, D: int, BM: int, BN: int, threads: int, stages: int):
    scale_val = (1.0 / (D ** 0.5)) * 1.44269504 * 0.01

    @T.prim_func
    def pf(
        Q: T.Tensor((BH, Q_LEN, D), "int8"),
        K: T.Tensor((BH, S, D), "int8"),
        VT: T.Tensor((BH, D, S), "int8"),
        Out: T.Tensor((BH, Q_LEN, D), "float16"),
    ):
        with T.Kernel(Q_LEN // BM, BH, threads=threads) as (bx, by):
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

            T.copy(Q[by, bx * BM:(bx + 1) * BM, 0:D], Q_s)
            T.fill(m_i, -1e9)
            T.fill(l_i, 0.0)
            T.fill(acc_of, 0.0)
            for k in T.Pipelined(S // BN, num_stages=stages):
                T.copy(K[by, k * BN:(k + 1) * BN, 0:D], K_s)
                T.copy(VT[by, 0:D, k * BN:(k + 1) * BN], VT_s)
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
            T.copy(O_s, Out[by, bx * BM:(bx + 1) * BM, 0:D])

    torch.manual_seed(7)
    Q = torch.randint(-8, 8, (BH, Q_LEN, D), dtype=torch.int8, device="cuda")
    K = torch.randint(-8, 8, (BH, S, D), dtype=torch.int8, device="cuda")
    V = torch.randint(-8, 8, (BH, S, D), dtype=torch.int8, device="cuda")
    VT = V.transpose(-1, -2).contiguous()
    O_nat_ref = torch.empty((BH, Q_LEN, D), dtype=torch.float16, device="cuda")
    O_cur = torch.empty((BH, Q_LEN, D), dtype=torch.float16, device="cuda")
    nat_captured = [False]

    def _run_fac(art):
        vt_in = art.repack_fns["VT"](VT) if "VT" in art.repack_fns else VT
        out_buf = O_nat_ref if art.plan.layout.native_equivalent else O_cur
        return lambda: art.kernel(Q, K, vt_in, out_buf)

    def _verify(art):
        if art.plan.layout.native_equivalent:
            nat_captured[0] = True
            return 0.0
        return (O_cur - O_nat_ref).abs().max().item()

    nat, best = auto_select_a100(
        pf, static_weights=("VT",), num_stages=stages, num_warps=threads // 32,
        run_fn_factory=_run_fac, verify_fn=_verify,
        candidate_filter=lambda p, g: any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites),
        max_candidates=6,
    )

    tr_ms, tr_note = float("nan"), ""
    O_tr = torch.empty((BH, Q_LEN, D), dtype=torch.float16, device="cuda")
    try:
        comp = _triton_int8_fa[(BH * (Q_LEN // BM),)](
            Q, K, VT, O_tr, S, Q_LEN=Q_LEN, D=D, BM=BM, BN=BN, SCALE_VAL=scale_val,
            num_stages=stages, num_warps=threads // 32,
        )
        torch.cuda.synchronize()
        err_tr = (O_tr - O_nat_ref).abs().max().item()
        if math.isfinite(err_tr) and err_tr < 0.25:
            tr_ms = bench_ms(lambda: _triton_int8_fa[(BH * (Q_LEN // BM),)](
                Q, K, VT, O_tr, S, Q_LEN=Q_LEN, D=D, BM=BM, BN=BN, SCALE_VAL=scale_val,
                num_stages=stages, num_warps=threads // 32,
            ))
            led_tr = parse_triton_compiled_kernel(comp, A100_SPEC)
            tr_note = f"regs={led_tr.regs_per_thread} smem={led_tr.smem_bytes}B err={err_tr:.4f}"
        else:
            tr_note = f"err={err_tr:.4f}"
    except Exception as exc:
        tr_note = f"N/A ({str(exc)[:45]})"

    return _report_row(label, nat, best, tr_ms, tr_note)


def _report_row(label: str, nat, best, tr_ms: float, tr_note: str) -> dict[str, Any]:
    nat_ms, nat_err, nat_art = nat
    nat_tel = tl_ptx_telemetry(nat_art)
    lp_ms = best[0] if best else float("nan")
    lp_err = best[1] if best else float("nan")
    lp_art = best[2] if best else None
    lp_tel = tl_ptx_telemetry(lp_art) if lp_art else {}
    sp_tl = nat_ms / lp_ms if (best and lp_ms > 0) else float("nan")
    sp_tr = tr_ms / lp_ms if (best and math.isfinite(tr_ms) and lp_ms > 0) else float("nan")
    print(f"\n[{label}]")
    print(f"  Native TL   : {nat_ms:.4f} ms | err={nat_err:.5f} | {fmt_tel(nat_tel)}")
    if best:
        print(f"  LayPipe-Auto: {lp_ms:.4f} ms | err={lp_err:.5f} | {fmt_tel(lp_tel)} | repack={list(lp_art.repack_fns)}")
    else:
        print("  LayPipe-Auto: N/A")
    tr_s = f"{tr_ms:.4f} ms" if math.isfinite(tr_ms) else "N/A"
    print(f"  NativeTriton: {tr_s} | {tr_note}")
    print(f"  >>> Speedup : vs Native TL = {sp_tl:.3f}x | vs Native Triton = {sp_tr:.3f}x")
    return {
        "label": label,
        "native_tl_ms": nat_ms,
        "native_tl_tel": nat_tel,
        "laypipe_ms": lp_ms,
        "laypipe_err": lp_err,
        "laypipe_tel": lp_tel,
        "laypipe_repack": list(lp_art.repack_fns) if lp_art else [],
        "triton_ms": tr_ms if math.isfinite(tr_ms) else None,
        "triton_note": tr_note,
        "speedup_vs_tl": sp_tl if math.isfinite(sp_tl) else None,
        "speedup_vs_triton": sp_tr if math.isfinite(sp_tr) else None,
    }


def main():
    print("=" * 96)
    print(f"A100 (SM80) LAYOUT-ONLY 3-WAY BENCHMARK | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 96)
    rows = []
    # Part A: H100-ported workloads (SM80-compatible)
    rows.append(run_marlin_w8a16("H100-Port: Marlin FP8-stored Decode 64x4k (64x64 t128 s3)", "float8_e4m3fn", 64, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w8a16("H100-Port: Marlin FP8-stored Prefill 1024x4k (64x64 t128 s3)", "float8_e4m3fn", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w8a16("H100-Port: Marlin FP8-stored Prefill 1024x4k (128x128 t256 s3)", "float8_e4m3fn", 1024, 4096, 4096, 128, 128, 64, 256, 3))
    rows.append(run_swiglu("H100-Port: SwiGLU FP8-stored 1024x4k (64x64 t128 s3)", "float8_e4m3fn", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_two_gemm("H100-Port: Two-GEMM Transpose 512x16 128x128x64 (t128 s2)", 128, 2))
    rows.append(run_two_gemm("H100-Port: Two-GEMM Transpose 512x16 128x128x64 (t256 s2)", 256, 2))
    rows.append(run_gated_gemm("H100-Port: Gated GEMM 1024x4k (64x64 t128 s3)", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_gated_gemm("H100-Port: Gated GEMM 2048x4k (64x64 t128 s3)", 2048, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_gated_gemm("H100-Port: Gated GEMM 2048x4k (128x128 t256 s3)", 2048, 4096, 4096, 128, 128, 64, 256, 3))

    # Part B: A100-native quantized & SM80 Tensor Core workloads
    rows.append(run_marlin_w8a16("A100-Native: Marlin INT8 Decode 64x4k (64x64 t128 s3)", "int8", 64, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w8a16("A100-Native: Marlin INT8 Prefill 1024x4k (64x64 t128 s3)", "int8", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w8a16("A100-Native: Marlin INT8 Prefill 1024x4k (128x128 t256 s3)", "int8", 1024, 4096, 4096, 128, 128, 64, 256, 3))
    rows.append(run_marlin_w8a16("A100-Native: Llama3-FFN INT8 256x14336x4k (64x64 t128 s3)", "int8", 256, 14336, 4096, 64, 64, 64, 128, 3))
    rows.append(run_swiglu("A100-Native: SwiGLU INT8 1024x4k (64x64 t128 s3)", "int8", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w4a16("A100-Native: Marlin W4A16 (uint4) Decode 64x4k (64x64 t128 s3)", 64, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w4a16("A100-Native: Marlin W4A16 (uint4) Prefill 1024x4k (64x64 t128 s3)", 1024, 4096, 4096, 64, 64, 64, 128, 3))
    rows.append(run_marlin_w4a16("A100-Native: Marlin W4A16 (uint4) Prefill 1024x4k (128x128 t256 s3)", 1024, 4096, 4096, 128, 128, 64, 256, 3))
    rows.append(run_marlin_w4a16("A100-Native: Llama3-FFN W4A16 (uint4) 256x14336x4k (64x64 t128 s3)", 256, 14336, 4096, 64, 64, 64, 128, 3))
    rows.append(run_int8_fa("A100-Native: INT8 FlashAttn GQA B=16 H=64 S=4096 (64x64 t128 s3)", 16, 64, 4096, 128, 64, 64, 128, 3))
    rows.append(run_int8_fa("A100-Native: INT8 FlashAttn Prefill B=4 H=8 S=4096 (128x64 t256 s2)", 32, 4096, 4096, 128, 128, 64, 256, 2))
    rows.append(run_two_gemm("A100-Native: Two-GEMM Transpose 512x16 64x64x64 (t128 s3)", 128, 3, M=64, N=64, K=64))

    out_path = "a100_layout_only_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
