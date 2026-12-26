"""Hand-Written SOTA Library Comparison Suite on H100 PCIe (`benchmarks/bench_h100_handwritten_libs.py`).

Benchmarks LayPipe's unified H100 evaluation workloads (`results/H100/h100_unified_eval.json`)
against hand-written CUDA/CuTe/SASS libraries under identical shapes, dtypes, and CUDA-event
median timing (`warmup=15, rep=60`), with explicit numerical verification (`max_err`).

Suites (selected via `--suite`):
  - `cublas_cudnn`: Run in `tilelang` env (PyTorch 2.13+cu126, cuBLAS/cuBLASLt 12.6, cuDNN 9.10.2,
                    and `torch.compile(mode="max-autotune-no-cudagraphs")`).
  - `fa3_flashinfer`: Run in `torch` env (FlashAttention-3 3.0.0 `flash_attn_interface` and
                      FlashInfer 0.6.13 `single_prefill_with_kv_cache` / `BatchMLAPagedAttentionWrapper`).
  - `merge`: Combine `h100_unified_eval.json` + hand-written suites into one paper-ready JSON & table.
"""

import argparse
import json
import math
import os
import subprocess
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def bench_ms(fn: Callable[[], Any], *, warmup: int = 15, rep: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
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


def check_gpu_clean() -> None:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader", "-i", vis],
            text=True,
            timeout=5,
        ).strip()
        me = str(os.getpid())
        others = [ln for ln in out.splitlines() if ln.strip() and not ln.strip().startswith(me + ",")]
        if others:
            print(f"[WARN] Other processes detected on GPU {vis}: {others}", flush=True)
        else:
            print(f"[INFO] GPU {vis} ({torch.cuda.get_device_name(0)}) is exclusive/clean.", flush=True)
    except Exception:
        pass


def record_entry(
    entries: list[dict[str, Any]],
    wid: str,
    shape: str,
    flops: float,
    lib_name: str,
    category: str,
    ms: float | None,
    err: float | None = None,
    note: str = "",
) -> None:
    if ms is None:
        print(f"  [{wid:<16} | {shape:<20}] {lib_name:<44} ({category:<10}): UNSUPPORTED ({note})", flush=True)
        entries.append(
            {
                "id": wid,
                "shape": shape,
                "flops": flops,
                "library": lib_name,
                "category": category,
                "ms": None,
                "tf": None,
                "max_err": None,
                "note": note,
            }
        )
        return
    tf = flops / (max(1e-9, ms) * 1e9)
    err_s = f"{err:.5f}" if err is not None else "N/A"
    print(
        f"  [{wid:<16} | {shape:<20}] {lib_name:<44} ({category:<10}): "
        f"{ms:7.4f} ms ({tf:6.1f} TF) | err={err_s} {note}",
        flush=True,
    )
    entries.append(
        {
            "id": wid,
            "shape": shape,
            "flops": flops,
            "library": lib_name,
            "category": category,
            "ms": round(ms, 5),
            "tf": round(tf, 1),
            "max_err": round(err, 6) if err is not None else None,
            "note": note,
        }
    )


def _try_compile(fn: Callable) -> Callable | None:
    try:
        torch._dynamo.reset()
        return torch.compile(fn, mode="max-autotune-no-cudagraphs")
    except Exception as e:
        print(f"    [WARN] torch.compile failed: {e}", flush=True)
        return None


# ===========================================================================
# Suite 1: cuBLAS / cuBLASLt / cuDNN 9.10 / torch.compile (tilelang env)
# ===========================================================================

def run_cublas_cudnn_suite() -> dict[str, Any]:
    check_gpu_clean()
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []

    print("=" * 120)
    print(f"SUITE 1: cuBLAS / cuBLASLt / cuDNN / torch.compile | torch {torch.__version__} | cuDNN {torch.backends.cudnn.version()}")
    print("=" * 120, flush=True)

    # -----------------------------------------------------------------------
    # 1. Marlin W8A16 GEMM (2048x4096x4096): X16 @ (Wq8.fp16 * S16)
    # -----------------------------------------------------------------------
    M, N, K = 2048, 4096, 4096
    flops_gemm = 2.0 * M * N * K
    X16 = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    ref_marlin = (X16[:128].float() @ (Wq8[:, :128].float() * S16[:128].float()[None, :])).half()

    def _marlin_eager():
        return X16 @ (Wq8.to(torch.float16) * S16)

    y = _marlin_eager()
    record_entry(entries, "marlin", "2048x4096x4096", flops_gemm,
                 "PyTorch+cuBLAS (Unfused W8->FP16)", "e2e_fair",
                 bench_ms(_marlin_eager), (y[:128, :128] - ref_marlin).abs().max().item())

    fn_c = _try_compile(lambda x, w, s: x @ (w.to(torch.float16) * s))
    if fn_c is not None:
        y = fn_c(X16, Wq8, S16)
        record_entry(entries, "marlin", "2048x4096x4096", flops_gemm,
                     "torch.compile (Inductor+cuBLAS)", "e2e_fair",
                     bench_ms(lambda: fn_c(X16, Wq8, S16)), (y[:128, :128] - ref_marlin).abs().max().item())

    W16_pre = (Wq8.to(torch.float16) * S16).contiguous()
    y = X16 @ W16_pre
    record_entry(entries, "marlin", "2048x4096x4096", flops_gemm,
                 "cuBLAS FP16 (Oracle Pre-Dequant)", "oracle",
                 bench_ms(lambda: X16 @ W16_pre), (y[:128, :128] - ref_marlin).abs().max().item(),
                 "2x weight bytes, 0 dequant")
    del W16_pre

    # -----------------------------------------------------------------------
    # 2. Llama-3 70B FFN W8A16 (512x14336x8192)
    # -----------------------------------------------------------------------
    M70, N70, K70 = 512, 14336, 8192
    flops_70 = 2.0 * M70 * N70 * K70
    X70 = torch.randn(M70, K70, device="cuda", dtype=torch.float16) * 0.08
    Wq70 = (torch.randn(K70, N70, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S70 = torch.rand(N70, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    ref70 = (X70[:128].float() @ (Wq70[:, :128].float() * S70[:128].float()[None, :])).half()

    def _l70_eager():
        return X70 @ (Wq70.to(torch.float16) * S70)

    y = _l70_eager()
    record_entry(entries, "llama3_70b_ffn", "512x14336x8192", flops_70,
                 "PyTorch+cuBLAS (Unfused W8->FP16)", "e2e_fair",
                 bench_ms(_l70_eager), (y[:128, :128] - ref70).abs().max().item())

    fn_c = _try_compile(lambda x, w, s: x @ (w.to(torch.float16) * s))
    if fn_c is not None:
        y = fn_c(X70, Wq70, S70)
        record_entry(entries, "llama3_70b_ffn", "512x14336x8192", flops_70,
                     "torch.compile (Inductor+cuBLAS)", "e2e_fair",
                     bench_ms(lambda: fn_c(X70, Wq70, S70)), (y[:128, :128] - ref70).abs().max().item())

    W70_pre = (Wq70.to(torch.float16) * S70).contiguous()
    y = X70 @ W70_pre
    record_entry(entries, "llama3_70b_ffn", "512x14336x8192", flops_70,
                 "cuBLAS FP16 (Oracle Pre-Dequant)", "oracle",
                 bench_ms(lambda: X70 @ W70_pre), (y[:128, :128] - ref70).abs().max().item(),
                 "235MB FP16 weights vs 117MB W8")
    del X70, Wq70, S70, W70_pre, ref70
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3. W8A16 SwiGLU MLP (2048x4096x4096): SiLU(X @ (Wg*Sg)) * (X @ (Wu*Su))
    # -----------------------------------------------------------------------
    flops_sw = 4.0 * M * N * K
    Wg8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Wu8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Sg16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Su16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    cg_r = X16[:128].float() @ (Wg8[:, :128].float() * Sg16[:128].float()[None, :])
    cu_r = X16[:128].float() @ (Wu8[:, :128].float() * Su16[:128].float()[None, :])
    ref_sw = (F.silu(cg_r) * cu_r).half()

    def _sw_eager():
        g = X16 @ (Wg8.to(torch.float16) * Sg16)
        u = X16 @ (Wu8.to(torch.float16) * Su16)
        return F.silu(g) * u

    y = _sw_eager()
    record_entry(entries, "w8a16_swiglu", "2048x4096x4096", flops_sw,
                 "PyTorch+cuBLAS (Unfused 2-GEMM)", "e2e_fair",
                 bench_ms(_sw_eager), (y[:128, :128] - ref_sw).abs().max().item())

    fn_c = _try_compile(lambda x, wg, sg, wu, su: F.silu(x @ (wg.to(torch.float16) * sg)) * (x @ (wu.to(torch.float16) * su)))
    if fn_c is not None:
        y = fn_c(X16, Wg8, Sg16, Wu8, Su16)
        record_entry(entries, "w8a16_swiglu", "2048x4096x4096", flops_sw,
                     "torch.compile (Inductor+cuBLAS 2-GEMM)", "e2e_fair",
                     bench_ms(lambda: fn_c(X16, Wg8, Sg16, Wu8, Su16)), (y[:128, :128] - ref_sw).abs().max().item())

    # Offline concatenated [Wg, Wu] (single cuBLAS GEMM + fused SwiGLU)
    Wgu8 = torch.cat([Wg8, Wu8], dim=1).contiguous()
    Sgu16 = torch.cat([Sg16, Su16], dim=0).contiguous()
    fn_cat = _try_compile(lambda x, w, s: (lambda o: F.silu(o[:, :N]) * o[:, N:])(x @ (w.to(torch.float16) * s)))
    if fn_cat is not None:
        y = fn_cat(X16, Wgu8, Sgu16)
        record_entry(entries, "w8a16_swiglu", "2048x4096x4096", flops_sw,
                     "torch.compile+cuBLAS (Concat W8 1-GEMM)", "e2e_fair",
                     bench_ms(lambda: fn_cat(X16, Wgu8, Sgu16)), (y[:128, :128] - ref_sw).abs().max().item())

    Wgu16_pre = (Wgu8.to(torch.float16) * Sgu16).contiguous()
    fn_pre = _try_compile(lambda x, w: (lambda o: F.silu(o[:, :N]) * o[:, N:])(x @ w))
    if fn_pre is not None:
        y = fn_pre(X16, Wgu16_pre)
        record_entry(entries, "w8a16_swiglu", "2048x4096x4096", flops_sw,
                     "cuBLAS FP16 Concat+SwiGLU (Oracle Pre-Deq)", "oracle",
                     bench_ms(lambda: fn_pre(X16, Wgu16_pre)), (y[:128, :128] - ref_sw).abs().max().item())
    del Wg8, Wu8, Sg16, Su16, Wgu8, Sgu16, Wgu16_pre, ref_sw

    # -----------------------------------------------------------------------
    # 4. Gated GEMM FP16 (2048x4096x4096): (X * G^T) @ W, G stored (K, M)
    # -----------------------------------------------------------------------
    G16 = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W16 = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    ref_gg = ((X16[:128].float() * G16[:, :128].float().T) @ W16[:, :128].float()).half()

    def _gg_eager():
        return (X16 * G16.t()) @ W16

    y = _gg_eager()
    record_entry(entries, "gated_gemm", "2048x4096x4096", flops_gemm,
                 "PyTorch+cuBLAS (Eager Transpose+Mul+MM)", "e2e_fair",
                 bench_ms(_gg_eager), (y[:128, :128] - ref_gg).abs().max().item())

    fn_c = _try_compile(lambda x, g, w: (x * g.t()) @ w)
    if fn_c is not None:
        y = fn_c(X16, G16, W16)
        record_entry(entries, "gated_gemm", "2048x4096x4096", flops_gemm,
                     "torch.compile (Inductor+cuBLAS, G:(K,M))", "e2e_fair",
                     bench_ms(lambda: fn_c(X16, G16, W16)), (y[:128, :128] - ref_gg).abs().max().item())

    # Offline pre-transposed G_mk (fair match for LayPipe static PrepackHBM(G))
    G16_mk = G16.t().contiguous()
    fn_c2 = _try_compile(lambda x, g, w: (x * g) @ w)
    if fn_c2 is not None:
        y = fn_c2(X16, G16_mk, W16)
        record_entry(entries, "gated_gemm", "2048x4096x4096", flops_gemm,
                     "torch.compile+cuBLAS (Pre-Transposed G)", "e2e_fair",
                     bench_ms(lambda: fn_c2(X16, G16_mk, W16)), (y[:128, :128] - ref_gg).abs().max().item())

    XG_pre = (X16 * G16_mk).contiguous()
    y = XG_pre @ W16
    record_entry(entries, "gated_gemm", "2048x4096x4096", flops_gemm,
                 "cuBLAS Pure FP16 GEMM (Oracle Pre-Gated)", "oracle",
                 bench_ms(lambda: XG_pre @ W16), (y[:128, :128] - ref_gg).abs().max().item())
    del G16, G16_mk, XG_pre, W16, ref_gg

    # -----------------------------------------------------------------------
    # 5. FP8 VTrans GEMM (R=1 dynamic V:(K,N) row-major, 2048x4096x4096)
    # 6. FP8 Dual-Out GEMM (R=1 dynamic V8a, V8b:(K,N), 2048x4096x4096)
    # -----------------------------------------------------------------------
    A8 = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V8a = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V8b = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    sa = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    sb = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    ref_v1 = (A8[:128].float() @ V8a[:, :128].float()).half()
    ref_v2 = (A8[:128].float() @ V8b[:, :128].float()).half()

    # Sweep use_fast_accum in {True, False} for cuBLASLt FP8
    def _best_scaled_mm_r1(v_mat):
        best = (1e9, False, None)
        for ufa in (True, False):
            def _run(ufa=ufa):
                vc = v_mat.t().contiguous().t()
                return torch._scaled_mm(A8, vc, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=ufa)
            y_out = _run()
            ms_v = bench_ms(_run)
            if ms_v < best[0]:
                best = (ms_v, ufa, y_out)
        return best

    ms_v1, ufa_v1, y_v1 = _best_scaled_mm_r1(V8a)
    record_entry(entries, "fp8_vtrans", "2048x4096x4096", flops_gemm,
                 f"cuBLASLt FP8 (R=1: Trans+scaled_mm)", "e2e_fair",
                 ms_v1, (y_v1[:128, :128] - ref_v1).abs().max().item(), f"fast_accum={ufa_v1}")

    fn_vt_c = _try_compile(lambda a, v, s1, s2: torch._scaled_mm(a, v.t().contiguous().t(), scale_a=s1, scale_b=s2, out_dtype=torch.float16, use_fast_accum=True))
    if fn_vt_c is not None:
        y = fn_vt_c(A8, V8a, sa, sb)
        record_entry(entries, "fp8_vtrans", "2048x4096x4096", flops_gemm,
                     "torch.compile+cuBLASLt FP8 (R=1 Fair)", "e2e_fair",
                     bench_ms(lambda: fn_vt_c(A8, V8a, sa, sb)), (y[:128, :128] - ref_v1).abs().max().item())

    V8a_col = V8a.t().contiguous().t()
    best_or = (1e9, False, None)
    for ufa in (True, False):
        fn_or = lambda ufa=ufa: torch._scaled_mm(A8, V8a_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=ufa)
        yo = fn_or()
        ms_o = bench_ms(fn_or)
        if ms_o < best_or[0]:
            best_or = (ms_o, ufa, yo)
    record_entry(entries, "fp8_vtrans", "2048x4096x4096", flops_gemm,
                 "cuBLASLt FP8 TN (Oracle Pre-Transposed)", "oracle",
                 best_or[0], (best_or[2][:128, :128] - ref_v1).abs().max().item(), f"fast_accum={best_or[1]}")

    # FP8 Dual-Out (R=1)
    def _dual_r1():
        v1c = V8a.t().contiguous().t()
        v2c = V8b.t().contiguous().t()
        c1 = torch._scaled_mm(A8, v1c, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
        c2 = torch._scaled_mm(A8, v2c, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
        return c1, c2

    c1, c2 = _dual_r1()
    err_d = max((c1[:64, :64] - ref_v1[:64, :64]).abs().max().item(), (c2[:64, :64] - ref_v2[:64, :64]).abs().max().item())
    record_entry(entries, "fp8_dual_out", "2048x4096x4096", flops_sw,
                 "cuBLASLt FP8 (R=1: 2x Trans+scaled_mm)", "e2e_fair",
                 bench_ms(_dual_r1), err_d)

    def _dual_r1_cat():
        vab_c = torch.cat([V8a, V8b], dim=1).t().contiguous().t()
        co = torch._scaled_mm(A8, vab_c, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
        return co[:, :N], co[:, N:]

    c1c, c2c = _dual_r1_cat()
    err_dc1 = max((c1c[:64, :64] - ref_v1[:64, :64]).abs().max().item(), (c2c[:64, :64] - ref_v2[:64, :64]).abs().max().item())
    record_entry(entries, "fp8_dual_out", "2048x4096x4096", flops_sw,
                 "cuBLASLt FP8 (R=1: Cat+Trans+1x scaled_mm)", "e2e_fair",
                 bench_ms(_dual_r1_cat), err_dc1)

    fn_d_c = _try_compile(lambda a, v1, v2, s1, s2: (
        torch._scaled_mm(a, v1.t().contiguous().t(), scale_a=s1, scale_b=s2, out_dtype=torch.float16, use_fast_accum=True),
        torch._scaled_mm(a, v2.t().contiguous().t(), scale_a=s1, scale_b=s2, out_dtype=torch.float16, use_fast_accum=True),
    ))
    if fn_d_c is not None:
        c1t, c2t = fn_d_c(A8, V8a, V8b, sa, sb)
        err_dt = max((c1t[:64, :64] - ref_v1[:64, :64]).abs().max().item(), (c2t[:64, :64] - ref_v2[:64, :64]).abs().max().item())
        record_entry(entries, "fp8_dual_out", "2048x4096x4096", flops_sw,
                     "torch.compile+cuBLASLt FP8 (R=1: 2x Fair)", "e2e_fair",
                     bench_ms(lambda: fn_d_c(A8, V8a, V8b, sa, sb)), err_dt)

    V8b_col = V8b.t().contiguous().t()
    def _dual_oracle():
        c1 = torch._scaled_mm(A8, V8a_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
        c2 = torch._scaled_mm(A8, V8b_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
        return c1, c2

    c1, c2 = _dual_oracle()
    err_d = max((c1[:64, :64] - ref_v1[:64, :64]).abs().max().item(), (c2[:64, :64] - ref_v2[:64, :64]).abs().max().item())
    record_entry(entries, "fp8_dual_out", "2048x4096x4096", flops_sw,
                 "cuBLASLt FP8 TN (Oracle 2x Pre-Transposed)", "oracle",
                 bench_ms(_dual_oracle), err_d)

    V8ab_col = torch.cat([V8a, V8b], dim=1).t().contiguous().t()
    def _dual_oracle_cat():
        return torch._scaled_mm(A8, V8ab_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16, use_fast_accum=True)
    co = _dual_oracle_cat()
    err_dc = max((co[:64, :64] - ref_v1[:64, :64]).abs().max().item(), (co[:64, N:N+64] - ref_v2[:64, :64]).abs().max().item())
    record_entry(entries, "fp8_dual_out", "2048x4096x4096", flops_sw,
                 "cuBLASLt FP8 TN (Oracle Concat 1-GEMM)", "oracle",
                 bench_ms(_dual_oracle_cat), err_dc)
    del A8, V8a, V8b, V8a_col, V8b_col, V8ab_col, ref_v1, ref_v2, X16, Wq8, S16
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 7. FP16 FlashAttention-3 (16x4096x4096x128) — cuDNN 9.10 SDPA
    # -----------------------------------------------------------------------
    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    flops_fa = 4.0 * Ba * Ha * Sa * Da
    Q16 = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
    K16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    V16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    ref_fa16 = (torch.softmax((Q16[0, :256].float() @ K16[0].float().T) / math.sqrt(Da), dim=-1) @ V16[0].float()).half()

    # Test BOTH (B=1, H=16, S=4096, D=128) and (B=16, H=1, S=4096, D=128) for cuDNN SDPA
    best_cd = (1e9, "", 0.0)
    for tag, (q_, k_, v_) in [
        ("B=1,H=16", (Q16.unsqueeze(0).contiguous(), K16.unsqueeze(0).contiguous(), V16.unsqueeze(0).contiguous())),
        ("B=16,H=1", (Q16.unsqueeze(1).contiguous(), K16.unsqueeze(1).contiguous(), V16.unsqueeze(1).contiguous())),
    ]:
        def _run_cd(q_=q_, k_=k_, v_=v_):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(q_, k_, v_, is_causal=False)
        o_cd = _run_cd()
        err_cd = (o_cd[0, 0, :256] - ref_fa16).abs().max().item()
        ms_cd = bench_ms(_run_cd)
        if ms_cd < best_cd[0]:
            best_cd = (ms_cd, tag, err_cd)
    record_entry(entries, "fp16_fa3", "16x4096x4096x128", flops_fa,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA (FP16)", "e2e_fair",
                 best_cd[0], best_cd[2], f"best_shape={best_cd[1]}")

    # -----------------------------------------------------------------------
    # 8. FP8 FlashAttention V:(S,D) (16x4096x4096x128) — cuDNN FP16-cast fallback
    # -----------------------------------------------------------------------
    Q8 = (torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    K8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    V8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    ref_fa8 = (torch.softmax((Q8[0, :256].float() @ K8[0].float().T) / math.sqrt(Da), dim=-1) @ V8[0].float()).half()

    def _cd_fp8_cast():
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(
                Q8.unsqueeze(0).to(torch.float16),
                K8.unsqueeze(0).to(torch.float16),
                V8.unsqueeze(0).to(torch.float16),
                is_causal=False,
            )
    o8c = _cd_fp8_cast()
    record_entry(entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA (FP8->FP16 cast)", "e2e_fair",
                 bench_ms(_cd_fp8_cast), (o8c[0, 0, :256] - ref_fa8).abs().max().item(),
                 "no native PyTorch FP8 SDPA")
    del Q16, K16, V16, Q8, K8, V8, ref_fa16, ref_fa8
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 9a. DeepSeek-V3 FP8 MLA — Shape A (16x4096x4096 D128+64)
    # -----------------------------------------------------------------------
    B_mp, H_mp, S_mp, D_mp, Dpe_mp = 16, 4096, 4096, 128, 64
    flops_mp = 2.0 * B_mp * H_mp * S_mp * (2 * D_mp + Dpe_mp)
    Qmp = (torch.randn(B_mp, H_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpmp = (torch.randn(B_mp, H_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kmp = (torch.randn(B_mp, S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpmp = (torch.randn(B_mp, S_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Vmp = (torch.randn(B_mp, S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    ref_mp = (torch.softmax((Qmp[0, :256].float() @ Kmp[0].float().T + Qpmp[0, :256].float() @ Kpmp[0].float().T) / math.sqrt(D_mp + Dpe_mp), dim=-1) @ Vmp[0].float()).half()

    def _cd_mla_192_e2e():
        qc = torch.cat([Qmp, Qpmp], dim=-1).unsqueeze(0).to(torch.float16)
        kc = torch.cat([Kmp, Kpmp], dim=-1).unsqueeze(0).to(torch.float16)
        vc = Vmp.unsqueeze(0).to(torch.float16)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
    om = _cd_mla_192_e2e()
    record_entry(entries, "deepseek_mla_192", "16x4096x4096 D128+64", flops_mp,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA (Cat+FP16 cast)", "e2e_fair",
                 bench_ms(_cd_mla_192_e2e), (om[0, 0, :256] - ref_mp).abs().max().item())

    qc_pre = torch.cat([Qmp, Qpmp], dim=-1).unsqueeze(0).to(torch.float16).contiguous()
    kc_pre = torch.cat([Kmp, Kpmp], dim=-1).unsqueeze(0).to(torch.float16).contiguous()
    vc_pre = Vmp.unsqueeze(0).to(torch.float16).contiguous()
    def _cd_mla_192_pre():
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(qc_pre, kc_pre, vc_pre, is_causal=False)
    om = _cd_mla_192_pre()
    record_entry(entries, "deepseek_mla_192", "16x4096x4096 D128+64", flops_mp,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA FP16 (Oracle Pre-Cat)", "oracle",
                 bench_ms(_cd_mla_192_pre), (om[0, 0, :256] - ref_mp).abs().max().item())
    del Qmp, Qpmp, Kmp, Kpmp, Vmp, qc_pre, kc_pre, vc_pre, ref_mp
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 9b. DeepSeek-V3 FP8 MLA — Shape B (8x1024x4096 D512+64, exact DeepSeek-V3 latent)
    # -----------------------------------------------------------------------
    Bm, Hm, Sm, Dm, Dpe = 8, 1024, 4096, 512, 64
    flops_mla = 2.0 * Bm * Hm * Sm * (2 * Dm + Dpe)
    Qm = (torch.randn(Bm, Hm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpm = (torch.randn(Bm, Hm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Km = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpm = (torch.randn(Bm, Sm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Vm = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    ref_mla = (torch.softmax((Qm[0, :256].float() @ Km[0].float().T + Qpm[0, :256].float() @ Kpm[0].float().T) / math.sqrt(Dm + Dpe), dim=-1) @ Vm[0].float()).half()

    record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA", "e2e_fair",
                 None, None, "head_dim 576 > 256 limit")

    scale_576 = 1.0 / math.sqrt(Dm + Dpe)
    def _mla512_cublas():
        s = (torch.bmm(Qm.to(torch.float16), Km.to(torch.float16).transpose(1, 2))
             + torch.bmm(Qpm.to(torch.float16), Kpm.to(torch.float16).transpose(1, 2))) * scale_576
        p = torch.softmax(s.float(), dim=-1).to(torch.float16)
        return torch.bmm(p, Vm.to(torch.float16))

    om = _mla512_cublas()
    record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                 "PyTorch+cuBLAS Math Attn (FP8->FP16)", "e2e_fair",
                 bench_ms(_mla512_cublas), (om[0, :256] - ref_mla).abs().max().item())

    fn_m5 = _try_compile(lambda q, qp, k, kp, v: torch.bmm(
        torch.softmax(((torch.bmm(q.to(torch.float16), k.to(torch.float16).transpose(1, 2))
                        + torch.bmm(qp.to(torch.float16), kp.to(torch.float16).transpose(1, 2))) * scale_576).float(), dim=-1).to(torch.float16),
        v.to(torch.float16)))
    if fn_m5 is not None:
        om = fn_m5(Qm, Qpm, Km, Kpm, Vm)
        record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                     "torch.compile (Inductor+cuBLAS Math)", "e2e_fair",
                     bench_ms(lambda: fn_m5(Qm, Qpm, Km, Kpm, Vm)), (om[0, :256] - ref_mla).abs().max().item())
    del Qm, Qpm, Km, Kpm, Vm, ref_mla
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 10a. Two-GEMM Chained — TileLang Shape (512x16x128x128x64)
    # -----------------------------------------------------------------------
    B2, S2, M2, N2, K2 = 512, 16, 128, 128, 64
    flops_2tl = float(B2 * S2 * (2 * M2 * N2 * K2 + 2 * N2 * N2 * M2))
    A2 = torch.randn(B2 * S2, M2, K2, device="cuda", dtype=torch.float16) * 0.1
    B2_t = torch.randn(B2 * S2, K2, N2, device="cuda", dtype=torch.float16) * 0.1
    D2 = torch.randn(B2 * S2, M2, N2, device="cuda", dtype=torch.float16) * 0.1
    ref2 = torch.zeros((N2, N2), device="cuda", dtype=torch.float32)
    for step in range(S2):
        s_ref = torch.relu(A2[step].float() @ B2_t[step].float()).to(torch.float16).float()
        ref2 += s_ref.t() @ D2[step].float()
    ref2 = ref2.half()

    def _two_gemm_cublas():
        s = F.relu(torch.bmm(A2, B2_t))
        y = torch.bmm(s.transpose(1, 2), D2)
        return y.view(B2, S2, N2, N2).sum(dim=1)

    y2 = _two_gemm_cublas()
    record_entry(entries, "two_gemm_tl", "512x16x128x128x64", flops_2tl,
                 "PyTorch+cuBLAS (Unfused BMM+ReLU+BMM)", "e2e_fair",
                 bench_ms(_two_gemm_cublas), (y2[0] - ref2).abs().max().item())

    fn_2c = _try_compile(lambda a, b, d: torch.bmm(F.relu(torch.bmm(a, b)).transpose(1, 2), d).view(B2, S2, N2, N2).sum(dim=1))
    if fn_2c is not None:
        y2 = fn_2c(A2, B2_t, D2)
        record_entry(entries, "two_gemm_tl", "512x16x128x128x64", flops_2tl,
                     "torch.compile (Inductor+cuBLAS BMM)", "e2e_fair",
                     bench_ms(lambda: fn_2c(A2, B2_t, D2)), (y2[0] - ref2).abs().max().item())
    del A2, B2_t, D2, ref2
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 10b. Two-GEMM Chained — Triton Shape (256x32x64x128x64)
    # -----------------------------------------------------------------------
    B2t, S2t, M2t, N2t, K2t = 256, 32, 64, 128, 64
    flops_2tr = float(B2t * S2t * (2 * M2t * N2t * K2t + 2 * N2t * N2t * M2t))
    A2t = torch.randn(B2t * S2t, M2t, K2t, device="cuda", dtype=torch.float16) * 0.1
    B2tt = torch.randn(B2t * S2t, K2t, N2t, device="cuda", dtype=torch.float16) * 0.1
    D2t = torch.randn(B2t * S2t, M2t, N2t, device="cuda", dtype=torch.float16) * 0.1
    ref2t = torch.zeros((N2t, N2t), device="cuda", dtype=torch.float32)
    for step in range(S2t):
        s_ref = torch.relu(A2t[step].float() @ B2tt[step].float()).to(torch.float16).float()
        ref2t += s_ref.t() @ D2t[step].float()
    ref2t = ref2t.half()

    def _two_gemm_tr_cublas():
        s = F.relu(torch.bmm(A2t, B2tt))
        y = torch.bmm(s.transpose(1, 2), D2t)
        return y.view(B2t, S2t, N2t, N2t).sum(dim=1)

    y2t = _two_gemm_tr_cublas()
    record_entry(entries, "two_gemm_tr", "256x32x64x128x64", flops_2tr,
                 "PyTorch+cuBLAS (Unfused BMM+ReLU+BMM)", "e2e_fair",
                 bench_ms(_two_gemm_tr_cublas), (y2t[0] - ref2t).abs().max().item())
    del A2t, B2tt, D2t, ref2t
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 11. FP16 Causal FlashAttention-3 (16x4096x4096x128) — cuDNN 9.10 Causal
    # -----------------------------------------------------------------------
    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    flops_fac = 2.0 * Ba * Ha * Sa * Da
    Qc = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
    Kc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    Vc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    q_idx = torch.arange(256, device="cuda")[:, None]
    k_idx = torch.arange(Sa, device="cuda")[None, :]
    sc_c = ((Qc[0, :256].float() @ Kc[0].float().T) / math.sqrt(Da)).masked_fill(q_idx < k_idx, float("-inf"))
    ref_fac = (torch.softmax(sc_c, dim=-1) @ Vc[0].float()).half()
    best_cd_c = (1e9, "", 0.0)
    for tag, (q_, k_, v_) in [
        ("B=1,H=16", (Qc.unsqueeze(0).contiguous(), Kc.unsqueeze(0).contiguous(), Vc.unsqueeze(0).contiguous())),
        ("B=16,H=1", (Qc.unsqueeze(1).contiguous(), Kc.unsqueeze(1).contiguous(), Vc.unsqueeze(1).contiguous())),
    ]:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            fn = lambda q_=q_, k_=k_, v_=v_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
            o = fn()
            err = (o[0, 0, :256] - ref_fac).abs().max().item()
            ms = bench_ms(fn)
            if ms < best_cd_c[0]:
                best_cd_c = (ms, tag, err)
    record_entry(entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                 f"cuDNN {torch.backends.cudnn.version()} SDPA Causal (FP16)", "e2e_fair",
                 best_cd_c[0], best_cd_c[2], f"best_shape={best_cd_c[1]}")
    del Qc, Kc, Vc, sc_c, ref_fac
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 12. Marlin W4A16 Group-Wise g=128 (256x4096x4096) — cuBLAS / torch.compile
    # -----------------------------------------------------------------------
    from laypipe.runtime.repack import _pack_subbyte_last_dim

    Mw, Nw, Kw, Gw = 256, 4096, 4096, 128
    flops_w4 = 2.0 * Mw * Nw * Kw
    Xw = torch.randn(Mw, Kw, device="cuda", dtype=torch.float16) * 0.1
    Wqu = torch.randint(0, 16, (Kw, Nw), device="cuda", dtype=torch.uint8)
    Wqp = _pack_subbyte_last_dim(Wqu, 4)
    Sgw = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    ref_w4 = (Xw[:128].float() @ ((Wqu[:, :128].float() - 8.0) * Sgw[:, :128].float().repeat_interleave(Gw, dim=0))).half()

    def _w4_eager(x, wp, s):
        lo = (wp & 0x0F).to(torch.float16) - 8.0
        hi = ((wp >> 4) & 0x0F).to(torch.float16) - 8.0
        w = torch.stack([lo, hi], dim=-1).reshape(Kw, Nw) * s.repeat_interleave(Gw, dim=0)
        return x @ w

    yw = _w4_eager(Xw, Wqp, Sgw)
    record_entry(entries, "marlin_w4_g128", "256x4096x4096", flops_w4,
                 "PyTorch+cuBLAS (Unfused W4->FP16)", "e2e_fair",
                 bench_ms(lambda: _w4_eager(Xw, Wqp, Sgw)), (yw[:128, :128] - ref_w4).abs().max().item())

    fn_w4c = _try_compile(_w4_eager)
    if fn_w4c is not None:
        yw = fn_w4c(Xw, Wqp, Sgw)
        record_entry(entries, "marlin_w4_g128", "256x4096x4096", flops_w4,
                     "torch.compile (Inductor+cuBLAS W4)", "e2e_fair",
                     bench_ms(lambda: fn_w4c(Xw, Wqp, Sgw)), (yw[:128, :128] - ref_w4).abs().max().item())

    W16_w4 = ((Wqu.to(torch.float16) - 8.0) * Sgw.repeat_interleave(Gw, dim=0)).contiguous()
    yw = Xw @ W16_w4
    record_entry(entries, "marlin_w4_g128", "256x4096x4096", flops_w4,
                 "cuBLAS FP16 (Oracle Pre-Dequant)", "oracle",
                 bench_ms(lambda: Xw @ W16_w4), (yw[:128, :128] - ref_w4).abs().max().item(),
                 "4x weight bytes, 0 dequant")
    del Xw, Wqu, Wqp, Sgw, W16_w4, ref_w4
    torch.cuda.empty_cache()

    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
        "entries": entries,
    }


# ===========================================================================
# Suite 2: FlashAttention-3 3.0.0 & FlashInfer 0.6.13 (torch env)
# ===========================================================================

def run_fa3_flashinfer_suite() -> dict[str, Any]:
    check_gpu_clean()
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []
    import flash_attn_interface as fa3
    import flashinfer

    print("=" * 120)
    print(f"SUITE 2: FlashAttention-3 3.0.0 & FlashInfer {flashinfer.__version__} | torch {torch.__version__}")
    print("=" * 120, flush=True)

    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    flops_fa = 4.0 * Ba * Ha * Sa * Da

    # -----------------------------------------------------------------------
    # 1. FP16 FlashAttention-3 (16x4096x4096x128)
    # -----------------------------------------------------------------------
    Q16 = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
    K16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    V16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    ref_fa16 = (torch.softmax((Q16[0, :256].float() @ K16[0].float().T) / math.sqrt(Da), dim=-1) @ V16[0].float()).half()

    # FA3 FP16: sweep (B=1, S=4096, H=16, D=128) vs (B=16, S=4096, H=1, D=128)
    best_fa3 = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,H=16", (Q16.transpose(0, 1).unsqueeze(0).contiguous(),
                      K16.transpose(0, 1).unsqueeze(0).contiguous(),
                      V16.transpose(0, 1).unsqueeze(0).contiguous(), lambda o: o[0, :256, 0])),
        ("B=16,H=1", (Q16.unsqueeze(2).contiguous(),
                      K16.unsqueeze(2).contiguous(),
                      V16.unsqueeze(2).contiguous(), lambda o: o[0, :256, 0])),
    ]:
        fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=False)
        o = fn()
        err = (sl(o) - ref_fa16).abs().max().item()
        ms = bench_ms(fn)
        if ms < best_fa3[0]:
            best_fa3 = (ms, tag, err)
    record_entry(entries, "fp16_fa3", "16x4096x4096x128", flops_fa,
                 "FlashAttention-3 3.0 (CUDA/CuTe FP16)", "e2e_fair",
                 best_fa3[0], best_fa3[2], f"best_shape={best_fa3[1]}")

    # FlashInfer FA3 & FA2 FP16
    q_fi = Q16.transpose(0, 1).contiguous()
    k_fi = K16.transpose(0, 1).contiguous()
    v_fi = V16.transpose(0, 1).contiguous()
    for bk in ("fa3", "fa2"):
        try:
            fn = lambda bk=bk: flashinfer.single_prefill_with_kv_cache(q_fi, k_fi, v_fi, causal=False, backend=bk)
            o = fn()
            err = (o[:256, 0] - ref_fa16).abs().max().item()
            record_entry(entries, "fp16_fa3", "16x4096x4096x128", flops_fa,
                         f"FlashInfer 0.6.13 ({bk.upper()} FP16)", "e2e_fair",
                         bench_ms(fn), err)
        except Exception as e:
            record_entry(entries, "fp16_fa3", "16x4096x4096x128", flops_fa,
                         f"FlashInfer 0.6.13 ({bk.upper()} FP16)", "e2e_fair", None, None, str(e)[:80])

    # 1b. FP16 Causal FlashAttention-3 (16x4096x4096x128)
    flops_fac = 0.5 * flops_fa
    q_idx = torch.arange(256, device="cuda")[:, None]
    k_idx = torch.arange(Sa, device="cuda")[None, :]
    sc_c = ((Q16[0, :256].float() @ K16[0].float().T) / math.sqrt(Da)).masked_fill(q_idx < k_idx, float("-inf"))
    ref_fac = (torch.softmax(sc_c, dim=-1) @ V16[0].float()).half()

    best_fa3_c = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,H=16", (Q16.transpose(0, 1).unsqueeze(0).contiguous(),
                      K16.transpose(0, 1).unsqueeze(0).contiguous(),
                      V16.transpose(0, 1).unsqueeze(0).contiguous(), lambda o: o[0, :256, 0])),
        ("B=16,H=1", (Q16.unsqueeze(2).contiguous(),
                      K16.unsqueeze(2).contiguous(),
                      V16.unsqueeze(2).contiguous(), lambda o: o[0, :256, 0])),
    ]:
        fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=True)
        o = fn()
        err = (sl(o) - ref_fac).abs().max().item()
        ms = bench_ms(fn)
        if ms < best_fa3_c[0]:
            best_fa3_c = (ms, tag, err)
    record_entry(entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                 "FlashAttention-3 3.0 Causal (CUDA/CuTe)", "e2e_fair",
                 best_fa3_c[0], best_fa3_c[2], f"best_shape={best_fa3_c[1]}")

    for bk in ("fa3", "fa2"):
        try:
            fn = lambda bk=bk: flashinfer.single_prefill_with_kv_cache(q_fi, k_fi, v_fi, causal=True, backend=bk)
            o = fn()
            err = (o[:256, 0] - ref_fac).abs().max().item()
            record_entry(entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                         f"FlashInfer 0.6.13 ({bk.upper()} Causal)", "e2e_fair",
                         bench_ms(fn), err)
        except Exception as e:
            record_entry(entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                         f"FlashInfer 0.6.13 ({bk.upper()} Causal)", "e2e_fair", None, None, str(e)[:80])

    del Q16, K16, V16, q_fi, k_fi, v_fi, ref_fa16, ref_fac, sc_c
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 2. FP8 FlashAttention V:(S,D) (16x4096x4096x128)
    # -----------------------------------------------------------------------
    Q8 = (torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    K8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    V8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    ref_fa8 = (torch.softmax((Q8[0, :256].float() @ K8[0].float().T) / math.sqrt(Da), dim=-1) @ V8[0].float()).half()

    best_fa3_8 = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,H=16", (Q8.transpose(0, 1).unsqueeze(0).contiguous(),
                      K8.transpose(0, 1).unsqueeze(0).contiguous(),
                      V8.transpose(0, 1).unsqueeze(0).contiguous(), lambda o: o[0, :256, 0].half())),
        ("B=16,H=1", (Q8.unsqueeze(2).contiguous(),
                      K8.unsqueeze(2).contiguous(),
                      V8.unsqueeze(2).contiguous(), lambda o: o[0, :256, 0].half())),
    ]:
        fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=False)
        o = fn()
        err = (sl(o) - ref_fa8).abs().max().item()
        ms = bench_ms(fn)
        if ms < best_fa3_8[0]:
            best_fa3_8 = (ms, tag, err)
    record_entry(entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
                 "FlashAttention-3 3.0 (CUDA/CuTe FP8)", "e2e_fair",
                 best_fa3_8[0], best_fa3_8[2], f"best_shape={best_fa3_8[1]}")

    q8_fi = Q8.transpose(0, 1).contiguous()
    k8_fi = K8.transpose(0, 1).contiguous()
    v8_fi = V8.transpose(0, 1).contiguous()
    try:
        fn = lambda: flashinfer.single_prefill_with_kv_cache(q8_fi, k8_fi, v8_fi, o_dtype=torch.bfloat16, causal=False, backend="fa3")
        o = fn()
        err = (o[:256, 0].half() - ref_fa8).abs().max().item()
        record_entry(entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
                     "FlashInfer 0.6.13 (FA3 FP8)", "e2e_fair",
                     bench_ms(fn), err)
    except Exception as e:
        record_entry(entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
                     "FlashInfer 0.6.13 (FA3 FP8)", "e2e_fair", None, None, str(e)[:80])
    del Q8, K8, V8, q8_fi, k8_fi, v8_fi, ref_fa8
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3a. DeepSeek-V3 FP8 MLA — Shape A (16x4096x4096 D128+64)
    # -----------------------------------------------------------------------
    B_mp, H_mp, S_mp, D_mp, Dpe_mp = 16, 4096, 4096, 128, 64
    flops_mp = 2.0 * B_mp * H_mp * S_mp * (2 * D_mp + Dpe_mp)
    Qmp = (torch.randn(B_mp, H_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpmp = (torch.randn(B_mp, H_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kmp = (torch.randn(B_mp, S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpmp = (torch.randn(B_mp, S_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Vmp = (torch.randn(B_mp, S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    ref_mp = (torch.softmax((Qmp[0, :256].float() @ Kmp[0].float().T + Qpmp[0, :256].float() @ Kpmp[0].float().T) / math.sqrt(D_mp + Dpe_mp), dim=-1) @ Vmp[0].float()).half()

    # E2E Fair (includes cat([Q,Qpe]) & cat([K,Kpe]))
    def _fa3_mla192_e2e():
        qc = torch.cat([Qmp, Qpmp], dim=-1).unsqueeze(2)
        kc = torch.cat([Kmp, Kpmp], dim=-1).unsqueeze(2)
        return fa3.flash_attn_func(qc, kc, Vmp.unsqueeze(2), causal=False)
    o = _fa3_mla192_e2e()
    record_entry(entries, "deepseek_mla_192", "16x4096x4096 D128+64", flops_mp,
                 "FlashAttention-3 3.0 FP8 (E2E Cat+FA3)", "e2e_fair",
                 bench_ms(_fa3_mla192_e2e), (o[0, :256, 0].half() - ref_mp).abs().max().item())

    # Oracle Pre-Concatenated (sweep B=1,H=16 vs B=16,H=1)
    Qcat = torch.cat([Qmp, Qpmp], dim=-1)
    Kcat = torch.cat([Kmp, Kpmp], dim=-1)
    best_mla = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,H=16", (Qcat.transpose(0, 1).unsqueeze(0).contiguous(),
                      Kcat.transpose(0, 1).unsqueeze(0).contiguous(),
                      Vmp.transpose(0, 1).unsqueeze(0).contiguous(), lambda o: o[0, :256, 0].half())),
        ("B=16,H=1", (Qcat.unsqueeze(2).contiguous(),
                      Kcat.unsqueeze(2).contiguous(),
                      Vmp.unsqueeze(2).contiguous(), lambda o: o[0, :256, 0].half())),
    ]:
        fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=False)
        o = fn()
        err = (sl(o) - ref_mp).abs().max().item()
        ms = bench_ms(fn)
        if ms < best_mla[0]:
            best_mla = (ms, tag, err)
    record_entry(entries, "deepseek_mla_192", "16x4096x4096 D128+64", flops_mp,
                 "FlashAttention-3 3.0 FP8 (Oracle Pre-Cat)", "oracle",
                 best_mla[0], best_mla[2], f"best_shape={best_mla[1]}")
    del Qmp, Qpmp, Kmp, Kpmp, Vmp, Qcat, Kcat, ref_mp
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3b. DeepSeek-V3 FP8 MLA — Shape B (8x1024x4096 D512+64)
    # -----------------------------------------------------------------------
    Bm, Hm, Sm, Dm, Dpe = 8, 1024, 4096, 512, 64
    flops_mla = 2.0 * Bm * Hm * Sm * (2 * Dm + Dpe)
    record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                 "FlashAttention-3 3.0 (CUDA/CuTe)", "e2e_fair",
                 None, None, "head_dim 576 > 256 limit")

    # FlashInfer BatchMLAPagedAttentionWrapper (absorbed cKV, shared K=V latent)
    # Note: FA3 SM90 BatchMLA only supports FP16/BF16 (FP8 fails ninja build on SM90).
    # We measure BOTH E2E (FP8->FP16 cast + FlashInfer BatchMLA) and Oracle (pre-cast FP16 shared cKV).
    try:
        Q_per_b, H_mla, page_sz = 8, 128, 64  # 8 * 128 = 1024 queries per batch
        n_pages_per_b = Sm // page_sz
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        w = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws, backend="fa3")
        qo_indptr = torch.arange(0, Bm + 1, dtype=torch.int32, device="cuda") * Q_per_b
        kv_indptr = torch.arange(0, Bm + 1, dtype=torch.int32, device="cuda") * n_pages_per_b
        kv_indices = torch.arange(0, Bm * n_pages_per_b, dtype=torch.int32, device="cuda")
        kv_len_arr = torch.full((Bm,), Sm, dtype=torch.int32, device="cuda")
        w.plan(
            qo_indptr, kv_indptr, kv_indices, kv_len_arr,
            num_heads=H_mla, head_dim_ckv=Dm, head_dim_kpe=Dpe, page_size=page_sz,
            causal=False, sm_scale=1.0 / math.sqrt(Dm + Dpe),
            q_data_type=torch.float16, kv_data_type=torch.float16,
        )
        qn8 = (torch.randn(Bm * Q_per_b, H_mla, Dm, dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        qp8 = (torch.randn(Bm * Q_per_b, H_mla, Dpe, dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        ckv8 = (torch.randn(Bm * n_pages_per_b, page_sz, Dm, dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        kpe8 = (torch.randn(Bm * n_pages_per_b, page_sz, Dpe, dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        ckv0 = ckv8[:n_pages_per_b].reshape(Sm, Dm).float()
        kpe0 = kpe8[:n_pages_per_b].reshape(Sm, Dpe).float()
        ref0 = (torch.softmax((qn8[0].float() @ ckv0.T + qp8[0].float() @ kpe0.T) / math.sqrt(Dm + Dpe), dim=-1) @ ckv0).half()

        def _fi_mla_cast():
            return w.run(qn8.to(torch.float16), qp8.to(torch.float16), ckv8.to(torch.float16), kpe8.to(torch.float16))
        out_c = _fi_mla_cast()
        err_c = (out_c[0].half() - ref0).abs().max().item()
        record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                     "FlashInfer 0.6.13 BatchMLA FA3 (FP8->FP16)", "e2e_fair",
                     bench_ms(_fi_mla_cast), err_c, "absorbed shared cKV + cast")

        qn16, qp16, ckv16, kpe16 = qn8.to(torch.float16), qp8.to(torch.float16), ckv8.to(torch.float16), kpe8.to(torch.float16)
        out_p = w.run(qn16, qp16, ckv16, kpe16)
        err_p = (out_p[0].half() - ref0).abs().max().item()
        record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                     "FlashInfer 0.6.13 BatchMLA FA3 (Oracle FP16)", "oracle",
                     bench_ms(lambda: w.run(qn16, qp16, ckv16, kpe16)), err_p, "pre-cast FP16 shared cKV")
        del qn8, qp8, ckv8, kpe8, qn16, qp16, ckv16, kpe16, ws
        torch.cuda.empty_cache()
    except Exception as e:
        record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                     "FlashInfer 0.6.13 BatchMLA FA3", "e2e_fair",
                     None, None, str(e).splitlines()[0][:90])

    record_entry(entries, "deepseek_mla_512", "8x1024x4096 D512+64", flops_mla,
                 "FlashInfer 0.6.13 BatchMLA FA3 (FP8)", "e2e_fair",
                 None, None, "SM90 FA3 BatchMLA lacks FP8 template")

    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "flashinfer_version": flashinfer.__version__,
        "entries": entries,
    }


# ===========================================================================
# Merge & Side-by-Side Comparison Report
# ===========================================================================

def merge_and_report(unified_path: str, s1_path: str, s2_path: str, out_path: str) -> None:
    u = json.load(open(unified_path, encoding="utf-8"))
    s1 = json.load(open(s1_path, encoding="utf-8")) if os.path.exists(s1_path) else {"entries": []}
    s2 = json.load(open(s2_path, encoding="utf-8")) if os.path.exists(s2_path) else {"entries": []}

    all_libs = s1.get("entries", []) + s2.get("entries", [])
    by_wid: dict[str, list[dict[str, Any]]] = {}
    for e in all_libs:
        by_wid.setdefault(e["id"], []).append(e)

    # Map LayPipe unified rows to canonical workload ids
    rows_summary: list[dict[str, Any]] = []
    # Group LayPipe rows by canonical key (handling differing shapes for deepseek_mla & two_gemm)
    canonical_order = [
        ("marlin", "Marlin W8A16 GEMM", "2048x4096x4096", [("TileLang", "marlin"), ("Triton", "marlin")]),
        ("llama3_70b_ffn", "Llama-3 70B FFN W8A16", "512x14336x8192", [("TileLang", "llama3_70b_ffn"), ("Triton", "llama3_70b_ffn")]),
        ("w8a16_swiglu", "W8A16 SwiGLU MLP", "2048x4096x4096", [("TileLang", "w8a16_swiglu"), ("Triton", "w8a16_swiglu")]),
        ("gated_gemm", "Gated GEMM FP16", "2048x4096x4096", [("TileLang", "gated_gemm"), ("Triton", "gated_gemm")]),
        ("fp8_vtrans", "FP8 VTrans GEMM (R=1)", "2048x4096x4096", [("TileLang", "fp8_vtrans"), ("Triton", "fp8_vtrans")]),
        ("fp8_dual_out", "FP8 Dual-Out GEMM (R=1)", "2048x4096x4096", [("TileLang", "fp8_dual_out"), ("Triton", "fp8_dual_out")]),
        ("fp8_fa_v_sd", "FP8 FA V:(S,D) (R=1)", "16x4096x4096x128", [("TileLang", "fp8_fa_v_sd"), ("Triton", "fp8_fa_v_sd")]),
        ("deepseek_mla_192", "DeepSeek-V3 FP8 MLA", "16x4096x4096 D128+64", [("Triton", "deepseek_mla")]),
        ("deepseek_mla_512", "DeepSeek-V3 FP8 MLA", "8x1024x4096 D512+64", [("TileLang", "deepseek_mla")]),
        ("two_gemm_tl", "Two-GEMM Chained (R=1)", "512x16x128x128x64", [("TileLang", "two_gemm")]),
        ("two_gemm_tr", "Two-GEMM Chained (R=1)", "256x32x64x128x64", [("Triton", "two_gemm")]),
        ("fp16_fa3", "FP16 FlashAttention-3", "16x4096x4096x128", [("Triton", "fp16_fa3")]),
        ("fp16_fa3_causal", "FP16 Causal FA3", "16x4096x4096x128", [("TileLang", "fp16_fa3_causal"), ("Triton", "fp16_fa3_causal")]),
        ("marlin_w4_g128", "Marlin W4A16 g=128", "256x4096x4096", [("TileLang", "marlin_w4_g128"), ("Triton", "marlin_w4_g128")]),
    ]
    u_map = {(r["backend"], r["id"]): r for r in u["workloads"]}

    print("\n" + "=" * 155)
    print("H100 PCIe: LAYPIPE vs. HAND-WRITTEN SOTA LIBRARIES (cuBLAS / cuBLASLt / cuDNN 9.10 / FlashAttention-3 / FlashInfer / torch.compile)")
    print("=" * 155)
    print(f"{'Workload':<24} | {'Shape':<20} | {'LayPipe Best':>18} | {'Best E2E Lib (Fair)':>42} | {'vs E2E':>7} | {'Oracle Ceiling Lib':>36}")
    print("-" * 155)

    e2e_ratios: list[float] = []
    for cid, title, shape, lp_keys in canonical_order:
        lp_cands = [(bk, u_map[(bk, wid)]) for bk, wid in lp_keys if (bk, wid) in u_map]
        best_bk, best_lp = min(lp_cands, key=lambda x: x[1]["joint_ms"])
        lp_ms = best_lp["joint_ms"]
        lp_tf = best_lp["joint_tf"]

        libs = by_wid.get(cid, [])
        e2e_valid = [e for e in libs if e["category"] == "e2e_fair" and e["ms"] is not None]
        ora_valid = [e for e in libs if e["category"] == "oracle" and e["ms"] is not None]
        best_e2e = min(e2e_valid, key=lambda e: e["ms"]) if e2e_valid else None
        best_ora = min(ora_valid, key=lambda e: e["ms"]) if ora_valid else None

        e2e_str = f"{best_e2e['ms']:.4f}ms ({best_e2e['library'][:26]})" if best_e2e else "N/A"
        ora_str = f"{best_ora['ms']:.4f}ms ({best_ora['library'][:20]})" if best_ora else "—"
        sp_e2e = (best_e2e["ms"] / lp_ms) if best_e2e else None
        if sp_e2e is not None and cid != "two_gemm_tr":
            e2e_ratios.append(sp_e2e)
        sp_s = f"{sp_e2e:5.2f}x" if sp_e2e is not None else "N/A"
        tag_note = " *" if cid == "two_gemm_tr" else ""
        print(f"{title + tag_note:<24} | {shape:<20} | {lp_ms:6.4f}ms ({best_bk[:2]} {lp_tf:5.1f}T) | {e2e_str:>42} | {sp_s:>7} | {ora_str:>36}")

        rows_summary.append({
            "id": cid,
            "name": title,
            "shape": shape,
            "laypipe_best_backend": best_bk,
            "laypipe_best_ms": lp_ms,
            "laypipe_best_tf": lp_tf,
            "laypipe_all": {bk: {"joint_ms": r["joint_ms"], "joint_tf": r["joint_tf"], "native_ms": r["native_ms"]} for bk, r in lp_cands},
            "handwritten_libs": libs,
            "best_e2e_lib": best_e2e,
            "best_oracle_lib": best_ora,
            "speedup_vs_best_e2e_lib": round(sp_e2e, 4) if sp_e2e is not None else None,
        })

    if e2e_ratios:
        gm = math.exp(sum(math.log(x) for x in e2e_ratios) / len(e2e_ratios))
        print("-" * 155)
        print(f"GEOMEAN LayPipe Best vs. Strongest Fair E2E Hand-Written Library (n={len(e2e_ratios)}): {gm:.2f}x")
    print("=" * 155)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "gpu": u.get("gpu", "NVIDIA H100 PCIe"),
                "cublas_cudnn_env": {k: v for k, v in s1.items() if k != "entries"},
                "fa3_flashinfer_env": {k: v for k, v in s2.items() if k != "entries"},
                "workloads": rows_summary,
            },
            fp,
            indent=2,
        )
    print(f"Saved merged hand-written comparison JSON -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["cublas_cudnn", "fa3_flashinfer", "merge"], required=True)
    p.add_argument("--unified-json", default="results/H100/h100_unified_eval.json")
    p.add_argument("--s1-json", default="results/H100/_tmp_hw_cublas_cudnn.json")
    p.add_argument("--s2-json", default="results/H100/_tmp_hw_fa3_flashinfer.json")
    p.add_argument("--out-json", default="results/H100/h100_handwritten_libs.json")
    args = p.parse_args()

    if args.suite == "cublas_cudnn":
        res = run_cublas_cudnn_suite()
        os.makedirs(os.path.dirname(args.s1_json) or ".", exist_ok=True)
        with open(args.s1_json, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
        print(f"Saved Suite 1 -> {args.s1_json}", flush=True)
    elif args.suite == "fa3_flashinfer":
        res = run_fa3_flashinfer_suite()
        os.makedirs(os.path.dirname(args.s2_json) or ".", exist_ok=True)
        with open(args.s2_json, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
        print(f"Saved Suite 2 -> {args.s2_json}", flush=True)
    elif args.suite == "merge":
        merge_and_report(args.unified_json, args.s1_json, args.s2_json, args.out_json)


if __name__ == "__main__":
    main()
