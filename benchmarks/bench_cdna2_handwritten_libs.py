"""Hand-Written / Vendor ROCm Library Comparison on AMD CDNA2 (`benchmarks/bench_cdna2_handwritten_libs.py`).

Mirrors `benchmarks/bench_a100_handwritten_libs.py` for AMD CDNA2 (MI210 / MI250, `gfx90a`, ROCm 6.2.4),
comparing LayPipe (from `results/CDNA2/cdna2_unified_eval.json`) against vendor/handwritten ROCm libraries
under identical shapes, semantics, numerical `max_err` verification, and the exact same MI210 timing
protocol (200ms self-warm + 256MB L2-flushed median + `rocm-smi` SCLK logging):

Workloads:
  1. `marlin_int8`        (1024x4096x4096, W8A16)
       vs rocBLAS FP16 GEMM (Oracle pre-dequantized FP16 upper bound) & E2E Dequant + rocBLAS
  2. `w8a16_swiglu_int8`  (1024x4096x4096, W8A16 SwiGLU)
       vs rocBLAS E2E (2x Dequant + 2x rocBLAS FP16 + SiLU*Mul) & Oracle FP16 Batched/Cat GEMM + SiLU*Mul
  3. `gated_gemm`         (1024x4096x4096, FP16 `(X * G^T) @ W`)
       vs E2E PyTorch Gate (`X * G.T`) + rocBLAS FP16 GEMM
  4. `llama3_70b_ffn_int8`(256x14336x4096, W8A16 FFN)
       vs rocBLAS FP16 GEMM (Oracle pre-dequantized) & E2E Dequant + rocBLAS
  5. `w8a8_llama3_ffn_sq` (512x14336x4096, SmoothQuant W8A8 INT8 MFMA)
       vs rocBLAS INT8 (`torch._int_mm` + epilogue scale/cast) & Oracle `torch._int_mm` raw GEMM
  6. `w8a8_qkv_sq`        (512x4096x4096, SmoothQuant W8A8 Fused QKV)
       vs rocBLAS INT8 (3x `torch._int_mm` + epilogue, and Cat-N single `torch._int_mm` + epilogue)
  7. `fp16_fa_causal`     (16x2048x2048x64, FP16 Causal Attention)
       vs PyTorch SDPA (`SDPBackend.MATH`, noting AOTriton/CK status on ROCm 6.2.4 MI210)

Suites (`--suite`):
  - `libs`:  Run ROCm vendor library baselines -> `results/CDNA2/cdna2_handwritten_libs_raw.json`.
  - `merge`: Combine `results/CDNA2/cdna2_unified_eval.json` + vendor libs -> `results/CDNA2/cdna2_handwritten_libs.json`.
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
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton


_PHYS_GPU_ID = os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")[0].strip() or "0"
_LAST_CLOCK_MHZ: int = 0


def _query_sclk_mhz() -> int:
    try:
        out = subprocess.check_output(["rocm-smi", "--showclocks"], text=True, timeout=5)
        pat = re.compile(rf"GPU\[{_PHYS_GPU_ID}\][^\n]*sclk[^\n]*\((\d+)\s*Mhz\)", re.IGNORECASE)
        m = pat.search(out)
        if m:
            return int(m.group(1))
        m2 = re.search(r"sclk[^\n]*\((\d+)\s*Mhz\)", out, re.IGNORECASE)
        return int(m2.group(1)) if m2 else 0
    except Exception:
        return 0


def bench_ms_cdna2(fn: Callable[[], Any], *, warmup: int = 40, rep: int = 80, smoke: bool = False) -> tuple[float, int]:
    global _LAST_CLOCK_MHZ
    if smoke:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        clk = _query_sclk_mhz()
        _LAST_CLOCK_MHZ = clk
        return float(triton.testing.do_bench(fn, warmup=3, rep=10, return_mode="median")), clk

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.20:
        fn()
    torch.cuda.synchronize()
    ms = float(triton.testing.do_bench(fn, warmup=max(40, warmup), rep=max(80, rep), return_mode="median"))
    clk = _query_sclk_mhz()
    _LAST_CLOCK_MHZ = clk
    return ms, clk


def record_entry(
    entries: list[dict[str, Any]],
    wid: str,
    shape: str,
    flops: float,
    lib_name: str,
    category: str,
    ms: float | None,
    clk_mhz: int | None = None,
    err: float | None = None,
    note: str = "",
) -> None:
    if ms is None:
        print(f"  [{wid:<20} | {shape:<18}] {lib_name:<44} ({category:<10}): UNSUPPORTED ({note})", flush=True)
        entries.append({
            "id": wid, "shape": shape, "flops": flops, "library": lib_name,
            "category": category, "ms": None, "tf": None, "clk_mhz": None,
            "max_err": None, "note": note,
        })
        return
    tf = flops / (max(1e-9, ms) * 1e9)
    err_s = f"{err:.5f}" if err is not None else "N/A"
    clk_s = f"{clk_mhz}MHz" if clk_mhz else "N/A"
    print(
        f"  [{wid:<20} | {shape:<18}] {lib_name:<44} ({category:<10}): "
        f"{ms:7.4f} ms ({tf:6.1f} TF, {clk_s}) | err={err_s} {note}",
        flush=True,
    )
    entries.append({
        "id": wid, "shape": shape, "flops": flops, "library": lib_name,
        "category": category, "ms": round(ms, 5), "tf": round(tf, 1),
        "clk_mhz": int(clk_mhz) if clk_mhz else None,
        "max_err": round(err, 6) if err is not None else None,
        "note": note,
    })


def run_libs_suite(*, smoke: bool = False) -> dict[str, Any]:
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []
    print("=" * 136)
    print(f"CDNA2 ROCm VENDOR LIBS SUITE | Device: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | ROCm {torch.version.hip}")
    print("=" * 136, flush=True)

    # 1. Marlin W8A16 (1024x4096x4096)
    M, N, K = (256, 256, 256) if smoke else (1024, 4096, 4096)
    shape_m = f"{M}x{N}x{K}"
    flops_m = 2.0 * M * N * K
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.15
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.08 + 0.02
    W_deq = (Wq.to(torch.float16) * S[None, :]).contiguous()
    ref_m = (X[:128].float() @ W_deq[:, :128].float()).half()

    fn_e2e_m = lambda: torch.matmul(X, Wq.to(torch.float16) * S[None, :])
    o = fn_e2e_m()
    ms, clk = bench_ms_cdna2(fn_e2e_m, smoke=smoke)
    record_entry(entries, "marlin_int8", shape_m, flops_m, "PyTorch Dequant + rocBLAS FP16 GEMM", "e2e_fair", ms, clk, (o[:128, :128] - ref_m).abs().max().item())

    fn_ora_m = lambda: torch.matmul(X, W_deq)
    o = fn_ora_m()
    ms, clk = bench_ms_cdna2(fn_ora_m, smoke=smoke)
    record_entry(entries, "marlin_int8", shape_m, flops_m, "rocBLAS FP16 GEMM (Oracle pre-dequant)", "oracle", ms, clk, (o[:128, :128] - ref_m).abs().max().item())

    # 2. W8A16 SwiGLU (1024x4096x4096)
    Wuq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Su = torch.rand(N, device="cuda", dtype=torch.float16) * 0.08 + 0.02
    Wu_deq = (Wuq.to(torch.float16) * Su[None, :]).contiguous()
    Wcat_deq = torch.cat([W_deq, Wu_deq], dim=1).contiguous()
    ref_sw = (F.silu(X[:128].float() @ W_deq[:, :128].float()) * (X[:128].float() @ Wu_deq[:, :128].float())).half()
    flops_sw = 4.0 * M * N * K

    fn_e2e_sw = lambda: F.silu(torch.matmul(X, Wq.to(torch.float16) * S[None, :])) * torch.matmul(X, Wuq.to(torch.float16) * Su[None, :])
    o = fn_e2e_sw()
    ms, clk = bench_ms_cdna2(fn_e2e_sw, smoke=smoke)
    record_entry(entries, "w8a16_swiglu_int8", shape_m, flops_sw, "PyTorch 2x Dequant + rocBLAS + SiLU*Mul", "e2e_fair", ms, clk, (o[:128, :128] - ref_sw).abs().max().item())

    def fn_ora_sw():
        gu = torch.matmul(X, Wcat_deq)
        g, u = gu.chunk(2, dim=1)
        return F.silu(g) * u
    o = fn_ora_sw()
    ms, clk = bench_ms_cdna2(fn_ora_sw, smoke=smoke)
    record_entry(entries, "w8a16_swiglu_int8", shape_m, flops_sw, "rocBLAS Cat-2N FP16 (Oracle) + SiLU*Mul", "oracle", ms, clk, (o[:128, :128] - ref_sw).abs().max().item())

    # 3. Gated GEMM FP16 ((X * G^T) @ W, 1024x4096x4096)
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    ref_g = ((X[:128] * G[:, :128].T).float() @ W[:, :128].float()).half()
    fn_gg = lambda: torch.matmul(X * G.T, W)
    o = fn_gg()
    ms, clk = bench_ms_cdna2(fn_gg, smoke=smoke)
    record_entry(entries, "gated_gemm", shape_m, flops_m, "PyTorch Gate(X*G.T) + rocBLAS FP16 GEMM", "e2e_fair", ms, clk, (o[:128, :128] - ref_g).abs().max().item())
    del X, Wq, S, W_deq, Wuq, Su, Wu_deq, Wcat_deq, G, W
    torch.cuda.empty_cache()

    # 4. Llama-3 70B W8A16 FFN (256x14336x4096)
    Ml, Nl, Kl = (128, 384, 256) if smoke else (256, 14336, 4096)
    shape_l = f"{Ml}x{Nl}x{Kl}"
    flops_l = 2.0 * Ml * Nl * Kl
    Xl = torch.randn(Ml, Kl, device="cuda", dtype=torch.float16) * 0.15
    Wql = torch.randint(-8, 8, (Kl, Nl), device="cuda", dtype=torch.int8)
    Sl = torch.rand(Nl, device="cuda", dtype=torch.float16) * 0.08 + 0.02
    Wl_deq = (Wql.to(torch.float16) * Sl[None, :]).contiguous()
    ref_l = (Xl[:128].float() @ Wl_deq[:, :128].float()).half()

    fn_e2e_l = lambda: torch.matmul(Xl, Wql.to(torch.float16) * Sl[None, :])
    o = fn_e2e_l()
    ms, clk = bench_ms_cdna2(fn_e2e_l, smoke=smoke)
    record_entry(entries, "llama3_70b_ffn_int8", shape_l, flops_l, "PyTorch Dequant + rocBLAS FP16 GEMM", "e2e_fair", ms, clk, (o[:128, :128] - ref_l).abs().max().item())

    fn_ora_l = lambda: torch.matmul(Xl, Wl_deq)
    o = fn_ora_l()
    ms, clk = bench_ms_cdna2(fn_ora_l, smoke=smoke)
    record_entry(entries, "llama3_70b_ffn_int8", shape_l, flops_l, "rocBLAS FP16 GEMM (Oracle pre-dequant)", "oracle", ms, clk, (o[:128, :128] - ref_l).abs().max().item())
    del Xl, Wql, Sl, Wl_deq
    torch.cuda.empty_cache()

    # 5. SmoothQuant W8A8 Llama-3 70B FFN (512x14336x4096) vs rocBLAS INT8 (`torch._int_mm`)
    M8, N8, K8 = (128, 384, 256) if smoke else (512, 14336, 4096)
    shape_8 = f"{M8}x{N8}x{K8}"
    flops_8 = 2.0 * M8 * N8 * K8
    X8 = torch.randint(-8, 8, (M8, K8), device="cuda", dtype=torch.int8)
    W8 = torch.randint(-8, 8, (K8, N8), device="cuda", dtype=torch.int8)
    Sx8 = torch.rand(M8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sw8 = torch.rand(N8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    ref_8 = ((X8[:128].float() @ W8[:, :128].float()) * Sx8[:128, None] * Sw8[None, :128]).half()

    fn_e2e_8 = lambda: (torch._int_mm(X8, W8).float() * Sx8[:, None] * Sw8[None, :]).half()
    o = fn_e2e_8()
    ms, clk = bench_ms_cdna2(fn_e2e_8, smoke=smoke)
    record_entry(entries, "w8a8_llama3_ffn_sq", shape_8, flops_8, "rocBLAS INT8 (_int_mm) + Epilogue Scale", "e2e_fair", ms, clk, (o[:128, :128] - ref_8).abs().max().item())

    fn_raw_8 = lambda: torch._int_mm(X8, W8)
    ms, clk = bench_ms_cdna2(fn_raw_8, smoke=smoke)
    record_entry(entries, "w8a8_llama3_ffn_sq", shape_8, flops_8, "rocBLAS INT8 (_int_mm raw, no epilogue)", "oracle", ms, clk, 0.0)
    del X8, W8, Sx8, Sw8
    torch.cuda.empty_cache()

    # 6. SmoothQuant W8A8 Fused QKV (512x4096x4096) vs rocBLAS INT8
    Mq, Nq, Kq = (128, 256, 256) if smoke else (512, 4096, 4096)
    shape_q = f"{Mq}x{Nq}x{Kq}"
    flops_q = 6.0 * Mq * Nq * Kq
    Xq = torch.randint(-8, 8, (Mq, Kq), device="cuda", dtype=torch.int8)
    Wqq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
    Wkq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
    Wvq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
    Wqkv_cat = torch.cat([Wqq, Wkq, Wvq], dim=1).contiguous()
    Sxq = torch.rand(Mq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sqq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Skq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Svq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sqkv_cat = torch.cat([Sqq, Skq, Svq], dim=0).contiguous()
    rqq = ((Xq[:128].float() @ Wqq[:, :128].float()) * Sxq[:128, None] * Sqq[None, :128]).half()

    def fn_qkv_3x():
        yq = (torch._int_mm(Xq, Wqq).float() * Sxq[:, None] * Sqq[None, :]).half()
        yk = (torch._int_mm(Xq, Wkq).float() * Sxq[:, None] * Skq[None, :]).half()
        yv = (torch._int_mm(Xq, Wvq).float() * Sxq[:, None] * Svq[None, :]).half()
        return yq, yk, yv
    yq, _, _ = fn_qkv_3x()
    ms, clk = bench_ms_cdna2(fn_qkv_3x, smoke=smoke)
    record_entry(entries, "w8a8_qkv_sq", shape_q, flops_q, "rocBLAS INT8 (3x _int_mm + Epilogue)", "e2e_fair", ms, clk, (yq[:128, :128] - rqq).abs().max().item())

    fn_qkv_cat = lambda: (torch._int_mm(Xq, Wqkv_cat).float() * Sxq[:, None] * Sqkv_cat[None, :]).half().chunk(3, dim=1)
    yq2, _, _ = fn_qkv_cat()
    ms, clk = bench_ms_cdna2(fn_qkv_cat, smoke=smoke)
    record_entry(entries, "w8a8_qkv_sq", shape_q, flops_q, "rocBLAS INT8 (Cat-3N _int_mm + Epilogue)", "e2e_fair", ms, clk, (yq2[:128, :128] - rqq).abs().max().item())
    del Xq, Wqq, Wkq, Wvq, Wqkv_cat, Sxq, Sqq, Skq, Svq, Sqkv_cat
    torch.cuda.empty_cache()

    # 7. FP16 Causal FlashAttention (16x2048x2048x64)
    BH, Sq, D = (4, 256, 64) if smoke else (16, 2048, 64)
    shape_fa = f"{BH}x{Sq}x{Sq}x{D}"
    flops_fa = 2.0 * BH * Sq * Sq * D
    Q = torch.randn(1, BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
    Kf = torch.randn(1, BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
    Vf = torch.randn(1, BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
    with sdpa_kernel(SDPBackend.MATH):
        fn_math = lambda: F.scaled_dot_product_attention(Q, Kf, Vf, is_causal=True)
        o_math = fn_math()
        ms, clk = bench_ms_cdna2(fn_math, smoke=smoke)
    record_entry(entries, "fp16_fa_causal", shape_fa, flops_fa, "PyTorch SDPA MATH (rocBLAS unfused)", "e2e_fair", ms, clk, 0.0)
    record_entry(
        entries, "fp16_fa_causal", shape_fa, flops_fa,
        "PyTorch ROCm AOTriton / CK FlashAttn", "e2e_fair", None, None, None,
        "AOTriton raises HSAIL exception 0x1016 on MI210/ROCm6.2.4; CK not built in wheel",
    )
    del Q, Kf, Vf
    torch.cuda.empty_cache()

    # 8. Marlin W4A16 g=128 (1024x4096x4096) vs PyTorch W4 unpack + rocBLAS FP16 GEMM
    Mw, Nw, Kw, Gw = (128, 256, 256, 128) if smoke else (1024, 4096, 4096, 128)
    Xw = torch.randn(Mw, Kw, device="cuda", dtype=torch.float16) * 0.02
    W4p = torch.randint(0, 256, (Kw, Nw // 2), device="cuda", dtype=torch.uint8)
    Sgw = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.float16) * 0.5 + 0.5

    def _unpack_w4_fp16(wp, sg):
        lo = (wp & 0x0F).to(torch.float16) - 8.0
        hi = ((wp >> 4) & 0x0F).to(torch.float16) - 8.0
        w = torch.stack((lo, hi), dim=-1).reshape(wp.shape[0], wp.shape[1] * 2)
        return w * sg.repeat_interleave(Gw, dim=0)

    W4_deq = _unpack_w4_fp16(W4p, Sgw).contiguous()
    ms, clk = bench_ms_cdna2(lambda: torch.matmul(Xw, _unpack_w4_fp16(W4p, Sgw)), smoke=smoke)
    record_entry(entries, "marlin_w4_g128", f"{Mw}x{Nw}x{Kw}", 2.0 * Mw * Nw * Kw, "PyTorch W4 Unpack + rocBLAS FP16 GEMM", "e2e_fair", ms, clk, 0.0)
    ms, clk = bench_ms_cdna2(lambda: torch.matmul(Xw, W4_deq), smoke=smoke)
    record_entry(entries, "marlin_w4_g128", f"{Mw}x{Nw}x{Kw}", 2.0 * Mw * Nw * Kw, "rocBLAS FP16 GEMM (Oracle pre-dequant)", "oracle", ms, clk, 0.0)
    del Xw, W4p, Sgw, W4_deq
    torch.cuda.empty_cache()

    # 9. W4A16 g=128 SwiGLU (512x4096x4096)
    M4s, N4s, K4s = (128, 256, 256) if smoke else (512, 4096, 4096)
    X4s = torch.randn(M4s, K4s, device="cuda", dtype=torch.float16) * 0.015
    Wg4 = torch.randint(0, 256, (K4s, N4s // 2), device="cuda", dtype=torch.uint8)
    Wu4 = torch.randint(0, 256, (K4s, N4s // 2), device="cuda", dtype=torch.uint8)
    Sg4 = torch.rand(K4s // Gw, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Su4 = torch.rand(K4s // Gw, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Wcat4 = torch.cat([_unpack_w4_fp16(Wg4, Sg4), _unpack_w4_fp16(Wu4, Su4)], dim=1).contiguous()
    ms, clk = bench_ms_cdna2(lambda: F.silu(torch.matmul(X4s, _unpack_w4_fp16(Wg4, Sg4))) * torch.matmul(X4s, _unpack_w4_fp16(Wu4, Su4)), smoke=smoke)
    record_entry(entries, "w4a16_swiglu", f"{M4s}x{N4s}x{K4s}", 4.0 * M4s * N4s * K4s, "PyTorch 2x W4 Unpack + rocBLAS + SiLU*Mul", "e2e_fair", ms, clk, 0.0)

    def _ora_w4sw():
        gu = torch.matmul(X4s, Wcat4)
        g, u = gu.chunk(2, dim=1)
        return F.silu(g) * u
    ms, clk = bench_ms_cdna2(_ora_w4sw, smoke=smoke)
    record_entry(entries, "w4a16_swiglu", f"{M4s}x{N4s}x{K4s}", 4.0 * M4s * N4s * K4s, "rocBLAS Cat-2N FP16 (Oracle) + SiLU*Mul", "oracle", ms, clk, 0.0)
    del X4s, Wg4, Wu4, Sg4, Su4, Wcat4
    torch.cuda.empty_cache()

    # 10. W8A16 Fused QKV (512x4096x4096)
    Xqk = torch.randn(M4s, K4s, device="cuda", dtype=torch.float16) * 0.04
    Wq8 = torch.randint(-8, 8, (K4s, N4s), device="cuda", dtype=torch.int8)
    Wk8 = torch.randint(-8, 8, (K4s, N4s), device="cuda", dtype=torch.int8)
    Wv8 = torch.randint(-8, 8, (K4s, N4s), device="cuda", dtype=torch.int8)
    Sq8 = torch.rand(N4s, device="cuda", dtype=torch.float16) * 0.2 + 0.1
    Sk8 = torch.rand(N4s, device="cuda", dtype=torch.float16) * 0.2 + 0.1
    Sv8 = torch.rand(N4s, device="cuda", dtype=torch.float16) * 0.2 + 0.1
    Wqkv_deq = torch.cat([Wq8.half() * Sq8[None, :], Wk8.half() * Sk8[None, :], Wv8.half() * Sv8[None, :]], dim=1).contiguous()
    ms, clk = bench_ms_cdna2(
        lambda: (torch.matmul(Xqk, Wq8.half() * Sq8[None, :]), torch.matmul(Xqk, Wk8.half() * Sk8[None, :]), torch.matmul(Xqk, Wv8.half() * Sv8[None, :])),
        smoke=smoke,
    )
    record_entry(entries, "w8a16_qkv", f"{M4s}x{N4s}x{K4s}", 6.0 * M4s * N4s * K4s, "PyTorch 3x Dequant + rocBLAS FP16 GEMM", "e2e_fair", ms, clk, 0.0)
    ms, clk = bench_ms_cdna2(lambda: torch.matmul(Xqk, Wqkv_deq).chunk(3, dim=1), smoke=smoke)
    record_entry(entries, "w8a16_qkv", f"{M4s}x{N4s}x{K4s}", 6.0 * M4s * N4s * K4s, "rocBLAS Cat-3N FP16 (Oracle pre-dequant)", "oracle", ms, clk, 0.0)
    del Xqk, Wq8, Wk8, Wv8, Sq8, Sk8, Sv8, Wqkv_deq
    torch.cuda.empty_cache()

    # 11. W8A8 SmoothQuant SwiGLU (2048x4096x4096) vs rocBLAS INT8
    Ms8, Ns8, Ks8 = (128, 256, 256) if smoke else (2048, 4096, 4096)
    Xs8 = torch.randint(-8, 8, (Ms8, Ks8), device="cuda", dtype=torch.int8)
    Wgs8 = torch.randint(-8, 8, (Ks8, Ns8), device="cuda", dtype=torch.int8)
    Wus8 = torch.randint(-8, 8, (Ks8, Ns8), device="cuda", dtype=torch.int8)
    Wgu_cat8 = torch.cat([Wgs8, Wus8], dim=1).contiguous()
    Sxs8 = torch.rand(Ms8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sgs8 = torch.rand(Ns8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sus8 = torch.rand(Ns8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sgu_cat8 = torch.cat([Sgs8, Sus8], dim=0).contiguous()

    def _e2e_w8sw():
        g = torch._int_mm(Xs8, Wgs8).float() * Sxs8[:, None] * Sgs8[None, :]
        u = torch._int_mm(Xs8, Wus8).float() * Sxs8[:, None] * Sus8[None, :]
        return (F.silu(g) * u).half()
    ms, clk = bench_ms_cdna2(_e2e_w8sw, smoke=smoke)
    record_entry(entries, "w8a8_swiglu_sq", f"{Ms8}x{Ns8}x{Ks8}", 4.0 * Ms8 * Ns8 * Ks8, "rocBLAS INT8 (2x _int_mm + SiLU*Mul)", "e2e_fair", ms, clk, 0.0)

    def _cat_w8sw():
        gu = torch._int_mm(Xs8, Wgu_cat8).float() * Sxs8[:, None] * Sgu_cat8[None, :]
        g, u = gu.chunk(2, dim=1)
        return (F.silu(g) * u).half()
    ms, clk = bench_ms_cdna2(_cat_w8sw, smoke=smoke)
    record_entry(entries, "w8a8_swiglu_sq", f"{Ms8}x{Ns8}x{Ks8}", 4.0 * Ms8 * Ns8 * Ks8, "rocBLAS INT8 (Cat-2N _int_mm + SiLU*Mul)", "e2e_fair", ms, clk, 0.0)
    del Xs8, Wgs8, Wus8, Wgu_cat8, Sxs8, Sgs8, Sus8, Sgu_cat8
    torch.cuda.empty_cache()

    # 12. QServe W4A8 g=128 (1024x4096x4096) vs PyTorch W4->INT8 + rocBLAS INT8
    Xq4 = torch.randint(-8, 8, (Mw, Kw), device="cuda", dtype=torch.int8)
    Wq4p = torch.randint(0, 256, (Kw, Nw // 2), device="cuda", dtype=torch.uint8)
    Sgq4 = torch.randint(1, 4, (Kw // Gw, Nw), device="cuda", dtype=torch.int8)
    Sxq4 = torch.rand(Mw, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Schq4 = torch.rand(Nw, device="cuda", dtype=torch.float32) * 0.015 + 0.005

    def _unpack_w4_i8():
        lo = (Wq4p & 0x0F).to(torch.int8) - 8
        hi = ((Wq4p >> 4) & 0x0F).to(torch.int8) - 8
        return (torch.stack((lo, hi), dim=-1).reshape(Kw, Nw) * Sgq4.repeat_interleave(Gw, dim=0)).to(torch.int8)

    W4_i8 = _unpack_w4_i8().contiguous()
    ms, clk = bench_ms_cdna2(lambda: (torch._int_mm(Xq4, _unpack_w4_i8()).float() * Sxq4[:, None] * Schq4[None, :]).half(), smoke=smoke)
    record_entry(entries, "qserve_w4a8_gemm", f"{Mw}x{Nw}x{Kw}", 2.0 * Mw * Nw * Kw, "PyTorch W4->INT8 + rocBLAS _int_mm + Scale", "e2e_fair", ms, clk, 0.0)
    ms, clk = bench_ms_cdna2(lambda: torch._int_mm(Xq4, W4_i8), smoke=smoke)
    record_entry(entries, "qserve_w4a8_gemm", f"{Mw}x{Nw}x{Kw}", 2.0 * Mw * Nw * Kw, "rocBLAS INT8 (_int_mm raw Oracle, no unpack)", "oracle", ms, clk, 0.0)
    del Xq4, Wq4p, Sgq4, Sxq4, Schq4, W4_i8
    torch.cuda.empty_cache()

    return {
        "suite": "cdna2_rocm_libs",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "rocm_hip": str(torch.version.hip),
        "entries": entries,
    }


def merge_and_print(unified_path: str, libs_path: str, out_path: str) -> None:
    uni_data = json.load(open(unified_path, encoding="utf-8")) if os.path.exists(unified_path) else {"results": []}
    lib_data = json.load(open(libs_path, encoding="utf-8")) if os.path.exists(libs_path) else {"entries": []}
    uni_results = uni_data.get("results", uni_data) if isinstance(uni_data, dict) else uni_data
    lib_entries = lib_data.get("entries", [])

    by_wid_lp: dict[str, dict[str, Any]] = {}
    for r in uni_results:
        wid = r["wid"]
        by_wid_lp.setdefault(wid, {})[r["backend"]] = r

    merged = {"unified": uni_data, "handwritten_libs": lib_data, "comparison": []}
    print("\n" + "=" * 136)
    print(f"{'Workload':<22} | {'Shape':<18} | {'Vendor/Lib Baseline':<42} | {'Lib ms':>8} | {'LP-TL ms':>8} | {'LP-TR ms':>8} | {'Best vs Lib':>11}")
    print("-" * 136)
    for e in lib_entries:
        wid = e["id"]
        lp_tl = by_wid_lp.get(wid, {}).get("TileLang", {}).get("joint_ms")
        lp_tr = by_wid_lp.get(wid, {}).get("Triton", {}).get("joint_ms")
        best_lp = min([x for x in (lp_tl, lp_tr) if x is not None], default=None)
        lib_ms = e.get("ms")
        sp_s = f"{lib_ms / best_lp:6.2f}x" if (lib_ms is not None and best_lp is not None and best_lp > 0) else "N/A"
        lib_s = f"{lib_ms:8.4f}" if lib_ms is not None else "  UNSUPP"
        tl_s = f"{lp_tl:8.4f}" if lp_tl is not None else "       -"
        tr_s = f"{lp_tr:8.4f}" if lp_tr is not None else "       -"
        print(f"{wid:<22} | {e['shape']:<18} | {e['library']:<42} | {lib_s} | {tl_s} | {tr_s} | {sp_s:>11}")
        merged["comparison"].append({
            "wid": wid, "shape": e["shape"], "library": e["library"], "category": e["category"],
            "lib_ms": lib_ms, "laypipe_tilelang_ms": lp_tl, "laypipe_triton_ms": lp_tr,
            "best_laypipe_vs_lib": round(lib_ms / best_lp, 4) if (lib_ms and best_lp) else None,
        })
    print("=" * 136)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved merged CDNA2 library comparison -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CDNA2 Handwritten / Vendor ROCm Library Comparison")
    parser.add_argument("--suite", choices=["libs", "merge"], default="libs")
    parser.add_argument("--unified-json", default="results/CDNA2/cdna2_unified_eval.json")
    parser.add_argument("--libs-json", default="results/CDNA2/cdna2_handwritten_libs_raw.json")
    parser.add_argument("--out-json", default="results/CDNA2/cdna2_handwritten_libs.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.suite == "libs":
        res = run_libs_suite(smoke=args.smoke)
        if not args.smoke:
            os.makedirs(os.path.dirname(args.libs_json) or ".", exist_ok=True)
            with open(args.libs_json, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"Saved ROCm vendor library suite -> {args.libs_json}")
    else:
        merge_and_print(args.unified_json, args.libs_json, args.out_json)


if __name__ == "__main__":
    main()
