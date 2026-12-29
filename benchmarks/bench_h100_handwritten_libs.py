"""Fair Single-Kernel Fused Hand-Written SOTA Library Comparison on H100 PCIe (`benchmarks/bench_h100_handwritten_libs.py`).

Strictly compares LayPipe against ONLY genuinely fused single-kernel CUDA/CuTe/cuDNN SOTA libraries
(ZERO unfused split `PyTorch / torch.compile + cuBLAS` baselines!) under identical shapes, dtypes,
GQA/causal/MLA semantics, and CUDA-event median timing (`warmup=15, rep=60`) with numerical checks (`max_err`)
and GPU foreign-process interference monitoring:

Workloads (4 Truly Fused Attention / MLA Kernels):
  1. `fp8_fa_v_sd`          (16x4096x4096x128, FP8 Non-Causal)       vs FA3 3.0 CUDA/CuTe FP8, FlashInfer 0.6.13 FA3 FP8
  2. `fp8_gqa_causal`       (32x4096x4096x128, 8:1 GQA Causal FP8)    vs FA3 3.0 CUDA/CuTe FP8 Causal GQA, FlashInfer 0.6.13 FA3 FP8 Causal GQA
  3. `deepseek_mla_shared`  (16x4096x4096 D128+64, Shared-KV FP8 MLA) vs FA3 3.0 CUDA/CuTe FP8 (E2E Cat+FA3 & Oracle Pre-Cat)
  4. `fp16_fa3_causal`      (16x4096x4096x128, FP16 Causal)           vs FA3 3.0 CUDA/CuTe Causal, FlashInfer 0.6.13 FA3 Causal, cuDNN 9.10 SDPA Causal

Suites (selected via `--suite`):
  - `cudnn_sdpa`:     Run in `tilelang` env (PyTorch + cuDNN 9.10 SDPA Causal).
  - `fa3_flashinfer`: Run in `torch` env (FlashAttention-3 3.0.0 `flash_attn_interface` & FlashInfer 0.6.13).
  - `merge`:          Combine `h100_unified_eval.json` + fused SOTA suites into `results/H100/h100_handwritten_libs.json`.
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


def check_gpu_clean() -> list[str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader", "-i", vis],
            text=True,
            timeout=5,
        ).strip()
        me = str(os.getpid())
        others = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith(me + ",")]
        if others:
            print(f"[WARN] Other processes detected on GPU {vis}: {others}", flush=True)
        else:
            print(f"[INFO] GPU {vis} ({torch.cuda.get_device_name(0)}) is exclusive/clean.", flush=True)
        return others
    except Exception:
        return []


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
        print(f"  [{wid:<20} | {shape:<20}] {lib_name:<44} ({category:<10}): UNSUPPORTED ({note})", flush=True)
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
        f"  [{wid:<20} | {shape:<20}] {lib_name:<44} ({category:<10}): "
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


# ===========================================================================
# Suite 1: cuDNN 9.10 Fused SDPA Causal (tilelang env)
# ===========================================================================

def run_cudnn_sdpa_suite() -> dict[str, Any]:
    pre_apps = check_gpu_clean()
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []

    print("=" * 124)
    print(f"SUITE 1: cuDNN {torch.backends.cudnn.version()} Fused SDPA | torch {torch.__version__}")
    print("=" * 124, flush=True)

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
    record_entry(
        entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
        f"cuDNN {torch.backends.cudnn.version()} SDPA Causal (FP16)", "e2e_fair",
        best_cd_c[0], best_cd_c[2], f"best_shape={best_cd_c[1]}",
    )
    del Qc, Kc, Vc, sc_c, ref_fac
    torch.cuda.empty_cache()

    post_apps = check_gpu_clean()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
        "interference_detected": bool(pre_apps or post_apps),
        "interference_apps": sorted(set(pre_apps + post_apps)),
        "entries": entries,
    }


# ===========================================================================
# Suite 2: FlashAttention-3 3.0.0 & FlashInfer 0.6.13 Fused Kernels (torch env)
# ===========================================================================

def run_fa3_flashinfer_suite() -> dict[str, Any]:
    pre_apps = check_gpu_clean()
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []
    import flash_attn_interface as fa3
    import flashinfer

    print("=" * 124)
    print(f"SUITE 2: FlashAttention-3 3.0.0 & FlashInfer {flashinfer.__version__} (Fused Only) | torch {torch.__version__}")
    print("=" * 124, flush=True)

    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    flops_fa = 4.0 * Ba * Ha * Sa * Da

    # -----------------------------------------------------------------------
    # 1. FP16 Causal FlashAttention-3 (16x4096x4096x128)
    # -----------------------------------------------------------------------
    flops_fac = 0.5 * flops_fa
    Q16 = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
    K16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    V16 = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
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
    record_entry(
        entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
        "FlashAttention-3 3.0 Causal (CUDA/CuTe)", "e2e_fair",
        best_fa3_c[0], best_fa3_c[2], f"best_shape={best_fa3_c[1]}",
    )

    q_fi = Q16.transpose(0, 1).contiguous()
    k_fi = K16.transpose(0, 1).contiguous()
    v_fi = V16.transpose(0, 1).contiguous()
    for bk in ("fa3", "fa2"):
        try:
            fn = lambda bk=bk: flashinfer.single_prefill_with_kv_cache(q_fi, k_fi, v_fi, causal=True, backend=bk)
            o = fn()
            err = (o[:256, 0] - ref_fac).abs().max().item()
            record_entry(
                entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                f"FlashInfer 0.6.13 ({bk.upper()} Causal FP16)", "e2e_fair",
                bench_ms(fn), err,
            )
        except Exception as e:
            record_entry(
                entries, "fp16_fa3_causal", "16x4096x4096x128", flops_fac,
                f"FlashInfer 0.6.13 ({bk.upper()} Causal FP16)", "e2e_fair", None, None, str(e)[:80],
            )
    del Q16, K16, V16, q_fi, k_fi, v_fi, ref_fac, sc_c
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 2. FP8 FlashAttention V:(S,D) (16x4096x4096x128, Non-Causal)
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
    record_entry(
        entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
        "FlashAttention-3 3.0 (CUDA/CuTe FP8)", "e2e_fair",
        best_fa3_8[0], best_fa3_8[2], f"best_shape={best_fa3_8[1]}",
    )

    q8_fi = Q8.transpose(0, 1).contiguous()
    k8_fi = K8.transpose(0, 1).contiguous()
    v8_fi = V8.transpose(0, 1).contiguous()
    try:
        fn = lambda: flashinfer.single_prefill_with_kv_cache(q8_fi, k8_fi, v8_fi, o_dtype=torch.bfloat16, causal=False, backend="fa3")
        o = fn()
        err = (o[:256, 0].half() - ref_fa8).abs().max().item()
        record_entry(
            entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
            "FlashInfer 0.6.13 (FA3 FP8)", "e2e_fair",
            bench_ms(fn), err,
        )
    except Exception as e:
        record_entry(
            entries, "fp8_fa_v_sd", "16x4096x4096x128", flops_fa,
            "FlashInfer 0.6.13 (FA3 FP8)", "e2e_fair", None, None, str(e)[:80],
        )
    del Q8, K8, V8, q8_fi, k8_fi, v8_fi, ref_fa8
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3. FP8 Causal 8:1 GQA FlashAttention V:(S,D) (32x4096x4096x128)
    # -----------------------------------------------------------------------
    HQg, HKVg, Sg, Dg = 32, 4, 4096, 128
    flops_gqa = 2.0 * HQg * Sg * Sg * Dg
    Qg = (torch.randn(HQg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Kg = (torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Vg = (torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    q_ig = torch.arange(256, device="cuda")[:, None]
    k_ig = torch.arange(Sg, device="cuda")[None, :]
    sc_rg = ((Qg[9, :256].float() @ Kg[1].float().T) / math.sqrt(Dg)).masked_fill(q_ig < k_ig, float("-inf"))
    ref_gqa = (torch.softmax(sc_rg, dim=-1) @ Vg[1].float()).half()

    # FA3 3.0 Causal GQA: sweep (B=1, S=4096, Hq=32/Hkv=4) vs (B=4, S=4096, Hq=8/Hkv=1)
    best_fa3_gqa = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,Hq=32,Hkv=4", (
            Qg.transpose(0, 1).unsqueeze(0).contiguous(),
            Kg.transpose(0, 1).unsqueeze(0).contiguous(),
            Vg.transpose(0, 1).unsqueeze(0).contiguous(),
            lambda o: o[0, :256, 9].half(),
        )),
        ("B=4,Hq=8,Hkv=1", (
            Qg.view(HKVg, HQg // HKVg, Sg, Dg).permute(0, 2, 1, 3).contiguous(),
            Kg.unsqueeze(2).contiguous(),
            Vg.unsqueeze(2).contiguous(),
            lambda o: o[1, :256, 1].half(),
        )),
    ]:
        try:
            fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=True)
            o = fn()
            err = (sl(o) - ref_gqa).abs().max().item()
            ms = bench_ms(fn)
            if ms < best_fa3_gqa[0]:
                best_fa3_gqa = (ms, tag, err)
        except Exception as e:
            print(f"    [WARN] FA3 FP8 GQA {tag} failed: {e}", flush=True)
    record_entry(
        entries, "fp8_gqa_causal", "32x4096x4096x128", flops_gqa,
        "FlashAttention-3 3.0 (CUDA/CuTe FP8 GQA)", "e2e_fair",
        best_fa3_gqa[0] if best_fa3_gqa[0] < 1e8 else None,
        best_fa3_gqa[2] if best_fa3_gqa[0] < 1e8 else None,
        f"best_shape={best_fa3_gqa[1]}",
    )

    qg_fi = Qg.transpose(0, 1).contiguous()
    kg_fi = Kg.transpose(0, 1).contiguous()
    vg_fi = Vg.transpose(0, 1).contiguous()
    try:
        fn = lambda: flashinfer.single_prefill_with_kv_cache(qg_fi, kg_fi, vg_fi, o_dtype=torch.bfloat16, causal=True, backend="fa3")
        o = fn()
        err = (o[:256, 9].half() - ref_gqa).abs().max().item()
        record_entry(
            entries, "fp8_gqa_causal", "32x4096x4096x128", flops_gqa,
            "FlashInfer 0.6.13 (FA3 FP8 Causal GQA)", "e2e_fair",
            bench_ms(fn), err,
        )
    except Exception as e:
        record_entry(
            entries, "fp8_gqa_causal", "32x4096x4096x128", flops_gqa,
            "FlashInfer 0.6.13 (FA3 FP8 Causal GQA)", "e2e_fair", None, None, str(e)[:80],
        )
    del Qg, Kg, Vg, qg_fi, kg_fi, vg_fi, ref_gqa, sc_rg
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 4. DeepSeek-V3 FP8 Shared-KV MLA (16x4096x4096 D128+64, Shared C:(B,S,D))
    # -----------------------------------------------------------------------
    Bms, Hms, Sms, Dms, Dpems = 16, 4096, 4096, 128, 64
    flops_ms = 2.0 * Bms * Hms * Sms * (2 * Dms + Dpems)
    Qms = (torch.randn(Bms, Hms, Dms, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Qpms = (torch.randn(Bms, Hms, Dpems, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Cms = (torch.randn(Bms, Sms, Dms, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Kpms = (torch.randn(Bms, Sms, Dpems, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    ref_ms = (
        torch.softmax(
            (Qms[0, :256].float() @ Cms[0].float().T + Qpms[0, :256].float() @ Kpms[0].float().T)
            / math.sqrt(Dms + Dpems),
            dim=-1,
        )
        @ Cms[0].float()
    ).half()

    # E2E Fair: FA3 requires concatenated Q=[Q,Qpe] and K=[C,Kpe], V=C (includes cat overhead)
    def _fa3_mla_shared_e2e():
        qc = torch.cat([Qms, Qpms], dim=-1).unsqueeze(2)
        kc = torch.cat([Cms, Kpms], dim=-1).unsqueeze(2)
        return fa3.flash_attn_func(qc, kc, Cms.unsqueeze(2), causal=False)

    o = _fa3_mla_shared_e2e()
    record_entry(
        entries, "deepseek_mla_shared", "16x4096x4096 D128+64", flops_ms,
        "FlashAttention-3 3.0 FP8 (E2E Cat+FA3)", "e2e_fair",
        bench_ms(_fa3_mla_shared_e2e), (o[0, :256, 0].half() - ref_ms).abs().max().item(),
    )

    # Oracle Pre-Concatenated (sweep B=1,H=16 vs B=16,H=1 — assumes Qcat, Kcat already materialized in HBM)
    Qcat = torch.cat([Qms, Qpms], dim=-1)
    Kcat = torch.cat([Cms, Kpms], dim=-1)
    best_mla = (1e9, "", 0.0)
    for tag, (q_, k_, v_, sl) in [
        ("B=1,H=16", (Qcat.transpose(0, 1).unsqueeze(0).contiguous(),
                      Kcat.transpose(0, 1).unsqueeze(0).contiguous(),
                      Cms.transpose(0, 1).unsqueeze(0).contiguous(), lambda o: o[0, :256, 0].half())),
        ("B=16,H=1", (Qcat.unsqueeze(2).contiguous(),
                      Kcat.unsqueeze(2).contiguous(),
                      Cms.unsqueeze(2).contiguous(), lambda o: o[0, :256, 0].half())),
    ]:
        fn = lambda q_=q_, k_=k_, v_=v_: fa3.flash_attn_func(q_, k_, v_, causal=False)
        o = fn()
        err = (sl(o) - ref_ms).abs().max().item()
        ms = bench_ms(fn)
        if ms < best_mla[0]:
            best_mla = (ms, tag, err)
    record_entry(
        entries, "deepseek_mla_shared", "16x4096x4096 D128+64", flops_ms,
        "FlashAttention-3 3.0 FP8 (Oracle Pre-Cat)", "oracle",
        best_mla[0], best_mla[2], f"best_shape={best_mla[1]}",
    )
    del Qms, Qpms, Cms, Kpms, Qcat, Kcat, ref_ms
    torch.cuda.empty_cache()

    post_apps = check_gpu_clean()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "flashinfer_version": flashinfer.__version__,
        "interference_detected": bool(pre_apps or post_apps),
        "interference_apps": sorted(set(pre_apps + post_apps)),
        "entries": entries,
    }


# ===========================================================================
# Merge & Side-by-Side Comparison Report (Fused SOTA Only!)
# ===========================================================================

def merge_and_report(unified_path: str, s1_path: str, s2_path: str, out_path: str) -> None:
    u = json.load(open(unified_path, encoding="utf-8"))
    s1 = json.load(open(s1_path, encoding="utf-8")) if os.path.exists(s1_path) else {"entries": []}
    s2 = json.load(open(s2_path, encoding="utf-8")) if os.path.exists(s2_path) else {"entries": []}

    all_libs = s1.get("entries", []) + s2.get("entries", [])
    by_wid: dict[str, list[dict[str, Any]]] = {}
    for e in all_libs:
        by_wid.setdefault(e["id"], []).append(e)

    canonical_order = [
        ("fp8_fa_v_sd", "FP8 FA V:(S,D) (R=1)", "16x4096x4096x128", [("TileLang", "fp8_fa_v_sd"), ("Triton", "fp8_fa_v_sd")]),
        ("fp8_gqa_causal", "FP8 Causal GQA V:(S,D)", "32x4096x4096x128", [("TileLang", "fp8_gqa_causal"), ("Triton", "fp8_gqa_causal")]),
        ("deepseek_mla_shared", "DeepSeek Shared-KV MLA", "16x4096x4096 D128+64", [("TileLang", "deepseek_mla_shared"), ("Triton", "deepseek_mla_shared")]),
        ("fp16_fa3_causal", "FP16 Causal FA3", "16x4096x4096x128", [("TileLang", "fp16_fa3_causal"), ("Triton", "fp16_fa3_causal")]),
    ]
    u_map = {(r["backend"], r["id"]): r for r in u["workloads"]}

    print("\n" + "=" * 155)
    print("H100 PCIe: LAYPIPE vs. TRULY FUSED HAND-WRITTEN SOTA LIBRARIES (FlashAttention-3 3.0 CUDA/CuTe / FlashInfer 0.6.13 / cuDNN 9.10)")
    print("=" * 155)
    print(f"{'Workload':<24} | {'Shape':<20} | {'LayPipe Best':>19} | {'Best Fused E2E Lib':>42} | {'vs E2E':>7} | {'Oracle Pre-Cat Lib':>32}")
    print("-" * 155)

    rows_summary: list[dict[str, Any]] = []
    e2e_ratios: list[float] = []
    for cid, title, shape, lp_keys in canonical_order:
        lp_cands = [(bk, u_map[(bk, wid)]) for bk, wid in lp_keys if (bk, wid) in u_map]
        if not lp_cands:
            continue
        best_bk, best_lp = min(lp_cands, key=lambda x: x[1]["joint_ms"])
        lp_ms = best_lp["joint_ms"]
        lp_tf = best_lp["joint_tf"]

        libs = by_wid.get(cid, [])
        e2e_valid = [e for e in libs if e["category"] == "e2e_fair" and e["ms"] is not None]
        ora_valid = [e for e in libs if e["category"] == "oracle" and e["ms"] is not None]
        best_e2e = min(e2e_valid, key=lambda e: e["ms"]) if e2e_valid else None
        best_ora = min(ora_valid, key=lambda e: e["ms"]) if ora_valid else None

        e2e_str = f"{best_e2e['ms']:.4f}ms ({best_e2e['library'][:26]})" if best_e2e else "N/A"
        ora_str = f"{best_ora['ms']:.4f}ms ({best_ora['library'][:18]})" if best_ora else "—"
        sp_e2e = (best_e2e["ms"] / lp_ms) if best_e2e else None
        if sp_e2e is not None:
            e2e_ratios.append(sp_e2e)
        sp_s = f"{sp_e2e:5.2f}x" if sp_e2e is not None else "N/A"
        print(f"{title:<24} | {shape:<20} | {lp_ms:6.4f}ms ({best_bk[:2]} {lp_tf:5.1f}T) | {e2e_str:>42} | {sp_s:>7} | {ora_str:>32}")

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
        print(f"GEOMEAN LayPipe Best vs. Strongest Fused Hand-Written SOTA Library (n={len(e2e_ratios)}): {gm:.2f}x")
    print("=" * 155)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "gpu": u.get("gpu", "NVIDIA H100 PCIe"),
                "cudnn_sdpa_env": {k: v for k, v in s1.items() if k != "entries"},
                "fa3_flashinfer_env": {k: v for k, v in s2.items() if k != "entries"},
                "workloads": rows_summary,
            },
            fp,
            indent=2,
        )
    print(f"Saved merged fused hand-written comparison JSON -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["cudnn_sdpa", "fa3_flashinfer", "merge"], required=True)
    p.add_argument("--unified-json", default="results/H100/h100_unified_eval.json")
    p.add_argument("--s1-json", default="results/H100/_tmp_hw_cudnn_sdpa.json")
    p.add_argument("--s2-json", default="results/H100/_tmp_hw_fa3_flashinfer.json")
    p.add_argument("--out-json", default="results/H100/h100_handwritten_libs.json")
    args = p.parse_args()

    if args.suite == "cudnn_sdpa":
        res = run_cudnn_sdpa_suite()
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
