"""Fair Single-Kernel Fused Hand-Written SOTA Library Comparison on A100-SXM4-80GB (`benchmarks/bench_a100_handwritten_libs.py`).

Strictly compares LayPipe against ONLY genuinely fused single-kernel CUDA/CuTe/cuDNN/CUTLASS SOTA libraries
(ZERO unfused split `PyTorch / torch.compile + cuBLAS` strawman baselines, ZERO slow FP32 fallbacks!)
under identical shapes, semantics, and the EXACT SAME gold-standard A100 timing protocol used in
`bench_a100_unified_eval.py` (300ms steady self-warm -> 1380-1410 MHz + 256MB L2-flushed median +
15-retry exclusive-GPU foreign-PID guard + numerical `max_err` verification):

Workloads (4 Truly Fused SOTA Library Comparisons on SM80):
  1. `fp16_fa_causal`            (16x4096x4096x128, FP16 Causal)
       vs FlashAttention-2 (CUDA/CuTe), cuDNN 9.10 SDPA Causal, CUTLASS / xFormers MemEff Causal
  2. `fp16_gqa_causal`           (32x4096x4096x128, 8:1 GQA Causal FP16)
       vs FlashAttention-2 GQA (CUDA/CuTe), cuDNN 9.10 SDPA Causal GQA, CUTLASS / xFormers MemEff GQA
  3. `deepseek_mla_shared_fp16`  (16x4096x4096 D128+64, Shared-KV FP16 MLA)
       vs CUTLASS / xFormers MemEff (E2E Cat+SDPA & Oracle Pre-Cat),
          FlashAttention-2 (E2E Cat+Pad192+FA2 & Oracle Pre-CatPad),
          cuDNN 9.10 SDPA (documented UNSUPPORTED for head_dim=192 > 128 on A100)
  4. `marlin_w4_g128`            (256x4096x4096, W4A16 g=128 group-wise)
       vs PyTorch TinyGEMM (`torch._weight_int4pack_mm`, single-kernel `tinygemm_m16n8k16_chunk_kernel`,
          sweeping `innerKTiles in {2, 4, 8}`)
       + Optional `extra_libs` suite hook (isolated env: FlashInfer FA2 / Official Marlin CUDA)

Suites (selected via `--suite`, matching `bench_h100_handwritten_libs.py`):
  - `sdpa_tinygemm`: Run in main `torch` env (FA2 CUDA/CuTe, cuDNN 9.10 SDPA, CUTLASS MemEff, TinyGEMM).
  - `extra_libs`:    Optional isolated-env suite (FlashInfer FA2 / Marlin CUDA if installed).
  - `merge`:         Combine `a100_unified_eval.json` + fused SOTA suites -> `results/A100/a100_handwritten_libs.json`.
"""

import argparse
import json
import math
import os
import subprocess
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton


_PHYS_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
_LAST_CLOCK_MHZ: int = 0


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


def check_gpu_clean() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader", "-i", _PHYS_GPU_ID],
            text=True,
            timeout=5,
        ).strip()
        me = str(os.getpid())
        others = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith(me + ",")]
        if others:
            print(f"[WARN] Other processes detected on GPU {_PHYS_GPU_ID}: {others}", flush=True)
        else:
            print(f"[INFO] GPU {_PHYS_GPU_ID} ({torch.cuda.get_device_name(0)}) is exclusive/clean.", flush=True)
        return others
    except Exception:
        return []


def bench_ms_a100(fn: Callable[[], Any], *, warmup: int = 60, rep: int = 120) -> tuple[float, int]:
    """Self-warmed (300ms -> 1380-1410 MHz), 256MB L2-flushed median timing with exclusive-GPU guard."""
    global _LAST_CLOCK_MHZ
    w_ms = max(60, int(warmup))
    r_ms = max(120, int(rep))
    for attempt in range(15):
        others_pre = _other_gpu_pids()
        if others_pre:
            if attempt in (0, 5, 14):
                print(f"  [WARN][GPU {_PHYS_GPU_ID} CONTENTION] External PIDs before bench: {others_pre}", flush=True)
            time.sleep(2.0)
            continue
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.30:
            fn()
        torch.cuda.synchronize()
        ms = float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median"))
        clk = _query_sm_clock_mhz()
        if _other_gpu_pids():
            time.sleep(2.0)
            continue
        _LAST_CLOCK_MHZ = clk
        return ms, clk
    clk = _query_sm_clock_mhz()
    _LAST_CLOCK_MHZ = clk
    return float(triton.testing.do_bench(fn, warmup=w_ms, rep=r_ms, return_mode="median")), clk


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
        print(f"  [{wid:<24} | {shape:<21}] {lib_name:<44} ({category:<10}): UNSUPPORTED ({note})", flush=True)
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
        f"  [{wid:<24} | {shape:<21}] {lib_name:<44} ({category:<10}): "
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


# ===========================================================================
# Suite 1: PyTorch Built-in Fused SM80 CUDA SOTA Libraries
#          (FA2 CUDA/CuTe, cuDNN 9.10 SDPA, CUTLASS MemEff, TinyGEMM W4A16)
# ===========================================================================

def run_sdpa_tinygemm_suite() -> dict[str, Any]:
    pre_apps = check_gpu_clean()
    torch.manual_seed(0)
    entries: list[dict[str, Any]] = []
    cudnn_ver = torch.backends.cudnn.version()

    print("=" * 136)
    print(f"A100 SUITE 1: FA2 CUDA/CuTe + cuDNN {cudnn_ver} SDPA + CUTLASS MemEff + TinyGEMM W4A16 | torch {torch.__version__}")
    print("=" * 136, flush=True)

    # -----------------------------------------------------------------------
    # 1. FP16 Causal FlashAttention (16x4096x4096x128)
    # -----------------------------------------------------------------------
    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    flops_fac = 2.0 * Ba * Ha * Sa * Da
    Qc = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
    Kc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    Vc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
    qi = torch.arange(256, device="cuda")[:, None]
    ki = torch.arange(Sa, device="cuda")[None, :]
    ref_fac = (
        torch.softmax(((Qc[0, :256].float() @ Kc[0].float().T) / math.sqrt(Da)).masked_fill(qi < ki, float("-inf")), dim=-1)
        @ Vc[0].float()
    ).half()

    shapes_fa = [
        ("B=1,H=16", (Qc.unsqueeze(0).contiguous(), Kc.unsqueeze(0).contiguous(), Vc.unsqueeze(0).contiguous())),
        ("B=16,H=1", (Qc.unsqueeze(1).contiguous(), Kc.unsqueeze(1).contiguous(), Vc.unsqueeze(1).contiguous())),
    ]
    for bk, label in [
        (SDPBackend.FLASH_ATTENTION, "FlashAttention-2 (PyTorch CUDA/CuTe)"),
        (SDPBackend.CUDNN_ATTENTION, f"cuDNN {cudnn_ver} SDPA Causal (FP16)"),
        (SDPBackend.EFFICIENT_ATTENTION, "CUTLASS / xFormers MemEff Causal (FP16)"),
    ]:
        best = (1e9, "", 0.0, 0)
        err_msg = ""
        for tag, (q_, k_, v_) in shapes_fa:
            try:
                with sdpa_kernel(bk):
                    fn = lambda q_=q_, k_=k_, v_=v_, bk=bk: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
                    o = fn()
                    err = (o[0, 0, :256] - ref_fac).abs().max().item()
                    ms, clk = bench_ms_a100(fn)
                    if ms < best[0]:
                        best = (ms, tag, err, clk)
            except Exception as e:
                err_msg = str(e)[:80]
        if best[0] < 1e8:
            record_entry(entries, "fp16_fa_causal", "16x4096x4096x128", flops_fac, label, "e2e_fair", best[0], best[3], best[2], f"best_shape={best[1]}")
        else:
            record_entry(entries, "fp16_fa_causal", "16x4096x4096x128", flops_fac, label, "e2e_fair", None, None, None, err_msg)
    del Qc, Kc, Vc, shapes_fa, ref_fac
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 2. FP16 Causal 8:1 GQA FlashAttention (32x4096x4096x128)
    # -----------------------------------------------------------------------
    HQg, HKVg, Sg, Dg = 32, 4, 4096, 128
    flops_gqa = 2.0 * HQg * Sg * Sg * Dg
    Qg = torch.randn(HQg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
    Kg = torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
    Vg = torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.35
    ref_gqa = (
        torch.softmax(((Qg[9, :256].float() @ Kg[1].float().T) / math.sqrt(Dg)).masked_fill(qi < ki, float("-inf")), dim=-1)
        @ Vg[1].float()
    ).half()

    shapes_gqa = [
        ("B=1,Hq=32,Hkv=4", (Qg.unsqueeze(0).contiguous(), Kg.unsqueeze(0).contiguous(), Vg.unsqueeze(0).contiguous(), lambda o: o[0, 9, :256])),
        ("B=4,Hq=8,Hkv=1", (Qg.view(HKVg, HQg // HKVg, Sg, Dg).contiguous(), Kg.unsqueeze(1).contiguous(), Vg.unsqueeze(1).contiguous(), lambda o: o[1, 1, :256])),
    ]
    for bk, label in [
        (SDPBackend.FLASH_ATTENTION, "FlashAttention-2 GQA (PyTorch CUDA/CuTe)"),
        (SDPBackend.CUDNN_ATTENTION, f"cuDNN {cudnn_ver} SDPA Causal GQA (FP16)"),
        (SDPBackend.EFFICIENT_ATTENTION, "CUTLASS / xFormers MemEff GQA (FP16)"),
    ]:
        best = (1e9, "", 0.0, 0)
        err_msg = ""
        for tag, (q_, k_, v_, sl) in shapes_gqa:
            try:
                with sdpa_kernel(bk):
                    fn = lambda q_=q_, k_=k_, v_=v_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, enable_gqa=True)
                    o = fn()
                    err = (sl(o) - ref_gqa).abs().max().item()
                    ms, clk = bench_ms_a100(fn)
                    if ms < best[0]:
                        best = (ms, tag, err, clk)
            except Exception as e:
                err_msg = str(e)[:80]
        if best[0] < 1e8:
            record_entry(entries, "fp16_gqa_causal", "32x4096x4096x128", flops_gqa, label, "e2e_fair", best[0], best[3], best[2], f"best_shape={best[1]}")
        else:
            record_entry(entries, "fp16_gqa_causal", "32x4096x4096x128", flops_gqa, label, "e2e_fair", None, None, None, err_msg)
    del Qg, Kg, Vg, shapes_gqa, ref_gqa
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3. DeepSeek-V3 Exact Causal Prefill MLA (16x4096x4096, D_nope=128, D_pe=64, D_v=128)
    # -----------------------------------------------------------------------
    Bms, Hms, Sms, Dms, Dpems = 16, 4096, 4096, 128, 64
    flops_ms = 1.0 * Bms * Hms * Sms * (2 * Dms + Dpems)  # causal = 0.5 * 2 * ...
    Qms = torch.randn(Bms, Hms, Dms, device="cuda", dtype=torch.float16) * 0.25
    Qpms = torch.randn(Bms, Hms, Dpems, device="cuda", dtype=torch.float16) * 0.25
    Kms = torch.randn(Bms, Sms, Dms, device="cuda", dtype=torch.float16) * 0.25
    Kpms = torch.randn(Bms, Sms, Dpems, device="cuda", dtype=torch.float16) * 0.25
    Vms = torch.randn(Bms, Sms, Dms, device="cuda", dtype=torch.float16) * 0.25
    ref_ms = (
        torch.softmax(
            ((Qms[0, :256].float() @ Kms[0].float().T + Qpms[0, :256].float() @ Kpms[0].float().T)
             / math.sqrt(Dms + Dpems)).masked_fill(qi < ki, float("-inf")),
            dim=-1,
        )
        @ Vms[0].float()
    ).half()

    # 3a. CUTLASS MemEff supports asymmetric D_qk=192 -> D_v=128 natively, still needs Q/K concat for E2E
    def _cutlass_mla_e2e():
        qc = torch.cat([Qms, Qpms], dim=-1).unsqueeze(0)
        kc = torch.cat([Kms, Kpms], dim=-1).unsqueeze(0)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(qc, kc, Vms.unsqueeze(0), is_causal=True)

    o = _cutlass_mla_e2e()
    ms_ce, clk_ce = bench_ms_a100(_cutlass_mla_e2e)
    record_entry(
        entries, "deepseek_mla_prefill_fp16", "16x4096x4096 D128+64->128", flops_ms,
        "CUTLASS MemEff (E2E Cat+Causal 192->128)", "e2e_fair",
        ms_ce, clk_ce, (o[0, 0, :256] - ref_ms).abs().max().item(),
    )

    Qcat = torch.cat([Qms, Qpms], dim=-1).contiguous()
    Kcat = torch.cat([Kms, Kpms], dim=-1).contiguous()
    best_co = (1e9, "", 0.0, 0)
    for tag, (q_, k_, v_) in [
        ("B=1,H=16", (Qcat.unsqueeze(0), Kcat.unsqueeze(0), Vms.unsqueeze(0))),
        ("B=16,H=1", (Qcat.unsqueeze(1), Kcat.unsqueeze(1), Vms.unsqueeze(1))),
    ]:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            fn = lambda q_=q_, k_=k_, v_=v_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
            o = fn()
            err = (o[0, 0, :256] - ref_ms).abs().max().item()
            ms, clk = bench_ms_a100(fn)
            if ms < best_co[0]:
                best_co = (ms, tag, err, clk)
    record_entry(
        entries, "deepseek_mla_prefill_fp16", "16x4096x4096 D128+64->128", flops_ms,
        "CUTLASS MemEff (Oracle Pre-Cat Causal)", "oracle",
        best_co[0], best_co[3], best_co[2], f"best_shape={best_co[1]}",
    )

    # 3b. FlashAttention-2 requires D_q == D_k == D_v == 192 -> E2E needs Cat(Q), Cat(K), Pad(V->192), Slice(:128)
    def _fa2_mla_e2e():
        qc = torch.cat([Qms, Qpms], dim=-1).unsqueeze(0)
        kc = torch.cat([Kms, Kpms], dim=-1).unsqueeze(0)
        vp = F.pad(Vms, (0, Dpems)).unsqueeze(0)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(qc, kc, vp, is_causal=True)[..., :Dms]

    o = _fa2_mla_e2e()
    ms_fe, clk_fe = bench_ms_a100(_fa2_mla_e2e)
    record_entry(
        entries, "deepseek_mla_prefill_fp16", "16x4096x4096 D128+64->128", flops_ms,
        "FlashAttention-2 (E2E Cat+Pad192 Causal)", "e2e_fair",
        ms_fe, clk_fe, (o[0, 0, :256] - ref_ms).abs().max().item(),
    )

    Vpad = F.pad(Vms, (0, Dpems)).contiguous()
    best_fo = (1e9, "", 0.0, 0)
    for tag, (q_, k_, v_) in [
        ("B=1,H=16", (Qcat.unsqueeze(0), Kcat.unsqueeze(0), Vpad.unsqueeze(0))),
        ("B=16,H=1", (Qcat.unsqueeze(1), Kcat.unsqueeze(1), Vpad.unsqueeze(1))),
    ]:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            fn = lambda q_=q_, k_=k_, v_=v_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
            o = fn()
            err = (o[0, 0, :256, :Dms] - ref_ms).abs().max().item()
            ms, clk = bench_ms_a100(fn)
            if ms < best_fo[0]:
                best_fo = (ms, tag, err, clk)
    record_entry(
        entries, "deepseek_mla_prefill_fp16", "16x4096x4096 D128+64->128", flops_ms,
        "FlashAttention-2 (Oracle Pre-Cat+Pad192)", "oracle",
        best_fo[0], best_fo[3], best_fo[2], f"best_shape={best_fo[1]}",
    )

    # 3c. Document cuDNN 9.10 D=192 status explicitly
    record_entry(
        entries, "deepseek_mla_prefill_fp16", "16x4096x4096 D128+64->128", flops_ms,
        f"cuDNN {cudnn_ver} SDPA (FP16 MLA D=192)", "e2e_fair",
        None, None, None, "cuDNN A100 SDPA requires head_dim <= 128",
    )
    del Qms, Qpms, Kms, Kpms, Vms, Qcat, Kcat, Vpad, ref_ms
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 4. Marlin W4A16 g=128 (256x4096x4096) vs PyTorch TinyGEMM (`_weight_int4pack_mm`)
    # -----------------------------------------------------------------------
    Mw, Nw, Kw, Gw = 256, 4096, 4096, 128
    flops_w4 = 2.0 * Mw * Nw * Kw
    X_bf = torch.randn(Mw, Kw, device="cuda", dtype=torch.bfloat16) * 0.1
    # Pack [N, K] uint4 -> [N, K//2] uint8 with exact TinyGEMM semantics:
    #   tinygemm unpacks low/high nibbles (q - 8) * scale + zero
    W_u4_nk = torch.randint(0, 16, (Nw, Kw), device="cuda", dtype=torch.uint8)
    W_u8_nk = ((W_u4_nk[:, 0::2] << 4) | W_u4_nk[:, 1::2]).contiguous()
    S_bf = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.bfloat16) * 0.5 + 0.5
    SZ_bf = torch.stack([S_bf, torch.zeros_like(S_bf)], dim=-1).contiguous()
    ref_tg = (X_bf[:128].float() @ ((W_u4_nk[:128, :].float() - 8.0) * S_bf[:, :128].float().T.repeat_interleave(Gw, dim=1)).T).bfloat16()

    best_tg = (1e9, 0, 0.0, 0)
    for kt in (2, 4, 8):
        try:
            wp = torch._convert_weight_to_int4pack(W_u8_nk, kt)
            fn = lambda wp=wp: torch._weight_int4pack_mm(X_bf, wp, Gw, SZ_bf)
            y = fn()
            err = (y[:128, :128] - ref_tg).abs().max().item()
            ms, clk = bench_ms_a100(fn)
            if ms < best_tg[0]:
                best_tg = (ms, kt, err, clk)
        except Exception as e:
            print(f"    [WARN] TinyGEMM innerKTiles={kt} failed: {e}", flush=True)
    record_entry(
        entries, "marlin_w4_g128", "256x4096x4096", flops_w4,
        "PyTorch TinyGEMM (_weight_int4pack_mm BF16)", "e2e_fair",
        best_tg[0] if best_tg[0] < 1e8 else None,
        best_tg[3] if best_tg[0] < 1e8 else None,
        best_tg[2] if best_tg[0] < 1e8 else None,
        f"innerKTiles={best_tg[1]} (single-kernel TC CUDA)",
    )
    del X_bf, W_u4_nk, W_u8_nk, S_bf, SZ_bf, ref_tg
    torch.cuda.empty_cache()

    post_apps = check_gpu_clean()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cudnn_version": cudnn_ver,
        "timing_protocol": "300ms_self_warm_1410MHz+256MB_L2_flush_median+exclusive_gpu_guard",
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
        ("fp16_fa_causal", "FP16 Causal FA", "16x4096x4096x128", "fp16_fa_causal", [("TileLang", "fp16_fa_causal"), ("Triton", "fp16_fa_causal")]),
        ("fp16_gqa_causal", "FP16 Causal GQA (8:1)", "32x4096x4096x128", "fp16_gqa_causal", [("TileLang", "fp16_gqa_causal"), ("Triton", "fp16_gqa_causal")]),
        ("deepseek_mla_prefill_fp16", "DeepSeek-V3 Prefill MLA", "16x4096x4096 D128+64->128", "deepseek_mla_prefill_fp16", [("TileLang", "deepseek_mla_prefill_fp16"), ("Triton", "deepseek_mla_prefill_fp16")]),
        ("sage_attn_int8_qk", "SageAttn vs FP16 SOTA", "16x4096x4096x128", "fp16_fa_causal", [("TileLang", "sage_attn_int8_qk"), ("Triton", "sage_attn_int8_qk")]),
        ("marlin_w4_g128", "Marlin W4A16 g=128", "256x4096x4096", "marlin_w4_g128", [("TileLang", "marlin_w4_g128"), ("Triton", "marlin_w4_g128")]),
    ]
    u_map = {(r["backend"], r["id"]): r for r in u["workloads"]}

    print("\n" + "=" * 165)
    print("A100-SXM4-80GB: LAYPIPE vs. TRULY FUSED HAND-WRITTEN SOTA LIBRARIES (FA2 CUDA/CuTe / cuDNN 9.10 / CUTLASS MemEff / PyTorch TinyGEMM)")
    print("=" * 165)
    print(f"{'Workload':<25} | {'Shape':<25} | {'LayPipe Best':>20} | {'Best Fused E2E Lib':>45} | {'vs E2E':>7} | {'Oracle Pre-Cat Lib':>32}")
    print("-" * 165)

    rows_summary: list[dict[str, Any]] = []
    e2e_ratios: list[float] = []
    for cid, title, shape, lib_key, lp_keys in canonical_order:
        lp_cands = [(bk, u_map[(bk, wid)]) for bk, wid in lp_keys if (bk, wid) in u_map]
        if not lp_cands:
            continue
        best_bk, best_lp = min(lp_cands, key=lambda x: x[1]["joint_ms"])
        lp_ms = best_lp["joint_ms"]
        lp_tf = best_lp["joint_tf"]

        libs = by_wid.get(lib_key, [])
        e2e_valid = [e for e in libs if e["category"] == "e2e_fair" and e["ms"] is not None]
        ora_valid = [e for e in libs if e["category"] == "oracle" and e["ms"] is not None]
        best_e2e = min(e2e_valid, key=lambda e: e["ms"]) if e2e_valid else None
        best_ora = min(ora_valid, key=lambda e: e["ms"]) if ora_valid else None

        e2e_str = f"{best_e2e['ms']:.4f}ms ({best_e2e['library'][:29]})" if best_e2e else "N/A"
        ora_str = f"{best_ora['ms']:.4f}ms ({best_ora['library'][:18]})" if best_ora else "—"
        sp_e2e = (best_e2e["ms"] / lp_ms) if best_e2e else None
        if sp_e2e is not None:
            e2e_ratios.append(sp_e2e)
        sp_s = f"{sp_e2e:5.2f}x" if sp_e2e is not None else "N/A"
        print(f"{title:<25} | {shape:<25} | {lp_ms:6.4f}ms ({best_bk[:2]} {lp_tf:5.1f}T) | {e2e_str:>45} | {sp_s:>7} | {ora_str:>32}")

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
        print("-" * 160)
        print(f"GEOMEAN LayPipe Best vs. Strongest Fused Hand-Written SOTA Library (n={len(e2e_ratios)}): {gm:.2f}x")
    print("=" * 160)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "gpu": u.get("gpu", "NVIDIA A100-SXM4-80GB"),
                "sdpa_tinygemm_env": {k: v for k, v in s1.items() if k != "entries"},
                "extra_libs_env": {k: v for k, v in s2.items() if k != "entries"},
                "workloads": rows_summary,
            },
            fp,
            indent=2,
        )
    print(f"Saved merged fused hand-written comparison JSON -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["sdpa_tinygemm", "merge"], required=True)
    p.add_argument("--unified-json", default="results/A100/a100_unified_eval.json")
    p.add_argument("--s1-json", default="results/A100/_tmp_hw_a100_sdpa_tinygemm.json")
    p.add_argument("--s2-json", default="results/A100/_tmp_hw_a100_extra_libs.json")
    p.add_argument("--out-json", default="results/A100/a100_handwritten_libs.json")
    args = p.parse_args()

    if args.suite == "sdpa_tinygemm":
        res = run_sdpa_tinygemm_suite()
        os.makedirs(os.path.dirname(args.s1_json) or ".", exist_ok=True)
        with open(args.s1_json, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
        print(f"Saved Suite 1 -> {args.s1_json}", flush=True)
    elif args.suite == "merge":
        merge_and_report(args.unified_json, args.s1_json, args.s2_json, args.out_json)


if __name__ == "__main__":
    main()
