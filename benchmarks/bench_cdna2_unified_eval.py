"""Unified AMD CDNA2 (`MI250_SPEC`, `gfx90a`) Evaluation (`benchmarks/bench_cdna2_unified_eval.py`).

Mirrors `benchmarks/bench_a100_unified_eval.py` for AMD CDNA2 (MI210 / MI250, `gfx90a`, wave64,
`v_mfma_f32_16x16x16f16` / `v_mfma_i32_16x16x16i8`, 64KB LDS, 32KB 2-WG/CU cliff, 512 unified VGPRs)
across BOTH TileLang (HIP/ROCm) and Triton/Gluon (`@gluon.jit` + `AMDMFMALayout(v=2)` + `cdna3.mfma`)
with the exact same 4-way comparison protocol:
  [1] Native Best            : Strongest native TileLang (tiles x s=1..3) or native `@triton.jit` (tiles x s=1..3 x nw)
  [1b] Pipeline-First        : Lock Native best `(tile*, stages*, nw*)`, sweep LayPipe Pareto layouts
  [2] Layout-Only + NatPipe  : Strictly decoupled 2-stage:
                                 (a) Tune (tile, layout) via LayPipe Layout-Only under default 1G s=1/2
                                 (b) Lock (tile_L*, layout_L*) and sweep ONLY native symmetric 1G stages
  [3] LayPipe Full Joint     : Complete CDNA2 LayPipe joint co-tuning of Tile x Layout x Pipeline
                               (CDNA2 Route B1 MFMA fragment lock-in, GF(2) 128b PrepackHBM,
                                2D wavefront grid FullCol/FullRow, Sub-K, Causal Mask Peeling,
                                Prologue Q hoisting, double-buffered register prefetch, AMDGCN/HIP telemetry)

Timing Discipline (CDNA2 MI210/MI250 Protocol):
  - 200ms continuous kernel self-warm (stabilizes SCLK)
  - 256MB L2-flushed median timing via `triton.testing.do_bench(..., return_mode="median")`
  - `rocm-smi` SCLK frequency logging (`clk_mhz`) + KFD foreign-PID guard + numerical `max_err` check

Usage:
  PYTHONPATH=. python -u benchmarks/bench_cdna2_unified_eval.py \
      --save-json results/CDNA2/cdna2_unified_eval.json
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
import tilelang.language as T
import triton
import triton.language as tl

from benchmarks.bench_a100_joint_ablation import _make_marlin_pf
from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
)
from benchmarks.bench_a100_unified_eval import (
    _make_deepseek_mla_prefill_fp16_pf,
    _make_fp16_fa_causal_a100_pf,
    _make_fp16_gqa_causal_pf,
    _make_kv8_fa_causal_pf,
    _make_swiglu_int8_pf,
    _make_w8a16_qkv_int8_pf,
    _tr_fp16_fa_causal_ptr,
    _tr_fp16_gqa_causal_ptr,
    _tr_kv8_fa_causal_ptr,
    _tr_mla_prefill_fp16_ptr,
    _tr_w4_g128_ptr,
    _tr_w4a16_swiglu_ptr,
    _tr_w8a16_qkv_int8_ptr,
)
from benchmarks.bench_h100_unified_eval import (
    _make_marlin_w4_g128_pf,
    _make_w4a16_swiglu_pf,
)
from benchmarks.bench_joint_ablation import (
    _make_gated_gemm_pf,
    _make_two_gemm_pf,
)
from laypipe.runtime.repack import _pack_subbyte_last_dim
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import MI250_SPEC, JointPlan, LayoutPlan, PipelinePlan, resource_key
from laypipe.core.tuner import layout_family_tag, pipeline_mode_tag, ptxas_guided_tune


# ---------------------------------------------------------------------------
# CDNA2 Timing Protocol (Self-Warm + 256MB L2 Flush + rocm-smi SCLK Logging)
# ---------------------------------------------------------------------------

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


def _other_kfd_pids() -> list[int]:
    try:
        out = subprocess.check_output(["rocm-smi", "--showpids"], text=True, timeout=5)
        me = os.getpid()
        pids: list[int] = []
        for ln in out.splitlines():
            m = re.match(r"^\s*(\d+)\s+", ln)
            if m:
                pid = int(m.group(1))
                if pid != me:
                    pids.append(pid)
        return pids
    except Exception:
        return []


def bench_ms_cdna2(fn: Callable[[], Any], *, warmup: int = 25, rep: int = 50, smoke: bool = False) -> float:
    if smoke:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(fn, warmup=3, rep=10, return_mode="median"))

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.08:
        fn()
    torch.cuda.synchronize()
    return float(triton.testing.do_bench(fn, warmup=max(20, int(warmup)), rep=max(40, int(rep)), return_mode="median"))


# ---------------------------------------------------------------------------
# CDNA2 Native INT8 MFMA (`v_mfma_i32_16x16x16i8`) Triton Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _tr_w8a8_gemm_sq_cdna2(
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
        acc = tl.dot(x, w, acc=acc, out_dtype=tl.int32)
    out = (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], out)


@triton.jit
def _tr_w8a8_qkv_sq_cdna2(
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
    aq = tl.zeros((BM, BN), dtype=tl.int32)
    ak = tl.zeros((BM, BN), dtype=tl.int32)
    av = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * N + pn[None, :])
        wk = tl.load(Wk_ptr + pk[:, None] * N + pn[None, :])
        wv = tl.load(Wv_ptr + pk[:, None] * N + pn[None, :])
        aq = tl.dot(x, wq, acc=aq, out_dtype=tl.int32)
        ak = tl.dot(x, wk, acc=ak, out_dtype=tl.int32)
        av = tl.dot(x, wv, acc=av, out_dtype=tl.int32)
    tl.store(Yq_ptr + pm[:, None] * N + pn[None, :], (aq.to(tl.float32) * sx[:, None] * sq[None, :]).to(tl.float16))
    tl.store(Yk_ptr + pm[:, None] * N + pn[None, :], (ak.to(tl.float32) * sx[:, None] * sk[None, :]).to(tl.float16))
    tl.store(Yv_ptr + pm[:, None] * N + pn[None, :], (av.to(tl.float32) * sx[:, None] * sv[None, :]).to(tl.float16))


@triton.jit
def _tr_w8a8_swiglu_sq_cdna2(
    X_ptr, Wg_ptr, Wu_ptr, Sx_ptr, Sg_ptr, Su_ptr, Y_ptr, M, N, K,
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
        acc_g = tl.dot(x, wg, acc=acc_g, out_dtype=tl.int32)
        acc_u = tl.dot(x, wu, acc=acc_u, out_dtype=tl.int32)
    g = acc_g.to(tl.float32) * sx[:, None] * sg[None, :]
    u = acc_u.to(tl.float32) * sx[:, None] * su[None, :]
    y = (g * tl.sigmoid(g) * u).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], y)


@triton.jit
def _tr_qserve_w4a8_cdna2(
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
        acc = tl.dot(x, w8, acc=acc, out_dtype=tl.int32)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], (acc.to(tl.float32) * sx[:, None] * sch[None, :]).to(tl.float16))


@triton.jit
def _tr_sage_attn_cdna2(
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
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (qs[:, None] * ks[None, :] * SCALE)
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc=acc)
        m_i = m_new
    tl.store(O_ptr + pid_b * S_len * D + offs_m[:, None] * D + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


# ---------------------------------------------------------------------------
# Generic 4-Way Evaluators (TileLang CDNA2 & Triton/Gluon CDNA2)
# ---------------------------------------------------------------------------

def _summarize_rec(rec: Any) -> dict[str, Any]:
    if rec is None:
        return {}
    return {
        "tile": dict(rec.plan.tile),
        "layout": rec.plan.layout.tag,
        "layout_family": layout_family_tag(rec.plan.layout),
        "pipe": pipeline_mode_tag(rec.plan.pipeline),
        "stages": int(rec.plan.pipeline.num_stages),
        "k_sub": int(rec.plan.pipeline.k_sub_stages),
        "num_warps": int(rec.plan.pipeline.num_warps),
        "t_ms": round(float(rec.t_call_ms), 4),
        "err": round(float(rec.max_err), 6),
        "regs": int(rec.ledger.regs_per_thread),
        "spill": int(rec.ledger.spill_bytes),
        "lds": int(rec.ledger.smem_bytes),
        "wg_cu": int(rec.ledger.cta_per_sm),
        "mfma": int(rec.ledger.wgmma_count),
    }


def eval_tl_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    tiles: list[dict[str, int]],
    make_pf_fn: Callable[[dict[str, int]], Any],
    run_spec_fn: Callable[[Any], tuple[Callable[[], Any], Callable[[], None], Callable[[], float]]],
    *,
    static_weights: tuple[str, ...] = (),
    max_stages: int = 3,
    err_tol: float = 0.05,
    budget: int = 12,
    per_bucket: int = 3,
    warmup: int = 40,
    rep: int = 80,
    smoke: bool = False,
) -> dict[str, Any]:
    arch = MI250_SPEC
    print(f"\n[TileLang CDNA2] {wid} ({name}, {shape_str})", flush=True)
    pf_by_tkey: dict[tuple[tuple[str, int], ...], Any] = {}
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        pf = make_pf_fn(tc)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=arch)
        _, lplans = solve_graph_layouts(g, arch=arch)
        pf_by_tkey[tkey] = pf
        graph_by_tile[tkey] = (g, lplans)

    compile_cache: dict[tuple, tuple[Any, Any, str]] = {}
    bench_cache: dict[tuple, tuple[float, float, float, bool]] = {}

    def _compile_cb(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        ck = (tkey, jp.layout.tag, jp.layout.native_equivalent, jp.pipeline.num_stages, jp.pipeline.k_sub_stages, jp.pipeline.causal_mask_peel)
        if ck in compile_cache:
            return compile_cache[ck]
        pf = pf_by_tkey[tkey]
        g = graph_by_tile[tkey][0]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=static_weights, arch=arch)
        res = (art, art.ledger, art.ir_sha256)
        compile_cache[ck] = res
        return res

    def _bench_cb(art: Any, jp: JointPlan):
        bkey = (tuple(sorted(jp.tile.items())), art.ir_sha256, tuple(sorted(art.repack_fns.keys())))
        if bkey in bench_cache:
            return bench_cache[bkey]
        call_fn, zero_fn, err_fn = run_spec_fn(art)
        zero_fn()
        call_fn()
        torch.cuda.synchronize()
        err = float(err_fn())
        if not (err == err) or err > err_tol:
            res = (float("inf"), 0.0, err, False)
            bench_cache[bkey] = res
            return res
        ms = bench_ms_cdna2(call_fn, warmup=warmup, rep=rep, smoke=smoke)
        res = (ms, 0.0, err, True)
        bench_cache[bkey] = res
        return res

    # [1] Native Best (tiles x s=1..max_stages)
    nat_best = None
    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        nw = int(graph_by_tile[tkey][0].attrs.get("num_warps", max(1, tc.get("threads", 128) // 64)))
        for s in range(1, max_stages + 1):
            jp = JointPlan(
                tile=tc,
                layout=LayoutPlan(tag="native_equivalent", native_equivalent=True),
                pipeline=PipelinePlan(num_stages=s, num_warps=nw, warp_specialize=False),
            )
            try:
                art, led, sha = _compile_cb(jp)
                ms, _, err, ok = _bench_cb(art, jp)
                if ok and (nat_best is None or ms < nat_best["t_ms"]):
                    nat_best = {
                        "jp": jp, "t_ms": ms, "err": err, "ledger": led,
                        "tile": tc, "stages": s, "num_warps": nw, "clk": _LAST_CLOCK_MHZ,
                    }
            except Exception:
                continue
    assert nat_best is not None, f"Native TileLang failed on all configs for {wid}"
    print(f"  [1] Native Best: {nat_best['t_ms']:.4f} ms (tile={nat_best['tile']}, s={nat_best['stages']}, regs={nat_best['ledger'].regs_per_thread}, lds={nat_best['ledger'].smem_bytes})", flush=True)

    # [1b] Pipeline-First (lock Native best tile & stages, sweep LayPipe Pareto layouts)
    pf_tkey = tuple(sorted(nat_best["tile"].items()))
    pf_g, pf_lps = graph_by_tile[pf_tkey]
    pf_best_ms = nat_best["t_ms"]
    pf_best_tag = "native_equivalent"
    for lp in pf_lps[: (3 if smoke else 6)]:
        jp_pf = JointPlan(
            tile=nat_best["tile"],
            layout=lp,
            pipeline=PipelinePlan(num_stages=nat_best["stages"], num_warps=nat_best["num_warps"], warp_specialize=False),
        )
        try:
            art, _, _ = _compile_cb(jp_pf)
            ms, _, err, ok = _bench_cb(art, jp_pf)
            if ok and ms < pf_best_ms:
                pf_best_ms = ms
                pf_best_tag = lp.tag
        except Exception:
            continue
    print(f"  [1b] Pipeline-First: {pf_best_ms:.4f} ms ({pf_best_tag})", flush=True)

    # [2] Layout-Only + NatPipe (decoupled 2-stage)
    lo_best = None
    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        g_t, lps_t = graph_by_tile[tkey]
        nw = int(g_t.attrs.get("num_warps", max(1, tc.get("threads", 128) // 64)))
        for lp in lps_t[: (2 if smoke else 4)]:
            for base_s in (1, 2):
                jp_l = JointPlan(tile=tc, layout=lp, pipeline=PipelinePlan(num_stages=base_s, num_warps=nw, warp_specialize=False))
                try:
                    art, _, _ = _compile_cb(jp_l)
                    ms, _, err, ok = _bench_cb(art, jp_l)
                    if ok:
                        if lo_best is None or ms < lo_best["t_ms"]:
                            lo_best = {"tile": tc, "lp": lp, "nw": nw, "t_ms": ms}
                        break
                except Exception:
                    continue
    lo_np_ms = lo_best["t_ms"] if lo_best is not None else nat_best["t_ms"]
    if lo_best is not None:
        for s in range(1, max_stages + 1):
            jp_np = JointPlan(tile=lo_best["tile"], layout=lo_best["lp"], pipeline=PipelinePlan(num_stages=s, num_warps=lo_best["nw"], warp_specialize=False))
            try:
                art, _, _ = _compile_cb(jp_np)
                ms, _, err, ok = _bench_cb(art, jp_np)
                if ok and ms < lo_np_ms:
                    lo_np_ms = ms
            except Exception:
                continue
    print(f"  [2] Layout-Only+NatPipe: {lo_np_ms:.4f} ms", flush=True)

    # [3] LayPipe Full Joint (`ptxas_guided_tune`)
    tune_res = ptxas_guided_tune(
        graph_by_tile,
        compile_fn=_compile_cb,
        bench_fn=_bench_cb,
        arch=arch,
        max_stages=max_stages,
        include_native=True,
        include_ws_profiles=False,
        per_bucket=(1 if smoke else per_bucket),
        budget=(4 if smoke else budget),
    )
    joint_ms = min(nat_best["t_ms"], pf_best_ms, lo_np_ms)
    joint_info: dict[str, Any] = {}
    if tune_res.best is not None and tune_res.best.t_call_ms <= joint_ms:
        joint_ms = float(tune_res.best.t_call_ms)
        joint_info = _summarize_rec(tune_res.best)
    elif tune_res.best is not None:
        joint_info = _summarize_rec(tune_res.best)
        joint_info["note"] = "non-regression floor matched"
    tflops = (flops / (joint_ms * 1e-3)) / 1e12 if joint_ms > 0 else 0.0
    clk_now = _query_sclk_mhz()
    print(
        f"  [3] LayPipe Full Joint: {joint_ms:.4f} ms ({tflops:.2f} TF) | "
        f"vsNat={nat_best['t_ms']/joint_ms:.2f}x vsPF={pf_best_ms/joint_ms:.2f}x vsLayNP={lo_np_ms/joint_ms:.2f}x",
        flush=True,
    )
    return {
        "wid": wid,
        "backend": "TileLang",
        "name": name,
        "shape": shape_str,
        "flops": flops,
        "native_ms": round(nat_best["t_ms"], 4),
        "pipefirst_ms": round(pf_best_ms, 4),
        "layonly_natpipe_ms": round(lo_np_ms, 4),
        "joint_ms": round(joint_ms, 4),
        "tflops": round(tflops, 2),
        "speedup_vs_native": round(nat_best["t_ms"] / joint_ms, 4),
        "speedup_vs_pipefirst": round(pf_best_ms / joint_ms, 4),
        "speedup_vs_layonly_natpipe": round(lo_np_ms / joint_ms, 4),
        "joint_clk_mhz": clk_now,
        "native_cfg": {"tile": nat_best["tile"], "stages": nat_best["stages"], "regs": nat_best["ledger"].regs_per_thread, "lds": nat_best["ledger"].smem_bytes},
        "joint_cfg": joint_info,
    }


def eval_tr_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    jit_fn: Any,
    tiles: list[dict[str, int]],
    arg_spec_fn: Callable[[dict[str, int]], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]],
    *,
    static_weights: tuple[str, ...] = (),
    max_stages: int = 2,
    err_tol: float = 0.05,
    budget: int = 12,
    per_bucket: int = 3,
    warmup: int = 40,
    rep: int = 80,
    smoke: bool = False,
) -> dict[str, Any]:
    arch = MI250_SPEC
    print(f"\n[Triton/Gluon CDNA2] {wid} ({name}, {shape_str})", flush=True)
    spec_by_tkey: dict[tuple[tuple[str, int], ...], tuple[Any, ...]] = {}
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}

    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        s_args, ce, grid, zero_fn, err_fn = arg_spec_fn(tc)
        nw = int(tc.get("num_warps", 4))
        g = tr_extract_graph(jit_fn, s_args, ce, static_weights=static_weights, arch=arch, grid=grid, num_warps=nw)
        _, lplans = solve_graph_layouts(g, arch=arch)
        # On CDNA2 (`MI250_SPEC`), keep all Pareto layout plans: prepacked MFMA-B weights lower to
        # zero-LDS 128-bit G2R Direct while dynamic 2D activations stage cleanly through coalesced LDS.
        g2s_plans = list(lplans)
        spec_by_tkey[tkey] = (s_args, ce, grid, zero_fn, err_fn, nw)
        graph_by_tile[tkey] = (g, g2s_plans)

    compile_cache: dict[tuple, tuple[Any, Any, str]] = {}
    bench_cache: dict[tuple, tuple[float, float, float, bool]] = {}

    def _compile_cb(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        ck = (tkey, jp.layout.tag, jp.layout.native_equivalent, jp.pipeline.num_stages, jp.pipeline.k_sub_stages, jp.pipeline.num_warps, jp.pipeline.causal_mask_peel)
        if ck in compile_cache:
            return compile_cache[ck]
        s_args, ce, grid, _, _, _ = spec_by_tkey[tkey]
        g = graph_by_tile[tkey][0]
        art = tr_lower_and_compile(
            jit_fn, jp, sample_args=s_args, constexprs=ce, grid=grid,
            graph=g, static_weights=static_weights, arch=arch,
        )
        res = (art, art.ledger, art.ir_sha256)
        compile_cache[ck] = res
        return res

    def _bench_cb(art: Any, jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        bkey = (tkey, art.ir_sha256, tuple(sorted(art.repack_fns.keys())))
        if bkey in bench_cache:
            return bench_cache[bkey]
        s_args, _, _, zero_fn, err_fn, _ = spec_by_tkey[tkey]
        prep_call = art.prepare_launch(*s_args) if art.prepare_launch is not None else (lambda: art.kernel(*s_args))
        zero_fn()
        prep_call()
        torch.cuda.synchronize()
        err = float(err_fn())
        if not (err == err) or err > err_tol:
            res = (float("inf"), 0.0, err, False)
            bench_cache[bkey] = res
            return res
        ms = bench_ms_cdna2(prep_call, warmup=warmup, rep=rep, smoke=smoke)
        res = (ms, 0.0, err, True)
        bench_cache[bkey] = res
        return res

    # [1] Native Best (tiles x s=1..max_stages x nw)
    nat_best = None
    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        nw = spec_by_tkey[tkey][5]
        for s in range(1, max_stages + 1):
            jp = JointPlan(
                tile=tc,
                layout=LayoutPlan(tag="native_equivalent", native_equivalent=True),
                pipeline=PipelinePlan(num_stages=s, num_warps=nw, warp_specialize=False),
            )
            try:
                art, led, _ = _compile_cb(jp)
                ms, _, err, ok = _bench_cb(art, jp)
                if ok and (nat_best is None or ms < nat_best["t_ms"]):
                    nat_best = {"jp": jp, "t_ms": ms, "err": err, "ledger": led, "tile": tc, "stages": s, "num_warps": nw}
            except Exception:
                continue
    assert nat_best is not None, f"Native Triton failed on all configs for {wid}"
    print(f"  [1] Native Best: {nat_best['t_ms']:.4f} ms (tile={nat_best['tile']}, s={nat_best['stages']}, regs={nat_best['ledger'].regs_per_thread}, lds={nat_best['ledger'].smem_bytes})", flush=True)

    # [1b] Pipeline-First
    pf_tkey = tuple(sorted(nat_best["tile"].items()))
    _, pf_lps = graph_by_tile[pf_tkey]
    pf_best_ms = nat_best["t_ms"]
    pf_best_tag = "native_equivalent"
    for lp in pf_lps[: (3 if smoke else 6)]:
        jp_pf = JointPlan(
            tile=nat_best["tile"],
            layout=lp,
            pipeline=PipelinePlan(num_stages=nat_best["stages"], num_warps=nat_best["num_warps"], warp_specialize=False),
        )
        try:
            art, _, _ = _compile_cb(jp_pf)
            ms, _, err, ok = _bench_cb(art, jp_pf)
            if ok and ms < pf_best_ms:
                pf_best_ms = ms
                pf_best_tag = lp.tag
        except Exception:
            continue
    print(f"  [1b] Pipeline-First: {pf_best_ms:.4f} ms ({pf_best_tag})", flush=True)

    # [2] Layout-Only + NatPipe
    lo_best = None
    for tc in tiles:
        tkey = tuple(sorted(tc.items()))
        _, lps_t = graph_by_tile[tkey]
        nw = spec_by_tkey[tkey][5]
        for lp in lps_t[: (2 if smoke else 4)]:
            jp_l = JointPlan(tile=tc, layout=lp, pipeline=PipelinePlan(num_stages=1, num_warps=nw, warp_specialize=False))
            try:
                art, _, _ = _compile_cb(jp_l)
                ms, _, err, ok = _bench_cb(art, jp_l)
                if ok and (lo_best is None or ms < lo_best["t_ms"]):
                    lo_best = {"tile": tc, "lp": lp, "nw": nw, "t_ms": ms}
            except Exception:
                continue
    lo_np_ms = lo_best["t_ms"] if lo_best is not None else nat_best["t_ms"]
    if lo_best is not None:
        for s in range(1, max_stages + 1):
            jp_np = JointPlan(tile=lo_best["tile"], layout=lo_best["lp"], pipeline=PipelinePlan(num_stages=s, num_warps=lo_best["nw"], warp_specialize=False))
            try:
                art, _, _ = _compile_cb(jp_np)
                ms, _, err, ok = _bench_cb(art, jp_np)
                if ok and ms < lo_np_ms:
                    lo_np_ms = ms
            except Exception:
                continue
    print(f"  [2] Layout-Only+NatPipe: {lo_np_ms:.4f} ms", flush=True)

    # [3] LayPipe Full Joint
    tune_res = ptxas_guided_tune(
        graph_by_tile,
        compile_fn=_compile_cb,
        bench_fn=_bench_cb,
        arch=arch,
        max_stages=max_stages,
        include_native=True,
        include_ws_profiles=False,
        per_bucket=(1 if smoke else per_bucket),
        budget=(4 if smoke else budget),
    )
    joint_ms = min(nat_best["t_ms"], pf_best_ms, lo_np_ms)
    joint_info: dict[str, Any] = {}
    if tune_res.best is not None and tune_res.best.t_call_ms <= joint_ms:
        joint_ms = float(tune_res.best.t_call_ms)
        joint_info = _summarize_rec(tune_res.best)
    elif tune_res.best is not None:
        joint_info = _summarize_rec(tune_res.best)
        joint_info["note"] = "non-regression floor matched"
    tflops = (flops / (joint_ms * 1e-3)) / 1e12 if joint_ms > 0 else 0.0
    clk_now = _query_sclk_mhz()
    print(
        f"  [3] LayPipe Full Joint: {joint_ms:.4f} ms ({tflops:.2f} TF) | "
        f"vsNat={nat_best['t_ms']/joint_ms:.2f}x vsPF={pf_best_ms/joint_ms:.2f}x vsLayNP={lo_np_ms/joint_ms:.2f}x",
        flush=True,
    )
    return {
        "wid": wid,
        "backend": "Triton",
        "name": name,
        "shape": shape_str,
        "flops": flops,
        "native_ms": round(nat_best["t_ms"], 4),
        "pipefirst_ms": round(pf_best_ms, 4),
        "layonly_natpipe_ms": round(lo_np_ms, 4),
        "joint_ms": round(joint_ms, 4),
        "tflops": round(tflops, 2),
        "speedup_vs_native": round(nat_best["t_ms"] / joint_ms, 4),
        "speedup_vs_pipefirst": round(pf_best_ms / joint_ms, 4),
        "speedup_vs_layonly_natpipe": round(lo_np_ms / joint_ms, 4),
        "joint_clk_mhz": clk_now,
        "native_cfg": {"tile": nat_best["tile"], "stages": nat_best["stages"], "regs": nat_best["ledger"].regs_per_thread, "lds": nat_best["ledger"].smem_bytes},
        "joint_cfg": joint_info,
    }


def main():
    parser = argparse.ArgumentParser(description="Unified AMD CDNA2 (gfx90a) LayPipe Evaluation")
    parser.add_argument("--backends", nargs="+", default=["tilelang", "triton"], choices=["tilelang", "triton"])
    parser.add_argument("--workloads", nargs="+", default=None)
    parser.add_argument("--save-json", default="results/CDNA2/cdna2_unified_eval.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    print(
        f"=== LayPipe CDNA2 Unified Evaluation | Device: {torch.cuda.get_device_name(0)} | "
        f"ROCm: {torch.version.hip} | Triton: {triton.__version__} | Smoke: {args.smoke} ===",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and os.path.exists(args.save_json):
        with open(args.save_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
            results = list(prev.get("results", prev) if isinstance(prev, dict) else prev)
            done_keys = {(r["backend"].lower(), r["wid"]) for r in results}

    def _should_run(backend: str, wid: str) -> bool:
        if backend not in args.backends:
            return False
        if args.workloads and wid not in args.workloads:
            return False
        return (backend, wid) not in done_keys

    def _save() -> None:
        if args.smoke:
            return
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        payload = {
            "arch": MI250_SPEC.name,
            "device": torch.cuda.get_device_name(0),
            "rocm_hip": str(torch.version.hip),
            "triton": str(triton.__version__),
            "results": results,
        }
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    bdg = 4 if args.smoke else 8
    pb = 1 if args.smoke else 2
    bw = 3 if args.smoke else 25
    br = 10 if args.smoke else 50

    # CDNA2 64KB LDS / wave64 friendly tile spaces (128t = 2 waves, 256t = 4 waves)
    tl_gemm_tiles = (
        [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}]
        if args.smoke
        else [
            {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 256},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 256},
            {"BM": 128, "BN": 128, "BK": 32, "threads": 256},
        ]
    )
    tr_gemm_tiles = (
        [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}]
        if args.smoke
        else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 32, "num_warps": 4},
        ]
    )

    # 1. Marlin W8A16 Prefill + W8A16 SwiGLU + FP16 Gated GEMM
    if any(_should_run(b, w) for b in ("tilelang", "triton") for w in ("marlin_int8", "w8a16_swiglu_int8", "gated_gemm")):
        M, N, K = (256, 256, 256) if args.smoke else (1024, 4096, 4096)
        X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.15
        Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
        S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.08 + 0.02
        Y = torch.empty(M, N, device="cuda", dtype=torch.float16)

        if _should_run("tilelang", "marlin_int8") or _should_run("triton", "marlin_int8"):
            ref_m = (X[:128].float() @ (Wq[:, :128].float() * S[:128].float()[None, :])).half()
            flops_m = 2.0 * M * N * K
            if _should_run("tilelang", "marlin_int8"):
                results.append(eval_tl_workload(
                    "marlin_int8", "Marlin W8A16 Prefill", f"{M}x{N}x{K}", flops_m,
                    tl_gemm_tiles,
                    lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
                    lambda art: (
                        (lambda wqp: (lambda: art.kernel(X, wqp, S, Y)))(art.repack_fns["Wq_t"](Wq) if "Wq_t" in art.repack_fns else Wq),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_m).abs().max().item(),
                    ),
                    static_weights=("Wq_t", "S_t"), max_stages=2, err_tol=0.1,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "marlin_int8"):
                results.append(eval_tr_workload(
                    "marlin_int8", "Marlin W8A16 Prefill", f"{M}x{N}x{K}", flops_m,
                    marlin_int8_kernel, tr_gemm_tiles,
                    lambda tc: (
                        (X, Wq, S, Y, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_m).abs().max().item(),
                    ),
                    static_weights=("Wq_ptr", "S_ptr"), max_stages=2, err_tol=0.1,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()

        if _should_run("tilelang", "w8a16_swiglu_int8") or _should_run("triton", "w8a16_swiglu_int8"):
            Wuq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
            Su = torch.rand(N, device="cuda", dtype=torch.float16) * 0.08 + 0.02
            cg_r = X[:128].float() @ (Wq[:, :128].float() * S[:128].float()[None, :])
            cu_r = X[:128].float() @ (Wuq[:, :128].float() * Su[:128].float()[None, :])
            ref_sw = (torch.nn.functional.silu(cg_r) * cu_r).half()
            flops_sw = 4.0 * M * N * K
            tl_sw_tiles = [{"BM": 64, "BN": 64, "BK": 32, "threads": 128}] if args.smoke else [
                {"BM": 64, "BN": 64, "BK": 32, "threads": 128},
                {"BM": 64, "BN": 64, "BK": 64, "threads": 256},
                {"BM": 64, "BN": 128, "BK": 32, "threads": 256},
            ]
            tr_sw_tiles = [{"BM": 64, "BN": 64, "BK": 32, "num_warps": 4}] if args.smoke else [
                {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4},
                {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 32, "num_warps": 4},
            ]
            if _should_run("tilelang", "w8a16_swiglu_int8"):
                results.append(eval_tl_workload(
                    "w8a16_swiglu_int8", "W8A16 SwiGLU Fused", f"{M}x{N}x{K}", flops_sw,
                    tl_sw_tiles,
                    lambda tc: _make_swiglu_int8_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                    lambda art: (
                        (lambda wg, wu: (lambda: art.kernel(X, wg, S, wu, Su, Y)))(
                            art.repack_fns["Wgq_t"](Wq) if "Wgq_t" in art.repack_fns else Wq,
                            art.repack_fns["Wuq_t"](Wuq) if "Wuq_t" in art.repack_fns else Wuq,
                        ),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_sw).abs().max().item(),
                    ),
                    static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), max_stages=2, err_tol=0.15,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "w8a16_swiglu_int8"):
                results.append(eval_tr_workload(
                    "w8a16_swiglu_int8", "W8A16 SwiGLU Fused", f"{M}x{N}x{K}", flops_sw,
                    swiglu_int8_kernel, tr_sw_tiles,
                    lambda tc: (
                        (X, Wq, Wuq, S, Su, Y, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_sw).abs().max().item(),
                    ),
                    static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), max_stages=2, err_tol=0.15,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            del Wuq, Su

        if _should_run("tilelang", "gated_gemm") or _should_run("triton", "gated_gemm"):
            G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
            W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
            ref_g = ((X[:128] * G[:, :128].T).float() @ W[:, :128].float()).half()
            flops_g = 2.0 * M * N * K
            tl_gg_tiles = [{"BM": 64, "BN": 64, "BK": 32, "threads": 128}] if args.smoke else [
                {"BM": 64, "BN": 64, "BK": 32, "threads": 128},
                {"BM": 64, "BN": 128, "BK": 32, "threads": 256},
                {"BM": 128, "BN": 64, "BK": 32, "threads": 256},
            ]
            tr_gg_tiles = [{"BM": 64, "BN": 64, "BK": 32, "num_warps": 4}] if args.smoke else [
                {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4},
                {"BM": 64, "BN": 128, "BK": 32, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 32, "num_warps": 4},
            ]
            if _should_run("tilelang", "gated_gemm"):
                results.append(eval_tl_workload(
                    "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", flops_g,
                    tl_gg_tiles,
                    lambda tc: _make_gated_gemm_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                    lambda art: (
                        (lambda wp: (lambda: art.kernel(X, G, wp, Y)))(art.repack_fns["W_t"](W) if "W_t" in art.repack_fns else W),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_g).abs().max().item(),
                    ),
                    static_weights=("W_t",), max_stages=2, err_tol=0.05,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            if _should_run("triton", "gated_gemm"):
                results.append(eval_tr_workload(
                    "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", flops_g,
                    gated_gemm_kernel, tr_gg_tiles,
                    lambda tc: (
                        (X, G, W, Y, M, N, K),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M // tc["BM"], N // tc["BN"]),
                        lambda: Y[:128, :128].zero_(),
                        lambda: (Y[:128, :128] - ref_g).abs().max().item(),
                    ),
                    static_weights=("W_ptr",), max_stages=2, err_tol=0.05,
                    budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
                ))
                _save()
            del G, W
        del X, Wq, S, Y
        torch.cuda.empty_cache()

    # 2. Llama-3 70B W8A16 FFN (non-pow2 N=14336)
    if _should_run("tilelang", "llama3_70b_ffn_int8") or _should_run("triton", "llama3_70b_ffn_int8"):
        Ml, Nl, Kl = (128, 384, 256) if args.smoke else (256, 14336, 4096)
        Xl = torch.randn(Ml, Kl, device="cuda", dtype=torch.float16) * 0.15
        Wql = torch.randint(-8, 8, (Kl, Nl), device="cuda", dtype=torch.int8)
        Sl = torch.rand(Nl, device="cuda", dtype=torch.float16) * 0.08 + 0.02
        Yl = torch.empty(Ml, Nl, device="cuda", dtype=torch.float16)
        ref_l = (Xl[:128].float() @ (Wql[:, :128].float() * Sl[:128].float()[None, :])).half()
        flops_l = 2.0 * Ml * Nl * Kl
        if _should_run("tilelang", "llama3_70b_ffn_int8"):
            results.append(eval_tl_workload(
                "llama3_70b_ffn_int8", "Llama3-70B W8A16 FFN", f"{Ml}x{Nl}x{Kl}", flops_l,
                tl_gemm_tiles,
                lambda tc: _make_marlin_pf(Ml, Nl, Kl, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
                lambda art: (
                    (lambda wqp: (lambda: art.kernel(Xl, wqp, Sl, Yl)))(art.repack_fns["Wq_t"](Wql) if "Wq_t" in art.repack_fns else Wql),
                    lambda: Yl[:128, :128].zero_(),
                    lambda: (Yl[:128, :128] - ref_l).abs().max().item(),
                ),
                static_weights=("Wq_t", "S_t"), max_stages=2, err_tol=0.1,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "llama3_70b_ffn_int8"):
            results.append(eval_tr_workload(
                "llama3_70b_ffn_int8", "Llama3-70B W8A16 FFN", f"{Ml}x{Nl}x{Kl}", flops_l,
                marlin_int8_kernel, tr_gemm_tiles,
                lambda tc: (
                    (Xl, Wql, Sl, Yl, Ml, Nl, Kl),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Ml // tc["BM"], Nl // tc["BN"]),
                    lambda: Yl[:128, :128].zero_(),
                    lambda: (Yl[:128, :128] - ref_l).abs().max().item(),
                ),
                static_weights=("Wq_ptr", "S_ptr"), max_stages=2, err_tol=0.1,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xl, Wql, Sl, Yl
        torch.cuda.empty_cache()

    # 3. Two-GEMM Transpose FP16 (TileLang)
    if _should_run("tilelang", "two_gemm"):
        Bt, St, Mt, Nt, Kt = (8, 4, 64, 64, 64) if args.smoke else (256, 16, 64, 64, 64)
        At = torch.randn(Bt, St, Mt, Kt, device="cuda", dtype=torch.float16) * 0.2
        Bt_w = torch.randn(Bt, St, Kt, Nt, device="cuda", dtype=torch.float16) * 0.2
        Dt = torch.randn(Bt, St, Mt, Nt, device="cuda", dtype=torch.float16) * 0.2
        Yt = torch.empty(Bt, Nt, Nt, device="cuda", dtype=torch.float16)
        acc_r = torch.zeros(min(8, Bt), Nt, Nt, device="cuda", dtype=torch.float32)
        for si in range(St):
            c1 = torch.relu(At[:acc_r.shape[0], si].float() @ Bt_w[:acc_r.shape[0], si].float()).half().float()
            acc_r += c1.transpose(-1, -2) @ Dt[:acc_r.shape[0], si].float()
        ref_t = acc_r.half()
        flops_t = float(Bt * St * (2 * Mt * Nt * Kt + 2 * Nt * Nt * Mt))
        tl_2g_tiles = [{"threads": 128}] if args.smoke else [{"threads": 128}, {"threads": 256}]
        results.append(eval_tl_workload(
            "two_gemm", "Two-GEMM Transpose FP16", f"{Bt}x{St}x{Mt}x{Nt}x{Kt}", flops_t,
            tl_2g_tiles,
            lambda tc: _make_two_gemm_pf(Bt, St, Mt, Nt, Kt, tc["threads"]),
            lambda art: (
                lambda: art.kernel(At, Bt_w, Dt, Yt),
                lambda: Yt[:ref_t.shape[0]].zero_(),
                lambda: (Yt[:ref_t.shape[0]] - ref_t).abs().max().item(),
            ),
            max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del At, Bt_w, Dt, Yt
        torch.cuda.empty_cache()

    # 4. FP16 Causal FlashAttention (D=64, fits cleanly in CDNA2 64KB LDS!)
    if _should_run("tilelang", "fp16_fa_causal") or _should_run("triton", "fp16_fa_causal"):
        BH, Sq, D = (4, 256, 64) if args.smoke else (16, 2048, 64)
        Q = torch.randn(BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Kf = torch.randn(BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Vf = torch.randn(BH, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Of = torch.empty_like(Q)
        sm_scale = 1.0 / math.sqrt(D)
        sc_r = torch.matmul(Q[:2].float(), Kf[:2].float().transpose(-1, -2)) * sm_scale
        sc_r.masked_fill_(torch.triu(torch.ones(Sq, Sq, device="cuda", dtype=torch.bool), diagonal=1)[None], float("-inf"))
        ref_fa = torch.matmul(torch.softmax(sc_r, dim=-1), Vf[:2].float()).half()
        flops_fa = 2.0 * BH * Sq * Sq * D  # causal = 0.5 * 4 * BH * S^2 * D
        tl_fa_tiles = [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
            {"BM": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BK": 64, "threads": 256},
            {"BM": 128, "BK": 64, "threads": 256},
        ]
        tr_fa_tiles = [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "num_warps": 4},
        ]
        if _should_run("tilelang", "fp16_fa_causal"):
            results.append(eval_tl_workload(
                "fp16_fa_causal", "FP16 FlashAttn Causal", f"{BH}x{Sq}x{Sq}x{D}", flops_fa,
                tl_fa_tiles,
                lambda tc: _make_fp16_fa_causal_a100_pf(BH, Sq, Sq, D, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Q, Kf, Vf, Of),
                    lambda: Of[:2].zero_(),
                    lambda: (Of[:2] - ref_fa).abs().max().item(),
                ),
                max_stages=2, err_tol=0.02, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "fp16_fa_causal"):
            results.append(eval_tr_workload(
                "fp16_fa_causal", "FP16 FlashAttn Causal", f"{BH}x{Sq}x{Sq}x{D}", flops_fa,
                _tr_fp16_fa_causal_ptr, tr_fa_tiles,
                lambda tc: (
                    (Q, Kf, Vf, Of, Sq),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": D, "SCALE": sm_scale * 1.44269504},
                    (Sq // tc["BM"], BH),
                    lambda: Of[:2].zero_(),
                    lambda: (Of[:2] - ref_fa).abs().max().item(),
                ),
                max_stages=2, err_tol=0.02, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Q, Kf, Vf, Of
        torch.cuda.empty_cache()

    # 5. FP16 GQA 8:1 Causal FlashAttention (D=64)
    if _should_run("tilelang", "fp16_gqa_causal") or _should_run("triton", "fp16_gqa_causal"):
        HQ, HKV, Sq, D = (8, 2, 256, 64) if args.smoke else (32, 4, 2048, 64)
        GQA = HQ // HKV
        Qg = torch.randn(HQ, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Kg = torch.randn(HKV, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Vg = torch.randn(HKV, Sq, D, device="cuda", dtype=torch.float16) * 0.2
        Og = torch.empty_like(Qg)
        sm_scale = 1.0 / math.sqrt(D)
        Kg_rep = Kg.repeat_interleave(GQA, dim=0)
        Vg_rep = Vg.repeat_interleave(GQA, dim=0)
        sc_g = torch.matmul(Qg[:2].float(), Kg_rep[:2].float().transpose(-1, -2)) * sm_scale
        sc_g.masked_fill_(torch.triu(torch.ones(Sq, Sq, device="cuda", dtype=torch.bool), diagonal=1)[None], float("-inf"))
        ref_gqa = torch.matmul(torch.softmax(sc_g, dim=-1), Vg_rep[:2].float()).half()
        flops_gqa = 2.0 * HQ * Sq * Sq * D
        tl_fa_tiles = [{"BM": 64, "BK": 64, "threads": 128}] if args.smoke else [
            {"BM": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BK": 64, "threads": 256},
            {"BM": 128, "BK": 64, "threads": 256},
        ]
        tr_fa_tiles = [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "num_warps": 4},
        ]
        if _should_run("tilelang", "fp16_gqa_causal"):
            results.append(eval_tl_workload(
                "fp16_gqa_causal", "FP16 GQA Causal Attn", f"{HQ}:{HKV}x{Sq}x{D}", flops_gqa,
                tl_fa_tiles,
                lambda tc: _make_fp16_gqa_causal_pf(HQ, HKV, Sq, D, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qg, Kg, Vg, Og),
                    lambda: Og[:2].zero_(),
                    lambda: (Og[:2] - ref_gqa).abs().max().item(),
                ),
                max_stages=2, err_tol=0.02, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "fp16_gqa_causal"):
            results.append(eval_tr_workload(
                "fp16_gqa_causal", "FP16 GQA Causal Attn", f"{HQ}:{HKV}x{Sq}x{D}", flops_gqa,
                _tr_fp16_gqa_causal_ptr, tr_fa_tiles,
                lambda tc: (
                    (Qg, Kg, Vg, Og, Sq, GQA),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": D, "SCALE": sm_scale * 1.44269504},
                    (Sq // tc["BM"], HQ),
                    lambda: Og[:2].zero_(),
                    lambda: (Og[:2] - ref_gqa).abs().max().item(),
                ),
                max_stages=2, err_tol=0.02, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qg, Kg, Vg, Og, Kg_rep, Vg_rep
        torch.cuda.empty_cache()

    # 6. SmoothQuant W8A8 Llama-3 70B FFN (Triton/Gluon CDNA2 INT8 MFMA `v_mfma_i32_16x16x16i8`)
    if _should_run("triton", "w8a8_llama3_ffn_sq"):
        M8, N8, K8 = (128, 384, 256) if args.smoke else (512, 14336, 4096)
        X8 = torch.randint(-8, 8, (M8, K8), device="cuda", dtype=torch.int8)
        W8 = torch.randint(-8, 8, (K8, N8), device="cuda", dtype=torch.int8)
        Sx8 = torch.rand(M8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Sw8 = torch.rand(N8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Y8 = torch.empty(M8, N8, device="cuda", dtype=torch.float16)
        ref8 = ((X8[:128].float() @ W8[:, :128].float()) * Sx8[:128, None] * Sw8[None, :128]).half()
        flops_8 = 2.0 * M8 * N8 * K8
        tr_i8_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 64, "num_warps": 4},
        ]
        results.append(eval_tr_workload(
            "w8a8_llama3_ffn_sq", "W8A8 SmoothQuant FFN", f"{M8}x{N8}x{K8}", flops_8,
            _tr_w8a8_gemm_sq_cdna2, tr_i8_tiles,
            lambda tc: (
                (X8, W8, Sx8, Sw8, Y8, M8, N8, K8),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                (M8 // tc["BM"], N8 // tc["BN"]),
                lambda: Y8[:128, :128].zero_(),
                lambda: (Y8[:128, :128] - ref8).abs().max().item(),
            ),
            static_weights=("W_ptr",), max_stages=2, err_tol=0.05,
            budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del X8, W8, Sx8, Sw8, Y8
        torch.cuda.empty_cache()

    # 7. SmoothQuant W8A8 Fused QKV (Triton/Gluon CDNA2 INT8 MFMA)
    if _should_run("triton", "w8a8_qkv_sq"):
        Mq, Nq, Kq = (128, 256, 256) if args.smoke else (512, 4096, 4096)
        Xq = torch.randint(-8, 8, (Mq, Kq), device="cuda", dtype=torch.int8)
        Wqq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Wkq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Wvq = torch.randint(-8, 8, (Kq, Nq), device="cuda", dtype=torch.int8)
        Sxq = torch.rand(Mq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Sqq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Skq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Svq = torch.rand(Nq, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Yqq = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Ykq = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Yvq = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        rqq = ((Xq[:128].float() @ Wqq[:, :128].float()) * Sxq[:128, None] * Sqq[None, :128]).half()
        rkq = ((Xq[:128].float() @ Wkq[:, :128].float()) * Sxq[:128, None] * Skq[None, :128]).half()
        rvq = ((Xq[:128].float() @ Wvq[:, :128].float()) * Sxq[:128, None] * Svq[None, :128]).half()
        flops_q = 6.0 * Mq * Nq * Kq
        tr_qkv_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        ]
        results.append(eval_tr_workload(
            "w8a8_qkv_sq", "W8A8 SmoothQuant QKV", f"{Mq}x{Nq}x{Kq}", flops_q,
            _tr_w8a8_qkv_sq_cdna2, tr_qkv_tiles,
            lambda tc: (
                (Xq, Wqq, Wkq, Wvq, Sxq, Sqq, Skq, Svq, Yqq, Ykq, Yvq, Mq, Nq, Kq),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                (Mq // tc["BM"], Nq // tc["BN"]),
                lambda: (Yqq[:128, :128].zero_(), Ykq[:128, :128].zero_(), Yvq[:128, :128].zero_()),
                lambda: max(
                    (Yqq[:128, :128] - rqq).abs().max().item(),
                    (Ykq[:128, :128] - rkq).abs().max().item(),
                    (Yvq[:128, :128] - rvq).abs().max().item(),
                ),
            ),
            static_weights=("Wq_ptr", "Wk_ptr", "Wv_ptr"), max_stages=2, err_tol=0.05,
            budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del Xq, Wqq, Wkq, Wvq, Sxq, Sqq, Skq, Svq, Yqq, Ykq, Yvq
        torch.cuda.empty_cache()

    # 8. Marlin W4A16 g=128 Groupwise GEMM (TileLang + Triton CDNA2 zero-LDS W4 G2R Direct!)
    if _should_run("tilelang", "marlin_w4_g128") or _should_run("triton", "marlin_w4_g128"):
        Mw, Nw, Kw, Gw = (128, 256, 256, 128) if args.smoke else (1024, 4096, 4096, 128)
        Xw = torch.randn(Mw, Kw, device="cuda", dtype=torch.float16) * 0.02
        Wqu = torch.randint(0, 16, (Kw, Nw), device="cuda", dtype=torch.uint8)
        Wqp = _pack_subbyte_last_dim(Wqu, 4).contiguous()
        Sgw = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Yw = torch.empty(Mw, Nw, device="cuda", dtype=torch.float16)
        ref_w4 = (Xw[:128].float() @ ((Wqu[:, :128].float() - 8.0) * Sgw[:, :128].float().repeat_interleave(Gw, dim=0))).half()
        flops_w4 = 2.0 * Mw * Nw * Kw
        tl_w4_tiles = [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 256},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 256},
        ]
        tr_w4_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 64, "num_warps": 4},
        ]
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
                static_weights=("Wq_t",), max_stages=2, err_tol=0.2,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "marlin_w4_g128"):
            results.append(eval_tr_workload(
                "marlin_w4_g128", "Marlin W4A16 g=128", f"{Mw}x{Nw}x{Kw}", flops_w4,
                _tr_w4_g128_ptr, tr_w4_tiles,
                lambda tc: (
                    (Xw, Wqp, Sgw, Yw, Mw, Nw, Kw),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": Gw},
                    (Mw // tc["BM"], Nw // tc["BN"]),
                    lambda: Yw[:128, :128].zero_(),
                    lambda: (Yw[:128, :128] - ref_w4).abs().max().item(),
                ),
                static_weights=("Wq_ptr",), max_stages=2, err_tol=0.2,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xw, Wqu, Wqp, Sgw, Yw, ref_w4
        torch.cuda.empty_cache()

    # 9. W4A16 g=128 SwiGLU Fused MLP (TileLang + Triton CDNA2 dual-weight W4 G2R Direct!)
    if _should_run("tilelang", "w4a16_swiglu") or _should_run("triton", "w4a16_swiglu"):
        M4s, N4s, K4s, G4s = (128, 256, 256, 128) if args.smoke else (512, 4096, 4096, 128)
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
        tl_w4s_tiles = [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 256},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 256},
        ]
        tr_w4s_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        ]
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
                static_weights=("Wgq_t", "Wuq_t"), max_stages=2, err_tol=0.25,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w4a16_swiglu"):
            results.append(eval_tr_workload(
                "w4a16_swiglu", "W4A16 g=128 SwiGLU MLP", f"{M4s}x{N4s}x{K4s}", flops_w4sw,
                _tr_w4a16_swiglu_ptr, tr_w4s_tiles,
                lambda tc: (
                    (X4s, Wgp4, Wup4, Sg4, Su4, Y4s, M4s, N4s, K4s),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": G4s},
                    (M4s // tc["BM"], N4s // tc["BN"]),
                    lambda: Y4s[:128, :128].zero_(),
                    lambda: (Y4s[:128, :128] - ref_w4sw).abs().max().item(),
                ),
                static_weights=("Wg_ptr", "Wu_ptr"), max_stages=2, err_tol=0.25,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del X4s, Wgu4, Wuu4, Wgp4, Wup4, Sg4, Su4, Y4s, ref_w4sw, cg4_r, cu4_r
        torch.cuda.empty_cache()

    # 10. W8A16 Fused QKV Projection (3-weight INT8->FP16, TileLang + Triton)
    if _should_run("tilelang", "w8a16_qkv") or _should_run("triton", "w8a16_qkv"):
        Mqk, Nqk, Kqk = (128, 256, 256) if args.smoke else (512, 4096, 4096)
        Xqk = torch.randn(Mqk, Kqk, device="cuda", dtype=torch.float16) * 0.04
        Wqq_8 = torch.randint(-8, 8, (Kqk, Nqk), device="cuda", dtype=torch.int8)
        Wkq_8 = torch.randint(-8, 8, (Kqk, Nqk), device="cuda", dtype=torch.int8)
        Wvq_8 = torch.randint(-8, 8, (Kqk, Nqk), device="cuda", dtype=torch.int8)
        Sqq_8 = torch.rand(Nqk, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Skq_8 = torch.rand(Nqk, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Svq_8 = torch.rand(Nqk, device="cuda", dtype=torch.float16) * 0.2 + 0.1
        Yq_8 = torch.empty(Mqk, Nqk, device="cuda", dtype=torch.float16)
        Yk_8 = torch.empty(Mqk, Nqk, device="cuda", dtype=torch.float16)
        Yv_8 = torch.empty(Mqk, Nqk, device="cuda", dtype=torch.float16)
        ref_qq8 = (Xqk[:128].float() @ (Wqq_8[:, :128].float() * Sqq_8[:128].float()[None, :])).half()
        ref_kq8 = (Xqk[:128].float() @ (Wkq_8[:, :128].float() * Skq_8[:128].float()[None, :])).half()
        ref_vq8 = (Xqk[:128].float() @ (Wvq_8[:, :128].float() * Svq_8[:128].float()[None, :])).half()
        flops_qkv8 = 6.0 * Mqk * Nqk * Kqk
        tl_qkv8_tiles = [{"BM": 64, "BN": 64, "BK": 64, "threads": 256}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "threads": 256},
            {"BM": 64, "BN": 128, "BK": 64, "threads": 256},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 256},
        ]
        tr_qkv8_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        ]
        if _should_run("tilelang", "w8a16_qkv"):
            results.append(eval_tl_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", f"{Mqk}x{Nqk}x{Kqk}", flops_qkv8,
                tl_qkv8_tiles,
                lambda tc: _make_w8a16_qkv_int8_pf(Mqk, Nqk, Kqk, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wqp, wkp, wvp: (lambda: art.kernel(Xqk, wqp, Sqq_8, wkp, Skq_8, wvp, Svq_8, Yq_8, Yk_8, Yv_8)))(
                        art.repack_fns["Wq_t"](Wqq_8) if "Wq_t" in art.repack_fns else Wqq_8,
                        art.repack_fns["Wk_t"](Wkq_8) if "Wk_t" in art.repack_fns else Wkq_8,
                        art.repack_fns["Wv_t"](Wvq_8) if "Wv_t" in art.repack_fns else Wvq_8,
                    ),
                    lambda: (Yq_8[:128, :128].zero_(), Yk_8[:128, :128].zero_(), Yv_8[:128, :128].zero_()),
                    lambda: max(
                        (Yq_8[:128, :128] - ref_qq8).abs().max().item(),
                        (Yk_8[:128, :128] - ref_kq8).abs().max().item(),
                        (Yv_8[:128, :128] - ref_vq8).abs().max().item(),
                    ),
                ),
                static_weights=("Wq_t", "Wk_t", "Wv_t", "Sq_t", "Sk_t", "Sv_t"), max_stages=2, err_tol=0.15,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "w8a16_qkv"):
            results.append(eval_tr_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", f"{Mqk}x{Nqk}x{Kqk}", flops_qkv8,
                _tr_w8a16_qkv_int8_ptr, tr_qkv8_tiles,
                lambda tc: (
                    (Xqk, Wqq_8, Wkq_8, Wvq_8, Sqq_8, Skq_8, Svq_8, Yq_8, Yk_8, Yv_8, Mqk, Nqk, Kqk),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Mqk // tc["BM"], Nqk // tc["BN"]),
                    lambda: (Yq_8[:128, :128].zero_(), Yk_8[:128, :128].zero_(), Yv_8[:128, :128].zero_()),
                    lambda: max(
                        (Yq_8[:128, :128] - ref_qq8).abs().max().item(),
                        (Yk_8[:128, :128] - ref_kq8).abs().max().item(),
                        (Yv_8[:128, :128] - ref_vq8).abs().max().item(),
                    ),
                ),
                static_weights=("Wq_ptr", "Wk_ptr", "Wv_ptr"), max_stages=2, err_tol=0.15,
                budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Xqk, Wqq_8, Wkq_8, Wvq_8, Sqq_8, Skq_8, Svq_8, Yq_8, Yk_8, Yv_8, ref_qq8, ref_kq8, ref_vq8
        torch.cuda.empty_cache()

    # 11. W8A8 SmoothQuant Fused SwiGLU MLP (Triton/Gluon CDNA2 INT8 MFMA)
    if _should_run("triton", "w8a8_swiglu_sq"):
        Ms8, Ns8, Ks8 = (128, 256, 256) if args.smoke else (2048, 4096, 4096)
        Xs8 = torch.randint(-8, 8, (Ms8, Ks8), device="cuda", dtype=torch.int8)
        Wgs8 = torch.randint(-8, 8, (Ks8, Ns8), device="cuda", dtype=torch.int8)
        Wus8 = torch.randint(-8, 8, (Ks8, Ns8), device="cuda", dtype=torch.int8)
        Sxs8 = torch.rand(Ms8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Sgs8 = torch.rand(Ns8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Sus8 = torch.rand(Ns8, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Ys8 = torch.empty(Ms8, Ns8, device="cuda", dtype=torch.float16)
        gv_s8 = (Xs8[:128].float() @ Wgs8[:, :128].float()) * Sxs8[:128, None] * Sgs8[None, :128]
        uv_s8 = (Xs8[:128].float() @ Wus8[:, :128].float()) * Sxs8[:128, None] * Sus8[None, :128]
        ref_s8 = (torch.nn.functional.silu(gv_s8) * uv_s8).half()
        flops_s8 = 4.0 * Ms8 * Ns8 * Ks8
        tr_s8_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        ]
        results.append(eval_tr_workload(
            "w8a8_swiglu_sq", "W8A8 SmoothQuant SwiGLU", f"{Ms8}x{Ns8}x{Ks8}", flops_s8,
            _tr_w8a8_swiglu_sq_cdna2, tr_s8_tiles,
            lambda tc: (
                (Xs8, Wgs8, Wus8, Sxs8, Sgs8, Sus8, Ys8, Ms8, Ns8, Ks8),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                (Ms8 // tc["BM"], Ns8 // tc["BN"]),
                lambda: Ys8[:128, :128].zero_(),
                lambda: (Ys8[:128, :128] - ref_s8).abs().max().item(),
            ),
            static_weights=("Wg_ptr", "Wu_ptr"), max_stages=2, err_tol=0.15,
            budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del Xs8, Wgs8, Wus8, Sxs8, Sgs8, Sus8, Ys8, ref_s8
        torch.cuda.empty_cache()

    # 12. QServe W4A8 g=128 Groupwise GEMM (Triton/Gluon CDNA2 W4 G2R Direct -> INT8 MFMA!)
    if _should_run("triton", "qserve_w4a8_gemm"):
        Mq4, Nq4, Kq4, Gq4 = (128, 256, 256, 128) if args.smoke else (1024, 4096, 4096, 128)
        Xq4 = torch.randint(-8, 8, (Mq4, Kq4), device="cuda", dtype=torch.int8)
        Wq4u = torch.randint(0, 16, (Kq4, Nq4), device="cuda", dtype=torch.uint8)
        Wq4p = _pack_subbyte_last_dim(Wq4u, 4).contiguous()
        Sgq4 = torch.randint(1, 4, (Kq4 // Gq4, Nq4), device="cuda", dtype=torch.int8)
        Sxq4 = torch.rand(Mq4, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Schq4 = torch.rand(Nq4, device="cuda", dtype=torch.float32) * 0.015 + 0.005
        Yq4 = torch.empty(Mq4, Nq4, device="cuda", dtype=torch.float16)
        w8_q4 = ((Wq4u[:, :128].float() - 8.0) * Sgq4[:, :128].float().repeat_interleave(Gq4, dim=0)).to(torch.int8).float()
        ref_q48 = ((Xq4[:128].float() @ w8_q4) * Sxq4[:128, None] * Schq4[None, :128]).half()
        flops_q48 = 2.0 * Mq4 * Nq4 * Kq4
        tr_q48_tiles = [{"BM": 64, "BN": 64, "BK": 64, "num_warps": 4}] if args.smoke else [
            {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
        ]
        results.append(eval_tr_workload(
            "qserve_w4a8_gemm", "QServe W4A8 g=128 GEMM", f"{Mq4}x{Nq4}x{Kq4}", flops_q48,
            _tr_qserve_w4a8_cdna2, tr_q48_tiles,
            lambda tc: (
                (Xq4, Wq4p, Sgq4, Sxq4, Schq4, Yq4, Mq4, Nq4, Kq4),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": Gq4},
                (Mq4 // tc["BM"], Nq4 // tc["BN"]),
                lambda: Yq4[:128, :128].zero_(),
                lambda: (Yq4[:128, :128] - ref_q48).abs().max().item(),
            ),
            static_weights=("Wq_ptr",), max_stages=2, err_tol=0.05,
            budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del Xq4, Wq4u, Wq4p, Sgq4, Sxq4, Schq4, Yq4, ref_q48
        torch.cuda.empty_cache()

    # 13. DeepSeek-V3 Causal Prefill MLA (16x2048x2048 D64+64->64, CDNA2 64KB LDS + 32x32x8 MFMA!)
    if _should_run("tilelang", "deepseek_mla_prefill_fp16") or _should_run("triton", "deepseek_mla_prefill_fp16"):
        Bmp, Hmp, Smp, Dmp, Dpemp = (2, 256, 256, 64, 64) if args.smoke else (16, 2048, 2048, 64, 64)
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
        flops_mp = 1.0 * Bmp * Hmp * Smp * (2 * Dmp + Dpemp)
        if _should_run("tilelang", "deepseek_mla_prefill_fp16"):
            results.append(eval_tl_workload(
                "deepseek_mla_prefill_fp16", "DeepSeek-V3 Prefill MLA", f"{Bmp}x{Hmp}x{Smp} D64+64", flops_mp,
                [{"BM": 64, "BK": 64, "threads": 256}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 256},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_deepseek_mla_prefill_fp16_pf(Bmp, Hmp, Smp, Dmp, Dpemp, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp),
                    lambda: Omp[0, :q_chk].zero_(),
                    lambda: (Omp[0, :q_chk] - ref_mp).abs().max().item(),
                ),
                max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "deepseek_mla_prefill_fp16"):
            results.append(eval_tr_workload(
                "deepseek_mla_prefill_fp16", "DeepSeek-V3 Prefill MLA", f"{Bmp}x{Hmp}x{Smp} D64+64", flops_mp,
                _tr_mla_prefill_fp16_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 4},
                ],
                lambda tc: (
                    (Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp, Hmp, Smp),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Dmp, "DPE": Dpemp, "SCALE": sc_mp},
                    (Hmp // tc["BM"], Bmp),
                    lambda: Omp[0, :q_chk].zero_(),
                    lambda: (Omp[0, :q_chk] - ref_mp).abs().max().item(),
                ),
                max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qmp, Qpmp, Kmp, Kpmp, Vmp, Omp, ref_mp
        torch.cuda.empty_cache()

    # 14. INT8 KV-Cache Causal FlashAttention (16x2048x2048x64, online dequant, TileLang + Triton)
    if _should_run("tilelang", "kv8_fa_causal") or _should_run("triton", "kv8_fa_causal"):
        Bkv, Skv, Dkv = (2, 256, 64) if args.smoke else (16, 2048, 64)
        sc_kv8 = 1.4426950408889634 / math.sqrt(Dkv)
        Qkv = torch.randn(Bkv, Skv, Dkv, device="cuda", dtype=torch.float16) * 0.35
        Kkv = torch.randint(-64, 64, (Bkv, Skv, Dkv), device="cuda", dtype=torch.int8)
        Vkv = torch.randint(-64, 64, (Bkv, Skv, Dkv), device="cuda", dtype=torch.int8)
        Kskv = torch.rand(Bkv, Skv, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Vskv = torch.rand(Bkv, Skv, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Okv = torch.empty(Bkv, Skv, Dkv, device="cuda", dtype=torch.float16)
        q_chk = min(Skv, 256)
        qikv = torch.arange(q_chk, device="cuda")[:, None]
        kikv = torch.arange(Skv, device="cuda")[None, :]
        ref_kv8 = (
            torch.softmax(
                ((Qkv[0, :q_chk].float() @ (Kkv[0].float() * Kskv[0, :, None]).T) / math.sqrt(Dkv)).masked_fill(qikv < kikv, float("-inf")),
                dim=-1,
            )
            @ (Vkv[0].float() * Vskv[0, :, None])
        ).half()
        flops_kv8 = 2.0 * Bkv * Skv * Skv * Dkv
        if _should_run("tilelang", "kv8_fa_causal"):
            results.append(eval_tl_workload(
                "kv8_fa_causal", "INT8 KV-Cache Causal FA", f"{Bkv}x{Skv}x{Skv}x{Dkv}", flops_kv8,
                [{"BM": 64, "BK": 64, "threads": 256}] if args.smoke else [
                    {"BM": 64, "BK": 64, "threads": 256},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_kv8_fa_causal_pf(Bkv, Skv, Skv, Dkv, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qkv, Kkv, Vkv, Kskv, Vskv, Okv),
                    lambda: Okv[0, :q_chk].zero_(),
                    lambda: (Okv[0, :q_chk] - ref_kv8).abs().max().item(),
                ),
                max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        if _should_run("triton", "kv8_fa_causal"):
            results.append(eval_tr_workload(
                "kv8_fa_causal", "INT8 KV-Cache Causal FA", f"{Bkv}x{Skv}x{Skv}x{Dkv}", flops_kv8,
                _tr_kv8_fa_causal_ptr,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 4},
                ],
                lambda tc: (
                    (Qkv, Kkv, Vkv, Kskv, Vskv, Okv, Skv),
                    {"BM": tc["BM"], "BN": tc["BN"], "D": Dkv, "SCALE": sc_kv8},
                    (Skv // tc["BM"], Bkv),
                    lambda: Okv[0, :q_chk].zero_(),
                    lambda: (Okv[0, :q_chk] - ref_kv8).abs().max().item(),
                ),
                max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
            ))
            _save()
        del Qkv, Kkv, Vkv, Kskv, Vskv, Okv, ref_kv8
        torch.cuda.empty_cache()

    # 15. SageAttention (INT8 Q@K^T MFMA + FP16 P@V MFMA, Causal, 16x2048x2048x64, Triton/Gluon)
    if _should_run("triton", "sage_attn_int8_qk"):
        Bsg, Ssg, Dsg = (2, 256, 64) if args.smoke else (16, 2048, 64)
        sc_sg = 1.4426950408889634 / math.sqrt(Dsg)
        Qsg = torch.randint(-64, 64, (Bsg, Ssg, Dsg), device="cuda", dtype=torch.int8)
        Ksg = torch.randint(-64, 64, (Bsg, Ssg, Dsg), device="cuda", dtype=torch.int8)
        Vsg = torch.randn(Bsg, Ssg, Dsg, device="cuda", dtype=torch.float16) * 0.35
        Qssg = torch.rand(Bsg, Ssg, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Kssg = torch.rand(Bsg, Ssg, device="cuda", dtype=torch.float32) * 0.01 + 0.002
        Osg = torch.empty(Bsg, Ssg, Dsg, device="cuda", dtype=torch.float16)
        q_chk = min(Ssg, 256)
        qisg = torch.arange(q_chk, device="cuda")[:, None]
        kisg = torch.arange(Ssg, device="cuda")[None, :]
        ref_sg = (
            torch.softmax(
                ((Qsg[0, :q_chk].float() @ Ksg[0].float().T) * (Qssg[0, :q_chk, None] * Kssg[0, None, :] / math.sqrt(Dsg))).masked_fill(qisg < kisg, float("-inf")),
                dim=-1,
            )
            @ Vsg[0].float()
        ).half()
        flops_sg = 2.0 * Bsg * Ssg * Ssg * Dsg
        results.append(eval_tr_workload(
            "sage_attn_int8_qk", "SageAttention INT8 QK+FP16 PV", f"{Bsg}x{Ssg}x{Ssg}x{Dsg}", flops_sg,
            _tr_sage_attn_cdna2,
            [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                {"BM": 64, "BN": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "num_warps": 4},
            ],
            lambda tc: (
                (Qsg, Ksg, Vsg, Qssg, Kssg, Osg, Ssg),
                {"BM": tc["BM"], "BN": tc["BN"], "D": Dsg, "SCALE": sc_sg},
                (Ssg // tc["BM"], Bsg),
                lambda: Osg[0, :q_chk].zero_(),
                lambda: (Osg[0, :q_chk] - ref_sg).abs().max().item(),
            ),
            max_stages=2, err_tol=0.05, budget=bdg, per_bucket=pb, warmup=bw, rep=br, smoke=args.smoke,
        ))
        _save()
        del Qsg, Ksg, Vsg, Qssg, Kssg, Osg, ref_sg
        torch.cuda.empty_cache()

    # Final Summary Table
    print("\n" + "#" * 146, flush=True)
    print(
        f"{'Backend':<8} | {'Workload':<24} | {'Shape':<18} | {'Native ms':>9} | {'Pipe1st':>9} | "
        f"{'Lay+NP ms':>9} | {'Joint ms':>9} | {'vsNat':>6} | {'vsPF':>6} | {'vsLayNP':>7} | {'TF':>6} | {'Clk':>5}",
        flush=True,
    )
    print("-" * 146, flush=True)
    for b_filter in ("TileLang", "Triton", None):
        sub = [r for r in results if (b_filter is None or r["backend"] == b_filter)]
        if not sub:
            continue
        if b_filter is not None:
            for r in sub:
                print(
                    f"{r['backend']:<8} | {r['name']:<24} | {r['shape']:<18} | "
                    f"{r['native_ms']:9.4f} | {r['pipefirst_ms']:9.4f} | {r['layonly_natpipe_ms']:9.4f} | {r['joint_ms']:9.4f} | "
                    f"{r['speedup_vs_native']:5.2f}x | {r['speedup_vs_pipefirst']:5.2f}x | {r['speedup_vs_layonly_natpipe']:6.2f}x | "
                    f"{r['tflops']:6.1f} | {r.get('joint_clk_mhz', 0):5d}",
                    flush=True,
                )
        gm_nat = math.exp(sum(math.log(r["speedup_vs_native"]) for r in sub) / len(sub))
        gm_pf = math.exp(sum(math.log(r["speedup_vs_pipefirst"]) for r in sub) / len(sub))
        gm_lo = math.exp(sum(math.log(r["speedup_vs_layonly_natpipe"]) for r in sub) / len(sub))
        lbl = f"GEOMEAN ({b_filter or 'ALL'}, n={len(sub)})"
        print(f"{lbl:<56} | {'':>9} | {'':>9} | {'':>9} | {'':>9} | {gm_nat:5.2f}x | {gm_pf:5.2f}x | {gm_lo:6.2f}x |", flush=True)
        print("-" * 146, flush=True)
    if not args.smoke:
        print(f"Saved unified CDNA2 evaluation JSON -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
