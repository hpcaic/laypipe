"""A100 (SM80) Same-Backend Benchmark: Native Triton (`make_ttgir`) vs LayPipe-Triton (`@gluon.jit` Ampere).

Evaluates BOTH:
  Part A — Layout-Only Controlled Comparison (identical tile x num_stages x num_warps)
  Part B — Joint Best-Tuned Comparison (Native Triton Full Sweep vs LayPipe `tune_triton_kernel`)

Both sides consume the EXACT SAME unmodified pointer-based `@triton.jit` user kernel and compile
through the EXACT SAME Triton 3.7.1 LLVM / PTX / `ptxas` compiler backend on A100-SXM4-80GB (SM80),
eliminating every cross-compiler noise factor.

Workloads (matching `bench_a100_joint_ablation.py` shapes for apples-to-apples TileLang & Triton paper tables):
  1. marlin_int8        : Marlin W8A16 INT8 (1024x4096x4096, int8 -> fp16 MMA)
  2. llama3_int8        : Llama3-70B FFN INT8 (256x14336x4096, non-pow2 N=14336)
  3. swiglu_int8        : W8A16 SwiGLU INT8 (1024x4096x4096, dual Gate/Up + SiLU)
  4. gated_gemm         : Gated GEMM FP16 (2048x4096x4096, (X * G^T) @ W)
  5. two_gemm_transpose : Fused Two-GEMM w/ Transpose FP16 (B=512, STEPS=16, 128x128x64 & 64x64x64)
  6. int8_fa_decode     : INT8 FlashAttention GQA-Decode (B=16, H=64, S=4096, D=128)
  7. int8_fa_prefill    : INT8 FlashAttention Prefill (B=4, H=8, S=4096, D=128)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any, Callable

import torch
import triton
import triton.language as tl

from laypipe.backends.triton import extract_graph, lower_and_compile, tune_triton_kernel
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import A100_SPEC, JointPlan, LayoutPlan, PipelinePlan, resource_key
from laypipe.frontends.triton import parse_triton_compiled_kernel


# ===========================================================================
# Unmodified Naive User @triton.jit Kernels (Pointer-Based SM80)
# ===========================================================================

@triton.jit
def marlin_int8_kernel(
    X_ptr, Wq_ptr, S_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sc = tl.load(S_ptr + pn).to(tl.float16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * N + pn[None, :]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def swiglu_int8_kernel(
    X_ptr, Wg_ptr, Wu_ptr, Sg_ptr, Su_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sg = tl.load(Sg_ptr + pn).to(tl.float16)
    su = tl.load(Su_ptr + pn).to(tl.float16)
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wg = tl.load(Wg_ptr + pk[:, None] * N + pn[None, :]).to(tl.float16) * sg[None, :]
        wu = tl.load(Wu_ptr + pk[:, None] * N + pn[None, :]).to(tl.float16) * su[None, :]
        ag = tl.dot(x, wg, acc=ag)
        au = tl.dot(x, wu, acc=au)
    y = (ag * tl.sigmoid(ag) * au).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], y)


@triton.jit
def gated_gemm_kernel(
    X_ptr, G_ptr, W_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        g = tl.trans(tl.load(G_ptr + pk[:, None] * M + pm[None, :]))
        w = tl.load(W_ptr + pk[:, None] * N + pn[None, :])
        acc = tl.dot(x * g, w, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def two_gemm_transpose_kernel(
    A_ptr, B_ptr, D_ptr, Out_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr,
):
    bid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(0, STEPS):
        base_a = bid * STEPS * BM * BK + s * BM * BK
        base_b = bid * STEPS * BK * BN + s * BK * BN
        base_d = bid * STEPS * BM * BN + s * BM * BN
        a = tl.load(A_ptr + base_a + offs_m[:, None] * BK + offs_k[None, :])
        b = tl.load(B_ptr + base_b + offs_k[:, None] * BN + offs_n[None, :])
        d = tl.load(D_ptr + base_d + offs_m[:, None] * BN + offs_n[None, :])
        s_mat = tl.dot(a, b).to(tl.float16)
        acc = tl.dot(tl.trans(s_mat), d, acc=acc)
    tl.store(Out_ptr + bid * BM * BN + offs_m[:, None] * BN + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def int8_fa_kernel(
    Q_ptr, K_ptr, VT_ptr, Out_ptr, S_LEN,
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
        vt_t = tl.load(VT_ptr + by * D * S_LEN + offs_d[:, None] * S_LEN + (k + offs_n)[None, :])
        s_i32 = tl.dot(q, tl.trans(k_t), out_dtype=tl.int32)
        s_f = s_i32.to(tl.float32) * SCALE_VAL
        m_new = tl.maximum(m_i, tl.max(s_f, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s_f - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_i8 = (p * 127.0).to(tl.int8)
        o_i32 = tl.dot(p_i8, tl.trans(vt_t), out_dtype=tl.int32)
        acc_o = acc_o * alpha[:, None] + o_i32.to(tl.float32)
    out = (acc_o / (l_i[:, None] * 127.0 + 1e-6)).to(tl.float16)
    tl.store(Out_ptr + by * Q_LEN * D + offs_m[:, None] * D + offs_d[None, :], out)


# ===========================================================================
# Helpers: Median CUDA-Event Timing + Exact PTX Telemetry
# ===========================================================================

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


def ptx_telemetry(compiled: Any) -> dict[str, Any]:
    led = parse_triton_compiled_kernel(compiled, A100_SPEC)
    ptx = str((getattr(compiled, "asm", {}) or {}).get("ptx", ""))
    return {
        "regs": led.regs_per_thread,
        "smem": led.smem_bytes,
        "spill": led.spill_bytes,
        "cta": led.cta_per_sm,
        "cp": len(re.findall(r"cp\.async", ptx)),
        "ldv4": len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx)),
        "ldu8_16": len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx)),
        "sts": len(re.findall(r"st\.shared", ptx)),
        "ldm": len(re.findall(r"ldmatrix", ptx)),
        "shfl": len(re.findall(r"shfl\.sync", ptx)),
        "bar": len(re.findall(r"bar\.sync", ptx)),
        "mma": len(re.findall(r"mma\.sync", ptx)),
    }


def fmt_tel(d: dict[str, Any]) -> str:
    return (
        f"regs={d['regs']:3d} sp={d['spill']:3d}B smem={d['smem']:6d}B cta={d['cta']} "
        f"cp={d['cp']:2d} ldm={d['ldm']:2d} ldv4={d['ldv4']:2d} ldu8={d['ldu8_16']:3d} "
        f"shfl={d['shfl']:2d} sts={d['sts']:3d}"
    )


def is_all_g2s(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        src_n = g.nodes[g.edges[eid].src_op]
        if src_n.kind == "load" and src_n.loop_id is not None and len(src_n.shape) == 2 and c.scope == "reg":
            return False
    return True


def _eval_layout_only_point(
    label: str,
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    constexprs: dict[str, Any],
    grid: tuple[int, ...],
    *,
    num_stages: int,
    num_warps: int,
    static_weights: tuple[str, ...],
    verify_fn: Callable[[], float],
    max_err_tol: float = 0.15,
    plan_filter: Callable[[LayoutPlan], bool] | None = None,
) -> dict[str, Any]:
    """Compare Native `@triton.jit` vs LayPipe `@gluon.jit` at the EXACT same (tile, stages, warps)."""
    # 1. Native Triton
    jp_nat = JointPlan(
        {}, LayoutPlan(tag="native_equivalent", native_equivalent=True),
        PipelinePlan(num_stages=num_stages, num_warps=num_warps, warp_specialize=False),
    )
    art_nat = lower_and_compile(
        jit_fn, jp_nat, sample_args=sample_args, constexprs=constexprs,
        grid=grid, static_weights=static_weights, arch=A100_SPEC,
    )
    fn_nat = art_nat.prepare_launch(*sample_args, grid=grid)
    fn_nat()
    torch.cuda.synchronize()
    err_nat = float(verify_fn())
    ms_nat = bench_ms(fn_nat)
    tel_nat = ptx_telemetry(art_nat.compiled)

    # 2. LayPipe-Gluon (same tile, stages, warps)
    g = extract_graph(
        jit_fn, sample_args, constexprs,
        static_weights=static_weights, arch=A100_SPEC, grid=grid, num_warps=num_warps,
    )
    _, plans = solve_graph_layouts(g, A100_SPEC)
    g2s = sorted([p for p in plans if is_all_g2s(g, p)], key=lambda p: (resource_key(p), p.tag))
    if plan_filter is not None:
        filt = [p for p in g2s if plan_filter(p)]
        cands = filt if filt else g2s
    else:
        cands = g2s

    best_lp: dict[str, Any] | None = None
    seen_sha: set[str] = set()
    for lp in cands[:8]:
        jp = JointPlan({}, lp, PipelinePlan(num_stages=num_stages, num_warps=num_warps, warp_specialize=False))
        try:
            art = lower_and_compile(
                jit_fn, jp, graph=g, sample_args=sample_args, constexprs=constexprs,
                grid=grid, static_weights=static_weights, arch=A100_SPEC,
            )
            if art.ir_sha256 in seen_sha or art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                continue
            seen_sha.add(art.ir_sha256)
            # Pre-repack weights once (steady-state measurement) + measure t_prep
            prepacked: dict[str, Any] = {}
            t_prep = 0.0
            if art.repack_fns:
                arg_names = list(getattr(jit_fn, "arg_names", ()))
                amap = {arg_names[i]: sample_args[i] for i in range(min(len(arg_names), len(sample_args)))}
                t_prep = bench_ms(lambda: [rfn(amap[pn]) for pn, rfn in art.repack_fns.items()], warmup=5, rep=20)
                prepacked = {pn: rfn(amap[pn]) for pn, rfn in art.repack_fns.items()}
            fn_lp = art.prepare_launch(*sample_args, grid=grid, prepacked=prepacked)
            fn_lp()
            torch.cuda.synchronize()
            err_lp = float(verify_fn())
            if not math.isfinite(err_lp) or err_lp > max_err_tol:
                continue
            ms_lp = bench_ms(fn_lp)
            tel_lp = ptx_telemetry(art.compiled)
            if best_lp is None or ms_lp < best_lp["ms"]:
                best_lp = {
                    "ms": ms_lp, "t_prep_ms": t_prep, "err": err_lp, "tag": lp.tag,
                    "warp_policies": {str(k): list(v) for k, v in lp.warp_policies.items()},
                    "rewrites": [rw.get("kind") for rw in lp.rewrites],
                    "repacks": sorted(art.repack_fns.keys()),
                    "tel": tel_lp,
                }
        except Exception:
            continue

    sp = (ms_nat / best_lp["ms"]) if (best_lp is not None and best_lp["ms"] > 0) else 0.0
    print(f"  [Layout-Only] {label:<34s} | Nat={ms_nat:7.4f}ms | LP-Gluon={best_lp['ms'] if best_lp else float('nan'):7.4f}ms | Speedup={sp:5.3f}x")
    print(f"      Native   : {fmt_tel(tel_nat)} (err={err_nat:.2e})")
    if best_lp is not None:
        print(f"      LP-Gluon : {fmt_tel(best_lp['tel'])} (err={best_lp['err']:.2e}) | wpol={best_lp['warp_policies']} rws={best_lp['rewrites']} rep={best_lp['repacks']}")
    return {
        "label": label,
        "native": {"ms": ms_nat, "err": err_nat, "tel": tel_nat},
        "laypipe_gluon": best_lp,
        "speedup": sp,
    }


def _sweep_native_triton_best(
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    tile_cfgs: list[dict[str, int]],
    grid_fn: Callable[[dict[str, int]], tuple[int, ...]],
    base_ce: dict[str, Any],
    *,
    verify_fn: Callable[[], float],
    max_err_tol: float = 0.15,
    stages: tuple[int, ...] = (2, 3, 4),
    warps: tuple[int, ...] = (4, 8),
) -> dict[str, Any]:
    """Exhaustive fair sweep of Native `@triton.jit` across (tile x stages x warps)."""
    best: dict[str, Any] | None = None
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
                    art = lower_and_compile(jit_fn, jp, sample_args=sample_args, constexprs=ce, grid=g_t, arch=A100_SPEC)
                    if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                        continue
                    fn = art.prepare_launch(*sample_args, grid=g_t)
                    fn()
                    torch.cuda.synchronize()
                    err = float(verify_fn())
                    if not math.isfinite(err) or err > max_err_tol:
                        continue
                    ms = bench_ms(fn, warmup=12, rep=50)
                    if best is None or ms < best["ms"]:
                        best = {
                            "ms": ms, "err": err, "tile": dict(td), "stages": ns, "warps": nw,
                            "tel": ptx_telemetry(art.compiled),
                        }
                except Exception:
                    continue
    assert best is not None, "Native Triton sweep found no valid config"
    return best


def _eval_joint_workload(
    name: str,
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    base_ce: dict[str, Any],
    tile_space: dict[str, list[int]],
    tile_cfgs: list[dict[str, int]],
    grid_fn: Callable[[dict[str, int]], tuple[int, ...]],
    *,
    static_weights: tuple[str, ...],
    verify_fn: Callable[[], float],
    max_err_tol: float = 0.15,
    max_stages: int = 4,
    max_measure: int = 28,
    layout_points: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"WORKLOAD: {name}")
    print("=" * 116)

    lo_rows = []
    for lp_cfg in layout_points:
        ce = {**base_ce, **lp_cfg["tile"]}
        lo_rows.append(
            _eval_layout_only_point(
                lp_cfg["label"], jit_fn, sample_args, ce, grid_fn(lp_cfg["tile"]),
                num_stages=lp_cfg["stages"], num_warps=lp_cfg["warps"],
                static_weights=static_weights, verify_fn=verify_fn, max_err_tol=max_err_tol,
                plan_filter=lp_cfg.get("filter"),
            )
        )

    # Part B: Full Joint Best-Tuned Sweep
    nat_best = _sweep_native_triton_best(
        jit_fn, sample_args, tile_cfgs, grid_fn, base_ce,
        verify_fn=verify_fn, max_err_tol=max_err_tol, stages=tuple(range(2, max_stages + 1)),
    )
    res = tune_triton_kernel(
        jit_fn, sample_args, base_ce,
        grid_fn=grid_fn, tile_space=tile_space, static_weights=static_weights,
        arch=A100_SPEC, max_stages=max_stages, include_native=False, include_ws_profiles=False,
        per_bucket=4, max_measure=max_measure,
        verify_fn=lambda _k, _p: float(verify_fn()),
        bench_warmup=12, bench_rep=50,
    )
    valid_meas = [r for r in res.measured if math.isfinite(r.t_call_ms) and r.t_call_ms < 1e8 and math.isfinite(r.max_err) and r.max_err <= max_err_tol]
    assert valid_meas, f"LayPipe tune_triton_kernel produced no valid records for {name}"
    best_rec = min(valid_meas, key=lambda r: r.t_call_ms)
    # Re-compile winning plan once to extract exact PTX telemetry & re-verify steady-state median
    ce_w = {**base_ce, **{k: v for k, v in best_rec.plan.tile.items() if k != "num_warps"}}
    g_w = grid_fn(best_rec.plan.tile)
    art_w = lower_and_compile(
        jit_fn, best_rec.plan, sample_args=sample_args, constexprs=ce_w,
        grid=g_w, static_weights=static_weights, arch=A100_SPEC,
    )
    prepacked_w: dict[str, Any] = {}
    if art_w.repack_fns:
        arg_names = list(getattr(jit_fn, "arg_names", ()))
        amap = {arg_names[i]: sample_args[i] for i in range(min(len(arg_names), len(sample_args)))}
        prepacked_w = {pn: rfn(amap[pn]) for pn, rfn in art_w.repack_fns.items()}
    fn_w = art_w.prepare_launch(*sample_args, grid=g_w, prepacked=prepacked_w)
    fn_w()
    torch.cuda.synchronize()
    err_w = float(verify_fn())
    ms_w = bench_ms(fn_w, warmup=15, rep=60)
    tel_w = ptx_telemetry(art_w.compiled)

    sp_joint = nat_best["ms"] / ms_w
    lp_joint = {
        "ms": ms_w, "t_prep_ms": best_rec.t_prep_ms, "err": err_w,
        "tile": dict(best_rec.plan.tile), "stages": best_rec.plan.pipeline.num_stages,
        "warps": best_rec.plan.pipeline.num_warps, "tag": best_rec.plan.layout.tag,
        "warp_policies": {str(k): list(v) for k, v in best_rec.plan.layout.warp_policies.items()},
        "rewrites": [rw.get("kind") for rw in best_rec.plan.layout.rewrites],
        "repacks": sorted(art_w.repack_fns.keys()),
        "tel": tel_w,
        "funnel": {
            "measured": len(res.measured), "pruned_ptxas": res.pruned_by_ptxas, "dedup_ir": res.deduped_ir,
        },
    }
    print(f"  [Joint-Tuned] {'Best Native vs LayPipe-Gluon':<34s} | Nat={nat_best['ms']:7.4f}ms | LP-Gluon={ms_w:7.4f}ms | Speedup={sp_joint:5.3f}x")
    print(f"      Nat Best : tile={nat_best['tile']} s={nat_best['stages']} w={nat_best['warps']} | {fmt_tel(nat_best['tel'])}")
    print(f"      LP Best  : tile={lp_joint['tile']} s={lp_joint['stages']} w={lp_joint['warps']} | {fmt_tel(tel_w)} | wpol={lp_joint['warp_policies']} rws={lp_joint['rewrites']} rep={lp_joint['repacks']} t_prep={best_rec.t_prep_ms:.2f}ms")
    return {
        "name": name,
        "layout_only": lo_rows,
        "joint_native_best": nat_best,
        "joint_laypipe_gluon_best": lp_joint,
        "joint_speedup": sp_joint,
    }


# ===========================================================================
# 7 A100 Workloads
# ===========================================================================

def eval_marlin_int8() -> dict[str, Any]:
    torch.manual_seed(0)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
    return _eval_joint_workload(
        "1. Marlin W8A16 INT8 (1024x4096x4096)",
        marlin_int8_kernel, (X, Wq, S, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
        static_weights=("Wq_ptr", "S_ptr"),
        verify_fn=lambda: (Y - ref).abs().max().item(),
        layout_points=[
            {"label": "64x64x64 s3 w4", "tile": {"BM": 64, "BN": 64, "BK": 64}, "stages": 3, "warps": 4},
            {"label": "128x128x64 s3 w8", "tile": {"BM": 128, "BN": 128, "BK": 64}, "stages": 3, "warps": 8},
        ],
    )


def eval_llama3_int8() -> dict[str, Any]:
    torch.manual_seed(1)
    M, N, K = 256, 14336, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
    return _eval_joint_workload(
        "2. Llama3-70B FFN INT8 (256x14336x4096, non-pow2)",
        marlin_int8_kernel, (X, Wq, S, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
        static_weights=("Wq_ptr", "S_ptr"),
        verify_fn=lambda: (Y - ref).abs().max().item(),
        layout_points=[
            {"label": "64x64x64 s3 w4", "tile": {"BM": 64, "BN": 64, "BK": 64}, "stages": 3, "warps": 4},
            {"label": "128x128x64 s3 w8", "tile": {"BM": 128, "BN": 128, "BK": 64}, "stages": 3, "warps": 8},
        ],
    )


def eval_swiglu_int8() -> dict[str, Any]:
    torch.manual_seed(2)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (
        torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :]))
        * (X.float() @ (Wu.float() * Su.float()[None, :]))
    ).half()

    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
    return _eval_joint_workload(
        "3. W8A16 SwiGLU INT8 (1024x4096x4096)",
        swiglu_int8_kernel, (X, Wg, Wu, Sg, Su, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
        static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"),
        verify_fn=lambda: (Y - ref).abs().max().item(),
        max_stages=3,
        max_measure=28,
        layout_points=[
            {"label": "64x64x64 s3 w4", "tile": {"BM": 64, "BN": 64, "BK": 64}, "stages": 3, "warps": 4},
            {"label": "128x128x64 s2 w8", "tile": {"BM": 128, "BN": 128, "BK": 64}, "stages": 2, "warps": 8},
        ],
    )


def eval_gated_gemm() -> dict[str, Any]:
    torch.manual_seed(3)
    M, N, K = 2048, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.08
    G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.08
    W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.08
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = ((X.float() * G.float().t()) @ W.float()).half()

    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
    return _eval_joint_workload(
        "4. Gated GEMM FP16 (2048x4096x4096)",
        gated_gemm_kernel, (X, G, W, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
        static_weights=("G_ptr",),
        verify_fn=lambda: (Y - ref).abs().max().item(),
        layout_points=[
            {"label": "64x64x64 s3 w4", "tile": {"BM": 64, "BN": 64, "BK": 64}, "stages": 3, "warps": 4},
            {"label": "128x128x64 s3 w8", "tile": {"BM": 128, "BN": 128, "BK": 64}, "stages": 3, "warps": 8},
        ],
    )


def eval_two_gemm_transpose() -> dict[str, Any]:
    torch.manual_seed(4)
    B, STEPS, BM, BN, BK = 512, 16, 128, 128, 64
    A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.08
    Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.08
    D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.08
    Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
    # Compute reference on first 8 batches + full check via torch.matmul
    ref = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
    for s in range(STEPS):
        sm = torch.matmul(A[:, s].float(), Bm[:, s].float()).half().float()
        ref += torch.matmul(sm.transpose(-1, -2), D[:, s].float())
    ref = ref.half()

    tspace = {"num_warps": [4, 8]}
    tcfgs = [{"num_warps": 4}, {"num_warps": 8}]
    return _eval_joint_workload(
        "5. Two-GEMM Transpose FP16 (512x16, 128x128x64)",
        two_gemm_transpose_kernel, (A, Bm, D, Out),
        {"BM": BM, "BN": BN, "BK": BK, "STEPS": STEPS}, tspace, tcfgs,
        lambda _td: (B,),
        static_weights=(),
        verify_fn=lambda: (Out - ref).abs().max().item(),
        max_stages=3,
        layout_points=[
            {
                "label": "128x128x64 s2 w4", "tile": {}, "stages": 2, "warps": 4,
                "filter": lambda p: any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites),
            },
            {
                "label": "128x128x64 s2 w8", "tile": {}, "stages": 2, "warps": 8,
                "filter": lambda p: any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites),
            },
        ],
    )


def _eval_int8_fa_common(name: str, BH: int, Q_LEN: int, S_LEN: int, D_HD: int) -> dict[str, Any]:
    torch.manual_seed(5)
    scale_val = (1.0 / (D_HD ** 0.5)) * 1.44269504 * 0.01
    Q = torch.randint(-8, 8, (BH, Q_LEN, D_HD), dtype=torch.int8, device="cuda")
    K = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    V = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    VT = V.transpose(-1, -2).contiguous()
    O = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")
    O_ref = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")
    int8_fa_kernel[(Q_LEN // 64, BH)](
        Q, K, VT, O_ref, S_LEN, Q_LEN=Q_LEN, D=D_HD, BM=64, BN=64, SCALE_VAL=scale_val, num_stages=2, num_warps=4,
    )
    torch.cuda.synchronize()

    tspace = {"BN": [64, 128]}
    tcfgs = [{"BM": 64, "BN": 64}, {"BM": 64, "BN": 128}]
    return _eval_joint_workload(
        name,
        int8_fa_kernel, (Q, K, VT, O, S_LEN),
        {"Q_LEN": Q_LEN, "D": D_HD, "BM": 64, "BN": 64, "SCALE_VAL": scale_val},
        tspace, tcfgs,
        lambda td: (Q_LEN // td.get("BM", 64), BH),
        static_weights=("VT_ptr",),
        verify_fn=lambda: (O - O_ref).abs().max().item(),
        max_err_tol=0.25,
        max_stages=3,
        layout_points=[
            {
                "label": "BM64xBN64 s2 w4", "tile": {"BM": 64, "BN": 64}, "stages": 2, "warps": 4,
                "filter": lambda p: any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites)
                and any(c.prep_action for c in p.contracts.values()),
            },
            {
                "label": "BM64xBN128 s2 w4", "tile": {"BM": 64, "BN": 128}, "stages": 2, "warps": 4,
                "filter": lambda p: any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites)
                and any(c.prep_action for c in p.contracts.values()),
            },
        ],
    )


def eval_int8_fa_decode() -> dict[str, Any]:
    return _eval_int8_fa_common("6. INT8 FlashAttention GQA-Decode (B=16, H=64, S=4096, D=128)", 16, 64, 4096, 128)


def eval_int8_fa_prefill() -> dict[str, Any]:
    return _eval_int8_fa_common("7. INT8 FlashAttention Prefill (B=4, H=8, S=4096, D=128)", 32, 4096, 4096, 128)


WORKLOADS: dict[str, Callable[[], dict[str, Any]]] = {
    "marlin_int8": eval_marlin_int8,
    "llama3_int8": eval_llama3_int8,
    "swiglu_int8": eval_swiglu_int8,
    "gated_gemm": eval_gated_gemm,
    "two_gemm_transpose": eval_two_gemm_transpose,
    "int8_fa_decode": eval_int8_fa_decode,
    "int8_fa_prefill": eval_int8_fa_prefill,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, choices=list(WORKLOADS.keys()))
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    keys = args.only if args.only else list(WORKLOADS.keys())
    print("=" * 116)
    print(f"A100 SAME-BACKEND BENCHMARK: NATIVE TRITON vs LAYPIPE-GLUON | GPU: {torch.cuda.get_device_name(0)} | Triton {triton.__version__}")
    print("=" * 116)

    results = [WORKLOADS[k]() for k in keys]

    print("\n" + "=" * 116)
    print("SUMMARY TABLE — JOINT BEST-TUNED (NATIVE TRITON vs LAYPIPE-GLUON ON A100)")
    print("=" * 116)
    for r in results:
        nm = r["name"]
        jn = r["joint_native_best"]["ms"]
        jl = r["joint_laypipe_gluon_best"]["ms"]
        sp = r["joint_speedup"]
        print(f"  {nm:<56s} | Nat={jn:7.4f}ms | LP-Gluon={jl:7.4f}ms | Speedup={sp:5.3f}x")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON to {args.out}")


if __name__ == "__main__":
    main()
