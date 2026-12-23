"""Experiment 2: Joint Layout x Pipeline Necessity Ablation on A100-SXM4-80GB (TileLang & Triton).

Directly answers the core ablation question:
  "Once Layout conflicts are resolved, can simply handing the kernel to TileLang/Triton's native
   pipeline pass match full LayPipe joint optimization, or is joint Layout x Pipeline co-design necessary?"

Evaluates BOTH backends across 6 ablation arms:
  [TileLang Backend — 6 Workloads]
    1. Native-Best              : Strongest unmodified TileLang across (tile x stages 1..4 x warps)
    2. Pipeline-First           : Lock Native best (tile*, stages*, warps*), then sweep LayPipe layouts
    3. Layout-Only (s=2)        : Pick static 9D-minimal LayPipe layout Phi*, fixed default pipeline s=2
    4. Layout-First + NativePP  : Lock static-best LayPipe layout Phi*, delegate pipeline strictly to
                                  TileLang's native `PipelinePlanning` pass (`_rewrite_num_stages`, s=1..4)
    5. Alternating-CD           : 3-round alternating coordinate descent (L <-> P)
    6. LayPipe Full Joint       : Complete LayPipe joint optimization (Tile x Layout-Family x Conditional-Pipeline)
    + Explicit 2x2 Layout x Pipeline coupling matrix on Two-GEMM Transpose & Marlin INT8.

  [Triton / Gluon Backend — 6 Workloads]
    1. Native-Triton-Best       : Strongest unmodified @triton.jit across (tile x stages 1..4 x warps 4/8)
    2. Pipeline-First           : Lock Native best (tile*, stages*, warps*), sweep LayPipe-Gluon layouts
    3. Layout-Only (s=2)        : Pick static 9D-minimal LayPipe layout Phi*, fixed default pipeline s=2
    4a. Layout-First + StageSwp : Lock static-best single LayPipe layout Phi*, sweep s=1..4 only
    4b. Rewrite + NativeTrPP    : Apply LayPipe's offline HBM/algebraic rewrite (`G^T`, `N x K` weight,
                                  `gemm_transpose_dual`, `PairedK VT`) into standard `@triton.jit` and let
                                  Triton's NATIVE `make_ttgir` + native software pipeliner optimize it!
    5. LayPipe-Gluon Full Joint : Complete LayPipe-Gluon joint optimization (`tune_triton_kernel`).
"""

import argparse
import json
import math
import os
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
    resource_key,
    solve_graph_layouts,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
    lower_tilelang_layout_plan,
)
from laypipe.backends.tilelang.driver import _extract_tilelang_ledger, _substitute_tilelang_repacks
from laypipe.backends.tilelang.pipeline_lower import _rewrite_num_stages
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
    tune_triton_kernel,
)
from laypipe.runtime.repack import _pack_subbyte_last_dim, make_f2_axis_repacker

from benchmarks.exp1_e2e_strongest_baselines import (
    _tl_gated_pf,
    _tl_int8_fa_pf,
    _tl_marlin_pf,
    _tl_swiglu_pf,
    _tl_two_gemm_pf,
    _tr_marlin_nk_kernel,
    _tr_swiglu_nk_kernel,
    bench_ms,
    last_clock_mhz,
    tl_telemetry,
    tr_telemetry,
)
from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    int8_fa_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
    two_gemm_transpose_kernel,
)


def _is_all_g2s_tl(g: Any, lp: LayoutPlan) -> bool:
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


def _is_all_g2s_tr(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        src_n = g.nodes[g.edges[eid].src_op]
        if src_n.kind == "load" and src_n.loop_id is not None and len(src_n.shape) == 2 and c.scope == "reg":
            return False
    return True


# ===========================================================================
# PART 1: TILELANG 6-WAY ABLATION (incl. Layout-First + Native TileLang Pipeline Pass!)
# ===========================================================================

def _compile_tl_layout_with_native_pp(
    pf: Any, g: Any, lp: LayoutPlan, num_stages: int, static_weights: tuple[str, ...],
) -> tuple[Any, dict[str, Callable[[Any], Any]], dict[str, Any]]:
    """Apply ONLY LayPipe layout lowering, then delegate pipeline strictly to TileLang native PipelinePlanning!"""
    lay_pf, repack_fns = lower_tilelang_layout_plan(
        pf, g, lp, A100_SPEC, annotate_swizzle=True, lock_fragments=True,
    )
    nat_pp_pf = _rewrite_num_stages(lay_pf, num_stages)
    cfg = {"tl.disable_warp_specialized": True}
    compiled = tilelang.compile(nat_pp_pf, target=A100_SPEC.backend_target, pass_configs=cfg)
    cuda_src = compiled.get_kernel_source() if hasattr(compiled, "get_kernel_source") else ""
    led = _extract_tilelang_ledger(compiled, str(cuda_src), A100_SPEC, extract_ptx=True)

    class _WrapArt:
        kernel = compiled
        ledger = led

    return compiled, repack_fns, tl_telemetry(_WrapArt())


def _run_tl_ablation_workload(
    name: str,
    pf_factory: Callable[..., Any],
    tile_configs: list[dict[str, int]],
    sample_args: tuple[Any, ...],
    static_weights: tuple[str, ...],
    verify_fn: Callable[[], float],
    *,
    stages: tuple[int, ...] = (1, 2, 3, 4),
    max_err_tol: float = 0.25,
    extra_2x2: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"[Exp2 TileLang Ablation] {name}")
    print("=" * 116)

    pfs = {}
    graphs = {}
    layouts_by_tile = {}
    for idx, td in enumerate(tile_configs):
        pf = pf_factory(**td)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=A100_SPEC)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        g2s = sorted([p for p in lps if _is_all_g2s_tl(g, p)], key=lambda p: (resource_key(p), p.tag))
        pfs[idx] = pf
        graphs[idx] = g
        layouts_by_tile[idx] = g2s[:6] if g2s else lps[:4]

    eval_cache: dict[tuple[Any, ...], dict[str, Any] | None] = {}

    def _eval_lp_joint(tidx: int, lp: LayoutPlan, stg: int) -> dict[str, Any] | None:
        key = ("lp", tidx, lp.native_equivalent, lp.tag, stg)
        if key in eval_cache:
            return eval_cache[key]
        td = tile_configs[tidx]
        nw = td.get("threads", 128) // 32
        jp = JointPlan(td, lp, PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
        try:
            art = tl_lower_and_compile(pfs[tidx], jp, graph=graphs[tidx], static_weights=static_weights, arch=A100_SPEC, extract_ptx=True)
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                eval_cache[key] = None
                return None
            exec_args, _ = _substitute_tilelang_repacks(pfs[tidx], sample_args, art.repack_fns)
            art.kernel(*exec_args)
            torch.cuda.synchronize()
            err = float(verify_fn())
            if not math.isfinite(err) or err > max_err_tol:
                eval_cache[key] = None
                return None
            ms = bench_ms(lambda: art.kernel(*exec_args), warmup=40, rep=100)
            rec = {"ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "tile": dict(td), "stages": stg, "tag": lp.tag, "tel": tl_telemetry(art)}
            eval_cache[key] = rec
            return rec
        except Exception:
            eval_cache[key] = None
            return None

    def _eval_native_pp(tidx: int, lp: LayoutPlan, stg: int) -> dict[str, Any] | None:
        key = ("natpp", tidx, lp.tag, stg)
        if key in eval_cache:
            return eval_cache[key]
        try:
            compiled, rfns, tel = _compile_tl_layout_with_native_pp(pfs[tidx], graphs[tidx], lp, stg, static_weights)
            if tel["smem"] > A100_SPEC.smem_cap_bytes:
                eval_cache[key] = None
                return None
            exec_args, _ = _substitute_tilelang_repacks(pfs[tidx], sample_args, rfns)
            compiled(*exec_args)
            torch.cuda.synchronize()
            err = float(verify_fn())
            if not math.isfinite(err) or err > max_err_tol:
                eval_cache[key] = None
                return None
            ms = bench_ms(lambda: compiled(*exec_args), warmup=40, rep=100)
            rec = {"ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "tile": dict(tile_configs[tidx]), "stages": stg, "tag": lp.tag, "tel": tel}
            eval_cache[key] = rec
            return rec
        except Exception:
            eval_cache[key] = None
            return None

    # Arm 1: Native-Best
    nat_lp = LayoutPlan("native_equivalent", native_equivalent=True)
    nat_cands = []
    for tidx in range(len(tile_configs)):
        for stg in stages:
            r = _eval_lp_joint(tidx, nat_lp, stg)
            if r is not None:
                nat_cands.append((tidx, stg, r))
    nat_tidx, nat_stg, native_best = min(nat_cands, key=lambda x: x[2]["ms"])

    # Arm 2: Pipeline-First (lock Native best tile* & stages*, sweep LayPipe layouts)
    pf_best = dict(native_best)
    for lp in layouts_by_tile[nat_tidx]:
        r = _eval_lp_joint(nat_tidx, lp, nat_stg)
        if r is not None and r["ms"] < pf_best["ms"]:
            pf_best = r

    # Static-best LayPipe layout Phi* per tile (minimum 9D resource_key)
    static_best_lp = {tidx: layouts_by_tile[tidx][0] for tidx in range(len(tile_configs))}

    # Arm 3: Layout-Only (s=2 fixed default pipeline, static-best layout Phi* across tiles)
    lo_cands = [_eval_lp_joint(tidx, static_best_lp[tidx], 2) for tidx in range(len(tile_configs))]
    lo_valid = [r for r in lo_cands if r is not None]
    layout_only_s2 = min(lo_valid, key=lambda r: r["ms"]) if lo_valid else dict(native_best)

    # Arm 4a: Layout-First + Native TileLang Pipeline Pass (lock static-best Phi*, sweep s=1..4 with native PipelinePlanning)
    lf_natpp_cands = []
    for tidx in range(len(tile_configs)):
        for stg in stages:
            r = _eval_native_pp(tidx, static_best_lp[tidx], stg)
            if r is not None:
                lf_natpp_cands.append(r)
    lf_natpp_best = min(lf_natpp_cands, key=lambda r: r["ms"]) if lf_natpp_cands else dict(native_best)

    # Arm 4b: Best-Layout + Native TileLang Pipeline Pass (even if ALL layouts are tried, using ONLY native PipelinePlanning!)
    all_natpp_cands = list(lf_natpp_cands)
    for tidx in range(len(tile_configs)):
        for lp in layouts_by_tile[tidx][1:]:
            for stg in stages:
                r = _eval_native_pp(tidx, lp, stg)
                if r is not None:
                    all_natpp_cands.append(r)
    all_natpp_best = min(all_natpp_cands, key=lambda r: r["ms"]) if all_natpp_cands else dict(native_best)

    # Arm 5: Alternating CD (3 rounds starting from Native best tile/stages)
    cd_tidx, cd_stg = nat_tidx, nat_stg
    cd_lp = nat_lp
    cd_best = dict(native_best)
    for _ in range(3):
        # Fix (tidx, stg) -> optimize layout
        for lp in [nat_lp] + layouts_by_tile[cd_tidx]:
            r = _eval_lp_joint(cd_tidx, lp, cd_stg)
            if r is not None and r["ms"] < cd_best["ms"]:
                cd_best, cd_lp = r, lp
        # Fix layout (matching tag across tiles) -> optimize (tidx, stg)
        for tidx in range(len(tile_configs)):
            cand_lp = nat_lp if cd_lp.native_equivalent else next(
                (p for p in layouts_by_tile[tidx] if p.tag == cd_lp.tag), layouts_by_tile[tidx][0]
            )
            for stg in stages:
                r = _eval_lp_joint(tidx, cand_lp, stg)
                if r is not None and r["ms"] < cd_best["ms"]:
                    cd_best, cd_tidx, cd_stg, cd_lp = r, tidx, stg, cand_lp

    # Arm 6: LayPipe Full Joint (all tiles x all Pareto layouts x all stages with LayPipe conditional pipeline lowering)
    joint_best = dict(native_best)
    for tidx in range(len(tile_configs)):
        for lp in layouts_by_tile[tidx]:
            for stg in stages:
                r = _eval_lp_joint(tidx, lp, stg)
                if r is not None and r["ms"] < joint_best["ms"]:
                    joint_best = r

    # Optional explicit 2x2 matrix (s=2 vs s=3, Native vs LayPipe-Best, plus NativePP vs LayPipe-1G at s=2)
    matrix_2x2 = None
    if extra_2x2:
        matrix_2x2 = {}
        for tidx, td in enumerate(tile_configs):
            tlabel = "_".join(f"{k}{v}" for k, v in sorted(td.items()))
            lp0 = layouts_by_tile[tidx][0]
            matrix_2x2[tlabel] = {
                "nat_s2": _eval_lp_joint(tidx, nat_lp, 2),
                "nat_s3": _eval_lp_joint(tidx, nat_lp, 3) if 3 in stages else None,
                "lp_natpp_s2": _eval_native_pp(tidx, lp0, 2),
                "lp_natpp_s3": _eval_native_pp(tidx, lp0, 3) if 3 in stages else None,
                "lp_joint_s2": _eval_lp_joint(tidx, lp0, 2),
                "lp_joint_s3": _eval_lp_joint(tidx, lp0, 3) if 3 in stages else None,
            }

    for lbl, r in [
        ("1. Native-Best              ", native_best),
        ("2. Pipeline-First           ", pf_best),
        ("3. Layout-Only (s=2)        ", layout_only_s2),
        ("4a. Layout-First + NativePP ", lf_natpp_best),
        ("4b. AllLayouts + NativePP   ", all_natpp_best),
        ("5. Alternating-CD           ", cd_best),
        ("6. LayPipe Full Joint       ", joint_best),
    ]:
        sp = native_best["ms"] / r["ms"]
        print(f"  {lbl}: {r['ms']:7.4f}ms ({sp:5.3f}x) | {r['tile']} s={r['stages']} | sp={r['tel']['spill']}B smem={r['tel']['smem']}B cta={r['tel']['cta']}")

    return {
        "backend": "tilelang", "name": name,
        "native_best": native_best,
        "pipeline_first": pf_best,
        "layout_only_s2": layout_only_s2,
        "layout_first_native_pp": lf_natpp_best,
        "all_layouts_native_pp": all_natpp_best,
        "alternating_cd": cd_best,
        "laypipe_full_joint": joint_best,
        "matrix_2x2": matrix_2x2,
    }


def run_tl_ablations(keys: list[str] | None = None) -> list[dict[str, Any]]:
    want = set(keys) if keys else {"marlin_int8", "marlin_w4a16", "swiglu_int8", "gated_gemm", "two_gemm", "int8_fa"}
    out = []
    tiles4 = [
        {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
        {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
    ]

    # 1. Marlin INT8
    torch.manual_seed(0)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    if "marlin_int8" in want:
        ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
        out.append(_run_tl_ablation_workload(
            "Marlin W8A16 INT8 (1024x4096x4096)",
            lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, "int8"),
            tiles4, (X, Wq, S, Y), ("Wq_t", "S_t"), lambda: (Y - ref).abs().max().item(), extra_2x2=True,
        ))

    # 2. Marlin W4A16
    if "marlin_w4a16" in want:
        wq_raw = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
        Wq4 = _pack_subbyte_last_dim(wq_raw, 4)
        ref4 = (X.float() @ (wq_raw.float() * S.float()[None, :])).half()
        out.append(_run_tl_ablation_workload(
            "Marlin W4A16 UINT4 (1024x4096x4096)",
            lambda BM, BN, BK, threads: _tl_marlin_pf(M, N, K, BM, BN, BK, threads, "uint4"),
            tiles4, (X, Wq4, S, Y), ("Wq_t", "S_t"), lambda: (Y - ref4).abs().max().item(),
        ))

    # 3. SwiGLU INT8
    if "swiglu_int8" in want:
        torch.manual_seed(2)
        X2 = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
        Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
        ref_sw = (torch.nn.functional.silu(X2.float() @ (Wg.float() * Sg.float()[None, :])) * (X2.float() @ (Wu.float() * Su.float()[None, :]))).half()
        out.append(_run_tl_ablation_workload(
            "W8A16 SwiGLU INT8 (1024x4096x4096)",
            lambda BM, BN, BK, threads: _tl_swiglu_pf(M, N, K, BM, BN, BK, threads),
            tiles4, (X2, Wg, Sg, Wu, Su, Y), ("Wg_t", "Wu_t", "Sg_t", "Su_t"),
            lambda: (Y - ref_sw).abs().max().item(), stages=(1, 2, 3),
        ))

    # 4. Gated GEMM FP16
    if "gated_gemm" in want:
        torch.manual_seed(3)
        Mg, Ng, Kg = 2048, 4096, 4096
        Xg = torch.randn((Mg, Kg), dtype=torch.float16, device="cuda") * 0.08
        Gg = torch.randn((Kg, Mg), dtype=torch.float16, device="cuda") * 0.08
        Wg_f = torch.randn((Kg, Ng), dtype=torch.float16, device="cuda") * 0.08
        Yg = torch.empty((Mg, Ng), dtype=torch.float16, device="cuda")
        ref_g = ((Xg.float() * Gg.float().t()) @ Wg_f.float()).half()
        out.append(_run_tl_ablation_workload(
            "Gated GEMM FP16 (2048x4096x4096)",
            lambda BM, BN, BK, threads: _tl_gated_pf(Mg, Ng, Kg, BM, BN, BK, threads),
            tiles4, (Xg, Gg, Wg_f, Yg), ("G_t",), lambda: (Yg - ref_g).abs().max().item(),
        ))

    # 5. Two-GEMM Transpose FP16 (classic 2x2 register-spill & SMEM-cliff workload!)
    if "two_gemm" in want:
        torch.manual_seed(4)
        B, STEPS, BM, BN, BK = 512, 16, 128, 128, 64
        A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.08
        Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.08
        D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.08
        Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
        ref_2g = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
        for s in range(STEPS):
            sm = torch.matmul(A[:, s].float(), Bm[:, s].float()).half().float()
            ref_2g += torch.matmul(sm.transpose(-1, -2), D[:, s].float())
        ref_2g = ref_2g.half()
        out.append(_run_tl_ablation_workload(
            "Two-GEMM Transpose FP16 (512x16, 128x128x64)",
            lambda threads: _tl_two_gemm_pf(B, STEPS, BM, BN, BK, threads),
            [{"threads": 128}, {"threads": 256}], (A, Bm, D, Out), (),
            lambda: (Out - ref_2g).abs().max().item(), stages=(1, 2, 3), extra_2x2=True,
        ))

    # 6. INT8 FlashAttention
    if "int8_fa" in want:
        torch.manual_seed(5)
        Bf, Hf, Sf, Df = 16, 64, 4096, 128
        scale_val = (1.0 / (Df ** 0.5)) * 1.44269504 * 0.01
        Q = torch.randint(-8, 8, (Bf, Hf, Df), dtype=torch.int8, device="cuda")
        Kf = torch.randint(-8, 8, (Bf, Sf, Df), dtype=torch.int8, device="cuda")
        Vf = torch.randint(-8, 8, (Bf, Sf, Df), dtype=torch.int8, device="cuda")
        VT = Vf.transpose(-1, -2).contiguous()
        Of = torch.empty((Bf, Hf, Df), dtype=torch.float16, device="cuda")
        ref_art = tl_lower_and_compile(
            _tl_int8_fa_pf(Bf, Hf, Sf, Df, 64, 64, 128, scale_val),
            JointPlan({}, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)),
            arch=A100_SPEC,
        )
        O_ref = torch.empty_like(Of)
        ref_art.kernel(Q, Kf, VT, O_ref)
        torch.cuda.synchronize()
        out.append(_run_tl_ablation_workload(
            "INT8 FlashAttention (B=16, H=64, S=4096, D=128)",
            lambda BM, BN, threads: _tl_int8_fa_pf(Bf, Hf, Sf, Df, BM, BN, threads, scale_val),
            [{"BM": 64, "BN": 64, "threads": 128}, {"BM": 64, "BN": 128, "threads": 128}],
            (Q, Kf, VT, Of), ("VT_t",), lambda: (Of - O_ref).abs().max().item(), stages=(1, 2, 3, 4),
        ))
    return out


# ===========================================================================
# PART 2: TRITON 6-WAY ABLATION (incl. Offline-Rewrite + Native Triton Pipeline Pass!)
# ===========================================================================

@triton.jit
def _tr_gated_prepacked_gt_kernel(
    X_ptr, GT_ptr, W_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Counterfactual Arm 4b: G^T pre-transposed offline, lowered strictly by Native Triton + Native Pipeline Pass!"""
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        gt = tl.load(GT_ptr + pm[:, None] * K + pk[None, :])
        w = tl.load(W_ptr + pk[:, None] * N + pn[None, :])
        acc = tl.dot(x * gt, w, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _tr_two_gemm_dual_native_kernel(
    A_ptr, B_ptr, D_ptr, Out_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr,
):
    """Counterfactual Arm 4b: Algebraic `gemm_transpose_dual` S^T = B^T @ A^T fed to Native Triton + Native Pipeline Pass!"""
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
        st_mat = tl.dot(tl.trans(b), tl.trans(a)).to(tl.float16)
        acc = tl.dot(st_mat, d, acc=acc)
    tl.store(Out_ptr + bid * BM * BN + offs_m[:, None] * BN + offs_n[None, :], acc.to(tl.float16))


def _run_tr_ablation_workload(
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
    rewrite_native_pp: tuple[str, Any, tuple[Any, ...]] | None = None,
    stages: tuple[int, ...] = (1, 2, 3, 4),
    warps: tuple[int, ...] = (4, 8),
    max_err_tol: float = 0.25,
) -> dict[str, Any]:
    print("\n" + "=" * 116)
    print(f"[Exp2 Triton Ablation] {name}")
    print("=" * 116)

    def _sweep_native(fn_j: Any, s_args: tuple[Any, ...]) -> dict[str, Any]:
        best = None
        for td in tile_cfgs:
            ce = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
            g_t = grid_fn(td)
            w_opts = (int(td["num_warps"]),) if "num_warps" in td else warps
            for nw in w_opts:
                for ns in stages:
                    jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=ns, num_warps=nw, warp_specialize=False))
                    try:
                        art = tr_lower_and_compile(fn_j, jp, sample_args=s_args, constexprs=ce, grid=g_t, arch=A100_SPEC)
                        if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                            continue
                        fn = art.prepare_launch(*s_args, grid=g_t)
                        fn(); torch.cuda.synchronize()
                        err = float(verify_fn())
                        if not math.isfinite(err) or err > max_err_tol:
                            continue
                        ms = bench_ms(fn, warmup=40, rep=100)
                        if best is None or ms < best["ms"]:
                            best = {"ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "tile": dict(td), "stages": ns, "warps": nw, "tel": tr_telemetry(art.compiled)}
                    except Exception:
                        continue
        assert best is not None
        return best

    gluon_cache: dict[tuple[Any, ...], dict[str, Any] | None] = {}

    def _eval_gluon(td: dict[str, int], g: Any, lp: LayoutPlan, ns: int, nw: int) -> dict[str, Any] | None:
        ck = (tuple(sorted(td.items())), lp.tag, ns, nw)
        if ck in gluon_cache:
            return gluon_cache[ck]
        ce = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
        g_t = grid_fn(td)
        jp = JointPlan(td, lp, PipelinePlan(num_stages=ns, num_warps=nw, warp_specialize=False))
        try:
            art = tr_lower_and_compile(jit_fn, jp, graph=g, sample_args=sample_args, constexprs=ce, grid=g_t, static_weights=static_weights, arch=A100_SPEC)
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                gluon_cache[ck] = None
                return None
            pre = {}
            if art.repack_fns:
                anames = list(getattr(jit_fn, "arg_names", ()))
                amap = {anames[i]: sample_args[i] for i in range(min(len(anames), len(sample_args)))}
                pre = {pn: rfn(amap[pn]) for pn, rfn in art.repack_fns.items()}
            fn = art.prepare_launch(*sample_args, grid=g_t, prepacked=pre)
            fn(); torch.cuda.synchronize()
            err = float(verify_fn())
            if not math.isfinite(err) or err > max_err_tol:
                gluon_cache[ck] = None
                return None
            ms = bench_ms(fn, warmup=40, rep=100)
            rec = {"ms": ms, "clk_mhz": last_clock_mhz(), "err": err, "tile": dict(td), "stages": ns, "warps": nw, "tag": lp.tag, "tel": tr_telemetry(art.compiled)}
            gluon_cache[ck] = rec
            return rec
        except Exception:
            gluon_cache[ck] = None
            return None

    # Arm 1: Native-Triton-Best
    native_best = _sweep_native(jit_fn, sample_args)

    # Extract per-tile graphs & Pareto layouts
    graphs_t = {}
    lps_t = {}
    for idx, td in enumerate(tile_cfgs):
        ce = {**base_ce, **{k: v for k, v in td.items() if k != "num_warps"}}
        nw0 = int(td["num_warps"]) if "num_warps" in td else (8 if td.get("BM", 64) >= 128 and td.get("BN", 64) >= 128 else 4)
        g = tr_extract_graph(jit_fn, sample_args, ce, static_weights=static_weights, arch=A100_SPEC, grid=grid_fn(td), num_warps=nw0)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        g2s = sorted([p for p in lps if _is_all_g2s_tr(g, p)], key=lambda p: (resource_key(p), p.tag))
        graphs_t[idx] = g
        lps_t[idx] = g2s[:6] if g2s else lps[:4]

    # Arm 2: Pipeline-First (lock Native best tile*, stages*, warps*, sweep LayPipe-Gluon layouts)
    nat_idx = next((i for i, td in enumerate(tile_cfgs) if td == native_best["tile"]), 0)
    pf_best = dict(native_best)
    for lp in lps_t[nat_idx]:
        r = _eval_gluon(tile_cfgs[nat_idx], graphs_t[nat_idx], lp, native_best["stages"], native_best["warps"])
        if r is not None and r["ms"] < pf_best["ms"]:
            pf_best = r

    # Arm 3: Layout-Only (s=2 fixed default, static-best layout Phi* = lps_t[i][0])
    lo_cands = []
    for idx, td in enumerate(tile_cfgs):
        nw0 = int(td["num_warps"]) if "num_warps" in td else (8 if td.get("BM", 64) >= 128 and td.get("BN", 64) >= 128 else 4)
        r = _eval_gluon(td, graphs_t[idx], lps_t[idx][0], 2, nw0)
        if r is not None:
            lo_cands.append(r)
    lo_best = min(lo_cands, key=lambda r: r["ms"]) if lo_cands else dict(native_best)

    # Arm 4a: Layout-First Static + Stage-Sweep (lock static-best single layout Phi*, sweep s=1..4 & warps)
    lf_cands = []
    for idx, td in enumerate(tile_cfgs):
        w_opts = (int(td["num_warps"]),) if "num_warps" in td else warps
        for nw in w_opts:
            for ns in stages:
                r = _eval_gluon(td, graphs_t[idx], lps_t[idx][0], ns, nw)
                if r is not None:
                    lf_cands.append(r)
    lf_static_best = min(lf_cands, key=lambda r: r["ms"]) if lf_cands else dict(native_best)

    # Arm 4b: Counterfactual Offline-Rewrite + Native Triton `make_ttgir` & Native Pipeline Pass!
    if rewrite_native_pp is not None:
        rw_lbl, rw_fn, rw_args = rewrite_native_pp
        rw_natpp_best = _sweep_native(rw_fn, rw_args)
        rw_natpp_best["rewrite_label"] = rw_lbl
    else:
        rw_natpp_best = None

    # Arm 5: LayPipe-Gluon Full Joint (all tiles x all Pareto layouts x stages x warps, shared eval cache!)
    joint_best = dict(native_best)
    for idx, td in enumerate(tile_cfgs):
        w_opts = (int(td["num_warps"]),) if "num_warps" in td else warps
        for lp in lps_t[idx]:
            for nw in w_opts:
                for ns in stages:
                    r = _eval_gluon(td, graphs_t[idx], lp, ns, nw)
                    if r is not None and r["ms"] < joint_best["ms"]:
                        joint_best = r

    rows_print = [
        ("1. Native-Triton-Best        ", native_best),
        ("2. Pipeline-First            ", pf_best),
        ("3. Layout-Only (s=2)         ", lo_best),
        ("4a. Layout-First + StageSwp  ", lf_static_best),
    ]
    if rw_natpp_best is not None:
        rows_print.append((f"4b. Rewrite+NativeTrPP({rw_natpp_best['rewrite_label'][:6]})", rw_natpp_best))
    rows_print.append(("5. LayPipe-Gluon Full Joint  ", joint_best))
    for lbl, r in rows_print:
        sp = native_best["ms"] / r["ms"]
        print(f"  {lbl}: {r['ms']:7.4f}ms ({sp:5.3f}x) | {r['tile']} s={r['stages']} w={r['warps']} | sp={r['tel']['spill']}B smem={r['tel']['smem']}B ldu8={r['tel']['ldu8_16']} sts={r['tel']['sts']}")

    return {
        "backend": "triton", "name": name,
        "native_best": native_best,
        "pipeline_first": pf_best,
        "layout_only_s2": lo_best,
        "layout_first_stage_sweep": lf_static_best,
        "rewrite_native_triton_pp": rw_natpp_best,
        "laypipe_full_joint": joint_best,
    }


def run_tr_ablations() -> list[dict[str, Any]]:
    out = []
    tspace = {"BM": [64, 128], "BN": [64, 128]}
    tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]

    # 1. Marlin INT8
    torch.manual_seed(0)
    M, N, K = 1024, 4096, 4096
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wq_nk = Wq.t().contiguous()
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
    out.append(_run_tr_ablation_workload(
        "Marlin W8A16 INT8 (1024x4096x4096)", marlin_int8_kernel, (X, Wq, S, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)), ("Wq_ptr", "S_ptr"),
        lambda: (Y - ref).abs().max().item(),
        rewrite_native_pp=("Wq_NK", _tr_marlin_nk_kernel, (X, Wq_nk, S, Y, M, N, K)),
    ))

    # 2. Llama3-70B FFN INT8
    torch.manual_seed(1)
    Ml, Nl, Kl = 256, 14336, 4096
    Xl = torch.randn((Ml, Kl), dtype=torch.float16, device="cuda") * 0.04
    Wql = torch.randint(-8, 8, (Kl, Nl), dtype=torch.int8, device="cuda")
    Wql_nk = Wql.t().contiguous()
    Sl = torch.rand((Nl,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Yl = torch.empty((Ml, Nl), dtype=torch.float16, device="cuda")
    refl = (Xl.float() @ (Wql.float() * Sl.float()[None, :])).half()
    out.append(_run_tr_ablation_workload(
        "Llama3-70B FFN INT8 (256x14336x4096)", marlin_int8_kernel, (Xl, Wql, Sl, Yl, Ml, Nl, Kl),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (Ml // td.get("BM", 64), Nl // td.get("BN", 64)), ("Wq_ptr", "S_ptr"),
        lambda: (Yl - refl).abs().max().item(),
        rewrite_native_pp=("Wq_NK", _tr_marlin_nk_kernel, (Xl, Wql_nk, Sl, Yl, Ml, Nl, Kl)),
    ))

    # 3. SwiGLU INT8
    torch.manual_seed(2)
    Xs = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.02
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wg_nk, Wu_nk = Wg.t().contiguous(), Wu.t().contiguous()
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.05 + 0.02
    ref_sw = (torch.nn.functional.silu(Xs.float() @ (Wg.float() * Sg.float()[None, :])) * (Xs.float() @ (Wu.float() * Su.float()[None, :]))).half()
    out.append(_run_tr_ablation_workload(
        "W8A16 SwiGLU INT8 (1024x4096x4096)", swiglu_int8_kernel, (Xs, Wg, Wu, Sg, Su, Y, M, N, K),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)), ("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"),
        lambda: (Y - ref_sw).abs().max().item(),
        rewrite_native_pp=("Wgu_NK", _tr_swiglu_nk_kernel, (Xs, Wg_nk, Wu_nk, Sg, Su, Y, M, N, K)),
        stages=(1, 2, 3),
    ))

    # 4. Gated GEMM FP16 (offline pre-transposed G^T fed directly to Native Triton Pipeline Pass!)
    torch.manual_seed(3)
    Mg, Ng, Kg = 2048, 4096, 4096
    Xg = torch.randn((Mg, Kg), dtype=torch.float16, device="cuda") * 0.08
    Gg = torch.randn((Kg, Mg), dtype=torch.float16, device="cuda") * 0.08
    GT = Gg.t().contiguous()
    Wg_f = torch.randn((Kg, Ng), dtype=torch.float16, device="cuda") * 0.08
    Yg = torch.empty((Mg, Ng), dtype=torch.float16, device="cuda")
    ref_g = ((Xg.float() * GT.float()) @ Wg_f.float()).half()
    out.append(_run_tr_ablation_workload(
        "Gated GEMM FP16 (2048x4096x4096)", gated_gemm_kernel, (Xg, Gg, Wg_f, Yg, Mg, Ng, Kg),
        {"BM": 64, "BN": 64, "BK": 64}, tspace, tcfgs,
        lambda td: (Mg // td.get("BM", 64), Ng // td.get("BN", 64)), ("G_ptr",),
        lambda: (Yg - ref_g).abs().max().item(),
        rewrite_native_pp=("GT_Pre", _tr_gated_prepacked_gt_kernel, (Xg, GT, Wg_f, Yg, Mg, Ng, Kg)),
    ))

    # 5. Two-GEMM Transpose FP16 (algebraic gemm_transpose_dual fed to Native Triton Pipeline Pass!)
    torch.manual_seed(4)
    B, STEPS, BM, BN, BK = 512, 16, 128, 128, 64
    A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.08
    Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.08
    D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.08
    Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
    ref_2g = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
    for s in range(STEPS):
        sm = torch.matmul(A[:, s].float(), Bm[:, s].float()).half().float()
        ref_2g += torch.matmul(sm.transpose(-1, -2), D[:, s].float())
    ref_2g = ref_2g.half()
    out.append(_run_tr_ablation_workload(
        "Two-GEMM Transpose FP16 (512x16, 128x128x64)", two_gemm_transpose_kernel, (A, Bm, D, Out),
        {"BM": BM, "BN": BN, "BK": BK, "STEPS": STEPS},
        {"num_warps": [4, 8]}, [{"num_warps": 4}, {"num_warps": 8}],
        lambda _td: (B,), (), lambda: (Out - ref_2g).abs().max().item(),
        rewrite_native_pp=("DualT", _tr_two_gemm_dual_native_kernel, (A, Bm, D, Out)),
        stages=(1, 2, 3),
    ))

    # 6. INT8 FlashAttention Prefill
    torch.manual_seed(5)
    BH, Q_LEN, S_LEN, D_HD = 32, 4096, 4096, 128
    scale_val = (1.0 / (D_HD ** 0.5)) * 1.44269504 * 0.01
    Q = torch.randint(-8, 8, (BH, Q_LEN, D_HD), dtype=torch.int8, device="cuda")
    Kf = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    Vf = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    VT = Vf.transpose(-1, -2).contiguous()
    Of = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")
    O_ref = torch.empty_like(Of)
    int8_fa_kernel[(Q_LEN // 64, BH)](Q, Kf, VT, O_ref, S_LEN, Q_LEN=Q_LEN, D=D_HD, BM=64, BN=64, SCALE_VAL=scale_val, num_stages=2, num_warps=4)
    torch.cuda.synchronize()
    out.append(_run_tr_ablation_workload(
        "INT8 FlashAttention Prefill (B=4, H=8, S=4096, D=128)", int8_fa_kernel, (Q, Kf, VT, Of, S_LEN),
        {"Q_LEN": Q_LEN, "D": D_HD, "BM": 64, "BN": 64, "SCALE_VAL": scale_val},
        {"BN": [64, 128]}, [{"BM": 64, "BN": 64}, {"BM": 64, "BN": 128}],
        lambda td: (Q_LEN // td.get("BM", 64), BH), ("VT_ptr",),
        lambda: (Of - O_ref).abs().max().item(), stages=(1, 2, 3),
    ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tilelang", "triton"], required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res = run_tl_ablations(args.only) if args.backend == "tilelang" else run_tr_ablations()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {len(res)} ablation records to {args.out}")


if __name__ == "__main__":
    main()
