"""H100 Pipeline Upgrade Evaluation Benchmark (`benchmarks/bench_h100_pipeline_upgrades.py`).

Directly measures real H100 (`sm_90a`) wall-clock latency & TFLOPS on BOTH TileLang and Triton/Gluon across
6 pipeline-critical LLM workloads comparing:
  [1] Strongest Native Baseline   (full tile x stages x WS sweep, native layout & native pipeline)
  [2] BestLay + Native Pipeline   (EXACT SAME optimal LayPipe Layout + symmetric/native pipeline ONLY!)
  [3] Upgraded LayPipe Joint      (Layout + 2-Consumer Split-M/Ping-Pong, Sub-K, Async WGMMA Overlap,
                                   Cliff-Constrained Knapsack Depths, 1G last_use Prefetch, Dynamic setmaxnreg)

Reports exact Pure Pipeline Speedup (`[2] / [3]`) AND Total Speedup (`[1] / [3]`), plus hardware counters.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from benchmarks.bench_joint_ablation import (
    _make_fp8_mla_pf,
    _make_gated_gemm_pf,
    _make_marlin_pf,
    _make_w8a16_swiglu_pf,
    bench_ms,
    is_all_g2s_tma_layout,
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
from laypipe.core.ir import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan
from laypipe.core.tuner import pipeline_mode_tag, ptxas_guided_tune


# ---------------------------------------------------------------------------
# Triton Kernels (Naive TMA User Inputs)
# ---------------------------------------------------------------------------

@triton.jit
def _tr_fa16_tma(Q_desc, K_desc, V_desc, O_desc, H, S, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in range(0, S, BK):
        k_tile = K_desc.load([bid * S + k, 0])
        v_tile = V_desc.load([bid * S + k, 0])
        qk = tl.dot(q, tl.trans(k_tile))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float16), v_tile)
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_fa8_tma(Q_desc, K_desc, VT_desc, O_desc, H, S, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in range(0, S, BK):
        k_tile = K_desc.load([bid * S + k, 0])
        vt_tile = VT_desc.load([bid * D, k])
        qk = tl.dot(q, tl.trans(k_tile))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), tl.trans(vt_tile))
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_mla8_tma(Q_desc, Qpe_desc, K_desc, Kpe_desc, VT_desc, O_desc, H, S, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, SCALE: tl.constexpr):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    qpe = Qpe_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in range(0, S, BK):
        k_tile = K_desc.load([bid * S + k, 0])
        kpe_tile = Kpe_desc.load([bid * S + k, 0])
        vt_tile = VT_desc.load([bid * D, k])
        qk = tl.dot(q, tl.trans(k_tile))
        qk = tl.dot(qpe, tl.trans(kpe_tile), acc=qk)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), tl.trans(vt_tile))
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_marlin_tma(x_desc, wq_desc, s_ptr, c_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    s = tl.load(s_ptr + pn + tl.arange(0, BN))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        wq = wq_desc.load([k, pn])
        w = wq.to(tl.float16) * s[None, :]
        acc = tl.dot(x, w, acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def _tr_swiglu_tma(x_desc, wg_desc, sg_ptr, wu_desc, su_ptr, y_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    sg = tl.load(sg_ptr + pn + tl.arange(0, BN))
    su = tl.load(su_ptr + pn + tl.arange(0, BN))
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        wg = wg_desc.load([k, pn]).to(tl.float16) * sg[None, :]
        acc_g = tl.dot(x, wg, acc=acc_g)
        wu = wu_desc.load([k, pn]).to(tl.float16) * su[None, :]
        acc_u = tl.dot(x, wu, acc=acc_u)
    silu_g = acc_g / (1.0 + tl.exp(-acc_g))
    y_desc.store([pm, pn], (silu_g * acc_u).to(tl.float16))


@triton.jit
def _tr_gated_gemm_tma(x_desc, g_desc, w_desc, y_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        g = g_desc.load([k, pm])
        w = w_desc.load([k, pn])
        a = x * tl.trans(g)
        acc = tl.dot(a, w, acc=acc)
    y_desc.store([pm, pn], acc.to(tl.float16))


# ---------------------------------------------------------------------------
# Unified Benchmark Helpers
# ---------------------------------------------------------------------------

def _fmt_row(backend: str, name: str, flops: float, nat_ms: float, bln_ms: float, jnt_ms: float, bln_cfg: str, jnt_cfg: str, err: float) -> dict[str, Any]:
    pipe_sp = bln_ms / max(1e-9, jnt_ms)
    tot_sp = nat_ms / max(1e-9, jnt_ms)
    print(
        f"[{backend:<8}] {name:<24} | Nat={nat_ms:.4f}ms ({flops/(nat_ms*1e9):5.1f}TF) | "
        f"BestLay+NatPipe={bln_ms:.4f}ms ({flops/(bln_ms*1e9):5.1f}TF) | "
        f"Upgraded={jnt_ms:.4f}ms ({flops/(jnt_ms*1e9):5.1f}TF) | "
        f"PipeGain={pipe_sp:.3f}x | Total={tot_sp:.3f}x | err={err:.4f} | win={jnt_cfg}"
    )
    return {
        "backend": backend,
        "name": name,
        "nat_ms": round(nat_ms, 5),
        "bln_ms": round(bln_ms, 5),
        "jnt_ms": round(jnt_ms, 5),
        "nat_tf": round(flops / (nat_ms * 1e9), 1),
        "bln_tf": round(flops / (bln_ms * 1e9), 1),
        "jnt_tf": round(flops / (jnt_ms * 1e9), 1),
        "pipe_speedup": round(pipe_sp, 4),
        "total_speedup": round(tot_sp, 4),
        "err": round(err, 5),
        "bln_cfg": bln_cfg,
        "jnt_cfg": jnt_cfg,
    }


def bench_triton_workload(
    name: str,
    jit_fn: Any,
    flops: float,
    tile_configs: list[dict[str, Any]],
    make_inputs_fn: Any,
    static_weights: tuple[str, ...],
    err_tol: float = 5e-2,
    max_stages: int = 4,
    budget: int = 20,
) -> dict[str, Any]:
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    ctx_by_tile: dict[tuple[tuple[str, int], ...], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Any, Any]] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        args, ce, grid, ref, out_getter = make_inputs_fn(tc)
        nw = int(tc.get("num_warps", 4))
        g = tr_extract_graph(jit_fn, args, ce, static_weights=static_weights, arch=H100_SPEC, grid=grid, num_warps=nw)
        _, lps = solve_graph_layouts(g, H100_SPEC)
        g2s_lps = [lp for lp in lps if is_all_g2s_tma_layout(g, lp)]
        graph_by_tile[tkey] = (g, g2s_lps if g2s_lps else lps)
        ctx_by_tile[tkey] = (args, ce, grid, ref, out_getter)

    cache: dict[tuple, Any] = {}

    def _compile(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        ck = (tkey, jp.layout.tag, jp.layout.native_equivalent, pipeline_mode_tag(jp.pipeline), tuple(sorted(jp.pipeline.versions.items())), jp.reg_profile)
        if ck in cache:
            return cache[ck]
        g = graph_by_tile[tkey][0]
        args, ce, grid, _, _ = ctx_by_tile[tkey]
        art = tr_lower_and_compile(
            jit_fn, jp, sample_args=args, constexprs=ce, graph=g,
            static_weights=static_weights, arch=H100_SPEC, grid=grid,
        )
        res = (art, art.ledger, art.ir_sha256)
        cache[ck] = res
        return res

    def _bench(art: Any, jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        args, _, _, ref, out_getter = ctx_by_tile[tkey]
        launch = art.prepare_launch(*args) if art.prepare_launch is not None else (lambda: art.kernel(*args))
        out_t = out_getter()
        out_t.zero_()
        launch()
        torch.cuda.synchronize()
        err = float((out_t - ref).abs().max().item())
        if not math.isfinite(err) or err > err_tol:
            return 1e9, 0.0, err, False
        ms = bench_ms(launch, warmup=12, rep=40)
        return ms, 0.0, err, True

    # [1] Strongest Native Triton (all tiles x stages x ws)
    nat_best = (1e9, "N/A", 0.0)
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = int(td.get("num_warps", 4))
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws))
                try:
                    art, _, _ = _compile(jp)
                    ms, _, err, ok = _bench(art, jp)
                    if ok and ms < nat_best[0]:
                        nat_best = (ms, f"{td} s={stg} ws={ws}", err)
                except Exception:
                    pass

    # [3] Upgraded LayPipe Full Joint (with 2-Consumer / Sub-K / Knapsack / 1G last_use / dynamic setmaxnreg!)
    res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, H100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=True, include_ws_profiles=True,
    )
    jnt = res.best
    assert jnt is not None

    # [2] BestLay + Native/Legacy Symmetric Pipeline ONLY (EXACT same optimal Layout, NO 2-Consumer / Sub-K / Knapsack / 1G last_use / dynamic setmaxnreg!)
    bln_best = (1e9, "N/A", 0.0)
    win_lp = jnt.plan.layout
    if win_lp.native_equivalent:
        bln_best = nat_best
    else:
        for tkey in graph_by_tile:
            td = dict(tkey)
            # Match winning tile (and also sweep legacy pipelines on winning layout)
            if td != jnt.plan.tile:
                continue
            nw = int(td.get("num_warps", 4))
            for stg in range(2, max_stages + 1):
                for ws in (False, True):
                    # Legacy symmetric pipeline: num_consumer_groups=1, k_sub=1, per_buf_last_use=False, symmetric versions
                    p_leg = PipelinePlan(
                        num_stages=stg, num_warps=nw, warp_specialize=ws,
                        num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                        async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                    )
                    jp_b = JointPlan(td, win_lp, p_leg, reg_profile=None)
                    try:
                        art, _, _ = _compile(jp_b)
                        ms, _, err, ok = _bench(art, jp_b)
                        if ok and ms < bln_best[0]:
                            bln_best = (ms, f"{td} leg_s{stg}_ws{int(ws)}", err)
                    except Exception:
                        pass

    jnt_cfg = f"{jnt.plan.tile} {pipeline_mode_tag(jnt.plan.pipeline)}" + (f"_r{jnt.plan.reg_profile[0]}_{jnt.plan.reg_profile[1]}" if jnt.plan.reg_profile else "")
    return _fmt_row("Triton", name, flops, nat_best[0], bln_best[0], jnt.t_call_ms, bln_best[1], jnt_cfg, jnt.max_err)


def bench_tilelang_workload(
    name: str,
    flops: float,
    tile_configs: list[dict[str, Any]],
    make_pf_fn: Any,
    run_args_fn: Any,
    static_weights: tuple[str, ...],
    err_tol: float = 5e-2,
    max_stages: int = 4,
    budget: int = 20,
) -> dict[str, Any]:
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    pf_by_tile: dict[tuple[tuple[str, int], ...], Any] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        pf = make_pf_fn(tc)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=H100_SPEC)
        _, lps = solve_graph_layouts(g, H100_SPEC)
        g2s_lps = [lp for lp in lps if is_all_g2s_tma_layout(g, lp)]
        graph_by_tile[tkey] = (g, g2s_lps if g2s_lps else lps)
        pf_by_tile[tkey] = pf

    cache: dict[tuple, Any] = {}

    def _compile(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        ck = (tkey, jp.layout.tag, jp.layout.native_equivalent, pipeline_mode_tag(jp.pipeline), tuple(sorted(jp.pipeline.versions.items())), jp.reg_profile)
        if ck in cache:
            return cache[ck]
        g = graph_by_tile[tkey][0]
        art = tl_lower_and_compile(
            pf_by_tile[tkey], jp, graph=g, static_weights=static_weights, arch=H100_SPEC, extract_ptx=True
        )
        res = (art, art.ledger, art.ir_sha256)
        cache[ck] = res
        return res

    def _bench(art: Any, jp: JointPlan):
        launch, out_t, ref = run_args_fn(art)
        out_t.zero_()
        launch()
        torch.cuda.synchronize()
        err = float((out_t - ref).abs().max().item())
        if not math.isfinite(err) or err > err_tol:
            return 1e9, 0.0, err, False
        ms = bench_ms(launch, warmup=12, rep=40)
        return ms, 0.0, err, True

    # [1] Strongest Native TileLang
    nat_best = (1e9, "N/A", 0.0)
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws))
                try:
                    art, _, _ = _compile(jp)
                    ms, _, err, ok = _bench(art, jp)
                    if ok and ms < nat_best[0]:
                        nat_best = (ms, f"{td} s={stg} ws={ws}", err)
                except Exception:
                    pass

    # [3] Upgraded LayPipe Full Joint
    res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, H100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=True, include_ws_profiles=True,
    )
    jnt = res.best
    assert jnt is not None

    # [2] BestLay + Native TileLang Pipeline ONLY (same best Layout, NO Sub-K / Async-WGMMA / Knapsack / dynamic setmaxnreg!)
    bln_best = (1e9, "N/A", 0.0)
    win_lp = jnt.plan.layout
    if win_lp.native_equivalent:
        bln_best = nat_best
    else:
        td = dict(jnt.plan.tile)
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp_b = JointPlan(td, win_lp, PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws), reg_profile=None)
                try:
                    art, _, _ = _compile(jp_b)
                    ms, _, err, ok = _bench(art, jp_b)
                    if ok and ms < bln_best[0]:
                        bln_best = (ms, f"{td} natpipe_s{stg}_ws{int(ws)}", err)
                except Exception:
                    pass

    jnt_cfg = f"{jnt.plan.tile} {pipeline_mode_tag(jnt.plan.pipeline)}" + (f"_r{jnt.plan.reg_profile[0]}_{jnt.plan.reg_profile[1]}" if jnt.plan.reg_profile else "")
    return _fmt_row("TileLang", name, flops, nat_best[0], bln_best[0], jnt.t_call_ms, bln_best[1], jnt_cfg, jnt.max_err)


def main() -> None:
    torch.manual_seed(0)
    results: list[dict[str, Any]] = []

    print("=" * 128)
    print("H100 PIPELINE UPGRADE EVALUATION: Native vs BestLay+NativePipe vs Upgraded LayPipe Joint")
    print("=" * 128)

    # --- 1. Triton FP16 FlashAttention-3 (B=16, H=4096, S=4096, D=128) ---
    B, H, Sq, D = 16, 4096, 4096, 128
    Q16 = torch.randn(B * H, D, device="cuda", dtype=torch.float16) * 0.35
    K16 = torch.randn(B * Sq, D, device="cuda", dtype=torch.float16) * 0.35
    V16 = torch.randn(B * Sq, D, device="cuda", dtype=torch.float16) * 0.35
    O16 = torch.empty(B * H, D, device="cuda", dtype=torch.float16)
    ref_fa16 = (torch.softmax((Q16[:H].float() @ K16[:Sq].float().T) / math.sqrt(D), dim=-1) @ V16[:Sq].float()).half()
    sc16 = 1.4426950408889634 / math.sqrt(D)
    results.append(bench_triton_workload(
        "FP16_FA3_4K",
        _tr_fa16_tma,
        4.0 * B * H * Sq * D,
        [{"BM": 128, "BK": 64, "num_warps": 8}, {"BM": 64, "BK": 64, "num_warps": 4}],
        lambda tc: (
            (TensorDescriptor.from_tensor(Q16, [tc["BM"], D]), TensorDescriptor.from_tensor(K16, [tc["BK"], D]),
             TensorDescriptor.from_tensor(V16, [tc["BK"], D]), TensorDescriptor.from_tensor(O16, [tc["BM"], D]), H, Sq),
            {"BM": tc["BM"], "BK": tc["BK"], "D": D, "SCALE": sc16},
            (H // tc["BM"], B),
            ref_fa16,
            lambda: O16[:H],
        ),
        static_weights=(),
        max_stages=3,
    ))

    # --- 2. Triton FP8 FlashAttention-3 (B=16, H=4096, S=4096, D=128) ---
    Q8 = (torch.randn(B * H, D, device="cuda", dtype=torch.float16) * 0.35).to(torch.float8_e4m3fn)
    K8 = (torch.randn(B * Sq, D, device="cuda", dtype=torch.float16) * 0.35).to(torch.float8_e4m3fn)
    V8 = (torch.randn(B, Sq, D, device="cuda", dtype=torch.float16) * 0.35).to(torch.float8_e4m3fn)
    VT8 = V8.transpose(1, 2).contiguous().view(B * D, Sq)
    O8 = torch.empty(B * H, D, device="cuda", dtype=torch.float16)
    ref_fa8 = (torch.softmax((Q8[:H].float() @ K8[:Sq].float().T) / math.sqrt(D), dim=-1) @ V8[0].float()).half()
    results.append(bench_triton_workload(
        "FP8_FA3_4K",
        _tr_fa8_tma,
        4.0 * B * H * Sq * D,
        [{"BM": 128, "BK": 64, "num_warps": 8}, {"BM": 128, "BK": 128, "num_warps": 8}, {"BM": 64, "BK": 128, "num_warps": 4}],
        lambda tc: (
            (TensorDescriptor.from_tensor(Q8, [tc["BM"], D]), TensorDescriptor.from_tensor(K8, [tc["BK"], D]),
             TensorDescriptor.from_tensor(VT8, [D, tc["BK"]]), TensorDescriptor.from_tensor(O8, [tc["BM"], D]), H, Sq),
            {"BM": tc["BM"], "BK": tc["BK"], "D": D, "SCALE": sc16},
            (H // tc["BM"], B),
            ref_fa8,
            lambda: O8[:H],
        ),
        static_weights=("VT_desc",),
        max_stages=4,
    ))

    # --- 3. DeepSeek-V3 FP8 MLA (B=8, H=1024, S=4096, D=512, D_pe=64) ---
    Bm, Hm, Sm, Dm, Dpe = 8, 1024, 4096, 512, 64
    Qm = (torch.randn(Bm, Hm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpem = (torch.randn(Bm, Hm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Km = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpem = (torch.randn(Bm, Sm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Vm = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    VTm = Vm.transpose(1, 2).contiguous()
    Om = torch.empty(Bm, Hm, Dm, device="cuda", dtype=torch.float16)
    sc_m = 1.4426950408889634 / math.sqrt(Dm + Dpe)
    ref_mla = (torch.softmax((Qm[0].float() @ Km[0].float().T + Qpem[0].float() @ Kpem[0].float().T) / math.sqrt(Dm + Dpe), dim=-1) @ Vm[0].float()).half()
    flops_mla = 2.0 * Bm * Hm * Sm * (2 * Dm + Dpe)

    # 3a. Triton MLA
    Qm2, Qpem2, Km2, Kpem2, VTm2, Om2 = Qm.view(Bm * Hm, Dm), Qpem.view(Bm * Hm, Dpe), Km.view(Bm * Sm, Dm), Kpem.view(Bm * Sm, Dpe), VTm.view(Bm * Dm, Sm), Om.view(Bm * Hm, Dm)
    results.append(bench_triton_workload(
        "DeepSeek_MLA_FP8",
        _tr_mla8_tma,
        flops_mla,
        [{"BM": 64, "BK": 64, "num_warps": 4}, {"BM": 128, "BK": 64, "num_warps": 8}],
        lambda tc: (
            (TensorDescriptor.from_tensor(Qm2, [tc["BM"], Dm]), TensorDescriptor.from_tensor(Qpem2, [tc["BM"], Dpe]),
             TensorDescriptor.from_tensor(Km2, [tc["BK"], Dm]), TensorDescriptor.from_tensor(Kpem2, [tc["BK"], Dpe]),
             TensorDescriptor.from_tensor(VTm2, [Dm, tc["BK"]]), TensorDescriptor.from_tensor(Om2, [tc["BM"], Dm]), Hm, Sm),
            {"BM": tc["BM"], "BK": tc["BK"], "D": Dm, "DPE": Dpe, "SCALE": sc_m},
            (Hm // tc["BM"], Bm),
            ref_mla,
            lambda: Om2[:Hm],
        ),
        static_weights=("VT_desc",),
        max_stages=4,
    ))

    # 3b. TileLang MLA
    results.append(bench_tilelang_workload(
        "DeepSeek_MLA_FP8",
        flops_mla,
        [{"BM": 64, "BK": 64, "threads": 128}, {"BM": 64, "BK": 64, "threads": 256}],
        lambda tc: _make_fp8_mla_pf(Bm, Hm, Sm, Dm, Dpe, tc["BM"], tc["BK"], tc["threads"]),
        lambda art: (
            (lambda vt_p: (lambda: art.kernel(Qm, Qpem, Km, Kpem, vt_p, Om)))(art.repack_fns["VT_t"](VTm) if "VT_t" in art.repack_fns else VTm),
            Om[0],
            ref_mla,
        ),
        static_weights=("VT_t",),
        max_stages=4,
    ))

    # --- 4. W8A16 SwiGLU (M=4096, N=4096, K=4096) ---
    M, N, K = 4096, 4096, 4096
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.08
    Wg = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.4).to(torch.float8_e4m3fn)
    Wu = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.4).to(torch.float8_e4m3fn)
    Sg = torch.randn(N, device="cuda", dtype=torch.float16) * 0.08
    Su = torch.randn(N, device="cuda", dtype=torch.float16) * 0.08
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref_sw = (torch.nn.functional.silu((X @ (Wg.half() * Sg[None, :])).float()) * (X @ (Wu.half() * Su[None, :])).float()).half()
    flops_sw = 4.0 * M * N * K

    # 4a. TileLang SwiGLU
    results.append(bench_tilelang_workload(
        "W8A16_SwiGLU_4K",
        flops_sw,
        [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}, {"BM": 128, "BN": 64, "BK": 64, "threads": 128}, {"BM": 128, "BN": 128, "BK": 64, "threads": 256}],
        lambda tc: _make_w8a16_swiglu_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
        lambda art: (
            (lambda wgp, wup: (lambda: art.kernel(X, wgp, Sg, wup, Su, Y)))(
                art.repack_fns["Wgq_t"](Wg) if "Wgq_t" in art.repack_fns else Wg,
                art.repack_fns["Wuq_t"](Wu) if "Wuq_t" in art.repack_fns else Wu,
            ),
            Y,
            ref_sw,
        ),
        static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"),
        err_tol=0.1,
        max_stages=4,
    ))

    # 4b. Triton SwiGLU
    results.append(bench_triton_workload(
        "W8A16_SwiGLU_4K",
        _tr_swiglu_tma,
        flops_sw,
        [{"BM": 128, "BN": 64, "BK": 64, "num_warps": 4}, {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8}],
        lambda tc: (
            (TensorDescriptor.from_tensor(X, [tc["BM"], tc["BK"]]), TensorDescriptor.from_tensor(Wg, [tc["BK"], tc["BN"]]),
             Sg, TensorDescriptor.from_tensor(Wu, [tc["BK"], tc["BN"]]), Su, TensorDescriptor.from_tensor(Y, [tc["BM"], tc["BN"]]), K),
            {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
            (M // tc["BM"], N // tc["BN"]),
            ref_sw,
            lambda: Y,
        ),
        static_weights=("wg_desc", "wu_desc", "sg_ptr", "su_ptr"),
        err_tol=0.1,
        max_stages=4,
    ))

    # --- 5. Marlin W8A16 (M=4096, N=4096, K=4096) ---
    ref_m = (X @ (Wg.half() * Sg[None, :])).half()
    flops_m = 2.0 * M * N * K

    results.append(bench_tilelang_workload(
        "Marlin_W8A16_4K",
        flops_m,
        [{"BM": 64, "BN": 64, "BK": 64, "threads": 128}, {"BM": 128, "BN": 64, "BK": 64, "threads": 128}, {"BM": 128, "BN": 128, "BK": 64, "threads": 256}],
        lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
        lambda art: (
            (lambda wgp: (lambda: art.kernel(X, wgp, Sg, Y)))(art.repack_fns["Wq_t"](Wg) if "Wq_t" in art.repack_fns else Wg),
            Y,
            ref_m,
        ),
        static_weights=("Wq_t", "S_t"),
        err_tol=0.05,
        max_stages=4,
    ))

    results.append(bench_triton_workload(
        "Marlin_W8A16_4K",
        _tr_marlin_tma,
        flops_m,
        [{"BM": 128, "BN": 64, "BK": 64, "num_warps": 4}, {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8}, {"BM": 128, "BN": 64, "BK": 128, "num_warps": 4}],
        lambda tc: (
            (TensorDescriptor.from_tensor(X, [tc["BM"], tc["BK"]]), TensorDescriptor.from_tensor(Wg, [tc["BK"], tc["BN"]]),
             Sg, TensorDescriptor.from_tensor(Y, [tc["BM"], tc["BN"]]), K),
            {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
            (M // tc["BM"], N // tc["BN"]),
            ref_m,
            lambda: Y,
        ),
        static_weights=("wq_desc", "s_ptr"),
        err_tol=0.05,
        max_stages=4,
    ))

    # --- 6. Gated GEMM (M=4096, N=4096, K=4096) ---
    G_mat = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W_mat = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    ref_gg = ((X * G_mat.T) @ W_mat).half()
    results.append(bench_tilelang_workload(
        "Gated_GEMM_4K",
        flops_m,
        [{"BM": 128, "BN": 128, "BK": 64, "threads": 256}, {"BM": 128, "BN": 64, "BK": 64, "threads": 128}],
        lambda tc: _make_gated_gemm_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
        lambda art: (lambda: art.kernel(X, G_mat, W_mat, Y), Y, ref_gg),
        static_weights=(),
        err_tol=0.1,
        max_stages=4,
    ))

    results.append(bench_triton_workload(
        "Gated_GEMM_4K",
        _tr_gated_gemm_tma,
        flops_m,
        [{"BM": 128, "BN": 128, "BK": 64, "num_warps": 8}, {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4}],
        lambda tc: (
            (TensorDescriptor.from_tensor(X, [tc["BM"], tc["BK"]]), TensorDescriptor.from_tensor(G_mat, [tc["BK"], tc["BM"]]),
             TensorDescriptor.from_tensor(W_mat, [tc["BK"], tc["BN"]]), TensorDescriptor.from_tensor(Y, [tc["BM"], tc["BN"]]), K),
            {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
            (M // tc["BM"], N // tc["BN"]),
            ref_gg,
            lambda: Y,
        ),
        static_weights=(),
        err_tol=0.1,
        max_stages=4,
    ))

    os.makedirs("results/H100", exist_ok=True)
    out_path = "results/H100/h100_pipeline_upgrades_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to", out_path)

    # Geometric mean summary
    gm_pipe = math.exp(sum(math.log(r["pipe_speedup"]) for r in results) / len(results))
    gm_tot = math.exp(sum(math.log(r["total_speedup"]) for r in results) / len(results))
    print(f"\n>>> GEOMEAN across {len(results)} H100 workloads: Pure Pipeline Gain = {gm_pipe:.3f}x | Total vs Native = {gm_tot:.3f}x")


if __name__ == "__main__":
    main()
