"""Unified A100 (SM80) Paper-Grade Evaluation (`benchmarks/bench_a100_unified_eval.py`).

Evaluates the latest upgraded LayPipe system (TileLang + Triton/Gluon backends) under `A100_SPEC`
(`sm_80`, `mma.sync`, `cp.async`, 163KB SMEM cap, 83KB 2-CTA occupancy cliff) on mainstream LLM
workloads and shapes across the EXACT same 3-way comparison as `bench_h100_unified_eval.py`:
  [1] Native Best            : Strongest native TileLang (SS + RS, tiles x s=2..4, cp.async)
                               or native pointer-based Triton (`@triton.jit`, tiles x s=2..4 x nw={4,8})
  [2] Layout-Only + NatPipe  : Strictly decoupled 2-stage:
                                 (a) Tune (tile, layout) via LayPipe Layout-Only under default 1G s=2
                                 (b) Lock (tile_L*, layout_L*) and sweep ONLY native symmetric 1G
                                     pipeline pass (s=2..max, zero Early-Slot Reuse / Sub-K / 1G last_use)
  [3] LayPipe Full Joint     : Complete upgraded A100 LayPipe joint co-tuning of Tile x Layout x Pipeline
                               (Ampere FIFO Early-Slot Reuse `(V_early=S-1, V_non_early=S)`, LHS/RHS Sub-K,
                                1G `last_use` prefetch, GF(2) 128b swizzle, PrepackHBM, Dual-RS, Paired-K)

Usage on an A100 machine:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=".:/path/to/tilelang" python -u benchmarks/bench_a100_unified_eval.py \
      --save-json results/A100/a100_unified_eval.json

Supports `--backends tilelang triton`, `--workloads ...`, `--resume`, and `--smoke` (quick E2E sanity check).
"""

import argparse
import json
import math
import os
import time
from typing import Any, Callable

import torch
import tilelang.language as T
import triton

from benchmarks.bench_a100_joint_ablation import _make_marlin_pf
from benchmarks.bench_a100_triton_gluon import (
    gated_gemm_kernel,
    int8_fa_kernel,
    marlin_int8_kernel,
    swiglu_int8_kernel,
    two_gemm_transpose_kernel,
)
from benchmarks.bench_joint_ablation import (
    _make_gated_gemm_pf,
    _make_two_gemm_pf,
    bench_ms,
)
from benchmarks.eval_h100_tilelang import _make_gated_gemm_rs_pf
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import A100_SPEC, JointPlan, LayoutPlan, PipelinePlan, resource_key
from laypipe.core.tuner import layout_family_tag, pipeline_mode_tag, ptxas_guided_tune
from laypipe.runtime.cache import StaticWeightCache
from laypipe.runtime.repack import _pack_subbyte_last_dim


# ---------------------------------------------------------------------------
# A100 TileLang Kernel Builders (Mainstream Shapes, SM80 `mma.sync` + `cp.async`)
# ---------------------------------------------------------------------------

def _make_swiglu_int8_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), "int8"),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), "int8"),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wgq_s = T.alloc_shared((BK, BN), "int8")
            Wuq_s = T.alloc_shared((BK, BN), "int8")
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
            for k in T.Pipelined(K // BK, num_stages=3):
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

    return main


def _make_int8_fa_pf(B: int, H: int, S: int, D: int, BM: int, BN: int, threads: int, scale_val: float):
    @T.prim_func
    def main(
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
            S_s = T.alloc_shared((BM, BN), "int8")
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
                    S_s[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] * m_scale[i]
                T.clear(acc_o)
                T.gemm(S_s, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(BM, D):
                    acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
            for i, d in T.Parallel(BM, D):
                O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
            T.copy(O_s, Out_t[by, bx * BM:(bx + 1) * BM, 0:D])

    return main


# ---------------------------------------------------------------------------
# Common Filtering, Cache Key & Reporting Helpers
# ---------------------------------------------------------------------------

def _is_all_g2s(g: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        if c.loop_depth > 0 and c.scope == "reg":
            e = g.edges.get(eid)
            if e is not None:
                sn = g.nodes[e.src_op]
                if sn.kind == "load" and len(sn.shape) >= 2:
                    return False
                if len(sn.shape) < 2:
                    continue
            if "g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action:
                return False
    return True


def _filter_representative_layouts(g: Any, lps: list[LayoutPlan], max_per_family: int = 1) -> list[LayoutPlan]:
    """Keep All-G2S Pareto layouts across every distinct (rewrite, layout_family) group."""
    g2s = [lp for lp in lps if _is_all_g2s(g, lp)]
    base = g2s if g2s else list(lps)

    def _lp_rank(lp: LayoutPlan) -> tuple:
        in_trans = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and "trans" in c.call_action)
        in_prep = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and c.prep_action is not None)
        return (resource_key(lp), in_trans, -in_prep)

    by_sig: dict[tuple[Any, ...], list[LayoutPlan]] = {}
    for lp in sorted(base, key=_lp_rank):
        wkey = tuple(sorted(lp.warp_policies.items())) if lp.warp_policies else ()
        sig = (tuple(sorted(rw.get("kind", "") for rw in lp.rewrites)), layout_family_tag(lp, g), wkey)
        by_sig.setdefault(sig, [])
        if len(by_sig[sig]) < max_per_family:
            by_sig[sig].append(lp)
    out: list[LayoutPlan] = []
    for lst in by_sig.values():
        out.extend(lst)
    return out


def _jp_cache_key(jp: JointPlan) -> tuple:
    p = jp.pipeline
    return (
        tuple(sorted(jp.tile.items())),
        jp.layout.native_equivalent,
        jp.layout.tag,
        tuple(sorted(rw.get("kind", "") for rw in jp.layout.rewrites)),
        pipeline_mode_tag(p),
        p.num_warps,
        tuple(sorted(p.versions.items())),
    )


def _pack_result(
    backend: str,
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    nat_ms: float,
    nat_cfg: str,
    pf_ms: float,
    pf_cfg: str,
    lo_np_ms: float,
    lo_np_cfg: str,
    bl_np_ms: float,
    bl_np_cfg: str,
    jnt_ms: float,
    jnt_cfg: str,
    jnt_meta: dict[str, Any],
    err: float,
    wall_s: float,
) -> dict[str, Any]:
    nat_tf = flops / (max(1e-9, nat_ms) * 1e9)
    pf_tf = flops / (max(1e-9, pf_ms) * 1e9)
    lo_tf = flops / (max(1e-9, lo_np_ms) * 1e9)
    bl_tf = flops / (max(1e-9, bl_np_ms) * 1e9)
    jnt_tf = flops / (max(1e-9, jnt_ms) * 1e9)
    sp_nat = nat_ms / max(1e-9, jnt_ms)
    sp_pf = pf_ms / max(1e-9, jnt_ms)
    sp_lo = lo_np_ms / max(1e-9, jnt_ms)
    sp_bl = bl_np_ms / max(1e-9, jnt_ms)
    print(
        f"[{backend:<8}] {name:<24} ({shape_str:<20}) | "
        f"Native={nat_ms:7.4f}ms ({nat_tf:5.1f}TF) | "
        f"Pipe1st={pf_ms:7.4f}ms ({pf_tf:5.1f}TF) | "
        f"Lay1st+NP={lo_np_ms:7.4f}ms ({lo_tf:5.1f}TF) | "
        f"Joint={jnt_ms:7.4f}ms ({jnt_tf:5.1f}TF) | "
        f"vsNat={sp_nat:5.2f}x | vsPF={sp_pf:5.2f}x | vsLayNP={sp_lo:5.2f}x | "
        f"err={err:.4f} | {wall_s:.1f}s",
        flush=True,
    )
    print(f"    Native   : {nat_cfg}", flush=True)
    print(f"    PipeFirst: {pf_cfg}", flush=True)
    print(f"    LayOnlyNP: {lo_np_cfg}", flush=True)
    print(f"    BestLayNP: {bl_np_cfg}", flush=True)
    print(f"    Joint    : {jnt_cfg}", flush=True)
    return {
        "backend": backend,
        "id": wid,
        "name": name,
        "shape": shape_str,
        "flops": flops,
        "native_ms": round(nat_ms, 5),
        "native_tf": round(nat_tf, 1),
        "native_cfg": nat_cfg,
        "pipefirst_ms": round(pf_ms, 5),
        "pipefirst_tf": round(pf_tf, 1),
        "pipefirst_cfg": pf_cfg,
        "layonly_natpipe_ms": round(lo_np_ms, 5),
        "layonly_natpipe_tf": round(lo_tf, 1),
        "layonly_natpipe_cfg": lo_np_cfg,
        "bestlay_natpipe_ms": round(bl_np_ms, 5),
        "bestlay_natpipe_tf": round(bl_tf, 1),
        "bestlay_natpipe_cfg": bl_np_cfg,
        "joint_ms": round(jnt_ms, 5),
        "joint_tf": round(jnt_tf, 1),
        "joint_cfg": jnt_cfg,
        "joint_meta": jnt_meta,
        "speedup_vs_native": round(sp_nat, 4),
        "speedup_vs_pipefirst": round(sp_pf, 4),
        "speedup_vs_layonly_natpipe": round(sp_lo, 4),
        "speedup_vs_bestlay_natpipe": round(sp_bl, 4),
        "max_err": round(err, 6),
        "wall_s": round(wall_s, 1),
    }


# ---------------------------------------------------------------------------
# A100 TileLang Unified 3-Way Evaluator
# ---------------------------------------------------------------------------

def eval_tl_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    tile_configs: list[dict[str, Any]],
    make_pf_fn: Callable[[dict[str, Any]], Any],
    run_args_fn: Callable[[Any], tuple[Callable[[], None], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    make_rs_pf_fn: Callable[[dict[str, Any]], Any] | None = None,
    err_tol: float = 0.15,
    max_stages: int = 4,
    budget: int = 24,
    warmup: int = 12,
    rep: int = 40,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    pf_by_tile: dict[tuple[tuple[str, int], ...], Any] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        pf = make_pf_fn(tc)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=A100_SPEC)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        pf_by_tile[tkey] = pf

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}

    def _compile(jp: JointPlan, *, extract_ptx: bool = True):
        ck = (_jp_cache_key(jp), extract_ptx)
        if ck in comp_fail:
            raise RuntimeError("cached fail")
        if ck not in comp_cache:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            try:
                art = tl_lower_and_compile(
                    pf_by_tile[tkey], jp, graph=g, static_weights=static_weights,
                    arch=A100_SPEC, extract_ptx=extract_ptx,
                )
            except Exception:
                comp_fail.add(ck)
                raise
            comp_cache[ck] = (art, art.ledger, art.ir_sha256)
        return comp_cache[ck]

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                bench_cache[sha] = (1e9, 0.0, 1e9, False)
            else:
                launch, clear_fn, err_fn = run_args_fn(art)
                clear_fn()
                launch()
                torch.cuda.synchronize()
                err = float(err_fn())
                if not math.isfinite(err) or err > err_tol:
                    bench_cache[sha] = (1e9, 0.0, err, False)
                else:
                    ms = bench_ms(launch, warmup=warmup, rep=rep)
                    bench_cache[sha] = (ms, 0.0, err, True)
        return bench_cache[sha]

    def _eval_one(jp: JointPlan, *, extract_ptx: bool = False) -> tuple[float, float, Any] | None:
        try:
            art, _, _ = _compile(jp, extract_ptx=extract_ptx)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art)
        except Exception:
            pass
        return None

    # [1] Strongest Native TileLang on A100 (SS + optional RS across tiles x stages=2..max, WS=False)
    nat_best = (1e9, "N/A", 0.0)
    nat_meta: tuple[dict[str, int], int, int] | None = None
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
            r = _eval_one(jp, extract_ptx=False)
            if r is not None and r[0] < nat_best[0]:
                nat_best = (r[0], f"SS {td} s={stg}", r[1])
                nat_meta = (td, stg, nw)
        if make_rs_pf_fn is not None:
            pf_rs = make_rs_pf_fn(td)
            for stg in range(2, max_stages + 1):
                jp_rs = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
                try:
                    art_rs = tl_lower_and_compile(pf_rs, jp_rs, static_weights=static_weights, arch=A100_SPEC, extract_ptx=False)
                    ms, _, err, ok = _bench(art_rs, jp_rs)
                    if ok and ms < nat_best[0]:
                        nat_best = (ms, f"RS {td} s={stg}", err)
                        nat_meta = (td, stg, nw)
                except Exception:
                    pass

    # [1b] Pipeline-First (TileLang pass-order decoupled baseline):
    #      Lock Native best `(tile*, stages*)`, sweep LayPipe All-G2S Pareto layouts!
    pf_best = (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    if nat_meta is not None:
        td_p, stg_p, nw_p = nat_meta
        tkey_p = tuple(sorted(td_p.items()))
        if tkey_p in graph_by_tile:
            p_locked = PipelinePlan(num_stages=stg_p, num_warps=nw_p, warp_specialize=False)
            for lp in graph_by_tile[tkey_p][1]:
                r = _eval_one(JointPlan(td_p, lp, p_locked), extract_ptx=False)
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_p} {lp.tag[:32]} pf_s{stg_p}", r[1])

    # [2] Strictly Decoupled Layout-Only + Native TileLang Symmetric Pipeline Pass:
    #     Step 2a: Tune (tile, layout) under default 1G s=2
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        p_def = PipelinePlan(num_stages=2, num_warps=nw, warp_specialize=False)
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def), extract_ptx=False)
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    #     Step 2b: Lock (tile_L*, layout_L*) and sweep ONLY symmetric native pipeline (s=2..max, no Sub-K / Early-Reuse / lu)
    lo_np_best = (1e9, "N/A", 0.0)
    if seed_best is not None:
        _, td_l, lp_l = seed_best
        nw_l = int(td_l.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            jp = JointPlan(td_l, lp_l, PipelinePlan(num_stages=stg, num_warps=nw_l, warp_specialize=False))
            r = _eval_one(jp, extract_ptx=False)
            if r is not None and r[0] < lo_np_best[0]:
                lo_np_best = (r[0], f"{td_l} {lp_l.tag[:32]} natpipe_s{stg}", r[1])

    # [3] LayPipe Full Joint (`ptxas_guided_tune` on A100_SPEC: Early-Slot Reuse + LHS/RHS Sub-K + 1G last_use)
    res = ptxas_guided_tune(
        graph_by_tile, lambda jp: _compile(jp, extract_ptx=True), _bench, A100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=False, include_ws_profiles=False,
    )
    jnt = res.best
    assert jnt is not None

    # Diagnostic: BestLay + Native Symmetric Pipeline ONLY
    bl_np_best = (1e9, "N/A", 0.0)
    td_j, lp_j = dict(jnt.plan.tile), jnt.plan.layout
    nw_j = int(td_j.get("threads", 128)) // 32
    for stg in range(2, max_stages + 1):
        jp = JointPlan(td_j, lp_j, PipelinePlan(num_stages=stg, num_warps=nw_j, warp_specialize=False))
        r = _eval_one(jp, extract_ptx=False)
        if r is not None and r[0] < bl_np_best[0]:
            bl_np_best = (r[0], f"{td_j} {lp_j.tag[:32]} natpipe_s{stg}", r[1])

    jnt_plan, jnt_led = jnt.plan, jnt.ledger
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)} vers={dict(jnt_plan.pipeline.versions)}"
    )
    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    return _pack_result(
        "TileLang", wid, name, shape_str, flops,
        nat_best[0], nat_best[1],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt.t_call_ms, jnt_cfg, jnt_meta, jnt.max_err, time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# A100 Triton / Gluon Unified 3-Way Evaluator (Pointer-Based SM80)
# ---------------------------------------------------------------------------

def eval_tr_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    jit_fn: Any,
    tile_configs: list[dict[str, Any]],
    make_ctx_fn: Callable[[dict[str, Any]], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    err_tol: float = 0.15,
    max_stages: int = 4,
    budget: int = 24,
    warmup: int = 12,
    rep: int = 40,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    wcache = StaticWeightCache()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    ctx_by_tile: dict[tuple[tuple[str, int], ...], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        args, ce, grid, clear_fn, err_fn = make_ctx_fn(tc)
        nw = int(tc.get("num_warps", 4))
        g = tr_extract_graph(jit_fn, args, ce, static_weights=static_weights, arch=A100_SPEC, grid=grid, num_warps=nw)
        _, lps = solve_graph_layouts(g, A100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        ctx_by_tile[tkey] = (args, ce, grid, clear_fn, err_fn)

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}

    def _compile(jp: JointPlan):
        ck = _jp_cache_key(jp)
        if ck in comp_fail:
            raise RuntimeError("cached fail")
        if ck not in comp_cache:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            args, ce, grid, _, _ = ctx_by_tile[tkey]
            try:
                art = tr_lower_and_compile(
                    jit_fn, jp, sample_args=args, constexprs=ce, graph=g,
                    static_weights=static_weights, arch=A100_SPEC, grid=grid, weight_cache=wcache,
                )
            except Exception:
                comp_fail.add(ck)
                raise
            comp_cache[ck] = (art, art.ledger, art.ir_sha256)
        return comp_cache[ck]

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                bench_cache[sha] = (1e9, 0.0, 1e9, False)
            else:
                tkey = tuple(sorted(jp.tile.items()))
                args, _, grid, clear_fn, err_fn = ctx_by_tile[tkey]
                arg_names = list(getattr(jit_fn, "arg_names", ()))
                bound = {arg_names[i]: args[i] for i in range(min(len(arg_names), len(args)))}
                prepacked: dict[str, Any] = {}
                if art.repack_fns:
                    for pn, rfn in art.repack_fns.items():
                        raw = bound[pn].base if hasattr(bound[pn], "base") else bound[pn]
                        prepacked[pn] = rfn(raw)
                launch = art.prepare_launch(*args, grid=grid, prepacked=prepacked)
                clear_fn()
                launch()
                torch.cuda.synchronize()
                err = float(err_fn())
                if not math.isfinite(err) or err > err_tol:
                    bench_cache[sha] = (1e9, 0.0, err, False)
                else:
                    ms = bench_ms(launch, warmup=warmup, rep=rep)
                    bench_cache[sha] = (ms, 0.0, err, True)
        return bench_cache[sha]

    def _eval_one(jp: JointPlan) -> tuple[float, float, Any] | None:
        try:
            art, _, _ = _compile(jp)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art)
        except Exception:
            pass
        return None

    # [1] Strongest Native Pointer-Based Triton on A100 (tiles x stages=2..max x nw={4,8})
    nat_best = (1e9, "N/A", 0.0)
    nat_meta: tuple[dict[str, int], int, int] | None = None
    seen_nat_tile: set[tuple[tuple[str, int], ...]] = set()
    for tkey in graph_by_tile:
        td_clean = {k: v for k, v in dict(tkey).items() if k != "num_warps"}
        ntk = tuple(sorted(td_clean.items()))
        if ntk in seen_nat_tile:
            continue
        seen_nat_tile.add(ntk)
        args, ce, grid, clear_fn, err_fn = ctx_by_tile[tkey]
        for nw in (4, 8):
            for stg in range(2, max_stages + 1):
                jp_n = JointPlan(
                    td_clean, LayoutPlan("native_equivalent", native_equivalent=True),
                    PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False),
                )
                try:
                    art = tr_lower_and_compile(jit_fn, jp_n, sample_args=args, constexprs=ce, grid=grid, arch=A100_SPEC)
                    if art.ledger.smem_bytes > A100_SPEC.smem_cap_bytes:
                        continue
                    fn = art.prepare_launch(*args, grid=grid)
                    clear_fn()
                    fn()
                    torch.cuda.synchronize()
                    err = float(err_fn())
                    if not math.isfinite(err) or err > err_tol:
                        continue
                    ms = bench_ms(fn, warmup=warmup, rep=rep)
                    if ms < nat_best[0]:
                        nat_best = (ms, f"{td_clean} s={stg} w={nw}", err)
                        nat_meta = (td_clean, stg, nw)
                except Exception:
                    pass

    # [1b] Pipeline-First: Lock Native best `(tile*, s*, nw*)`, sweep LayPipe All-G2S Pareto layouts!
    pf_best = (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    if nat_meta is not None:
        td_clean_p, stg_p, nw_p = nat_meta
        td_pf = {**td_clean_p, "num_warps": nw_p}
        tkey_pf = tuple(sorted(td_pf.items()))
        if tkey_pf not in graph_by_tile:
            try:
                args_pf, ce_pf, grid_pf, clr_pf, err_pf = make_ctx_fn(td_pf)
                g_pf = tr_extract_graph(jit_fn, args_pf, ce_pf, static_weights=static_weights, arch=A100_SPEC, grid=grid_pf, num_warps=nw_p)
                _, lps_pf = solve_graph_layouts(g_pf, A100_SPEC)
                graph_by_tile[tkey_pf] = (g_pf, _filter_representative_layouts(g_pf, lps_pf))
                ctx_by_tile[tkey_pf] = (args_pf, ce_pf, grid_pf, clr_pf, err_pf)
            except Exception:
                tkey_pf = ()
        if tkey_pf in graph_by_tile:
            p_locked = PipelinePlan(
                num_stages=stg_p, num_warps=nw_p, warp_specialize=False,
                num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                prep_mode="consumer", sync_edges=(), versions={},
            )
            for lp in graph_by_tile[tkey_pf][1]:
                r = _eval_one(JointPlan(td_pf, lp, p_locked))
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_pf} {lp.tag[:32]} pf_s{stg_p}", r[1])

    def _sweep_native_sym_pipe(td: dict[str, int], lp: LayoutPlan) -> tuple[float, str, float]:
        best = (1e9, "N/A", 0.0)
        nw = int(td.get("num_warps", 4))
        for stg in range(2, max_stages + 1):
            p_sym = PipelinePlan(
                num_stages=stg, num_warps=nw, warp_specialize=False,
                num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                prep_mode="consumer", sync_edges=(), versions={},
            )
            r = _eval_one(JointPlan(td, lp, p_sym))
            if r is not None and r[0] < best[0]:
                best = (r[0], f"{td} {lp.tag[:32]} sym_s{stg}", r[1])
        return best

    # [2] Strictly Decoupled Layout-Only + Symmetric Static Pipeline:
    #     Step 2a: Tune (tile, layout) under default 1G s=2
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("num_warps", 4))
        p_def = PipelinePlan(
            num_stages=2, num_warps=nw, warp_specialize=False,
            num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
            async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
            prep_mode="consumer", sync_edges=(), versions={},
        )
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def))
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    #     Step 2b: Lock (tile_L*, layout_L*) and sweep ONLY symmetric static pipeline (s=2..max)
    lo_np_best = _sweep_native_sym_pipe(seed_best[1], seed_best[2]) if seed_best is not None else (1e9, "N/A", 0.0)

    # [3] LayPipe Full Joint (`ptxas_guided_tune` on A100_SPEC: FIFO Early-Slot Reuse + LHS/RHS Sub-K + 1G last_use)
    res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, A100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=False, include_ws_profiles=False,
    )
    jnt = res.best
    assert jnt is not None

    # Diagnostic: BestLay + Symmetric Pipeline ONLY
    bl_np_best = _sweep_native_sym_pipe(dict(jnt.plan.tile), jnt.plan.layout)

    jnt_plan, jnt_led = jnt.plan, jnt.ledger
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)} vers={dict(jnt_plan.pipeline.versions)}"
    )
    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    return _pack_result(
        "Triton", wid, name, shape_str, flops,
        nat_best[0], nat_best[1],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt.t_call_ms, jnt_cfg, jnt_meta, jnt.max_err, time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Main Suite: Mainstream LLM Shapes on A100 (SM80) Across TileLang & Triton
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified A100 (SM80) Evaluation (Latest LayPipe System)")
    parser.add_argument("--backends", nargs="+", default=["tilelang", "triton"], choices=["tilelang", "triton"])
    parser.add_argument("--workloads", nargs="+", default=None)
    parser.add_argument("--save-json", type=str, default="results/A100/a100_unified_eval.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast E2E compile+accuracy smoke check across all workloads.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and os.path.exists(args.save_json):
        prev = json.load(open(args.save_json, encoding="utf-8"))
        for r in prev.get("workloads", []):
            results.append(r)
            done_keys.add((r["backend"].lower(), r["id"]))

    def _save() -> None:
        if args.smoke:
            return
        with open(args.save_json, "w", encoding="utf-8") as fp:
            json.dump({"gpu": torch.cuda.get_device_name(0), "arch_spec": A100_SPEC.name, "triton_version": triton.__version__, "workloads": results}, fp, indent=2)

    def _should_run(backend: str, wid: str) -> bool:
        if backend not in args.backends:
            return False
        if args.workloads is not None and wid not in args.workloads:
            return False
        if (backend, wid) in done_keys:
            print(f"[RESUME] Skipping {backend}:{wid}")
            return False
        return True

    bw = 2 if args.smoke else 12
    br = 4 if args.smoke else 40
    bdg = 6 if args.smoke else 24

    torch.manual_seed(0)
    print("=" * 136, flush=True)
    print(f"A100 (SM80) UNIFIED EVALUATION | GPU: {torch.cuda.get_device_name(0)} | Triton {triton.__version__} | smoke={args.smoke}", flush=True)
    print("=" * 136, flush=True)

    # =========================================================================
    # Shared 2048x4096x4096 GEMM-family Tensors (Smoke uses 256x256x256)
    # =========================================================================
    M, N, K = (256, 256, 256) if args.smoke else (2048, 4096, 4096)
    X16 = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.05
    Wq_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.25 + 0.25
    Y16 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref_i8 = (X16[:128].float() @ (Wq_i8[:, :128].float() * S16[:128].float()[None, :])).half()

    tl_gemm_tiles = (
        [{"BM": 64, "BN": 128, "BK": 64, "threads": 128}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
            {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
        ]
    )
    tr_gemm_tiles = (
        [{"BM": 64, "BN": 128, "BK": 64, "num_warps": 4}]
        if args.smoke else
        [
            {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
            {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
        ]
    )

    # 1. Marlin W8A16 INT8 (2048x4096x4096)
    if _should_run("tilelang", "marlin_int8"):
        results.append(eval_tl_workload(
            "marlin_int8", "Marlin W8A16 INT8", f"{M}x{N}x{K}", 2.0 * M * N * K,
            tl_gemm_tiles,
            lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
            lambda art: (
                (lambda wp: (lambda: art.kernel(X16, wp, S16, Y16)))(art.repack_fns["Wq_t"](Wq_i8) if "Wq_t" in art.repack_fns else Wq_i8),
                lambda: Y16[:128, :128].zero_(),
                lambda: (Y16[:128, :128] - ref_i8).abs().max().item(),
            ),
            static_weights=("Wq_t", "S_t"),
            budget=bdg, warmup=bw, rep=br,
        ))
        _save()

    if _should_run("triton", "marlin_int8"):
        results.append(eval_tr_workload(
            "marlin_int8", "Marlin W8A16 INT8", f"{M}x{N}x{K}", 2.0 * M * N * K,
            marlin_int8_kernel,
            tr_gemm_tiles,
            lambda tc: (
                (X16, Wq_i8, S16, Y16, M, N, K),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                (M // tc["BM"], N // tc["BN"]),
                lambda: Y16[:128, :128].zero_(),
                lambda: (Y16[:128, :128] - ref_i8).abs().max().item(),
            ),
            static_weights=("Wq_ptr",),
            budget=bdg, warmup=bw, rep=br,
        ))
        _save()

    # 2. Marlin W4A16 uint4 (2048x4096x4096, TileLang)
    if _should_run("tilelang", "marlin_w4a16"):
        X_w4 = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.02
        S_w4 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
        wq_log = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
        Wq_u4 = _pack_subbyte_last_dim(wq_log, 4).contiguous()
        ref_u4 = (X_w4[:128].float() @ ((wq_log[:, :128].float() - 8.0) * S_w4[:128].float()[None, :])).half()
        results.append(eval_tl_workload(
            "marlin_w4a16", "Marlin W4A16 (uint4)", f"{M}x{N}x{K}", 2.0 * M * N * K,
            tl_gemm_tiles,
            lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "uint4"),
            lambda art: (
                (lambda wp: (lambda: art.kernel(X_w4, wp, S_w4, Y16)))(art.repack_fns["Wq_t"](Wq_u4) if "Wq_t" in art.repack_fns else Wq_u4),
                lambda: Y16[:128, :128].zero_(),
                lambda: (Y16[:128, :128] - ref_u4).abs().max().item(),
            ),
            static_weights=("Wq_t", "S_t"),
            budget=bdg, warmup=bw, rep=br,
        ))
        _save()
        del X_w4, S_w4, wq_log, Wq_u4, ref_u4

    # 3. Llama-3 70B FFN INT8 & W4A16 (512x14336x8192)
    M70, N70, K70 = (128, 384, 256) if args.smoke else (512, 14336, 8192)
    if any(_should_run(b, w) for b, w in (("tilelang", "llama3_70b_ffn_int8"), ("triton", "llama3_70b_ffn_int8"), ("tilelang", "llama3_70b_ffn_w4a16"))):
        X70 = torch.randn(M70, K70, device="cuda", dtype=torch.float16) * 0.03
        S70 = torch.rand(N70, device="cuda", dtype=torch.float16) * 0.15 + 0.1
        Y70 = torch.empty(M70, N70, device="cuda", dtype=torch.float16)
        if _should_run("tilelang", "llama3_70b_ffn_int8") or _should_run("triton", "llama3_70b_ffn_int8"):
            Wq70_i8 = torch.randint(-8, 8, (K70, N70), device="cuda", dtype=torch.int8)
            ref70_i8 = (X70[:128].float() @ (Wq70_i8[:, :128].float() * S70[:128].float()[None, :])).half()
            if _should_run("tilelang", "llama3_70b_ffn_int8"):
                results.append(eval_tl_workload(
                    "llama3_70b_ffn_int8", "Llama-3 70B FFN INT8", f"{M70}x{N70}x{K70}", 2.0 * M70 * N70 * K70,
                    tl_gemm_tiles,
                    lambda tc: _make_marlin_pf(M70, N70, K70, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "int8"),
                    lambda art: (
                        (lambda wp: (lambda: art.kernel(X70, wp, S70, Y70)))(art.repack_fns["Wq_t"](Wq70_i8) if "Wq_t" in art.repack_fns else Wq70_i8),
                        lambda: Y70[:128, :128].zero_(),
                        lambda: (Y70[:128, :128] - ref70_i8).abs().max().item(),
                    ),
                    static_weights=("Wq_t", "S_t"),
                    budget=bdg, warmup=bw, rep=br,
                ))
                _save()
            if _should_run("triton", "llama3_70b_ffn_int8"):
                results.append(eval_tr_workload(
                    "llama3_70b_ffn_int8", "Llama-3 70B FFN INT8", f"{M70}x{N70}x{K70}", 2.0 * M70 * N70 * K70,
                    marlin_int8_kernel,
                    tr_gemm_tiles,
                    lambda tc: (
                        (X70, Wq70_i8, S70, Y70, M70, N70, K70),
                        {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                        (M70 // tc["BM"], N70 // tc["BN"]),
                        lambda: Y70[:128, :128].zero_(),
                        lambda: (Y70[:128, :128] - ref70_i8).abs().max().item(),
                    ),
                    static_weights=("Wq_ptr",),
                    budget=bdg, warmup=bw, rep=br,
                ))
                _save()
            del Wq70_i8, ref70_i8

        if _should_run("tilelang", "llama3_70b_ffn_w4a16"):
            wq70_log = torch.randint(0, 16, (K70, N70), dtype=torch.uint8, device="cuda")
            Wq70_u4 = _pack_subbyte_last_dim(wq70_log, 4).contiguous()
            ref70_u4 = (X70[:128].float() @ ((wq70_log[:, :128].float() - 8.0) * S70[:128].float()[None, :])).half()
            results.append(eval_tl_workload(
                "llama3_70b_ffn_w4a16", "Llama-3 70B FFN W4A16", f"{M70}x{N70}x{K70}", 2.0 * M70 * N70 * K70,
                tl_gemm_tiles,
                lambda tc: _make_marlin_pf(M70, N70, K70, tc["BM"], tc["BN"], tc["BK"], tc["threads"], "uint4"),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(X70, wp, S70, Y70)))(art.repack_fns["Wq_t"](Wq70_u4) if "Wq_t" in art.repack_fns else Wq70_u4),
                    lambda: Y70[:128, :128].zero_(),
                    lambda: (Y70[:128, :128] - ref70_u4).abs().max().item(),
                ),
                static_weights=("Wq_t", "S_t"),
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()
            del wq70_log, Wq70_u4, ref70_u4

        del X70, S70, Y70
        torch.cuda.empty_cache()

    # 4. W8A16 SwiGLU INT8 (2048x4096x4096)
    if _should_run("tilelang", "w8a16_swiglu_int8") or _should_run("triton", "w8a16_swiglu_int8"):
        X_sw = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.02
        Wg_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
        Wu_i8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
        Sg16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
        Su16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
        cg_r = X_sw[:128].float() @ (Wg_i8[:, :128].float() * Sg16[:128].float()[None, :])
        cu_r = X_sw[:128].float() @ (Wu_i8[:, :128].float() * Su16[:128].float()[None, :])
        ref_sw = (torch.nn.functional.silu(cg_r) * cu_r).half()
        if _should_run("tilelang", "w8a16_swiglu_int8"):
            results.append(eval_tl_workload(
                "w8a16_swiglu_int8", "W8A16 SwiGLU INT8", f"{M}x{N}x{K}", 4.0 * M * N * K,
                tl_gemm_tiles,
                lambda tc: _make_swiglu_int8_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wgp, wup: (lambda: art.kernel(X_sw, wgp, Sg16, wup, Su16, Y16)))(
                        art.repack_fns["Wgq_t"](Wg_i8) if "Wgq_t" in art.repack_fns else Wg_i8,
                        art.repack_fns["Wuq_t"](Wu_i8) if "Wuq_t" in art.repack_fns else Wu_i8,
                    ),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                ),
                static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"),
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()
        if _should_run("triton", "w8a16_swiglu_int8"):
            results.append(eval_tr_workload(
                "w8a16_swiglu_int8", "W8A16 SwiGLU INT8", f"{M}x{N}x{K}", 4.0 * M * N * K,
                swiglu_int8_kernel,
                tr_gemm_tiles,
                lambda tc: (
                    (X_sw, Wg_i8, Wu_i8, Sg16, Su16, Y16, M, N, K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                ),
                static_weights=("Wg_ptr", "Wu_ptr"),
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()
        del X_sw, Wg_i8, Wu_i8, Sg16, Su16, ref_sw

    # 5. Gated GEMM FP16 (2048x4096x4096) — Native TileLang sweeps SS + RS!
    if _should_run("tilelang", "gated_gemm") or _should_run("triton", "gated_gemm"):
        G16 = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
        W16 = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
        ref_gg = ((X16[:128].float() * G16[:, :128].float().T) @ W16[:, :128].float()).half()
        if _should_run("tilelang", "gated_gemm"):
            results.append(eval_tl_workload(
                "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", 2.0 * M * N * K,
                tl_gemm_tiles,
                lambda tc: _make_gated_gemm_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda gp: (lambda: art.kernel(X16, gp, W16, Y16)))(art.repack_fns["G_t"](G16) if "G_t" in art.repack_fns else G16),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                ),
                static_weights=("G_t",),
                make_rs_pf_fn=lambda tc: _make_gated_gemm_rs_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()
        if _should_run("triton", "gated_gemm"):
            results.append(eval_tr_workload(
                "gated_gemm", "Gated GEMM FP16", f"{M}x{N}x{K}", 2.0 * M * N * K,
                gated_gemm_kernel,
                tr_gemm_tiles,
                lambda tc: (
                    (X16, G16, W16, Y16, M, N, K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                ),
                static_weights=("G_ptr",),
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()
        del G16, W16, ref_gg

    del X16, Wq_i8, S16, Y16, ref_i8
    torch.cuda.empty_cache()

    # 6. Two-GEMM Chained FP16 (R=1, 512x16x128x128x64)
    if _should_run("tilelang", "two_gemm") or _should_run("triton", "two_gemm"):
        B2, S2, M2, N2, K2 = (8, 4, 128, 128, 64) if args.smoke else (512, 16, 128, 128, 64)
        A2 = torch.randn(B2, S2, M2, K2, device="cuda", dtype=torch.float16) * 0.1
        B2_t = torch.randn(B2, S2, K2, N2, device="cuda", dtype=torch.float16) * 0.1
        D2 = torch.randn(B2, S2, M2, N2, device="cuda", dtype=torch.float16) * 0.1
        Y2 = torch.empty((B2, N2, N2), device="cuda", dtype=torch.float16)
        flops_2g = float(B2 * S2 * (2 * M2 * N2 * K2 + 2 * N2 * N2 * M2))

        if _should_run("tilelang", "two_gemm"):
            ref2_tl = torch.zeros((1, N2, N2), device="cuda", dtype=torch.float32)
            for step in range(S2):
                s_ref = torch.relu(A2[0, step].float() @ B2_t[0, step].float()).to(torch.float16).float()
                ref2_tl[0] += s_ref.t() @ D2[0, step].float()
            ref2_tl = ref2_tl.to(torch.float16)
            results.append(eval_tl_workload(
                "two_gemm", "Two-GEMM Chained (R=1)", f"{B2}x{S2}x{M2}x{N2}x{K2}", flops_2g,
                [{"threads": 128}] if args.smoke else [{"threads": 128}, {"threads": 256}],
                lambda tc: _make_two_gemm_pf(B2, S2, M2, N2, K2, tc["threads"]),
                lambda art: (
                    lambda: art.kernel(A2, B2_t, D2, Y2),
                    lambda: Y2[:1].zero_(),
                    lambda: (Y2[:1] - ref2_tl).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=min(bdg, 18), warmup=bw, rep=br,
            ))
            _save()

        if _should_run("triton", "two_gemm"):
            ref2_tr = torch.zeros((1, N2, N2), device="cuda", dtype=torch.float32)
            for step in range(S2):
                s_ref = (A2[0, step].float() @ B2_t[0, step].float()).to(torch.float16).float()
                ref2_tr[0] += s_ref.t() @ D2[0, step].float()
            ref2_tr = ref2_tr.to(torch.float16)
            results.append(eval_tr_workload(
                "two_gemm", "Two-GEMM Chained (R=1)", f"{B2}x{S2}x{M2}x{N2}x{K2}", flops_2g,
                two_gemm_transpose_kernel,
                [{"num_warps": 4}] if args.smoke else [{"num_warps": 4}, {"num_warps": 8}],
                lambda _tc: (
                    (A2, B2_t, D2, Y2),
                    {"BM": M2, "BN": N2, "BK": K2, "STEPS": S2},
                    (B2,),
                    lambda: Y2[:1].zero_(),
                    lambda: (Y2[:1] - ref2_tr).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3, err_tol=0.05,
                budget=min(bdg, 18), warmup=bw, rep=br,
            ))
            _save()
        del A2, B2_t, D2, Y2
        torch.cuda.empty_cache()

    # 7. INT8 FlashAttention (16x4096x4096x128, SM80 m16n8k32)
    if _should_run("tilelang", "int8_fa") or _should_run("triton", "int8_fa"):
        Ba, Ha, Sa, Da = (2, 128, 256, 128) if args.smoke else (16, 4096, 4096, 128)
        scale_val = (1.0 / (Da ** 0.5)) * 1.44269504 * 0.01
        Q_i8 = torch.randint(-8, 8, (Ba, Ha, Da), dtype=torch.int8, device="cuda")
        K_i8 = torch.randint(-8, 8, (Ba, Sa, Da), dtype=torch.int8, device="cuda")
        V_i8 = torch.randint(-8, 8, (Ba, Sa, Da), dtype=torch.int8, device="cuda")
        VT_i8 = V_i8.transpose(-1, -2).contiguous()
        O_fa = torch.empty((Ba, Ha, Da), dtype=torch.float16, device="cuda")
        q_chk = min(Ha, 256)
        s_ref_f = (Q_i8[0, :q_chk].float() @ K_i8[0].float().T) * scale_val
        p_ref = torch.exp2(s_ref_f - s_ref_f.max(dim=-1, keepdim=True).values)
        l_ref = p_ref.sum(dim=-1, keepdim=True)
        p_ref_i8 = (p_ref * 127.0).to(torch.int8).float()
        ref_fa = ((p_ref_i8 @ V_i8[0].float()) / (l_ref * 127.0 + 1e-6)).half()
        flops_fa = float(4 * Ba * Ha * Sa * Da)

        if _should_run("tilelang", "int8_fa"):
            results.append(eval_tl_workload(
                "int8_fa", "INT8 FlashAttention", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                [{"BM": 64, "BN": 64, "threads": 128}] if args.smoke else [
                    {"BM": 64, "BN": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "threads": 128},
                ],
                lambda tc: _make_int8_fa_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BN"], tc["threads"], scale_val),
                lambda art: (
                    (lambda vp: (lambda: art.kernel(Q_i8, K_i8, vp, O_fa)))(art.repack_fns["VT_t"](VT_i8) if "VT_t" in art.repack_fns else VT_i8),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=("VT_t",),
                err_tol=0.35, max_stages=4,
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()

        if _should_run("triton", "int8_fa"):
            results.append(eval_tr_workload(
                "int8_fa", "INT8 FlashAttention", f"{Ba}x{Ha}x{Sa}x{Da}", flops_fa,
                int8_fa_kernel,
                [{"BM": 64, "BN": 64, "num_warps": 4}] if args.smoke else [
                    {"BM": 64, "BN": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (Q_i8, K_i8, VT_i8, O_fa, Sa),
                    {"Q_LEN": Ha, "D": Da, "BM": tc["BM"], "BN": tc["BN"], "SCALE_VAL": scale_val},
                    (Ha // tc["BM"], Ba),
                    lambda: O_fa[0, :q_chk].zero_(),
                    lambda: (O_fa[0, :q_chk] - ref_fa).abs().max().item(),
                ),
                static_weights=("VT_ptr",),
                err_tol=0.35, max_stages=4,
                budget=bdg, warmup=bw, rep=br,
            ))
            _save()

        del Q_i8, K_i8, V_i8, VT_i8, O_fa, ref_fa
        torch.cuda.empty_cache()

    # Final Summary Print
    print("\n" + "#" * 150, flush=True)
    print(f"{'Backend':<8} | {'Workload':<24} | {'Shape':<20} | {'Native ms':>9} | {'Pipe1st':>9} | {'Lay+NP ms':>9} | {'Joint ms':>9} | {'vsNat':>6} | {'vsPF':>6} | {'vsLayNP':>7}", flush=True)
    print("-" * 150, flush=True)
    for b_filter in ("TileLang", "Triton", None):
        sub = [r for r in results if (b_filter is None or r["backend"] == b_filter)]
        if not sub:
            continue
        if b_filter is not None:
            for r in sub:
                pf_v = r.get("pipefirst_ms", r["native_ms"])
                sp_pf = r.get("speedup_vs_pipefirst", r["speedup_vs_native"])
                print(
                    f"{r['backend']:<8} | {r['name']:<24} | {r['shape']:<20} | "
                    f"{r['native_ms']:9.4f} | {pf_v:9.4f} | {r['layonly_natpipe_ms']:9.4f} | {r['joint_ms']:9.4f} | "
                    f"{r['speedup_vs_native']:5.2f}x | {sp_pf:5.2f}x | {r['speedup_vs_layonly_natpipe']:6.2f}x",
                    flush=True,
                )
        gm_nat = math.exp(sum(math.log(r["speedup_vs_native"]) for r in sub) / len(sub))
        gm_pf = math.exp(sum(math.log(r.get("speedup_vs_pipefirst", r["speedup_vs_native"])) for r in sub) / len(sub))
        gm_lo = math.exp(sum(math.log(r["speedup_vs_layonly_natpipe"]) for r in sub) / len(sub))
        lbl = f"GEOMEAN ({b_filter or 'ALL'}, n={len(sub)})"
        print(f"{lbl:<58} | {'':>9} | {'':>9} | {'':>9} | {'':>9} | {gm_nat:5.2f}x | {gm_pf:5.2f}x | {gm_lo:6.2f}x", flush=True)
        print("-" * 150, flush=True)
    if not args.smoke:
        print(f"Saved unified A100 evaluation JSON -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
