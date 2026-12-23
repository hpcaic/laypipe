"""A100 (SM80) Fair Joint Layout x Pipeline Ablation Suite (`bench_a100_joint_ablation.py`).

Ports `bench_joint_ablation.py` to A100 (`A100_SPEC`, SM80, 1-Group `cp.async`, `mma.sync`) with:
- 100% auto-lowered LayPipe kernels from unmodified naive `@T.prim_func`
- Pointer-based Native Triton 3.7.1 Best-Tuned across identical tile x stages x warps space
- 5-Way Phase-Ordering Ablation (Native TL Best-Tuned, Pipeline-First, Layout-First, Alternating CD, LayPipe Joint)
- Search-Space 4-Stage Funnel & Reuse-R Piecewise Lower Envelope Schedule

Workloads:
  [H100-Ported (SM80-compatible)]
    1. marlin_fp8        (1024x4096x4096, float8_e4m3fn stored -> fp16 MMA)
    2. w8a16_swiglu_fp8  (1024x4096x4096, float8_e4m3fn stored -> fp16 MMA)
    3. llama3_ffn_fp8    (256x14336x4096, non-pow2 N=14336, float8_e4m3fn stored)
    4. gated             (2048x4096x4096, fp16)
    5. two_gemm          (512x16, 128x128x64, fp16 + 2x2 Register-Spill Matrix)
  [A100-Native Quantized / SM80 Tensor Core]
    6. marlin_int8       (1024x4096x4096, int8 stored -> fp16 MMA)
    7. marlin_w4a16      (1024x4096x4096, uint4 stored -> fp16 MMA)
    8. w8a16_swiglu_int8 (1024x4096x4096, int8 stored -> fp16 MMA)
    9. llama3_ffn_w4a16  (256x14336x4096, uint4 stored -> fp16 MMA)
   10. int8_fa           (B=16, H=64, S=4096, D=128, int8 m16n8k32)
"""

import json
import math
from dataclasses import dataclass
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
    PtxasLedger,
    TuneRecord,
    build_conditional_joint_pool,
    build_piecewise_r_schedule,
    ptxas_guided_tune,
    resource_key,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import extract_graph as tl_extract_graph
from laypipe.backends.tilelang import lower_and_compile as tl_lower_and_compile
from laypipe.runtime.repack import _pack_subbyte_last_dim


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


def is_all_g2s(graph: Any, lp: LayoutPlan) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        if c.loop_depth > 0 and c.scope == "reg":
            e = graph.edges.get(eid)
            if e is not None and graph.nodes[e.src_op].kind == "load":
                return False
            if "g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action:
                return False
    return True


def _plan_cache_key(jp: JointPlan) -> tuple[Any, ...]:
    p = jp.pipeline
    return (
        tuple(sorted(jp.tile.items())),
        jp.layout.native_equivalent,
        jp.layout.tag,
        tuple(sorted((eid, c.scope, c.call_action, c.swizzle, c.early_release) for eid, c in jp.layout.contracts.items())),
        p.num_stages,
        p.num_warps,
        tuple(sorted(p.versions.items())),
    )


@dataclass
class CachedEval:
    art: Any
    ledger: PtxasLedger
    ir_sha: str
    t_call_ms: float | None = None
    t_prep_ms: float = 0.0
    max_err: float = 1e9
    ok: bool = False
    compile_failed: bool = False


class WorkloadEvaluator:
    def __init__(self, raw_compile_fn, raw_bench_fn) -> None:
        self._raw_compile = raw_compile_fn
        self._raw_bench = raw_bench_fn
        self._by_plan: dict[tuple[Any, ...], CachedEval] = {}
        self._by_sha_bench: dict[str, tuple[float, float, float, bool]] = {}

    def compile(self, jp: JointPlan) -> tuple[Any, PtxasLedger, str]:
        k = _plan_cache_key(jp)
        ce = self._by_plan.get(k)
        if ce is not None:
            if ce.compile_failed:
                raise RuntimeError("cached compile failure")
            return ce.art, ce.ledger, ce.ir_sha
        try:
            art, led, sha = self._raw_compile(jp)
        except Exception:
            self._by_plan[k] = CachedEval(None, PtxasLedger(), "", compile_failed=True)
            raise
        self._by_plan[k] = CachedEval(art, led, sha)
        return art, led, sha

    def bench(self, art: Any, jp: JointPlan) -> tuple[float, float, float, bool]:
        k = _plan_cache_key(jp)
        ce = self._by_plan.get(k)
        if ce is not None and ce.t_call_ms is not None:
            return ce.t_call_ms, ce.t_prep_ms, ce.max_err, ce.ok
        sha = getattr(art, "ir_sha256", "")
        repack_sig = tuple(sorted(getattr(art, "repack_fns", {}).keys()))
        bkey = f"{sha}|{repack_sig}"
        if sha and bkey in self._by_sha_bench:
            tc, tp, err, ok = self._by_sha_bench[bkey]
        else:
            led = getattr(art, "ledger", None)
            if led is not None and led.smem_bytes > A100_SPEC.smem_cap_bytes:
                tc, tp, err, ok = 1e9, 0.0, 1e9, False
            else:
                try:
                    tc, tp, err, ok = self._raw_bench(art, jp)
                except Exception:
                    tc, tp, err, ok = 1e9, 0.0, 1e9, False
            if sha:
                self._by_sha_bench[bkey] = (tc, tp, err, ok)
        if ce is not None:
            ce.t_call_ms, ce.t_prep_ms, ce.max_err, ce.ok = tc, tp, err, ok
        return tc, tp, err, ok

    def eval_record(self, jp: JointPlan) -> TuneRecord | None:
        try:
            art, led, sha = self.compile(jp)
        except Exception:
            return None
        tc, tp, err, ok = self.bench(art, jp)
        if not ok:
            return None
        return TuneRecord(jp, led, sha, tc, tp, err, art)


def _fmt_rec(rec: TuneRecord | None) -> str:
    if rec is None:
        return "N/A"
    l = rec.ledger
    return (
        f"{rec.t_call_ms:.4f}ms | regs={l.regs_per_thread:3d} sp={l.spill_bytes:3d}B "
        f"smem={l.smem_bytes:6d}B cta={l.cta_per_sm} | {rec.plan.tile} {rec.plan.tag[:40]}"
    )


def run_a100_suite(
    name: str,
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]],
    evaluator: WorkloadEvaluator,
    triton_bench_fn: Callable[[], tuple[float, str]],
    *,
    max_stages: int = 4,
    joint_budget: int = 16,
) -> dict[str, Any]:
    print("\n" + "=" * 102)
    print(f"A100 JOINT WORKLOAD: {name}")
    print("=" * 102)

    g2s_by_tile = {}
    for tkey, (g, lps) in graph_by_tile.items():
        filtered = [lp for lp in lps if is_all_g2s(g, lp)]
        g2s_by_tile[tkey] = (g, filtered if filtered else lps)

    # 1. Native TL Best-Tuned across ALL tiles x stages(2..max)
    native_recs: list[TuneRecord] = []
    for tkey, (g, _) in g2s_by_tile.items():
        td = dict(tkey)
        nw = int(g.attrs.get("num_warps", td.get("threads", 128) // 32))
        for stg in range(2, max_stages + 1):
            jp = JointPlan(
                td, LayoutPlan("native_equivalent", native_equivalent=True),
                PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False),
                tag=f"native_s{stg}",
            )
            rec = evaluator.eval_record(jp)
            if rec is not None:
                native_recs.append(rec)
    native_best = min(native_recs, key=lambda r: r.t_call_ms)

    # 2. Pipeline-First: lock Native best (tile*, stages*), sweep ALL LayPipe layouts
    nat_tkey = tuple(sorted(native_best.plan.tile.items()))
    nat_pipe = native_best.plan.pipeline
    pf_recs: list[TuneRecord] = [native_best]
    for lp in g2s_by_tile[nat_tkey][1]:
        jp = JointPlan(
            dict(nat_tkey), lp,
            PipelinePlan(num_stages=nat_pipe.num_stages, num_warps=nat_pipe.num_warps, warp_specialize=False),
            tag=f"pf|{lp.tag[:32]}",
        )
        rec = evaluator.eval_record(jp)
        if rec is not None:
            pf_recs.append(rec)
    pipeline_first_best = min(pf_recs, key=lambda r: r.t_call_ms)

    # 3. Layout-First: pick 9D-minimal G2S layout per tile, then tune P(Phi*)
    lf_recs: list[TuneRecord] = []
    for tkey, (g, lps) in g2s_by_tile.items():
        if not lps:
            continue
        td = dict(tkey)
        nw = int(g.attrs.get("num_warps", td.get("threads", 128) // 32))
        phi_star = sorted(lps, key=resource_key)[0]
        for pipe in synthesize_pipelines(g, phi_star, A100_SPEC, max_stages=max_stages, num_warps=nw):
            jp = JointPlan(td, phi_star, pipe, tag=f"lf|{phi_star.tag[:24]}|s{pipe.num_stages}")
            rec = evaluator.eval_record(jp)
            if rec is not None:
                lf_recs.append(rec)
    layout_first_best = min(lf_recs, key=lambda r: r.t_call_ms) if lf_recs else native_best

    # 4. Alternating Coordinate Descent (3 iters) from Native Best
    alt_cur = native_best
    alt_tkey = tuple(sorted(alt_cur.plan.tile.items()))
    alt_g, alt_lps = g2s_by_tile[alt_tkey]
    alt_all_lps = [LayoutPlan("native_equivalent", native_equivalent=True)] + list(alt_lps)
    for _ in range(3):
        cur_p = alt_cur.plan.pipeline
        cand_a = [alt_cur]
        for lp in alt_all_lps:
            rec = evaluator.eval_record(JointPlan(dict(alt_tkey), lp, cur_p, tag=f"alt_L|{lp.tag[:24]}"))
            if rec is not None:
                cand_a.append(rec)
        best_a = min(cand_a, key=lambda r: r.t_call_ms)
        cur_l = best_a.plan.layout
        nw = int(alt_g.attrs.get("num_warps", dict(alt_tkey).get("threads", 128) // 32))
        pipes_b = (
            [PipelinePlan(num_stages=s, num_warps=nw, warp_specialize=False) for s in range(2, max_stages + 1)]
            if cur_l.native_equivalent
            else synthesize_pipelines(alt_g, cur_l, A100_SPEC, max_stages=max_stages, num_warps=nw)
        )
        cand_b = [best_a]
        for pipe in pipes_b:
            rec = evaluator.eval_record(JointPlan(dict(alt_tkey), cur_l, pipe, tag=f"alt_P|s{pipe.num_stages}"))
            if rec is not None:
                cand_b.append(rec)
        next_cur = min(cand_b, key=lambda r: r.t_call_ms)
        if next_cur.t_call_ms >= alt_cur.t_call_ms - 1e-6:
            alt_cur = next_cur
            break
        alt_cur = next_cur
    alt_cd_best = alt_cur

    # 5. LayPipe Joint (`ptxas_guided_tune` on A100_SPEC!)
    pool = build_conditional_joint_pool(
        g2s_by_tile, A100_SPEC, max_stages=max_stages, include_native=True, include_ws_profiles=False
    )
    joint_res = ptxas_guided_tune(
        g2s_by_tile, evaluator.compile, evaluator.bench, A100_SPEC,
        budget=joint_budget, max_stages=max_stages, per_bucket=4,
        include_native=True, include_ws_profiles=False,
    )
    joint_best = joint_res.best

    # 6. Native Triton (Pointer-based A100 Best-Tuned!)
    triton_ms, triton_cfg = triton_bench_fn()

    # 7. Reuse-R Piecewise Lower Envelope over all evaluated records
    all_recs = list({r.ir_sha256: r for r in (native_recs + pf_recs + lf_recs + list(joint_res.measured))}.values())
    pw_r = build_piecewise_r_schedule(all_recs)

    naive_cart = sum(len(lps) * max_stages for _, lps in g2s_by_tile.values())
    print(f"  [1] Native TL (Best-Tuned)     : {_fmt_rec(native_best)}")
    print(f"  [2] Pipeline-First (P* -> Phi) : {_fmt_rec(pipeline_first_best)}")
    print(f"  [3] Layout-First (G2S Phi*)    : {_fmt_rec(layout_first_best)}")
    print(f"  [4] Alternating CD (3 iters)   : {_fmt_rec(alt_cd_best)}")
    print(f"  [5] LayPipe Joint (A100 Mod 5) : {_fmt_rec(joint_best)}")
    tr_s = f"{triton_ms:.4f}ms" if math.isfinite(triton_ms) else "N/A"
    print(f"  [6] Native Triton (Best-Tuned) : {tr_s} | cfg={triton_cfg}")
    if joint_best is not None:
        sp_tl = native_best.t_call_ms / joint_best.t_call_ms
        sp_tr = triton_ms / joint_best.t_call_ms if math.isfinite(triton_ms) else float("nan")
        print(
            f"  >>> Speedup: vs Native TL={sp_tl:.3f}x | vs Native Triton={sp_tr:.3f}x | "
            f"vs Pipe-First={pipeline_first_best.t_call_ms / joint_best.t_call_ms:.3f}x | "
            f"vs Layout-First={layout_first_best.t_call_ms / joint_best.t_call_ms:.3f}x"
        )
    print(
        f"  >>> Funnel: Naive={naive_cart} -> HardGates={len(pool)} -> "
        f"Measured={len(joint_res.measured)} (ptxas_pruned={joint_res.pruned_by_ptxas}, dedup={joint_res.deduped_ir})"
    )
    if len(pw_r) >= 2:
        print("  >>> Piecewise Reuse-R Schedule:")
        for r_lo, r_hi, w in pw_r:
            hi_s = "inf" if math.isinf(r_hi) else f"{r_hi:.1f}"
            print(f"      R in [{r_lo:6.1f}, {hi_s:>6s}]: t_call={w.t_call_ms:.4f}ms, t_prep={w.t_prep_ms:.3f}ms | {w.plan.tag[:44]}")

    return {
        "name": name,
        "native_tl": {"ms": native_best.t_call_ms, "regs": native_best.ledger.regs_per_thread, "spill": native_best.ledger.spill_bytes, "smem": native_best.ledger.smem_bytes, "cta": native_best.ledger.cta_per_sm, "cfg": f"{native_best.plan.tile} {native_best.plan.tag}"},
        "pipeline_first": {"ms": pipeline_first_best.t_call_ms, "cfg": pipeline_first_best.plan.tag},
        "layout_first": {"ms": layout_first_best.t_call_ms, "cfg": layout_first_best.plan.tag},
        "alternating_cd": {"ms": alt_cd_best.t_call_ms, "cfg": alt_cd_best.plan.tag},
        "laypipe_joint": {"ms": joint_best.t_call_ms, "t_prep": joint_best.t_prep_ms, "regs": joint_best.ledger.regs_per_thread, "spill": joint_best.ledger.spill_bytes, "smem": joint_best.ledger.smem_bytes, "cta": joint_best.ledger.cta_per_sm, "cfg": f"{joint_best.plan.tile} {joint_best.plan.tag}"},
        "triton": {"ms": triton_ms if math.isfinite(triton_ms) else None, "cfg": triton_cfg},
        "funnel": {"naive": naive_cart, "hard_gates": len(pool), "measured": len(joint_res.measured), "pruned": joint_res.pruned_by_ptxas, "dedup": joint_res.deduped_ir},
        "piecewise_r": [
            {"r_lo": r_lo, "r_hi": ("inf" if math.isinf(r_hi) else r_hi), "t_call_ms": w.t_call_ms, "t_prep_ms": w.t_prep_ms, "tag": w.plan.tag}
            for r_lo, r_hi, w in pw_r
        ],
    }


# Import Triton kernels cleanly from bench_a100_layout_only
from benchmarks.bench_a100_layout_only import (
    _triton_gated_gemm,
    _triton_int8_fa,
    _triton_marlin_w4a16,
    _triton_marlin_w8a16,
    _triton_swiglu_w8a16,
    _triton_two_gemm,
)


def _make_marlin_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, w_dtype: str):
    if w_dtype == "uint4":
        @T.prim_func
        def main(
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
                for k in T.Pipelined(K // BK, num_stages=3):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = (T.Cast("float16", Wq_s[i, j]) - T.float16(8.0)) * S_f[j]
                    T.copy(W_f, W_s)
                    T.gemm(X_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return main

    @T.prim_func
    def main(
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
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
    return main


def eval_marlin_family(name: str, M: int, N: int, K: int, w_dtype: str, tile_configs):
    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * (0.02 if w_dtype == "uint4" else 0.1)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * (0.1 if w_dtype == "uint4" else 0.5) + (0.05 if w_dtype == "uint4" else 0.5)
    if w_dtype == "uint4":
        wq_log = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
        Wq = _pack_subbyte_last_dim(wq_log, 4).contiguous()
        ref = (X[:64].float() @ ((wq_log[:, :64].float() - 8.0) * S[:64].float()[None, :])).to(torch.float16)
    elif w_dtype == "int8":
        Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        ref = (X[:64].float() @ (Wq[:, :64].float() * S[:64].float()[None, :])).to(torch.float16)
    else:
        Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        ref = (X[:64].float() @ (Wq[:, :64].float() * S[:64].float()[None, :])).to(torch.float16)
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)

    pfs = {}
    graph_by_tile = {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_marlin_pf(M, N, K, BM, BN, BK, threads, w_dtype)
        g = tl_extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
        _, plans = solve_graph_layouts(g, A100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=A100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp):
        if "Wq_t" in art.repack_fns:
            t_prep = bench_ms(lambda: art.repack_fns["Wq_t"](Wq), warmup=5, rep=20)
            wq_in = art.repack_fns["Wq_t"](Wq)
        else:
            t_prep, wq_in = 0.0, Wq
        Y.fill_(float("nan"))
        art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.15:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, wq_in, S, Y)), t_prep, err, True

    def _triton():
        best = (float("inf"), "none")
        Y_tr = torch.empty((M, N), device="cuda", dtype=torch.float16)
        kern = _triton_marlin_w4a16 if w_dtype == "uint4" else _triton_marlin_w8a16
        for BM, BN, BK, threads in tile_configs:
            for stg in (2, 3, 4):
                try:
                    Y_tr.fill_(float("nan"))
                    kern[(M // BM, N // BN)](X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32)
                    torch.cuda.synchronize()
                    err = (Y_tr[:64, :64] - ref).abs().max().item()
                    if not math.isfinite(err) or err > 0.15:
                        continue
                    ms = bench_ms(lambda: kern[(M // BM, N // BN)](X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32))
                    if ms < best[0]:
                        best = (ms, f"{BM}x{BN}x{BK}_s{stg}_w{threads//32}")
                except Exception:
                    continue
        return best

    return run_a100_suite(name, graph_by_tile, WorkloadEvaluator(_compile, _bench), _triton, max_stages=4)


def eval_swiglu(name: str, w_dtype: str):
    M, N, K = 1024, 4096, 4096
    tile_configs = [(64, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(1)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.02
    if w_dtype == "int8":
        Wgq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        Wuq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    else:
        Wgq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Wuq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Sg = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Su = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    cg_r = X[:64].float() @ (Wgq[:, :64].float() * Sg[:64].float()[None, :])
    cu_r = X[:64].float() @ (Wuq[:, :64].float() * Su[:64].float()[None, :])
    ref = (torch.nn.functional.silu(cg_r) * cu_r).to(torch.float16)

    pfs = {}
    graph_by_tile = {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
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

        g = tl_extract_graph(pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC)
        _, plans = solve_graph_layouts(g, A100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp):
        t_prep = 0.0
        wg_in, wu_in = Wgq, Wuq
        if "Wgq_t" in art.repack_fns:
            t_prep += bench_ms(lambda: art.repack_fns["Wgq_t"](Wgq), warmup=5, rep=20)
            wg_in = art.repack_fns["Wgq_t"](Wgq)
        if "Wuq_t" in art.repack_fns:
            t_prep += bench_ms(lambda: art.repack_fns["Wuq_t"](Wuq), warmup=5, rep=20)
            wu_in = art.repack_fns["Wuq_t"](Wuq)
        Y.fill_(float("nan"))
        art.kernel(X, wg_in, Sg, wu_in, Su, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 0.15:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, wg_in, Sg, wu_in, Su, Y)), t_prep, err, True

    def _triton():
        best = (float("inf"), "none")
        Y_tr = torch.empty((M, N), device="cuda", dtype=torch.float16)
        for BM, BN, BK, threads in tile_configs:
            for stg in (2, 3, 4):
                try:
                    Y_tr.fill_(float("nan"))
                    _triton_swiglu_w8a16[(M // BM, N // BN)](X, Wgq, Sg, Wuq, Su, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32)
                    torch.cuda.synchronize()
                    err = (Y_tr[:64, :64] - ref).abs().max().item()
                    if not math.isfinite(err) or err > 0.15:
                        continue
                    ms = bench_ms(lambda: _triton_swiglu_w8a16[(M // BM, N // BN)](X, Wgq, Sg, Wuq, Su, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32))
                    if ms < best[0]:
                        best = (ms, f"{BM}x{BN}x{BK}_s{stg}_w{threads//32}")
                except Exception:
                    continue
        return best

    return run_a100_suite(name, graph_by_tile, WorkloadEvaluator(_compile, _bench), _triton, max_stages=4)


def eval_gated_gemm():
    M, N, K = 2048, 4096, 4096
    tile_configs = [(64, 64, 64, 128), (128, 128, 64, 256)]
    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.1
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = ((X[:64].float() * G[:, :64].float().t()) @ W[:, :64].float()).to(torch.float16)

    pfs = {}
    graph_by_tile = {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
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
                for k in T.Pipelined(K // BK, num_stages=3):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                    T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                    for i, j in T.Parallel(BM, BK):
                        A_f[i, j] = X_s[i, j] * G_s[j, i]
                    T.copy(A_f, A_s)
                    T.gemm(A_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

        g = tl_extract_graph(pf, static_weights=("G_t",), arch=A100_SPEC)
        _, plans = solve_graph_layouts(g, A100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("G_t",), arch=A100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp):
        if "G_t" in art.repack_fns:
            t_prep = bench_ms(lambda: art.repack_fns["G_t"](G), warmup=5, rep=20)
            g_in = art.repack_fns["G_t"](G)
        else:
            t_prep, g_in = 0.0, G
        Y.fill_(float("nan"))
        art.kernel(X, g_in, W, Y)
        torch.cuda.synchronize()
        err = (Y[:64, :64] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(X, g_in, W, Y)), t_prep, err, True

    def _triton():
        best = (float("inf"), "none")
        Y_tr = torch.empty((M, N), device="cuda", dtype=torch.float16)
        for BM, BN, BK, threads in tile_configs:
            for stg in (2, 3, 4):
                try:
                    Y_tr.fill_(float("nan"))
                    _triton_gated_gemm[(M // BM, N // BN)](X, G, W, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32)
                    torch.cuda.synchronize()
                    err = (Y_tr[:64, :64] - ref).abs().max().item()
                    if not math.isfinite(err) or err > 5e-2:
                        continue
                    ms = bench_ms(lambda: _triton_gated_gemm[(M // BM, N // BN)](X, G, W, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=threads // 32))
                    if ms < best[0]:
                        best = (ms, f"{BM}x{BN}x{BK}_s{stg}_w{threads//32}")
                except Exception:
                    continue
        return best

    return run_a100_suite("H100-Port: Gated GEMM (2048x4096x4096)", graph_by_tile, WorkloadEvaluator(_compile, _bench), _triton, max_stages=4)


def eval_two_gemm():
    BATCH, STEPS, M, N, K = 512, 16, 128, 128, 64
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

    pfs = {}
    graph_by_tile = {}
    for threads in (128, 256):
        tkey = (("threads", threads),)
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
                for step in T.Pipelined(STEPS, num_stages=2):
                    T.copy(A_t[bx, step, 0:M, 0:K], A_s)
                    T.copy(B_t[bx, step, 0:K, 0:N], B_s)
                    T.copy(D_t[bx, step, 0:M, 0:N], D_s)
                    T.gemm(A_s, B_s, C1_f, clear_accum=True)
                    for i, j in T.Parallel(M, N):
                        S_s[i, j] = T.Cast("float16", T.max(C1_f[i, j], T.float32(0.0)))
                    T.gemm(S_s, D_s, C2_f, transpose_A=True)
                T.copy(C2_f, Y_s)
                T.copy(Y_s, Y_t[bx, 0:N, 0:N])

        g = tl_extract_graph(pf, arch=A100_SPEC)
        _, plans = solve_graph_layouts(g, A100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=A100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp):
        Y.fill_(float("nan"))
        art.kernel(A, B, D, Y)
        torch.cuda.synchronize()
        err = (Y[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, 0.0, err, False
        return bench_ms(lambda: art.kernel(A, B, D, Y)), 0.0, err, True

    def _triton():
        best = (float("inf"), "none")
        Y_tr = torch.empty((BATCH, N, N), device="cuda", dtype=torch.float16)
        for nw in (4, 8):
            for stg in (2, 3):
                try:
                    Y_tr.fill_(float("nan"))
                    _triton_two_gemm[(BATCH,)](A, B, D, Y_tr, STEPS=STEPS, BM=M, BN=N, BK=K, num_stages=stg, num_warps=nw)
                    torch.cuda.synchronize()
                    err = (Y_tr[:1] - ref).abs().max().item()
                    if not math.isfinite(err) or err > 5e-2:
                        continue
                    ms = bench_ms(lambda: _triton_two_gemm[(BATCH,)](A, B, D, Y_tr, STEPS=STEPS, BM=M, BN=N, BK=K, num_stages=stg, num_warps=nw))
                    if ms < best[0]:
                        best = (ms, f"t{nw*32}_s{stg}")
                except Exception:
                    continue
        return best

    ev = WorkloadEvaluator(_compile, _bench)
    res = run_a100_suite("H100-Port: Two-GEMM Transpose (512x16, 128x128x64)", graph_by_tile, ev, _triton, max_stages=3)
    print("\n  --- Explicit A100 2x2 Register-Spill Matrix (Two-GEMM 128x128x64, s=2) ---")
    mat = {}
    for th in (128, 256):
        tkey = (("threads", th),)
        g, lps = graph_by_tile[tkey]
        dual_lp = next(p for p in lps if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites) and is_all_g2s(g, p))
        r_nat = ev.eval_record(JointPlan({"threads": th}, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=2, num_warps=th // 32, warp_specialize=False)))
        r_dual = ev.eval_record(JointPlan({"threads": th}, dual_lp, PipelinePlan(num_stages=2, num_warps=th // 32, warp_specialize=False)))
        print(
            f"    t={th:3d}: Native={r_nat.t_call_ms:.4f}ms (sp={r_nat.ledger.spill_bytes}B, smem={r_nat.ledger.smem_bytes}B) | "
            f"Dual-RS={r_dual.t_call_ms:.4f}ms (sp={r_dual.ledger.spill_bytes}B, smem={r_dual.ledger.smem_bytes}B)"
        )
        mat[str(th)] = {
            "native_ms": r_nat.t_call_ms, "native_spill": r_nat.ledger.spill_bytes, "native_smem": r_nat.ledger.smem_bytes,
            "dual_ms": r_dual.t_call_ms, "dual_spill": r_dual.ledger.spill_bytes, "dual_smem": r_dual.ledger.smem_bytes,
        }
    res["spill_matrix_2x2"] = mat
    return res


def eval_int8_fa():
    B, H, S, D = 16, 64, 4096, 128
    tile_configs = [(64, 64, 128), (64, 128, 128)]
    scale_val = (1.0 / (D ** 0.5)) * 1.44269504 * 0.01
    torch.manual_seed(7)
    Q = torch.randint(-8, 8, (B, H, D), dtype=torch.int8, device="cuda")
    K = torch.randint(-8, 8, (B, S, D), dtype=torch.int8, device="cuda")
    V = torch.randint(-8, 8, (B, S, D), dtype=torch.int8, device="cuda")
    VT = V.transpose(-1, -2).contiguous()
    O = torch.empty((B, H, D), dtype=torch.float16, device="cuda")
    O_ref_holder: list[torch.Tensor | None] = [None]

    pfs = {}
    graph_by_tile = {}
    for BM, BN, threads in tile_configs:
        tkey = (("BM", BM), ("BN", BN), ("threads", threads))
        @T.prim_func
        def pf(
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

        g = tl_extract_graph(pf, static_weights=("VT_t",), arch=A100_SPEC)
        _, plans = solve_graph_layouts(g, A100_SPEC)
        pk_p = [p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s(g, p)][:2]
        non_p = [p for p in plans if not any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and is_all_g2s(g, p)][:2]
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, pk_p + non_p)

    def _compile(jp):
        pf, g = pfs[tuple(sorted(jp.tile.items()))]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("VT_t",), arch=A100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp):
        if "VT_t" in art.repack_fns:
            t_prep = bench_ms(lambda: art.repack_fns["VT_t"](VT), warmup=5, rep=20)
            vt_in = art.repack_fns["VT_t"](VT)
        else:
            t_prep, vt_in = 0.0, VT
        O.fill_(float("nan"))
        art.kernel(Q, K, vt_in, O)
        torch.cuda.synchronize()
        if O_ref_holder[0] is None and jp.layout.native_equivalent:
            O_ref_holder[0] = O.clone()
        err = (O - O_ref_holder[0]).abs().max().item() if O_ref_holder[0] is not None else 0.0
        if not math.isfinite(err) or err > 0.25:
            return 1e9, t_prep, err, False
        return bench_ms(lambda: art.kernel(Q, K, vt_in, O)), t_prep, err, True

    def _triton():
        best = (float("inf"), "none")
        O_tr = torch.empty((B, H, D), dtype=torch.float16, device="cuda")
        for BM, BN, threads in tile_configs:
            for stg in (2, 3, 4):
                try:
                    O_tr.fill_(float("nan"))
                    _triton_int8_fa[(B * (H // BM),)](
                        Q, K, VT, O_tr, S, Q_LEN=H, D=D, BM=BM, BN=BN, SCALE_VAL=scale_val,
                        num_stages=stg, num_warps=threads // 32,
                    )
                    torch.cuda.synchronize()
                    err = (O_tr - O_ref_holder[0]).abs().max().item() if O_ref_holder[0] is not None else 0.0
                    if not math.isfinite(err) or err > 0.3:
                        continue
                    ms = bench_ms(lambda: _triton_int8_fa[(B * (H // BM),)](
                        Q, K, VT, O_tr, S, Q_LEN=H, D=D, BM=BM, BN=BN, SCALE_VAL=scale_val,
                        num_stages=stg, num_warps=threads // 32,
                    ))
                    if ms < best[0]:
                        best = (ms, f"{BM}x{BN}_s{stg}_w{threads//32}")
                except Exception:
                    continue
        return best

    return run_a100_suite("A100-Native: INT8 FlashAttention (B=16, H=64, S=4096, D=128)", graph_by_tile, WorkloadEvaluator(_compile, _bench), _triton, max_stages=4)


def main():
    print("=" * 102)
    print(f"A100 (SM80) JOINT LAYOUT x PIPELINE ABLATION SUITE | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 102)
    results = []
    # H100-Ported (SM80-compatible)
    results.append(eval_marlin_family("H100-Port: Marlin FP8-stored (1024x4096x4096)", 1024, 4096, 4096, "float8_e4m3fn", [(64, 64, 64, 128), (128, 128, 64, 256)]))
    results.append(eval_swiglu("H100-Port: W8A16 SwiGLU FP8-stored (1024x4096x4096)", "float8_e4m3fn"))
    results.append(eval_marlin_family("H100-Port: Llama3-70B FFN FP8-stored (256x14336x4096)", 256, 14336, 4096, "float8_e4m3fn", [(64, 64, 64, 128), (128, 128, 64, 256)]))
    results.append(eval_gated_gemm())
    results.append(eval_two_gemm())
    # A100-Native Quantized & SM80 Tensor Core
    results.append(eval_marlin_family("A100-Native: Marlin INT8 (1024x4096x4096)", 1024, 4096, 4096, "int8", [(64, 64, 64, 128), (128, 128, 64, 256)]))
    results.append(eval_marlin_family("A100-Native: Marlin W4A16 uint4 (1024x4096x4096)", 1024, 4096, 4096, "uint4", [(64, 64, 64, 128), (128, 128, 64, 256)]))
    results.append(eval_swiglu("A100-Native: W8A16 SwiGLU INT8 (1024x4096x4096)", "int8"))
    results.append(eval_marlin_family("A100-Native: Llama3-70B FFN W4A16 uint4 (256x14336x4096)", 256, 14336, 4096, "uint4", [(64, 64, 64, 128), (128, 128, 64, 256)]))
    results.append(eval_int8_fa())

    out_path = "a100_joint_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
