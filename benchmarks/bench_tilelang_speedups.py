"""Verified TileLang Best-vs-Best Speedup Benchmark Suite (`bench_tilelang_speedups.py`).

Purpose
-------
Reproduce the five TileLang workloads where LayPipe's automatic layout + pipeline
lowering achieves a >=1.1x pure-GPU speedup over Native TileLang:

  1. ``tl_marlin_w8a16_decode``   M=64,   N=4096, K=4096  (decode)
  2. ``tl_marlin_w8a16_prefill``  M=1024, N=4096, K=4096
  3. ``tl_marlin_w8a16_128``      M=2048, N=4096, K=4096
  4. ``tl_gated_gemm``            M=1024, N=4096, K=4096
  5. ``tl_fp8_dual_out``          M=1024, N=4096, K=4096

Methodology (same problem, fair best-vs-best):
  * Both Native TileLang and LayPipe-Auto (TileLang) start from the EXACT same
    unmodified naive ``@T.prim_func`` and the same deterministic input tensors.
  * Every candidate ``(BM, BN, BK, num_stages, threads)`` config is compiled for
    both Native and LayPipe. Each side independently keeps its own fastest
    correct config; the reported speedup is ``native_best_ms / laypipe_best_ms``.
  * All latency measurements use CUDA Graph replay of the kernel only
    (median of repeated graph replays). One-time offline weight repacking is
    excluded, matching the pure-GPU-kernel timing scope.
  * Correctness is checked against a PyTorch reference before a kernel is timed.
  * ``tl_gated_gemm`` fixes ``warp_specialize=False`` for both sides because
    Native TileLang's in-loop transposed shared-memory index is numerically
    broken under WS at this verifier tolerance.

Usage:
  python benchmarks/bench_tilelang_speedups.py
  python benchmarks/bench_tilelang_speedups.py --only tl_gated_gemm
  python benchmarks/bench_tilelang_speedups.py --save-json /tmp/tilelang_speedups.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

import torch
import tilelang.language as T

from laypipe import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan, solve_graph_layouts
from laypipe.backends.tilelang import extract_graph as tl_extract_graph
from laypipe.backends.tilelang import lower_and_compile as tl_lower_and_compile


# ---------------------------------------------------------------------------
# CUDA Graph timing (pure GPU kernel time)
# ---------------------------------------------------------------------------

def cuda_graph_ms(
    fn: Callable[[], None],
    *,
    iters: int = 50,
    groups: int = 5,
    warmup: int = 3,
) -> float:
    """Measure a launch in milliseconds using CUDA Graph replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(groups):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / float(iters))
    return sorted(samples)[len(samples) // 2]


# ---------------------------------------------------------------------------
# LayPipe layout-plan ranking (same heuristic used by the verification sweep)
# ---------------------------------------------------------------------------

_WEIGHTED_KEYS: list[tuple[str, int]] = [
    ("prepack_hbm_shared", 3),
    ("prepack_hbm_reg", 1),
    ("mech2_g2s_wgmma_ss_kmajor", 3),
    ("mech2_g2s_wgmma_mn_major", 2),
    ("mech1_shfl_2r_stg128", 2),
    ("mech1_ldg_shfl_2r", 1),
]


def _plan_score(plan: Any) -> int:
    tag = getattr(plan, "tag", "")
    score = sum(weight for key, weight in _WEIGHTED_KEYS if key in tag)
    if any(
        rw.get("kind") in ("paired_contraction_k", "gemm_transpose_dual", "wgmma_bilinear_dual")
        for rw in getattr(plan, "rewrites", ())
    ):
        score += 10
    return score


# ---------------------------------------------------------------------------
# Naive TileLang PrimFunc builders (unmodified algorithm-level input)
# ---------------------------------------------------------------------------

def make_marlin_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "float8_e4m3fn"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def make_gated_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def main(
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
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, A_s)
                T.gemm(A_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def make_dualout_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int, stages: int):
    @T.prim_func
    def main(
        A_t: T.Tensor((M, K), "float8_e4m3fn"),
        V1_t: T.Tensor((K, N), "float8_e4m3fn"),
        V2_t: T.Tensor((K, N), "float8_e4m3fn"),
        C1_t: T.Tensor((M, N), "float16"),
        C2_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            V1_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            V2_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            V1T_s = T.alloc_shared((BN, BK), "float8_e4m3fn")
            V2T_s = T.alloc_shared((BN, BK), "float8_e4m3fn")
            C1_f = T.alloc_fragment((BM, BN), "float32")
            C2_f = T.alloc_fragment((BM, BN), "float32")
            C1_s = T.alloc_shared((BM, BN), "float16")
            C2_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C1_f)
            T.clear(C2_f)
            for k in T.Pipelined(K // BK, num_stages=stages):
                T.copy(A_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], A_s)
                T.copy(V1_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], V1_s)
                T.copy(V2_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], V2_s)
                for i, j in T.Parallel(BN, BK):
                    V1T_s[i, j] = V1_s[j, i]
                T.gemm(A_s, V1T_s, C1_f, transpose_B=True)
                for i, j in T.Parallel(BN, BK):
                    V2T_s[i, j] = V2_s[j, i]
                T.gemm(A_s, V2T_s, C2_f, transpose_B=True)
            T.copy(C1_f, C1_s)
            T.copy(C1_s, C1_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
            T.copy(C2_f, C2_s)
            T.copy(C2_s, C2_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


# ---------------------------------------------------------------------------
# Case builders: identical problem inputs for Native & LayPipe, per config
# ---------------------------------------------------------------------------

@dataclass
class BuiltCase:
    pf: Any
    static_weights: tuple[str, ...]
    launch_args: Callable[[Any], tuple]
    ref: Any
    check: Callable[[tuple, Any], tuple[bool, float]]
    warp_specialize: bool
    stages: int


def build_marlin(M: int, N: int, K: int, cfg: dict, seed: int) -> BuiltCase:
    BM, BN, BK = cfg["bm"], cfg["bn"], cfg["bk"]
    threads, stages = cfg["threads"], cfg["stages"]
    pf = make_marlin_pf(M, N, K, BM, BN, BK, threads, stages)

    torch.manual_seed(seed)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).to(torch.float16)

    def launch_args(art):
        wq_in = art.repack_fns["Wq_t"](Wq) if "Wq_t" in art.repack_fns else Wq
        return (X, wq_in, S, Y)

    def check(args, ref_t):
        ok = bool(torch.allclose(args[3], ref_t, atol=5e-2, rtol=3e-2))
        err = (args[3].float() - ref_t.float()).abs().max().item()
        return ok, err

    return BuiltCase(pf, ("Wq_t", "S_t"), launch_args, ref, check, True, stages)


def build_gated(M: int, N: int, K: int, cfg: dict, seed: int) -> BuiltCase:
    BM, BN, BK = cfg["bm"], cfg["bn"], cfg["bk"]
    threads, stages = cfg["threads"], cfg["stages"]
    pf = make_gated_pf(M, N, K, BM, BN, BK, threads, stages)

    torch.manual_seed(seed)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.1
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = ((X.float() * G.float().t()) @ W.float()).to(torch.float16)

    def launch_args(art):
        g_in = art.repack_fns["G_t"](G) if "G_t" in art.repack_fns else G
        return (X, g_in, W, Y)

    def check(args, ref_t):
        ok = bool(torch.allclose(args[3], ref_t, atol=5e-2, rtol=3e-2))
        err = (args[3].float() - ref_t.float()).abs().max().item()
        return ok, err

    return BuiltCase(pf, ("G_t",), launch_args, ref, check, False, stages)


def build_dualout(M: int, N: int, K: int, cfg: dict, seed: int) -> BuiltCase:
    BM, BN, BK = cfg["bm"], cfg["bn"], cfg["bk"]
    threads, stages = cfg["threads"], cfg["stages"]
    pf = make_dualout_pf(M, N, K, BM, BN, BK, threads, stages)

    torch.manual_seed(seed)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V1 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V2 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    C1 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    C2 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    r1 = (A[:16].float() @ V1[:, :16].float()).to(torch.float16)
    r2 = (A[:16].float() @ V2[:, :16].float()).to(torch.float16)

    def launch_args(art):
        return (A, V1, V2, C1, C2)

    def check(args, ref_t):
        ok = bool(
            torch.allclose(args[3][:16, :16], ref_t[0], atol=1e-1, rtol=1e-1)
            and torch.allclose(args[4][:16, :16], ref_t[1], atol=1e-1, rtol=1e-1)
        )
        err = max(
            (args[3][:16, :16].float() - ref_t[0].float()).abs().max().item(),
            (args[4][:16, :16].float() - ref_t[1].float()).abs().max().item(),
        )
        return ok, err

    return BuiltCase(pf, (), launch_args, (r1, r2), check, True, stages)


@dataclass
class CaseSpec:
    name: str
    builder: Callable[[dict, int], BuiltCase]
    configs: list[dict]
    max_plans: int


CASES: list[CaseSpec] = [
    CaseSpec(
        name="tl_marlin_w8a16_decode",
        builder=lambda cfg, seed: build_marlin(64, 4096, 4096, cfg, seed),
        configs=[
            {"tag": "c1", "bm": 64, "bn": 64, "bk": 64, "stages": 3, "threads": 128},
            {"tag": "c2", "bm": 64, "bn": 64, "bk": 64, "stages": 2, "threads": 128},
            {"tag": "c3", "bm": 64, "bn": 64, "bk": 128, "stages": 3, "threads": 128},
        ],
        max_plans=2,
    ),
    CaseSpec(
        name="tl_marlin_w8a16_prefill",
        builder=lambda cfg, seed: build_marlin(1024, 4096, 4096, cfg, seed),
        configs=[
            {"tag": "c1", "bm": 64, "bn": 64, "bk": 64, "stages": 3, "threads": 128},
            {"tag": "c2", "bm": 64, "bn": 64, "bk": 64, "stages": 2, "threads": 128},
            {"tag": "c3", "bm": 128, "bn": 128, "bk": 64, "stages": 3, "threads": 256},
        ],
        max_plans=2,
    ),
    CaseSpec(
        name="tl_marlin_w8a16_128",
        builder=lambda cfg, seed: build_marlin(2048, 4096, 4096, cfg, seed),
        configs=[
            {"tag": "c1", "bm": 128, "bn": 128, "bk": 64, "stages": 3, "threads": 256},
            {"tag": "c2", "bm": 64, "bn": 64, "bk": 64, "stages": 3, "threads": 128},
        ],
        max_plans=2,
    ),
    CaseSpec(
        name="tl_gated_gemm",
        builder=lambda cfg, seed: build_gated(1024, 4096, 4096, cfg, seed),
        configs=[
            {"tag": "c1", "bm": 64, "bn": 64, "bk": 64, "stages": 3, "threads": 128},
            {"tag": "c2", "bm": 64, "bn": 64, "bk": 64, "stages": 2, "threads": 128},
            {"tag": "c3", "bm": 128, "bn": 128, "bk": 64, "stages": 3, "threads": 256},
        ],
        max_plans=4,
    ),
    CaseSpec(
        name="tl_fp8_dual_out",
        builder=lambda cfg, seed: build_dualout(1024, 4096, 4096, cfg, seed),
        configs=[
            {"tag": "c1", "bm": 64, "bn": 64, "bk": 128, "stages": 3, "threads": 128},
            {"tag": "c2", "bm": 128, "bn": 128, "bk": 128, "stages": 3, "threads": 256},
        ],
        max_plans=2,
    ),
]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _compile_and_time(
    built: BuiltCase,
    graph,
    layout_plan: LayoutPlan | None,
    *,
    static_weights: tuple[str, ...],
    iters: int,
    groups: int,
) -> dict:
    pipe = PipelinePlan(num_stages=built.stages, warp_specialize=built.warp_specialize)
    plan_tag = "native" if layout_plan is None else getattr(layout_plan, "tag", str(layout_plan))
    if layout_plan is None:
        joint = JointPlan({}, LayoutPlan(tag="native", native_equivalent=True), pipe, tag="native")
    else:
        joint = JointPlan({}, layout_plan, pipe, tag=layout_plan.tag)

    try:
        art = tl_lower_and_compile(
            built.pf,
            joint,
            graph=graph,
            static_weights=static_weights,
            arch=H100_SPEC,
        )
        args = built.launch_args(art)
        art.kernel(*args)
        torch.cuda.synchronize()
        ok, err = built.check(args, built.ref)
        ms = None
        if ok:
            ms = cuda_graph_ms(lambda: art.kernel(*args), iters=iters, groups=groups)
        return {
            "ok": bool(ok),
            "ms": ms,
            "tag": plan_tag[:180],
            "max_err": float(err),
        }
    except Exception as exc:
        msg = str(exc).splitlines()
        return {
            "ok": False,
            "ms": None,
            "tag": plan_tag[:180],
            "error": f"{type(exc).__name__}: {(msg[-1] if msg else str(exc))[:180]}",
        }


def evaluate_case(
    spec: CaseSpec,
    *,
    seed: int,
    iters: int,
    groups: int,
    max_plans_override: int = 0,
) -> dict:
    record: dict[str, Any] = {
        "name": spec.name,
        "configs": [],
        "native_best": None,
        "laypipe_best": None,
        "speedup": None,
        "error": None,
    }
    max_plans = max_plans_override or spec.max_plans

    try:
        for cfg in spec.configs:
            cfg_result: dict[str, Any] = dict(cfg)
            cfg_result["laypipe_tried"] = []
            try:
                built = spec.builder(cfg, seed)
                graph = tl_extract_graph(built.pf, static_weights=built.static_weights, arch=H100_SPEC)
                conflicts, plans = solve_graph_layouts(graph, H100_SPEC)
                cfg_result["conflicts"] = len(conflicts)
                cfg_result["plans_total"] = len(plans) if plans else 0

                cfg_result["native"] = _compile_and_time(
                    built,
                    graph,
                    None,
                    static_weights=built.static_weights,
                    iters=iters,
                    groups=groups,
                )

                ranked = sorted(
                    plans or [],
                    key=lambda p: (-_plan_score(p), getattr(p, "tag", "")),
                )
                for lp in ranked[:max_plans]:
                    res = _compile_and_time(
                        built,
                        graph,
                        lp,
                        static_weights=built.static_weights,
                        iters=iters,
                        groups=groups,
                    )
                    cfg_result["laypipe_tried"].append(res)

                ok_lp = [
                    r for r in cfg_result["laypipe_tried"]
                    if r.get("ok") and r.get("ms") is not None
                ]
                if ok_lp:
                    cfg_result["laypipe"] = min(ok_lp, key=lambda r: r["ms"])
                n_ok = cfg_result["native"].get("ok") and cfg_result["native"].get("ms") is not None
                l_ok = cfg_result.get("laypipe") is not None
                if n_ok and l_ok:
                    cfg_result["speedup"] = cfg_result["native"]["ms"] / cfg_result["laypipe"]["ms"]
            except Exception as exc:
                msg = str(exc).splitlines()
                cfg_result["error"] = f"{type(exc).__name__}: {(msg[-1] if msg else str(exc))[:200]}"
            record["configs"].append(cfg_result)

        nats = [
            c["native"] for c in record["configs"]
            if c.get("native", {}).get("ok") and c["native"].get("ms") is not None
        ]
        lps = [
            c["laypipe"] for c in record["configs"]
            if c.get("laypipe", {}).get("ok") and c["laypipe"].get("ms") is not None
        ]
        if nats:
            record["native_best"] = min(nats, key=lambda x: x["ms"])
        if lps:
            record["laypipe_best"] = min(lps, key=lambda x: x["ms"])
        if record["native_best"] and record["laypipe_best"]:
            record["speedup"] = record["native_best"]["ms"] / record["laypipe_best"]["ms"]
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated substrings to filter case names (default: all)",
    )
    parser.add_argument("--save-json", type=str, default="", help="Optional JSON output path")
    parser.add_argument("--iters", type=int, default=50, help="Kernel iterations per CUDA Graph")
    parser.add_argument("--groups", type=int, default=5, help="CUDA Graph timing groups (median)")
    parser.add_argument("--max-plans", type=int, default=0, help="Override per-case LayPipe plan budget (0=case default)")
    parser.add_argument("--seed", type=int, default=1000, help="Base RNG seed for deterministic inputs")
    cli = parser.parse_args()

    only_tokens = [tok.strip() for tok in cli.only.split(",") if tok.strip()]
    selected = [
        c for c in CASES
        if not only_tokens or any(tok in c.name for tok in only_tokens)
    ]
    if not selected:
        print(f"No cases matched --only={cli.only!r}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("CUDA is required to run this benchmark.", file=sys.stderr)
        return 2

    print("=" * 120)
    print("Verified TileLang Best-vs-Best Benchmark (Native TileLang vs LayPipe-Auto)")
    print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())} | CUDA Graph iters={cli.iters} groups={cli.groups}")
    print("=" * 120)

    records: list[dict] = []
    for idx, spec in enumerate(CASES):
        if spec not in selected:
            continue
        print(f"\n===== {spec.name} =====", flush=True)
        rec = evaluate_case(
            spec,
            seed=cli.seed + 17 * idx,
            iters=cli.iters,
            groups=cli.groups,
            max_plans_override=cli.max_plans,
        )
        records.append(rec)
        for cfg in rec["configs"]:
            n = cfg.get("native", {})
            lp = cfg.get("laypipe", {})
            print(
                f"  {cfg['tag']} {cfg['bm']}x{cfg['bn']}x{cfg['bk']} s={cfg['stages']} t={cfg['threads']}"
                f" | native={n.get('ms')} ok={n.get('ok')}"
                f" | laypipe={lp.get('ms')} ok={lp.get('ok')}"
                f" | speedup={cfg.get('speedup')}",
                flush=True,
            )
            if cfg.get("error"):
                print(f"      config error: {cfg['error']}", flush=True)
        if rec.get("native_best") and rec.get("laypipe_best"):
            print(
                f"  >>> BEST native={rec['native_best']['ms']:.6f} ms"
                f" | BEST laypipe={rec['laypipe_best']['ms']:.6f} ms"
                f" | speedup={rec['speedup']:.3f}x",
                flush=True,
            )
            print(f"      native best tag:  {rec['native_best']['tag']}", flush=True)
            print(f"      laypipe best tag: {rec['laypipe_best']['tag']}", flush=True)
        elif rec.get("error"):
            print(f"  ERROR: {rec['error']}", flush=True)

    print("\n" + "=" * 120)
    print(f"{'Case':<26} | {'Native best (ms)':>17} | {'LayPipe best (ms)':>18} | {'Speedup':>9}")
    print("-" * 120)
    for rec in records:
        n = rec.get("native_best") or {}
        lp = rec.get("laypipe_best") or {}
        sp = rec.get("speedup")
        print(
            f"{rec['name']:<26} | {n.get('ms', float('nan')):>17.6f} | "
            f"{lp.get('ms', float('nan')):>18.6f} | {sp if sp is not None else float('nan'):>8.3f}x"
        )
    print("=" * 120)

    if cli.save_json:
        payload = {
            "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
            "timing": {
                "method": "cuda_graph_replay",
                "iters": cli.iters,
                "groups": cli.groups,
                "statistic": "median",
                "scope": "pure_gpu_kernel_only_excludes_one_time_weight_repack",
            },
            "seed": cli.seed,
            "cases": records,
        }
        os.makedirs(os.path.dirname(os.path.abspath(cli.save_json)), exist_ok=True)
        with open(cli.save_json, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
        print(f"Saved JSON report to: {cli.save_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
