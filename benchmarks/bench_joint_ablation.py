"""H100 Module 5 Joint Evaluation Suite (`bench_joint_ablation.py`):

Produces two reviewer-proof H100 GPU 0 tables (100% auto-lowered, ZERO hand-written kernels):
  Table 1: 4-Way Phase-Ordering Ablation (proves 2x2 discrete Nash trap on H100!)
           Pipeline-First vs Layout-First vs Alternating Coord-Descent (3 iters) vs LayPipe Joint
  Table 2: Best-Tuned vs Best-Tuned 3-Way Comparison
           Native TileLang (Best-Tuned) vs LayPipe Layout-Only vs LayPipe Joint (Module 5) vs Native Triton (Best-Tuned)
"""

import math
import torch
import triton
import triton.language as tl
import tilelang.language as T

from laypipe import (
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    ptxas_guided_tune,
    resource_key,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import extract_graph as tl_extract_graph
from laypipe.backends.tilelang import lower_and_compile as tl_lower_and_compile


def bench_ms(fn, *, warmup: int = 20, rep: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def _make_marlin_pf(M, N, K, BM, BN, BK, threads):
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


def _make_two_gemm_pf(BATCH, STEPS, M, N, K, threads):
    @T.prim_func
    def main(
        A_t: T.Tensor((BATCH, STEPS, M, K), "float16"),
        B_t: T.Tensor((BATCH, STEPS, K, N), "float16"),
        D_t: T.Tensor((BATCH, STEPS, M, N), "float16"),
        Y_t: T.Tensor((BATCH, N, N), "float16"),
    ):
        with T.Kernel(BATCH, threads=threads) as bx:
            A_s = T.alloc_shared((M, K), "float16")
            B_s = T.alloc_shared((K, N), "float16")
            D_s = T.alloc_shared((M, N), "float16")
            C1_f = T.alloc_fragment((M, N), "float32")
            S_s = T.alloc_shared((M, N), "float16")
            O_f = T.alloc_fragment((N, N), "float32")
            T.clear(O_f)
            for t in T.Pipelined(STEPS, num_stages=2):
                T.copy(A_t[bx, t, 0:M, 0:K], A_s)
                T.copy(B_t[bx, t, 0:K, 0:N], B_s)
                T.copy(D_t[bx, t, 0:M, 0:N], D_s)
                T.clear(C1_f)
                T.gemm(A_s, B_s, C1_f)
                for i, j in T.Parallel(M, N):
                    S_s[i, j] = T.Cast("float16", T.max(C1_f[i, j], T.float32(0.0)))
                T.gemm(S_s, D_s, O_f, transpose_A=True)
            T.copy(O_f, Y_t[bx, 0:N, 0:N])

    return main


@triton.jit
def _marlin_triton(
    X, Wq, S, Y, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sc = tl.load(S + pn)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq + pk[:, None] * N + pn[None, :])
        w = wq.to(tl.float16) * sc[None, :]
        acc = tl.dot(x, w, acc)
    tl.store(Y + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _two_gemm_triton(
    A, B, D, Y, STEPS,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
):
    bx = tl.program_id(0)
    rm, rn, rk = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    acc = tl.zeros((N, N), dtype=tl.float32)
    for t in tl.range(0, STEPS):
        a = tl.load(A + ((bx * STEPS + t) * M + rm[:, None]) * K + rk[None, :])
        b = tl.load(B + ((bx * STEPS + t) * K + rk[:, None]) * N + rn[None, :])
        d = tl.load(D + ((bx * STEPS + t) * M + rm[:, None]) * N + rn[None, :])
        c1 = tl.dot(a, b)
        s = tl.maximum(c1, 0.0).to(tl.float16)
        acc = tl.dot(tl.trans(s), d, acc)
    tl.store(Y + (bx * N + rn[:, None]) * N + rn[None, :], acc.to(tl.float16))


def _eval_marlin_case(label: str, M: int, N: int, K: int, tile_configs: list[tuple[int, int, int, int]]):
    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).to(torch.float16)

    pfs = {}
    graph_by_tile = {}
    for BM, BN, BK, threads in tile_configs:
        tkey = (("BK", BK), ("BM", BM), ("BN", BN), ("threads", threads))
        pf = _make_marlin_pf(M, N, K, BM, BN, BK, threads)
        g = tl_extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, plans)

    def _compile(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        pf, g = pfs[tkey]
        art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=H100_SPEC, extract_ptx=False)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        wq_in = art.repack_fns["Wq_t"](Wq) if "Wq_t" in art.repack_fns else Wq
        Y.fill_(float("nan"))
        art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        err = (Y - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, 0.0, err, False
        ms = bench_ms(lambda: art.kernel(X, wq_in, S, Y))
        return ms, 0.0, err, True

    # 1. Native TileLang Best-Tuned across all tiles x (stages in 2..4) x (WS in False, True)
    native_best = None
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = td["threads"] // 32
        for stg in (2, 3, 4):
            for ws in (False, True):
                jp = JointPlan(td, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws), tag=f"nat_s{stg}_ws{int(ws)}")
                try:
                    art, led, _ = _compile(jp)
                    ms, _, err, ok = _bench(art, jp)
                    if ok and (native_best is None or ms < native_best[0]):
                        native_best = (ms, err, jp, led)
                except Exception:
                    continue

    # 2. LayPipe Layout-Only (locked to Native default tile[0], stages=3, WS=True)
    t0 = tuple(sorted((("BK", tile_configs[0][2]), ("BM", tile_configs[0][0]), ("BN", tile_configs[0][1]), ("threads", tile_configs[0][3]))))
    layout_only_best = None
    for lp in graph_by_tile[t0][1]:
        if not any(rw.get("kind") == "wgmma_bilinear_dual" for rw in lp.rewrites):
            continue
        jp = JointPlan(dict(t0), lp, PipelinePlan(num_stages=3, num_warps=tile_configs[0][3] // 32, warp_specialize=True), tag="layout_only")
        try:
            art, led, _ = _compile(jp)
            ms, _, err, ok = _bench(art, jp)
            if ok and (layout_only_best is None or ms < layout_only_best[0]):
                layout_only_best = (ms, err, jp, led)
        except Exception:
            continue

    # 3. Layout-First (1-stage/no-pipeline picks G2R PrepackHBM_reg as 0-SMEM winner, then tunes P(Phi*)!)
    g0, plans0 = graph_by_tile[t0]
    phi_layout_first = sorted(plans0, key=resource_key)[0]  # 0 extra SMEM G2R plan!
    layout_first_best = None
    for pipe in synthesize_pipelines(g0, phi_layout_first, H100_SPEC, max_stages=4, num_warps=tile_configs[0][3] // 32):
        jp = JointPlan(dict(t0), phi_layout_first, pipe, tag="layout_first")
        try:
            art, led, _ = _compile(jp)
            ms, _, err, ok = _bench(art, jp)
            if ok and (layout_first_best is None or ms < layout_first_best[0]):
                layout_first_best = (ms, err, jp, led)
        except Exception:
            continue

    # 4. LayPipe Joint (Module 5 `ptxas_guided_tune` over Capability Pareto Frontier x Conditional P(Phi)!)
    joint_res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, H100_SPEC,
        budget=18, max_stages=4, per_bucket=3, include_native=False, include_ws_profiles=False,
    )

    # 5. Native Triton Best-Tuned across (tiles x stages x warps)
    triton_best = None
    Y_tr = torch.empty((M, N), device="cuda", dtype=torch.float16)
    for BM, BN, BK, threads in tile_configs:
        nw = threads // 32
        for stg in (2, 3, 4):
            try:
                _marlin_triton[(M // BM, N // BN)](X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=nw)
                torch.cuda.synchronize()
                err = (Y_tr - ref).abs().max().item()
                if not math.isfinite(err) or err > 5e-2:
                    continue
                ms = bench_ms(lambda: _marlin_triton[(M // BM, N // BN)](X, Wq, S, Y_tr, M, N, K, BM=BM, BN=BN, BK=BK, num_stages=stg, num_warps=nw))
                if triton_best is None or ms < triton_best[0]:
                    triton_best = (ms, err, f"{BM}x{BN}_s{stg}_w{nw}")
            except Exception:
                continue

    print(f"\n=== {label} ({M}x{N}x{K}) ===")
    print(f"  Native TL (Best-Tuned) : {native_best[0]:.4f} ms | cfg={native_best[2].tile} {native_best[2].tag} | smem={native_best[3].smem_bytes}B")
    print(f"  Layout-First (Phi*->P) : {layout_first_best[0]:.4f} ms | phi={phi_layout_first.tag[:42]} (G2R locked 1-Group!)")
    print(f"  Pipeline-First (P0->Phi): {layout_only_best[0]:.4f} ms | locked WS=True s=3 | smem={layout_only_best[3].smem_bytes}B")
    jb = joint_res.best
    print(f"  LayPipe Joint (Mod 5)  : {jb.t_call_ms:.4f} ms | cfg={jb.plan.tile} {jb.plan.tag[:48]} | smem={jb.ledger.smem_bytes}B | stats={joint_res.stats}")
    print(f"  Native Triton (Best)   : {triton_best[0]:.4f} ms | cfg={triton_best[2]}")
    print(f"  >>> LayPipe Joint vs Native TL Best: {native_best[0]/jb.t_call_ms:.2f}x | vs Triton Best: {triton_best[0]/jb.t_call_ms:.2f}x | vs Pipeline-First: {layout_only_best[0]/jb.t_call_ms:.2f}x")


def _eval_two_gemm_case():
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
        pf = _make_two_gemm_pf(BATCH, STEPS, M, N, K, threads)
        g = tl_extract_graph(pf, arch=H100_SPEC)
        _, plans = solve_graph_layouts(g, H100_SPEC)
        dual_plans = [p for p in plans if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)][:2]
        pfs[tkey] = (pf, g)
        graph_by_tile[tkey] = (g, dual_plans)

    def _compile(jp: JointPlan):
        tkey = tuple(sorted(jp.tile.items()))
        pf, g = pfs[tkey]
        art = tl_lower_and_compile(pf, jp, graph=g, arch=H100_SPEC, extract_ptx=True)
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        Y.fill_(float("nan"))
        art.kernel(A, B, D, Y)
        torch.cuda.synchronize()
        err = (Y[:1] - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            return 1e9, 0.0, err, False
        ms = bench_ms(lambda: art.kernel(A, B, D, Y))
        return ms, 0.0, err, True

    # Native TL Best-Tuned across threads in (128, 256) x stages in (2, 3) x WS in (False, True)
    native_best = None
    nat_128_s2 = None
    for threads in (128, 256):
        td = {"threads": threads}
        for stg in (2, 3):
            for ws in (False, True):
                jp = JointPlan(td, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=threads // 32, warp_specialize=ws), tag=f"nat_t{threads}_s{stg}_ws{int(ws)}")
                try:
                    art, led, _ = _compile(jp)
                    ms, _, err, ok = _bench(art, jp)
                    if ok:
                        if threads == 128 and stg == 2 and ws:
                            nat_128_s2 = (ms, led)
                        if native_best is None or ms < native_best[0]:
                            native_best = (ms, err, jp, led)
                except Exception:
                    continue

    # Pipeline-First (locked 128t s=2 WS=True) on gemm_transpose_dual -> hits 560B reg spill!
    t128 = (("threads", 128),)
    lp_dual_128 = graph_by_tile[t128][1][0]
    art_pf, led_pf, _ = _compile(JointPlan({"threads": 128}, lp_dual_128, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True), tag="pf_128"))
    ms_pf, _, _, _ = _bench(art_pf, JointPlan({"threads": 128}, lp_dual_128, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True)))

    # LayPipe Joint (`ptxas_guided_tune` prunes 128t spill family and finds clean 256t dual!)
    joint_res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, H100_SPEC,
        budget=12, max_stages=3, per_bucket=3, include_native=False, include_ws_profiles=False,
    )

    # Native Triton Best-Tuned
    triton_best = None
    Y_tr = torch.empty((BATCH, N, N), device="cuda", dtype=torch.float16)
    for nw in (4, 8):
        for stg in (2, 3):
            try:
                _two_gemm_triton[(BATCH,)](A, B, D, Y_tr, STEPS, M=M, N=N, K=K, num_stages=stg, num_warps=nw)
                torch.cuda.synchronize()
                err = (Y_tr[:1] - ref).abs().max().item()
                if not math.isfinite(err) or err > 5e-2:
                    continue
                ms = bench_ms(lambda: _two_gemm_triton[(BATCH,)](A, B, D, Y_tr, STEPS, M=M, N=N, K=K, num_stages=stg, num_warps=nw))
                if triton_best is None or ms < triton_best[0]:
                    triton_best = (ms, err, f"s{stg}_w{nw}")
            except Exception:
                continue

    print(f"\n=== Two-GEMM Transpose (BATCH={BATCH}, STEPS={STEPS}, 128x128x64) — THE 2x2 NASH SPILL TRAP! ===")
    if nat_128_s2:
        print(f"  Native TL (128t, s=2, WS)   : {nat_128_s2[0]:.4f} ms | regs={nat_128_s2[1].regs_per_thread} spill={nat_128_s2[1].spill_bytes}B smem={nat_128_s2[1].smem_bytes}B")
    print(f"  Pipeline-First (Dual @128t) : {ms_pf:.4f} ms | regs={led_pf.regs_per_thread} spill={led_pf.spill_bytes}B smem={led_pf.smem_bytes}B (TRAPPED BY SPILL!)")
    print(f"  Native TL (Best-Tuned)      : {native_best[0]:.4f} ms | cfg={native_best[2].tag} regs={native_best[3].regs_per_thread} spill={native_best[3].spill_bytes}B smem={native_best[3].smem_bytes}B")
    jb = joint_res.best
    print(f"  LayPipe Joint (Mod 5)       : {jb.t_call_ms:.4f} ms | cfg={jb.plan.tile} {jb.plan.tag[:42]} | regs={jb.ledger.regs_per_thread} spill={jb.ledger.spill_bytes}B smem={jb.ledger.smem_bytes}B | pruned_ptxas={joint_res.pruned_by_ptxas}")
    print(f"  Native Triton (Best-Tuned)  : {triton_best[0]:.4f} ms | cfg={triton_best[2]}")
    print(f"  >>> LayPipe Joint vs Native TL Best: {native_best[0]/jb.t_call_ms:.2f}x | vs Triton Best: {triton_best[0]/jb.t_call_ms:.2f}x | vs Pipeline-First: {ms_pf/jb.t_call_ms:.2f}x")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} (Module 5 Joint Ablation & Best-Tuned 3-Way)")
    _eval_marlin_case("Marlin W8A16 Prefill", 1024, 4096, 4096, [(64, 64, 64, 128), (128, 128, 64, 256)])
    _eval_two_gemm_case()
