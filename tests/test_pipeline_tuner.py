"""Tests for LayPipe Module 5 (`core/pipeline.py`, `core/tuner.py`, `backends/tilelang/pipeline_lower.py`).

Verifies:
1. Contract-driven conditional pipeline synthesis: `G2R` plans NEVER get `WS=True`, `A100` locks 1-Group,
   while `shared` async plans emit 1-Group + 2-Group symmetric & asymmetric `Early_Release` schedules.
2. All 4 deterministic physical hard gates (3-phase SMEM wall, WS/G2R legality, reg-file conservation,
   same-stage register-fragment invariant, trip_count cap).
3. Exact reuse-R amortization & piecewise lower-envelope break-even schedule (`build_piecewise_r_schedule`).
4. `ptxas`-First dead-family pruning (spill kill + IR SHA-256 deduplication) in `ptxas_guided_tune`.
5. Real H100 E2E GPU test: `ptxas_guided_tune` + TileLang `1-Group tl_pipeline_stage` + `2-Group T.WSSchedule`
   + real `dyn_shared_memory_buf` + `ptxas -v` register/spill ledger on Marlin W8A16!
"""

import pytest
import torch
import tilelang.language as T

import laypipe
from laypipe import (
    A100_SPEC,
    H100_SPEC,
    CarrierContract,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    PtxasLedger,
    TuneRecord,
    amortized_latency,
    build_piecewise_r_schedule,
    check_hard_gates,
    estimate_plan_smem_bytes,
    materialize_sched_graph,
    ptxas_guided_tune,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import extract_graph, lower_and_compile


def _make_marlin_pf(M=128, N=256, K=256, BM=64, BN=64, BK=64, threads=128):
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


def test_conditional_pipeline_synthesis_and_4_hard_gates():
    pf = _make_marlin_pf(K=512)
    g = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)

    # 1. Shared PrepackHBM plan -> generates BOTH 1-Group AND 2-Group (incl. asymmetric Early_Release!)
    lp_shared = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]
    pipes_h100 = synthesize_pipelines(g, lp_shared, H100_SPEC, max_stages=4, num_warps=4)
    assert any(not p.warp_specialize for p in pipes_h100)
    assert any(p.warp_specialize for p in pipes_h100)
    # Must include asymmetric Early_Release depth where Wq_s uses fewer versions than X_s!
    assert any(p.warp_specialize and len(set(p.versions.values())) >= 2 for p in pipes_h100)

    # 2. A100 arch -> NEVER generates warp_specialize=True!
    pipes_a100 = synthesize_pipelines(g, lp_shared, A100_SPEC, max_stages=4, num_warps=4)
    assert all(not p.warp_specialize for p in pipes_a100)

    # 3. G2R PrepackHBM_reg plan -> NEVER generates warp_specialize=True (Gate 2)!
    lp_g2r = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_reg" for c in p.contracts.values())
    ][0]
    pipes_g2r = synthesize_pipelines(g, lp_g2r, H100_SPEC, max_stages=4, num_warps=4)
    assert all(not p.warp_specialize for p in pipes_g2r)
    ok_bad_ws, reason = check_hard_gates(
        g, JointPlan({}, lp_g2r, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=True)), H100_SPEC
    )
    assert not ok_bad_ws and "G2R" in reason

    # 4. Gate 1 (SMEM OOM), Gate 3 (reg-file overflow), Gate 4 (same-stage reg split & trip_count cap)
    ok_oom, r_oom = check_hard_gates(
        g, JointPlan({}, lp_shared, PipelinePlan(num_stages=40, num_warps=4, warp_specialize=False)), H100_SPEC
    )
    assert not ok_oom and "SMEM OOM" in r_oom

    ok_reg, r_reg = check_hard_gates(
        g,
        JointPlan({}, lp_shared, PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True), reg_profile=(128, 256)),
        H100_SPEC,
    )
    assert not ok_reg and "Reg file" in r_reg

    # Same-stage register-fragment split MUST be rejected by Gate 4!
    sg = materialize_sched_graph(g, lp_shared)
    reg_dep = [d for d in sg.deps if sg.bufs[d.buf_id].scope == "reg" and d.iter_dist == 0][0]
    bad_stage_pipe = PipelinePlan(
        stages={reg_dep.prod_op: 1, reg_dep.cons_op: 2}, num_stages=3, num_warps=4, warp_specialize=False
    )
    ok_reg_st, r_reg_st = check_hard_gates(g, JointPlan({}, lp_shared, bad_stage_pipe), H100_SPEC, sgraph=sg)
    assert not ok_reg_st and "Reg edge" in r_reg_st

    # 3-phase SMEM estimation: asymmetric depth (X=3, Wq=2) strictly < symmetric (X=3, Wq=3)!
    sym_p = [p for p in pipes_h100 if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) == 1][0]
    asym_p = [p for p in pipes_h100 if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) >= 2][0]
    assert estimate_plan_smem_bytes(sg, asym_p) < estimate_plan_smem_bytes(sg, sym_p)


def test_piecewise_r_amortization_and_ptxas_first_pruning():
    # 1. Exact piecewise break-even R:
    #    on-the-fly: t_call=1.0ms, t_prep=0.0ms
    #    prepack:    t_call=0.5ms, t_prep=5.0ms  -> break-even at R* = 5.0 / (1.0 - 0.5) = 10.0!
    r_otf = TuneRecord(JointPlan({}, LayoutPlan("otf"), PipelinePlan()), PtxasLedger(), "h1", t_call_ms=1.0, t_prep_ms=0.0)
    r_pre = TuneRecord(JointPlan({}, LayoutPlan("pre"), PipelinePlan()), PtxasLedger(), "h2", t_call_ms=0.5, t_prep_ms=5.0)
    r_dom = TuneRecord(JointPlan({}, LayoutPlan("dom"), PipelinePlan()), PtxasLedger(), "h3", t_call_ms=1.2, t_prep_ms=2.0)

    pw = build_piecewise_r_schedule([r_otf, r_pre, r_dom])
    assert len(pw) == 2
    assert pw[0][2].plan.layout.tag == "otf" and abs(pw[0][1] - 10.0) < 1e-6
    assert pw[1][2].plan.layout.tag == "pre" and abs(pw[1][0] - 10.0) < 1e-6
    assert amortized_latency(r_otf, 5) < amortized_latency(r_pre, 5)
    assert amortized_latency(r_pre, 20) < amortized_latency(r_otf, 20)

    # 2. ptxas-First spill pruning + IR SHA-256 deduplication in `ptxas_guided_tune`
    pf = _make_marlin_pf(K=512)
    g = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)

    benched_tags: list[str] = []

    def fake_compile(jp: JointPlan):
        # Force 2-Group WS family to report 512B spill -> MUST prune remaining deeper WS stages in same family!
        spill = 512 if (not jp.layout.native_equivalent and jp.pipeline.warp_specialize) else 0
        sha = f"{jp.layout.tag}_{jp.pipeline.warp_specialize}_{jp.pipeline.num_stages}_{jp.reg_profile}"
        led = PtxasLedger(regs_per_thread=128, spill_bytes=spill, smem_bytes=24576, cta_per_sm=2, async_cp_count=2)
        return jp, led, sha

    def fake_bench(art, jp: JointPlan):
        benched_tags.append(jp.tag)
        ms = 0.40 if jp.layout.native_equivalent else (0.13 if not jp.pipeline.warp_specialize else 0.19)
        return ms, 0.0, 0.001, True

    res = ptxas_guided_tune(
        {(("BM", 64), ("BN", 64), ("BK", 64)): (g, plans)},
        fake_compile, fake_bench, H100_SPEC, budget=12, max_stages=4,
    )
    assert res.best is not None and abs(res.best.t_call_ms - 0.13) < 1e-6
    assert res.pruned_by_ptxas >= 1
    assert all("ws_" not in t or "native" in t for t in benched_tags)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_e2e_gpu_joint_tune_marlin_1group_and_ws_schedule():
    """Real H100 E2E test: `ptxas_guided_tune` compiles & benchmarks Native + 1-Group `tl_pipeline_stage`
    + 2-Group `T.WSSchedule` with real `dyn_shared_memory_buf` & `ptxas -v` register/spill ledger!
    """
    M, N, K = 1024, 2048, 2048
    pf = _make_marlin_pf(M=M, N=N, K=K, BM=64, BN=64, BK=64, threads=128)
    g = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_shared = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]

    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).to(torch.float16)

    def _compile(jp: JointPlan):
        art = lower_and_compile(
            pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=H100_SPEC, extract_ptx=True
        )
        return art, art.ledger, art.ir_sha256

    def _bench(art, jp: JointPlan):
        wq_in = art.repack_fns["Wq_t"](Wq) if "Wq_t" in art.repack_fns else Wq
        Y.fill_(float("nan"))
        art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        err = (Y - ref).abs().max().item()
        if err > 5e-2:
            return 1e9, 0.0, err, False
        for _ in range(10):
            art.kernel(X, wq_in, S, Y)
        torch.cuda.synchronize()
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(30):
            art.kernel(X, wq_in, S, Y)
        e_ev.record()
        torch.cuda.synchronize()
        return s_ev.elapsed_time(e_ev) / 30.0, 0.0, err, True

    res = ptxas_guided_tune(
        {(("BM", 64), ("BN", 64), ("BK", 64)): (g, [lp_shared])},
        _compile, _bench, H100_SPEC, budget=6, max_stages=3, include_ws_profiles=False,
    )
    assert res.best is not None
    assert res.best.max_err < 1e-2
    assert res.best.ledger.regs_per_thread > 0
    assert res.best.ledger.smem_bytes > 0
    # Must have successfully measured BOTH a 1-Group and a 2-Group WSSchedule candidate on H100!
    assert any((not r.plan.layout.native_equivalent) and (not r.plan.pipeline.warp_specialize) for r in res.measured)
    assert any((not r.plan.layout.native_equivalent) and r.plan.pipeline.warp_specialize for r in res.measured)
    assert not res.best.plan.layout.native_equivalent


def test_audit_regressions_f2_guard_trans_compose_clone_smem_and_monotonic_spill():
    """Regression coverage for Step 1–5 audit fixes."""
    from laypipe.core.ir import CarrierContract, Edge, Graph, HbmBoundary, LoopInfo, Node
    from laypipe.frontends.triton import extract_ttir_graph

    # 1. HbmBoundary.can_fold_to_f2 rejects empty bit_strides & non-positive dynamic dims
    assert HbmBoundary("X", "float16", 16, 0, (), (64, 64)).can_fold_to_f2() is False
    assert HbmBoundary("X", "float16", 16, 0, (2, 4), (-1, 64)).can_fold_to_f2() is False

    # 2. Triton chained double-transpose cancels both view_matrix and view_perm to None (identity!)
    ttir = """
module {
  tt.func public @double_t(%x: !tt.ptr<f16>, %y: !tt.ptr<f16>) {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %2 = tt.broadcast %1 : tensor<64x1xi32> -> tensor<64x64xi32>
    %c64 = arith.constant dense<64> : tensor<64x64xi32>
    %3 = arith.muli %2, %c64 : tensor<64x64xi32>
    %4 = tt.expand_dims %0 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %5 = tt.broadcast %4 : tensor<1x64xi32> -> tensor<64x64xi32>
    %6 = arith.addi %3, %5 : tensor<64x64xi32>
    %7 = tt.splat %x : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
    %8 = tt.addptr %7, %6 : tensor<64x64x!tt.ptr<f16>>, tensor<64x64xi32>
    %a = tt.load %8 : tensor<64x64x!tt.ptr<f16>>
    %t1 = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x64xf16> -> tensor<64x64xf16>
    %t2 = tt.trans %t1 {order = array<i32: 1, 0>} : tensor<64x64xf16> -> tensor<64x64xf16>
    %9 = tt.splat %y : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
    %10 = tt.addptr %9, %6 : tensor<64x64x!tt.ptr<f16>>, tensor<64x64xi32>
    tt.store %10, %t2 : tensor<64x64x!tt.ptr<f16>>
    tt.return
  }
}
"""
    g_tt = extract_ttir_graph(ttir)
    assert len(g_tt.edges) == 1
    e0 = next(iter(g_tt.edges.values()))
    assert e0.view_matrix is None and e0.view_perm is None

    # 3. Secondary `new_buf` clone on same Load buffer name is charged V=1 (NOT V=num_stages!)
    g_fork = Graph(
        name="fork_clone", frontend="tilelang",
        nodes={
            0: Node(0, "load", "ld_kv", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            1: Node(1, "wgmma", "qk", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float32", elem_bits=32),
            2: Node(2, "wgmma", "pv", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float32", elem_bits=32),
        },
        edges={
            0: Edge(0, 0, 1, "rhs", (64, 64), "float16", 16, buffer_name="KV_s"),
            1: Edge(1, 0, 2, "rhs", (64, 64), "float16", 16, buffer_name="KV_s"),
        },
        loops={0: LoopInfo(0, depth=1, trip_count_est=16, is_pipelined=True)},
    )
    lp_clone = LayoutPlan(
        tag="fork_clone",
        contracts={
            0: CarrierContract(0, "shared", loop_id=0, loop_depth=1, tile_bytes=8192, extra_smem_bytes=0, can_async_copy=True),
            1: CarrierContract(1, "shared", loop_id=0, loop_depth=1, tile_bytes=8192, extra_smem_bytes=8192, can_async_copy=False, call_action="mech3_smem_new_buf"),
        },
    )
    sg_fork = materialize_sched_graph(g_fork, lp_clone)
    # 3 stages * 8192B primary + 1 * 8192B clone = 32768B (NOT 6 * 8192B = 49152B!)
    assert estimate_plan_smem_bytes(sg_fork, PipelinePlan(num_stages=3, warp_specialize=False)) == 4 * 8192

    # 4. Monotonic spill pruning: if s=4 spills, s=2 in same family MUST still be evaluated!
    pf = _make_marlin_pf(K=512)
    g = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_sh = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]
    seen_stages: list[int] = []

    def _compile_s4_spill(jp: JointPlan):
        # Only s >= 3 spills; s == 2 is clean (0B spill)!
        sp = 512 if jp.pipeline.num_stages >= 3 else 0
        sha = f"{jp.pipeline.warp_specialize}_{jp.pipeline.num_stages}_{jp.pipeline.versions}"
        return jp, PtxasLedger(regs_per_thread=128, spill_bytes=sp, smem_bytes=24576, async_cp_count=2, raw_ptx_sha256="ok"), sha

    def _bench_ok(art, jp: JointPlan):
        seen_stages.append(jp.pipeline.num_stages)
        return 0.15, 0.0, 0.0, True

    res = ptxas_guided_tune(
        {(("BM", 64), ("BN", 64), ("BK", 64)): (g, [lp_sh])},
        _compile_s4_spill, _bench_ok, H100_SPEC,
        budget=12, max_stages=4, per_bucket=4, include_native=False, include_ws_profiles=False,
    )
    assert res.best is not None and 2 in seen_stages and all(s < 3 for s in seen_stages)


def _make_fp8_load_transpose_pf(M=256, N=256, K=512, BM=64, BN=64, BK=64, threads=128):
    """FP8 FA3-style Load(V -> V_s) + SMEM Transpose(V_s -> VT_s) + WGMMA(A_s, VT_s, C_f)."""

    @T.prim_func
    def main(
        A_t: T.Tensor((M, K), "float8_e4m3fn"),
        V_t: T.Tensor((K, N), "float8_e4m3fn"),
        C_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            VT_s = T.alloc_shared((BN, BK), "float8_e4m3fn")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                # Deliberately put V + transpose BEFORE A to test Async-First Two-Phase reordering!
                T.copy(V_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], V_s)
                for i, j in T.Parallel(BN, BK):
                    VT_s[i, j] = V_s[j, i]
                T.copy(A_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], A_s)
                T.gemm(A_s, VT_s, C_f, transpose_B=True)
            T.copy(C_f, C_s)
            T.copy(C_s, C_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def _make_gated_smem_prep_pf(M=256, N=256, K=512, BM=64, BN=64, BK=64, threads=128):
    """General non-FA3 Load(X, G) + SMEM Prep(A_s = X_s * G_s^T) + WGMMA(A_s, W_s) kernel."""

    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        G_t: T.Tensor((K, M), "float16"),
        W_t: T.Tensor((K, N), "float16"),
        C_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            G_s = T.alloc_shared((BK, BM), "float16")
            A_s = T.alloc_shared((BM, BK), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                for i, j in T.Parallel(BM, BK):
                    A_s[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                T.gemm(A_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, C_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def test_producer_prep_offload_first_use_and_async_first_ordering():
    """Verify general Data-Prep Offload (FP8 + Gated), Marlin fragment guard, first_use & Async-First ordering."""
    from laypipe.backends.tilelang.lower import _find_root_sblock
    from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan
    from laypipe.core.ir import CarrierContract

    # 1. FP8 Load+Transpose graph -> synthesizes all 3 WS prep modes (`consumer`, `producer_unified`, `producer_split`)
    pf_fp8 = _make_fp8_load_transpose_pf()
    g_fp8 = extract_graph(pf_fp8, arch=H100_SPEC)
    lp_fp8 = LayoutPlan(
        tag="fp8_smem_prep",
        contracts={
            eid: CarrierContract(
                eid,
                "shared" if e.buffer_name in ("A_s", "V_s", "VT_s", "C_s") else "reg",
                loop_id=g_fp8.nodes[e.src_op].loop_id,
                loop_depth=1 if g_fp8.nodes[e.src_op].loop_id is not None else 0,
                phase=g_fp8.nodes[e.src_op].phase,
                tile_bytes=4096 if e.elem_bits == 8 else 8192,
                can_async_copy=(g_fp8.nodes[e.src_op].kind == "load"),
            )
            for eid, e in g_fp8.edges.items()
        },
    )
    pipes_fp8 = synthesize_pipelines(g_fp8, lp_fp8, H100_SPEC, max_stages=3, num_warps=4)
    ws_modes = {p.prep_mode for p in pipes_fp8 if p.warp_specialize}
    assert ws_modes == {"consumer", "producer_unified", "producer_split"}

    # SMEM check at d=3: `producer_unified` (V_s V=1) < `producer_split` (V_s V=2) < `consumer` (V_s V=3)!
    sg_fp8 = materialize_sched_graph(g_fp8, lp_fp8)
    p_cons = [p for p in pipes_fp8 if p.warp_specialize and p.prep_mode == "consumer" and p.num_stages == 3][0]
    p_uni = [p for p in pipes_fp8 if p.warp_specialize and p.prep_mode == "producer_unified" and p.num_stages == 3][0]
    p_spl = [p for p in pipes_fp8 if p.warp_specialize and p.prep_mode == "producer_split" and p.num_stages == 3][0]
    assert estimate_plan_smem_bytes(sg_fp8, p_uni) < estimate_plan_smem_bytes(sg_fp8, p_spl)

    # Async-First Two-Phase check in lowered `producer_unified` WSSchedule:
    # Even though source wrote `V -> VT` BEFORE `A`, Producer MUST issue non-blocking `pipe_A` BEFORE `tr_v`!
    pf_uni, used_uni = lower_tilelang_pipeline_plan(pf_fp8, p_uni)
    assert used_uni
    ws_uni_repr = repr(_find_root_sblock(pf_uni).annotations["tl.ws_schedule"])
    assert 'warp_lo=0, warp_hi=4' in ws_uni_repr
    assert ws_uni_repr.index("pipe_A_s") < ws_uni_repr.index("lp_prep_")

    # Split-WG0 check in lowered `producer_split` WSSchedule: 3 roles (`Load 0..1`, `Prep 2..4`, `Consumer 4..8`)!
    pf_spl, used_spl = lower_tilelang_pipeline_plan(pf_fp8, p_spl)
    assert used_spl
    ws_spl_repr = repr(_find_root_sblock(pf_spl).annotations["tl.ws_schedule"])
    assert 'name="Load", warp_lo=0, warp_hi=1' in ws_spl_repr
    assert 'name="Prep", warp_lo=2, warp_hi=4' in ws_spl_repr

    # Show-meta structural fingerprint MUST distinguish all 3 WS modes!
    pf_cons, _ = lower_tilelang_pipeline_plan(pf_fp8, p_cons)
    assert len({
        str(pf_cons.script(show_meta=True)),
        str(pf_uni.script(show_meta=True)),
        str(pf_spl.script(show_meta=True)),
    }) == 3

    # 2. General non-FA3 Gated SMEM Prep (`X_s * G_s^T -> A_s`) ALSO unlocks `producer_unified` & `producer_split`!
    pf_g = _make_gated_smem_prep_pf()
    g_g = extract_graph(pf_g, arch=H100_SPEC)
    lp_g = LayoutPlan(
        tag="gated_smem_prep",
        contracts={
            eid: CarrierContract(
                eid,
                "shared" if e.buffer_name in ("X_s", "G_s", "A_s", "W_s", "C_s") else "reg",
                loop_id=g_g.nodes[e.src_op].loop_id,
                loop_depth=1 if g_g.nodes[e.src_op].loop_id is not None else 0,
                phase=g_g.nodes[e.src_op].phase,
                tile_bytes=8192,
                can_async_copy=(g_g.nodes[e.src_op].kind == "load"),
            )
            for eid, e in g_g.edges.items()
        },
    )
    pipes_g = synthesize_pipelines(g_g, lp_g, H100_SPEC, max_stages=3, num_warps=4)
    assert {"consumer", "producer_unified", "producer_split"} <= {p.prep_mode for p in pipes_g if p.warp_specialize}

    # 3. Marlin guard & Producer `first_use` ordering:
    #    - Marlin's dequant reads Consumer-owned fragment `S_f` -> MUST NOT emit `producer_unified`/`producer_split`!
    #    - Source writes `X_s` BEFORE `Wq_s`, but Consumer reads `Wq_s` FIRST -> Producer MUST emit `pipe_Wq_s` BEFORE `pipe_X_s`!
    pf_m = _make_marlin_pf(K=512)
    g_m = extract_graph(pf_m, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_m = solve_graph_layouts(g_m, H100_SPEC)
    lp_m = [
        p for p in plans_m
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]
    pipes_m = synthesize_pipelines(g_m, lp_m, H100_SPEC, max_stages=3, num_warps=4)
    assert {p.prep_mode for p in pipes_m if p.warp_specialize} == {"consumer"}
    pm_ws = [p for p in pipes_m if p.warp_specialize][0]
    pf_m_ws, used_m_ws = lower_tilelang_pipeline_plan(pf_m, pm_ws)
    assert used_m_ws
    ws_m_repr = repr(_find_root_sblock(pf_m_ws).annotations["tl.ws_schedule"])
    # Inside Producer's loop_k scope, `pipe_Wq_s` is acquired BEFORE `pipe_X_s`!
    prod_part = ws_m_repr[ws_m_repr.index('role="Producer"') if 'role="Producer"' in ws_m_repr else ws_m_repr.index("lp_loop_k"):]
    assert prod_part.index("lp_prod_1_Wq_s") < prod_part.index("lp_prod_0_X_s")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_e2e_gpu_fp8_producer_prep_offload_and_split_wg0():
    """Real H100 E2E test: execute FP8 Load+SMEM-Transpose across `1-Group`, `consumer`, `producer_unified`,
    and `producer_split` (3-Role Split-WG0) via `lower_and_compile` & verify exact accuracy + SMEM savings!
    """
    M, N, K = 256, 256, 512
    pf = _make_fp8_load_transpose_pf(M=M, N=N, K=K, BM=64, BN=64, BK=64, threads=128)
    torch.manual_seed(7)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    C = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (A.float() @ V.float()).to(torch.float16)

    smem_by_mode: dict[str, int] = {}
    shas: set[str] = set()
    for label, pipe in (
        ("1g", PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        ("consumer", PipelinePlan(num_stages=3, num_warps=4, warp_specialize=True, prep_mode="consumer", sync_edges=({"buf_name": "A_s", "depth": 3, "early_release": False}, {"buf_name": "V_s", "depth": 3, "early_release": True}))),
        ("producer_unified", PipelinePlan(num_stages=3, num_warps=4, warp_specialize=True, prep_mode="producer_unified", sync_edges=({"buf_name": "A_s", "depth": 3, "early_release": False}, {"buf_name": "VT_s", "depth": 3, "early_release": False}))),
        ("producer_split", PipelinePlan(num_stages=3, num_warps=4, warp_specialize=True, prep_mode="producer_split", sync_edges=({"buf_name": "A_s", "depth": 3, "early_release": False}, {"buf_name": "VT_s", "depth": 3, "early_release": False}))),
    ):
        jp = JointPlan({}, LayoutPlan(f"fp8_{label}", native_equivalent=True), pipe, tag=label)
        art = lower_and_compile(pf, jp, arch=H100_SPEC, extract_ptx=False)
        shas.add(art.ir_sha256)
        smem_by_mode[label] = art.ledger.smem_bytes
        C.fill_(float("nan"))
        art.kernel(A, V, C)
        torch.cuda.synchronize()
        err = (C - ref).abs().max().item()
        assert err < 2e-2, f"{label} max_err={err}"

    assert len(shas) == 4
    # Exact hardware SMEM verification: `producer_unified` (V_s V=1) uses strictly less SMEM than `producer_split` (V_s V=2)!
    assert smem_by_mode["producer_unified"] < smem_by_mode["producer_split"]


def test_shallow_first_monotonic_ptxas_pruning_zero_compile_skip():
    """Verify shallow-first stage ordering causes `s=2` spill to skip compiling deeper `s=3,4` in same family."""
    pf = _make_marlin_pf(K=512)
    g = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_sh = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]

    compiled_ws_stages: list[int] = []

    def _compile(jp: JointPlan):
        if jp.pipeline.warp_specialize:
            compiled_ws_stages.append(jp.pipeline.num_stages)
            sp = 512  # Even s=2 spills -> s=3,4 must NEVER even be compiled!
        else:
            sp = 0
        sha = f"{jp.pipeline.warp_specialize}_{jp.pipeline.num_stages}_{jp.pipeline.versions}"
        led = PtxasLedger(regs_per_thread=128, spill_bytes=sp, smem_bytes=24576, async_cp_count=2, raw_ptx_sha256="ok")
        return jp, led, sha

    res = ptxas_guided_tune(
        {(("BM", 64), ("BN", 64), ("BK", 64)): (g, [lp_sh])},
        _compile, lambda art, jp: (0.14, 0.0, 0.0, True), H100_SPEC,
        budget=12, max_stages=4, per_bucket=4, include_native=False, include_ws_profiles=False,
    )
    assert res.best is not None
    assert compiled_ws_stages == [2], f"Expected only s=2 compiled before monotonic kill, got {compiled_ws_stages}"
    assert res.pruned_by_ptxas >= 3


def test_loop_weighted_score_prefers_full_prepack_and_zero_trans_over_partial():
    """Verify tie-breaker ranks full-prepack (and zero in-loop ldsm_trans) ahead of partial-prepack
    within the same resource_key & stage, while preserving monotonic s=2 < s=3 ordering."""
    from laypipe.core.ir import CarrierContract, Graph, LoopInfo
    from laypipe.core.tuner import loop_weighted_score, stratified_shortlist

    g = Graph(name="t", frontend="test", nodes={}, edges={}, loops={1: LoopInfo(loop_id=1, depth=1, trip_count_est=64, is_pipelined=True)})
    c_x = CarrierContract(edge_id=0, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, call_action="mech2_g2s_ldsm")
    c_gt = CarrierContract(edge_id=1, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, call_action="mech2_g2s_ldsm_trans")
    c_gp = CarrierContract(edge_id=1, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, prep_action="prepack_hbm", call_action="mech2_prepack_hbm_shared")
    c_w = CarrierContract(edge_id=2, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, call_action="mech2_g2s_wgmma_mn_major")
    c_wp = CarrierContract(edge_id=2, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, prep_action="prepack_hbm", call_action="mech2_prepack_hbm_shared")

    lp_wrong_partial = LayoutPlan(tag="partial_W_only", contracts={0: c_x, 1: c_gt, 2: c_wp})
    lp_right_partial = LayoutPlan(tag="partial_G_only", contracts={0: c_x, 1: c_gp, 2: c_w})
    lp_full_prepack = LayoutPlan(tag="full_GW_prepack", contracts={0: c_x, 1: c_gp, 2: c_wp})

    p2 = PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)
    p3 = PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)
    tile = {"BM": 128, "BN": 128, "BK": 64}
    jp_w2 = JointPlan(tile=tile, layout=lp_wrong_partial, pipeline=p2, tag="w2")
    jp_g2 = JointPlan(tile=tile, layout=lp_right_partial, pipeline=p2, tag="g2")
    jp_f2 = JointPlan(tile=tile, layout=lp_full_prepack, pipeline=p2, tag="f2")
    jp_f3 = JointPlan(tile=tile, layout=lp_full_prepack, pipeline=p3, tag="f3")

    sc_w2 = loop_weighted_score(g, jp_w2, H100_SPEC)
    sc_g2 = loop_weighted_score(g, jp_g2, H100_SPEC)
    sc_f2 = loop_weighted_score(g, jp_f2, H100_SPEC)
    sc_f3 = loop_weighted_score(g, jp_f3, H100_SPEC)

    assert sc_f2 < sc_g2 < sc_w2, f"Expected full < G-only < W-only(trans), got {sc_f2}, {sc_g2}, {sc_w2}"
    assert sc_w2 < sc_f3, f"Expected monotonic s=2 < s=3 across same tier, got {sc_w2} vs {sc_f3}"

    gbt = {(("BK", 64), ("BM", 128), ("BN", 128)): (g, [lp_wrong_partial, lp_right_partial, lp_full_prepack])}
    sl = stratified_shortlist(gbt, [jp_w2, jp_g2, jp_f2, jp_f3], H100_SPEC, per_bucket=2, max_total=4)
    assert [jp.tag for jp in sl] == ["f2", "f3"], f"Shortlist should pick full-prepack s=2,s=3 first, got {[jp.tag for jp in sl]}"


def test_hbm_can_tile_g2s_tma_admits_tile_aligned_non_pow2_rejects_unaligned():
    """Verify Guard 1b (`can_tile_g2s_tma`) admits tile-aligned non-pow2 global dims (Llama-3 N=14336)
    while keeping `can_fold_to_f2() == False` and rejecting unaligned strides (K=90) or non-pow2 tiles."""
    from laypipe.core.ir import HbmBoundary, build_hbm_bit_strides

    # 1. Llama-3 70B Wq (4096 x 14336 FP8, tile 64x128): 14336 = 112*128, 16B aligned -> TMA & intra-tile Prepack legal!
    hb_llama_wq = HbmBoundary(
        "Wq_t", "float8_e4m3fn", 8, 0,
        build_hbm_bit_strides((64, 128), (14336, 1), 8), (64, 128), "static_weight",
    )
    assert hb_llama_wq.can_fold_to_f2() is False
    assert hb_llama_wq.can_tile_g2s_tma() is True

    # 2. Llama-3 70B Y (256 x 14336 FP16, tile 128x128): 14336*2 = 28672 = 112*256 -> legal!
    hb_llama_y = HbmBoundary(
        "Y_t", "float16", 16, 0,
        build_hbm_bit_strides((128, 128), (14336, 1), 16), (128, 128), "output_abi",
    )
    assert hb_llama_y.can_fold_to_f2() is False
    assert hb_llama_y.can_tile_g2s_tma() is True

    # 3. Unaligned stride K=90 (tile 64x64 FP16 -> 180B not multiple of 16B or 128B) -> MUST reject!
    hb_unaligned = HbmBoundary(
        "X_t", "float16", 16, 0,
        build_hbm_bit_strides((64, 64), (90, 1), 16), (64, 64), "dynamic",
    )
    assert hb_unaligned.can_fold_to_f2() is False
    assert hb_unaligned.can_tile_g2s_tma() is False

    # 4. 8-multiple repeat-factored tile (48x64 FP8, 16B-aligned) IS admitted by GF(2) repeat factor,
    #    while ragged non-8-multiple (50x64) or non-16B-aligned repeat span (64x24 FP8) MUST be rejected!
    hb_rep_tile = HbmBoundary(
        "Z_rep", "float8_e4m3fn", 8, 0,
        build_hbm_bit_strides((48, 64), (14336, 1), 8), (48, 64), "dynamic",
    )
    assert hb_rep_tile.can_fold_to_f2() is False
    assert hb_rep_tile.can_tile_g2s_tma() is True

    hb_bad_tile = HbmBoundary(
        "Z_t", "float8_e4m3fn", 8, 0,
        build_hbm_bit_strides((50, 64), (14336, 1), 8), (50, 64), "dynamic",
    )
    assert hb_bad_tile.can_fold_to_f2() is False
    assert hb_bad_tile.can_tile_g2s_tma() is False

    hb_bad_span = HbmBoundary(
        "Z_span", "float8_e4m3fn", 8, 0,
        build_hbm_bit_strides((64, 24), (14336, 1), 8), (64, 24), "dynamic",
    )
    assert hb_bad_span.can_fold_to_f2() is False
    assert hb_bad_span.can_tile_g2s_tma() is False


def test_stratified_shortlist_depth_first_includes_s4_before_duplicate_s3():
    """Verify `stratified_shortlist` picks 1 best plan per distinct stage depth (s=2, s=3 asym, s=4 asym)
    before spending bucket slots on duplicate symmetric variants at the same depth."""
    from laypipe.core.ir import CarrierContract, Graph, LoopInfo
    from laypipe.core.tuner import stratified_shortlist

    g = Graph(name="t", frontend="test", nodes={}, edges={}, loops={1: LoopInfo(loop_id=1, depth=1, trip_count_est=64, is_pipelined=True)})
    c0 = CarrierContract(edge_id=0, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, can_async_copy=True, call_action="mech2_prepack_hbm_shared", prep_action="prepack_W")
    c1 = CarrierContract(edge_id=1, scope="shared", loop_id=1, loop_depth=1, tile_bytes=8192, gmem_sectors_32b=256, can_async_copy=True, call_action="mech2_g2s_ldsm")
    lp = LayoutPlan(tag="lp_pre", contracts={0: c0, 1: c1})
    tile = {"BM": 128, "BN": 128, "BK": 64}

    jp_s2 = JointPlan(tile, lp, PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True, versions={0: 2, 1: 2}, sync_edges=({"buf_name": "A", "depth": 2, "early_release": False},)), tag="s2")
    jp_s3_asym = JointPlan(tile, lp, PipelinePlan(num_stages=3, num_warps=8, warp_specialize=True, versions={0: 2, 1: 3}, sync_edges=({"buf_name": "A", "depth": 2, "early_release": True},)), tag="s3_asym")
    jp_s3_sym = JointPlan(tile, lp, PipelinePlan(num_stages=3, num_warps=8, warp_specialize=True, versions={0: 3, 1: 3}, sync_edges=({"buf_name": "A", "depth": 3, "early_release": False},)), tag="s3_sym")
    jp_s4_asym = JointPlan(tile, lp, PipelinePlan(num_stages=4, num_warps=8, warp_specialize=True, versions={0: 3, 1: 4}, sync_edges=({"buf_name": "A", "depth": 3, "early_release": True},)), tag="s4_asym")

    gbt = {(("BK", 64), ("BM", 128), ("BN", 128)): (g, [lp])}
    sl = stratified_shortlist(gbt, [jp_s2, jp_s3_asym, jp_s3_sym, jp_s4_asym], H100_SPEC, per_bucket=3, max_total=3)
    assert [jp.tag for jp in sl] == ["s2", "s3_asym", "s4_asym"], f"Expected s2, s3_asym, s4_asym first, got {[jp.tag for jp in sl]}"


def test_tuner_1d_scale_family_tag_non_regression_polish_and_zero_spill_occ():
    """Verify:
    1) 1D in-loop scale `S_t` (`mech2_g2r_direct`) never pollutes `layout_family_tag` with `g2r`;
    2) Steady-state shortlist defers dominated same-rewrite non-Prepack siblings behind primary stages,
       and `ptxas_guided_tune` Phase-2 baseline polish finds plain `1g_s3` / fused `ws_c_d3` when faster;
    3) Dynamic `mode="occupancy"` strictly rejects `spill_bytes > 0` (even `8B`), and 8-warp WS does not
       statically attach `(40, 160)` (which cannot reach 2 CTA/SM).
    """
    from laypipe.core.ir import CarrierContract, Edge, Graph, LoopInfo, Node
    from laypipe.core.tuner import (
        build_conditional_joint_pool,
        layout_family_tag,
        ptxas_guided_tune,
        stratified_shortlist,
    )

    # 1. 1D scale vs 2D weight G2R discrimination
    nodes = {
        0: Node(0, "load", "Wq_ld", loop_id=0, phase="in_loop", shape=(64, 128), dtype="uint4", elem_bits=4),
        1: Node(1, "load", "S_ld", loop_id=0, phase="in_loop", shape=(128,), dtype="float16", elem_bits=16),
        2: Node(2, "load", "X_ld", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
        3: Node(3, "elem", "deq", loop_id=0, phase="in_loop", shape=(64, 128), dtype="float16", elem_bits=16),
        4: Node(4, "wgmma", "gemm", loop_id=0, phase="in_loop", shape=(64, 128), dtype="float32", elem_bits=32),
    }
    edges = {
        0: Edge(0, 0, 3, "in0", shape=(64, 128), dtype="uint4", elem_bits=4, buffer_name="Wq_s"),
        1: Edge(1, 1, 3, "in1", shape=(128,), dtype="float16", elem_bits=16, buffer_name="S_r"),
        2: Edge(2, 2, 4, "lhs", shape=(64, 64), dtype="float16", elem_bits=16, buffer_name="X_s"),
        3: Edge(3, 3, 4, "rhs", shape=(64, 128), dtype="float16", elem_bits=16),
    }
    g = Graph("w4_g128", "test", nodes, edges, {0: LoopInfo(0, 1, 64, True, "k", 64)}, attrs={"num_warps": 4})
    c_s_1d = CarrierContract(1, "reg", 0, 1, "in_loop", tile_bytes=256, call_action="mech2_g2r_direct")
    c_x = CarrierContract(2, "shared", 0, 1, "in_loop", tile_bytes=8192, can_async_copy=True, call_action="default_shared")
    c_wf = CarrierContract(3, "reg", 0, 1, "in_loop", tile_bytes=16384, call_action="default_reg")
    c_w_sh = CarrierContract(
        0, "shared", 0, 1, "in_loop", tile_bytes=4096, can_async_copy=True, early_release=True,
        prep_action="prepack_Wq", call_action="mech2_prepack_hbm_shared",
    )
    c_w_reg = CarrierContract(
        0, "reg", 0, 1, "in_loop", tile_bytes=4096, can_async_copy=False,
        prep_action="prepack_Wq", call_action="mech2_prepack_hbm_reg",
    )
    c_w_noprep = CarrierContract(
        0, "shared", 0, 1, "in_loop", tile_bytes=4096, can_async_copy=True, early_release=True,
        shfl_words=16, call_action="mech2_g2s_lds_shfl_1r",
    )
    rw = ({"kind": "wgmma_bilinear_dual", "op_id": 4},)
    lp_sh = LayoutPlan("dual_prep_sh", contracts={0: c_w_sh, 1: c_s_1d, 2: c_x, 3: c_wf}, rewrites=rw)
    lp_reg = LayoutPlan("dual_prep_reg", contracts={0: c_w_reg, 1: c_s_1d, 2: c_x, 3: c_wf}, rewrites=rw)
    lp_noprep = LayoutPlan("dual_noprep_sh", contracts={0: c_w_noprep, 1: c_s_1d, 2: c_x, 3: c_wf}, rewrites=rw)

    assert layout_family_tag(lp_sh, g) == "wgmma_bilinear_dual+prepack+rs_clean"
    assert layout_family_tag(lp_reg, g) == "wgmma_bilinear_dual+prepack+g2r"
    assert layout_family_tag(lp_sh) == "wgmma_bilinear_dual+prepack+rs_clean"
    assert layout_family_tag(lp_reg) == "wgmma_bilinear_dual+prepack+g2r"

    # 2. Steady-state shortlist defers dominated non-Prepack sibling behind primary deepening
    gbt = {
        (("BK", 64), ("BM", 64), ("BN", 128)): (g, [lp_sh, lp_noprep]),
        (("BK", 64), ("BM", 128), ("BN", 64)): (g, [lp_sh, lp_noprep]),
    }
    pool = build_conditional_joint_pool(gbt, H100_SPEC, max_stages=4, include_native=False, include_ws_profiles=False)
    sl_ss = stratified_shortlist(gbt, pool, H100_SPEC, per_bucket=4, max_total=12, prefer_steady_state=True)
    assert all(jp.layout.tag == "dual_prep_sh" for jp in sl_ss[:12]), (
        f"Dominated non-Prepack sibling starved primary stages in steady-state: {[jp.layout.tag for jp in sl_ss[:12]]}"
    )

    # 3. Phase-2 baseline polish finds plain `1g_s3` (0.20ms) over speculative `_lu`/`_k2` (0.25ms)
    #    AND `mode="occupancy"` strictly rejects an 8B-spill slim-down!
    measured_occ_spills: list[int] = []

    def _compile_mock(jp: JointPlan):
        p = jp.pipeline
        if p.warp_specialize and jp.reg_profile is not None:
            led = PtxasLedger(regs_per_thread=96, spill_bytes=8, smem_bytes=32768, cta_per_sm=1, tma_cp_count=2, raw_ptx_sha256="occ")
        else:
            led = PtxasLedger(regs_per_thread=96, spill_bytes=0, smem_bytes=32768, cta_per_sm=1, tma_cp_count=2, raw_ptx_sha256="ok")
        sha = f"{jp.tile}_{jp.layout.tag}_{p.warp_specialize}_{p.num_stages}_{p.per_buf_last_use_prefetch}_{p.k_sub_stages}_{bool(p.sync_edges)}_{jp.reg_profile}"
        return jp, led, sha

    def _bench_mock(art, jp: JointPlan):
        p = jp.pipeline
        if p.warp_specialize and jp.reg_profile is not None:
            measured_occ_spills.append(1)
        is_plain_1g_s3 = (
            (not p.warp_specialize)
            and p.num_stages == 3
            and (not p.per_buf_last_use_prefetch)
            and p.k_sub_stages == 1
        )
        ms = 0.20 if is_plain_1g_s3 else (0.25 if (not p.warp_specialize) else 0.28)
        return ms, 0.0, 0.0, True

    res = ptxas_guided_tune(
        gbt, _compile_mock, _bench_mock, H100_SPEC,
        budget=14, max_stages=4, per_bucket=5,
        include_native=False, include_ws_profiles=True,
    )
    assert res.best is not None
    assert res.best.t_call_ms == 0.20, f"Expected Phase-2 baseline polish to find plain 1g_s3 (0.20ms), got {res.best.plan.tag} ({res.best.t_call_ms}ms)"
    assert not measured_occ_spills, "Occupancy slim-down with 8B spill MUST NOT be measured or selected!"

    # 4. 8-warp WS must NOT statically pre-attach `(40, 160)` (46080 regs > 32768, cannot unlock 2 CTA/SM)
    g8 = Graph("w4_8w", "test", nodes, edges, {0: LoopInfo(0, 1, 64, True, "k", 64)}, attrs={"num_warps": 8})
    pool8 = build_conditional_joint_pool(
        {(("BK", 64), ("BM", 128), ("BN", 128)): (g8, [lp_sh])},
        H100_SPEC, max_stages=3, include_native=False, include_ws_profiles=True,
    )
    assert all(jp.reg_profile is None for jp in pool8), f"8-warp WS should not pre-attach static reg_profile, got {[jp.reg_profile for jp in pool8 if jp.reg_profile]}"

    # 5. Spilled 2-CTA occupancy slim-down `(40, 160)` at s=2 MUST NOT poison `killed_min_stage` for
    #    normal (`reg_profile=None`) WS stages s=3/s=4 in the same family!
    ws_s3_measured: list[int] = []

    def _compile_occ_spill_no_poison(jp: JointPlan):
        p = jp.pipeline
        sp = 8 if (p.warp_specialize and jp.reg_profile is not None) else 0
        led = PtxasLedger(regs_per_thread=96, spill_bytes=sp, smem_bytes=32768, cta_per_sm=1, tma_cp_count=2, raw_ptx_sha256="ok")
        sha = f"np_{p.warp_specialize}_{p.num_stages}_{p.per_buf_last_use_prefetch}_{p.k_sub_stages}_{bool(p.sync_edges)}_{jp.reg_profile}"
        return jp, led, sha

    def _bench_occ_no_poison(art, jp: JointPlan):
        p = jp.pipeline
        if p.warp_specialize and jp.reg_profile is None and p.num_stages >= 3:
            ws_s3_measured.append(p.num_stages)
            return 0.15, 0.0, 0.0, True
        return 0.25, 0.0, 0.0, True

    res_np = ptxas_guided_tune(
        {(("BK", 64), ("BM", 64), ("BN", 128)): (g, [lp_sh])},
        _compile_occ_spill_no_poison, _bench_occ_no_poison, H100_SPEC,
        budget=10, max_stages=4, per_bucket=4,
        include_native=False, include_ws_profiles=True,
    )
    assert ws_s3_measured, "Spilled occupancy slim-down poisoned killed_min_stage and killed clean WS s>=3!"
    assert res_np.best is not None and res_np.best.t_call_ms == 0.15
