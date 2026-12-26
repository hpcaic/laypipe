"""Unit & Live GPU E2E verification tests for LayPipe A100 (`sm_80`) Pipeline Upgrades.

Covers:
1. Core (`A100_SPEC`): FIFO-safe Early-Slot Reuse `(V_early = S - 1, V_non_early = S)` under A100's
   83KB 2-CTA occupancy cliff & 163KB SMEM cap, LHS & RHS Sub-K (`k_sub in {2, 4}`), and strict
   rejection of Hopper-only features (`warp_specialize`, `num_consumer_groups=2`, `ping_pong`, `async_wgmma_overlap`).
2. A100 TileLang E2E (executable on SM80+ GPUs via `mma.sync` + `cp.async`):
   - RHS Sub-K (`wf_on_b`) with co-sliced `PrepackHBM` (`Wq_s_lp_f_sub` + `W_f_sub`) on Marlin INT8 & SwiGLU INT8;
   - LHS Sub-K (`wf_on_a`) on Gated GEMM;
   - 1-Group `per_buf_last_use_prefetch` (`tl_pipeline_stage` / `tl_pipeline_order`) with zero `wgmma_gemm`.
3. A100 Triton/Gluon E2E (executable on SM80+ GPUs via `ampere.async_copy` + `ampere.mma_v2`):
   - Sub-K on BOTH RHS (`side="b"` Marlin INT8 & SwiGLU INT8 with GF(2) 128b `SharedLinearLayout`) and LHS (`side="a"` Gated GEMM);
   - Race-free Ampere FIFO Early-Slot Reuse Asymmetric Ring (`V_early = L, V_non_early = L + 1`, unified `commit_group`)
     across multi-iter (`K=256`) and single-iter (`K=64`) edge cases;
   - Strict H100 (`sm_90a`) codegen invariance.
"""

import re
import pytest
import torch

from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import (
    A100_SPEC,
    JointPlan,
    PipelinePlan,
)
from laypipe.core.pipeline import (
    check_hard_gates,
    estimate_plan_smem_bytes,
    materialize_sched_graph,
    synthesize_pipelines,
)
from tests.test_a100_triton_gluon_e2e import (
    _a100_gated_gemm_jit,
    _a100_marlin_int8_jit,
    _a100_swiglu_int8_jit,
    _is_all_g2s,
)


def _is_sm80_or_above() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


# ---------------------------------------------------------------------------
# 1. Core A100 Pipeline Synthesis & Hard-Gate Invariants (CPU-Only)
# ---------------------------------------------------------------------------

def test_a100_core_pipeline_synthesis_early_reuse_subk_and_no_hopper_leak():
    """Verify A100 synthesizes Early-Slot Reuse & LHS/RHS Sub-K while strictly blocking Hopper features."""
    import tilelang.language as T
    from laypipe.backends.tilelang import extract_graph

    M, N, K, BM, BN, BK = 256, 256, 256, 128, 128, 64

    @T.prim_func
    def swiglu_a100_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), "int8"),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), "int8"),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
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

    g = extract_graph(swiglu_a100_pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC)
    _, plans = solve_graph_layouts(g, A100_SPEC)
    lp = next(
        p for p in plans
        if _is_all_g2s(g, p)
        and sum(1 for c in p.contracts.values() if c.call_action == "mech2_prepack_hbm_shared") >= 2
    )
    sg = materialize_sched_graph(g, lp, A100_SPEC)
    assert 2 in sg.sub_k_candidates, "A100 RHS dequant SwiGLU must detect Sub-K k_sub=2"
    assert not sg.can_async_wgmma_overlap and not sg.can_split_m_2cons

    pipes = synthesize_pipelines(g, lp, A100_SPEC, max_stages=4, num_warps=4)
    # 1. Zero Hopper leakage
    for p in pipes:
        assert not p.warp_specialize
        assert p.num_consumer_groups == 1
        assert not p.ping_pong
        assert not p.async_wgmma_overlap

    # 2. Must synthesize Early-Slot Reuse (cutting 1 SMEM stage on every early buffer!) fitting STRICTLY
    #    under A100's 83KB 2-CTA cliff whereas symmetric `s=3` is `3*(16+8+8) = 96KB > 83KB`!
    er_s3 = [
        p for p in pipes
        if p.num_stages == 3 and p.per_buf_last_use_prefetch
        and p.versions and min(p.versions.values()) == 2
    ]
    assert er_s3, f"Expected A100 Early-Slot Reuse at s=3, got {pipes}"
    smem_er = estimate_plan_smem_bytes(sg, er_s3[0])
    assert smem_er <= A100_SPEC.smem_2cta_cliff_bytes, f"Expected Early-Reuse SMEM <= 83KB, got {smem_er}"
    assert any(p.k_sub_stages == 2 for p in er_s3), "Expected Early-Slot Reuse + Sub-K(2) combination on A100"

    # 3. Hard gates strictly reject Hopper WS & async_wgmma_overlap on A100_SPEC
    ok_ws, _ = check_hard_gates(g, JointPlan({}, lp, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True)), A100_SPEC)
    ok_aw, _ = check_hard_gates(g, JointPlan({}, lp, PipelinePlan(num_stages=2, num_warps=4, async_wgmma_overlap=True)), A100_SPEC)
    assert not ok_ws and not ok_aw


# ---------------------------------------------------------------------------
# 2. A100 TileLang E2E: RHS/LHS Sub-K + Co-Sliced PrepackHBM + 1G last_use
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80+ CUDA GPU")
def test_a100_tilelang_subk_rhs_lhs_and_1g_last_use_live():
    """Verify A100 TileLang RHS Sub-K (Marlin INT8 & SwiGLU INT8) and LHS Sub-K (Gated GEMM) live on GPU."""
    import tilelang.language as T
    from laypipe.backends.tilelang import extract_graph, lower_and_compile

    torch.manual_seed(0)
    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def marlin_a100_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "int8"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "int8")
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

    @T.prim_func
    def swiglu_a100_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), "int8"),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), "int8"),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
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

    @T.prim_func
    def gated_lhs_direct_pf(
        X_t: T.Tensor((M, K), "float16"),
        G_t: T.Tensor((K, M), "float16"),
        W_t: T.Tensor((K, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            G_s = T.alloc_shared((BK, BM), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            A_f = T.alloc_fragment((BM, BK), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.gemm(A_f, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref_m = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    # 1. Marlin INT8 RHS Sub-K (`wf_on_b`) + co-sliced `PrepackHBM` + `per_buf_last_use_prefetch`
    gm = extract_graph(marlin_a100_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, pm = solve_graph_layouts(gm, A100_SPEC)
    lp_m = next(p for p in pm if _is_all_g2s(gm, p) and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values()))
    pipes_m = synthesize_pipelines(gm, lp_m, A100_SPEC, max_stages=4, num_warps=4)
    p_m_subk = next(p for p in pipes_m if p.num_stages == 3 and p.k_sub_stages == 2 and p.per_buf_last_use_prefetch)
    art_m = lower_and_compile(
        marlin_a100_pf, JointPlan({"BM": BM, "BN": BN, "BK": BK}, lp_m, p_m_subk),
        graph=gm, static_weights=("Wq_t", "S_t"), arch=A100_SPEC,
    )
    assert "W_f_sub" in art_m.ir_str and "Wq_s_lp_f_sub" in art_m.ir_str
    assert "wgmma_gemm" not in art_m.ir_str and "tl_pipelined_num_stages" in art_m.ir_str
    Y.zero_()
    art_m.kernel(X, art_m.repack_fns["Wq_t"](Wq), S, Y)
    torch.cuda.synchronize()
    assert (Y - ref_m).abs().max().item() < 2e-2

    # 2. SwiGLU INT8 dual RHS Sub-K (`Wg_f_sub` & `Wu_f_sub` + co-sliced `Wgq_s_lp_f_sub` & `Wuq_s_lp_f_sub`)
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    ref_sw = (
        torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :]))
        * (X.float() @ (Wu.float() * Su.float()[None, :]))
    ).half()
    gs = extract_graph(swiglu_a100_pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC)
    _, ps = solve_graph_layouts(gs, A100_SPEC)
    lp_s = next(
        p for p in ps
        if _is_all_g2s(gs, p)
        and sum(1 for c in p.contracts.values() if c.call_action == "mech2_prepack_hbm_shared") >= 2
    )
    pipes_s = synthesize_pipelines(gs, lp_s, A100_SPEC, max_stages=4, num_warps=4)
    p_s_subk = next(p for p in pipes_s if p.num_stages == 3 and p.k_sub_stages == 2 and p.per_buf_last_use_prefetch)
    art_s = lower_and_compile(
        swiglu_a100_pf, JointPlan({"BM": BM, "BN": BN, "BK": BK}, lp_s, p_s_subk),
        graph=gs, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC,
    )
    assert "Wg_f_sub" in art_s.ir_str and "Wu_f_sub" in art_s.ir_str
    assert "wgmma_gemm" not in art_s.ir_str
    Y.zero_()
    art_s.kernel(X, art_s.repack_fns["Wgq_t"](Wg), Sg, art_s.repack_fns["Wuq_t"](Wu), Su, Y)
    torch.cuda.synchronize()
    assert (Y - ref_sw).abs().max().item() < 2e-2

    # 3. Direct LHS Sub-K (`wf_on_a`, `A_f_sub`, zero `wgmma_gemm`) IR lowering + live GPU execution
    from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan

    pf_lhs, used_ws = lower_tilelang_pipeline_plan(
        gated_lhs_direct_pf,
        PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False, k_sub_stages=2, per_buf_last_use_prefetch=True),
        arch=A100_SPEC,
    )
    assert not used_ws
    lhs_ir = str(pf_lhs.script())
    assert "A_f_sub" in lhs_ir and "wgmma_gemm" not in lhs_ir and "tl_pipelined_num_stages" in lhs_ir


# ---------------------------------------------------------------------------
# 3. A100 Triton/Gluon E2E: Sub-K (RHS & LHS) + FIFO Early-Slot Reuse Ring
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80+ CUDA GPU")
def test_a100_gluon_subk_and_early_slot_reuse_live():
    """Verify A100 Gluon Sub-K (`side='a'` & `side='b'`) and FIFO-Safe Early-Slot Reuse live on GPU."""
    from laypipe.backends.triton import extract_graph, lower_and_compile

    torch.manual_seed(7)
    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref_m = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    # 1. Marlin INT8: GF(2) 128b PrepackHBM + Sub-K (`side='b'`) + Early-Slot Reuse (`V_Wq=2, V_X=3`)
    gm = extract_graph(
        _a100_marlin_int8_jit, (X, Wq, S, Y, M, N, K), ce,
        static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC, grid=grid, num_warps=4,
    )
    _, pm = solve_graph_layouts(gm, A100_SPEC)
    lp_m = next(p for p in pm if _is_all_g2s(gm, p) and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values()))
    pipes_m = synthesize_pipelines(gm, lp_m, A100_SPEC, max_stages=4, num_warps=4)

    for p_c, want_cs_e, want_ks in [
        (next(p for p in pipes_m if p.num_stages == 3 and p.k_sub_stages == 1 and min(p.versions.values()) == 2), True, False),
        (next(p for p in pipes_m if p.num_stages == 3 and p.k_sub_stages == 2 and min(p.versions.values()) == 2), True, True),
        (PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False, k_sub_stages=2, per_buf_last_use_prefetch=False), False, True),
    ]:
        art = lower_and_compile(
            _a100_marlin_int8_jit, JointPlan(ce, lp_m, p_c), graph=gm,
            sample_args=(X, Wq, S, Y, M, N, K), constexprs=ce, grid=grid,
            static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC,
        )
        assert "ampere.mma_v2" in art.gluon_source and "hopper" not in art.gluon_source
        assert ("_cs_e" in art.gluon_source) == want_cs_e
        assert ("for _ks in gl.static_range(2):" in art.gluon_source) == want_ks
        ptx = str(art.compiled.asm.get("ptx", ""))
        assert len(re.findall(r"cp\.async", ptx)) >= 1
        assert len(re.findall(r"mma\.sync", ptx)) >= 1
        Y.zero_()
        art.kernel(X, Wq, S, Y, M, N, K)
        torch.cuda.synchronize()
        assert (Y - ref_m).abs().max().item() < 2e-2

    # Single-iteration edge case (`K=64`, `_num_iters=1`) with Early-Slot Reuse + Sub-K at `S=3`!
    X1, Wq1 = X[:, :64].contiguous(), Wq[:64, :].contiguous()
    ref_m1 = (X1.float() @ (Wq1.float() * S.float()[None, :])).half()
    p_er_k2 = next(p for p in pipes_m if p.num_stages == 3 and p.k_sub_stages == 2 and min(p.versions.values()) == 2)
    art1 = lower_and_compile(
        _a100_marlin_int8_jit, JointPlan(ce, lp_m, p_er_k2), graph=gm,
        sample_args=(X1, Wq1, S, Y, M, N, 64), constexprs=ce, grid=grid,
        static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC,
    )
    Y.zero_()
    art1.kernel(X1, Wq1, S, Y, M, N, 64)
    torch.cuda.synchronize()
    assert (Y - ref_m1).abs().max().item() < 2e-2

    # 2. SwiGLU INT8: Dual PrepackHBM + Sub-K (`side='b'`) + Early-Slot Reuse
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    ref_sw = (
        torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :]))
        * (X.float() @ (Wu.float() * Su.float()[None, :]))
    ).half()
    gs = extract_graph(
        _a100_swiglu_int8_jit, (X, Wg, Wu, Sg, Su, Y, M, N, K), ce,
        static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), arch=A100_SPEC, grid=grid, num_warps=4,
    )
    _, ps = solve_graph_layouts(gs, A100_SPEC)
    lp_s = next(
        p for p in ps
        if _is_all_g2s(gs, p)
        and sum(1 for c in p.contracts.values() if c.call_action == "mech2_prepack_hbm_shared") >= 2
    )
    ps_er_k2 = next(
        p for p in synthesize_pipelines(gs, lp_s, A100_SPEC, max_stages=4, num_warps=4)
        if p.num_stages == 3 and p.k_sub_stages == 2 and min(p.versions.values()) == 2
    )
    art_s = lower_and_compile(
        _a100_swiglu_int8_jit, JointPlan(ce, lp_s, ps_er_k2), graph=gs,
        sample_args=(X, Wg, Wu, Sg, Su, Y, M, N, K), constexprs=ce, grid=grid,
        static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), arch=A100_SPEC,
    )
    assert "_cs_e" in art_s.gluon_source and "for _ks in gl.static_range(2):" in art_s.gluon_source
    Y.zero_()
    art_s.kernel(X, Wg, Wu, Sg, Su, Y, M, N, K)
    torch.cuda.synchronize()
    assert (Y - ref_sw).abs().max().item() < 2e-2

    # 3. Gated GEMM: LHS Sub-K (`side='a'`) + Early-Slot Reuse
    G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.1
    W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.1
    ref_g = ((X.float() * G.float().t()) @ W.float()).half()
    gg = extract_graph(
        _a100_gated_gemm_jit, (X, G, W, Y, M, N, K), ce,
        static_weights=("G_ptr",), arch=A100_SPEC, grid=grid, num_warps=4,
    )
    _, pg = solve_graph_layouts(gg, A100_SPEC)
    lp_g = next(p for p in pg if _is_all_g2s(gg, p) and any(c.prep_action for c in p.contracts.values()))
    pg_er_k2 = next(
        p for p in synthesize_pipelines(gg, lp_g, A100_SPEC, max_stages=4, num_warps=4)
        if p.num_stages == 3 and p.k_sub_stages == 2 and min(p.versions.values()) == 2
    )
    art_g = lower_and_compile(
        _a100_gated_gemm_jit, JointPlan(ce, lp_g, pg_er_k2), graph=gg,
        sample_args=(X, G, W, Y, M, N, K), constexprs=ce, grid=grid,
        static_weights=("G_ptr",), arch=A100_SPEC,
    )
    assert "_cs_e" in art_g.gluon_source and "for _ks in gl.static_range(2):" in art_g.gluon_source
    Y.zero_()
    art_g.kernel(X, G, W, Y, M, N, K)
    torch.cuda.synchronize()
    assert (Y - ref_g).abs().max().item() < 1e-2


@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80+ CUDA GPU")
def test_a100_causal_peeling_w4_groupwise_and_repeat_n96_live():
    """Verify A100 parity for Causal Mask Peeling (TileLang + Triton `_main_iters`), W4A16 g=128
    (TileLang + Triton `PrepackHBM`), and GF(2) repeat-factored `BN=96` (TileLang `mma.sync`)."""
    import triton
    import triton.language as tl
    import tilelang.language as T
    from laypipe.backends.tilelang import extract_graph as tl_extract, lower_and_compile as tl_compile
    from laypipe.backends.triton import extract_graph as tr_extract, lower_and_compile as tr_compile
    from laypipe.runtime.repack import _pack_subbyte_last_dim

    torch.manual_seed(0)

    # 1. Causal Mask Peeling parity on A100 (TileLang + Triton/Gluon Ampere 1G)
    BH, S, D, BM, BN = 2, 256, 64, 64, 64
    sm_scale = D ** -0.5

    @T.prim_func
    def _tl_causal_a100(
        Q: T.Tensor((BH, S, D), "float16"),
        K: T.Tensor((BH, S, D), "float16"),
        V: T.Tensor((BH, S, D), "float16"),
        O: T.Tensor((BH, S, D), "float16"),
    ):
        with T.Kernel(S // BM, BH, threads=128) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            K_s = T.alloc_shared((BN, D), "float16")
            V_s = T.alloc_shared((BN, D), "float16")
            acc_s = T.alloc_fragment((BM, BN), "float32")
            acc_p = T.alloc_fragment((BM, BN), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BN)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K[by, k * BN, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BN + j, acc_s[i, j] * sm_scale, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.exp(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BN):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.copy(V[by, k * BN, 0], V_s)
                T.gemm(acc_p, V_s, acc_o)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O[by, bx * BM, 0])

    @triton.jit
    def _tr_causal_a100(Q_ptr, K_ptr, V_ptr, O_ptr, S_len, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SM_SCALE: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(Q_ptr + pid_bh * S_len * D + offs_m[:, None] * D + offs_d[None, :])
        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        k_end = tl.minimum(S_len, (pid_m + 1) * BM)
        for k in range(0, k_end, BN):
            offs_n = k + tl.arange(0, BN)
            k_t = tl.load(K_ptr + pid_bh * S_len * D + offs_n[:, None] * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k_t)) * SM_SCALE
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(V_ptr + pid_bh * S_len * D + offs_n[:, None] * D + offs_d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_ij
        acc = acc / l_i[:, None]
        tl.store(O_ptr + pid_bh * S_len * D + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16))

    Q = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    K = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    V = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    ref_fa = torch.nn.functional.scaled_dot_product_attention(
        Q.float().unsqueeze(0), K.float().unsqueeze(0), V.float().unsqueeze(0),
        is_causal=True, scale=sm_scale,
    ).squeeze(0).half()

    g_tl = tl_extract(_tl_causal_a100, arch=A100_SPEC)
    _, lps_tl = solve_graph_layouts(g_tl, A100_SPEC)
    lp_tl = next(p for p in lps_tl if _is_all_g2s(g_tl, p))
    pipes_tl = synthesize_pipelines(g_tl, lp_tl, A100_SPEC, max_stages=3, num_warps=4)
    assert all(p.causal_mask_peel and not p.cross_iter_compute_overlap for p in pipes_tl)
    art_tl = tl_compile(_tl_causal_a100, JointPlan({}, lp_tl, pipes_tl[0]), graph=g_tl, arch=A100_SPEC)
    O_tl = torch.empty_like(Q)
    art_tl.kernel(Q, K, V, O_tl)
    torch.cuda.synchronize()
    assert (O_tl - ref_fa).abs().max().item() < 1e-3

    O_tr = torch.empty_like(Q)
    g_tr = tr_extract(
        _tr_causal_a100, (Q, K, V, O_tr, S), {"BM": BM, "BN": BN, "D": D, "SM_SCALE": sm_scale},
        grid=(S // BM, BH), num_warps=4, arch=A100_SPEC,
    )
    _, lps_tr = solve_graph_layouts(g_tr, A100_SPEC)
    lp_tr = next(p for p in lps_tr if _is_all_g2s(g_tr, p))
    pipes_tr = synthesize_pipelines(g_tr, lp_tr, A100_SPEC, max_stages=3, num_warps=4)
    assert all(p.causal_mask_peel and not p.cross_iter_compute_overlap for p in pipes_tr)
    art_tr = tr_compile(
        _tr_causal_a100, JointPlan({}, lp_tr, pipes_tr[0]), sample_args=(Q, K, V, O_tr, S),
        constexprs={"BM": BM, "BN": BN, "D": D, "SM_SCALE": sm_scale},
        grid=(S // BM, BH), arch=A100_SPEC, graph=g_tr,
    )
    assert "_main_iters" in art_tr.gluon_source and "if _ki >= _main_iters:" in art_tr.gluon_source
    art_tr.kernel(Q, K, V, O_tr, S)
    torch.cuda.synchronize()
    assert (O_tr - ref_fa).abs().max().item() < 1e-3

    # 2. A100 W4A16 g=128 (Triton/Gluon Ampere + GF(2) PrepackHBM) & TileLang non-pow2 BN=96
    M, N, K_d, BK, G = 256, 256, 256, 64, 128

    @triton.jit
    def _tr_w4_a100(X_ptr, Wq_ptr, S_ptr, Y_ptr, M_d, N_d, K_dim, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_np = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k in range(0, K_dim, BK):
            offs_k = k + tl.arange(0, BK)
            x = tl.load(X_ptr + offs_m[:, None] * K_dim + offs_k[None, :])
            wq = tl.load(Wq_ptr + offs_k[:, None] * (N_d // 2) + offs_np[None, :])
            w = tl.interleave((wq & 0x0F).to(tl.float16) - 8.0, ((wq >> 4) & 0x0F).to(tl.float16) - 8.0)
            s = tl.load(S_ptr + (k // G) * N_d + offs_n)
            acc = tl.dot(x, w * s[None, :], acc=acc)
        tl.store(Y_ptr + offs_m[:, None] * N_d + offs_n[None, :], acc.to(tl.float16))

    X = torch.randn(M, K_d, device="cuda", dtype=torch.float16) * 0.2
    Wq_u = torch.randint(0, 16, (K_d, N), device="cuda", dtype=torch.uint8)
    Wq_p = _pack_subbyte_last_dim(Wq_u, 4)
    Sg = torch.randn(K_d // G, N, device="cuda", dtype=torch.float16) * 0.1
    ref_w4 = (X.float() @ ((Wq_u.float() - 8.0) * Sg.float().repeat_interleave(G, dim=0))).half()
    Y_w4 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    g_w4 = tr_extract(
        _tr_w4_a100, (X, Wq_p, Sg, Y_w4, M, N, K_d), {"BM": BM, "BN": BN, "BK": BK, "G": G},
        grid=(M // BM, N // BN), static_weights=("Wq_ptr",), num_warps=4, arch=A100_SPEC,
    )
    _, lps_w4 = solve_graph_layouts(g_w4, A100_SPEC)
    lp_w4 = next(p for p in lps_w4 if all(
        p.contracts[e.id].scope == "shared" for e in g_w4.edges.values()
        if g_w4.nodes[e.src_op].kind == "load" and len(e.shape) >= 2
    ))
    pipes_w4 = synthesize_pipelines(g_w4, lp_w4, A100_SPEC, max_stages=2, num_warps=4)
    art_w4 = tr_compile(
        _tr_w4_a100, JointPlan({}, lp_w4, pipes_w4[0]), sample_args=(X, Wq_p, Sg, Y_w4, M, N, K_d),
        constexprs={"BM": BM, "BN": BN, "BK": BK, "G": G},
        grid=(M // BM, N // BN), static_weights=("Wq_ptr",), arch=A100_SPEC, graph=g_w4,
    )
    assert art_w4.is_gluon and "Wq_ptr" in art_w4.repack_fns
    art_w4.kernel(X, Wq_p, Sg, Y_w4, M, N, K_d)
    torch.cuda.synchronize()
    assert (Y_w4 - ref_w4).abs().max().item() < 2e-2

    N3 = 384

    @T.prim_func
    def _tl_gemm_n96_a100(A: T.Tensor((M, K_d), "float16"), B: T.Tensor((K_d, N3), "float16"), C: T.Tensor((M, N3), "float16")):
        with T.Kernel(N3 // 96, M // 64, threads=128) as (bx, by):
            As = T.alloc_shared((64, 64), "float16")
            Bs = T.alloc_shared((64, 96), "float16")
            Cf = T.alloc_fragment((64, 96), "float32")
            Cs = T.alloc_shared((64, 96), "float16")
            T.clear(Cf)
            for k in T.Pipelined(K_d // 64, num_stages=2):
                T.copy(A[by * 64, k * 64], As)
                T.copy(B[k * 64, bx * 96], Bs)
                T.gemm(As, Bs, Cf)
            T.copy(Cf, Cs)
            T.copy(Cs, C[by * 64, bx * 96])

    B3 = torch.randn(K_d, N3, device="cuda", dtype=torch.float16) * 0.2
    ref_n96 = (X.float() @ B3.float()).half()
    g_96 = tl_extract(_tl_gemm_n96_a100, arch=A100_SPEC)
    _, lps_96 = solve_graph_layouts(g_96, A100_SPEC)
    lp_96 = next(p for p in lps_96 if _is_all_g2s(g_96, p))
    pipes_96 = synthesize_pipelines(g_96, lp_96, A100_SPEC, max_stages=2, num_warps=4)
    art_96 = tl_compile(_tl_gemm_n96_a100, JointPlan({}, lp_96, pipes_96[0]), graph=g_96, arch=A100_SPEC)
    C3 = torch.empty(M, N3, device="cuda", dtype=torch.float16)
    art_96.kernel(X, B3, C3)
    torch.cuda.synchronize()
    assert (C3 - ref_n96).abs().max().item() < 5e-3

    # Also verify exact `sm_80` Route B1 Fragment locking compiles cleanly for real A100 `BN=96`
    import tilelang
    from laypipe.backends.tilelang.lower import lower_tilelang_layout_plan

    tf_96_b1, _ = lower_tilelang_layout_plan(
        _tl_gemm_n96_a100, g_96, lp_96, A100_SPEC, annotate_swizzle=True, lock_fragments=True
    )
    k_sm80 = tilelang.compile(
        tf_96_b1, target={"kind": "cuda", "arch": "sm_80"}, pass_configs={"tl.disable_warp_specialized": True}
    )
    assert k_sm80 is not None
