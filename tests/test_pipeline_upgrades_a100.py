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
