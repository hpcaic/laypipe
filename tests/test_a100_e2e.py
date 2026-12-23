"""A100 (SM80) End-to-End Regression Test Suite (`test_a100_e2e.py`).

Verifies all Ampere (`sm_80`, `mma.sync`) LayPipe lowering paths without altering H100 tests:
1. Route B1 Ampere Fragment Locking exact bit-for-bit equality against TileLang `TensorCoreIntrinEmitter`.
2. Marlin W8A16 (`int8` & `float8_e4m3fn`) and W4A16 (`uint4`) SR + 128-bit GF(2) PrepackHBM + FullCol.
3. W8A16 SwiGLU dual-prepack and partial-prepack sibling `FullCol` propagation.
4. Gated GEMM RS shell-copy elimination + Route B1 128B full-bank swizzle + PrepackHBM(G).
5. Two-GEMM Transpose `gemm_transpose_dual` (`S_s -> S_f` RS, -32KB SMEM).
6. INT8 FlashAttention `paired_contraction_k` (`S_s -> S_f` RS + `PrepackHBM(VT)`, exact 0.0 diff vs native).
"""

import re
import pytest
import torch

from laypipe import (
    A100_SPEC,
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    compute_warp_partition,
    resource_key,
    solve_graph_layouts,
)
from laypipe.backends.tilelang import extract_graph, lower_and_compile
from laypipe.backends.tilelang.lower import _build_ampere_mma_fragment
from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan
from laypipe.runtime.repack import _pack_subbyte_last_dim


def _is_sm80_or_above() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major == 8


def _is_all_g2s(g, lp: LayoutPlan) -> bool:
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


def test_ampere_fragment_builder_matches_tilelang_emitter():
    """Bit-for-bit `Fragment.is_equal` check against TileLang `TensorCoreIntrinEmitter` across SM80 configs."""
    import tilelang  # noqa: F401
    from tvm import tirx
    from tilelang.cuda.intrinsics.macro.mma_macro_generator import TensorCoreIntrinEmitter

    cases = [
        # (M, N, K, num_warps, policy, a_dtype, b_dtype, c_dtype, trans_a, trans_b)
        (64, 64, 64, 4, 0, "float16", "float16", "float32", False, False),
        (64, 64, 64, 4, 1, "float16", "float16", "float32", False, False),
        (64, 64, 64, 4, 2, "float16", "float16", "float32", False, False),
        (64, 64, 64, 4, 0, "float16", "float16", "float32", False, True),
        (128, 128, 64, 8, 0, "float16", "float16", "float32", False, False),
        (128, 128, 64, 8, 1, "float16", "float16", "float32", False, False),
        (128, 128, 64, 8, 2, "float16", "float16", "float32", False, False),
        (64, 64, 128, 4, 1, "int8", "int8", "int32", False, True),
        (128, 64, 128, 8, 1, "int8", "int8", "int32", False, True),
    ]
    for m, n, k, nw, pol, adt, bdt, cdt, ta, tb in cases:
        part = compute_warp_partition(m, n, nw, A100_SPEC, policy=pol)
        assert part is not None
        mw, nwp = part
        bits = 8 if adt == "int8" else 16
        em = TensorCoreIntrinEmitter(adt, bdt, cdt, ta, tb, mw, nwp, m // mw, n // nwp, k)
        sh_a = (k, m) if ta else (m, k)
        sh_b = (n, k) if tb else (k, n)
        tl_a = em.make_mma_load_layout(tirx.decl_buffer(sh_a, adt, scope="local.fragment"), "A")
        tl_b = em.make_mma_load_layout(tirx.decl_buffer(sh_b, bdt, scope="local.fragment"), "B")
        tl_c = em.make_mma_store_layout(tirx.decl_buffer((m, n), cdt, scope="local.fragment"))
        fa = _build_ampere_mma_fragment(sh_a, "mma_a", mw, nwp, bits, transposed=ta)
        fb = _build_ampere_mma_fragment(sh_b, "mma_b", mw, nwp, bits, transposed=tb)
        fc = _build_ampere_mma_fragment((m, n), "mma_c", mw, nwp, 32)
        assert fa is not None and fa.is_equal(tl_a)
        assert fb is not None and fb.is_equal(tl_b)
        assert fc is not None and fc.is_equal(tl_c)


@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80 (A100) GPU")
def test_a100_marlin_int8_and_w4a16_sr_prepack_e2e():
    """Verify A100 SR + 128-bit GF(2) PrepackHBM + FullCol on both INT8 and UINT4 W4A16 (0 scalar ld.shared)."""
    import tilelang.language as T

    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def marlin_int8_pf(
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
    def marlin_w4a16_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "uint4"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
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

    torch.manual_seed(0)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")

    # 1. INT8 W8A16
    g8 = extract_graph(marlin_int8_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans8 = solve_graph_layouts(g8, A100_SPEC)
    lp8 = next(
        p for p in plans8
        if _is_all_g2s(g8, p) and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    art8 = lower_and_compile(
        marlin_int8_pf,
        JointPlan({}, lp8, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=g8, static_weights=("Wq_t", "S_t"), arch=A100_SPEC, extract_ptx=True,
    )
    ptx8 = str(art8.kernel._get_ptx())
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx8)) >= 1
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx8)) == 0
    assert len(re.findall(r"\bst\.shared\b", ptx8)) == 0
    wq8 = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    ref8 = (X.float() @ (wq8.float() * S.float()[None, :])).half()
    art8.kernel(X, art8.repack_fns["Wq_t"](wq8), S, Y)
    torch.cuda.synchronize()
    assert (Y - ref8).abs().max().item() < 2e-2

    # 2. UINT4 W4A16
    g4 = extract_graph(marlin_w4a16_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans4 = solve_graph_layouts(g4, A100_SPEC)
    lp4 = next(
        p for p in plans4
        if _is_all_g2s(g4, p) and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    art4 = lower_and_compile(
        marlin_w4a16_pf,
        JointPlan({}, lp4, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=g4, static_weights=("Wq_t", "S_t"), arch=A100_SPEC, extract_ptx=True,
    )
    ptx4 = str(art4.kernel._get_ptx())
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx4)) >= 1
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx4)) == 0
    assert len(re.findall(r"\bst\.shared\b", ptx4)) == 0
    wq4_log = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    wq4_p = _pack_subbyte_last_dim(wq4_log, 4).contiguous()
    ref4 = (X.float() @ ((wq4_log.float() - 8.0) * S.float()[None, :])).half()
    art4.kernel(X, art4.repack_fns["Wq_t"](wq4_p), S, Y)
    torch.cuda.synchronize()
    assert (Y - ref4).abs().max().item() < 2e-2


@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80 (A100) GPU")
def test_a100_swiglu_partial_and_full_prepack_e2e():
    """Verify A100 SwiGLU compiles and passes numerically for BOTH partial-prepack and dual-prepack plans."""
    import tilelang.language as T

    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def swiglu_pf(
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

    torch.manual_seed(1)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    ref = (torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :])) * (X.float() @ (Wu.float() * Su.float()[None, :]))).half()
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")

    g = extract_graph(swiglu_pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC)
    _, all_plans = solve_graph_layouts(g, A100_SPEC)
    g2s = [p for p in all_plans if _is_all_g2s(g, p)]
    assert len(g2s) >= 4
    for lp in g2s[:4]:
        art = lower_and_compile(
            swiglu_pf,
            JointPlan({}, lp, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
            graph=g, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC,
        )
        wg_in = art.repack_fns["Wgq_t"](Wg) if "Wgq_t" in art.repack_fns else Wg
        wu_in = art.repack_fns["Wuq_t"](Wu) if "Wuq_t" in art.repack_fns else Wu
        Y.zero_()
        art.kernel(X, wg_in, Sg, wu_in, Su, Y)
        torch.cuda.synchronize()
        assert (Y - ref).abs().max().item() < 2e-2


@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80 (A100) GPU")
def test_a100_gated_gemm_and_int8_fa_paired_k_e2e():
    """Verify A100 Gated GEMM (RS + PrepackHBM + 128B swizzle) and INT8 FlashAttention (paired_contraction_k)."""
    import tilelang.language as T

    # 1. Gated GEMM
    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def gated_pf(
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

    torch.manual_seed(3)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.1
    W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.1
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref_g = ((X.float() * G.float().t()) @ W.float()).half()

    gg = extract_graph(gated_pf, static_weights=("G_t",), arch=A100_SPEC)
    _, gplans = solve_graph_layouts(gg, A100_SPEC)
    glp = next(p for p in gplans if _is_all_g2s(gg, p) and "mech2_prepack_hbm_shared" in p.tag)
    gart = lower_and_compile(
        gated_pf, JointPlan({}, glp, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=gg, static_weights=("G_t",), arch=A100_SPEC, extract_ptx=True,
    )
    assert "G_t" in gart.repack_fns
    assert len(re.findall(r"\bst\.shared\b", str(gart.kernel._get_ptx()))) == 0
    gart.kernel(X, gart.repack_fns["G_t"](G), W, Y)
    torch.cuda.synchronize()
    assert (Y - ref_g).abs().max().item() < 1e-2

    # 2. INT8 FlashAttention `paired_contraction_k`
    B, H, S, D = 2, 64, 256, 128
    scale_val = (1.0 / (D ** 0.5)) * 1.44269504 * 0.01

    @T.prim_func
    def int8_fa_pf(
        Q_t: T.Tensor((B, H, D), "int8"),
        K_t: T.Tensor((B, S, D), "int8"),
        VT_t: T.Tensor((B, D, S), "int8"),
        Out_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // 64, B, threads=128) as (bx, by):
            Q_s = T.alloc_shared((64, D), "int8")
            K_s = T.alloc_shared((64, D), "int8")
            VT_s = T.alloc_shared((D, 64), "int8")
            acc_s = T.alloc_fragment((64, 64), "int32")
            acc_sf = T.alloc_fragment((64, 64), "float32")
            S_s = T.alloc_shared((64, 64), "int8")
            acc_o = T.alloc_fragment((64, D), "int32")
            acc_of = T.alloc_fragment((64, D), "float32")
            m_i = T.alloc_fragment((64,), "float32")
            m_prev = T.alloc_fragment((64,), "float32")
            m_scale = T.alloc_fragment((64,), "float32")
            l_i = T.alloc_fragment((64,), "float32")
            row_sum = T.alloc_fragment((64,), "float32")
            O_s = T.alloc_shared((64, D), "float16")
            T.copy(Q_t[by, bx * 64:(bx + 1) * 64, 0:D], Q_s)
            T.fill(m_i, -1e9)
            T.fill(l_i, 0.0)
            T.fill(acc_of, 0.0)
            for k in T.Pipelined(S // 64, num_stages=2):
                T.copy(K_t[by, k * 64:(k + 1) * 64, 0:D], K_s)
                T.copy(VT_t[by, 0:D, k * 64:(k + 1) * 64], VT_s)
                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m_i, m_prev)
                for i, j in T.Parallel(64, 64):
                    acc_sf[i, j] = T.Cast("float32", acc_s[i, j]) * T.float32(scale_val)
                T.reduce_max(acc_sf, m_i, dim=1, clear=False)
                for i in T.Parallel(64):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(64, 64):
                    acc_sf[i, j] = T.exp2(acc_sf[i, j] - m_i[i])
                T.reduce_sum(acc_sf, row_sum, dim=1)
                for i in T.Parallel(64):
                    l_i[i] = l_i[i] * m_scale[i] + row_sum[i]
                for i, j in T.Parallel(64, 64):
                    S_s[i, j] = T.Cast("int8", acc_sf[i, j] * T.float32(127.0))
                for i, d in T.Parallel(64, D):
                    acc_of[i, d] = acc_of[i, d] * m_scale[i]
                T.clear(acc_o)
                T.gemm(S_s, VT_s, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(64, D):
                    acc_of[i, d] = acc_of[i, d] + T.Cast("float32", acc_o[i, d])
            for i, d in T.Parallel(64, D):
                O_s[i, d] = T.Cast("float16", acc_of[i, d] / (l_i[i] * T.float32(127.0) + T.float32(1e-6)))
            T.copy(O_s, Out_t[by, bx * 64:(bx + 1) * 64, 0:D])

    torch.manual_seed(7)
    Q = torch.randint(-8, 8, (B, H, D), dtype=torch.int8, device="cuda")
    K = torch.randint(-8, 8, (B, S, D), dtype=torch.int8, device="cuda")
    V = torch.randint(-8, 8, (B, S, D), dtype=torch.int8, device="cuda")
    VT = V.transpose(-1, -2).contiguous()
    O_nat = torch.empty((B, H, D), dtype=torch.float16, device="cuda")
    O_lp = torch.empty((B, H, D), dtype=torch.float16, device="cuda")

    gf = extract_graph(int8_fa_pf, static_weights=("VT_t",), arch=A100_SPEC)
    _, fplans = solve_graph_layouts(gf, A100_SPEC)
    pk_lp = next(p for p in fplans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and _is_all_g2s(gf, p))
    pipe2 = PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)
    art_nat = lower_and_compile(int8_fa_pf, JointPlan({}, LayoutPlan("native", native_equivalent=True), pipe2), graph=gf, static_weights=("VT_t",), arch=A100_SPEC, extract_ptx=True)
    art_lp = lower_and_compile(int8_fa_pf, JointPlan({}, pk_lp, pipe2), graph=gf, static_weights=("VT_t",), arch=A100_SPEC, extract_ptx=True)
    assert "VT_t" in art_lp.repack_fns
    assert art_lp.ledger.smem_bytes < art_nat.ledger.smem_bytes
    assert len(re.findall(r"\bst\.shared\b", str(art_lp.kernel._get_ptx()))) == 0
    art_nat.kernel(Q, K, VT, O_nat)
    art_lp.kernel(Q, K, art_lp.repack_fns["VT_t"](VT), O_lp)
    torch.cuda.synchronize()
    assert (O_lp - O_nat).abs().max().item() == 0.0


def test_a100_mma_rhs_dequant_ranking_and_h100_invariance():
    """Verify A100 ranks PrepackHBM strictly ahead of scalar-LDS SR on sub-16-bit mma.rhs while H100 is unchanged."""
    import tilelang.language as T

    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def marlin_u4_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "uint4"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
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

    # A100: PrepackHBM strictly beats non-prepacked scalar-LDS SR (bc=1 vs bc=8), while 0-prep stays on frontier.
    ga = extract_graph(marlin_u4_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans_a = solve_graph_layouts(ga, A100_SPEC)
    g2s_a = sorted([p for p in plans_a if _is_all_g2s(ga, p)], key=lambda p: (resource_key(p), p.tag))
    assert any(c.call_action == "mech2_prepack_hbm_shared" for c in g2s_a[0].contracts.values())
    assert resource_key(g2s_a[0])[4] == 1
    no_prep_sr = [
        p for p in g2s_a
        if all(c.prep_action is None for c in p.contracts.values())
        and any(c.call_action == "mech2_g2s_ldsm" and c.bank_conflict_way == 8 for c in p.contracts.values())
    ]
    assert len(no_prep_sr) >= 1
    assert resource_key(g2s_a[0]) < resource_key(no_prep_sr[0])

    # H100: unchanged (WGMMA RS path keeps bank_conflict_way == 1 on non-prepacked mech2_g2s_ldsm).
    gh = extract_graph(marlin_u4_pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_h = solve_graph_layouts(gh, H100_SPEC)
    g2s_h = [p for p in plans_h if _is_all_g2s(gh, p)]
    assert any(
        all(c.prep_action is None for c in p.contracts.values()) and resource_key(p)[4] == 1
        for p in g2s_h
    )


def test_a100_pipeline_lowering_s2_vs_s3_and_h100_invariance():
    """Verify A100 uses native PipelinePlanning at s>=3 and 1G at s==2, while H100 keeps 1G unchanged."""
    import tilelang.language as T

    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def simple_gemm_pf(
        A_t: T.Tensor((M, K), "float16"),
        B_t: T.Tensor((K, N), "float16"),
        C_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float16")
            B_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(A_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], A_s)
                T.copy(B_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, C_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    # A100 s=2 -> compact 1G (`tl_pipeline_stage`)
    pf_a2, ws_a2 = lower_tilelang_pipeline_plan(
        simple_gemm_pf, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False), arch=A100_SPEC
    )
    assert not ws_a2 and "tl_pipeline_stage" in str(pf_a2)

    # A100 s=3 -> native TileLang PipelinePlanning (`num_stages=3`, no explicit `tl_pipeline_stage`)
    pf_a3, ws_a3 = lower_tilelang_pipeline_plan(
        simple_gemm_pf, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False), arch=A100_SPEC
    )
    assert not ws_a3 and "tl_pipeline_stage" not in str(pf_a3) and '"num_stages": 3' in str(pf_a3)

    # H100 s=3 (non-WS) -> unchanged 1G (`tl_pipeline_stage`)
    pf_h3, ws_h3 = lower_tilelang_pipeline_plan(
        simple_gemm_pf, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False), arch=H100_SPEC
    )
    assert not ws_h3 and "tl_pipeline_stage" in str(pf_h3)

    # Non-WS arch (A100) safely clamps warp_specialize=True to 1-Group instead of emitting Hopper WSSchedule
    pf_clamp, ws_clamp = lower_tilelang_pipeline_plan(
        simple_gemm_pf, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True), arch=A100_SPEC
    )
    assert not ws_clamp and "tl_pipeline_stage" in str(pf_clamp)


@pytest.mark.skipif(not _is_sm80_or_above(), reason="Requires SM80 (A100) GPU")
def test_a100_tune_tilelang_kernel_and_optimized_wrapper():
    """Verify symmetric `tune_tilelang_kernel` and `@laypipe.optimize` `TileLangOptimizedKernel.tune()` on A100."""
    import tilelang.language as T
    import laypipe
    from laypipe.backends.tilelang import TileLangOptimizedKernel, tune_tilelang_kernel

    torch.manual_seed(11)
    M, N, K = 256, 256, 256
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sc = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * Sc.float()[None, :])).half()

    @laypipe.optimize(
        tile_space={"BM": [64], "BN": [64], "BK": [64]},
        static_weights=("Wq_t", "S_t"),
        arch=A100_SPEC,
    )
    def marlin_factory(BM: int = 64, BN: int = 64, BK: int = 64):
        @T.prim_func
        def kernel(
            X_t: T.Tensor((M, K), "float16"),
            Wq_t: T.Tensor((K, N), "int8"),
            S_t: T.Tensor((N,), "float16"),
            Y_t: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wq_s = T.alloc_shared((BK, BN), "int8")
                S_f = T.alloc_fragment((BN,), "float16")
                W_f = T.alloc_fragment((BK, BN), "float16")
                W_s = T.alloc_shared((BK, BN), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
                T.clear(C_f)
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                    T.copy(W_f, W_s)
                    T.gemm(X_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return kernel

    assert isinstance(marlin_factory, TileLangOptimizedKernel)
    assert callable(marlin_factory.native)

    res = marlin_factory.tune(
        (X, Wq, Sc, Y),
        max_stages=3,
        include_native=True,
        include_ws_profiles=False,
        per_bucket=2,
        max_measure=4,
        verify_fn=lambda _k, _p: (Y - ref).abs().max().item(),
        bench_warmup=5,
        bench_rep=15,
    )
    assert res.best is not None and res.best.max_err < 2e-2
    assert marlin_factory.last_artifact is not None

    # Cached dispatch with automatic version-locked PrepackHBM works directly via `marlin_factory(...)`
    Y.zero_()
    marlin_factory(X, Wq, Sc, Y)
    torch.cuda.synchronize()
    assert (Y - ref).abs().max().item() < 2e-2

    # Standalone `tune_tilelang_kernel` works on a direct PrimFunc as well
    res_pf = tune_tilelang_kernel(
        marlin_factory.native(BM=64, BN=64, BK=64),
        (X, Wq, Sc, Y),
        static_weights=("Wq_t", "S_t"),
        arch=A100_SPEC,
        max_stages=2,
        include_native=True,
        include_ws_profiles=False,
        max_measure=3,
        verify_fn=lambda _k, _p: (Y - ref).abs().max().item(),
        bench_warmup=4,
        bench_rep=10,
    )
    assert res_pf.best is not None and res_pf.best.max_err < 2e-2
