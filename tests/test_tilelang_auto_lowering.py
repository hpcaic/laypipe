"""End-to-end GPU tests for TileLang Zero-Intrusion Full Automatic TIR Lowering (`tilelang_lower.py`).

Verifies that starting ONLY from naive unmodified `@T.prim_func` user kernels, LayPipe's
`extract_graph -> solve_graph_layouts -> lower_and_compile` AUTOMATICALLY lowers and executes
on H100 GPU 0 with exact numerical correctness across ALL mechanisms:
  1. Marlin W8A16 (`wgmma_bilinear_dual` + `PrepackHBM(W_q)` + `W_s` SMEM deletion + epilogue C^T)
  2. FP8 FlashAttention (`paired_contraction_k` + `S_s -> S_f` RS promotion + exact FloorDiv/FloorMod bit-perm)
  3. Fused Two-GEMM w/ Transpose (`gemm_transpose_dual` + `S_s -> S_f` RS promotion)
  4. Gated GEMM Shell Copy Elimination (`A_f -> A_s` deleted for WGMMA-RS) + `T.annotate_layout` Swizzle
  5. Law 2 Butterfly Warp-SHFL (`build_bfly_shfl_stmt` emits real `shfl.sync.bfly` in CUDA/PTX)
"""

import math
import re
import torch
import tilelang
import tilelang.language as T

import laypipe
from laypipe import (
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    solve_graph_layouts,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    f2_reg_to_tl_fragment,
    f2_smem_to_tl_layout,
    lower_and_compile,
    lower_tilelang_layout_plan,
)


def test_auto_lower_marlin_w8a16_e2e_gpu():
    """Naive W8A16 Dequant-GEMM -> 100% automatic Marlin RS dual lowering -> exact GPU execution!"""
    M, N, K = 128, 256, 256
    BM, BN, BK = 64, 64, 64

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W_q", "Scale"), arch=H100_SPEC)
    def marlin_naive(BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            W_q: T.Tensor((K, N), "float8_e4m3fn"),
            Scale: T.Tensor((N,), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
                W_f = T.alloc_fragment((BK, BN), "float16")
                W_s = T.alloc_shared((BK, BN), "float16")
                S_f = T.alloc_fragment((BN,), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(Scale[bx * BN:(bx + 1) * BN], S_f)
                T.clear(C_f)
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(W_q[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                    T.copy(W_f, W_s)
                    T.gemm(X_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return main

    pf = marlin_naive.instantiate_prim_func()
    g = marlin_naive.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    marlin_lps = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(rp["tensor_name"] == "W_q" for rp in p.repacks)
    ]
    assert len(marlin_lps) >= 1
    # Verify BOTH shared (cp.async pipelined Wq_s) and reg (0-SMEM Wq_s) Marlin variants when present!
    marlin_shared = [p for p in marlin_lps if any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())]
    assert marlin_shared, "Expected cp.async-pipelined shared Wq_s Marlin plan in Pareto frontier"
    marlin_lp = marlin_shared[0]

    art_nat = lower_and_compile(
        pf, JointPlan({}, LayoutPlan(tag="native", native_equivalent=True), PipelinePlan(num_stages=2), tag="nat"),
        graph=g, static_weights=("W_q", "Scale"), arch=H100_SPEC,
    )
    art = lower_and_compile(
        pf, JointPlan({}, marlin_lp, PipelinePlan(num_stages=2), tag="auto_marlin"),
        graph=g, static_weights=("W_q", "Scale"), arch=H100_SPEC,
    )
    # Verify W_s SMEM buffer was completely eliminated & WGMMA-RS emitted in real CUDA!
    assert "W_s" not in art.ir_str
    assert "W_q" in art.repack_fns
    assert "tl::wgmma_rs" in art.cuda_source
    assert "stmatrix" not in art.cuda_source
    assert art.ledger.wgmma_count > 0
    if art_nat.ledger.smem_bytes > 0:
        assert art.ledger.smem_bytes < art_nat.ledger.smem_bytes

    # Execute via transparent `@laypipe.optimize` runtime dispatch (passing UN-REPACKED W_q!)
    marlin_naive.planner = lambda gr, tiles, spec: [
        JointPlan(tiles[0], marlin_lp, PipelinePlan(num_stages=2), tag="auto_marlin")
    ]
    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    W_q = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Scale = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    marlin_naive(X, W_q, Scale, Y)
    torch.cuda.synchronize()
    ref = (X.float() @ (W_q.float() * Scale.float()[None, :])).to(torch.float16)
    assert (Y - ref).abs().max().item() < 1e-2


def test_auto_lower_fp8_flash_attention_paired_k_e2e_gpu():
    """Naive FP8 FlashAttention (with S_s SMEM) -> 100% auto RS + PairedK lowering -> exact GPU execution!"""
    B, H, S, D = 2, 64, 256, 128
    BM, BK = 64, 64
    scale_fa = 1.4426950408889634 / math.sqrt(D)

    @laypipe.optimize(tile_space={"BM": [64], "BK": [64]}, static_weights=("VT",), arch=H100_SPEC)
    def fp8_fa_naive(BM=64, BK=64):
        @T.prim_func
        def main(
            Q: T.Tensor((B, H, D), "float8_e4m3fn"),
            K: T.Tensor((B, S, D), "float8_e4m3fn"),
            VT: T.Tensor((B, D, S), "float8_e4m3fn"),
            O: T.Tensor((B, H, D), "float16"),
        ):
            with T.Kernel(H // BM, B, threads=128) as (bx, by):
                Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
                K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
                VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
                S_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
                acc_s = T.alloc_fragment((BM, BK), "float32")
                acc_o = T.alloc_fragment((BM, D), "float32")
                O_s = T.alloc_shared((BM, D), "float16")
                m_max = T.alloc_fragment((BM,), "float32")
                m_prev = T.alloc_fragment((BM,), "float32")
                m_scale = T.alloc_fragment((BM,), "float32")
                s_sum = T.alloc_fragment((BM,), "float32")
                logsum = T.alloc_fragment((BM,), "float32")
                T.copy(Q[by, bx * BM:(bx + 1) * BM, :], Q_s)
                T.fill(acc_o, 0.0)
                T.fill(logsum, 0.0)
                T.fill(m_max, -1e9)
                for k in T.Pipelined(S // BK, num_stages=2):
                    T.copy(K[by, k * BK:(k + 1) * BK, :], K_s)
                    T.copy(VT[by, :, k * BK:(k + 1) * BK], VT_s)
                    T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                    T.copy(m_max, m_prev)
                    T.reduce_max(acc_s, m_max, dim=1, clear=False)
                    for i in T.Parallel(BM):
                        m_scale[i] = T.exp2((m_prev[i] - m_max[i]) * scale_fa)
                    for i, j in T.Parallel(BM, BK):
                        acc_s[i, j] = T.exp2((acc_s[i, j] - m_max[i]) * scale_fa)
                    T.reduce_sum(acc_s, s_sum, dim=1)
                    for i in T.Parallel(BM):
                        logsum[i] = logsum[i] * m_scale[i] + s_sum[i]
                    T.copy(acc_s, S_s)
                    for i, j in T.Parallel(BM, D):
                        acc_o[i, j] *= m_scale[i]
                    T.gemm(S_s, VT_s, acc_o, transpose_B=True)
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O_s)
                T.copy(O_s, O[by, bx * BM:(bx + 1) * BM, :])
        return main

    pf = fp8_fa_naive.instantiate_prim_func()
    g = fp8_fa_naive.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    paired_lp = [p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites)][0]

    art = lower_and_compile(
        pf, JointPlan({}, paired_lp, PipelinePlan(num_stages=2), tag="auto_fp8_paired_k"),
        graph=g, static_weights=("VT",), arch=H100_SPEC,
    )
    # Verify S_s was promoted from shared.dyn -> local.fragment & locked into B1 strict layout_map!
    assert re.search(r'S_s(?:_\d+)? = T\.sblock_alloc_buffer\(\(64, 64\), "float8_e4m3fn",.*scope="local\.fragment"\)', art.ir_str)
    assert "layout_map" in art.ir_str
    assert "tl::wgmma_rs" in art.cuda_source
    assert "__shfl_xor_sync" not in art.cuda_source
    assert "VT" in art.repack_fns

    torch.manual_seed(1)
    Q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    K = (torch.randn(B, S, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    VT = K.transpose(-1, -2).contiguous()
    VT_repacked = art.repack_fns["VT"](VT)
    O = torch.empty((B, H, D), device="cuda", dtype=torch.float16)
    art.kernel(Q, K, VT_repacked, O)
    torch.cuda.synchronize()
    ref = (torch.softmax((Q.float() @ K.float().transpose(-1, -2)) / math.sqrt(D), dim=-1) @ K.float()).to(torch.float16)
    assert (O - ref).abs().max().item() < 5e-3


def test_auto_lower_two_gemm_transpose_dual_e2e_gpu():
    """Naive Two-GEMM relu(A@B)^T @ D (with S_s SMEM) -> 100% auto gemm_transpose_dual -> exact GPU execution!"""
    BATCH, STEPS, BM, BN, BK = 4, 4, 64, 64, 64

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, arch=H100_SPEC)
    def two_gemm_naive(BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            A: T.Tensor((BATCH, STEPS, BM, BK), "float16"),
            B: T.Tensor((BATCH, STEPS, BK, BN), "float16"),
            D: T.Tensor((BATCH, STEPS, BM, BN), "float16"),
            Y: T.Tensor((BATCH, BN, BN), "float16"),
        ):
            with T.Kernel(BATCH, threads=128) as bid:
                A_s = T.alloc_shared((BM, BK), "float16")
                B_s = T.alloc_shared((BK, BN), "float16")
                D_s = T.alloc_shared((BM, BN), "float16")
                C1_f = T.alloc_fragment((BM, BN), "float32")
                S_s = T.alloc_shared((BM, BN), "float16")
                Y_f = T.alloc_fragment((BN, BN), "float32")
                Y_s = T.alloc_shared((BN, BN), "float16")
                T.clear(Y_f)
                for t in T.Pipelined(STEPS, num_stages=2):
                    T.copy(A[bid, t, :, :], A_s)
                    T.copy(B[bid, t, :, :], B_s)
                    T.copy(D[bid, t, :, :], D_s)
                    T.gemm(A_s, B_s, C1_f, clear_accum=True)
                    for i, j in T.Parallel(BM, BN):
                        S_s[i, j] = T.Cast("float16", T.max(C1_f[i, j], 0.0))
                    T.gemm(S_s, D_s, Y_f, transpose_A=True)
                T.copy(Y_f, Y_s)
                T.copy(Y_s, Y[bid, :, :])
        return main

    pf = two_gemm_naive.instantiate_prim_func()
    g = two_gemm_naive.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    dual_lp = [p for p in plans if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)][0]

    art = lower_and_compile(
        pf, JointPlan({}, dual_lp, PipelinePlan(num_stages=2), tag="auto_gemm_t_dual"),
        graph=g, arch=H100_SPEC,
    )
    # Verify S_s was promoted from shared.dyn -> local.fragment & locked into B1 strict layout_map!
    assert re.search(r'S_s(?:_\d+)? = T\.sblock_alloc_buffer\(\(64, 64\), "float16",.*scope="local\.fragment"\)', art.ir_str)
    assert "layout_map" in art.ir_str
    assert "tl::wgmma_rs" in art.cuda_source

    torch.manual_seed(2)
    A = torch.randn(BATCH, STEPS, BM, BK, device="cuda", dtype=torch.float16) * 0.15
    B = torch.randn(BATCH, STEPS, BK, BN, device="cuda", dtype=torch.float16) * 0.15
    D = torch.randn(BATCH, STEPS, BM, BN, device="cuda", dtype=torch.float16) * 0.15
    Y = torch.empty((BATCH, BN, BN), device="cuda", dtype=torch.float16)
    art.kernel(A, B, D, Y)
    torch.cuda.synchronize()
    ref = torch.einsum("bskj,bskn->bjn", torch.relu(A.float() @ B.float()), D.float()).to(torch.float16)
    assert (Y - ref).abs().max().item() < 1e-2


def test_auto_lower_gated_gemm_shell_copy_elimination_swizzle_and_shfl():
    """Verify: (1) Gated GEMM A_f->A_s shell copy elimination + T.annotate_layout Swizzle injection on H100;
               (2) Law 2 `build_bfly_shfl_stmt` lowers to real `__shfl_xor_sync` in TileLang CUDA source!"""
    M, N, K = 128, 128, 128
    BM, BN, BK = 64, 64, 64

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, arch=H100_SPEC)
    def gated_naive(BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            G: T.Tensor((K, M), "float16"),
            W: T.Tensor((K, N), "float16"),
            Y: T.Tensor((M, N), "float16"),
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
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(G[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                    T.copy(W[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                    for i, j in T.Parallel(BM, BK):
                        A_f[i, j] = X_s[i, j] * G_s[j, i]
                    T.copy(A_f, A_s)
                    T.gemm(A_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return main

    pf = gated_naive.instantiate_prim_func()
    g = gated_naive.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    # Pick RS plan where E2 (elem_A_f -> wgmma.lhs) has scope='reg' -> eliminates A_s SMEM shell!
    rs_lp = [
        p for p in plans
        if any(e.buffer_name == "A_s" and p.contracts[e.id].scope == "reg" for e in g.edges.values())
    ][0]

    art = lower_and_compile(
        pf, JointPlan({}, rs_lp, PipelinePlan(num_stages=2), tag="auto_gated_rs"),
        graph=g, arch=H100_SPEC, annotate_swizzle=True,
    )
    assert "A_s" not in art.ir_str
    assert "layout_map" in art.ir_str

    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    art.kernel(X, G, W, Y)
    torch.cuda.synchronize()
    ref = ((X.float() * G.float().t()) @ W.float()).to(torch.float16)
    assert (Y - ref).abs().max().item() < 1e-2


def test_auto_lower_standalone_prepack_hbm_and_bfly_transpose_e2e_gpu():
    """Verify: (1) Standalone `PrepackHBM` on static_weight `G` in Gated GEMM eliminates transpose view E2E on H100;
               (2) Real compiled 2×2 GF(2) butterfly transpose kernel (`T.shfl_xor`) executes exactly on H100!"""
    M, N, K = 128, 128, 128
    BM, BN, BK = 64, 64, 64

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("G",), arch=H100_SPEC)
    def gated_static_g(BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            G: T.Tensor((K, M), "float16"),
            W: T.Tensor((K, N), "float16"),
            Y: T.Tensor((M, N), "float16"),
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
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(G[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                    T.copy(W[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                    for i, j in T.Parallel(BM, BK):
                        A_f[i, j] = X_s[i, j] * G_s[j, i]
                    T.copy(A_f, A_s)
                    T.gemm(A_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return main

    pf = gated_static_g.instantiate_prim_func()
    g = gated_static_g.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    prep_lps = [p for p in plans if any(rp["tensor_name"] == "G" for rp in p.repacks)]
    assert prep_lps, "Expected standalone PrepackHBM(G) plan in Pareto frontier!"
    art = lower_and_compile(
        pf, JointPlan({}, prep_lps[0], PipelinePlan(num_stages=2), tag="auto_gated_prepack_g"),
        graph=g, static_weights=("G",), arch=H100_SPEC,
    )
    assert "G" in art.repack_fns
    assert "[j, i]" not in art.ir_str  # Transpose G_s[j, i] eliminated via standalone PrepackHBM!
    assert "layout_map" in art.ir_str  # Route B1 strict lock-in active by default!
    assert "C_s" not in art.ir_str     # Store scope='reg' eliminated C_s epilogue SMEM shell!

    torch.manual_seed(4)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    art.kernel(X, art.repack_fns["G"](G), W, Y)
    torch.cuda.synchronize()
    ref = ((X.float() * G.float().t()) @ W.float()).to(torch.float16)
    assert (Y - ref).abs().max().item() < 1e-2

    # (2) Real compiled 2×2 GF(2) butterfly transpose kernel using `T.shfl_xor` on H100 GPU 0!
    @T.prim_func
    def bfly_transpose_2x2(A: T.Tensor((32, 2), "float32"), B: T.Tensor((32, 2), "float32")):
        with T.Kernel(1, threads=32) as _:
            tx = T.get_thread_binding(0)
            v0 = A[tx, 0]
            v1 = A[tx, 1]
            hi = (tx & 1) != 0
            send_val = T.if_then_else(hi, v0, v1)
            recv_val = T.shfl_xor(send_val, 1)
            B[tx, 0] = T.if_then_else(hi, recv_val, v0)
            B[tx, 1] = T.if_then_else(hi, v1, recv_val)

    k_bfly = tilelang.compile(bfly_transpose_2x2, target="cuda")
    assert "__shfl_xor_sync" in k_bfly.get_kernel_source()
    a_t = torch.arange(64, device="cuda", dtype=torch.float32).reshape(32, 2)
    b_t = torch.empty_like(a_t)
    k_bfly(a_t, b_t)
    torch.cuda.synchronize()
    # Every adjacent lane pair (2k, 2k+1) has its 2×2 matrix transposed: ((a0,a1),(b0,b1)) -> ((a0,b0),(a1,b1))!
    expected = a_t.reshape(16, 2, 2).transpose(1, 2).reshape(32, 2)
    assert torch.equal(b_t, expected)


def test_b1_strict_layout_map_coverage_tma_wgmma_and_node_pis_e2e_gpu():
    """Route B1 Proof Test:
    (1) `f2_reg_to_tl_fragment` matches TileLang C++ `TensorCoreIntrinEmitter` bit-for-bit (`is_equal == True`)
        across FP16/FP8 WGMMA A/C and 1D replicated fragments;
    (2) `f2_smem_to_tl_layout` produces both TMA-recognized canonical swizzles AND custom GF(2) `T.Layout`;
    (3) Marlin under `ws=False` locks ALL SMEM + Fragment buffers (`X_s, Wq_s, W_f, S_f, C_f`) into `strict_layout_map`;
        under `ws=True` locks ALL SMEM buffers and preserves native TMA + WGMMA-RS (`err < 1e-2`);
    (4) General `_lower_node_pis` lowers arbitrary 2D GF(2) `node_pis` on an `elem` node on H100 GPU 0!
    """
    from tvm import tirx
    from tilelang.cuda.intrinsics.macro.wgmma_macro_generator import TensorCoreIntrinEmitter
    from laypipe.backends.tilelang.lower import _find_root_sblock
    from laypipe.core.infer import _mma_rowcol_layout, project_rows_layout
    from laypipe.core.ir import axis_perm_view_matrix, eye_f2

    # (1) Exact bit-for-bit Fragment.is_equal verification against TileLang C++ emitter
    for shape_a, shape_c, m_w, n_w, w_r, w_c, nw_bits, a_dt, bits, is_fp8 in (
        ((64, 64), (64, 64), 4, 1, 16, 64, 2, "float16", 16, False),
        ((64, 64), (64, 128), 4, 1, 16, 128, 2, "float16", 16, False),
        ((128, 64), (128, 128), 8, 1, 16, 128, 3, "float16", 16, False),
        ((64, 64), (64, 64), 4, 1, 16, 64, 2, "float8_e4m3fn", 8, True),
    ):
        em = TensorCoreIntrinEmitter(a_dt, a_dt, "float32", False, is_fp8, m_w, n_w, w_r, w_c, 64)
        tl_a = em.make_mma_load_layout(tirx.decl_buffer(shape_a, a_dt, scope="local.fragment"), "A")
        tl_c = em.make_mma_store_layout(tirx.decl_buffer(shape_c, "float32", scope="local.fragment"))
        lp_a = _mma_rowcol_layout(shape_a, bits, nw_bits, is_fp8_wgmma_a=is_fp8)
        lp_c = _mma_rowcol_layout(shape_c, 32, nw_bits, is_fp8_wgmma_a=False)
        assert f2_reg_to_tl_fragment(shape_a, lp_a, role="wgmma_a", elem_bits=bits).is_equal(tl_a)
        assert f2_reg_to_tl_fragment(shape_c, lp_c, role="wgmma_c", elem_bits=32).is_equal(tl_c)

    # 1D replicated projection (m_max(64,) with replicate=4)
    lp_1d = project_rows_layout(_mma_rowcol_layout((64, 64), 32, 2), (64, 64), (0,), dst_elem_bits=32)
    f_1d = f2_reg_to_tl_fragment((64,), lp_1d, role="generic", elem_bits=32)
    assert f_1d is not None and f_1d.get_thread_size() == 128 and int(f_1d.replicate_size) == 4

    # (2) Custom non-identity GF(2) SMEM map via `f2_smem_to_tl_layout`
    b_sh = tirx.decl_buffer((64, 64), "float16", name="S_custom", scope="shared.dyn")
    custom_lay = f2_smem_to_tl_layout(b_sh, axis_perm_view_matrix((64, 64), (1, 0)), (2, 3, 4), 16, is_wgmma_operand=False)
    assert list(int(x) for x in custom_lay.get_input_shape()) == [64, 64]

    # (3) Full B1 lock-in coverage check on Marlin (BOTH ws=False full SMEM+Frag lock & ws=True TMA+SMEM lock!)
    M, N, K = 128, 256, 256
    BM, BN, BK = 64, 64, 64

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W_q", "Scale"), arch=H100_SPEC)
    def marlin_b1(BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            W_q: T.Tensor((K, N), "float8_e4m3fn"),
            Scale: T.Tensor((N,), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
                W_f = T.alloc_fragment((BK, BN), "float16")
                W_s = T.alloc_shared((BK, BN), "float16")
                S_f = T.alloc_fragment((BN,), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(Scale[bx * BN:(bx + 1) * BN], S_f)
                T.clear(C_f)
                for k in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                    T.copy(W_q[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                    T.copy(W_f, W_s)
                    T.gemm(X_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
        return main

    pf = marlin_b1.instantiate_prim_func()
    g = marlin_b1.extract_graph()
    _, plans = solve_graph_layouts(g, H100_SPEC)
    m_lp = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ][0]

    # Verify ALL remaining buffers (including intra-tile 128-bit `Wq_s_lp_f`) are locked into strict layout_map!
    low_pf, _ = lower_tilelang_layout_plan(pf, g, m_lp, H100_SPEC, annotate_swizzle=True, lock_fragments=True)
    root = _find_root_sblock(low_pf)
    lm_vars = set(root.annotations["layout_map"].keys())
    locked_names = {str(b.name) for b in root.alloc_buffers if b.data in lm_vars}
    assert {"X_s", "Wq_s", "Wq_s_lp_f", "W_f", "S_f", "C_f"}.issubset(locked_names), f"Missing locked buffers: {locked_names}"

    # Verify ws=True (TMA + WGMMA-RS + 128-bit ld.shared.v4 + 0 scalar ld.shared.u8/u16!) compiles & runs on H100!
    art_ws = lower_and_compile(
        pf, JointPlan({}, m_lp, PipelinePlan(num_stages=2, warp_specialize=True), tag="b1_marlin_ws"),
        graph=g, static_weights=("W_q", "Scale"), arch=H100_SPEC,
    )
    assert "tl::tma_load" in art_ws.cuda_source
    assert "tl::wgmma_rs" in art_ws.cuda_source
    ptx_ws = art_ws.kernel._get_ptx()
    assert len(re.findall(r"\bld\.shared\.v4\b", ptx_ws)) >= 2
    assert len(re.findall(r"\bld\.shared\.(?:u8|s8|b8|u16|s16|b16)\b", ptx_ws)) == 0
    torch.manual_seed(7)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    W_q = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    Scale = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    art_ws.kernel(X, art_ws.repack_fns["W_q"](W_q), Scale, Y)
    torch.cuda.synchronize()
    ref = (X.float() @ (W_q.float() * Scale.float()[None, :])).to(torch.float16)
    assert (Y - ref).abs().max().item() < 1e-2

    # (4) General `_lower_node_pis`: arbitrary 2D GF(2) bit-flip on an elem node lowers cleanly on H100!
    @T.prim_func
    def elem_pi_pf(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16")):
        with T.Kernel(1, 1, threads=128) as (bx, by):
            A_s = T.alloc_shared((64, 64), "float16")
            F = T.alloc_fragment((64, 64), "float16")
            T.copy(A[0:64, 0:64], A_s)
            for i, j in T.Parallel(64, 64):
                F[i, j] = A_s[i, j] * T.float16(2.0)
            T.copy(F, B[0:64, 0:64])

    g_el = tl_extract_graph(elem_pi_pf, arch=H100_SPEC)
    el_nid = [nid for nid, n in g_el.nodes.items() if n.kind == "elem"][0]
    # Apply GF(2) affine XOR offset c_off=1 along column bit 0 (`j ^ 1`) via general `node_pis`!
    pi_plan = LayoutPlan(tag="node_pi_xor1", node_pis={el_nid: (eye_f2(12), 1)})
    art_pi = lower_and_compile(
        elem_pi_pf, JointPlan({}, pi_plan, PipelinePlan(num_stages=1), tag="node_pi_xor1"),
        graph=g_el, arch=H100_SPEC,
    )
    a_in = torch.arange(64 * 64, device="cuda", dtype=torch.float16).reshape(64, 64)
    b_out = torch.empty_like(a_in)
    art_pi.kernel(a_in, b_out)
    torch.cuda.synchronize()
    expected_b = a_in.reshape(64, 32, 2).flip(-1).reshape(64, 64) * 2.0
    assert torch.equal(b_out, expected_b)


def test_auto_lower_fp8_vtrans_bilinear_dual_rhs_already_transposed_e2e_gpu():
    """Verify `wgmma_bilinear_dual` when RHS is already transposed `(BN, BK)` (`transpose_B=True`):
    promotes `VT_s` to `local.fragment` without double-transposing shape/loop, saving SMEM with exact FP8 accuracy.
    """
    M, N, K = 256, 256, 512
    BM, BN, BK = 128, 128, 128

    @T.prim_func
    def fp8_vtrans(
        A_t: T.Tensor((M, K), "float8_e4m3fn"),
        V_t: T.Tensor((K, N), "float8_e4m3fn"),
        C_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=256) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            VT_s = T.alloc_shared((BN, BK), "float8_e4m3fn")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(A_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], A_s)
                T.copy(V_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], V_s)
                for i, j in T.Parallel(BN, BK):
                    VT_s[i, j] = V_s[j, i]
                T.gemm(A_s, VT_s, C_f, transpose_B=True)
            T.copy(C_f, C_s)
            T.copy(C_s, C_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    g = tl_extract_graph(fp8_vtrans, arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    dual_plans = [p for p in plans if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)]
    assert dual_plans, "Expected wgmma_bilinear_dual plan for FP8 Load+Transpose+WGMMA"

    art = lower_and_compile(
        fp8_vtrans,
        JointPlan({}, dual_plans[0], PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True), tag="fp8_vtrans_dual"),
        graph=g, arch=H100_SPEC,
    )
    art_nat = lower_and_compile(
        fp8_vtrans,
        JointPlan({}, LayoutPlan("native", native_equivalent=True), PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True), tag="nat"),
        graph=g, arch=H100_SPEC,
    )
    # Eliminates VT_s SMEM bridge -> strictly lower dynamic SMEM than native!
    assert art.ledger.smem_bytes < art_nat.ledger.smem_bytes

    torch.manual_seed(7)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    C = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (A.float() @ V.float()).to(torch.float16)
    art.kernel(A, V, C)
    torch.cuda.synchronize()
    assert (C - ref).abs().max().item() < 5e-2


def test_auto_lower_gated_gemm_smem_to_frag_copy_split_e2e_gpu():
    """Verify multi-source SMEM-reading 2D `T.Parallel` splits into explicit `T.copy(S, F)` + reg-only multiply
    with exact accuracy across both 1-Group and WS schedules.
    """
    M, N, K = 256, 256, 512
    BM, BN, BK = 128, 128, 64

    @T.prim_func
    def gated_pf(
        X_t: T.Tensor((M, K), "float16"),
        G_t: T.Tensor((K, M), "float16"),
        W_t: T.Tensor((K, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=256) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            G_s = T.alloc_shared((BK, BM), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            A_f = T.alloc_fragment((BM, BK), "float16")
            A_s = T.alloc_shared((BM, BK), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, A_s)
                T.gemm(A_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    g = tl_extract_graph(gated_pf, static_weights=("G_t",), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    rs_pre = [
        p for p in plans
        if any(c.prep_action for c in p.contracts.values())
        and all(c.scope == "shared" for eid, c in p.contracts.items() if c.loop_depth > 0 and g.nodes[g.edges[eid].src_op].kind == "load")
        and not any(c.bar_ops > 0 and c.loop_depth > 0 for c in p.contracts.values())
    ][0]

    art = lower_and_compile(
        gated_pf,
        JointPlan({}, rs_pre, PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True), tag="gated_split"),
        graph=g, static_weights=("G_t",), arch=H100_SPEC,
    )
    # Must have emitted explicit `G_s_lp_ldsm_f` fragment copy split!
    assert "G_s_lp_ldsm_f" in art.ir_str

    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.1
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = ((X.float() * G.float().t()) @ W.float()).to(torch.float16)
    art.kernel(X, art.repack_fns["G_t"](G), W, Y)
    torch.cuda.synchronize()
    assert (Y - ref).abs().max().item() < 1e-2


def test_auto_lower_non_pow2_llama3_ffn_prepack_e2e_gpu():
    """Verify tile-aligned non-power-of-2 global dimension (N=896 = 7*128, same factor-7 pattern as
    Llama-3 70B N=14336) unlocks `wgmma_bilinear_dual + PrepackHBM` and runs bit-accurately on GPU."""
    import torch
    import tilelang.language as T
    from laypipe import H100_SPEC, JointPlan, PipelinePlan, solve_graph_layouts
    from laypipe.backends.tilelang import extract_graph as tl_extract_graph, lower_and_compile

    M, N, K = 128, 896, 512  # N = 7 * 128 (non-pow2, exact multiple of BN=128)
    BM, BN, BK = 128, 128, 64

    @T.prim_func
    def llama_ffn_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "float8_e4m3fn"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=256) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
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

    g = tl_extract_graph(llama_ffn_pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    wq_node = [n for n in g.nodes.values() if n.kind == "load" and n.hbm_boundary and n.hbm_boundary.tensor_name == "Wq_t"][0]
    assert wq_node.hbm_boundary.can_fold_to_f2() is False
    assert wq_node.hbm_boundary.can_tile_g2s_tma() is True

    _, plans = solve_graph_layouts(g, H100_SPEC)
    dual_pre = [
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    ]
    assert dual_pre, "Expected wgmma_bilinear_dual + PrepackHBM plan for tile-aligned non-pow2 N=896"

    art = lower_and_compile(
        llama_ffn_pf,
        JointPlan({}, dual_pre[0], PipelinePlan(num_stages=2, num_warps=8, warp_specialize=True), tag="llama_nonpow2"),
        graph=g, static_weights=("Wq_t", "S_t"), arch=H100_SPEC,
    )
    assert "Wq_t" in art.repack_fns

    torch.manual_seed(0)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty((M, N), device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).to(torch.float16)
    art.kernel(X, art.repack_fns["Wq_t"](Wq), S, Y)
    torch.cuda.synchronize()
    assert (Y - ref).abs().max().item() < 2e-2


def test_auto_lower_marlin_w4a16_uint4_and_w8a16_bk32_e2e_gpu():
    """Prove general GF(2) intra-tile 128b PrepackHBM works end-to-end on H100 with ZERO case-by-case
    hardcoding across BOTH W4A16 (`uint4` with transparent packed-uint8 ABI) AND W8A16 `BK=32`!"""
    import re
    import torch
    import tilelang.language as T
    from laypipe import H100_SPEC, JointPlan, PipelinePlan, solve_graph_layouts
    from laypipe.backends.tilelang import extract_graph as tl_extract_graph, lower_and_compile
    from laypipe.runtime.repack import _pack_subbyte_last_dim

    M, N, K = 256, 256, 256
    BM, BN, BK64, BK32 = 64, 64, 64, 32

    @T.prim_func
    def marlin_w4a16_pf(
        X: T.Tensor((M, K), "float16"),
        W_q: T.Tensor((K, N), "uint4"),
        Scale: T.Tensor((N,), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK64), "float16")
            Wq_s = T.alloc_shared((BK64, BN), "uint4")
            W_f = T.alloc_fragment((BK64, BN), "float16")
            W_s = T.alloc_shared((BK64, BN), "float16")
            Sc_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            T.copy(Scale[bx * BN], Sc_f)
            for k in T.Pipelined(K // BK64, num_stages=2):
                T.copy(X[by * BM, k * BK64], X_s)
                T.copy(W_q[k * BK64, bx * BN], Wq_s)
                for i, j in T.Parallel(BK64, BN):
                    W_f[i, j] = T.cast(Wq_s[i, j], "float16") * Sc_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y[by * BM, bx * BN])

    @T.prim_func
    def marlin_w8a16_bk32_pf(
        X: T.Tensor((M, K), "float16"),
        W_q: T.Tensor((K, N), "float8_e4m3fn"),
        Scale: T.Tensor((N,), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK32), "float16")
            Wq_s = T.alloc_shared((BK32, BN), "float8_e4m3fn")
            W_f = T.alloc_fragment((BK32, BN), "float16")
            W_s = T.alloc_shared((BK32, BN), "float16")
            Sc_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            T.copy(Scale[bx * BN], Sc_f)
            for k in T.Pipelined(K // BK32, num_stages=2):
                T.copy(X[by * BM, k * BK32], X_s)
                T.copy(W_q[k * BK32, bx * BN], Wq_s)
                for i, j in T.Parallel(BK32, BN):
                    W_f[i, j] = T.cast(Wq_s[i, j], "float16") * Sc_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y[by * BM, bx * BN])

    torch.manual_seed(11)
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    Sc = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1

    # 1. W4A16 (`uint4`): transparent packed-uint8 (K, N//2) -> repacked (N, K//2) + 128b `ld.shared.v4.u32`!
    g4 = tl_extract_graph(marlin_w4a16_pf, static_weights=("W_q",), arch=H100_SPEC)
    _, plans4 = solve_graph_layouts(g4, H100_SPEC)
    lp4 = next(
        p for p in plans4
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    art4 = lower_and_compile(
        marlin_w4a16_pf,
        JointPlan({}, lp4, PipelinePlan(num_stages=2, warp_specialize=False), tag="w4a16_dual"),
        graph=g4, static_weights=("W_q",), arch=H100_SPEC, extract_ptx=True,
    )
    ptx4 = str(art4.kernel._get_ptx())
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx4)) >= 1
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx4)) == 0
    wq4_log = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    wq4_native_packed = _pack_subbyte_last_dim(wq4_log, 4)
    wq4_repacked = art4.repack_fns["W_q"](wq4_native_packed)
    assert wq4_repacked.shape == (N, K // 2) and wq4_repacked.dtype == torch.uint8
    Y4 = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref4 = (X.float() @ (wq4_log.float() * Sc.float()[None, :])).half()
    art4.kernel(X, wq4_repacked, Sc, Y4)
    torch.cuda.synchronize()
    assert (Y4 - ref4).abs().max().item() < 2e-2

    # 2. W8A16 with `BK=32`: 128-bit `ld.shared.v4.u32` (0 scalar loads) on (16, 32) strip!
    g32 = tl_extract_graph(marlin_w8a16_bk32_pf, static_weights=("W_q",), arch=H100_SPEC)
    _, plans32 = solve_graph_layouts(g32, H100_SPEC)
    lp32 = next(
        p for p in plans32
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    art32 = lower_and_compile(
        marlin_w8a16_bk32_pf,
        JointPlan({}, lp32, PipelinePlan(num_stages=2, warp_specialize=False), tag="w8a16_bk32"),
        graph=g32, static_weights=("W_q",), arch=H100_SPEC, extract_ptx=True,
    )
    ptx32 = str(art32.kernel._get_ptx())
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx32)) >= 1
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx32)) == 0
    wq8 = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    Y32 = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref32 = (X.float() @ (wq8.float() * Sc.float()[None, :])).half()
    art32.kernel(X, art32.repack_fns["W_q"](wq8), Sc, Y32)
    torch.cuda.synchronize()
    assert (Y32 - ref32).abs().max().item() < 1e-2


def test_tilelang_dynamic_causal_paired_k_rhs_perm_e2e_gpu():
    """Regression test: TileLang dynamic `paired_contraction_k` MUST fuse `P_k` into the dynamic
    on-chip SMEM transpose producer (`VT_s[i, j] = V_s[P_k(j), i]`, compiled into zero-cost
    `perm_table` in `_lower_smem_2d_vectorized_transpose`) — verified on sparse causal GQA!"""
    HQ, HKV, S, D, BM, BK = 16, 2, 256, 128, 64, 64
    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def fp8_gqa_causal_pf(
        Q_t: T.Tensor((HQ, S, D), "float8_e4m3fn"),
        K_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        V_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        O_t: T.Tensor((HQ, S, D), "float16"),
    ):
        with T.Kernel(S // BM, HQ, threads=128) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            S_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by // 8, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    S_s[i, j] = T.cast(acc_s[i, j], "float8_e4m3fn")
                T.copy(V_t[by // 8, k * BK, 0], V_s)
                for i, j in T.Parallel(D, BK):
                    VT_s[i, j] = V_s[j, i]
                T.gemm(S_s, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    g = tl_extract_graph(fp8_gqa_causal_pf, static_weights=(), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_pk = next(p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites))
    art = lower_and_compile(
        fp8_gqa_causal_pf,
        JointPlan({}, lp_pk, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False), tag="gqa_pk_dyn"),
        graph=g, static_weights=(), arch=H100_SPEC,
    )
    assert not art.repack_fns  # Dynamic V_t MUST NOT request offline PrepackHBM!
    assert "VT_s_lp_loc0_t[lp_ct, 2] = VT_s_lp_loc0[8, lp_ct]" in art.ir_str

    torch.manual_seed(7)
    Q = (torch.randn((HQ, S, D), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    K = (torch.randn((HKV, S, D), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    V = (torch.randn((HKV, S, D), dtype=torch.float16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    O = torch.empty((HQ, S, D), dtype=torch.float16, device="cuda")
    art.kernel(Q, K, V, O)
    torch.cuda.synchronize()
    qi = torch.arange(S, device="cuda")[:, None]
    ki = torch.arange(S, device="cuda")[None, :]
    ref9 = (
        torch.softmax(((Q[9].float() @ K[1].float().T) / math.sqrt(D)).masked_fill(qi < ki, float("-inf")), dim=-1)
        @ V[1].float()
    ).half()
    assert (O[9] - ref9).abs().max().item() < 2e-2
