"""Tests for TileLang Chapter 10 adapter & graph extraction on real MLA + Gated GEMM kernels."""

import math
import pytest
import torch
import tilelang.language as T

import laypipe
from laypipe import H100_SPEC
from laypipe.backends.tilelang import TileLangOptimizedKernel


def _make_tilelang_mla(dtype_str: str = "float16", static_weights: tuple[str, ...] = ()):
    @laypipe.optimize(
        tile_space={"block_H": [64], "block_N": [64]},
        static_weights=static_weights,
        arch=H100_SPEC,
    )
    def mla_decode(
        batch=1,
        heads=128,
        kv_head_num=1,
        seqlen_kv=1024,
        dim=128,
        pe_dim=64,
        block_N=64,
        block_H=64,
        threads=256,
    ):
        scale = ((1.0 / (dim + pe_dim)) ** 0.5) * 1.44269504
        dtype = getattr(T, dtype_str)
        accum_dtype = T.float32
        kv_group_num = heads // kv_head_num
        valid_block_h = min(block_H, kv_group_num)

        @T.prim_func
        def main(
            Q: T.Tensor([batch, heads, dim], dtype),
            Q_pe: T.Tensor([batch, heads, pe_dim], dtype),
            KV: T.Tensor([batch, seqlen_kv, kv_head_num, dim], dtype),
            K_pe: T.Tensor([batch, seqlen_kv, kv_head_num, pe_dim], dtype),
            Output: T.Tensor([batch, heads, dim], T.float16),
        ):
            with T.Kernel(heads // valid_block_h, batch, threads=threads) as (hid, bid):
                Q_shared = T.alloc_shared([block_H, dim], dtype)
                S_shared = T.alloc_shared([block_H, block_N], dtype)
                Q_pe_shared = T.alloc_shared([block_H, pe_dim], dtype)
                KV_shared = T.alloc_shared([block_N, dim], dtype)
                K_pe_shared = T.alloc_shared([block_N, pe_dim], dtype)
                O_shared = T.alloc_shared([block_H, dim], T.float16)
                acc_s = T.alloc_fragment([block_H, block_N], accum_dtype)
                acc_o = T.alloc_fragment([block_H, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_H], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_H], accum_dtype)
                scores_scale = T.alloc_fragment([block_H], accum_dtype)
                scores_sum = T.alloc_fragment([block_H], accum_dtype)
                logsum = T.alloc_fragment([block_H], accum_dtype)

                cur_kv_head = hid // (kv_group_num // block_H)
                T.copy(Q[bid, hid * valid_block_h : (hid + 1) * valid_block_h, :], Q_shared)
                T.copy(Q_pe[bid, hid * valid_block_h : (hid + 1) * valid_block_h, :], Q_pe_shared)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                for k in T.Pipelined(T.ceildiv(seqlen_kv, block_N), num_stages=2):
                    T.copy(KV[bid, k * block_N : (k + 1) * block_N, cur_kv_head, :], KV_shared)
                    T.copy(K_pe[bid, k * block_N : (k + 1) * block_N, cur_kv_head, :], K_pe_shared)
                    T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol, clear_accum=True)
                    T.gemm(Q_pe_shared, K_pe_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_H):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(block_H):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                    for i, j in T.Parallel(block_H, block_N):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    T.copy(acc_s, S_shared)
                    for i in T.Parallel(block_H):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    for i, j in T.Parallel(block_H, dim):
                        acc_o[i, j] *= scores_scale[i]
                    T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullCol)

                for i, j in T.Parallel(block_H, dim):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O_shared)
                T.copy(O_shared, Output[bid, hid * valid_block_h : (hid + 1) * valid_block_h, :])

        return main

    return mla_decode


def test_tilelang_mla_fp16_graph_extraction():
    kernel = _make_tilelang_mla("float16", static_weights=("KV",))
    assert isinstance(kernel, TileLangOptimizedKernel)
    g = kernel.extract_graph()
    print("\n" + g.summary())

    # 1. Loop metadata
    assert g.frontend == "tilelang"
    assert len(g.loops) == 1
    lp = g.loops[0]
    assert lp.depth == 1 and lp.trip_count_est == 16 and lp.is_pipelined is True

    # 2. Loads & phase separation + HbmBoundary
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    assert set(loads.keys()) == {"Q", "Q_pe", "KV", "K_pe"}
    assert loads["Q"].phase == "prologue" and loads["Q"].loop_id is None
    assert loads["Q_pe"].phase == "prologue" and loads["Q_pe"].loop_id is None
    assert loads["KV"].phase == "in_loop" and loads["KV"].loop_id == 0
    assert loads["K_pe"].phase == "in_loop" and loads["K_pe"].loop_id == 0
    assert loads["KV"].hbm_boundary.mutability == "static_weight"
    assert loads["Q"].hbm_boundary.mutability == "dynamic"
    for name in ("Q", "Q_pe", "KV", "K_pe"):
        assert loads[name].hbm_boundary.can_fold_to_f2() is True
    assert loads["KV"].hbm_boundary.valid_shape == (64, 128)
    assert loads["KV"].hbm_boundary.bit_strides[0] == 2  # fp16 = 2 bytes inner stride

    # 3. Epilogue store
    stores = [n for n in g.nodes.values() if n.kind == "store"]
    assert len(stores) == 1
    assert stores[0].phase == "epilogue" and stores[0].loop_id is None
    assert stores[0].hbm_boundary.mutability == "output_abi"

    # 4. Explicit SSA phi nodes + is_loop_carried back-edges for acc_o, logsum, scores_max (const_init=True!)
    phis = {n.attrs["buffer"]: n for n in g.nodes.values() if n.kind == "phi"}
    assert set(phis.keys()) == {"acc_o", "logsum", "scores_max"}
    for bname, pnode in phis.items():
        assert pnode.attrs.get("const_init") is True
        inc = g.in_edges(pnode.id)
        ports = {e.dst_port for e in inc}
        assert ports == {"back"}, f"phi {bname} expected const_init back-edge only: {inc}"
        assert len(inc) == 1 and inc[0].is_loop_carried is True

    # 4b. Verify folded_copies WAR tracking: scores_max -> scores_max_prev MUST have has_war_overwrite=True!
    folded = g.attrs.get("folded_copies", ())
    war_copies = [fc for fc in folded if fc["src_buf"] == "scores_max" and fc["dst_buf"] == "scores_max_prev"]
    assert len(war_copies) == 1 and war_copies[0]["has_war_overwrite"] is True

    # 5. Core MLA bwd_bwd fan-out on KV: QK.rhs gets transpose view_matrix, PV.rhs gets identity!
    kv_out = g.out_edges(loads["KV"].id)
    assert len(kv_out) == 2
    by_dst_trans = {g.nodes[e.dst_op].attrs["trans_B"]: e for e in kv_out}
    assert set(by_dst_trans.keys()) == {True, False}
    e_qk = by_dst_trans[True]
    e_pv = by_dst_trans[False]
    assert e_qk.dst_port == "rhs" and e_qk.view_perm == (1, 0)
    assert e_qk.view_matrix is not None and e_qk.view_matrix.n_rows == 13 and not e_qk.view_matrix.is_identity()
    assert e_pv.dst_port == "rhs" and e_pv.view_perm is None and e_pv.view_matrix is None

    # 6. WGMMA nodes, Reduce nodes, Broadcast nodes, and topological ordering
    wgmmas = [n for n in g.nodes.values() if n.kind == "wgmma"]
    reduces = [n for n in g.nodes.values() if n.kind == "reduce"]
    bcasts = [n for n in g.nodes.values() if n.kind == "broadcast"]
    assert len(wgmmas) == 3
    assert len(reduces) == 2
    assert all(r.contraction_axes == (1,) and r.free_axes == (0,) for r in reduces)
    assert len(bcasts) >= 3  # scores_max->acc_s, scores_scale->acc_o, logsum->acc_o
    order = g.topo_order()
    assert len(order) == len(g.nodes)
    # Every node must participate in at least one dataflow edge & IDs must be dense 0..N-1 / 0..E-1
    connected = {e.src_op for e in g.edges.values()} | {e.dst_op for e in g.edges.values()}
    assert connected == set(g.nodes.keys())
    assert list(sorted(g.nodes.keys())) == list(range(len(g.nodes)))
    assert list(sorted(g.edges.keys())) == list(range(len(g.edges)))


def test_tilelang_unaligned_offset_and_linked_meta():
    """Verify non-zero constant slice base_bytes guard and quantized scale linked_meta linking."""

    @laypipe.optimize(tile_space={"BM": [64], "BK": [64]}, static_weights=("W", "W_scale"), arch=H100_SPEC)
    def dequant_offset(M=128, K=128, BM=64, BK=64):
        @T.prim_func
        def main(
            W: T.Tensor([M, K], T.float8_e4m3fn),
            W_scale: T.Tensor([M], T.float16),
            Y: T.Tensor([M, K], T.float16),
        ):
            with T.Kernel(1, threads=128) as bx:
                W_s = T.alloc_shared([BM, BK], T.float8_e4m3fn)
                S_f = T.alloc_fragment([BM], T.float16)
                Out_f = T.alloc_fragment([BM, BK], T.float16)
                # Deliberate unaligned non-zero constant start index 3 -> base_bytes != 0!
                T.copy(W[3 : 3 + BM, 0:BK], W_s)
                T.copy(W_scale[0:BM], S_f)
                for i, j in T.Parallel(BM, BK):
                    Out_f[i, j] = T.cast(W_s[i, j], T.float16) * S_f[i]
                T.copy(Out_f, Y[0:BM, 0:BK])

        return main

    g = dequant_offset.extract_graph()
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    assert loads["W"].hbm_boundary.base_bytes == 3 * 128 * 1
    assert loads["W"].hbm_boundary.can_fold_to_f2() is False
    assert loads["W_scale"].id in loads["W"].linked_meta


def test_tilelang_mla_fp8_graph_extraction():
    kernel = _make_tilelang_mla("float8_e4m3fn")
    g = kernel.extract_graph()
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    assert loads["KV"].elem_bits == 8
    assert loads["KV"].hbm_boundary.elem_bits == 8
    assert loads["KV"].hbm_boundary.bit_strides[0] == 1  # 1-byte FP8 stride
    assert loads["KV"].hbm_boundary.can_fold_to_f2() is True


def test_tilelang_transposed_parallel_and_non_pow2_stride():
    """Verify G[j, i] view_matrix extraction in T.Parallel & non-power-of-2 HbmBoundary guard."""

    @laypipe.optimize(tile_space={"BM": [64], "BK": [64]}, arch=H100_SPEC)
    def gated_non_pow2(M=128, K=90, BM=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor([M, K], T.bfloat16),
            G: T.Tensor([K, M], T.bfloat16),
            Y: T.Tensor([M, K], T.bfloat16),
        ):
            with T.Kernel(M // BM, threads=128) as bx:
                X_s = T.alloc_shared([BM, BK], T.bfloat16)
                G_s = T.alloc_shared([BK, BM], T.bfloat16)
                A_f = T.alloc_fragment([BM, BK], T.bfloat16)
                T.copy(X[bx * BM : (bx + 1) * BM, 0:BK], X_s)
                T.copy(G[0:BK, bx * BM : (bx + 1) * BM], G_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, Y[bx * BM : (bx + 1) * BM, 0:BK])

        return main

    g = gated_non_pow2.extract_graph()
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    # X has inner row stride = 90 (not a power of 2!) -> MUST reject F2 folding!
    assert loads["X"].hbm_boundary.can_fold_to_f2() is False
    # G has inner row stride = 128 (power of 2) -> folds cleanly!
    assert loads["G"].hbm_boundary.can_fold_to_f2() is True
    # Edge from Load(G) -> elem must carry view_perm=(1, 0) from G_s[j, i]
    g_out = g.out_edges(loads["G"].id)
    assert len(g_out) == 1
    assert g_out[0].view_perm == (1, 0)
    assert g_out[0].view_matrix is not None and not g_out[0].view_matrix.is_identity()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_tilelang_mla_e2e_gpu_execution_and_cache():
    """Compile and execute `@laypipe.optimize` TileLang MLA kernel on GPU and verify numerical accuracy."""
    torch.manual_seed(42)
    B, H, KV_H, S, D, PE = 1, 128, 1, 1024, 128, 64
    Q = torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.2
    Q_pe = torch.randn(B, H, PE, device="cuda", dtype=torch.float16) * 0.2
    KV = torch.randn(B, S, KV_H, D, device="cuda", dtype=torch.float16) * 0.2
    K_pe = torch.randn(B, S, KV_H, PE, device="cuda", dtype=torch.float16) * 0.2
    Out = torch.full((B, H, D), float("nan"), device="cuda", dtype=torch.float16)

    kernel = _make_tilelang_mla("float16")
    bound = kernel(batch=B, heads=H, kv_head_num=KV_H, seqlen_kv=S, dim=D, pe_dim=PE)
    bound(Q, Q_pe, KV, K_pe, Out)
    torch.cuda.synchronize()
    assert not torch.isnan(Out).any()

    # FP32 reference
    q_f = Q.float()  # (1, 128, 128)
    qp_f = Q_pe.float()  # (1, 128, 64)
    kv_f = KV[:, :, 0, :].float()  # (1, 1024, 128)
    kp_f = K_pe[:, :, 0, :].float()  # (1, 1024, 64)
    scores = (torch.matmul(q_f, kv_f.transpose(-1, -2)) + torch.matmul(qp_f, kp_f.transpose(-1, -2))) / math.sqrt(D + PE)
    probs = torch.softmax(scores, dim=-1)
    ref = torch.matmul(probs, kv_f).to(torch.float16)
    max_err = (Out - ref).abs().max().item()
    assert max_err < 1e-2, f"TileLang MLA max_err={max_err}"
    assert kernel.last_graph is not None and kernel.last_artifact is not None

    # Second call hits runtime cache without recompilation
    Out2 = torch.full_like(Out, float("nan"))
    prev_art = kernel.last_artifact
    bound(Q, Q_pe, KV, K_pe, Out2)
    torch.cuda.synchronize()
    assert kernel.last_artifact is prev_art
    assert torch.equal(Out, Out2)
