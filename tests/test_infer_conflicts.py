"""Unit & real-kernel tests for LayPipe Module 2 (`laypipe/infer.py`).

Tests:
1. Real TileLang FP16 MLA & Triton FP16 MLA: identical 4 canonical conflicts, 0 false positives!
2. Real TileLang FP8 MLA & Triton FP8 MLA: identical 5 canonical conflicts including exact 16-token
   3-cycle permutation on `cast(fp8) -> wgmma_PV.lhs`, AND Triton FP8 `MODE="pair"` cancels it back to 4!
3. Real TileLang Gated GEMM `Y = (X * G^T) @ W`: verifies `mul` is covered by unique `bwd` (not `fwd_fwd`),
   while `Load(X)->mul`, `Load(G)->mul`, `Load(W)->wgmma.rhs`, `wgmma->Store(Y)` are cleanly detected,
   plus verifies `folded_copies` `has_war_overwrite=False` on `A_f -> A_s`!
4. Synthetic orthogonal 2D (`GEOM` vs pure `SCOPE`) tests for all 3 classes (`fwd_bwd`, `bwd_bwd`, `fwd_fwd`),
   A100 vs H100 `port_allowed_scopes`, wave-front chain dedup, 1D bias broadcast conflict, and loop back-edge checks!
"""

import pytest
import tilelang.language as T

import laypipe
from laypipe import (
    A100_SPEC,
    H100_SPEC,
    Edge,
    Graph,
    LoopInfo,
    Node,
    axis_perm_view_matrix,
    classify_right_T,
    extract_bfly_shfl_rounds,
    infer_conflicts,
    matvec_f2,
    solve_left_pi,
    solve_right_T,
)
from tests.test_mla_tilelang_extract import _make_tilelang_mla
from tests.test_mla_triton_extract import mla_triton_fp16, mla_triton_fp8_variants


# ---------------------------------------------------------------------------
# 1. Real TileLang & Triton FP16 / FP8 MLA conflict inference
# ---------------------------------------------------------------------------

def test_infer_real_fp16_mla_tilelang_and_triton_isomorphic():
    g_tl = _make_tilelang_mla("float16", static_weights=("KV",)).extract_graph()
    sig16 = {"Q": "*fp16", "QP": "*fp16", "C": "*fp16", "KP": "*fp16", "Y": "*fp16", "N": "i32"}
    g_tr = mla_triton_fp16.extract_graph(sig16, {"H": 128, "D": 128, "M": 64, "T_BLK": 64})

    for label, g, kv_name in (("TileLang", g_tl, "load_KV"), ("Triton", g_tr, "load_C")):
        conflicts, fwd, bwd = infer_conflicts(g, H100_SPEC)
        assert len(conflicts) == 4, f"{label} FP16 MLA expected 4 conflicts, got:\n" + "\n".join(c.summary(g) for c in conflicts)

        # Exactly 1 bwd_bwd fork on KV/C (QK.rhs transposed vs PV.rhs identity)
        forks = [c for c in conflicts if c.kind == "bwd_bwd"]
        assert len(forks) == 1
        assert forks[0].has_geom_conflict is True and forks[0].has_scope_conflict is False
        assert g.nodes[forks[0].node_id].name.startswith(kv_name)
        assert len(forks[0].consumer_edges) == 2

        # Zero fwd_fwd conflicts (softmax reduces/broadcasts/phis all agree!)
        assert [c for c in conflicts if c.kind == "fwd_fwd"] == []

        # Exactly 3 fwd_bwd: Load(Q)->QK.lhs, Load(Q_pe)->QKpe.lhs, cast(acc_o)->Store(Y)
        # ZERO conflict on cast(acc_s)->PV.lhs in FP16! ZERO conflict on Load(K_pe)->QKpe.rhs!
        fb = [c for c in conflicts if c.kind == "fwd_bwd"]
        assert len(fb) == 3
        dst_kinds = sorted(g.nodes[g.edges[c.edge_id].dst_op].kind for c in fb)
        assert dst_kinds == ["store", "wgmma", "wgmma"]
        for c in fb:
            src_kind = g.nodes[g.edges[c.edge_id].src_op].kind
            dst_kind = g.nodes[g.edges[c.edge_id].dst_op].kind
            assert not (src_kind == "cast" and dst_kind == "wgmma"), f"{label} FP16 false conflict on PV.lhs!"


def test_infer_real_fp8_mla_tilelang_and_triton_exact_16token_perm_and_pair_cancel():
    g_tl8 = _make_tilelang_mla("float8_e4m3fn", static_weights=("KV",)).extract_graph()
    sig8 = {"Q": "*fp8e4nv", "QP": "*fp8e4nv", "C": "*fp8e4nv", "KP": "*fp8e4nv", "Y": "*fp16", "N": "i32"}
    g_tr8 = mla_triton_fp8_variants.extract_graph(
        sig8, {"H": 128, "D": 128, "M": 64, "T_BLK": 64, "MODE": "base", "USE_MASK": False}
    )

    for label, g in (("TileLang FP8", g_tl8), ("Triton FP8", g_tr8)):
        conflicts, _, _ = infer_conflicts(g, H100_SPEC)
        assert len(conflicts) == 5, f"{label} expected 5 conflicts, got:\n" + "\n".join(c.summary(g) for c in conflicts)

        # Find the exact FP8 cast -> wgmma_PV.lhs conflict
        pv_lhs = [
            c for c in conflicts
            if c.kind == "fwd_bwd"
            and g.nodes[g.edges[c.edge_id].src_op].kind == "cast"
            and g.nodes[g.edges[c.edge_id].dst_op].kind == "wgmma"
            and g.edges[c.edge_id].dst_port == "lhs"
        ]
        assert len(pv_lhs) == 1, f"{label} missing FP8 cast -> wgmma_PV.lhs conflict!"
        c_fp8 = pv_lhs[0]
        assert c_fp8.has_geom_conflict is True and c_fp8.has_scope_conflict is False

        # Verify solve_left_pi recovers the exact 16-token K-axis 3-cycle permutation!
        pi_res = solve_left_pi(c_fp8.L_src, c_fp8.L_dst)
        assert pi_res is not None
        P, c_off = pi_res
        assert c_off == 0
        # Row bits (6..11) MUST stay untouched; only K-axis low bits {1, 2, 3} permute!
        for r in range(6, 12):
            assert P.rows[r] == (1 << r)
        assert [matvec_f2(P, k) for k in range(16)] == [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]

        # Also verify right-inverse is intra-warp SHFL (2 rounds: 1 bfly + 1 lane swap)
        T_mat, t_vec = solve_right_T(c_fp8.L_src, c_fp8.L_dst)
        assert classify_right_T(T_mat, t_vec, c_fp8.L_src.dims) == "intra_warp_shfl"
        rounds, _ = extract_bfly_shfl_rounds(T_mat, c_fp8.L_src.dims, t_vec)
        assert rounds == 2

    # End-to-end directional cancellation check: Triton MODE="pair" applies exact 16-token perm on p & C!
    g_tr8_pair = mla_triton_fp8_variants.extract_graph(
        sig8, {"H": 128, "D": 128, "M": 64, "T_BLK": 64, "MODE": "pair", "USE_MASK": False}
    )
    cs_pair, _, _ = infer_conflicts(g_tr8_pair, H100_SPEC)
    assert len(cs_pair) == 4
    assert not any(
        c.kind == "fwd_bwd"
        and g_tr8_pair.nodes[g_tr8_pair.edges[c.edge_id].src_op].kind == "cast"
        and g_tr8_pair.nodes[g_tr8_pair.edges[c.edge_id].dst_op].kind == "wgmma"
        for c in cs_pair
    )


# ---------------------------------------------------------------------------
# 2. Real TileLang Gated GEMM: Y = (X * G^T) @ W + WAR folded_copies check
# ---------------------------------------------------------------------------

def test_infer_real_tilelang_gated_gemm_and_war_folded_copies():
    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W",), arch=H100_SPEC)
    def gated_gemm(M=128, N=128, K=128, BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            G: T.Tensor((K, M), "float16"),
            W: T.Tensor((K, N), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                G_s = T.alloc_shared((BK, BM), "float16")
                W_s = T.alloc_shared((BK, BN), "float16")
                A_f = T.alloc_fragment((BM, BK), "float16")
                A_s = T.alloc_shared((BM, BK), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.clear(C_f)
                for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                    T.copy(X[by * BM, k * BK], X_s)
                    T.copy(G[k * BK, by * BM], G_s)
                    T.copy(W[k * BK, bx * BN], W_s)
                    for i, j in T.Parallel(BM, BK):
                        A_f[i, j] = X_s[i, j] * G_s[j, i]
                    T.copy(A_f, A_s)
                    T.gemm(A_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM, bx * BN])
        return main

    g = gated_gemm.extract_graph()
    # Verify folded same-dtype copy A_f -> A_s has has_war_overwrite=False (pure storage shell, eliminable!)
    folded = g.attrs.get("folded_copies", ())
    af_to_as = [fc for fc in folded if fc["src_buf"] == "A_f" and fc["dst_buf"] == "A_s"]
    assert len(af_to_as) == 1 and af_to_as[0]["has_war_overwrite"] is False

    conflicts, _, _ = infer_conflicts(g, H100_SPEC)
    # Must NOT report mul as fwd_fwd (it is covered by unique bwd from wgmma.lhs!)
    assert [c for c in conflicts if c.kind == "fwd_fwd"] == []
    assert [c for c in conflicts if c.kind == "bwd_bwd"] == []
    # Expect exactly 4 fwd_bwd conflicts: Load(X)->mul, Load(G)->mul, Load(W)->wgmma.rhs, cast(C)->Store(Y)!
    assert len(conflicts) == 4, "\n".join(c.summary(g) for c in conflicts)
    pairs = sorted((g.nodes[g.edges[c.edge_id].src_op].name, g.nodes[g.edges[c.edge_id].dst_op].name) for c in conflicts)
    assert ("load_X", "elem_A_f") in pairs
    assert ("load_G", "elem_A_f") in pairs
    assert any(s == "load_W" and d.startswith("wgmma_") for s, d in pairs)
    assert any(s.startswith("cast_") and d == "store_Y" for s, d in pairs)


# ---------------------------------------------------------------------------
# 3. Synthetic orthogonal 2D (GEOM vs SCOPE), A100 vs H100, Chain Dedup, Loops, Bias
# ---------------------------------------------------------------------------

def test_pure_scope_conflicts_all_three_classes_and_a100_vs_h100():
    # 1) Single-edge pure SCOPE conflict on H100 (`elem{"reg"} -> wgmma.rhs{"shared"}`), ZERO scope conflict on A100!
    nodes = {
        0: Node(0, "load", "load_A", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "elem", "elem_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        3: Node(3, "wgmma", "wgmma_C", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
    }
    # Give load_B -> elem_B -> wgmma.rhs a (1,0) view so GEOMETRY matches 100% (cont_axis=0 after trans!),
    # isolating PURE SCOPE conflict (`elem{"reg"} & wgmma.rhs{"shared"} == empty`)!
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    edges = {
        0: Edge(0, 0, 3, "lhs", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16),
        2: Edge(2, 2, 3, "rhs", (64, 64), "float16", 16, view_matrix=V_t, view_perm=(1, 0)),
    }
    g = Graph("pure_scope_rhs", "synthetic", nodes, edges, loops={})

    cs_h100, _, _ = infer_conflicts(g, H100_SPEC)
    rhs_h100 = [c for c in cs_h100 if c.edge_id == 2]
    assert len(rhs_h100) == 1
    assert rhs_h100[0].has_geom_conflict is False and rhs_h100[0].has_scope_conflict is True

    # On A100, mma.rhs allows {"reg", "shared"} -> NO scope conflict AND NO geom conflict on edge 2!
    nodes_a100 = dict(nodes)
    nodes_a100[3] = Node(3, "mma", "mma_C", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1))
    g_a100 = Graph("pure_scope_rhs_a100", "synthetic", nodes_a100, edges, loops={})
    cs_a100, _, _ = infer_conflicts(g_a100, A100_SPEC)
    assert not any(c.edge_id == 2 for c in cs_a100)

    # 2) Multi-consumer pure SCOPE bwd_bwd fork: Load{"reg","shared"} -> {elem{"reg"}, wgmma.rhs{"shared"}}
    #    Each individual edge has non-empty intersection, ONLY total intersection is empty!
    nodes_fork = {
        0: Node(0, "load", "load_X", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "elem", "elem_X", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "wgmma", "wgmma_Y", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
    }
    edges_fork = {
        0: Edge(0, 0, 1, "in", (64, 64), "float16", 16),
        1: Edge(1, 0, 2, "rhs", (64, 64), "float16", 16, view_matrix=V_t, view_perm=(1, 0)),
    }
    g_fork = Graph("pure_scope_fork", "synthetic", nodes_fork, edges_fork, loops={})
    cs_fork, _, _ = infer_conflicts(g_fork, H100_SPEC)
    assert len(cs_fork) == 1
    assert cs_fork[0].kind == "bwd_bwd" and cs_fork[0].has_geom_conflict is False and cs_fork[0].has_scope_conflict is True
    assert cs_fork[0].node_id == 0

    # 3) Multi-producer pure SCOPE fwd_fwd join: custom arch with shared-only producer + reg-only producer -> phi{"reg","shared"}
    from dataclasses import replace
    custom_scopes = dict(H100_SPEC.port_allowed_scopes)
    custom_scopes[("load", "out")] = frozenset({"shared"})  # force shared-only load
    arch_custom = replace(H100_SPEC, port_allowed_scopes=custom_scopes)
    nodes_join = {
        0: Node(0, "load", "load_s", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_r0", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "elem", "elem_r", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        3: Node(3, "phi", "phi_join", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
    }
    edges_join = {
        0: Edge(0, 0, 3, "init", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16),
        2: Edge(2, 2, 3, "back", (64, 64), "float16", 16),
    }
    g_join = Graph("pure_scope_join", "synthetic", nodes_join, edges_join, loops={})
    cs_join, _, _ = infer_conflicts(g_join, arch_custom)
    join_cs = [c for c in cs_join if c.kind == "fwd_fwd" and c.node_id == 3]
    assert len(join_cs) == 1 and join_cs[0].has_geom_conflict is False and join_cs[0].has_scope_conflict is True


def test_fwd_fwd_join_without_bwd_and_loop_phi_tail_checks():
    # 1) Uncovered fwd_fwd join: elem(Load_A, Load_B^T) -> reduce_sum (no downstream hard anchor bwd!)
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    nodes = {
        0: Node(0, "load", "load_A", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "elem", "mul_AB", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        3: Node(3, "reduce", "red_sum", None, "prologue", (64,), "float16", 16, contraction_axes=(1,), free_axes=(0,)),
    }
    edges = {
        0: Edge(0, 0, 2, "in", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16, view_matrix=V_t, view_perm=(1, 0)),
        2: Edge(2, 2, 3, "in", (64, 64), "float16", 16),
    }
    g = Graph("fwd_fwd_reduce", "synthetic", nodes, edges, loops={})
    cs, _, _ = infer_conflicts(g, H100_SPEC)
    assert len(cs) == 1 and cs[0].kind == "fwd_fwd" and cs[0].node_id == 2 and cs[0].has_geom_conflict is True

    # 2) Pass 1 tail check catches loop-header phi fwd_fwd when init layout (load) != back layout (wgmma.acc)!
    nodes_loop = {
        0: Node(0, "load", "load_init", None, "prologue", (64, 64), "float32", 32, free_axes=(0, 1)),
        1: Node(1, "phi", "phi_acc", 0, "in_loop", (64, 64), "float32", 32, free_axes=(0, 1)),
        2: Node(2, "wgmma", "wgmma_body", 0, "in_loop", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
    }
    edges_loop = {
        0: Edge(0, 0, 1, "init", (64, 64), "float32", 32),
        1: Edge(1, 1, 2, "acc", (64, 64), "float32", 32),
        2: Edge(2, 2, 1, "back", (64, 64), "float32", 32, is_loop_carried=True),
    }
    g_loop = Graph("loop_phi_mismatch", "synthetic", nodes_loop, edges_loop, loops={0: LoopInfo(0, None, 1, 8, True, "k")})
    cs_loop, _, _ = infer_conflicts(g_loop, H100_SPEC)
    # phi is covered by unique bwd from wgmma.acc -> init edge (E0: load_init -> phi) MUST be flagged as fwd_bwd!
    assert any(c.kind == "fwd_bwd" and c.edge_id == 0 for c in cs_loop)

    # 3) If phi has NO downstream bwd (e.g., feeds reduce instead of wgmma.acc), phi MUST be flagged as fwd_fwd!
    nodes_loop2 = {
        0: Node(0, "load", "load_init", None, "prologue", (64, 64), "float32", 32, free_axes=(0, 1)),
        1: Node(1, "phi", "phi_x", 0, "in_loop", (64, 64), "float32", 32, free_axes=(0, 1)),
        2: Node(2, "elem", "elem_x", 0, "in_loop", (64, 64), "float32", 32, free_axes=(0, 1)),
        3: Node(3, "reduce", "red_x", 0, "in_loop", (64,), "float32", 32, contraction_axes=(1,), free_axes=(0,)),
    }
    edges_loop2 = {
        0: Edge(0, 0, 1, "init", (64, 64), "float32", 32),
        1: Edge(1, 1, 2, "in", (64, 64), "float32", 32),
        2: Edge(2, 2, 1, "back", (64, 64), "float32", 32, view_matrix=V_t, view_perm=(1, 0), is_loop_carried=True),
        3: Edge(3, 2, 3, "in", (64, 64), "float32", 32),
    }
    g_loop2 = Graph("loop_phi_fwd_fwd", "synthetic", nodes_loop2, edges_loop2, loops={0: LoopInfo(0, None, 1, 8, True, "k")})
    cs_loop2, _, _ = infer_conflicts(g_loop2, H100_SPEC)
    assert any(c.kind == "fwd_fwd" and c.node_id == 1 for c in cs_loop2)

    # 4) Pass 2 symmetric tail check catches loop-body bwd_bwd fork triggered ONLY after bwd[back_edge] feeds back!
    nodes_loop3 = {
        0: Node(0, "load", "load_init", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "phi", "phi_x", 0, "in_loop", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "wgmma", "mm_lhs", 0, "in_loop", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
        3: Node(3, "elem", "elem_body", 0, "in_loop", (64, 64), "float16", 16, free_axes=(0, 1)),
        4: Node(4, "store", "store_out", None, "epilogue", (64, 64), "float16", 16, free_axes=(0, 1)),
    }
    edges_loop3 = {
        0: Edge(0, 0, 1, "init", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "lhs", (64, 64), "float16", 16),
        2: Edge(2, 1, 3, "in", (64, 64), "float16", 16),
        3: Edge(3, 3, 1, "back", (64, 64), "float16", 16, is_loop_carried=True),
        4: Edge(4, 3, 4, "in", (64, 64), "float16", 16),
    }
    g_loop3 = Graph("loop_bwd_bwd_tail", "synthetic", nodes_loop3, edges_loop3, loops={0: LoopInfo(0, None, 1, 8, True, "k")})
    cs_loop3, _, _ = infer_conflicts(g_loop3, H100_SPEC)
    # elem_body feeds store_out (128b) AND phi_x.back (which feeds wgmma.lhs!) -> MUST detect bwd_bwd fork!
    assert any(c.kind == "bwd_bwd" and c.node_id in (1, 3) for c in cs_loop3)


def test_chain_dedup_and_1d_bias_broadcast_conflict():
    # 1) Unary chain Load -> elem1 -> elem2 -> cast -> wgmma.lhs collapses into 1 canonical conflict at cast->wgmma.lhs!
    nodes = {
        0: Node(0, "load", "load_A", None, "prologue", (64, 64), "float32", 32, free_axes=(0, 1)),
        1: Node(1, "elem", "e1", None, "prologue", (64, 64), "float32", 32, free_axes=(0, 1)),
        2: Node(2, "elem", "e2", None, "prologue", (64, 64), "float32", 32, free_axes=(0, 1)),
        3: Node(3, "cast", "c1", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        4: Node(4, "wgmma", "mm", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
    }
    edges = {
        0: Edge(0, 0, 1, "in", (64, 64), "float32", 32),
        1: Edge(1, 1, 2, "in", (64, 64), "float32", 32),
        2: Edge(2, 2, 3, "in", (64, 64), "float32", 32),
        3: Edge(3, 3, 4, "lhs", (64, 64), "float16", 16),
    }
    g = Graph("chain_dedup", "synthetic", nodes, edges, loops={})
    cs, _, _ = infer_conflicts(g, H100_SPEC)
    assert len(cs) == 1 and cs[0].edge_id == 3 and cs[0].chain_edges == (0, 1, 2, 3)

    # 2) 1D bias Load_1D(bias) -> bcast(kept=(0,)) -> elem(Load_2D(X), bcast(bias)) -> Store(Y):
    #    Load_2D(X) matches Store(Y) 100%, ONLY 1D bias disagrees with Store(Y)'s row layout -> 1 conflict on bcast->elem!
    nodes_b = {
        0: Node(0, "load", "load_X", None, "prologue", (64, 128), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_bias", None, "prologue", (64,), "float16", 16, free_axes=(0,)),
        2: Node(2, "broadcast", "bcast_bias", None, "prologue", (64, 128), "float16", 16, free_axes=(0,)),
        3: Node(3, "elem", "add_bias", None, "prologue", (64, 128), "float16", 16, free_axes=(0, 1)),
        4: Node(4, "store", "store_Y", None, "prologue", (64, 128), "float16", 16, free_axes=(0, 1)),
    }
    edges_b = {
        0: Edge(0, 0, 3, "in", (64, 128), "float16", 16),
        1: Edge(1, 1, 2, "in", (64,), "float16", 16),
        2: Edge(2, 2, 3, "in", (64, 128), "float16", 16),
        3: Edge(3, 3, 4, "in", (64, 128), "float16", 16),
    }
    g_b = Graph("bias_add", "synthetic", nodes_b, edges_b, loops={})
    cs_b, _, _ = infer_conflicts(g_b, H100_SPEC)
    assert len(cs_b) == 1 and cs_b[0].kind == "fwd_bwd" and cs_b[0].edge_id == 2
