"""Tests for LayPipe Modules 3 & 4 (`axis_rules.py`, `propagate.py`, `compose.py`, `verify.py`).

Tests:
1. Real TileLang & Triton FP16 MLA: single-SMEM zero-transpose `mech2_smem_mn_major` + joint 1-way Swizzle.
2. Real TileLang & Triton FP8 MLA: FP8 MN-major strictly banned; automatic 16-token `paired_contraction_k`
   sibling propagation couples `{C0, C3}` and merges via Rule B1 to 0 in-loop SHFL; zero duplicate KV repacks.
3. Real TileLang Gated GEMM: footprint split `[[0, 1], [2], [3]]`; Pareto frontier spans 0-SMEM `LDG+SHFL`,
   hybrid `TMA+Swizzle+LDSM.T` on `G`, full-SMEM `0-SHFL` in-loop, `PrepackHBM` on static `W`, and `RS`/`SS` on `A`.
4. Hopper WGMMA Bilinear Duality on pure SCOPE conflict (`elem{"reg"} -> wgmma.rhs{"shared"}`).
5. Axis-equivariance Mech 0 (`Reduce` K-axis, `Broadcast` dropped axis), Warp-locality & coupled `(m, k^m)` guards,
   loop-crossing hoist guard, non-pow2 `can_fold_to_f2() == False` fallback, `fwd_fwd` join solver.
6. Loop-aware 9D Pareto non-domination & `verify_plan()` negative mutation tests (catches all 5 violation classes).
"""

from dataclasses import replace
import pytest
import tilelang.language as T

import laypipe
from laypipe import (
    H100_SPEC,
    CarrierContract,
    Edge,
    F2Matrix,
    Graph,
    HbmBoundary,
    Layout,
    LayoutPlan,
    LoopInfo,
    Node,
    apply_axis_equivariance,
    axis_perm_view_matrix,
    build_hbm_bit_strides,
    eye_f2,
    find_footprint_components,
    infer_conflicts,
    resource_key,
    solve_conflict,
    solve_graph_layouts,
    verify_plan,
)
from laypipe.core.f2_core import from_cols_f2
from laypipe.core.compose import pareto_prune_by_capability
from laypipe.core.propagate import CandidatePlan
from tests.test_mla_tilelang_extract import _make_tilelang_mla
from tests.test_mla_triton_extract import mla_triton_fp16, mla_triton_fp8_variants


# ---------------------------------------------------------------------------
# 1. Real TileLang & Triton FP16 MLA
# ---------------------------------------------------------------------------

def test_solve_real_fp16_mla_tilelang_and_triton():
    g_tl = _make_tilelang_mla("float16", static_weights=("KV",)).extract_graph()
    sig16 = {"Q": "*fp16", "QP": "*fp16", "C": "*fp16", "KP": "*fp16", "Y": "*fp16", "N": "i32"}
    g_tr = mla_triton_fp16.extract_graph(sig16, {"H": 128, "D": 128, "M": 64, "T_BLK": 64})

    for label, g in (("TileLang FP16 MLA", g_tl), ("Triton FP16 MLA", g_tr)):
        conflicts, plans = solve_graph_layouts(g, H100_SPEC)
        assert len(conflicts) == 4
        assert len(plans) >= 4, f"{label} produced too few plans"

        # Every returned plan MUST pass independent static verification!
        for p in plans:
            ok, errs = verify_plan(g, p, H100_SPEC)
            assert ok, f"{label} plan {p.tag} failed verify_plan: {errs}"

        # Top Pareto plan MUST achieve 0 in-loop extra_smem, 0 in-loop SHFL, 0 in-loop bar, 1-way bank conflict
        # via single-SMEM zero-transpose K-major + MN-major joint Swizzle on KV/C!
        best = plans[0]
        rk = resource_key(best)
        assert rk[0] == 0 and rk[2] == 0 and rk[3] == 0 and rk[4] == 1, f"{label} best rk={rk}"
        assert any("wgmma_mn_major" in c.call_action for c in best.contracts.values())

        # Verify both RS (reg) and SS (shared) carriers exist on prologue Q/Q_pe or unconflicted PV.lhs
        scopes_seen = {
            c.scope for p in plans for eid, c in p.contracts.items()
            if g.nodes[g.edges[eid].dst_op].kind == "wgmma" and g.edges[eid].dst_port == "lhs"
        }
        assert scopes_seen == {"reg", "shared"}


# ---------------------------------------------------------------------------
# 2. Real TileLang & Triton FP8 MLA (FP8 MN-major banned + PairedK coupling!)
# ---------------------------------------------------------------------------

def test_solve_real_fp8_mla_tilelang_and_triton_paired_k_and_no_mn_major():
    g_tl8 = _make_tilelang_mla("float8_e4m3fn", static_weights=("KV",)).extract_graph()
    sig8 = {"Q": "*fp8e4nv", "QP": "*fp8e4nv", "C": "*fp8e4nv", "KP": "*fp8e4nv", "Y": "*fp16", "N": "i32"}
    g_tr8 = mla_triton_fp8_variants.extract_graph(
        sig8, {"H": 128, "D": 128, "M": 64, "T_BLK": 64, "MODE": "base", "USE_MASK": False}
    )

    for label, g in (("TileLang FP8 MLA", g_tl8), ("Triton FP8 MLA", g_tr8)):
        cs, fwd, bwd = infer_conflicts(g, H100_SPEC)
        assert len(cs) == 5
        per_c = {c.id: solve_conflict(g, c, fwd, bwd, H100_SPEC) for c in cs}
        comps = find_footprint_components(g, cs, per_c)
        # C0 (load_KV/C fork) and C3 (FP8 cast->PV.lhs) MUST couple in the same connected component!
        assert any(0 in comp and 3 in comp for comp in comps), f"{label} failed to couple C0 & C3: {comps}"

        _, plans = solve_graph_layouts(g, H100_SPEC)
        assert len(plans) >= 4
        for p in plans:
            ok, errs = verify_plan(g, p, H100_SPEC)
            assert ok, f"{label} plan {p.tag} failed verify_plan: {errs}"
            # H100 silicon constraint: FP8 WGMMA MUST NEVER use mn_major!
            for eid, c in p.contracts.items():
                if g.edges[eid].elem_bits == 8:
                    assert "mn_major" not in c.call_action, f"{label} illegal FP8 mn_major on E{eid}"
            # Rule A HBM constraint: at most 1 repack per tensor!
            t_names = [rp["tensor_name"] for rp in p.repacks]
            assert len(t_names) == len(set(t_names)), f"{label} duplicate repacks: {p.repacks}"

        # Automatic PairedK discovery: at least one Pareto plan has `paired_contraction_k` with 0 in-loop SHFL!
        paired_plans = [
            p for p in plans
            if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites)
            and resource_key(p)[2] == 0  # 0 in-loop shfl_words!
        ]
        assert len(paired_plans) >= 1, f"{label} missing 0-SHFL paired_contraction_k plan!"

        # Also verify both `in_place` (0 extra SMEM) and `new_buf` (+8192B SMEM, early_release=True) appear in per_c[0]!
        c0_actions = {c.call_action for cp in per_c[0] for c in cp.contracts.values()}
        assert "mech3_smem_in_place" in c0_actions
        assert "mech3_smem_new_buf" in c0_actions


# ---------------------------------------------------------------------------
# 3. Real TileLang Gated GEMM: Y = (X * G^T) @ W
# ---------------------------------------------------------------------------

def test_solve_real_tilelang_gated_gemm_pareto_frontier():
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
    cs, fwd, bwd = infer_conflicts(g, H100_SPEC)
    per_c = {c.id: solve_conflict(g, c, fwd, bwd, H100_SPEC) for c in cs}
    comps = find_footprint_components(g, cs, per_c)
    # {C0(X), C1(G)} couple at mul; C2(W) and C3(Y) stay independent!
    assert comps == [[0, 1], [2], [3]]

    _, plans = solve_graph_layouts(g, H100_SPEC)
    assert len(plans) >= 6
    for p in plans:
        ok, errs = verify_plan(g, p, H100_SPEC)
        assert ok, f"Gated GEMM plan failed verify_plan: {errs}"

    # Verify the full Pareto trade-off spectrum is present:
    # 1) 0-SMEM in-loop Law 2 plan (`LDG+SHFL` on both X and G)
    assert any(resource_key(p)[0] == 0 and resource_key(p)[2] > 0 for p in plans)
    # 2) Hybrid/Full-SMEM plan using `mech2_g2s_ldsm_trans` on G (`HBM -> SMEM(Swizzle) -> LDSM.T -> Reg`)!
    assert any(
        any(c.call_action == "mech2_g2s_ldsm_trans" for c in p.contracts.values())
        for p in plans
    )
    # 3) Zero in-loop SHFL plan (both X and G via `G2S + LDSM(.T)`)!
    assert any(resource_key(p)[2] == 0 for p in plans)
    # 4) Static weight W has BOTH `mech2_g2s_wgmma_mn_major` AND `PrepackHBM` options
    assert any(any(c.call_action == "mech2_g2s_wgmma_mn_major" for c in p.contracts.values()) for p in plans)
    assert any(any(rp["tensor_name"] == "W" for rp in p.repacks) for p in plans)


# ---------------------------------------------------------------------------
# 4. Hopper WGMMA Bilinear Duality on pure SCOPE conflict
# ---------------------------------------------------------------------------

def test_wgmma_bilinear_duality_resolves_pure_scope_rhs_conflict():
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    nodes = {
        0: Node(0, "load", "load_A", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "elem", "elem_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        3: Node(3, "wgmma", "wgmma_C", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
        4: Node(4, "cast", "cast_C", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        5: Node(5, "store", "store_Y", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
    }
    edges = {
        0: Edge(0, 0, 3, "lhs", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16),
        2: Edge(2, 2, 3, "rhs", (64, 64), "float16", 16, view_matrix=V_t, view_perm=(1, 0)),
        3: Edge(3, 3, 4, "in", (64, 64), "float32", 32),
        4: Edge(4, 4, 5, "in", (64, 64), "float16", 16),
    }
    g = Graph("wgmma_dual", "synthetic", nodes, edges, loops={})
    cs, fwd, bwd = infer_conflicts(g, H100_SPEC)
    scope_c = [c for c in cs if c.edge_id == 2][0]
    assert scope_c.has_scope_conflict is True and scope_c.has_geom_conflict is False

    cands = solve_conflict(g, scope_c, fwd, bwd, H100_SPEC)
    # Must discover BOTH Mech 0 WGMMA bilinear dual AND Mech 3 explicit SMEM bridge fallback!
    assert any(any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites) for p in cands)
    assert any(any(c.call_action == "mech3_smem_new_buf" for c in p.contracts.values()) for p in cands)


# ---------------------------------------------------------------------------
# 5. Axis-Equivariance Mech 0 & Guards (Reduce, Broadcast, Coupled (m, k^m), Non-pow2, fwd_fwd)
# ---------------------------------------------------------------------------

def test_axis_equivariance_reduce_broadcast_and_guards():
    # 1) Reduce K-axis pure permutation -> Mech 0 zero-cost absorption (vs coupled (m, k^m) rejected!)
    nodes = {
        0: Node(0, "load", "load_X", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "reduce", "red_sum", None, "prologue", (64,), "float16", 16, contraction_axes=(1,), free_axes=(0,)),
    }
    edges = {0: Edge(0, 0, 1, "in", (64, 64), "float16", 16)}
    g = Graph("red_k", "synthetic", nodes, edges, loops={})
    dims = (1, 4, 5, 2)
    L_d = Layout(M=eye_f2(12), b=0, dims=dims)
    # Swap K-axis bits 0 and 1 (pure K-axis block-diagonal, both in F1 -> preserves warp locality!)
    P_k = from_cols_f2([1 << 1, 1 << 0] + [1 << b for b in range(2, 12)], 12)
    L_s_k = Layout(M=P_k, b=0, dims=dims)
    m0, _ = apply_axis_equivariance(g, nodes[1], edges[0], "down", L_s_k, L_d, {0: L_s_k}, {0: L_d}, H100_SPEC)
    assert len(m0) == 1 and m0[0].reason == "reduce_contraction_absorb"

    # Coupled (m, k ^ m): bit 0 (K) ^= bit 6 (M) -> MUST BE REJECTED!
    rows_coupled = [1 << r for r in range(12)]
    rows_coupled[0] |= 1 << 6
    L_s_coupled = Layout(M=F2Matrix(rows=tuple(rows_coupled), n_cols=12), b=0, dims=dims)
    m0_bad, or_bad = apply_axis_equivariance(g, nodes[1], edges[0], "down", L_s_coupled, L_d, {0: L_s_coupled}, {0: L_d}, H100_SPEC)
    assert m0_bad == [] and or_bad == []

    # allow_reduce_reorder=False -> MUST BE REJECTED!
    nodes_noreorder = dict(nodes)
    nodes_noreorder[1] = replace(nodes[1], allow_reduce_reorder=False)
    g_nr = Graph("red_nr", "synthetic", nodes_noreorder, edges, loops={})
    m0_nr, _ = apply_axis_equivariance(g_nr, nodes_noreorder[1], edges[0], "down", L_s_k, L_d, {0: L_s_k}, {0: L_d}, H100_SPEC)
    assert m0_nr == []

    # 2) Broadcast dropped-axis Mech 0 zero-cost absorption
    nodes_bc = {
        0: Node(0, "load", "load_v", None, "prologue", (64,), "float16", 16, free_axes=(0,)),
        1: Node(1, "broadcast", "bcast_v", None, "prologue", (64, 64), "float16", 16, free_axes=(0,)),
        2: Node(2, "elem", "e_v", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
    }
    edges_bc = {
        0: Edge(0, 0, 1, "in", (64,), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16),
    }
    g_bc = Graph("bc_drop", "synthetic", nodes_bc, edges_bc, loops={})
    # Permute ONLY dropped axis 1 (bits 0..5) upward into broadcast -> Mech 0 absorb!
    m0_bc, _ = apply_axis_equivariance(g_bc, nodes_bc[1], edges_bc[1], "up", L_d, L_s_k, {1: L_d}, {1: L_s_k}, H100_SPEC)
    assert len(m0_bc) == 1 and m0_bc[0].reason == "broadcast_dropped_axis_absorb"

    # 3) Non-pow2 stride (`can_fold_to_f2() == False`): Load MUST fall back to G2R (never TMA/shared!)
    hb_bad = HbmBoundary(
        tensor_name="X_np2", dtype="float16", elem_bits=16, base_bytes=0,
        bit_strides=build_hbm_bit_strides((64, 64), (90, 1), 16),
        valid_shape=(64, 64), mutability="dynamic",
    )
    assert hb_bad.can_fold_to_f2() is False
    nodes_np = {
        0: Node(0, "load", "load_X", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1), hbm_boundary=hb_bad),
        1: Node(1, "wgmma", "mm", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
    }
    edges_np = {0: Edge(0, 0, 1, "lhs", (64, 64), "float16", 16)}
    g_np = Graph("non_pow2_stride", "synthetic", nodes_np, edges_np, loops={})
    _, plans_np = solve_graph_layouts(g_np, H100_SPEC)
    assert len(plans_np) >= 1
    for p in plans_np:
        assert p.contracts[0].scope == "reg"
        assert verify_plan(g_np, p, H100_SPEC)[0]

    # 4) fwd_fwd join conflict solved cleanly into verified plans
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    nodes_j = {
        0: Node(0, "load", "load_A", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        1: Node(1, "load", "load_B", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        2: Node(2, "elem", "mul_AB", None, "prologue", (64, 64), "float16", 16, free_axes=(0, 1)),
        3: Node(3, "reduce", "red_sum", None, "prologue", (64,), "float16", 16, contraction_axes=(1,), free_axes=(0,)),
    }
    edges_j = {
        0: Edge(0, 0, 2, "in", (64, 64), "float16", 16),
        1: Edge(1, 1, 2, "in", (64, 64), "float16", 16, view_matrix=V_t, view_perm=(1, 0)),
        2: Edge(2, 2, 3, "in", (64, 64), "float16", 16),
    }
    g_j = Graph("fwd_fwd_solve", "synthetic", nodes_j, edges_j, loops={})
    cs_j, plans_j = solve_graph_layouts(g_j, H100_SPEC)
    assert len(cs_j) == 1 and cs_j[0].kind == "fwd_fwd"
    assert len(plans_j) >= 1
    for p in plans_j:
        assert verify_plan(g_j, p, H100_SPEC)[0]


# ---------------------------------------------------------------------------
# 6. Loop-Aware 9D Pareto & Negative Verification Tests
# ---------------------------------------------------------------------------

def test_loop_aware_pareto_and_verify_plan_catches_all_violations():
    # 1) Loop-aware 9D Pareto: "in-loop 2 SHFL" MUST NOT dominate "out-of-loop 8 SHFL"!
    p_inloop = CandidatePlan(
        tag="in_loop_2",
        contracts={0: CarrierContract(edge_id=0, scope="reg", loop_id=0, loop_depth=1, shfl_words=2)},
    )
    p_outloop = CandidatePlan(
        tag="out_loop_8",
        contracts={0: CarrierContract(edge_id=0, scope="reg", loop_id=None, loop_depth=0, shfl_words=8)},
    )
    kept = pareto_prune_by_capability([p_inloop, p_outloop])
    assert {p.tag for p in kept} == {"in_loop_2", "out_loop_8"}

    # 2) verify_plan() negative tests: forge illegal plans and confirm ALL are caught!
    hb_dyn = HbmBoundary("B", "float8_e4m3fn", 8, 0, build_hbm_bit_strides((64, 64), (64, 1), 8), (64, 64), "dynamic")
    nodes = {
        0: Node(0, "load", "load_B", None, "prologue", (64, 64), "float8_e4m3fn", 8, free_axes=(0, 1), hbm_boundary=hb_dyn),
        1: Node(1, "wgmma", "mm", None, "prologue", (64, 64), "float32", 32, contraction_axes=(2,), free_axes=(0, 1)),
        2: Node(2, "store", "store_Y", None, "epilogue", (64, 64), "float32", 32, free_axes=(0, 1)),
    }
    edges = {
        0: Edge(0, 0, 1, "rhs", (64, 64), "float8_e4m3fn", 8),
        1: Edge(1, 1, 2, "in", (64, 64), "float32", 32),
    }
    g = Graph("neg_verify", "synthetic", nodes, edges, loops={})

    # Violation A: scope='reg' on Hopper wgmma.rhs without bilinear dual
    bad_scope = LayoutPlan(
        tag="bad_scope",
        contracts={
            0: CarrierContract(edge_id=0, scope="reg", call_action="default_reg"),
            1: CarrierContract(edge_id=1, scope="reg", call_action="default_reg"),
        },
    )
    ok, errs = verify_plan(g, bad_scope, H100_SPEC)
    assert not ok and any("scope='reg' illegal" in e for e in errs)

    # Violation B: FP8 WGMMA MN-major
    bad_fp8_mn = LayoutPlan(
        tag="bad_fp8_mn",
        contracts={
            0: CarrierContract(edge_id=0, scope="shared", call_action="mech2_g2s_wgmma_mn_major"),
            1: CarrierContract(edge_id=1, scope="reg", call_action="default_reg"),
        },
    )
    ok, errs = verify_plan(g, bad_fp8_mn, H100_SPEC)
    assert not ok and any("MN-major illegal" in e for e in errs)

    # Violation C: PrepackHBM on dynamic tensor
    bad_prepack = LayoutPlan(
        tag="bad_prepack",
        contracts={
            0: CarrierContract(edge_id=0, scope="shared", call_action="mech2_prepack_hbm", prep_action="prepack_B"),
            1: CarrierContract(edge_id=1, scope="reg", call_action="default_reg"),
        },
        repacks=({"tensor_name": "B", "load_node": 0, "P_rows": eye_f2(12).rows, "c_off": 0},),
    )
    ok, errs = verify_plan(g, bad_prepack, H100_SPEC)
    assert not ok and any("PrepackHBM illegal" in e for e in errs)

    # Violation D: un-closed Store permutation in node_pis
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    bad_store = LayoutPlan(
        tag="bad_store",
        contracts={
            0: CarrierContract(edge_id=0, scope="shared", call_action="default_shared"),
            1: CarrierContract(edge_id=1, scope="reg", call_action="default_reg"),
        },
        node_pis={2: (V_t, 0)},
    )
    ok, errs = verify_plan(g, bad_store, H100_SPEC)
    assert not ok and any("public output left permuted" in e for e in errs)

    # Violation E: mech3_smem_in_place with bar_ops < 2
    bad_inplace = LayoutPlan(
        tag="bad_inplace",
        contracts={
            0: CarrierContract(edge_id=0, scope="shared", call_action="mech3_smem_in_place", bar_ops=1),
            1: CarrierContract(edge_id=1, scope="reg", call_action="default_reg"),
        },
    )
    ok, errs = verify_plan(g, bad_inplace, H100_SPEC)
    assert not ok and any("in_place SMEM overwrite requires bar_ops >= 2" in e for e in errs)


# ---------------------------------------------------------------------------
# 7. Automatic Derivation of Marlin W8A16 Dataflow & Fused Two-GEMM Transpose!
# ---------------------------------------------------------------------------

def test_auto_derive_marlin_w8a16_dequant_gemm_tilelang_and_triton():
    """Verify LayPipe AUTOMATICALLY derives the Marlin dataflow from naive W8A16 Dequant-GEMM:
    1) Detects SCOPE conflict elem_dequant{"reg"} -> wgmma.rhs{"shared"};
    2) Triggers WGMMA bilinear dual (X @ W)^T = W^T @ X^T -> W stays in REG (0 in-loop W_shared bridge!);
    3) Hoists C^T out of K-loop to epilogue Store(Y);
    4) Propagates WGMMA-RS layout upstream through dequant+cast to static_weight W_q (+ linked_meta scale)
       -> automatically emits Marlin offline PrepackHBM(W_q)!
    """
    import triton
    import triton.language as tl

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W_q", "Scale"), arch=H100_SPEC)
    def marlin_tl(M=256, N=256, K=256, BM=64, BN=64, BK=64):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "float16"),
            W_q: T.Tensor((K, N), "float8_e4m3fn"),
            Scale: T.Tensor((N,), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
                X_s = T.alloc_shared((BM, BK), "float16")
                Wq_f = T.alloc_fragment((BK, BN), "float8_e4m3fn")
                W_f = T.alloc_fragment((BK, BN), "float16")
                W_s = T.alloc_shared((BK, BN), "float16")
                S_f = T.alloc_fragment((BN,), "float16")
                C_f = T.alloc_fragment((BM, BN), "float32")
                C_s = T.alloc_shared((BM, BN), "float16")
                T.copy(Scale[bx * BN], S_f)
                T.clear(C_f)
                for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                    T.copy(X[by * BM, k * BK], X_s)
                    T.copy(W_q[k * BK, bx * BN], Wq_f)
                    T.copy(Wq_f, W_f)
                    for i, j in T.Parallel(BK, BN):
                        W_f[i, j] = W_f[i, j] * S_f[j]
                    T.copy(W_f, W_s)
                    T.gemm(X_s, W_s, C_f)
                T.copy(C_f, C_s)
                T.copy(C_s, Y[by * BM, bx * BN])
        return main

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W_q", "Scale"), arch=H100_SPEC)
    @triton.jit
    def marlin_triton(
        X, W_q, Scale, Y, M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pm = tl.program_id(0) * BM + tl.arange(0, BM)
        pn = tl.program_id(1) * BN + tl.arange(0, BN)
        s = tl.load(Scale + pn)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in tl.range(0, K, BK):
            pk = k + tl.arange(0, BK)
            x = tl.load(X + pm[:, None] * K + pk[None, :])
            wq = tl.load(W_q + pk[:, None] * N + pn[None, :])
            w = wq.to(tl.float16) * s[None, :]
            acc = tl.dot(x, w, acc)
        tl.store(Y + pm[:, None] * N + pn[None, :], acc.to(tl.float16))

    g_tl = marlin_tl.extract_graph()
    g_tr = marlin_triton.extract_graph(
        {"X": "*fp16", "W_q": "*fp8e4nv", "Scale": "*fp16", "Y": "*fp16", "M": "i32", "N": "i32", "K": "i32"},
        {"BM": 64, "BN": 64, "BK": 64},
    )

    for label, g in (("TileLang Marlin W8A16", g_tl), ("Triton Marlin W8A16", g_tr)):
        cs, plans = solve_graph_layouts(g, H100_SPEC)
        print(f"\n[{label}] conflicts={len(cs)}, plans={len(plans)}")
        for c in cs:
            print("  ", c.summary(g))
        for i, p in enumerate(plans[:6]):
            print(f"   P{i}: rk={resource_key(p)} rw={[r['kind'] for r in p.rewrites]} rp={[r['tensor_name'] for r in p.repacks]} | {p.tag[:85]}")
        # Must detect the SCOPE conflict on elem_dequant -> wgmma.rhs
        assert any(c.has_scope_conflict for c in cs), f"{label} missed SCOPE conflict on wgmma.rhs!"
        # Must automatically discover WGMMA bilinear dual + Marlin PrepackHBM(W_q) with 0 in-loop extra SMEM!
        marlin_plans = [
            p for p in plans
            if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
            and any(rp["tensor_name"] == "W_q" for rp in p.repacks)
            and resource_key(p)[0] == 0  # 0 in-loop extra SMEM!
            and resource_key(p)[2] == 0  # 0 in-loop SHFL!
        ]
        assert len(marlin_plans) >= 1, f"{label} failed to auto-derive 0-SMEM 0-SHFL Marlin plan!"


def test_auto_derive_fused_two_gemm_transpose_tilelang_and_triton():
    """Verify LayPipe propagates (1, 0) transpose UP across GEMM1 in `Y = relu(A @ B)^T @ D`
    via `gemm_transpose_dual` ((A@B)^T = B^T @ A^T), eliminating the inter-GEMM SMEM transpose bridge!
    """
    import triton
    import triton.language as tl

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, arch=H100_SPEC)
    @triton.jit
    def two_gemm_t_triton(
        A, B, D, Y,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        rk = tl.arange(0, BK)
        a = tl.load(A + rm[:, None] * BK + rk[None, :])
        b = tl.load(B + rk[:, None] * BN + rn[None, :])
        d = tl.load(D + rm[:, None] * BN + rn[None, :])
        c1 = tl.dot(a, b)
        s = tl.maximum(c1, 0.0).to(tl.float16)
        y = tl.dot(tl.trans(s), d)
        tl.store(Y + rn[:, None] * BN + rn[None, :], y.to(tl.float16))

    g = two_gemm_t_triton.extract_graph(
        {"A": "*fp16", "B": "*fp16", "D": "*fp16", "Y": "*fp16"},
        {"BM": 64, "BN": 64, "BK": 64},
    )
    cs, plans = solve_graph_layouts(g, H100_SPEC)
    print(f"\n[Triton Two-GEMM Transpose] conflicts={len(cs)}, plans={len(plans)}")
    for c in cs:
        print("  ", c.summary(g))
    for i, p in enumerate(plans[:6]):
        print(f"   P{i}: rk={resource_key(p)} rw={[r['kind'] for r in p.rewrites]} | {p.tag[:85]}")
    assert any(
        any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)
        for p in plans
    ), "Failed to auto-derive gemm_transpose_dual eliminating inter-GEMM SMEM transpose!"


def test_audit_regressions_dual_lhs_scope_transposed_store_and_core_isolation():
    """Regression suite for bugs caught in code review:
    1. Dual-rewritten WGMMA swaps `lhs -> rhs`: original `lhs` (`X_s`) MUST stay `shared` (never `reg`)
       both in `materialize_unconflicted_edges` and in `verify_plan`!
    2. Transposed HBM Store (`bit_strides` axis 0 contiguous) uses axis 0 as contiguous anchor axis!
    3. `laypipe/core/` has ZERO imports of `tilelang` or `triton` (single shared DSL-agnostic core)!
    """
    import ast
    import pathlib
    from laypipe import get_hardware_port_layout, make_128b_coalesced_layout

    # 1. Dual-rewritten WGMMA `lhs -> rhs` scope enforcement on Marlin
    M, N, K = 128, 256, 256

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("W_q", "Scale"), arch=H100_SPEC)
    def marlin_chk(BM=64, BN=64, BK=64):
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

    g_m = marlin_chk.extract_graph()
    _, m_plans = solve_graph_layouts(g_m, H100_SPEC)
    dual_plans = [p for p in m_plans if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)]
    assert dual_plans
    x_edge_id = [e.id for e in g_m.edges.values() if e.buffer_name == "X_s"][0]
    for dp in dual_plans:
        assert dp.contracts[x_edge_id].scope == "shared", f"Illegal X_s=reg on dual plan: {dp.tag}"
    # Mutating X_s to `reg` on a dual plan MUST be rejected by `verify_plan`!
    bad_contracts = dict(dual_plans[0].contracts)
    bad_contracts[x_edge_id] = replace(bad_contracts[x_edge_id], scope="reg", call_action="default_reg")
    bad_plan = replace(dual_plans[0], contracts=bad_contracts)
    ok, errs = verify_plan(g_m, bad_plan, H100_SPEC)
    assert not ok and any(f"E{x_edge_id}" in e for e in errs)

    # 2. Transposed HBM Store contiguous axis derived from `bit_strides`
    col_major_hb = HbmBoundary(
        tensor_name="Y_col", dtype="float16", elem_bits=16, base_bytes=0,
        bit_strides=build_hbm_bit_strides((64, 64), (1, 64), 16),
        valid_shape=(64, 64), mutability="output_abi",
    )
    st_node = Node(id=0, kind="store", name="store_Y_col", shape=(64, 64), dtype="float16", elem_bits=16, hbm_boundary=col_major_hb)
    got_lay = get_hardware_port_layout(st_node, "in", (64, 64), 16, H100_SPEC, n_warp=2)
    exp_lay = make_128b_coalesced_layout((64, 64), 16, n_warp=2, contiguous_axis=0)
    assert got_lay == exp_lay

    # 3. Architectural invariant: `laypipe/core/` has ZERO imports of `tilelang`, `triton`, or `tvm`!
    core_dir = pathlib.Path(laypipe.__file__).parent / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [al.name for al in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for nm in names:
                top = nm.split(".")[0]
                assert top not in ("tilelang", "triton", "tvm"), f"Core leak in {py_file.name}: imports {nm}"
                assert not nm.startswith(("laypipe.frontends", "laypipe.backends")), (
                    f"Core leak in {py_file.name}: imports {nm}"
                )


def test_ws_ready_balanced_cap_and_rectangular_gemm_transpose_dual():
    """Verify:
    1) Capability-balanced Pareto capping never lets 0-SMEM G2R plans starve full-G2S/TMA WS-ready plans;
    2) `gemm_transpose_dual` triggers cleanly on rectangular M != N (128x64) Two-GEMM tiles.
    """
    @laypipe.optimize(tile_space={"BM": [128], "BN": [128], "BK": [64]}, static_weights=("G_t",), arch=H100_SPEC)
    def gated_128(M=256, N=256, K=256, BM=128, BN=128, BK=64):
        @T.prim_func
        def main(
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
        return main

    g_gated = gated_128.extract_graph()
    _, plans_g = solve_graph_layouts(g_gated, H100_SPEC)
    ws_ready_rs = [
        p for p in plans_g
        if any(e.buffer_name == "A_s" and p.contracts[e.id].scope == "reg" for e in g_gated.edges.values())
        and all(
            p.contracts[e.id].scope == "shared"
            for e in g_gated.edges.values()
            if g_gated.nodes[e.src_op].kind == "load" and p.contracts[e.id].loop_depth > 0
        )
    ]
    assert len(ws_ready_rs) >= 2, "WS-ready full-G2S RS plans were starved by 0-SMEM G2R truncation!"

    @laypipe.optimize(arch=H100_SPEC)
    def two_gemm_rect(BATCH=4, STEPS=4, M=128, N=64, K=64):
        @T.prim_func
        def main(
            A_t: T.Tensor((BATCH, STEPS, M, K), "float16"),
            B_t: T.Tensor((BATCH, STEPS, K, N), "float16"),
            D_t: T.Tensor((BATCH, STEPS, M, N), "float16"),
            Y_t: T.Tensor((BATCH, N, N), "float16"),
        ):
            with T.Kernel(BATCH, threads=128) as bx:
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

    g_rect = two_gemm_rect.extract_graph()
    _, plans_rect = solve_graph_layouts(g_rect, H100_SPEC)
    assert any(
        any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)
        for p in plans_rect
    ), "Rectangular M=128, N=64 Two-GEMM failed to derive gemm_transpose_dual!"


def test_blind_spot_fixes_pareto_regs_vreg_quotient_and_unconflicted_fork_up():
    """Verify Blind Spot 4, Blind Spot 1, and Blind Spot 3.2 fixes:
    1) Blind Spot 4: 10D `pareto_resource_key` keeps lower-live-reg plans alive, `capability_group`
       separates `is_m_independent_bridge`, and `layout_family_tag` separates `pt_br` & `ss_lhs`.
    2) Blind Spot 1: `solve_left_pi_mod_reg` recovers block-diagonal `P_blk` modulo zero-cost `GL(V_reg)`
       even when `V_reg` column order makes strict `solve_left_pi` mix M and K axes!
    3) Blind Spot 3.2: Coordinated upward propagation crosses an unconflicted multi-consumer fork
       (`dequant` -> {branch1, branch2}), pushing `PrepackHBM` upstream while verifying sibling absorption!
    """
    from laypipe.core.axis_rules import apply_axis_equivariance, axis_bit_slices, is_block_diagonal_on_axes
    from laypipe.core.compose import pareto_prune_by_capability
    from laypipe.core.f2_core import (
        apply_left_pi,
        classify_right_T,
        from_cols_f2,
        solve_left_pi,
        solve_left_pi_mod_reg,
        solve_right_T,
    )
    from laypipe.core.ir import (
        CarrierContract,
        Edge,
        Graph,
        HbmBoundary,
        Layout,
        LayoutPlan,
        LoopInfo,
        Node,
        build_hbm_bit_strides,
        capability_group,
    )
    from laypipe.core.tuner import layout_family_tag

    # --- 1. Blind Spot 4: register-pressure Pareto preservation + is_m_independent_bridge + ss_lhs ---
    lay_hi_reg = Layout(M=from_cols_f2([1 << i for i in range(12)], 12), b=0, dims=(1, 4, 5, 2))  # 16 regs
    lay_lo_reg = Layout(M=from_cols_f2([1 << i for i in range(11)], 11), b=0, dims=(2, 2, 5, 2))  # 4 regs
    c_hi = CarrierContract(0, "reg", 0, 1, "in_loop", tile_bytes=8192, shfl_words=0, call_action="mech0_direct")
    c_lo = CarrierContract(0, "reg", 0, 1, "in_loop", tile_bytes=8192, shfl_words=4, call_action="mech1_shfl_1r")
    p_hi = LayoutPlan("hi_reg_0shfl", contracts={0: c_hi}, mutated_layouts={0: lay_hi_reg})
    p_lo = LayoutPlan("lo_reg_1shfl", contracts={0: c_lo}, mutated_layouts={0: lay_lo_reg})
    pruned = pareto_prune_by_capability([p_hi, p_lo])
    assert {p.tag for p in pruned} == {"hi_reg_0shfl", "lo_reg_1shfl"}, (
        f"Lower-register plan was wrongly dominated by higher-register plan: {[p.tag for p in pruned]}"
    )

    c_br_m = CarrierContract(0, "shared", 0, 1, "in_loop", tile_bytes=8192, extra_smem_bytes=8192, bar_ops=1,
                             can_async_copy=True, is_m_independent_bridge=True, call_action="mech3_smem_transpose_new_buf")
    c_br_no = CarrierContract(0, "shared", 0, 1, "in_loop", tile_bytes=8192, extra_smem_bytes=8192, bar_ops=1,
                              can_async_copy=True, is_m_independent_bridge=False, call_action="mech3_smem_new_buf")
    p_pt = LayoutPlan("pt_bridge", contracts={0: c_br_m})
    p_no = LayoutPlan("reg_bridge", contracts={0: c_br_no})
    assert capability_group(p_pt) != capability_group(p_no)
    assert layout_family_tag(p_pt) == "base+pt_br"
    assert layout_family_tag(p_no) == "base+smem_br"
    c_ss = CarrierContract(1, "shared", 0, 1, "in_loop", tile_bytes=4096, extra_smem_bytes=4096, bar_ops=1,
                           call_action="dual_r2s_wgmma_ss")
    assert layout_family_tag(LayoutPlan("pt_and_ss", contracts={0: c_br_m, 1: c_ss})) == "base+pt_br+ss_lhs"

    # --- 2. Blind Spot 1: V_reg quotient recovers block-diagonal P_blk when strict solve_left_pi mixes M & K ---
    # 64x64 tile (12 bits: K=bits 0..5, M=bits 6..11), dims=(1 slot, 4 reg, 5 lane, 2 warp)
    # Build L_d with V_reg = [k3, k4, m3, k5], and L_s with K-axis bit swap (k3 <-> k4) PLUS swapped V_reg order [m3, k4, k3, k5]!
    # Strict solve_left_pi sees m3 <-> k3 (mixing M and K axes -> non-block-diagonal!),
    # while solve_left_pi_mod_reg mods out GL(V_reg) and recovers exact block-diagonal diag(I_M, P_K)!
    slot_cols = [1 << 0]  # k0
    lane_cols = [1 << 1, 1 << 2, 1 << 6, 1 << 7, 1 << 8]  # k1, k2, m0, m1, m2
    warp_cols = [1 << 10, 1 << 11]  # m4, m5
    reg_d = [1 << 3, 1 << 4, 1 << 9, 1 << 5]     # [k3, k4, m3, k5]
    reg_s = [1 << 9, 1 << 5, 1 << 3, 1 << 4]     # [m3, k5, k3, k4] (swapped V_reg order + pure K perm!)
    # Also apply a pure K-axis permutation on lane bit k1 <-> k2 so P_K is non-trivial!
    lane_s = [1 << 2, 1 << 1, 1 << 6, 1 << 7, 1 << 8]
    L_d = Layout(M=from_cols_f2(slot_cols + reg_d + lane_cols + warp_cols, 12), b=0, dims=(1, 4, 5, 2))
    L_s = Layout(M=from_cols_f2(slot_cols + reg_s + lane_s + warp_cols, 12), b=0, dims=(1, 4, 5, 2))
    slices = axis_bit_slices((64, 64))

    strict_pi = solve_left_pi(L_s, L_d)
    assert strict_pi is not None and not is_block_diagonal_on_axes(strict_pi[0], (64, 64)), (
        "Setup check: strict solve_left_pi should mix M and K due to V_reg column permutation"
    )
    quot_pi = solve_left_pi_mod_reg(L_s, L_d, axis_slices=slices)
    assert quot_pi is not None and is_block_diagonal_on_axes(quot_pi[0], (64, 64)), (
        "solve_left_pi_mod_reg failed to recover block-diagonal P_blk modulo GL(V_reg)!"
    )
    L_moved = apply_left_pi(L_d, quot_pi[0], quot_pi[1])
    rt = solve_right_T(L_moved, L_s)
    assert rt is not None and classify_right_T(rt[0], rt[1], L_d.dims) in ("identity", "zero_reg_rename")

    # Verify Reduce Mech-0 absorption fires via solve_left_pi_mod_reg where strict solve_left_pi failed!
    g_red = Graph(
        "quot_red", "test",
        nodes={
            0: Node(0, "elem", "src", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            1: Node(1, "reduce", "rmax", loop_id=0, phase="in_loop", shape=(64,), dtype="float16", elem_bits=16,
                    contraction_axes=(1,), free_axes=(0,)),
        },
        edges={0: Edge(0, 0, 1, "in", shape=(64, 64), dtype="float16", elem_bits=16)},
        loops={0: LoopInfo(0, 1, 16, True)},
    )
    m0_hits, _ = apply_axis_equivariance(g_red, g_red.nodes[1], g_red.edges[0], "down", L_s, L_d, {0: L_s}, {0: L_d}, H100_SPEC)
    assert len(m0_hits) == 1 and m0_hits[0].reason == "reduce_contraction_absorb"

    # --- 3. Blind Spot 3.2: Coordinated upward propagation across an unconflicted multi-consumer fork ---
    # Graph: Load(Wq, static_weight, 64x64 fp16) -> elem_fork (2 consumers!):
    #   - Branch 1: elem_fork -> store_trans (wants transposed/permuted K-axis via view or custom anchor)
    #   - Branch 2: elem_fork -> reduce(axis=1) (absorbs K-axis permutation at 0 cost via Mech 0!)
    # Neither branch triggers a bwd_bwd fork at elem_fork (reduce has no bwd anchor!), so Branch 1's
    # downstream conflict walks UP into the multi-consumer elem_fork -> must coordinate PrepackHBM(Wq) + Mech0(reduce)!
    hb_w = HbmBoundary(
        "Wq", "float16", 16, 0,
        build_hbm_bit_strides((64, 64), (64, 1), 16), (64, 64), "static_weight",
    )
    g_fork = Graph(
        "unconflicted_fork_up", "test",
        nodes={
            0: Node(0, "load", "load_Wq", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16, hbm_boundary=hb_w),
            1: Node(1, "elem", "deq_fork", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            2: Node(2, "wgmma", "gemm_b1", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float32", elem_bits=32),
            3: Node(3, "load", "load_B", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            4: Node(4, "reduce", "red_b2", loop_id=0, phase="in_loop", shape=(64,), dtype="float16", elem_bits=16,
                    contraction_axes=(1,), free_axes=(0,)),
            5: Node(5, "store", "store_out", loop_id=None, phase="epilogue", shape=(64, 64), dtype="float32", elem_bits=32),
        },
        edges={
            0: Edge(0, 0, 1, "in", shape=(64, 64), dtype="float16", elem_bits=16),
            1: Edge(1, 1, 2, "lhs", shape=(64, 64), dtype="float16", elem_bits=16),
            2: Edge(2, 3, 2, "rhs", shape=(64, 64), dtype="float16", elem_bits=16),
            3: Edge(3, 1, 4, "in", shape=(64, 64), dtype="float16", elem_bits=16),
            4: Edge(4, 2, 5, "in", shape=(64, 64), dtype="float32", elem_bits=32),
        },
        loops={0: LoopInfo(0, 1, 16, True)},
        attrs={"num_warps": 4},
    )
    confs_f, plans_f = solve_graph_layouts(g_fork, H100_SPEC)
    assert all(c.kind != "bwd_bwd" for c in confs_f), "Setup check: deq_fork must be an unconflicted fork"
    # Verify a coordinated PrepackHBM plan crossed the unconflicted deq_fork cleanly and verified!
    prep_fork_plans = [
        p for p in plans_f
        if any(c.prep_action == "prepack_Wq" for c in p.contracts.values())
    ]
    assert prep_fork_plans, (
        f"Expected coordinated upward propagation across unconflicted fork to discover PrepackHBM(Wq), got {[p.tag for p in plans_f]}"
    )
    for pf_plan in prep_fork_plans:
        ok_v, errs_v = verify_plan(g_fork, pf_plan, H100_SPEC)
        assert ok_v, f"Coordinated fork plan failed verify_plan: {errs_v}"
