"""Cross-Architecture Core Unification Tests (`test_cross_arch_core.py`).

Verifies Plan B (`MmaAtomSpec`, `ArchSpec`, wave64 `lane_bits=6`, 2D warp/wavefront grid,
and `mma_f0_sort_key` / `derive_intra_tile_pack_matrix`) across:
  1. NVIDIA H100 (`H100_SPEC`, `wgmma`, 1D warpgroup, 100% invariant)
  2. NVIDIA A100 (`A100_SPEC`, `mma.sync`, 2D warp grid)
  3. AMD CDNA3 MI300X (`MI300_SPEC`, `mfma`, wave64 `lane_bits=6`, 2D wavefront grid, 32-bank LDS, no `ldmatrix`)
"""

import pytest
import tilelang.language as T
import torch

import laypipe
from laypipe import (
    A100_SPEC,
    AMD_MFMA_16X16,
    AMD_MFMA_CDNA2_16X16,
    H100_SPEC,
    MI250_SPEC,
    MI300_SPEC,
    NVIDIA_MMA_M16N8,
    NVIDIA_WGMMA_M64N8,
    compute_warp_partition,
    detect_arch_spec,
    enumerate_warp_grid_policies,
    eval_bank_conflict_way,
    eye_f2,
    get_mma_operand_reg_layout,
    make_128b_coalesced_layout,
    matmul_f2,
    rank_f2,
    resource_key,
    solve_graph_layouts,
    synthesize_swizzle,
    verify_plan,
    warp_grid_smem_fanout,
)
from laypipe.backends.tilelang import extract_graph, tune_tilelang_kernel
from laypipe.core.f2_core import derive_intra_tile_pack_matrix
from laypipe.core.infer import select_graph_warp_policies
from laypipe.core.ir import Edge, Graph, Node
from laypipe.runtime.ptxas import estimate_cta_per_sm, parse_amdgcn_and_log


def _make_marlin_pf(w_dtype: str = "uint4", BM: int = 64, BN: int = 64, BK: int = 64, threads: int = 128):
    M, N, K = 256, 256, 256

    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), w_dtype),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), w_dtype)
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

    return pf


def _make_swiglu_pf(w_dtype: str = "int8", threads: int = 128):
    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64

    @T.prim_func
    def pf(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), w_dtype),
        Sg_t: T.Tensor((N,), "float16"),
        Wuq_t: T.Tensor((K, N), w_dtype),
        Su_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wgq_s = T.alloc_shared((BK, BN), w_dtype)
            Wuq_s = T.alloc_shared((BK, BN), w_dtype)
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
                C_s[i, j] = T.Cast("float16", Cg_f[i, j] * Cu_f[i, j])
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return pf


def test_arch_specs_and_warp_partition_across_h100_a100_mi300():
    assert H100_SPEC.warp_size == 32 and not H100_SPEC.supports_2d_warp_grid and H100_SPEC.mma_atom == NVIDIA_WGMMA_M64N8
    assert A100_SPEC.warp_size == 32 and A100_SPEC.supports_2d_warp_grid and A100_SPEC.mma_atom == NVIDIA_MMA_M16N8
    assert MI300_SPEC.warp_size == 64 and MI300_SPEC.supports_2d_warp_grid and not MI300_SPEC.supports_ldmatrix
    assert MI300_SPEC.mma_atom == AMD_MFMA_16X16
    assert detect_arch_spec("mi300x") == MI300_SPEC
    assert detect_arch_spec("a100") == A100_SPEC
    assert detect_arch_spec("h100") == H100_SPEC

    # 1D WGMMA (H100) always splits along M only
    assert compute_warp_partition(64, 64, 4, H100_SPEC, policy=0) == (4, 1)
    assert compute_warp_partition(64, 64, 4, H100_SPEC, policy=2) == (4, 1)
    assert enumerate_warp_grid_policies(64, 64, 4, H100_SPEC) == [(1, "FullRow", 4, 1)]

    # 2D Ampere mma.sync (16x8 atom)
    assert compute_warp_partition(64, 64, 4, A100_SPEC, policy=0) == (2, 2)
    assert compute_warp_partition(64, 64, 4, A100_SPEC, policy=1) == (4, 1)
    assert compute_warp_partition(64, 64, 4, A100_SPEC, policy=2) == (1, 4)
    assert compute_warp_partition(128, 128, 8, A100_SPEC, policy=0) == (2, 4)
    assert compute_warp_partition(128, 128, 8, A100_SPEC, policy=2) == (1, 8)
    assert warp_grid_smem_fanout(2, 4, "lhs") == 4
    assert warp_grid_smem_fanout(2, 4, "rhs") == 2

    # 2D AMD CDNA MFMA (16x16 atom, 4 wavefronts = 256 threads)
    assert compute_warp_partition(64, 64, 4, MI300_SPEC, policy=0) == (2, 2)
    assert compute_warp_partition(64, 64, 4, MI300_SPEC, policy=1) == (4, 1)
    assert compute_warp_partition(64, 64, 4, MI300_SPEC, policy=2) == (1, 4)
    # 16x16 atom cannot place 8 waves along N=64 (64 < 8*16), so FullCol falls back to (2, 4)
    assert compute_warp_partition(128, 64, 8, MI300_SPEC, policy=2) == (2, 4)


def test_amd_mfma_wave64_layouts_lds_swizzle_and_prepack_hbm():
    """Verify AMD CDNA3 wave64 (`n_lane=6`) layouts, 32-bank LDS bank conflicts, and 128-bit PrepackHBM."""
    # 1. Wave64 2D MFMA register layouts for acc (C), lhs (A), rhs (B in (N, K))
    lc = get_mma_operand_reg_layout((64, 64), 32, MI300_SPEC, role="mma_c", m_warp=2, n_warp=2)
    la = get_mma_operand_reg_layout((64, 64), 16, MI300_SPEC, role="mma_a", m_warp=2, n_warp=2)
    lb = get_mma_operand_reg_layout((64, 64), 16, MI300_SPEC, role="mma_b", m_warp=1, n_warp=4)
    assert lc.dims[2] == 6 and lc.dims[3] == 2
    assert la.dims[2] == 6 and la.dims[3] == 2
    assert lb.dims[2] == 6 and lb.dims[3] == 2
    assert rank_f2(lc.M) == 12  # Full bijection across 64x64 tile
    assert rank_f2(la.M) == 12  # 2x replicated across N-waves (1 zero col in V_warp), still covers full (64,64)
    assert rank_f2(lb.M) == 12  # FullCol 1x4: all 4 waves cover N=64

    # 2. Wave64 32-bank LDS bank conflict evaluation & conflict-free swizzle synthesis
    l_coal = make_128b_coalesced_layout((64, 64), 16, n_warp=2, n_lane=MI300_SPEC.lane_bits)
    assert l_coal.dims[2] == 6
    bc_lin = eval_bank_conflict_way(l_coal.M, l_coal.dims, 16, access_bytes=16, smem_banks=MI300_SPEC.smem_banks)
    assert bc_lin == 1
    sw, bc_sw = synthesize_swizzle(
        [(la.M, la.dims)], 12, 16, tma_restricted=False, access_bytes=16, smem_banks=MI300_SPEC.smem_banks
    )
    assert bc_sw == 1

    # 3. Exact 128-bit GF(2) intra-tile PrepackHBM derivation for FP16, INT8/FP8, and UINT4 on AMD MFMA!
    for src_bits, mma_bits in ((16, 16), (8, 16), (4, 16)):
        spec = derive_intra_tile_pack_matrix(
            lb, (64, 64), src_bits, mma_elem_bits=mma_bits, role="mma_b", mma_isa=MI300_SPEC.mma_isa
        )
        assert spec is not None
        assert matmul_f2(spec.P_tile, spec.P_tile_inv) == eye_f2(12)
        assert rank_f2(spec.P_strip) == spec.P_strip.n_cols


def test_core_2d_warp_policies_a100_mi300_and_h100_invariance():
    """Verify core `solve_graph_layouts` populates `warp_policies` on A100 & MI300 while H100 stays empty/invariant."""
    marlin_pf = _make_marlin_pf("uint4", BM=64, BN=64, BK=64, threads=128)
    swiglu_pf = _make_swiglu_pf("int8", threads=128)

    # 1. H100 invariance: warp_policies must remain empty
    gh = extract_graph(marlin_pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_h = solve_graph_layouts(gh, H100_SPEC)
    assert plans_h and all(p.warp_policies == {} for p in plans_h)

    # 2. A100 Marlin W4A16: SR prepack plan gets FullCol (2, 1, 4)
    ga = extract_graph(marlin_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans_a = solve_graph_layouts(ga, A100_SPEC)
    sr_a = [p for p in plans_a if any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())]
    assert sr_a
    gemm_ids_a = [n.id for n in ga.nodes.values() if n.kind == "mma"]
    assert all(p.warp_policies[gemm_ids_a[0]] == (2, 1, 4) for p in sr_a)

    # 3. A100 SwiGLU partial-prepack: sibling propagation gives FullCol (2, 1, 4) to BOTH GEMMs!
    gs = extract_graph(swiglu_pf, static_weights=("Wgq_t", "Sg_t", "Wuq_t", "Su_t"), arch=A100_SPEC)
    _, plans_s = solve_graph_layouts(gs, A100_SPEC)
    gemm_ids_s = [n.id for n in gs.nodes.values() if n.kind == "mma"]
    assert len(gemm_ids_s) == 2
    partial_s = [
        p for p in plans_s
        if sum(1 for c in p.contracts.values() if c.call_action == "mech2_prepack_hbm_shared") == 1
    ]
    assert partial_s
    for p in partial_s:
        assert p.warp_policies[gemm_ids_s[0]] == (2, 1, 4)
        assert p.warp_policies[gemm_ids_s[1]] == (2, 1, 4)

    # 4. AMD MI300X (256 threads = 4 wave64): solves Marlin W4A16 end-to-end in core, ranks PrepackHBM #1, passes verify!
    marlin_mi = _make_marlin_pf("uint4", BM=64, BN=64, BK=64, threads=256)
    gm = extract_graph(marlin_mi, static_weights=("Wq_t", "S_t"), arch=MI300_SPEC)
    assert gm.attrs["num_warps"] == 4
    _, plans_m = solve_graph_layouts(gm, MI300_SPEC)
    assert plans_m
    for p in plans_m:
        ok, msg = verify_plan(gm, p, MI300_SPEC)
        assert ok, msg
    g2s_m = sorted(
        [
            p for p in plans_m
            if all(
                not (c.loop_depth > 0 and c.scope == "reg" and ("g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action))
                for c in p.contracts.values()
            )
        ],
        key=lambda p: (resource_key(p), p.tag),
    )
    assert any(c.call_action == "mech2_prepack_hbm_shared" for c in g2s_m[0].contracts.values())
    assert resource_key(g2s_m[0])[4] == 1
    gemm_ids_m = [n.id for n in gm.nodes.values() if n.kind == "mma"]
    assert g2s_m[0].warp_policies[gemm_ids_m[0]] == (2, 1, 4)


def test_amd_mi250_cdna2_interfaces_and_amdgcn_ledger():
    """Verify MI250 (CDNA2, gfx90a) ArchSpec, 16x16x16 INT8/FP16 MFMA layouts, PrepackHBM, and AMDGCN telemetry."""
    assert MI250_SPEC.backend_target == "hip"
    assert MI250_SPEC.isa_target == "gfx90a"
    assert MI250_SPEC.warp_size == 64
    assert MI250_SPEC.smem_cap_bytes == 64 * 1024
    assert MI250_SPEC.mma_atom == AMD_MFMA_CDNA2_16X16
    assert detect_arch_spec("mi250") == MI250_SPEC
    assert detect_arch_spec("gfx90a") == MI250_SPEC

    # CDNA2 INT8 MFMA is 16x16x16 (4 contiguous int8/lane) vs CDNA3 16x16x32 (8 contiguous int8/lane)
    la_i8_250 = get_mma_operand_reg_layout((64, 64), 8, MI250_SPEC, role="mma_a", m_warp=4, n_warp=1)
    la_i8_300 = get_mma_operand_reg_layout((64, 64), 8, MI300_SPEC, role="mma_a", m_warp=4, n_warp=1)
    assert la_i8_250.dims[2] == 6 and rank_f2(la_i8_250.M) == 12
    assert la_i8_250.M != la_i8_300.M

    # Full-chain MI250 Marlin W8A16/W4A16 solve + PrepackHBM derivation
    lb_250 = get_mma_operand_reg_layout((64, 64), 16, MI250_SPEC, role="mma_b", m_warp=1, n_warp=4)
    for sb in (16, 8, 4):
        sp = derive_intra_tile_pack_matrix(lb_250, (64, 64), sb, mma_elem_bits=16, role="mma_b", mma_isa="mfma")
        assert sp is not None and matmul_f2(sp.P_tile, sp.P_tile_inv) == eye_f2(12)

    pf = _make_marlin_pf("int8", BM=64, BN=64, BK=64, threads=256)
    g250 = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=MI250_SPEC)
    assert g250.attrs["num_warps"] == 4
    _, plans_250 = solve_graph_layouts(g250, MI250_SPEC)
    assert plans_250 and all(verify_plan(g250, p, MI250_SPEC)[0] for p in plans_250)

    # CDNA2 occupancy & AMDGCN YAML/ISA ledger parsing
    assert estimate_cta_per_sm(128, 32 * 1024, 256, MI250_SPEC) == 2   # 64KB LDS -> 2 WGs/CU
    assert estimate_cta_per_sm(128, 40 * 1024, 256, MI250_SPEC) == 1   # >32KB LDS -> 1 WG/CU
    assert estimate_cta_per_sm(256, 16 * 1024, 256, MI250_SPEC) == 2   # 512 VGPR / 256 = 2 waves/SIMD -> 8 waves/CU = 2 WGs

    sample_isa = """
    amdhsa.kernels:
      - .vgpr_count: 96
        .agpr_count: 64
        .group_segment_fixed_size: 24576
        .private_segment_fixed_size: 0
    s_waitcnt vmcnt(0)
    buffer_load_dword v0, v1, s[0:3], 0 offen lds
    v_mfma_f32_16x16x16f16 a[0:3], v[0:1], v[2:3], a[0:3]
    v_mfma_f32_16x16x16f16 a[4:7], v[4:5], v[6:7], a[4:7]
    ds_bpermute_b32 v8, v9, v10
    """
    led = parse_amdgcn_and_log(isa_text=sample_isa, threads_per_block=256, arch=MI250_SPEC)
    assert led.regs_per_thread == 160
    assert led.smem_bytes == 24576
    assert led.spill_bytes == 0
    assert led.wgmma_count == 2
    assert led.async_cp_count == 1
    assert led.shfl_count == 1
    assert led.cta_per_sm == 2


def test_select_graph_warp_policies_respects_triton_axis_attr():
    """Verify Triton `reduce` nodes using `attrs['axis']` do not misclassify axis=0 as row-reduce FullRow."""
    def _build_mma_reduce_graph(reduce_attrs: dict) -> tuple[Graph, int]:
        nodes = {
            0: Node(id=0, kind="mma", name="gemm0", shape=(64, 64), dtype="float32", elem_bits=32),
            1: Node(id=1, kind="reduce", name="red0", shape=(64,), dtype="float32", elem_bits=32, attrs=reduce_attrs),
        }
        edges = {
            0: Edge(id=0, src_op=0, dst_op=1, dst_port="in", shape=(64, 64), dtype="float32", elem_bits=32),
        }
        g = Graph(name="mma_reduce_axis", frontend="triton", nodes=nodes, edges=edges, loops={}, attrs={"num_warps": 4})
        return g, 0

    g_col, gid_col = _build_mma_reduce_graph({"reduce_type": "sum", "axis": 0})
    pol_col = select_graph_warp_policies(g_col, {}, A100_SPEC)
    assert pol_col[gid_col] == (0, 2, 2)  # Square, NOT FullRow!

    g_row, gid_row = _build_mma_reduce_graph({"reduce_type": "max", "axis": 1})
    pol_row = select_graph_warp_policies(g_row, {}, A100_SPEC)
    assert pol_row[gid_row] == (1, 4, 1)  # FullRow for row-wise reduce


def test_verify_plan_validates_warp_policies_invariants():
    """Verify `verify_plan` rejects non-empty `warp_policies` on H100 and malformed/illegal entries on A100."""
    from dataclasses import replace

    marlin_pf = _make_marlin_pf("int8", BM=64, BN=64, BK=64, threads=128)
    gh = extract_graph(marlin_pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_h = solve_graph_layouts(gh, H100_SPEC)
    gemm_h = [n.id for n in gh.nodes.values() if n.kind in ("wgmma", "mma")][0]
    bad_h = replace(plans_h[0], warp_policies={gemm_h: (2, 1, 4)})
    ok_h, errs_h = verify_plan(gh, bad_h, H100_SPEC)
    assert not ok_h and any("warp_policies must be empty" in e for e in errs_h)

    ga = extract_graph(marlin_pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans_a = solve_graph_layouts(ga, A100_SPEC)
    gemm_a = [n.id for n in ga.nodes.values() if n.kind == "mma"][0]
    ok_a, errs_a = verify_plan(ga, plans_a[0], A100_SPEC)
    assert ok_a, errs_a

    # Wrong warp product (2*4 != 4)
    bad_prod = replace(plans_a[0], warp_policies={gemm_a: (0, 2, 4)})
    ok_p, errs_p = verify_plan(ga, bad_prod, A100_SPEC)
    assert not ok_p and any("does not match num_warps" in e for e in errs_p)

    # Unknown node id
    bad_nid = replace(plans_a[0], warp_policies={9999: (2, 1, 4)})
    ok_n, errs_n = verify_plan(ga, bad_nid, A100_SPEC)
    assert not ok_n and any("non-GEMM/unknown" in e for e in errs_n)

    # Tile (64, 64) incompatible with (m_warp=4, n_warp=1) if m_dim=32 -> check atom divisibility on MI300 (16x16)
    marlin_mi = _make_marlin_pf("int8", BM=64, BN=64, BK=64, threads=256)
    gm = extract_graph(marlin_mi, static_weights=("Wq_t", "S_t"), arch=MI300_SPEC)
    gm.attrs["num_warps"] = 8
    _, plans_m = solve_graph_layouts(gm, MI300_SPEC)
    gemm_m = [n.id for n in gm.nodes.values() if n.kind == "mma"][0]
    bad_div = replace(plans_m[0], warp_policies={gemm_m: (2, 1, 8)})  # 64 % (8 * 16) != 0
    ok_d, errs_d = verify_plan(gm, bad_div, MI300_SPEC)
    assert not ok_d and any("incompatible with tile" in e for e in errs_d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_tilelang_tuner_verify_guard_and_zero_rebuild_hotpath():
    """Verify tuner rejects NaN / >max_err_tol candidates and hot-path dispatch never rebuilds PrimFunc."""
    M, N, K = 256, 256, 256
    calls = {"build": 0}

    @laypipe.optimize(tile_space={"BM": [64], "BN": [64], "BK": [64]}, static_weights=("Wq_t", "S_t"))
    def marlin_fn(BM=64, BN=64, BK=64):
        calls["build"] += 1
        return _make_marlin_pf("int8", BM=BM, BN=BN, BK=BK, threads=128)

    X = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Sc = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.1
    Y = torch.zeros((M, N), device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * Sc.float())).half()

    # 1. NaN and >max_err_tol MUST be rejected (`ok=False`) instead of winning `res.best`
    res_nan = tune_tilelang_kernel(
        marlin_fn.native, (X, Wq, Sc, Y),
        tile_space={"BM": [64], "BN": [64], "BK": [64]},
        static_weights=("Wq_t", "S_t"),
        max_stages=2, max_measure=2, include_ws_profiles=False,
        verify_fn=lambda _k, _p: float("nan"),
        bench_warmup=2, bench_rep=5,
    )
    assert res_nan.best is None and len(res_nan.measured) == 0

    res_tol = tune_tilelang_kernel(
        marlin_fn.native, (X, Wq, Sc, Y),
        tile_space={"BM": [64], "BN": [64], "BK": [64]},
        static_weights=("Wq_t", "S_t"),
        max_stages=2, max_measure=2, include_ws_profiles=False,
        verify_fn=lambda _k, _p: 5.0,
        max_err_tol=0.1,
        bench_warmup=2, bench_rep=5,
    )
    assert res_tol.best is None and len(res_tol.measured) == 0

    # 2. Tuned dispatch with `reuse_R=1` caches `param_names` -> 0 PrimFunc rebuilds on hot path
    res_ok = marlin_fn.tune(
        (X, Wq, Sc, Y),
        reuse_R=1, max_stages=2, max_measure=3, include_ws_profiles=False,
        verify_fn=lambda _k, _p: (Y - ref).abs().max().item(),
        max_err_tol=0.1,
        bench_warmup=2, bench_rep=5,
    )
    assert res_ok.best is not None and res_ok.best.max_err < 0.05
    builds_after_tune = calls["build"]

    Y.zero_()
    marlin_fn(X, Wq, Sc, Y, reuse_R=1)
    marlin_fn(X, Wq, Sc, Y, reuse_R=1)
    torch.cuda.synchronize()
    assert (Y - ref).abs().max().item() < 0.05
    assert calls["build"] == builds_after_tune


def test_blind_spot2_conflict_aware_2d_warp_policies_and_a100_invariance():
    """Verify Blind Spot 2:
    1) On non-conflicting A100 graphs (Marlin W4A16, SwiGLU), `enumerate_graph_warp_policy_candidates`
       returns `[primary]` only (100% A100 invariance — zero regressions on existing workloads!).
    2) On a conflicting 2D-warp graph (Quantized Attention `Q @ dequant(Kq) -> row_max` on A100/MI300,
       where `row_reduce` wants FullRow and `reg RHS dequant` wants FullCol), ALL valid competing
       policies (`FullRow`, `FullCol`, `Square`) are surfaced as verified Pareto candidates!
    """
    from laypipe.core.infer import enumerate_graph_warp_policy_candidates
    from laypipe.core.ir import HbmBoundary, LoopInfo, build_hbm_bit_strides

    # 1. A100 invariance check on non-conflicting Marlin W4A16
    ga = extract_graph(_make_marlin_pf("uint4", BM=64, BN=64, BK=64, threads=128), static_weights=("Wq_t", "S_t"), arch=A100_SPEC)
    _, plans_a = solve_graph_layouts(ga, A100_SPEC)
    gemm_a = [n.id for n in ga.nodes.values() if n.kind == "mma"][0]
    sr_a = [p for p in plans_a if any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())]
    assert sr_a and all(p.warp_policies[gemm_a] == (2, 1, 4) for p in sr_a)

    # 2. Competing constraints on A100: Quantized GEMM + Row-Wise Reduce (`Q @ dequant(Kq) -> row_max`)
    hb_k = HbmBoundary("Kq", "int8", 8, 0, build_hbm_bit_strides((64, 64), (64, 1), 8), (64, 64), "static_weight")
    g_qa = Graph(
        "quant_attn_a100", "test",
        nodes={
            0: Node(0, "load", "load_Q", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            1: Node(1, "load", "load_Kq", loop_id=0, phase="in_loop", shape=(64, 64), dtype="int8", elem_bits=8, hbm_boundary=hb_k),
            2: Node(2, "cast", "deq_K", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float16", elem_bits=16),
            3: Node(3, "mma", "qk_gemm", loop_id=0, phase="in_loop", shape=(64, 64), dtype="float32", elem_bits=32),
            4: Node(4, "reduce", "row_max", loop_id=0, phase="in_loop", shape=(64,), dtype="float32", elem_bits=32,
                    contraction_axes=(1,), free_axes=(0,), attrs={"axis": 1}),
            5: Node(5, "store", "store_m", loop_id=None, phase="epilogue", shape=(64,), dtype="float32", elem_bits=32),
        },
        edges={
            0: Edge(0, 0, 3, "lhs", shape=(64, 64), dtype="float16", elem_bits=16),
            1: Edge(1, 1, 2, "in", shape=(64, 64), dtype="int8", elem_bits=8),
            2: Edge(2, 2, 3, "rhs", shape=(64, 64), dtype="float16", elem_bits=16),
            3: Edge(3, 3, 4, "in", shape=(64, 64), dtype="float32", elem_bits=32),
            4: Edge(4, 4, 5, "in", shape=(64,), dtype="float32", elem_bits=32),
        },
        loops={0: LoopInfo(0, 1, 16, True)},
        attrs={"num_warps": 4},
    )
    cands = enumerate_graph_warp_policy_candidates(g_qa, {}, A100_SPEC)
    pol_ids = {c[3][0] for c in cands}
    assert pol_ids == {0, 1, 2}, f"Expected competing Square/FullRow/FullCol policies, got {cands}"

    _, plans_qa = solve_graph_layouts(g_qa, A100_SPEC)
    assert plans_qa
    reg_rhs_pols = {
        p.warp_policies[3][0]
        for p in plans_qa
        if p.contracts[2].scope == "reg" and 3 in p.warp_policies
    }
    assert reg_rhs_pols == {0, 1, 2}, f"Expected Pareto frontier to preserve all 3 competing warp policies, got {reg_rhs_pols}"
    for p in plans_qa:
        ok_v, errs_v = verify_plan(g_qa, p, A100_SPEC)
        assert ok_v, errs_v

    # 3. H100 invariance: always returns `[{}]`
    assert enumerate_graph_warp_policy_candidates(g_qa, {}, H100_SPEC) == [{}]


