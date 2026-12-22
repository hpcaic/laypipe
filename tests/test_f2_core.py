"""Unit tests for LayPipe Module 1 Algebraic Core (`laypipe/f2_core.py`).

Tests all 4 GF(2) core functions + helper primitives thoroughly:
1. `solve_right_T` + `classify_right_T` + `extract_bfly_shfl_rounds` (including broadcast-replica optimality!)
2. `solve_left_pi` + `apply_left_pi` (including non-self-inverse 3-cycle direction verification!)
3. `factorize_filtration` (load & store, row-major & transposed, minimal SHFL rounds & zero spurious lane shifts!)
4. `synthesize_swizzle` + `eval_bank_conflict_way` (single-port & joint multi-port fan-out, broadcast=1-way!)
5. `check_affine_preserves_box` (power-of-2 & non-power-of-2 tail-block safety!)
"""

from __future__ import annotations

import pytest

from laypipe.core.f2_core import (
    apply_left_pi,
    apply_view_backward,
    apply_view_forward,
    check_affine_preserves_box,
    classify_right_T,
    eval_bank_conflict_way,
    extract_bfly_shfl_rounds,
    factorize_filtration,
    from_cols_f2,
    invert_f2,
    kernel_basis_f2,
    make_xor_swizzle_f2,
    matvec_f2,
    rank_f2,
    solve_left_pi,
    solve_right_T,
    synthesize_swizzle,
    xor_f2,
)
from laypipe.core.ir import F2Matrix, Layout, axis_perm_view_matrix, eye_f2, matmul_f2


def _make_layout(cols: list[int], n_rows: int, dims: tuple[int, int, int, int], b: int = 0, repeat=()) -> Layout:
    return Layout(M=from_cols_f2(cols, n_rows), b=b, dims=dims, repeat=repeat)


def _assert_right_T_exact(L_s: Layout, L_d: Layout, T_mat: F2Matrix, t_vec: int) -> None:
    """Verify L_s(T_mat @ h ^ t_vec) == L_d(h) algebraically."""
    assert matmul_f2(L_s.M, T_mat) == L_d.M
    assert (matvec_f2(L_s.M, t_vec) ^ L_s.b) == L_d.b


# ---------------------------------------------------------------------------
# 1. Core Function 1: `solve_right_T` & 4-tier classification
# ---------------------------------------------------------------------------

def test_solve_right_T_all_hardware_tiers():
    # dims = (slot=1, reg=2, lane=2, warp=1) -> total 6 bits, n_out = 6
    dims = (1, 2, 2, 1)
    base_cols = [1 << i for i in range(6)]
    L_base = _make_layout(base_cols, 6, dims)

    # 1) Identity
    res = solve_right_T(L_base, L_base)
    assert res is not None
    T, t = res
    _assert_right_T_exact(L_base, L_base, T, t)
    assert classify_right_T(T, t, dims) == "identity"
    assert extract_bfly_shfl_rounds(T, dims, t) == (0, ())

    # 2) Pure V_reg swap -> 0-instruction compile-time rename
    L_reg_swap = _make_layout([1 << 0, 1 << 2, 1 << 1, 1 << 3, 1 << 4, 1 << 5], 6, dims)
    T, t = solve_right_T(L_base, L_reg_swap)
    _assert_right_T_exact(L_base, L_reg_swap, T, t)
    assert classify_right_T(T, t, dims) == "zero_reg_rename"
    assert extract_bfly_shfl_rounds(T, dims, t) == (0, ())

    # 3) V_slot <-> V_reg swap -> intra_thread_slot (prmt/shift, 0 SHFL)
    L_slot_swap = _make_layout([1 << 1, 1 << 0, 1 << 2, 1 << 3, 1 << 4, 1 << 5], 6, dims)
    T, t = solve_right_T(L_base, L_slot_swap)
    _assert_right_T_exact(L_base, L_slot_swap, T, t)
    assert classify_right_T(T, t, dims) == "intra_thread_slot"
    assert extract_bfly_shfl_rounds(T, dims, t) == (0, ())

    # 4) V_reg depends on V_lane (lane broadcast into reg) -> intra_thread_select
    L_sel = _make_layout([1 << 0, 1 << 1, 1 << 2, (1 << 3) ^ (1 << 1), 1 << 4, 1 << 5], 6, dims)
    T, t = solve_right_T(L_base, L_sel)
    _assert_right_T_exact(L_base, L_sel, T, t)
    assert classify_right_T(T, t, dims) == "intra_thread_select"
    assert extract_bfly_shfl_rounds(T, dims, t) == (0, ())

    # 5) V_reg <-> V_lane swap -> intra_warp_shfl (exact 1 butterfly round!)
    L_shfl1 = _make_layout([1 << 0, 1 << 3, 1 << 2, 1 << 1, 1 << 4, 1 << 5], 6, dims)
    T, t = solve_right_T(L_base, L_shfl1)
    _assert_right_T_exact(L_base, L_shfl1, T, t)
    assert classify_right_T(T, t, dims) == "intra_warp_shfl"
    rounds, masks = extract_bfly_shfl_rounds(T, dims, t)
    assert rounds == 1 and masks == (1,)

    # 6) Pure affine lane XOR constant (b_d != b_s on lane bit) -> intra_warp_shfl, 1 round!
    L_lane_xor = _make_layout(base_cols, 6, dims, b=(1 << 3))
    T, t = solve_right_T(L_base, L_lane_xor)
    _assert_right_T_exact(L_base, L_lane_xor, T, t)
    assert classify_right_T(T, t, dims) == "intra_warp_shfl"
    rounds, masks = extract_bfly_shfl_rounds(T, dims, t)
    assert rounds == 1 and masks == (1,)

    # 7) V_reg <-> V_warp swap -> cross_warp_smem
    L_warp = _make_layout([1 << 0, 1 << 5, 1 << 2, 1 << 3, 1 << 4, 1 << 1], 6, dims)
    T, t = solve_right_T(L_base, L_warp)
    _assert_right_T_exact(L_base, L_warp, T, t)
    assert classify_right_T(T, t, dims) == "cross_warp_smem"


def test_solve_right_T_broadcast_replica_optimality_and_infeasibility():
    # Source has e_0 replicated in BOTH V_reg[0] (col 1) AND V_lane[0] (col 2), AND V_slot[0] (col 0)!
    # Target needs e_0 in V_reg[0] and 0 in V_lane[0] (drops lane broadcast).
    # Optimal T* MUST pick V_reg[0] (zero_reg_rename / intra_thread_select), NEVER V_slot or V_lane SHFL!
    dims = (1, 1, 2, 0)  # col 0=slot, col 1=reg, col 2=lane0, col 3=lane1
    L_s = _make_layout([1 << 0, 1 << 0, 1 << 0, 1 << 1], 2, dims)
    L_d = _make_layout([0, 1 << 0, 0, 1 << 1], 2, dims)
    res = solve_right_T(L_s, L_d)
    assert res is not None
    T, t = res
    _assert_right_T_exact(L_s, L_d, T, t)
    cls = classify_right_T(T, t, dims)
    assert cls in ("zero_reg_rename", "intra_thread_select"), f"Suboptimal tier chosen: {cls}"
    assert extract_bfly_shfl_rounds(T, dims, t)[0] == 0

    # Also test V_reg vs V_slot priority: e_0 in BOTH V_slot (col 0) and V_reg (col 1),
    # affine b_d ^ b_s = e_0 -> t_vec MUST put 1 in V_reg (col 1), NOT V_slot (col 0)!
    L_s2 = _make_layout([1 << 0, 1 << 0, 1 << 1, 1 << 2], 3, dims, b=0)
    L_d2 = _make_layout([1 << 0, 1 << 0, 1 << 1, 1 << 2], 3, dims, b=(1 << 0))
    T2, t2 = solve_right_T(L_s2, L_d2)
    _assert_right_T_exact(L_s2, L_d2, T2, t2)
    assert classify_right_T(T2, t2, dims) == "zero_reg_rename"
    assert t2 == (1 << 1)

    # Impossible coverage: im(M_d) not <= im(M_s) -> MUST return None
    L_missing = _make_layout([1 << 0, 0, 1 << 1, 0], 3, dims)
    L_need_e2 = _make_layout([1 << 0, 1 << 2, 1 << 1, 0], 3, dims)
    assert solve_right_T(L_missing, L_need_e2) is None


# ---------------------------------------------------------------------------
# 2. Core Function 2: `solve_left_pi` (3-cycle direction & kernel checks)
# ---------------------------------------------------------------------------

def test_solve_left_pi_non_self_inverse_3cycle_direction():
    """Verify strict P @ M_d == M_s on a non-self-inverse 3-cycle (catches P vs P^-1 sign bugs!)."""
    dims = (2, 1, 2, 0)
    # 3-cycle on logical bits {1, 2, 3}: in L_s cols are [e0, e3, e4, e1, e2]; in L_d cols are [e0, e1, e4, e2, e3]
    L_s = _make_layout([1 << 0, 1 << 3, 1 << 4, 1 << 1, 1 << 2], 5, dims, b=0b01010)
    L_d = _make_layout([1 << 0, 1 << 1, 1 << 4, 1 << 2, 1 << 3], 5, dims, b=0b00110)

    res = solve_left_pi(L_s, L_d)
    assert res is not None
    P, c = res
    # Check P is NOT self-inverse (P^2 != I, P^3 == I)
    P2 = matmul_f2(P, P)
    P3 = matmul_f2(P2, P)
    assert not P2.is_identity()
    assert P3.is_identity()
    # Exact direction check: apply_left_pi(L_d, P, c) == L_s
    assert apply_left_pi(L_d, P, c) == L_s
    # Inverse direction MUST NOT equal L_s
    assert apply_left_pi(L_d, P2, c) != L_s


def test_solve_left_pi_rank_deficient_and_kernel_mismatch():
    dims = (0, 2, 2, 0)
    # Equal kernel ker = span{col0 ^ col2}: both map col0 and col2 to same output vector
    L_s = _make_layout([1 << 0, 1 << 1, 1 << 0, 1 << 2], 4, dims)
    L_d = _make_layout([1 << 3, 1 << 0, 1 << 3, 1 << 1], 4, dims)
    assert kernel_basis_f2(L_s.M) == kernel_basis_f2(L_d.M)
    res = solve_left_pi(L_s, L_d)
    assert res is not None
    P, c = res
    assert invert_f2(P) is not None
    assert apply_left_pi(L_d, P, c) == L_s

    # Different kernel -> MUST return None
    L_bad_ker = _make_layout([1 << 3, 1 << 0, 1 << 0, 1 << 1], 4, dims)
    assert solve_left_pi(L_s, L_bad_ker) is None

    # Repeat mismatch -> MUST return None
    L_rep = _make_layout([1 << 3, 1 << 0, 1 << 3, 1 << 1], 4, dims, repeat=(3, 1))
    assert solve_left_pi(L_s, L_rep) is None


# ---------------------------------------------------------------------------
# 3. Core Function 3: `factorize_filtration` (Law 2 load/store & zero lane shift)
# ---------------------------------------------------------------------------

def test_factorize_filtration_minimal_rounds_and_zero_spurious_lane_shifts():
    # Killer case: n_f0 = 4 (e0, e3, e4, e5), lane = (e6, e7, e1, e8, e9), warp = (e10, e11)
    # Want vec_logic_bits = (0, 1) -> ONLY e1 is in lane2!
    # Minimal basis replacement MUST give rounds == 1, masks == (1 << 2,) = (4,), leaving lanes 0,1,3,4 UNTOUCHED!
    dims = (1, 3, 5, 2)
    cols = [1 << b for b in (0, 3, 4, 5, 6, 7, 1, 8, 9, 10, 11)]
    L_reg = _make_layout(cols, 12, dims)

    for direction in ("load", "store"):
        res = factorize_filtration(L_reg, elem_bits=16, vec_logic_bits=(0, 1), max_rounds=2, direction=direction)
        assert res is not None
        assert res.rounds == 1
        assert res.masks == (4,)
        # Verify unaffected lanes (0, 1, 3, 4) stayed in their exact original lane columns!
        assert res.L_mid.M.col(4) == (1 << 6)
        assert res.L_mid.M.col(5) == (1 << 7)
        assert res.L_mid.M.col(7) == (1 << 8)
        assert res.L_mid.M.col(8) == (1 << 9)
        # Verify lowest F0 columns are exactly vec_logic_bits (e0, e1)
        assert res.L_mid.M.col(0) == (1 << 0)
        assert res.L_mid.M.col(1) == (1 << 1)

    # Transposed vec_logic_bits (bits 6, 7, 8 in F1 -> e.g. col-major / transposed SMEM):
    # e6, e7, e8 are all in lane (none in F0) -> requires exactly 3 SHFL rounds
    res_t = factorize_filtration(L_reg, elem_bits=16, vec_logic_bits=(6, 7, 8), max_rounds=3, direction="load")
    assert res_t is not None and res_t.rounds == 3
    # Cutoff when max_rounds < 3 -> MUST return None!
    assert factorize_filtration(L_reg, elem_bits=16, vec_logic_bits=(6, 7, 8), max_rounds=2, direction="load") is None

    # Cross-warp failure: bit 10 is in V_warp (NOT in F1!) -> MUST return None!
    assert factorize_filtration(L_reg, elem_bits=16, vec_logic_bits=(0, 10), max_rounds=4, direction="load") is None


# ---------------------------------------------------------------------------
# 4. Core Function 4: `synthesize_swizzle` & `eval_bank_conflict_way`
# ---------------------------------------------------------------------------

def test_eval_bank_conflict_and_synthesize_swizzle_single_and_joint_ports():
    # (64, 64) fp16 SMEM tile -> 12 element bits: col=0..5, row=6..11
    # Port A (transposed / column-major read): lane 0..4 walks row bits 6..10, F0 holds col bits 0..2 (16B vector!)
    # Without swizzle: stride = 64 fp16 = 128B = 32 banks -> 8-way conflict on 128-bit v4 (32-way on 32-bit)!
    dims = (1, 2, 5, 2)  # F0=3 bits (16B = 8 fp16), lane=5 bits, warp=2 bits
    # Port 1 (row-major 16B load: F0=col[0..2], lane=col[3..5], row[0..1], warp=row[2..3])
    phi_row = from_cols_f2([1 << b for b in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)], 12)
    # Port 2 (col-strided 16B load: F0=col[0..2], lane=row[0..4], warp=col[3..4])
    phi_col = from_cols_f2([1 << b for b in (0, 1, 2, 6, 7, 8, 9, 10, 3, 4)], 12)

    # Confirm raw bank conflict on Port 2 (8 lanes in 128-bit sub-wavefront all hit banks 0..3 -> 8-way!)
    assert eval_bank_conflict_way(phi_row, dims, elem_bits=16, access_bytes=16) == 1
    assert eval_bank_conflict_way(phi_col, dims, elem_bits=16, access_bytes=16) == 8
    assert eval_bank_conflict_way(phi_col, dims, elem_bits=16, access_bytes=4) == 32

    # Same-word broadcast check: all 32 lanes read element 0 -> MUST be 1-way conflict-free!
    phi_bcast = from_cols_f2([1 << 0, 1 << 1, 1 << 2, 0, 0, 0, 0, 0, 0, 0], 12)
    assert eval_bank_conflict_way(phi_bcast, dims, elem_bits=16, access_bytes=4) == 1

    # Single-port swizzle synthesis (TMA-restricted): MUST find Swizzle<3, 3, 3> giving 1-way conflict-free!
    sw_single, bc_single = synthesize_swizzle([(phi_col, dims)], num_bits=12, elem_bits=16, tma_restricted=True, access_bytes=16)
    assert bc_single == 1
    assert sw_single == (3, 3, 3)

    # Joint 2-port fan-out swizzle synthesis (row-major + col-strided, like MLA KV!):
    # Swizzle<3, 3, 3> MUST make BOTH ports simultaneously 1-way conflict-free (total bc == 2)!
    sw_joint, bc_joint = synthesize_swizzle(
        [(phi_row, dims), (phi_col, dims)], num_bits=12, elem_bits=16, tma_restricted=True, access_bytes=16
    )
    assert bc_joint == 2
    S = make_xor_swizzle_f2(12, *sw_joint)
    assert matmul_f2(S, S).is_identity()  # Involutive!

    # (64, 128) fp16 tile (13 bits: col=0..6, row=7..12): MUST find S=4 swizzle (3, 3, 4) -> 1-way!
    phi_col_128 = from_cols_f2([1 << b for b in (0, 1, 2, 7, 8, 9, 10, 11, 3, 4)], 13)
    sw_128, bc_128 = synthesize_swizzle([(phi_col_128, dims)], num_bits=13, elem_bits=16, tma_restricted=True, access_bytes=16)
    assert bc_128 == 1 and sw_128 == (3, 3, 4)


# ---------------------------------------------------------------------------
# 5. Guard 2: `check_affine_preserves_box` + view round-trip
# ---------------------------------------------------------------------------

def test_check_affine_preserves_box_and_view_roundtrip():
    # Power-of-2 shape (64, 64) -> any invertible P preserves the box
    V_t = axis_perm_view_matrix((64, 64), (1, 0))
    assert check_affine_preserves_box(V_t, 0, (64, 64)) is True
    assert check_affine_preserves_box(V_t, 0b10101, (64, 64)) is True

    # Non-power-of-2 tail box (48, 64):
    # - Permuting ONLY inner power-of-2 axis (bits 0..5) leaves non-pow2 outer axis (bits 6..11) fixed -> SAFE!
    P_inner_only = from_cols_f2(
        [1 << 1, 1 << 0, 1 << 2, 1 << 3, 1 << 4, 1 << 5] + [1 << b for b in range(6, 12)],
        12,
    )
    assert check_affine_preserves_box(P_inner_only, 0, (48, 64)) is True
    # - XORing bit 10 (value 16) on non-pow2 outer axis (dim=48): coord 32 -> 48 >= 48 -> UNSAFE!
    assert check_affine_preserves_box(eye_f2(12), 1 << 10, (48, 64)) is False
    # - Transposing (48, 64) -> swaps valid_shape dims (coord 63 lands on dim 48!) -> UNSAFE!
    assert check_affine_preserves_box(V_t, 0, (48, 64)) is False

    # View forward/backward exact round-trip
    L = _make_layout([1 << i for i in range(12)], 12, (1, 4, 5, 2), b=0b110011)
    assert apply_view_backward(apply_view_forward(L, V_t), V_t) == L


def test_subbyte_fp4_bank_conflict_and_swizzle():
    """Regression: 4-bit FP4/INT4 packs 8 elems per 32-bit bank word (`(idx * 4) >> 5`), not 4."""
    from laypipe.core.f2_core import legal_swizzles_for_dtype

    # 32 lanes accessing stride-8 FP4 (= 32-bit word stride 1) -> 32 distinct banks -> 1-way!
    dims = (3, 0, 5, 0)  # 8 FP4 slots in F0, 5 lane bits covering elem_idx bits 3..7
    phi_fp4 = from_cols_f2([1 << b for b in range(8)], 8)
    assert eval_bank_conflict_way(phi_fp4, dims, elem_bits=4, access_bytes=4) == 1
    # 128-bit atom for FP4 holds 32 elems -> m_atom = log2(32) = 5!
    sws = legal_swizzles_for_dtype(elem_bits=4, num_bits=12, tma_restricted=True)
    assert sws[0][1] == 5


def test_derive_intra_tile_pack_matrix_arbitrary_precisions_and_subbyte_hbm():
    """Prove general GF(2) intra-tile 128b/256b packing derives exact `P_tile`, `P_tile_inv`, `P_strip`,
    `SharedLinearLayout` bases, and transparent bit-packed roundtrips across W8A16/W4A16/W2A16/W4A8 + BK=32."""
    import torch
    from laypipe.core.f2_core import derive_intra_tile_pack_matrix, f2_matrix_to_shared_linear_bases
    from laypipe.core.infer import _mma_rowcol_layout
    from laypipe.core.ir import HbmBoundary, build_hbm_bit_strides
    from laypipe.runtime.repack import _pack_subbyte_last_dim, make_f2_2d_repacker, unpack_subbyte_tensor

    # 1. Sub-byte HbmBoundary Guard 1 & Guard 1b (both power-of-2 and Llama-3 non-pow2 N=14336!)
    hb_pow2_w4 = HbmBoundary(
        tensor_name="W4", dtype="uint4", elem_bits=4, base_bytes=0,
        bit_strides=build_hbm_bit_strides((64, 64), (256, 1), elem_bits=4),
        valid_shape=(64, 64), mutability="static_weight",
    )
    assert hb_pow2_w4.can_fold_to_f2() is True
    assert hb_pow2_w4.can_tile_g2s_tma() is True

    hb_llama_w4 = HbmBoundary(
        tensor_name="W4_llama", dtype="uint4", elem_bits=4, base_bytes=0,
        bit_strides=build_hbm_bit_strides((64, 64), (14336, 1), elem_bits=4),
        valid_shape=(64, 64), mutability="static_weight",
    )
    assert hb_llama_w4.can_fold_to_f2() is False
    assert hb_llama_w4.can_tile_g2s_tma() is True

    # 2. General GF(2) derivation across W8A16 (BK=32/64/128), W4A16 (BK=64/128), W2A16 (BK=128), W4A8 (BK=64)
    cases = [
        ((64, 64), 8, 16, False, (16, 64), 256),
        ((64, 32), 8, 16, False, (16, 32), 128),
        ((64, 64), 4, 16, False, (16, 64), 128),
        ((64, 128), 4, 16, False, (16, 128), 256),
        ((64, 128), 2, 16, False, (16, 128), 128),
        ((64, 64), 4, 8, True, (16, 64), 128),
    ]
    for shape, src_b, mma_b, fp8_a, exp_strip, exp_lane_bits in cases:
        L = _mma_rowcol_layout(shape, mma_b, 2, is_fp8_wgmma_a=fp8_a)
        spec = derive_intra_tile_pack_matrix(L, shape, src_elem_bits=src_b, mma_elem_bits=mma_b)
        assert spec is not None
        assert spec.strip_shape == exp_strip
        assert (1 << spec.n_f0_strip_bits) * src_b == exp_lane_bits
        assert matmul_f2(spec.P_tile, spec.P_tile_inv).is_identity()
        bases = f2_matrix_to_shared_linear_bases(spec.P_tile, shape)
        assert len(bases) == (shape[0].bit_length() - 1) + (shape[1].bit_length() - 1)
        assert len({tuple(b) for b in bases}) == len(bases)

        # Round-trip test including transparent sub-byte packed uint8 input & output
        W_log = torch.randint(0, 1 << min(src_b, 7), (shape[1], shape[0]), dtype=torch.uint8)
        if src_b < 8:
            W_packed_in = _pack_subbyte_last_dim(W_log, src_b)
            repack = make_f2_2d_repacker(
                spec.P_strip.rows, 0, tile_shape=spec.strip_shape, pre_transpose=True,
                elem_bits=src_b, pack_subbyte=True, expected_in_last_dim=shape[0],
            )
            packed_out = repack(W_packed_in)
            assert packed_out.shape == (shape[0], shape[1] // (8 // src_b))
            unp = unpack_subbyte_tensor(packed_out, src_b)
        else:
            repack = make_f2_2d_repacker(spec.P_strip.rows, 0, tile_shape=spec.strip_shape, pre_transpose=True, elem_bits=src_b)
            unp = repack(W_log)
        recovered = make_f2_2d_repacker(spec.P_tile_inv.rows, 0, tile_shape=shape)(unp)
        assert torch.equal(recovered, W_log.T)
