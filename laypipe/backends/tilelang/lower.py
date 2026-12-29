"""TileLang Zero-Intrusion Full TIR Lowering Engine (`tilelang_lower.py`, 0 lines of TileLang C++ changes).

Automatically lowers ANY verified LayPipe `LayoutPlan` onto a naive user TileLang `PrimFunc`:
1. `wgmma_bilinear_dual`  — Marlin W8A16/W4A16 automatic dataflow (flips GEMM to RS, prunes W_s SMEM,
                            transposes static weight W_q in buffer_map + repack_fn, hoists C^T to epilogue!)
2. `gemm_transpose_dual`  — Two-GEMM `(A@B)^T = B^T@A^T` (flips GEMM1, promotes S_s -> S_f RS, flips GEMM2!)
3. `paired_contraction_k` — FP8 MLA/FlashAttention 16-token K-axis paired perm (promotes S_s -> S_f RS,
                            emits exact FloorDiv/FloorMod bit-perm in T.Parallel + PrepackHBM repack_fn!)
4. Shell copy & scope materialization (`RS` vs `SS`, `G2R` vs `G2S`, standalone `PrepackHBM` transpose)
5. Exact `T.annotate_layout` Route B1 strict `layout_map` lock-in on `tilelang_root` SBlock
"""

from __future__ import annotations

import re
from typing import Any, Callable

from laypipe.core.ir import ArchSpec, Graph, H100_SPEC, LayoutPlan
from laypipe.runtime.repack import (
    make_f2_2d_repacker,
    make_f2_axis_repacker,
    make_transpose_repacker,
)


# ---------------------------------------------------------------------------
# 1. General GF(2) Bit-Permutation -> TileLang FloorDiv/FloorMod PrimExpr & PyTorch Repacker
# ---------------------------------------------------------------------------

def f2_perm_to_tir_expr(idx_var: Any, P_rows: tuple[int, ...], c_off: int = 0) -> Any:
    """Convert a GF(2) bit-permutation (P_rows, c_off) on low `k = len(P_rows)` bits into an exact
    FloorDiv/FloorMod TVM `PrimExpr` so TileLang's `arith::Analyzer` proves thread-ownership equivalence!

    For each low bit `d` in `0..k-1`, output bit `d` gets input bit `s` (where P_rows[d] == 1<<s),
    XORed with `(c_off >> d) & 1`, preserving all high bits `idx_var // (1<<k) * (1<<k)` intact.
    """
    from tvm import tirx

    k = len(P_rows)
    if k == 0:
        return idx_var
    blk = 1 << k
    expr = tirx.floordiv(idx_var, blk) * blk
    for dst_bit, row_mask in enumerate(P_rows):
        if row_mask == 0:
            continue
        # Extract bits XORed into dst_bit (fast path for single-bit permutation, general path for multi-bit XOR)
        bit_expr = None
        bits = row_mask
        while bits:
            lsb = bits & -bits
            src_bit = lsb.bit_length() - 1
            term = tirx.floormod(tirx.floordiv(idx_var, 1 << src_bit), 2)
            bit_expr = term if bit_expr is None else tirx.floormod(bit_expr + term, 2)
            bits ^= lsb
        if (c_off >> dst_bit) & 1:
            bit_expr = tirx.floormod(bit_expr + 1, 2)
        expr = expr + bit_expr * (1 << dst_bit)
    return expr


def f2_perm_2d_to_tir_expr(
    vi: Any,
    vj: Any,
    shape: tuple[int, int],
    P_rows: tuple[int, ...],
    c_off: int = 0,
) -> tuple[Any, Any]:
    """Convert a general 2D GF(2) affine permutation `(P_rows, c_off)` on `(vi, vj)` into exact
    FloorDiv/FloorMod TVM `PrimExpr` pair `(i_new, j_new)` (innermost dim `j` at low bits `0..b_j-1`).

    Coalesces contiguous zero-offset single-bit runs from the same input coordinate into compact
    `(coord // 2^s) % 2^L * 2^d` terms so TVM's `arith::Analyzer` & `VectorizeLoop` emit optimal
    128-bit vectorized loads for ANY GF(2) matrix `P_rows`.
    """
    from tvm import tirx

    h_full, w_full = int(shape[0]), int(shape[1])
    h, w = (h_full & -h_full), (w_full & -w_full)
    bh = (h - 1).bit_length() if h > 1 else 0
    bw = (w - 1).bit_length() if w > 1 else 0
    if len(P_rows) != bh + bw:
        return vi, vj
    vi_hi = tirx.floordiv(vi, h) * h if h < h_full else None
    vi_lo = tirx.floormod(vi, h) if h < h_full else vi
    vj_hi = tirx.floordiv(vj, w) * w if w < w_full else None
    vj_lo = tirx.floormod(vj, w) if w < w_full else vj

    def _in_bit(b: int) -> Any:
        if b < bw:
            return tirx.floormod(tirx.floordiv(vj_lo, 1 << b), 2)
        return tirx.floormod(tirx.floordiv(vi_lo, 1 << (b - bw)), 2)

    def _out_bit(dst_b: int) -> Any:
        mask = P_rows[dst_b]
        expr = None
        bits = mask
        while bits:
            lsb = bits & -bits
            t = _in_bit(lsb.bit_length() - 1)
            expr = t if expr is None else tirx.floormod(expr + t, 2)
            bits ^= lsb
        if expr is None:
            expr = tirx.IntImm("int32", 0)
        if (c_off >> dst_b) & 1:
            expr = tirx.floormod(expr + 1, 2)
        return expr

    def _single_bit_info(dst_b: int) -> tuple[int, int] | None:
        mask = P_rows[dst_b]
        if mask != 0 and (mask & (mask - 1)) == 0 and ((c_off >> dst_b) & 1) == 0:
            sb = mask.bit_length() - 1
            return (0, sb) if sb < bw else (1, sb - bw)
        return None

    def _build_axis_expr(dst_start: int, n_bits: int) -> Any:
        acc: Any = tirx.IntImm("int32", 0)
        b = 0
        while b < n_bits:
            info = _single_bit_info(dst_start + b)
            if info is not None:
                ax_id, s0 = info
                run = 1
                while b + run < n_bits and _single_bit_info(dst_start + b + run) == (ax_id, s0 + run):
                    run += 1
                coord = vj_lo if ax_id == 0 else vi_lo
                ax_nb = bw if ax_id == 0 else bh
                if s0 == 0 and run == ax_nb:
                    chunk = coord
                elif s0 + run == ax_nb:
                    chunk = tirx.floordiv(coord, 1 << s0)
                elif s0 == 0:
                    chunk = tirx.floormod(coord, 1 << run)
                else:
                    chunk = tirx.floormod(tirx.floordiv(coord, 1 << s0), 1 << run)
                term = chunk if b == 0 else chunk * (1 << b)
                acc = term if (isinstance(acc, tirx.IntImm) and int(acc.value) == 0) else (acc + term)
                b += run
            else:
                ob = _out_bit(dst_start + b)
                term = ob if b == 0 else ob * (1 << b)
                acc = term if (isinstance(acc, tirx.IntImm) and int(acc.value) == 0) else (acc + term)
                b += 1
        return acc

    i_out = _build_axis_expr(bw, bh)
    j_out = _build_axis_expr(0, bw)
    if vi_hi is not None:
        i_out = vi_hi + i_out
    if vj_hi is not None:
        j_out = vj_hi + j_out
    return i_out, j_out


def f2_smem_to_tl_layout(
    buf: Any,
    smem_map: Any | None,
    swizzle: tuple[int, int, int] | None,
    elem_bits: int,
    *,
    is_wgmma_operand: bool = False,
    is_tma_copy: bool = False,
) -> Any:
    """B1 Exact Translator: LayPipe SMEM `(smem_map, swizzle=(B, M, S))` -> TileLang `T.Layout`.

    - Canonical TMA/WGMMA swizzles (`smem_map == I` and TMA/WGMMA operand or `S <= max(B, 3)`) emit
      TileLang's structural-equal `make_{full,half,quarter}_bank_swizzled_layout` / `make_linear_layout`
      so `DetectSwizzleMode()` encodes valid Hopper TensorMap / WGMMA descriptors.
    - Non-identity `smem_map` or non-canonical shift `S > B` (non-WGMMA, non-TMA SMEM) emits an exact
      GF(2) `T.Layout(shape, forward_fn)` using FloorDiv/FloorMod/XOR.
    """
    from tvm import tirx
    from tilelang.layout import Layout as TLLayout, swizzle as tl_sw

    shape = [int(_as_int(d, 1)) for d in buf.shape]
    b_bits, m_base, s_shift = swizzle if swizzle is not None else (0, 3, 3)
    is_id_map = smem_map is None or smem_map.is_identity()

    # Path 1: Canonical TMA/WGMMA hardware Swizzle (matches TileLang `DetectSwizzleMode` via StructuralEqual!)
    if is_id_map and (is_wgmma_operand or is_tma_copy or s_shift <= max(b_bits, 3)):
        vec = max(1, 128 // max(8, elem_bits))
        continuous = shape[-1]
        stride = 1
        for d in shape[:-1]:
            stride *= d
        stride_ok = (stride == 4) or (stride % 8 == 0)

        # WGMMA operands reject SwizzleMode::None when MergeSwizzleLayouts runs against GemmWGMMA;
        # for TMA-copied swizzled buffers (`is_tma_copy and eff_b >= 1`), promote to the widest hardware
        # TMA swizzle box (128B > 64B > 32B) so Hopper TensorMap issues a single box per row-width instead
        # of splitting 128B rows into 2x 64B TMA boxes while remaining strictly bank-conflict-free!
        eff_b = b_bits
        if ((is_wgmma_operand and eff_b == 0) or (is_tma_copy and eff_b >= 1)) and stride_ok and continuous % (vec * 2) == 0:
            if continuous % (vec * 8) == 0:
                eff_b = max(eff_b, 3)
            elif continuous % (vec * 4) == 0:
                eff_b = max(eff_b, 2)
            else:
                eff_b = max(eff_b, 1)

        if stride_ok and eff_b >= 3 and continuous % (vec * 8) == 0:
            return tl_sw.make_full_bank_swizzled_layout(buf)
        if stride_ok and eff_b >= 2 and continuous % (vec * 4) == 0:
            return tl_sw.make_half_bank_swizzled_layout(buf)
        if stride_ok and eff_b >= 1 and continuous % (vec * 2) == 0:
            return tl_sw.make_quarter_bank_swizzled_layout(buf)
        return tl_sw.make_linear_layout(buf)

    # Path 2: General exact GF(2) `smem_map` + `(B, M, S)` XOR Swizzle via `T.Layout(shape, forward_fn)`
    slices: list[tuple[int, int]] = []
    cur = 0
    for d in reversed(shape):
        nb = (d - 1).bit_length() if d > 1 else 0
        slices.append((cur, nb))
        cur += nb
    slices.reverse()
    total_bits = cur

    def _fwd(*coords: Any) -> Any:
        def _in_bit(bit_i: int) -> Any:
            for ax, (st, nb) in enumerate(slices):
                if st <= bit_i < st + nb:
                    return tirx.floormod(tirx.floordiv(coords[ax], 1 << (bit_i - st)), 2)
            return tirx.IntImm("int32", 0)

        # Apply smem_map if non-identity, then XOR swizzle bits [m_base..m_base+b_bits) with [m_base+s_shift..)
        addr_bits: list[Any] = []
        for out_b in range(total_bits):
            if is_id_map:
                b_expr = _in_bit(out_b)
            else:
                mask = smem_map.rows[out_b]
                b_expr = None
                bits = mask
                while bits:
                    lsb = bits & -bits
                    t = _in_bit(lsb.bit_length() - 1)
                    b_expr = t if b_expr is None else tirx.floormod(b_expr + t, 2)
                    bits ^= lsb
                if b_expr is None:
                    b_expr = tirx.IntImm("int32", 0)
            addr_bits.append(b_expr)

        lin = tirx.IntImm("int32", 0)
        for out_b in range(total_bits):
            be = addr_bits[out_b]
            if b_bits > 0 and m_base <= out_b < m_base + b_bits and (out_b + s_shift) < total_bits:
                be = tirx.floormod(be + addr_bits[out_b + s_shift], 2)
            lin = lin + be * (1 << out_b)
        return lin

    return TLLayout(shape, _fwd)


def f2_reg_to_tl_fragment(
    shape: tuple[int, ...],
    lp_layout: Any,
    *,
    role: str = "generic",
    elem_bits: int = 16,
) -> Any | None:
    """B1 Exact Translator: LayPipe GF(2) `Layout(M, b, dims)` -> TileLang `T.Fragment`.

    Computes the exact GF(2) inverse `(i_0, i_1, ...) -> (thread_id, local_idx)` (with `replicate`
    for broadcast kernel columns like 1D `m_max`/`S_f`). For WGMMA roles (`wgmma_a`/`wgmma_c`),
    applies the zero-cost intra-thread `F0` PTX `m16n8` register ordering so `Fragment.is_equal`
    matches `TensorCoreIntrinEmitter` bit-for-bit!
    """
    from tvm import tirx
    from tilelang.layout import Fragment as TLFragment
    from laypipe.core.f2_core import from_cols_f2, invert_f2

    dims_int = [int(_as_int(d, 1)) for d in shape]
    if any(d <= 0 for d in dims_int):
        return None
    atom_dims = [d & -d for d in dims_int]
    reps = [d // a for d, a in zip(dims_int, atom_dims)]
    if any(r > 1 and a < 8 for a, r in zip(atom_dims, reps)):
        return None
    # On 2D WGMMA-C with M > 64 and repeat_N > 1, outer M-warpgroup slices interleave outside repeat_N
    if len(dims_int) == 2 and role == "wgmma_c" and dims_int[0] > 64 and reps[1] > 1:
        return None
    slices: list[tuple[int, int]] = []
    cur = 0
    for d in reversed(atom_dims):
        nb = (d - 1).bit_length() if d > 1 else 0
        slices.append((cur, nb))
        cur += nb
    slices.reverse()
    total_bits = cur
    if lp_layout.M.n_rows != total_bits:
        return None

    n_slot, n_reg, n_lane, n_warp = lp_layout.dims
    n_f0 = n_slot + n_reg
    n_thr = n_lane + n_warp

    # Separate active (non-zero) columns from replicated zero columns in thread space
    active_cols: list[int] = []
    rep_thr_bits: list[int] = []
    for c in range(lp_layout.M.n_cols):
        if lp_layout.M.col(c) != 0:
            active_cols.append(c)
        elif c >= n_f0:
            rep_thr_bits.append(c - n_f0)
    if len(active_cols) != total_bits:
        return None

    M_act = from_cols_f2([lp_layout.M.col(c) for c in active_cols], total_bits)
    M_inv = invert_f2(M_act)
    if M_inv is None:
        return None

    col_to_inv_row = {orig_c: inv_r for inv_r, orig_c in enumerate(active_cols)}
    active_f0_cols = [c for c in active_cols if c < n_f0]

    # Zero-cost intra-thread F0 ordering to match NVIDIA PTX / TileLang m16n8 WGMMA register layout!
    if len(dims_int) == 2 and role in ("wgmma_a", "wgmma_c"):
        from laypipe.core.f2_core import ptx_mma_f0_sort_key

        col_nb = slices[1][1]
        active_f0_cols = sorted(
            active_f0_cols,
            key=lambda orig_c: ptx_mma_f0_sort_key(lp_layout.M.col(orig_c), col_nb, orig_c, elem_bits, role=role),
        )

    rep_factor = 1 << len(rep_thr_bits)

    def _bit_expr(vars_list: tuple[Any, ...], log_bit: int) -> Any:
        for ax, (st, nb) in enumerate(slices):
            if st <= log_bit < st + nb:
                return tirx.floormod(tirx.floordiv(vars_list[ax], 1 << (log_bit - st)), 2)
        return tirx.IntImm("int32", 0)

    def _inv_row_expr(vars_list: tuple[Any, ...], inv_r: int) -> Any:
        mask = M_inv.rows[inv_r]
        expr = None
        bits = mask
        while bits:
            lsb = bits & -bits
            t = _bit_expr(vars_list, lsb.bit_length() - 1)
            expr = t if expr is None else tirx.floormod(expr + t, 2)
            bits ^= lsb
        if expr is None:
            expr = tirx.IntImm("int32", 0)
        if ((mask & lp_layout.b).bit_count() & 1):
            expr = tirx.floormod(expr + 1, 2)
        return expr

    atom_local = 1 << len(active_f0_cols)

    def _fwd(*args: Any) -> tuple[Any, Any]:
        if rep_factor > 1:
            vars_list = args[:-1]
            rep_v = args[-1].var if hasattr(args[-1], "var") else args[-1]
        else:
            vars_list = args
            rep_v = None

        inner_vars = tuple(
            tirx.floormod(v, a) if r > 1 else v
            for v, a, r in zip(vars_list, atom_dims, reps)
        )
        idx_expr = tirx.IntImm("int32", 0)
        for out_b, orig_c in enumerate(active_f0_cols):
            idx_expr = idx_expr + _inv_row_expr(inner_vars, col_to_inv_row[orig_c]) * (1 << out_b)

        if any(r > 1 for r in reps):
            if len(dims_int) == 2 and role == "wgmma_a" and reps[0] > 1 and reps[1] == 1:
                # WGMMA-A (`M = rep_0 * 64, K = k_steps * k_atom`): outer K-steps sit OUTSIDE `rep_0` M-strips!
                col_nb = slices[1][1]
                k_atom_bits = max(1, (256 // max(8, elem_bits)).bit_length() - 1)
                low_f0 = [
                    c for c in active_f0_cols
                    if (lp_layout.M.col(c) >> col_nb) != 0 or ((lp_layout.M.col(c) & ((1 << col_nb) - 1)).bit_length() - 1) < k_atom_bits
                ]
                hi_f0 = [c for c in active_f0_cols if c not in low_f0]
                low_expr = tirx.IntImm("int32", 0)
                for ob, oc in enumerate(low_f0):
                    low_expr = low_expr + _inv_row_expr(inner_vars, col_to_inv_row[oc]) * (1 << ob)
                hi_expr = tirx.IntImm("int32", 0)
                for ob, oc in enumerate(hi_f0):
                    hi_expr = hi_expr + _inv_row_expr(inner_vars, col_to_inv_row[oc]) * (1 << ob)
                low_sz = 1 << len(low_f0)
                outer_m = tirx.floordiv(vars_list[0], atom_dims[0])
                idx_expr = hi_expr * (reps[0] * low_sz) + outer_m * low_sz + low_expr
            else:
                rep_lin: Any = tirx.IntImm("int32", 0)
                rep_stride = 1
                for ax in range(len(dims_int) - 1, -1, -1):
                    if reps[ax] > 1:
                        outer_v = tirx.floordiv(vars_list[ax], atom_dims[ax])
                        term = outer_v if rep_stride == 1 else outer_v * rep_stride
                        rep_lin = term if (isinstance(rep_lin, tirx.IntImm) and int(rep_lin.value) == 0) else (rep_lin + term)
                        rep_stride *= reps[ax]
                idx_expr = rep_lin * atom_local + idx_expr

        thr_expr = tirx.IntImm("int32", 0)
        for t_bit in range(n_thr):
            orig_c = n_f0 + t_bit
            if orig_c in col_to_inv_row:
                bit_e = _inv_row_expr(inner_vars, col_to_inv_row[orig_c])
            elif t_bit in rep_thr_bits and rep_v is not None:
                r_idx = rep_thr_bits.index(t_bit)
                bit_e = tirx.floormod(tirx.floordiv(rep_v, 1 << r_idx), 2)
            else:
                continue
            thr_expr = thr_expr + bit_e * (1 << t_bit)
        return thr_expr, idx_expr

    return TLFragment(dims_int, forward_fn=_fwd, replicate=rep_factor)


def _build_ampere_mma_fragment(
    shape: tuple[int, int],
    role: str,
    m_warp: int,
    n_warp: int,
    elem_bits: int,
    *,
    transposed: bool = False,
) -> Any | None:
    """Build exact TileLang `T.Fragment` matching `mma_macro_generator.TensorCoreIntrinEmitter` on SM80."""
    from tvm import tirx
    from tilelang.layout import Fragment as TLFragment

    d0, d1 = int(shape[0]), int(shape[1])
    if role == "mma_c":
        if d0 % (m_warp * 16) != 0 or d1 % (n_warp * 8) != 0:
            return None
        micro_x = 16
        micro_y = 16 if (d1 // n_warp) % 16 == 0 else 8
        warp_rows = (d0 // m_warp) // micro_x
        warp_cols = (d1 // n_warp) // micro_y
        local_out = (micro_x * micro_y) // 32

        def _fwd_c(i: Any, j: Any) -> tuple[Any, Any]:
            block_i = tirx.floordiv(tirx.floordiv(i, micro_x), warp_rows)
            block_j = tirx.floordiv(tirx.floordiv(j, micro_y), warp_cols)
            wi = tirx.floormod(tirx.floordiv(i, micro_x), warp_rows)
            wj = tirx.floormod(tirx.floordiv(j, micro_y), warp_cols)
            mi = tirx.floormod(i, micro_x)
            mj = tirx.floormod(j, micro_y)
            lane = tirx.floormod(mi, 8) * 4 + tirx.floordiv(tirx.floormod(mj, 8), 2)
            lid = tirx.floordiv(mj, 8) * 4 + tirx.floordiv(mi, 8) * 2 + tirx.floormod(mj, 2)
            thr = block_j * (m_warp * 32) + block_i * 32 + lane
            idx = wi * (warp_cols * local_out) + wj * local_out + lid
            return thr, idx

        return TLFragment([d0, d1], forward_fn=_fwd_c, replicate=1)

    if role not in ("mma_a", "mma_b") or elem_bits not in (8, 16, 32):
        return None
    is_a = (role == "mma_a")
    is_sr = (is_a and not transposed) or ((not is_a) and transposed)
    s_dim, r_dim = (d0, d1) if is_sr else (d1, d0)
    block_s = m_warp if is_a else n_warp
    rep_factor = n_warp if is_a else m_warp
    micro_r = 256 // elem_bits
    if is_a:
        micro_s = 16
    else:
        if s_dim % (block_s * 8) != 0:
            return None
        micro_s = 16 if (s_dim // block_s) % 16 == 0 else 8
    if s_dim % (block_s * micro_s) != 0 or r_dim % micro_r != 0:
        return None
    warp_s = (s_dim // block_s) // micro_s
    warp_r = r_dim // micro_r
    local_sz = (micro_s * micro_r) // 32

    def _fwd_ab(*args: Any) -> tuple[Any, Any]:
        if rep_factor > 1:
            i, j, rep_a = args[0], args[1], args[2]
            rep_v = rep_a.var if hasattr(rep_a, "var") else rep_a
        else:
            i, j = args[0], args[1]
            rep_v = tirx.IntImm("int32", 0)
        s_idx, r_idx = (i, j) if is_sr else (j, i)
        bs_i = tirx.floordiv(tirx.floordiv(s_idx, micro_s), warp_s)
        ws_i = tirx.floormod(tirx.floordiv(s_idx, micro_s), warp_s)
        ms = tirx.floormod(s_idx, micro_s)
        wr_i = tirx.floordiv(r_idx, micro_r)
        mr = tirx.floormod(r_idx, micro_r)
        if elem_bits == 16:
            lane = tirx.floormod(ms, 8) * 4 + tirx.floordiv(tirx.floormod(mr, 8), 2)
            if is_a:
                lid = tirx.floordiv(mr, 8) * 4 + tirx.floordiv(ms, 8) * 2 + tirx.floormod(mr, 2)
            else:
                lid = tirx.floordiv(ms, 8) * 4 + tirx.floordiv(mr, 8) * 2 + tirx.floormod(mr, 2)
        elif elem_bits == 8:
            lane = tirx.floormod(ms, 8) * 4 + tirx.floordiv(tirx.floormod(mr, 16), 4)
            if is_a:
                lid = tirx.floordiv(mr, 16) * 8 + tirx.floordiv(ms, 8) * 4 + tirx.floormod(mr, 4)
            else:
                lid = tirx.floordiv(ms, 8) * 8 + tirx.floordiv(mr, 16) * 4 + tirx.floormod(mr, 4)
        else:  # 32-bit TF32/FP32
            lane = tirx.floormod(ms, 8) * 4 + tirx.floormod(mr, 4)
            if is_a:
                lid = tirx.floordiv(mr, 4) * 2 + tirx.floordiv(ms, 8)
            else:
                lid = tirx.floordiv(ms, 8) * 2 + tirx.floordiv(mr, 4)
        if is_a:
            thr = rep_v * (m_warp * 32) + bs_i * 32 + lane
        else:
            thr = bs_i * (m_warp * 32) + rep_v * 32 + lane
        idx = (wr_i * warp_s + ws_i) * local_sz + lid
        return thr, idx

    return TLFragment([d0, d1], forward_fn=_fwd_ab, replicate=rep_factor)


def _build_amd_mfma_fragment(
    shape: tuple[int, int],
    role: str,
    m_warp: int,
    n_warp: int,
    elem_bits: int,
    arch: ArchSpec | None = None,
    *,
    transposed: bool = False,
) -> Any | None:
    """Exact Route B1 Fragment builder for AMD CDNA2 (`MI250_SPEC`, gfx90a) wave64 16x16 MFMA.

    Matches TileLang ROCm `MatrixCoreIntrinEmitter` (`mfma_macro_generator.py` L600-770) for:
    - `v_mfma_f32_16x16x16f16` / `v_mfma_f32_16x16x16bf16_1k` (`elem_bits=16`, `k_atom=16`, `local_sz=4`)
    - `v_mfma_i32_16x16x16i8` (`elem_bits=8`, CDNA2 `k_atom=16`, `local_sz=4`)
    - `v_mfma_f32_16x16x4f32` (`elem_bits=32`, `k_atom=4`, `local_sz=1`)
    Uses `warp_size=64`, `is_m_first=False` (`thread = warp_n * (m_warp * 64) + warp_m * 64 + lane`).
    """
    from tvm import tirx
    from tilelang.layout import Fragment as TLFragment

    d0, d1 = int(shape[0]), int(shape[1])
    if d0 <= 0 or d1 <= 0 or m_warp <= 0 or n_warp <= 0:
        return None
    m_atom, n_atom = 16, 16
    warp_size = 64

    if role == "mma_c":
        if d0 % (m_warp * m_atom) != 0 or d1 % (n_warp * n_atom) != 0:
            return None
        warp_rows = (d0 // m_warp) // m_atom
        warp_cols = (d1 // n_warp) // n_atom
        local_sz = 4  # (16 * 16) // 64

        def _fwd_c(i: Any, j: Any) -> tuple[Any, Any]:
            bi = tirx.floordiv(tirx.floordiv(i, m_atom), warp_rows)
            bj = tirx.floordiv(tirx.floordiv(j, n_atom), warp_cols)
            wi = tirx.floormod(tirx.floordiv(i, m_atom), warp_rows)
            wj = tirx.floormod(tirx.floordiv(j, n_atom), warp_cols)
            mi = tirx.floormod(i, m_atom)
            mj = tirx.floormod(j, n_atom)
            # Inverse of `thread_id_shared_access_64x4_to_16x16_layout_C_n_m`:
            # i = lane % 16, j = (lane // 16) * 4 + lid -> lane = i + 16 * (j // 4), lid = j % 4
            lane = mi + tirx.floordiv(mj, 4) * 16
            lid = tirx.floormod(mj, 4)
            thr = bj * (m_warp * warp_size) + bi * warp_size + lane
            idx = (wi * warp_cols + wj) * local_sz + lid
            return thr, idx

        return TLFragment([d0, d1], forward_fn=_fwd_c)

    if role not in ("mma_a", "mma_b"):
        return None

    is_a = (role == "mma_a")
    if elem_bits == 32:
        k_atom, local_sz = 4, 1
    elif elem_bits == 16:
        k_atom, local_sz = 16, 4
    elif elem_bits == 8:
        atom_name = getattr(getattr(arch, "mma_atom", None), "name", "")
        k_atom = 16 if atom_name == "amd_mfma_cdna2_16x16" else 32
        local_sz = (16 * k_atom) // warp_size
    else:
        return None

    is_sr = (is_a and not transposed) or ((not is_a) and transposed)
    s_dim, r_dim = (d0, d1) if is_sr else (d1, d0)
    block_s = m_warp if is_a else n_warp
    rep_factor = n_warp if is_a else m_warp
    if s_dim % (block_s * 16) != 0 or r_dim % k_atom != 0:
        return None
    warp_s = (s_dim // block_s) // 16
    warp_r = r_dim // k_atom

    def _fwd_ab(i: Any, j: Any, rep_v: Any = 0) -> tuple[Any, Any]:
        s_c, r_c = (i, j) if is_sr else (j, i)
        bs_i = tirx.floordiv(tirx.floordiv(s_c, 16), warp_s)
        ws_i = tirx.floormod(tirx.floordiv(s_c, 16), warp_s)
        wr_i = tirx.floordiv(r_c, k_atom)
        ms = tirx.floormod(s_c, 16)
        mr = tirx.floormod(r_c, k_atom)
        lane = ms + tirx.floordiv(mr, local_sz) * 16
        lid = tirx.floormod(mr, local_sz)
        if is_a:
            # A: repeat([m_warp, 1], thread).replicate(n_warp)
            thr = rep_v * (m_warp * warp_size) + bs_i * warp_size + lane
        else:
            # B: replicate(m_warp).repeat([n_warp, 1], thread)
            thr = bs_i * (m_warp * warp_size) + rep_v * warp_size + lane
        # Both `is_sr` (`[warp_s, warp_r], lower_dim_first=False`) and `not is_sr`
        # (`[warp_r, warp_s], lower_dim_first=True`) iterate `wr_i` outer and `ws_i` inner!
        idx = (wr_i * warp_s + ws_i) * local_sz + lid
        return thr, idx

    return TLFragment([d0, d1], forward_fn=_fwd_ab, replicate=rep_factor)


def _tir_dtype_bits(dtype_str: str) -> int:
    """Parse exact element bitwidth from any TVM/TileLang dtype string (e.g. `float16`, `float8_e4m3`, `int4`, `uint2`)."""
    s = dtype_str.lower()
    if "e4m3" in s or "e5m2" in s:
        return 8
    if "e2m1" in s:
        return 4
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else 16


# ---------------------------------------------------------------------------
# 2. Low-level TVM/TileLang TIR Helpers (zero external dependencies)
# ---------------------------------------------------------------------------

def _as_int(expr: Any, default: int = 0) -> int:
    if isinstance(expr, int):
        return expr
    v = getattr(expr, "value", None)
    if isinstance(v, (int, bool)):
        return int(v)
    return default


def _region_buf_name(region_call: Any) -> str | None:
    from tvm import tirx

    if isinstance(region_call, tirx.Call) and str(region_call.op.name) in ("tl.tileop.region", "tl.region"):
        if region_call.args and isinstance(region_call.args[0], tirx.BufferLoad):
            return str(region_call.args[0].buffer.name)
    return None


def _make_region(buf: Any, access_mask: int, indices: list[Any], extents: list[Any]) -> Any:
    from tvm import tirx

    return tirx.Call(
        "handle",
        tirx.op.Op.get("tl.region"),
        [tirx.BufferLoad(buf, indices), tirx.IntImm("int32", access_mask), *extents],
    )


def _make_full_region(buf: Any, access_mask: int) -> Any:
    from tvm import tirx

    zeros = [tirx.IntImm("int32", 0) for _ in buf.shape]
    return _make_region(buf, access_mask, zeros, list(buf.shape))


def _decl_buffer_like(old_buf: Any, *, shape: tuple[int, ...] | None = None, scope: str | None = None, dtype: str | None = None) -> Any:
    from tvm import tirx

    new_shape = list(shape) if shape is not None else list(old_buf.shape)
    new_scope = scope if scope is not None else str(old_buf.scope())
    new_dtype = dtype if dtype is not None else str(old_buf.dtype)
    return tirx.decl_buffer(
        shape=[tirx.IntImm("int32", _as_int(d, 1)) for d in new_shape],
        dtype=new_dtype,
        name=str(old_buf.name),
        scope=new_scope,
    )


def has_inloop_global_to_frag_copy(prim_func: Any) -> bool:
    """Detect in-loop 2D `T.copy(global, local.fragment)` (G2R), which is unsound under TileLang TMA WarpSpecialize.

    1D/0D scalar scale loads (e.g. Marlin groupwise `S[k//G, n]` or DeepSeek-V3 blockwise `Sa`/`Sb`)
    bypass TMA safely and do NOT inhibit WarpSpecialize.
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    found = [False]
    g_names = {str(b.name) for b in prim_func.buffer_map.values()}

    def _visit_for(loop_body: Any) -> None:
        def _v(node: Any) -> None:
            if isinstance(node, tirx.Call) and str(node.op.name) in ("tl.tileop.copy", "tl.copy") and len(node.args) >= 2:
                a0, a1 = node.args[0], node.args[1]
                if (
                    isinstance(a0, tirx.Call) and a0.args and isinstance(a0.args[0], tirx.BufferLoad)
                    and isinstance(a1, tirx.Call) and a1.args and isinstance(a1.args[0], tirx.BufferLoad)
                ):
                    if (
                        str(a0.args[0].buffer.name) in g_names
                        and "fragment" in str(a1.args[0].buffer.scope())
                        and len(a1.args[0].buffer.shape) >= 2
                    ):
                        found[0] = True

        post_order_visit(loop_body, _v)

    def _outer(node: Any) -> None:
        if isinstance(node, tirx.For) and node.annotations and "num_stages" in node.annotations:
            _visit_for(node.body)

    post_order_visit(prim_func.body, _outer)
    return found[0]


def _find_root_sblock(func: Any) -> Any | None:
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    found = []

    def _visit(node: Any) -> None:
        if isinstance(node, tirx.SBlock) and str(node.name_hint) == "tilelang_root":
            found.append(node)

    post_order_visit(func.body, _visit)
    return found[0] if found else None


def _rebuild_prim_func(
    func: Any,
    *,
    new_body: Any | None = None,
    new_buffer_map: dict[Any, Any] | None = None,
) -> Any:
    from tvm import tirx

    return tirx.PrimFunc(
        params=func.params,
        body=new_body if new_body is not None else func.body,
        ret_type=func.ret_type,
        buffer_map=new_buffer_map if new_buffer_map is not None else func.buffer_map,
        attrs=func.attrs,
        span=func.span,
    )


def _update_root_sblock(
    func: Any,
    *,
    new_alloc_buffers: list[Any] | None = None,
    new_root_body: Any | None = None,
    extra_annotations: dict[str, Any] | None = None,
) -> Any:
    """Replace `tilelang_root` SBlock's alloc_buffers / body / annotations cleanly via ir_transform."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    def _post(node: Any) -> Any:
        if isinstance(node, tirx.SBlock) and str(node.name_hint) == "tilelang_root":
            anns = dict(node.annotations) if node.annotations else {}
            if extra_annotations:
                anns.update(extra_annotations)
            return tirx.SBlock(
                iter_vars=node.iter_vars,
                reads=node.reads,
                writes=node.writes,
                name_hint=node.name_hint,
                body=new_root_body if new_root_body is not None else node.body,
                init=node.init,
                alloc_buffers=new_alloc_buffers if new_alloc_buffers is not None else node.alloc_buffers,
                match_buffers=node.match_buffers,
                annotations=anns,
            )
        return None

    new_body = ir_transform(func.body, None, _post, ["tirx.SBlock"])
    return _rebuild_prim_func(func, new_body=new_body)


def _collect_used_buffer_names(stmt: Any) -> set[str]:
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    used: set[str] = set()

    def _v(n: Any) -> None:
        if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)):
            used.add(str(n.buffer.name))

    post_order_visit(stmt, _v)
    return used


def _replace_buffers_in_stmt(stmt: Any, buf_map: dict[str, Any]) -> Any:
    """Rebind all BufferLoad / BufferStore / region references for buffer names in `buf_map`."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    if not buf_map:
        return stmt

    def _post(node: Any) -> Any:
        if isinstance(node, tirx.BufferLoad):
            bn = str(node.buffer.name)
            if bn in buf_map:
                return tirx.BufferLoad(buf_map[bn], node.indices, node.predicate)
        elif isinstance(node, tirx.BufferStore):
            bn = str(node.buffer.name)
            if bn in buf_map:
                return tirx.BufferStore(buf_map[bn], node.value, node.indices, node.predicate)
        return None

    return ir_transform(stmt, None, _post, ["tirx.BufferLoad", "tirx.BufferStore"])


def _is_noop_stmt(stmt: Any) -> bool:
    from tvm import tirx

    return isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.IntImm) and int(stmt.value.value) == 0


def _clean_seq(stmts: list[Any]) -> Any:
    from tvm import tirx

    live = [s for s in stmts if not _is_noop_stmt(s)]
    if not live:
        return tirx.Evaluate(0)
    return live[0] if len(live) == 1 else tirx.SeqStmt(live)


# ---------------------------------------------------------------------------
# 3. Rewrite 1: `wgmma_bilinear_dual` (Automatic Marlin W8A16/W4A16 Lowering!)
# ---------------------------------------------------------------------------

def _lower_wgmma_bilinear_dual(
    func: Any,
    graph: Graph,
    rw: dict[str, Any],
    layout_plan: LayoutPlan,
    repack_fns: dict[str, Callable[[Any], Any]],
    arch: ArchSpec = H100_SPEC,
    transposed_bufs: set[str] | None = None,
    linear_smem_bufs: set[str] | None = None,
    frag_alias_pairs: list[tuple[str, str]] | None = None,
) -> Any:
    """Automatically transform naive `X @ (cast(W_q) * Scale)` PrimFunc into Marlin WGMMA-RS dual:
    - Transposes + intra-tile 128-bit PrepackHBM packs static weight `W_q: (K, N) -> (N, K)`
    - Flips upstream `Wq_buf`, `W_f`, `T.Parallel`, and `C_f` shapes to `(BN, BK)` / `(BN, BM)`
    - Splits 8-bit `Wq_s -> Wq_f` (`ld.shared.v4` 128-bit!) + register-only `Cast * Scale -> W_f`
    - Eliminates `W_s` SMEM shell & `T.copy(W_f, W_s)` (0 in-loop W_s SMEM!)
    - Flips `T.gemm(X_s, W_s, C_f)` -> `T.gemm(W_f, X_s, CT_f, False, not trans_A, N, M, K, policy=FullRow)`
    - Hoists `C^T` transpose once into epilogue `C_s[i, j] = Cast(CT_f[j, i])`!
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform, post_order_visit

    root = _find_root_sblock(func)
    if root is None:
        return func

    op_id = rw["op_id"]
    gemm_node = graph.nodes[op_id]
    c_buf_name = gemm_node.attrs.get("dst_buffer", "")
    lhs_e = graph.edges[rw["orig_lhs_edge"]]
    rhs_e = graph.edges[rw["orig_rhs_edge"]]
    a_buf_name = lhs_e.buffer_name
    b_buf_name = rhs_e.buffer_name  # e.g., "W_s" or "W_f"

    allocs_by_name = {str(b.name): b for b in root.alloc_buffers}
    if c_buf_name not in allocs_by_name:
        return func

    # Check if b_buf_name came from a non-WAR folded copy `W_f -> W_s`!
    folded_copies = graph.attrs.get("folded_copies", ())
    shell_src_name = b_buf_name
    drop_shell_copy: tuple[str, str] | None = None
    for fc in folded_copies:
        if fc["dst_buf"] == b_buf_name and not fc["has_war_overwrite"]:
            shell_src_name = fc["src_buf"]
            drop_shell_copy = (shell_src_name, b_buf_name)
            break

    # Trace upstream buffer chain feeding `shell_src_name` back to the prepacked static_weight Load!
    repack_load_names = {rp["tensor_name"] for rp in layout_plan.repacks}
    transposed_onchip_bufs: set[str] = {shell_src_name}
    repack_global_name: str | None = None
    repack_load_nid: int | None = None
    wq_buf_name: str | None = None

    # Walk upstream nodes from rhs_e.src_op in `graph` to collect all 2D buffers on the weight dequant chain
    stack = [rhs_e.src_op]
    seen_n: set[int] = set()
    while stack:
        nid = stack.pop()
        if nid in seen_n:
            continue
        seen_n.add(nid)
        n = graph.nodes[nid]
        if n.kind == "load" and n.hbm_boundary is not None:
            tname = n.hbm_boundary.tensor_name
            if tname in repack_load_names and len(n.shape) == 2:
                repack_global_name = tname
                repack_load_nid = nid
                orig_dst = n.attrs.get("orig_dst_buf", "")
                if orig_dst:
                    wq_buf_name = orig_dst
                    transposed_onchip_bufs.add(orig_dst)
        elif n.kind in ("elem", "cast"):
            db = n.attrs.get("dst_buffer") or n.attrs.get("orig_dst_buf", "")
            if db and len(n.shape) == 2:
                transposed_onchip_bufs.add(db)
            for ie in graph.in_edges(nid):
                if graph.nodes[ie.src_op].kind != "broadcast":
                    stack.append(ie.src_op)

    # Derive general GF(2) intra-tile 128b/256b PrepackHBM spec directly from target WGMMA-RS Layout
    # (works identically for ANY low-precision weight width: W8A16, W4A16, W2A16, W4A8, arbitrary pow2 tiles!).
    pack_spec = None
    wq_frag_buf: Any = None
    if (
        repack_global_name is not None
        and wq_buf_name is not None
        and wq_buf_name in allocs_by_name
        and wq_buf_name != shell_src_name
        and "shared" in str(allocs_by_name[wq_buf_name].scope())
        and shell_src_name in allocs_by_name
        and repack_load_nid is not None
    ):
        src_bits = _tir_dtype_bits(str(allocs_by_name[wq_buf_name].dtype))
        mma_bits = _tir_dtype_bits(str(allocs_by_name[shell_src_name].dtype))
        wq_out_es = graph.out_edges(repack_load_nid)
        wq_stays_shared = all(
            (e.id not in layout_plan.contracts) or (layout_plan.contracts[e.id].scope == "shared")
            for e in wq_out_es
        )
        old_wq = allocs_by_name[wq_buf_name]
        bn_i, bk_i = _as_int(old_wq.shape[1], 0), _as_int(old_wq.shape[0], 0)
        if wq_stays_shared and 0 < src_bits < mma_bits and bn_i > 0 and bk_i > 0:
            from laypipe.core.f2_core import derive_intra_tile_pack_matrix
            from laypipe.core.infer import _cta_warp_bits, _mma_rowcol_layout

            n_warp = _cta_warp_bits(graph, arch)
            L_tgt = _mma_rowcol_layout(
                (bn_i, bk_i), mma_bits, n_warp,
                is_fp8_wgmma_a=(mma_bits == 8 and arch.mma_isa == "wgmma"),
            )
            pack_spec = derive_intra_tile_pack_matrix(
                L_tgt, (bn_i, bk_i), src_bits, mma_elem_bits=mma_bits, role="wgmma_a",
            )
    use_128b_intratile = pack_spec is not None

    # 1. If weight is prepacked in HBM, transpose its global buffer + register repack_fn;
    #    otherwise (dynamic/non-prepacked weight), keep HBM & Wq buffer un-transposed and transpose in T.Parallel!
    new_buffer_map = dict(func.buffer_map)
    new_global_buf = None
    buf_rebind: dict[str, Any] = {}
    if repack_global_name is not None:
        for p_var, g_buf in func.buffer_map.items():
            if str(g_buf.name) == repack_global_name and len(g_buf.shape) >= 2:
                orig_last_dim = _as_int(g_buf.shape[-1], 0)
                sh = list(g_buf.shape)
                sh[-2], sh[-1] = sh[-1], sh[-2]
                new_global_buf = _decl_buffer_like(g_buf, shape=tuple(sh))
                new_buffer_map[p_var] = new_global_buf
                buf_rebind[repack_global_name] = new_global_buf
                repack_fns[repack_global_name] = (
                    make_f2_2d_repacker(
                        pack_spec.P_strip.rows, 0,
                        tile_shape=pack_spec.strip_shape,
                        pre_transpose=True,
                        elem_bits=pack_spec.src_elem_bits,
                        pack_subbyte=(pack_spec.src_elem_bits < 8),
                        expected_in_last_dim=(orig_last_dim if orig_last_dim > 0 else None),
                    )
                    if pack_spec is not None
                    else make_transpose_repacker(
                        elem_bits=_tir_dtype_bits(str(g_buf.dtype)),
                        expected_in_last_dim=(orig_last_dim if orig_last_dim > 0 else None),
                    )
                )
                break

    # Check if RHS buffer is ALREADY physically stored in transposed (BN, BK) layout (e.g., `transpose_B=True`,
    # `VT_s[i, j] = V_s[j, i]`). In that case, `VT_s` is ALREADY `B^T` of shape `(BN, BK)`: only its scope switches
    # to `local.fragment` (0 VT_s SMEM) without double-transposing its shape or producer loop!
    rhs_already_transposed = (rhs_e.view_perm == (1, 0))

    # 2. Build transposed on-chip buffers (`CT_f`, `W_f`, and `Wq_s/f` when prepacked, plus `Wq_f` for 128-bit vector load!)
    c_old = allocs_by_name[c_buf_name]
    c_new = _decl_buffer_like(c_old, shape=(c_old.shape[1], c_old.shape[0]), scope="local.fragment")
    buf_rebind[c_buf_name] = c_new

    for bname in sorted(transposed_onchip_bufs):
        if bname in allocs_by_name and len(allocs_by_name[bname].shape) == 2:
            ob = allocs_by_name[bname]
            sc = "local.fragment" if bname == shell_src_name else str(ob.scope())
            new_sh = (ob.shape[0], ob.shape[1]) if rhs_already_transposed else (ob.shape[1], ob.shape[0])
            buf_rebind[bname] = _decl_buffer_like(ob, shape=new_sh, scope=sc)

    if use_128b_intratile and wq_buf_name is not None:
        wq_new = buf_rebind[wq_buf_name]
        wq_frag_buf = tirx.decl_buffer(
            shape=list(wq_new.shape),
            dtype=str(wq_new.dtype),
            name=f"{wq_buf_name}_lp_f",
            scope="local.fragment",
        )
        if linear_smem_bufs is not None:
            linear_smem_bufs.add(wq_buf_name)
        if frag_alias_pairs is not None:
            frag_alias_pairs.append((str(wq_frag_buf.name), shell_src_name))

    # 3. Rewrite statements inside `root.body`!
    def _rewrite_stmt(node: Any) -> Any:
        # 3a. T.copy statements
        if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            op = str(node.value.op.name)
            args = list(node.value.args)

            if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                src_bn = _region_buf_name(args[0])
                dst_bn = _region_buf_name(args[1])

                # Delete shell copy `T.copy(W_f, W_s)` -> 0 W_s SMEM!
                if drop_shell_copy is not None and (src_bn, dst_bn) == drop_shell_copy:
                    return tirx.Evaluate(0)

                # Transpose global Load `T.copy(W_q[k*BK, bx*BN], Wq_buf)` -> `T.copy(W_q_T[bx*BN, k*BK], Wq_buf_T)`
                if new_global_buf is not None and src_bn == repack_global_name and dst_bn in transposed_onchip_bufs:
                    src_load = args[0].args[0]
                    src_mask = _as_int(args[0].args[1], 1)
                    src_exts = list(args[0].args[2:])
                    idx = list(src_load.indices)
                    idx[-2], idx[-1] = idx[-1], idx[-2]
                    src_exts[-2], src_exts[-1] = src_exts[-1], src_exts[-2]
                    new_src = _make_region(new_global_buf, src_mask, idx, src_exts)
                    new_dst = _make_full_region(buf_rebind[dst_bn], _as_int(args[1].args[1], 2))
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [new_src, new_dst, *args[2:]]))

                # Transpose internal on-chip copy between two transposed buffers (e.g. `T.copy(Wq_f, W_f)`)
                if src_bn in transposed_onchip_bufs and dst_bn in transposed_onchip_bufs:
                    new_src = _make_full_region(buf_rebind[src_bn], _as_int(args[0].args[1], 1))
                    new_dst = _make_full_region(buf_rebind[dst_bn], _as_int(args[1].args[1], 2))
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [new_src, new_dst, *args[2:]]))

                # Epilogue hoist: `T.copy(C_f, C_s)` OR direct `T.copy(C_f, Y[...])` -> transposed `T.Parallel`!
                if src_bn == c_buf_name and dst_bn is not None:
                    if dst_bn in allocs_by_name:
                        dst_buf = allocs_by_name[dst_bn]
                        bm, bn = dst_buf.shape[0], dst_buf.shape[1]
                        vi = tirx.Var("lp_i", "int32")
                        vj = tirx.Var("lp_j", "int32")
                        val: Any = tirx.BufferLoad(c_new, [vj, vi])
                        if str(c_new.dtype) != str(dst_buf.dtype):
                            val = tirx.Cast(str(dst_buf.dtype), val)
                        st = tirx.BufferStore(dst_buf, val, [vi, vj])
                        inner = tirx.For(vj, tirx.IntImm("int32", 0), bn, tirx.ForKind.PARALLEL, st)
                        return tirx.For(vi, tirx.IntImm("int32", 0), bm, tirx.ForKind.PARALLEL, inner)
                    if isinstance(args[1], tirx.Call) and args[1].args and isinstance(args[1].args[0], tirx.BufferLoad):
                        dst_load = args[1].args[0]
                        dst_buf = dst_load.buffer
                        dst_exts = list(args[1].args[2:])
                        if len(dst_exts) >= 2:
                            bm, bn = dst_exts[-2], dst_exts[-1]
                            vi = tirx.Var("lp_i", "int32")
                            vj = tirx.Var("lp_j", "int32")
                            val = tirx.BufferLoad(c_new, [vj, vi])
                            if str(c_new.dtype) != str(dst_buf.dtype):
                                val = tirx.Cast(str(dst_buf.dtype), val)
                            g_idx = list(dst_load.indices)
                            g_idx[-2] = g_idx[-2] + vi
                            g_idx[-1] = g_idx[-1] + vj
                            st = tirx.BufferStore(dst_buf, val, g_idx)
                            inner = tirx.For(vj, tirx.IntImm("int32", 0), bn, tirx.ForKind.PARALLEL, st)
                            return tirx.For(vi, tirx.IntImm("int32", 0), bm, tirx.ForKind.PARALLEL, inner)

            # 3b. `T.fill(C_f, ...)` / `T.clear(C_f)` -> update region extents to `(BN, BM)`!
            if op in ("tl.tileop.fill", "tl.fill") and len(args) >= 1:
                if _region_buf_name(args[0]) == c_buf_name:
                    new_reg = _make_full_region(c_new, _as_int(args[0].args[1], 2))
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [new_reg, *args[1:]]))

            # 3c. `T.gemm(X_s, W_s, C_f, tA, tB, M, N, K, policy, ...)` ->
            #     `T.gemm(W_f, X_s, CT_f, False, not tA, N, M, K, FullRow(1), ...)` (avoids WG replication of W_f!)
            if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 8:
                ra, rb, rc = _region_buf_name(args[0]), _region_buf_name(args[1]), _region_buf_name(args[2])
                if rc == c_buf_name and ra == a_buf_name and rb in (b_buf_name, shell_src_name):
                    tA = bool(_as_int(args[3], 0))
                    m_dim, n_dim, k_dim = args[5], args[6], args[7]
                    new_a = _make_full_region(buf_rebind[shell_src_name], _as_int(args[1].args[1], 1))
                    new_b = args[0]  # X_s unchanged!
                    new_c = _make_full_region(c_new, _as_int(args[2].args[1], 3))
                    tail = list(args[8:])
                    if tail and use_128b_intratile:
                        # GemmWarpPolicy.FullRow == 1 splits multi-warpgroup along M (W_f rows), 0 W_f duplication!
                        tail[0] = tirx.IntImm("int32", 1)
                    new_args = [
                        new_a, new_b, new_c,
                        tirx.IntImm("bool", 0),            # W_f_T is (BN, BK) -> trans_A = False!
                        tirx.IntImm("bool", int(not tA)),  # X_s is (BM, BK) -> trans_B = not tA (True)!
                        n_dim, m_dim, k_dim,
                        *tail,
                    ]
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))

        # 3d. Transpose 2D `T.Parallel(BK, BN)` writing into `transposed_onchip_bufs`
        if isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL):
            if isinstance(node.body, tirx.For) and int(node.body.kind) == int(tirx.ForKind.PARALLEL):
                outer_v, inner_v = node.loop_var, node.body.loop_var
                stores = []
                post_order_visit(node.body.body, lambda x: stores.append(x) if isinstance(x, tirx.BufferStore) else None)
                if stores and all(str(st.buffer.name) in transposed_onchip_bufs for st in stores):
                    if rhs_already_transposed:
                        def _rebind_same_shape(expr: Any) -> Any:
                            if isinstance(expr, tirx.BufferLoad) and str(expr.buffer.name) in transposed_onchip_bufs:
                                return tirx.BufferLoad(buf_rebind[str(expr.buffer.name)], expr.indices, expr.predicate)
                            if isinstance(expr, tirx.BufferStore) and str(expr.buffer.name) in transposed_onchip_bufs:
                                return tirx.BufferStore(buf_rebind[str(expr.buffer.name)], expr.value, expr.indices, expr.predicate)
                            return None

                        rebound_body = ir_transform(node.body.body, None, _rebind_same_shape, ["tirx.BufferLoad", "tirx.BufferStore"])
                        return tirx.For(
                            outer_v, node.min, node.extent, tirx.ForKind.PARALLEL,
                            tirx.For(inner_v, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, rebound_body),
                        )

                    new_i = tirx.Var(f"{outer_v.name}_t", "int32")
                    new_j = tirx.Var(f"{inner_v.name}_t", "int32")

                    def _swap_access(expr: Any) -> Any:
                        from tvm.tirx.stmt_functor import substitute

                        if isinstance(expr, tirx.BufferLoad):
                            bn = str(expr.buffer.name)
                            if use_128b_intratile and bn == wq_buf_name and wq_frag_buf is not None:
                                # Read from register fragment `Wq_f` (filled via 128-bit `ld.shared.v4` below!)
                                return tirx.BufferLoad(wq_frag_buf, [new_i, new_j], expr.predicate)
                            if bn in transposed_onchip_bufs and len(expr.indices) == 2:
                                return tirx.BufferLoad(buf_rebind[bn], [new_i, new_j], expr.predicate)
                            new_idx = [substitute(ix, {inner_v: new_i, outer_v: new_j}) for ix in expr.indices]
                            return tirx.BufferLoad(expr.buffer, new_idx, expr.predicate)
                        if isinstance(expr, tirx.BufferStore):
                            bn = str(expr.buffer.name)
                            if bn in transposed_onchip_bufs and len(expr.indices) == 2:
                                return tirx.BufferStore(buf_rebind[bn], expr.value, [new_i, new_j], expr.predicate)
                        return None

                    new_inner_body = ir_transform(node.body.body, None, _swap_access, ["tirx.BufferLoad", "tirx.BufferStore"])
                    dequant_loop = tirx.For(
                        new_i, node.body.min, node.body.extent, tirx.ForKind.PARALLEL,
                        tirx.For(new_j, node.min, node.extent, tirx.ForKind.PARALLEL, new_inner_body),
                    )
                    if pack_spec is not None and wq_buf_name is not None and wq_frag_buf is not None:
                        # Emit general 128-bit vectorized `Wq_f[i, j] = Wq_s[P_tile_inv(i, j)]` from GF(2) `P_tile_inv`!
                        pi = tirx.Var("lp_wi", "int32")
                        pj = tirx.Var("lp_wj", "int32")
                        p_row, p_col = f2_perm_2d_to_tir_expr(
                            pi, pj, (bn_i, bk_i), pack_spec.P_tile_inv.rows, 0,
                        )
                        ld_st = tirx.BufferStore(
                            wq_frag_buf, tirx.BufferLoad(buf_rebind[wq_buf_name], [p_row, p_col]), [pi, pj]
                        )
                        vec_load_loop = tirx.For(
                            pi, node.body.min, node.body.extent, tirx.ForKind.PARALLEL,
                            tirx.For(pj, node.min, node.extent, tirx.ForKind.PARALLEL, ld_st),
                        )
                        return tirx.SeqStmt([vec_load_loop, dequant_loop])
                    return dequant_loop

                # Epilogue 2D T.Parallel reading C_f[i, j] into C_s / Y -> rebind to transposed c_new[j, i]!
                c_reads = []
                post_order_visit(
                    node.body.body,
                    lambda x: c_reads.append(x) if isinstance(x, tirx.BufferLoad) and str(x.buffer.name) == c_buf_name else None,
                )
                if c_reads:
                    def _swap_c_load(expr: Any) -> Any:
                        if isinstance(expr, tirx.BufferLoad) and str(expr.buffer.name) == c_buf_name and len(expr.indices) == 2:
                            return tirx.BufferLoad(c_new, [expr.indices[1], expr.indices[0]], expr.predicate)
                        return None

                    new_epi_body = ir_transform(node.body.body, None, _swap_c_load, ["tirx.BufferLoad"])
                    inner_epi = tirx.For(inner_v, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, new_epi_body)
                    return tirx.For(outer_v, node.min, node.extent, tirx.ForKind.PARALLEL, inner_epi)

        return None

    new_root_body = ir_transform(root.body, None, _rewrite_stmt, ["tirx.Evaluate", "tirx.For"])

    def _clean_seqs(node: Any) -> Any:
        if isinstance(node, tirx.SeqStmt):
            return _clean_seq(list(node.seq))
        return None

    new_root_body = ir_transform(new_root_body, None, _clean_seqs, ["tirx.SeqStmt"])
    used_names = _collect_used_buffer_names(new_root_body)
    new_allocs = [
        buf_rebind.get(str(b.name), b)
        for b in root.alloc_buffers
        if str(b.name) in used_names
    ]
    if wq_frag_buf is not None and str(wq_frag_buf.name) in used_names:
        new_allocs.append(wq_frag_buf)
    if transposed_bufs is not None:
        transposed_bufs.add(c_buf_name)
        if not rhs_already_transposed:
            transposed_bufs.update(transposed_onchip_bufs)
            transposed_bufs.add(b_buf_name)
    func2 = _rebuild_prim_func(func, new_buffer_map=new_buffer_map)
    return _update_root_sblock(func2, new_alloc_buffers=new_allocs, new_root_body=new_root_body)


# ---------------------------------------------------------------------------
# 4. Rewrite 2: `gemm_transpose_dual` (Automatic Two-GEMM `(A@B)^T = B^T@A^T`!)
# ---------------------------------------------------------------------------

def _lower_gemm_transpose_dual(
    func: Any,
    graph: Graph,
    rw: dict[str, Any],
    transposed_bufs: set[str] | None = None,
) -> Any:
    """Automatically flip GEMM1 `(A@B)^T = B^T@A^T`, promote inter-GEMM `S_s -> S_f` (0 SMEM!), and flip GEMM2 `trans_A`!"""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform, post_order_visit

    root = _find_root_sblock(func)
    if root is None:
        return func

    gemm1 = graph.nodes[rw["op_id"]]
    c1_name = gemm1.attrs.get("dst_buffer", "")
    a_name = graph.edges[rw["lhs_edge"]].buffer_name
    b_name = graph.edges[rw["rhs_edge"]].buffer_name
    allocs = {str(b.name): b for b in root.alloc_buffers}
    if c1_name not in allocs:
        return func

    # Find downstream GEMM2 reading S_s with trans_A=True
    s_buf_name: str | None = None
    gemm2_c_name: str | None = None
    stack = [gemm1.id]
    seen: set[int] = set()
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        for oe in graph.out_edges(u):
            dn = graph.nodes[oe.dst_op]
            if dn.kind in ("wgmma", "mma") and oe.dst_port == "lhs":
                s_buf_name = oe.buffer_name
                gemm2_c_name = dn.attrs.get("dst_buffer", "")
                break
            elif dn.kind in ("elem", "cast"):
                stack.append(dn.id)
    if s_buf_name is None or s_buf_name not in allocs:
        return func

    c1_old = allocs[c1_name]
    s_old = allocs[s_buf_name]
    c1_new = _decl_buffer_like(c1_old, shape=(c1_old.shape[1], c1_old.shape[0]), scope="local.fragment")
    # Promote S_s from shared.dyn (M, N) -> local.fragment (N, M) (0 inter-GEMM SMEM bridge!)
    s_new = _decl_buffer_like(s_old, shape=(s_old.shape[1], s_old.shape[0]), scope="local.fragment")
    buf_rebind = {c1_name: c1_new, s_buf_name: s_new}

    def _rewrite(node: Any) -> Any:
        if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            op = str(node.value.op.name)
            args = list(node.value.args)
            if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 8:
                ra, rb, rc = _region_buf_name(args[0]), _region_buf_name(args[1]), _region_buf_name(args[2])
                # Flip GEMM1: A @ B -> B^T @ A^T into C1T_f (N, M), using FullRow(1) so multi-WG C1T_f matches GEMM2 RS A!
                if rc == c1_name and ra == a_name and rb == b_name:
                    tA, tB = bool(_as_int(args[3], 0)), bool(_as_int(args[4], 0))
                    m_dim, n_dim, k_dim = args[5], args[6], args[7]
                    new_c = _make_full_region(c1_new, _as_int(args[2].args[1], 2))
                    tail1 = list(args[8:])
                    if tail1:
                        tail1[0] = tirx.IntImm("int32", 1)  # GemmWarpPolicy.FullRow
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [
                        args[1], args[0], new_c,
                        tirx.IntImm("bool", int(not tB)),
                        tirx.IntImm("bool", int(not tA)),
                        n_dim, m_dim, k_dim,
                        *tail1,
                    ]))
                # Flip GEMM2: S_s^T @ D -> S_f @ D (RS WGMMA, trans_A=False, FullRow(1) matching C1T_f!)
                if rc == gemm2_c_name and ra == s_buf_name:
                    tA = bool(_as_int(args[3], 0))
                    new_a = _make_full_region(s_new, _as_int(args[0].args[1], 1))
                    tail2 = list(args[8:])
                    if tail2:
                        tail2[0] = tirx.IntImm("int32", 1)  # GemmWarpPolicy.FullRow
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [
                        new_a, args[1], args[2],
                        tirx.IntImm("bool", int(not tA)),
                        *args[4:8],
                        *tail2,
                    ]))
            # Update T.clear(C1_f) / T.fill(C1_f, ...) to bind to transposed `c1_new`!
            if op in ("tl.tileop.fill", "tl.fill") and len(args) >= 1:
                if _region_buf_name(args[0]) == c1_name:
                    return tirx.Evaluate(tirx.Call(
                        node.value.dtype, node.value.op,
                        [_make_full_region(c1_new, _as_int(args[0].args[1], 2)), *args[1:]],
                    ))
            # Update T.copy(C1_f, S_s) if cast was a direct copy
            if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                if _region_buf_name(args[0]) == c1_name and _region_buf_name(args[1]) == s_buf_name:
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [
                        _make_full_region(c1_new, _as_int(args[0].args[1], 1)),
                        _make_full_region(s_new, _as_int(args[1].args[1], 2)),
                        *args[2:],
                    ]))

        # Flip intermediate 2D T.Parallel(M, N) writing to S_s from C1_f -> T.Parallel(N, M)
        if isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL):
            if isinstance(node.body, tirx.For) and int(node.body.kind) == int(tirx.ForKind.PARALLEL):
                stores = []
                post_order_visit(node.body.body, lambda x: stores.append(x) if isinstance(x, tirx.BufferStore) else None)
                if stores and all(str(st.buffer.name) in (c1_name, s_buf_name) for st in stores):
                    ni = tirx.Var("lp_ti", "int32")
                    nj = tirx.Var("lp_tj", "int32")

                    def _reidx(e: Any) -> Any:
                        if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) in buf_rebind:
                            return tirx.BufferLoad(buf_rebind[str(e.buffer.name)], [ni, nj], e.predicate)
                        if isinstance(e, tirx.BufferStore) and str(e.buffer.name) in buf_rebind:
                            return tirx.BufferStore(buf_rebind[str(e.buffer.name)], e.value, [ni, nj], e.predicate)
                        return None

                    body2 = ir_transform(node.body.body, None, _reidx, ["tirx.BufferLoad", "tirx.BufferStore"])
                    inner = tirx.For(nj, node.min, node.extent, tirx.ForKind.PARALLEL, body2)
                    return tirx.For(ni, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, inner)
        return None

    if transposed_bufs is not None:
        transposed_bufs.add(c1_name)
        transposed_bufs.add(s_buf_name)
    new_body = ir_transform(root.body, None, _rewrite, ["tirx.Evaluate", "tirx.For"])
    new_allocs = [buf_rebind.get(str(b.name), b) for b in root.alloc_buffers]
    return _update_root_sblock(func, new_alloc_buffers=new_allocs, new_root_body=new_body)


# ---------------------------------------------------------------------------
# 5. Rewrite 3: `paired_contraction_k` (FP8 WGMMA-RS 16-Token Paired Permutation!)
# ---------------------------------------------------------------------------

def _lower_paired_contraction_k(
    func: Any,
    graph: Graph,
    rw: dict[str, Any],
    repack_fns: dict[str, Callable[[Any], Any]],
    arch: ArchSpec = H100_SPEC,
) -> Any:
    """Automatically promote 8-bit `S_s -> S_f` (local.fragment, 0 SMEM!) and emit exact FloorDiv/FloorMod
    GF(2) K-axis permutation in `T.Parallel`, paired with exact `PrepackHBM` repacker on sibling `rhs`!
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    root = _find_root_sblock(func)
    if root is None:
        return func

    lhs_e = graph.edges[rw["lhs_edge"]]
    rhs_e = graph.edges[rw["rhs_edge"]]
    s_buf_name = lhs_e.buffer_name  # e.g. "S_s" / "S_shared"
    P_k_rows = tuple(rw["P_k_rows"])
    c_k = int(rw.get("c_k", 0))
    allocs = {str(b.name): b for b in root.alloc_buffers}
    if s_buf_name not in allocs:
        return func

    # Find the FP32/INT32 source buffer feeding the cast/quant into `s_buf_name` (e.g., `acc_s`)
    cast_node = graph.nodes[lhs_e.src_op]
    if cast_node.kind not in ("cast", "elem"):
        return func
    cast_in_es = [
        e for e in graph.in_edges(cast_node.id)
        if e.buffer_name in allocs and len(allocs[e.buffer_name].shape) == 2
    ]
    if not cast_in_es:
        return func
    acc_buf_name = cast_in_es[0].buffer_name

    # Promote S_s from shared.dyn -> local.fragment (0 S_shared SMEM!)
    s_old = allocs[s_buf_name]
    s_new = _decl_buffer_like(s_old, scope="local.fragment")
    acc_buf = allocs[acc_buf_name]

    # Handle sibling `rhs` contraction-axis K permutation across ALL 3 producer cases:
    # (A) Static-weight HBM load -> zero-overhead offline `PrepackHBM` repacker
    # (B) On-chip `elem`/`cast` 2D T.Parallel producer (e.g. dynamic `VT_s[i, j] = V_s[j, i]` or `CT_s`)
    #     -> fuse `P_k` directly into its T.Parallel loop (vectorized at 0 extra runtime ops by pass 4c!)
    # (C) Dynamic non-static HBM load -> materialize permuted SMEM bridge `rhs_pk_s` before `T.gemm`!
    rhs_src = graph.nodes[rhs_e.src_op]
    rhs_buf_name = rhs_e.buffer_name
    rhs_k_is_inner = (rhs_e.view_perm == (1, 0))
    rhs_perm_parallel_buf: str | None = None
    rhs_dyn_load_buf: str | None = None
    rhs_pk_s: Any = None
    if rhs_src.kind == "load" and rhs_src.hbm_boundary is not None and rhs_src.hbm_boundary.mutability == "static_weight":
        # Determine which axis of the global tensor corresponds to contraction axis K
        # For VT[B, D, S] with trans_B=True (view_perm=(1,0)), K is axis -1 (S); otherwise axis -2!
        k_tensor_ax = -1 if rhs_k_is_inner else -2
        repack_fns[rhs_src.hbm_boundary.tensor_name] = make_f2_axis_repacker(P_k_rows, c_k, axis=k_tensor_ax)
    elif rhs_src.kind in ("elem", "cast") and rhs_buf_name in allocs:
        rhs_perm_parallel_buf = rhs_buf_name
    elif rhs_src.kind == "load" and rhs_buf_name in allocs:
        rhs_old = allocs[rhs_buf_name]
        if len(rhs_old.shape) == 2:
            rhs_dyn_load_buf = rhs_buf_name
            rhs_pk_s = tirx.decl_buffer(
                shape=list(rhs_old.shape),
                dtype=str(rhs_old.dtype),
                name=f"{rhs_buf_name}_lp_pk",
                scope="shared.dyn",
            )

    block_threads = 128
    if root.annotations and "tl.launch_threads" in root.annotations and root.annotations["tl.launch_threads"]:
        block_threads = max(32, _as_int(root.annotations["tl.launch_threads"][0], 128))
    num_wgs = max(1, block_threads // 128)
    s_m = _as_int(s_new.shape[0], 0)
    # Enforce FullRow (1) on Ampere/CDNA (4x1 warps) AND on multi-WG Hopper when BM >= 64 * num_wgs
    # (prevents Square policy from splitting warpgroups across N/BK, which breaks RS S_f & forces SMEM AllReduce!).
    enforce_full_row = (arch.mma_isa != "wgmma") or (
        num_wgs > 1 and s_m >= 64 * num_wgs and s_m % (64 * num_wgs) == 0
    )

    def _rewrite(node: Any) -> Any:
        if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            op = str(node.value.op.name)
            args = list(node.value.args)
            # Replace `T.copy(acc_s, S_s)` with exact thread-local FloorDiv/FloorMod bit-permuted cast!
            if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                if _region_buf_name(args[0]) == acc_buf_name and _region_buf_name(args[1]) == s_buf_name:
                    bm, bk = s_new.shape[0], s_new.shape[1]
                    vi = tirx.Var("lp_pi", "int32")
                    vj = tirx.Var("lp_pj", "int32")
                    j_perm = f2_perm_to_tir_expr(vj, P_k_rows, c_k)
                    val = tirx.Cast(str(s_new.dtype), tirx.BufferLoad(acc_buf, [vi, j_perm]))
                    st = tirx.BufferStore(s_new, val, [vi, vj])
                    inner = tirx.For(vj, tirx.IntImm("int32", 0), bk, tirx.ForKind.PARALLEL, st)
                    return tirx.For(vi, tirx.IntImm("int32", 0), bm, tirx.ForKind.PARALLEL, inner)
            # Rebind `S_s` in `T.gemm(S_s, VT_s, acc_o, ...)` to `s_new` (local.fragment)!
            if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 3:
                ra, rb, rc = _region_buf_name(args[0]), _region_buf_name(args[1]), _region_buf_name(args[2])
                if ra == s_buf_name:
                    new_a = _make_full_region(s_new, _as_int(args[0].args[1], 1))
                    new_b = args[1]
                    pre_stmts: list[Any] = []
                    if rhs_pk_s is not None and rb == rhs_dyn_load_buf:
                        rhs_old = allocs[rhs_dyn_load_buf]
                        vi = tirx.Var("lp_ri", "int32")
                        vj = tirx.Var("lp_rj", "int32")
                        if rhs_k_is_inner:
                            src_idx = [vi, f2_perm_to_tir_expr(vj, P_k_rows, c_k)]
                        else:
                            src_idx = [f2_perm_to_tir_expr(vi, P_k_rows, c_k), vj]
                        st_pk = tirx.BufferStore(rhs_pk_s, tirx.BufferLoad(rhs_old, src_idx), [vi, vj])
                        pre_stmts.append(
                            tirx.For(
                                vi, tirx.IntImm("int32", 0), rhs_pk_s.shape[0], tirx.ForKind.PARALLEL,
                                tirx.For(vj, tirx.IntImm("int32", 0), rhs_pk_s.shape[1], tirx.ForKind.PARALLEL, st_pk),
                            )
                        )
                        new_b = _make_full_region(rhs_pk_s, _as_int(args[1].args[1], 1))
                    new_args = [new_a, new_b, *args[2:]]
                    if enforce_full_row and len(new_args) > 8:
                        new_args[8] = tirx.IntImm("int32", 1)  # FullRow: each WG/warp owns full BK row!
                    gemm_stmt = tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))
                    return tirx.SeqStmt([*pre_stmts, gemm_stmt]) if pre_stmts else gemm_stmt
                if enforce_full_row and rc == acc_buf_name and len(args) > 8:
                    new_args = list(args)
                    new_args[8] = tirx.IntImm("int32", 1)  # FullRow on QK so each WG/warp owns full BK row!
                    return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))
        # Also support explicit `for i, j in T.Parallel(BM, BK): S_s[i, j] = Cast(acc_s[i, j])`
        # AND dynamic sibling RHS `for i, j in T.Parallel(...): VT_s[i, j] = V_s[j, i]` -> `V_s[P_k(j), i]`!
        if isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL):
            if isinstance(node.body, tirx.For) and int(node.body.kind) == int(tirx.ForKind.PARALLEL):
                st = node.body.body
                if isinstance(st, tirx.BufferStore) and str(st.buffer.name) == s_buf_name:
                    vi, vj = node.loop_var, node.body.loop_var
                    j_perm = f2_perm_to_tir_expr(vj, P_k_rows, c_k)

                    def _sub_acc(e: Any) -> Any:
                        if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) == acc_buf_name and len(e.indices) == 2:
                            return tirx.BufferLoad(acc_buf, [vi, j_perm], e.predicate)
                        return None

                    new_st_raw = ir_transform(st, None, _sub_acc, ["tirx.BufferLoad"])
                    new_st = tirx.BufferStore(s_new, new_st_raw.value, st.indices, st.predicate)
                    inner = tirx.For(vj, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, new_st)
                    return tirx.For(vi, node.min, node.extent, tirx.ForKind.PARALLEL, inner)
                if rhs_perm_parallel_buf is not None and isinstance(st, tirx.BufferStore) and str(st.buffer.name) == rhs_perm_parallel_buf:
                    vi, vj = node.loop_var, node.body.loop_var
                    k_var = vj if rhs_k_is_inner else vi
                    k_perm = f2_perm_to_tir_expr(k_var, P_k_rows, c_k)

                    def _sub_rhs_k(e: Any) -> Any:
                        if isinstance(e, tirx.BufferLoad):
                            new_idx = [
                                k_perm if (isinstance(ix, tirx.Var) and str(ix.name) == str(k_var.name)) else ix
                                for ix in e.indices
                            ]
                            return tirx.BufferLoad(e.buffer, new_idx, e.predicate)
                        return None

                    new_st_raw = ir_transform(st, None, _sub_rhs_k, ["tirx.BufferLoad"])
                    new_st = tirx.BufferStore(st.buffer, new_st_raw.value, st.indices, st.predicate)
                    inner = tirx.For(vj, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, new_st)
                    return tirx.For(vi, node.min, node.extent, tirx.ForKind.PARALLEL, inner)
        return None

    new_body = ir_transform(root.body, None, _rewrite, ["tirx.Evaluate", "tirx.For"])
    new_allocs = [s_new if str(b.name) == s_buf_name else b for b in root.alloc_buffers]
    if rhs_pk_s is not None:
        new_allocs.append(rhs_pk_s)
    return _update_root_sblock(func, new_alloc_buffers=new_allocs, new_root_body=new_body)


# ---------------------------------------------------------------------------
# 6. Standalone PrepackHBM, Shell Copy / Scope Switching, Law 2 SHFL & Swizzle Annotation
# ---------------------------------------------------------------------------

def _lower_ampere_sr_dequant_prepack(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    repack_fns: dict[str, Callable[[Any], Any]],
    arch: ArchSpec,
    transposed_bufs: set[str] | None = None,
    linear_smem_bufs: set[str] | None = None,
    frag_alias_pairs: list[tuple[str, str]] | None = None,
) -> Any:
    """Ampere-only (`arch.mma_isa != 'wgmma'`) SR Dequant-GEMM intra-tile 128-bit `PrepackHBM` lowering.

    On A100 (`sm_80`), `mma.sync` supports `B` directly in `local.fragment` (SR mode: `T.gemm(X_s, W_f, C_f)`),
    eliminating `W_s` SMEM without needing an epilogue transpose (`wgmma_bilinear_dual`). When a static low-bit
    weight `Wq_t` (`src_bits < mma_bits`, e.g. INT8/FP8/UINT4 -> FP16) feeds `W_f` via `T.Parallel` and `W_s`
    is eliminated to `reg`, this pass derives the exact GF(2) intra-tile 128-bit packing matrix matching
    Ampere `mma.sync` B-operand layout (`role='mma_b'`), sets `policy=FullCol(2)` (minimal weight replication),
    emits 128-bit vectorized `Wq_f[i, j] = Wq_s[P_tile_inv(j, i)]` (`ld.shared.v4`, 0 scalar `ld.shared.u8`),
    and keeps `W_f` dequantization 100% register-only!
    """
    if arch.mma_isa == "wgmma":
        return func

    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform, post_order_visit
    from laypipe.core.f2_core import derive_intra_tile_pack_matrix
    from laypipe.core.infer import compute_warp_partition, get_mma_operand_reg_layout

    cur = func
    folded = graph.attrs.get("folded_copies", ())
    # Identify folded shell copies `src_buf (W_f) -> dst_buf (W_s)` that will be eliminated to `scope == "reg"`
    shell_to_frag: dict[str, str] = {}
    for fc in folded:
        if fc.get("has_war_overwrite"):
            continue
        s_bn, d_bn = fc["src_buf"], fc["dst_buf"]
        mes = [e for e in graph.edges.values() if e.buffer_name == d_bn]
        if mes and all(e.id in layout_plan.contracts and layout_plan.contracts[e.id].scope == "reg" for e in mes):
            shell_to_frag[d_bn] = s_bn

    for rp in layout_plan.repacks:
        tname = rp.get("tensor_name") or rp.get("param_name")
        if not tname or tname in repack_fns or ("fn" in rp and callable(rp["fn"])):
            continue
        load_nid = rp.get("load_node")
        if load_nid is None or load_nid not in graph.nodes:
            continue
        lnode = graph.nodes[load_nid]
        if len(lnode.shape) != 2:
            continue
        out_es = graph.out_edges(load_nid)
        if not out_es or not all(
            (e.id not in layout_plan.contracts) or (layout_plan.contracts[e.id].scope == "shared")
            for e in out_es
        ):
            continue

        root = _find_root_sblock(cur)
        if root is None:
            continue
        allocs = {str(b.name): b for b in root.alloc_buffers}
        wq_buf_name = lnode.attrs.get("orig_dst_buf", "") or out_es[0].buffer_name
        if not wq_buf_name or wq_buf_name not in allocs:
            continue
        old_wq = allocs[wq_buf_name]
        if "shared" not in str(old_wq.scope()) or len(old_wq.shape) != 2:
            continue

        # Trace forward from `load_nid` through `elem`/`cast` to find target `mma.rhs` gemm & `W_f` fragment!
        gemm_node = None
        rhs_edge = None
        stack = [load_nid]
        seen_n: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen_n:
                continue
            seen_n.add(u)
            for oe in graph.out_edges(u):
                dn = graph.nodes[oe.dst_op]
                if dn.kind in ("mma", "wgmma") and oe.dst_port == "rhs":
                    gemm_node = dn
                    rhs_edge = oe
                    break
                if dn.kind in ("elem", "cast"):
                    stack.append(dn.id)
            if gemm_node is not None:
                break
        if gemm_node is None or rhs_edge is None:
            continue
        rhs_bn = rhs_edge.buffer_name
        w_f_name = shell_to_frag.get(rhs_bn, rhs_bn)
        if w_f_name not in allocs or "fragment" not in str(allocs[w_f_name].scope()):
            continue
        if w_f_name == wq_buf_name:
            continue

        src_bits = _tir_dtype_bits(str(old_wq.dtype))
        mma_bits = _tir_dtype_bits(str(allocs[w_f_name].dtype))
        if not (0 < src_bits < mma_bits):
            continue

        # Locate the matching `tl.gemm` call in TIR to read `(M, N, K, trans_B)`
        gemm_meta: list[tuple[int, int, int, bool]] = []

        def _find_gemm(n: Any) -> None:
            if isinstance(n, tirx.Call) and str(n.op.name) in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(n.args) >= 8:
                rb = _region_buf_name(n.args[1])
                if rb in (rhs_bn, w_f_name):
                    gemm_meta.append((
                        _as_int(n.args[5], 0),
                        _as_int(n.args[6], 0),
                        _as_int(n.args[7], 0),
                        bool(_as_int(n.args[4], 0)),
                    ))

        post_order_visit(root.body, _find_gemm)
        if not gemm_meta:
            continue
        gm_m, gm_n, gm_k, orig_trans_b = gemm_meta[0]
        if orig_trans_b:
            bn_i, bk_i = _as_int(old_wq.shape[0], 0), _as_int(old_wq.shape[1], 0)
        else:
            bk_i, bn_i = _as_int(old_wq.shape[0], 0), _as_int(old_wq.shape[1], 0)
        if bn_i <= 0 or bk_i <= 0 or bn_i != gm_n or bk_i != gm_k:
            continue

        block_threads = 128
        if root.annotations and "tl.launch_threads" in root.annotations and root.annotations["tl.launch_threads"]:
            block_threads = max(arch.warp_size, _as_int(root.annotations["tl.launch_threads"][0], 128))
        num_warps = max(1, block_threads // arch.warp_size)
        wp_entry = layout_plan.warp_policies.get(gemm_node.id)
        if wp_entry is not None and wp_entry[0] == 2:
            mw_fc, nw_fc = wp_entry[1], wp_entry[2]
        else:
            part_fc = compute_warp_partition(gm_m, gm_n, num_warps, arch, policy=2)
            if part_fc is None:
                continue
            mw_fc, nw_fc = part_fc
        # `derive_intra_tile_pack_matrix` expects micro_size_y = 16 ((N // n_warp) % 16 == 0)
        if (gm_n // nw_fc) % 16 != 0:
            continue

        L_tgt = get_mma_operand_reg_layout(
            (bn_i, bk_i), mma_bits, arch, role="mma_b", m_warp=mw_fc, n_warp=nw_fc
        )
        pack_spec = derive_intra_tile_pack_matrix(
            L_tgt, (bn_i, bk_i), src_bits, mma_elem_bits=mma_bits, role="mma_b", mma_isa=arch.mma_isa,
        )
        if pack_spec is None:
            continue

        # Update global buffer_map (pre-transpose `(K, N) -> (N, K)` when `orig_trans_b == False`) + register repacker
        new_buffer_map = dict(cur.buffer_map)
        new_g_buf = None
        for p_var, g_buf in cur.buffer_map.items():
            if str(g_buf.name) == tname and len(g_buf.shape) >= 2:
                orig_last_dim = _as_int(g_buf.shape[-1], 0)
                sh = list(g_buf.shape)
                if not orig_trans_b:
                    sh[-2], sh[-1] = sh[-1], sh[-2]
                new_g_buf = _decl_buffer_like(g_buf, shape=tuple(sh))
                new_buffer_map[p_var] = new_g_buf
                repack_fns[tname] = make_f2_2d_repacker(
                    pack_spec.P_strip.rows, 0,
                    tile_shape=pack_spec.strip_shape,
                    pre_transpose=(not orig_trans_b),
                    elem_bits=pack_spec.src_elem_bits,
                    pack_subbyte=(pack_spec.src_elem_bits < 8),
                    expected_in_last_dim=(orig_last_dim if orig_last_dim > 0 else None),
                )
                break
        if new_g_buf is None:
            continue

        new_wq_s = _decl_buffer_like(old_wq, shape=(bn_i, bk_i), scope="shared.dyn")
        wq_frag_buf = tirx.decl_buffer(
            shape=list(allocs[w_f_name].shape),
            dtype=str(old_wq.dtype),
            name=f"{wq_buf_name}_lp_f",
            scope="local.fragment",
        )
        if linear_smem_bufs is not None:
            linear_smem_bufs.add(wq_buf_name)
        if frag_alias_pairs is not None:
            frag_alias_pairs.append((str(wq_frag_buf.name), w_f_name))
        if (not orig_trans_b) and transposed_bufs is not None:
            transposed_bufs.add(wq_buf_name)

        def _rw_sr(node: Any) -> Any:
            if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
                op = str(node.value.op.name)
                args = list(node.value.args)
                if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                    if _region_buf_name(args[0]) == tname and _region_buf_name(args[1]) == wq_buf_name:
                        src_load = args[0].args[0]
                        src_exts = list(args[0].args[2:])
                        idx = list(src_load.indices)
                        if not orig_trans_b:
                            idx[-2], idx[-1] = idx[-1], idx[-2]
                            src_exts[-2], src_exts[-1] = src_exts[-1], src_exts[-2]
                        return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [
                            _make_region(new_g_buf, _as_int(args[0].args[1], 1), idx, src_exts),
                            _make_full_region(new_wq_s, _as_int(args[1].args[1], 2)),
                            *args[2:],
                        ]))
                if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) > 8:
                    rb = _region_buf_name(args[1])
                    if rb in (rhs_bn, w_f_name):
                        new_args = list(args)
                        new_args[8] = tirx.IntImm("int32", 2)  # GemmWarpPolicy.FullCol -> minimal W_f replication!
                        return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))

            if isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL):
                if isinstance(node.body, tirx.For) and int(node.body.kind) == int(tirx.ForKind.PARALLEL):
                    outer_v, inner_v = node.loop_var, node.body.loop_var
                    stores: list[Any] = []
                    post_order_visit(node.body.body, lambda x: stores.append(x) if isinstance(x, tirx.BufferStore) else None)
                    if stores and any(str(st.buffer.name) == w_f_name for st in stores):
                        reads_wq = [False]

                        def _chk_wq(e: Any) -> None:
                            if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) == wq_buf_name:
                                reads_wq[0] = True

                        post_order_visit(node.body.body, _chk_wq)
                        if reads_wq[0]:
                            def _rebind_wq(e: Any) -> Any:
                                if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) == wq_buf_name:
                                    return tirx.BufferLoad(wq_frag_buf, e.indices, e.predicate)
                                return None

                            deq_body = ir_transform(node.body.body, None, _rebind_wq, ["tirx.BufferLoad"])
                            deq_loop = tirx.For(
                                outer_v, node.min, node.extent, tirx.ForKind.PARALLEL,
                                tirx.For(inner_v, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, deq_body),
                            )
                            pi = tirx.Var("lp_wi", "int32")
                            pj = tirx.Var("lp_wj", "int32")
                            # Pack coordinates are in spatial-reduction (BN, BK) order:
                            # when `orig_trans_b == False`, W_f is (BK, BN) so (n=pj, k=pi)!
                            if not orig_trans_b:
                                p_row, p_col = f2_perm_2d_to_tir_expr(
                                    pj, pi, pack_spec.tile_shape, pack_spec.P_tile_inv.rows, 0,
                                )
                            else:
                                p_row, p_col = f2_perm_2d_to_tir_expr(
                                    pi, pj, pack_spec.tile_shape, pack_spec.P_tile_inv.rows, 0,
                                )
                            ld_st = tirx.BufferStore(
                                wq_frag_buf, tirx.BufferLoad(new_wq_s, [p_row, p_col]), [pi, pj]
                            )
                            vec_loop = tirx.For(
                                pi, node.min, node.extent, tirx.ForKind.PARALLEL,
                                tirx.For(pj, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, ld_st),
                            )
                            return tirx.SeqStmt([vec_loop, deq_loop])
            return None

        new_body = ir_transform(root.body, None, _rw_sr, ["tirx.Evaluate", "tirx.For"])
        new_body = ir_transform(
            new_body, None,
            lambda n: _clean_seq(list(n.seq)) if isinstance(n, tirx.SeqStmt) else None,
            ["tirx.SeqStmt"],
        )
        new_allocs = [new_wq_s if str(b.name) == wq_buf_name else b for b in root.alloc_buffers]
        new_allocs.append(wq_frag_buf)
        cur = _rebuild_prim_func(cur, new_buffer_map=new_buffer_map)
        cur = _update_root_sblock(cur, new_alloc_buffers=new_allocs, new_root_body=new_body)

    return cur


def _apply_warp_policies(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec,
) -> Any:
    """Apply `layout_plan.warp_policies` (`gemm_node_id -> (policy_id, m_warp, n_warp)`) onto `tl.gemm` calls.

    Strictly active on `arch.supports_2d_warp_grid` architectures (Ampere `mma.sync` / AMD CDNA `mfma`);
    leaves Hopper WGMMA (`supports_2d_warp_grid=False`) 100% untouched.
    """
    if (not arch.supports_2d_warp_grid) or (not layout_plan.warp_policies):
        return func

    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    dst_buf_policy: dict[str, int] = {}
    for gn_id, (pol_id, _mw, _nw) in layout_plan.warp_policies.items():
        gn = graph.nodes.get(gn_id)
        if gn is None:
            continue
        dst_bn = gn.attrs.get("dst_buffer", "")
        if dst_bn and int(pol_id) in (0, 1, 2):
            dst_buf_policy[dst_bn] = int(pol_id)
    if not dst_buf_policy:
        return func

    root = _find_root_sblock(func)
    if root is None:
        return func

    changed = [False]

    def _rw_gemm_pol(node: Any) -> Any:
        if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            op = str(node.value.op.name)
            args = list(node.value.args)
            if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) > 8:
                rc = _region_buf_name(args[2])
                if rc in dst_buf_policy:
                    want = dst_buf_policy[rc]
                    cur_pol = _as_int(args[8], 0)
                    if cur_pol != want:
                        args[8] = tirx.IntImm("int32", want)
                        changed[0] = True
                        return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, args))
        return None

    new_body = ir_transform(root.body, None, _rw_gemm_pol, ["tirx.Evaluate"])
    return _update_root_sblock(func, new_root_body=new_body) if changed[0] else func


def _lower_standalone_prepacks(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    repack_fns: dict[str, Callable[[Any], Any]],
    transposed_bufs: set[str] | None = None,
) -> Any:
    """Lower standalone `PrepackHBM` repacks (not already handled by `wgmma_bilinear_dual` or `paired_contraction_k`).

    Supports:
    - Pure 2D transpose `(1, 0)` on a static_weight global tensor (transposes buffer_map + Load + on-chip buf + consumers!)
    - Single-axis GF(2) bit-permutation along axis 0 or axis 1 (registers `make_f2_axis_repacker`)
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform
    from laypipe.core.ir import axis_perm_view_matrix

    cur = func
    for rp in layout_plan.repacks:
        tname = rp.get("tensor_name") or rp.get("param_name")
        if not tname or tname in repack_fns:
            continue
        if "fn" in rp and callable(rp["fn"]):
            repack_fns[tname] = rp["fn"]
            continue
        load_nid = rp.get("load_node")
        if load_nid is None or load_nid not in graph.nodes:
            continue
        lnode = graph.nodes[load_nid]
        P_rows = tuple(rp.get("P_rows", ()))
        c_off = int(rp.get("c_off", 0))
        if not P_rows or len(lnode.shape) != 2:
            continue

        # Case A: Transpose view (`edge.view_perm == (1, 0)`) or pure 2D transpose `(1, 0)` ->
        #         transpose global tensor in HBM + Load + on-chip buffer + eliminate consumer transpose view!
        trans_mat = axis_perm_view_matrix(lnode.shape, (1, 0))
        out_es = graph.out_edges(load_nid)
        has_transpose_view = any(e.view_perm == (1, 0) for e in out_es)
        if has_transpose_view or (trans_mat is not None and P_rows == trans_mat.rows and c_off == 0):
            root = _find_root_sblock(cur)
            if root is None:
                continue
            allocs = {str(b.name): b for b in root.alloc_buffers}
            dst_buf_name = lnode.attrs.get("orig_dst_buf", "")
            if not dst_buf_name:
                dst_buf_name = out_es[0].buffer_name if out_es else ""
            if dst_buf_name not in allocs or len(allocs[dst_buf_name].shape) != 2:
                continue

            new_buffer_map = dict(cur.buffer_map)
            new_g_buf = None
            for p_var, g_buf in cur.buffer_map.items():
                if str(g_buf.name) == tname and len(g_buf.shape) >= 2:
                    sh = list(g_buf.shape)
                    sh[-2], sh[-1] = sh[-1], sh[-2]
                    new_g_buf = _decl_buffer_like(g_buf, shape=tuple(sh))
                    new_buffer_map[p_var] = new_g_buf
                    repack_fns[tname] = make_transpose_repacker()
                    break
            if new_g_buf is None:
                continue

            old_onchip = allocs[dst_buf_name]
            # If the contract chose `scope == "reg"`, we can immediately allocate `new_onchip` as `local.fragment`!
            tgt_sc = None
            if out_es and all(e.id in layout_plan.contracts and layout_plan.contracts[e.id].scope == "reg" for e in out_es):
                tgt_sc = "local.fragment"
            new_onchip = _decl_buffer_like(old_onchip, shape=(old_onchip.shape[1], old_onchip.shape[0]), scope=tgt_sc)

            def _rw_tp(node: Any) -> Any:
                if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
                    op = str(node.value.op.name)
                    args = list(node.value.args)
                    if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                        if _region_buf_name(args[0]) == tname and _region_buf_name(args[1]) == dst_buf_name:
                            src_load = args[0].args[0]
                            src_exts = list(args[0].args[2:])
                            idx = list(src_load.indices)
                            idx[-2], idx[-1] = idx[-1], idx[-2]
                            src_exts[-2], src_exts[-1] = src_exts[-1], src_exts[-2]
                            return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, [
                                _make_region(new_g_buf, _as_int(args[0].args[1], 1), idx, src_exts),
                                _make_full_region(new_onchip, _as_int(args[1].args[1], 2)),
                                *args[2:],
                            ]))
                    if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 5:
                        ra, rb = _region_buf_name(args[0]), _region_buf_name(args[1])
                        if ra == dst_buf_name or rb == dst_buf_name:
                            new_args = list(args)
                            if ra == dst_buf_name:
                                new_args[0] = _make_full_region(new_onchip, _as_int(args[0].args[1], 1))
                                new_args[3] = tirx.IntImm("bool", int(not bool(_as_int(args[3], 0))))
                            if rb == dst_buf_name:
                                new_args[1] = _make_full_region(new_onchip, _as_int(args[1].args[1], 1))
                                new_args[4] = tirx.IntImm("bool", int(not bool(_as_int(args[4], 0))))
                            return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))
                if isinstance(node, tirx.BufferLoad) and str(node.buffer.name) == dst_buf_name and len(node.indices) == 2:
                    # Transpose reader index `[j, i] -> [i, j]` so transposed load matches natural consumer view!
                    return tirx.BufferLoad(new_onchip, [node.indices[1], node.indices[0]], node.predicate)
                return None

            if transposed_bufs is not None:
                transposed_bufs.add(dst_buf_name)
            new_body = ir_transform(root.body, None, _rw_tp, ["tirx.Evaluate", "tirx.BufferLoad"])
            new_allocs = [new_onchip if str(b.name) == dst_buf_name else b for b in root.alloc_buffers]
            cur = _rebuild_prim_func(cur, new_buffer_map=new_buffer_map)
            cur = _update_root_sblock(cur, new_alloc_buffers=new_allocs, new_root_body=new_body)
            continue

        # Case B/C: Single-axis or general 2D GF(2) bit-permutation on `(H, W)` tile.
        # IMPORTANT: Only register an HBM repacker when we also rewrite every consumer `BufferLoad`
        # of `dst_buf` by `(P_inv, c_inv)` (never leave HBM permuted while TIR reads raw `[i, j]`!).
        from tvm.tirx.stmt_functor import post_order_visit as _pov
        from laypipe.core.f2_core import invert_f2, matvec_f2
        from laypipe.core.ir import F2Matrix

        h_sh, w_sh = int(lnode.shape[0]), int(lnode.shape[1])
        b_inner = (w_sh - 1).bit_length() if w_sh > 1 else 0
        b_outer = (h_sh - 1).bit_length() if h_sh > 1 else 0
        if len(P_rows) == b_inner + b_outer:
            root = _find_root_sblock(cur)
            dst_buf_name = lnode.attrs.get("orig_dst_buf", "") or (out_es[0].buffer_name if out_es else "")
            if root is None or not dst_buf_name:
                continue
            # Check that `dst_buf_name` is ONLY read via 2D `BufferLoad` (not directly as a `tl.gemm` or `tl.copy` src)
            direct_op_read = [False]
            has_elem_load = [False]

            def _scan_dst_use(n: Any) -> None:
                if isinstance(n, tirx.Call):
                    op = str(n.op.name)
                    if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(n.args) >= 2:
                        if _region_buf_name(n.args[0]) == dst_buf_name or _region_buf_name(n.args[1]) == dst_buf_name:
                            direct_op_read[0] = True
                    elif op in ("tl.tileop.copy", "tl.copy") and len(n.args) >= 1:
                        if _region_buf_name(n.args[0]) == dst_buf_name:
                            direct_op_read[0] = True
                elif isinstance(n, tirx.BufferLoad) and str(n.buffer.name) == dst_buf_name and len(n.indices) == 2:
                    has_elem_load[0] = True

            _pov(root.body, _scan_dst_use)
            if direct_op_read[0] or not has_elem_load[0]:
                continue

            P_inv = invert_f2(F2Matrix(rows=P_rows, n_cols=len(P_rows)))
            if P_inv is None:
                continue
            c_inv = matvec_f2(P_inv, c_off)

            outer_id = all(P_rows[b_inner + i] == (1 << (b_inner + i)) for i in range(b_outer)) and (c_off >> b_inner) == 0
            inner_id = all(P_rows[i] == (1 << i) for i in range(b_inner)) and (c_off & ((1 << b_inner) - 1)) == 0
            orig_last_dim = 0
            for _, g_buf in cur.buffer_map.items():
                if str(g_buf.name) == tname and len(g_buf.shape) >= 2:
                    orig_last_dim = _as_int(g_buf.shape[-1], 0)
                    break
            eb = int(lnode.elem_bits)
            repacker = None
            if eb >= 8 and outer_id:
                repacker = make_f2_axis_repacker(P_rows[:b_inner], c_off & ((1 << b_inner) - 1), axis=-1)
            elif eb >= 8 and inner_id:
                shifted = tuple(r >> b_inner for r in P_rows[b_inner:])
                repacker = make_f2_axis_repacker(shifted, c_off >> b_inner, axis=-2)
            elif (1 << b_outer) == h_sh and (1 << b_inner) == w_sh:
                repacker = make_f2_2d_repacker(
                    P_rows, c_off, tile_shape=(h_sh, w_sh), elem_bits=eb,
                    pack_subbyte=(eb < 8),
                    expected_in_last_dim=(orig_last_dim if orig_last_dim > 0 else None),
                )
            if repacker is None:
                continue

            def _rw_inv_load(e: Any) -> Any:
                if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) == dst_buf_name and len(e.indices) == 2:
                    # Skip the `tl.region` anchor load inside `T.copy(global, dst_buf)` (whose indices are constant 0, 0)
                    if (
                        isinstance(e.indices[0], tirx.IntImm) and int(e.indices[0].value) == 0
                        and isinstance(e.indices[1], tirx.IntImm) and int(e.indices[1].value) == 0
                    ):
                        return None
                    ri, rj = f2_perm_2d_to_tir_expr(e.indices[0], e.indices[1], (h_sh, w_sh), P_inv.rows, c_inv)
                    return tirx.BufferLoad(e.buffer, [ri, rj], e.predicate)
                return None

            new_body = ir_transform(root.body, None, _rw_inv_load, ["tirx.BufferLoad"])
            cur = _update_root_sblock(cur, new_root_body=new_body)
            repack_fns[tname] = repacker

    return cur


def _lower_shell_copies_and_scopes(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
) -> Any:
    """Materialize shell-copy elimination, direct Load scope switching (`shared <-> reg`), & SMEM scratch bridges."""
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    root = _find_root_sblock(func)
    if root is None:
        return func

    allocs = {str(b.name): b for b in root.alloc_buffers}
    folded = graph.attrs.get("folded_copies", ())
    drops: dict[str, str] = {}  # dst_buf -> src_buf for eliminated shell copies

    for fc in folded:
        if fc.get("has_war_overwrite"):
            continue
        s_bn, d_bn = fc["src_buf"], fc["dst_buf"]
        if s_bn not in allocs or d_bn not in allocs:
            continue
        matching_edges = [e for e in graph.edges.values() if e.buffer_name == d_bn]
        if matching_edges and all(
            e.id in layout_plan.contracts and layout_plan.contracts[e.id].scope == "reg"
            for e in matching_edges
        ):
            drops[d_bn] = s_bn

    cur = func
    if drops:
        rebind = {d_bn: allocs[s_bn] for d_bn, s_bn in drops.items()}

        def _rewrite_drop(node: Any) -> Any:
            if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
                op = str(node.value.op.name)
                args = list(node.value.args)
                if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                    sb, db = _region_buf_name(args[0]), _region_buf_name(args[1])
                    if db in drops and sb == drops[db]:
                        return tirx.Evaluate(0)
            return None

        new_body = ir_transform(root.body, None, _rewrite_drop, ["tirx.Evaluate"])
        new_body = _replace_buffers_in_stmt(new_body, rebind)
        new_body = ir_transform(new_body, None, lambda n: _clean_seq(list(n.seq)) if isinstance(n, tirx.SeqStmt) else None, ["tirx.SeqStmt"])
        used = _collect_used_buffer_names(new_body)
        new_allocs = [b for b in root.alloc_buffers if str(b.name) in used]
        cur = _update_root_sblock(cur, new_alloc_buffers=new_allocs, new_root_body=new_body)

    # Pass 2b: Direct Load buffer scope switch (`shared.dyn <-> local.fragment`) & `mech3_smem_new_buf` bridge!
    root = _find_root_sblock(cur)
    if root is None:
        return cur
    allocs = {str(b.name): b for b in root.alloc_buffers}
    scope_rebind: dict[str, Any] = {}
    bridge_edges: dict[str, tuple[Any, Any]] = {}  # orig_frag_name -> (orig_buf, new_smem_buf)

    # Collect buffers currently used as `wgmma.rhs` (operand 1 of `tl.gemm` in post-rewrite TIR)
    # because Hopper WGMMA RHS MUST stay in `shared.dyn`!
    from tvm.tirx.stmt_functor import post_order_visit

    gemm_rhs_bufs: set[str] = set()

    def _find_rhs(n: Any) -> None:
        if isinstance(n, tirx.Call) and str(n.op.name) in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(n.args) >= 2:
            rb = _region_buf_name(n.args[1])
            if rb:
                gemm_rhs_bufs.add(rb)

    post_order_visit(root.body, _find_rhs)

    for bname, buf in allocs.items():
        # Never downgrade 1D vector fragments (e.g. prologue Scale/Bias) into SMEM!
        if len(buf.shape) < 2:
            continue
        cur_sc = "shared" if "shared" in str(buf.scope()) else ("reg" if "fragment" in str(buf.scope()) else "")
        if not cur_sc:
            continue
        es = [e for e in graph.edges.values() if e.buffer_name == bname and e.id in layout_plan.contracts]
        if not es:
            continue
        desired = {layout_plan.contracts[e.id].scope for e in es}
        if len(desired) != 1:
            continue
        tgt_sc = next(iter(desired))
        if tgt_sc == cur_sc:
            continue
        src_kinds = {graph.nodes[e.src_op].kind for e in es}
        # Direct Load buffer switch: never demote post-rewrite WGMMA RHS or transposed SMEM views to reg!
        if src_kinds == {"load"}:
            if tgt_sc == "reg" and (bname in gemm_rhs_bufs or any(e.view_perm == (1, 0) for e in es)):
                continue
            scope_rebind[bname] = _decl_buffer_like(buf, scope=("local.fragment" if tgt_sc == "reg" else "shared.dyn"))
        # Explicit SMEM bridge (`mech3_smem_new_buf`): fragment -> new shared.dyn bridge before WGMMA/Store!
        elif cur_sc == "reg" and tgt_sc == "shared":
            if any(layout_plan.contracts[e.id].call_action == "mech3_smem_new_buf" for e in es):
                smem_br = tirx.decl_buffer(
                    shape=list(buf.shape), dtype=str(buf.dtype),
                    name=f"{bname}_lp_smem", scope="shared.dyn",
                )
                bridge_edges[bname] = (buf, smem_br)

    if scope_rebind:
        new_body = _replace_buffers_in_stmt(root.body, scope_rebind)
        new_allocs = [scope_rebind.get(str(b.name), b) for b in root.alloc_buffers]
        cur = _update_root_sblock(cur, new_alloc_buffers=new_allocs, new_root_body=new_body)

    if bridge_edges:
        root = _find_root_sblock(cur)
        # Resolve exact registered copy op from existing calls in the PrimFunc (always safe across TileLang versions!)
        found_copy_op: list[Any] = []
        post_order_visit(root.body, lambda n: (
            found_copy_op.append(n.op) if isinstance(n, tirx.Call) and str(n.op.name) in ("tl.tileop.copy", "tl.copy") else None
        ))
        if found_copy_op:
            c_op = found_copy_op[0]

            def _insert_bridge(node: Any) -> Any:
                if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
                    op = str(node.value.op.name)
                    args = list(node.value.args)
                    if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 2:
                        copies: list[Any] = []
                        new_args = list(args)
                        for arg_i in (0, 1):
                            rbn = _region_buf_name(args[arg_i])
                            if rbn in bridge_edges:
                                orig_b, smem_b = bridge_edges[rbn]
                                copies.append(tirx.Evaluate(tirx.Call(
                                    "handle", c_op,
                                    [_make_full_region(orig_b, 1), _make_full_region(smem_b, 2),
                                     tirx.IntImm("int32", -1), tirx.IntImm("bool", 0), tirx.IntImm("int32", 0)],
                                )))
                                new_args[arg_i] = _make_full_region(smem_b, _as_int(args[arg_i].args[1], 1))
                        if copies:
                            new_gemm = tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))
                            return tirx.SeqStmt([*copies, new_gemm])
                return None

            new_body = ir_transform(root.body, None, _insert_bridge, ["tirx.Evaluate"])
            extra_allocs = [smem_b for _, smem_b in bridge_edges.values()]
            cur = _update_root_sblock(cur, new_alloc_buffers=list(root.alloc_buffers) + extra_allocs, new_root_body=new_body)

    return cur


def _lower_smem_to_frag_copy_split(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    frag_alias_pairs: list[tuple[str, str]],
) -> Any:
    """Split multi-source SMEM-reading 2D `T.Parallel` fragment producers into explicit `T.copy(S, F)` +
    register-only `T.Parallel` so TileLang emits wide vectorized SMEM loads (`ldmatrix` / `ld.shared.v4`)
    instead of scalar `ld.shared` inside fused elementwise loops (e.g., Gated GEMM `A_f = X_s * G_s`).
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform, post_order_visit

    root = _find_root_sblock(func)
    if root is None:
        return func
    allocs = {str(b.name): b for b in root.alloc_buffers}

    # Resolve registered `tl.tileop.copy` op + canonical tail args from existing copies in the PrimFunc
    copy_proto: list[Any] = []
    post_order_visit(root.body, lambda n: (
        copy_proto.append(n)
        if not copy_proto and isinstance(n, tirx.Call) and str(n.op.name) in ("tl.tileop.copy", "tl.copy") and len(n.args) >= 2
        else None
    ))
    if not copy_proto:
        return func
    c_op = copy_proto[0].op
    c_tail = list(copy_proto[0].args[2:])

    # Shared buffers explicitly scheduled as direct SMEM-to-reg loads (`ldsm` / `prepack_hbm_shared`)
    ldsm_smem_bufs: set[str] = set()
    for eid, contract in layout_plan.contracts.items():
        if contract.loop_depth <= 0 or contract.scope != "shared":
            continue
        if contract.call_action in ("mech2_g2s_ldsm", "mech2_prepack_hbm_shared"):
            edge = graph.edges.get(eid)
            if edge is not None and edge.buffer_name:
                ldsm_smem_bufs.add(edge.buffer_name)
    if not ldsm_smem_bufs:
        return func

    extra_allocs: list[Any] = []
    extra_alloc_by_name: dict[str, Any] = {}

    def _get_or_make_frag(src_buf: Any) -> Any:
        fname = f"{src_buf.name}_lp_ldsm_f"
        if fname in extra_alloc_by_name:
            return extra_alloc_by_name[fname]
        fb = tirx.decl_buffer(
            shape=list(src_buf.shape),
            dtype=str(src_buf.dtype),
            name=fname,
            scope="local.fragment",
        )
        extra_allocs.append(fb)
        extra_alloc_by_name[fname] = fb
        return fb

    def _split_parallel(node: Any) -> Any:
        if not (isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL)):
            return None
        inner = node.body
        if not (isinstance(inner, tirx.For) and int(inner.kind) == int(tirx.ForKind.PARALLEL)):
            return None
        st = inner.body
        if not isinstance(st, tirx.BufferStore):
            return None
        dst_buf = st.buffer
        dst_name = str(dst_buf.name)
        if dst_name not in allocs or "fragment" not in str(dst_buf.scope()) or len(dst_buf.shape) != 2:
            return None
        vi, vj = node.loop_var, inner.loop_var
        if len(st.indices) != 2 or str(st.indices[0]) != str(vi) or str(st.indices[1]) != str(vj):
            return None

        # Collect all 2D shared buffer loads in `st.value`
        all_smem_names: set[str] = set()
        id_eligible: list[str] = []
        reads_dst = [False]

        def _scan(e: Any) -> None:
            if isinstance(e, tirx.BufferLoad):
                bn = str(e.buffer.name)
                if bn == dst_name:
                    reads_dst[0] = True
                b = allocs.get(bn)
                if b is not None and "shared" in str(b.scope()) and len(b.shape) == 2:
                    all_smem_names.add(bn)
                    if (
                        bn in ldsm_smem_bufs
                        and bn not in id_eligible
                        and len(e.indices) == 2
                        and str(e.indices[0]) == str(vi)
                        and str(e.indices[1]) == str(vj)
                        and str(b.dtype) == str(dst_buf.dtype)
                        and _as_int(b.shape[0], -1) == _as_int(dst_buf.shape[0], -2)
                        and _as_int(b.shape[1], -1) == _as_int(dst_buf.shape[1], -2)
                    ):
                        id_eligible.append(bn)

        post_order_visit(st.value, _scan)
        # Only split multi-source SMEM elementwise loops (2+ 2D shared inputs) where at least one is identity-indexed
        if len(all_smem_names) < 2 or not id_eligible:
            return None

        copies: list[Any] = []
        src_to_frag: dict[str, Any] = {}
        reused_dst = False
        for bn in id_eligible:
            sb = allocs[bn]
            if not reused_dst and not reads_dst[0]:
                fb = dst_buf
                reused_dst = True
            else:
                fb = _get_or_make_frag(sb)
                frag_alias_pairs.append((str(fb.name), dst_name))
            src_to_frag[bn] = fb
            copies.append(tirx.Evaluate(tirx.Call(
                "handle", c_op,
                [_make_full_region(sb, 1), _make_full_region(fb, 2), *c_tail],
            )))

        def _rebind_loads(e: Any) -> Any:
            if isinstance(e, tirx.BufferLoad) and str(e.buffer.name) in src_to_frag:
                if len(e.indices) == 2 and str(e.indices[0]) == str(vi) and str(e.indices[1]) == str(vj):
                    return tirx.BufferLoad(src_to_frag[str(e.buffer.name)], e.indices, e.predicate)
            return None

        new_st = ir_transform(st, None, _rebind_loads, ["tirx.BufferLoad"])
        new_par = tirx.For(
            vi, node.min, node.extent, tirx.ForKind.PARALLEL,
            tirx.For(vj, inner.min, inner.extent, tirx.ForKind.PARALLEL, new_st),
        )
        return tirx.SeqStmt([*copies, new_par])

    new_body = ir_transform(root.body, None, _split_parallel, ["tirx.For"])
    # Flatten nested SeqStmts so `pipeline_lower.py` schedules each T.copy and T.Parallel as top-level loop stmts!
    new_body = ir_transform(
        new_body, None,
        lambda n: _clean_seq(list(n.seq)) if isinstance(n, tirx.SeqStmt) else None,
        ["tirx.SeqStmt"],
    )
    if not extra_allocs and new_body.same_as(root.body):
        return func
    return _update_root_sblock(func, new_alloc_buffers=list(root.alloc_buffers) + extra_allocs, new_root_body=new_body)


def _lower_store_shell_elimination(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
) -> Any:
    """Eliminate epilogue `C_s` SMEM shell when a Store edge selects `scope == "reg"`!

    Handles BOTH:
    - Direct copy `T.copy(C_f, C_s); T.copy(C_s, Y[...])` -> `T.copy(C_f, Y[...])`
    - Transposed epilogue `for i, j in T.Parallel: C_s[i, j] = Cast(CT_f[j, i]); T.copy(C_s, Y[...])`
      -> `for i, j in T.Parallel: Y[by*BM+i, bx*BN+j] = Cast(CT_f[j, i])`
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    root = _find_root_sblock(func)
    if root is None:
        return func
    allocs = {str(b.name): b for b in root.alloc_buffers}

    # Find shared buffers whose Store edge chose scope == "reg"
    store_reg_bufs: set[str] = set()
    for e in graph.edges.values():
        dst_n = graph.nodes[e.dst_op]
        if dst_n.kind != "store" or e.id not in layout_plan.contracts:
            continue
        if layout_plan.contracts[e.id].scope != "reg":
            continue
        bn = e.buffer_name
        if bn in allocs and "shared" in str(allocs[bn].scope()):
            # Only eliminate if `bn` is exclusively used by this store chain (no other consumer edges)
            other_uses = [oe for oe in graph.edges.values() if oe.buffer_name == bn and oe.id != e.id]
            if not other_uses:
                store_reg_bufs.add(bn)
    if not store_reg_bufs:
        return func

    def _fuse_epilogue(node: Any) -> Any:
        if not isinstance(node, tirx.SeqStmt):
            return None
        stmts = list(node.seq)
        out: list[Any] = []
        i = 0
        changed = False
        while i < len(stmts):
            st = stmts[i]
            if i + 1 < len(stmts):
                nxt = stmts[i + 1]
                # Check if `nxt` is `T.copy(C_s, Y[...])`
                if (
                    isinstance(nxt, tirx.Evaluate)
                    and isinstance(nxt.value, tirx.Call)
                    and str(nxt.value.op.name) in ("tl.tileop.copy", "tl.copy")
                    and len(nxt.value.args) >= 2
                ):
                    s_bn = _region_buf_name(nxt.value.args[0])
                    if s_bn in store_reg_bufs and isinstance(nxt.value.args[1], tirx.Call) and nxt.value.args[1].args:
                        y_load = nxt.value.args[1].args[0]
                        if isinstance(y_load, tirx.BufferLoad):
                            # Case 1: `st` is `T.copy(C_f, C_s)` -> fuse into `T.copy(C_f, Y[...])`!
                            if (
                                isinstance(st, tirx.Evaluate)
                                and isinstance(st.value, tirx.Call)
                                and str(st.value.op.name) in ("tl.tileop.copy", "tl.copy")
                                and len(st.value.args) >= 2
                                and _region_buf_name(st.value.args[1]) == s_bn
                            ):
                                out.append(tirx.Evaluate(tirx.Call(
                                    nxt.value.dtype, nxt.value.op,
                                    [st.value.args[0], nxt.value.args[1], *nxt.value.args[2:]],
                                )))
                                i += 2
                                changed = True
                                continue
                            # Case 2: `st` is 2D `T.Parallel` writing `C_s[lp_i, lp_j] = val` -> write directly to `Y[...]`!
                            if (
                                isinstance(st, tirx.For) and int(st.kind) == int(tirx.ForKind.PARALLEL)
                                and isinstance(st.body, tirx.For) and int(st.body.kind) == int(tirx.ForKind.PARALLEL)
                                and isinstance(st.body.body, tirx.BufferStore)
                                and str(st.body.body.buffer.name) == s_bn
                                and len(st.body.body.indices) == 2
                                and len(y_load.indices) >= 2
                            ):
                                bs = st.body.body
                                g_idx = list(y_load.indices)
                                g_idx[-2] = g_idx[-2] + bs.indices[0]
                                g_idx[-1] = g_idx[-1] + bs.indices[1]
                                new_bs = tirx.BufferStore(y_load.buffer, bs.value, g_idx, bs.predicate)
                                inner = tirx.For(st.body.loop_var, st.body.min, st.body.extent, tirx.ForKind.PARALLEL, new_bs)
                                out.append(tirx.For(st.loop_var, st.min, st.extent, tirx.ForKind.PARALLEL, inner))
                                i += 2
                                changed = True
                                continue
            out.append(st)
            i += 1
        return _clean_seq(out) if changed else None

    new_body = ir_transform(root.body, None, _fuse_epilogue, ["tirx.SeqStmt"])
    used = _collect_used_buffer_names(new_body)
    new_allocs = [b for b in root.alloc_buffers if str(b.name) in used]
    return _update_root_sblock(func, new_alloc_buffers=new_allocs, new_root_body=new_body)


def _lower_node_pis(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    handled_nodes: set[int],
) -> Any:
    """General fallback rewriter for any remaining `layout_plan.node_pis` not already handled by
    `wgmma_bilinear_dual` / `gemm_transpose_dual` / `paired_contraction_k`.

    Applies exact `f2_perm_2d_to_tir_expr` to `T.Parallel` loops writing mutated 2D `elem`/`cast` buffers.
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    pending = {
        nid: pi for nid, pi in layout_plan.node_pis.items()
        if nid not in handled_nodes and nid in graph.nodes and (not pi[0].is_identity() or pi[1] != 0)
    }
    if not pending:
        return func

    root = _find_root_sblock(func)
    if root is None:
        return func

    buf_pi: dict[str, tuple[tuple[int, int], tuple[int, ...], int]] = {}
    for nid, (P_mat, c_off) in pending.items():
        n = graph.nodes[nid]
        if n.kind not in ("elem", "cast") or len(n.shape) != 2:
            continue
        db = n.attrs.get("dst_buffer", "")
        if db:
            buf_pi[db] = ((int(n.shape[0]), int(n.shape[1])), P_mat.rows, int(c_off))
    if not buf_pi:
        return func

    # When lowering a full solved `LayoutPlan` (`layout_plan.contracts` non-empty), only rewrite
    # logical indices of `db` when a downstream consumer explicitly cancels `P` (`mech3_smem_new_buf`
    # bridge or pure transpose `trans_A/B` flip). Pure upward layout-propagation steps (`cast_up` /
    # `elem_up` with `mech2_g2s_ldsm` on input and unpermuted `mma.rhs` on output) are already
    # realized physically via `layout_map` — permuting logical indices without consumer cancellation
    # would scramble the operand tensor!
    bridge_unperm: dict[tuple[str, str], tuple[tuple[int, int], tuple[int, ...], int]] = {}
    gemm_trans_cancel: set[str] = set()
    if layout_plan.contracts:
        from laypipe.core.f2_core import invert_f2, matvec_f2
        from laypipe.core.ir import F2Matrix, axis_perm_view_matrix

        folded = graph.attrs.get("folded_copies", ())
        cancelled_bufs: set[str] = set()
        for nid, (P_mat, c_off) in pending.items():
            n = graph.nodes[nid]
            db = n.attrs.get("dst_buffer", "")
            if db not in buf_pi:
                continue
            sh = (int(n.shape[0]), int(n.shape[1]))
            P_inv = invert_f2(F2Matrix(rows=P_mat.rows, n_cols=P_mat.n_cols))
            if P_inv is None:
                continue
            c_inv = matvec_f2(P_inv, int(c_off))
            trans_mat = axis_perm_view_matrix(sh, (1, 0))
            is_pure_t = (trans_mat is not None and P_mat.rows == trans_mat.rows and int(c_off) == 0)

            for oe in graph.out_edges(nid):
                oc = layout_plan.contracts.get(oe.id)
                if oc is not None and oc.call_action == "mech3_smem_new_buf":
                    for fc in folded:
                        if fc["src_buf"] == db and fc["dst_buf"] == oe.buffer_name:
                            bridge_unperm[(db, oe.buffer_name)] = (sh, P_inv.rows, c_inv)
                            cancelled_bufs.add(db)
                if is_pure_t and oe.view_perm == (1, 0) and graph.nodes[oe.dst_op].kind in ("mma", "wgmma"):
                    if oe.buffer_name == db and sh[0] == sh[1]:
                        gemm_trans_cancel.add(db)
                        cancelled_bufs.add(db)

        buf_pi = {db: v for db, v in buf_pi.items() if db in cancelled_bufs}
        if not buf_pi:
            return func

    def _rw_parallel(node: Any) -> Any:
        if isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL):
            if isinstance(node.body, tirx.For) and int(node.body.kind) == int(tirx.ForKind.PARALLEL):
                bs = node.body.body
                if isinstance(bs, tirx.BufferStore) and str(bs.buffer.name) in buf_pi and len(bs.indices) == 2:
                    sh, p_rows, c_off = buf_pi[str(bs.buffer.name)]
                    vi, vj = node.loop_var, node.body.loop_var
                    i_p, j_p = f2_perm_2d_to_tir_expr(vi, vj, sh, p_rows, c_off)

                    def _remap_load(e: Any) -> Any:
                        if isinstance(e, tirx.BufferLoad):
                            if len(e.indices) == 2:
                                if str(e.indices[0]) == str(vi) and str(e.indices[1]) == str(vj):
                                    return tirx.BufferLoad(e.buffer, [i_p, j_p], e.predicate)
                                if str(e.indices[0]) == str(vj) and str(e.indices[1]) == str(vi):
                                    return tirx.BufferLoad(e.buffer, [j_p, i_p], e.predicate)
                            elif len(e.indices) == 1:
                                if str(e.indices[0]) == str(vi):
                                    return tirx.BufferLoad(e.buffer, [i_p], e.predicate)
                                if str(e.indices[0]) == str(vj):
                                    return tirx.BufferLoad(e.buffer, [j_p], e.predicate)
                        return None

                    new_bs = ir_transform(bs, None, _remap_load, ["tirx.BufferLoad"])
                    inner = tirx.For(vj, node.body.min, node.body.extent, tirx.ForKind.PARALLEL, new_bs)
                    return tirx.For(vi, node.min, node.extent, tirx.ForKind.PARALLEL, inner)
        return None

    new_body = ir_transform(root.body, None, _rw_parallel, ["tirx.For"])

    if bridge_unperm or gemm_trans_cancel:
        allocs = {str(b.name): b for b in root.alloc_buffers}
        if True:
            def _rw_consumers(node: Any) -> Any:
                if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
                    op = str(node.value.op.name)
                    args = list(node.value.args)
                    if op in ("tl.tileop.copy", "tl.copy") and len(args) >= 2:
                        sb, db_dst = _region_buf_name(args[0]), _region_buf_name(args[1])
                        if sb and db_dst and (sb, db_dst) in bridge_unperm and sb in allocs and db_dst in allocs:
                            sh_b, pinv_r, cinv_v = bridge_unperm[(sb, db_dst)]
                            src_buf, dst_buf = allocs[sb], allocs[db_dst]
                            vi = tirx.Var("lp_ui", "int32")
                            vj = tirx.Var("lp_uj", "int32")
                            ri, rj = f2_perm_2d_to_tir_expr(vi, vj, sh_b, pinv_r, cinv_v)
                            val: Any = tirx.BufferLoad(src_buf, [ri, rj])
                            if str(src_buf.dtype) != str(dst_buf.dtype):
                                val = tirx.Cast(str(dst_buf.dtype), val)
                            st = tirx.BufferStore(dst_buf, val, [vi, vj])
                            inner = tirx.For(vj, tirx.IntImm("int32", 0), dst_buf.shape[1], tirx.ForKind.PARALLEL, st)
                            return tirx.For(vi, tirx.IntImm("int32", 0), dst_buf.shape[0], tirx.ForKind.PARALLEL, inner)
                    if gemm_trans_cancel and op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(args) >= 5:
                        ra, rb = _region_buf_name(args[0]), _region_buf_name(args[1])
                        if ra in gemm_trans_cancel or rb in gemm_trans_cancel:
                            new_args = list(args)
                            if ra in gemm_trans_cancel:
                                new_args[3] = tirx.IntImm("bool", int(not bool(_as_int(args[3], 0))))
                            if rb in gemm_trans_cancel:
                                new_args[4] = tirx.IntImm("bool", int(not bool(_as_int(args[4], 0))))
                            return tirx.Evaluate(tirx.Call(node.value.dtype, node.value.op, new_args))
                return None

            new_body = ir_transform(new_body, None, _rw_consumers, ["tirx.Evaluate"])

    return _update_root_sblock(func, new_root_body=new_body)


def _eval_1var_tir_int(expr: Any, var_name: str, val: int) -> int | None:
    """Evaluate a pure 1-variable integer TVM PrimExpr at `var_name = val` (returns None if unsupported)."""
    from tvm import tirx

    if isinstance(expr, tirx.IntImm):
        return int(expr.value)
    if isinstance(expr, tirx.Var):
        return val if str(expr.name) == var_name else None
    if isinstance(expr, tirx.Add):
        a, b = _eval_1var_tir_int(expr.a, var_name, val), _eval_1var_tir_int(expr.b, var_name, val)
        return (a + b) if (a is not None and b is not None) else None
    if isinstance(expr, tirx.Sub):
        a, b = _eval_1var_tir_int(expr.a, var_name, val), _eval_1var_tir_int(expr.b, var_name, val)
        return (a - b) if (a is not None and b is not None) else None
    if isinstance(expr, tirx.Mul):
        a, b = _eval_1var_tir_int(expr.a, var_name, val), _eval_1var_tir_int(expr.b, var_name, val)
        return (a * b) if (a is not None and b is not None) else None
    if isinstance(expr, tirx.FloorDiv):
        a, b = _eval_1var_tir_int(expr.a, var_name, val), _eval_1var_tir_int(expr.b, var_name, val)
        return (a // b) if (a is not None and b is not None and b != 0) else None
    if isinstance(expr, tirx.FloorMod):
        a, b = _eval_1var_tir_int(expr.a, var_name, val), _eval_1var_tir_int(expr.b, var_name, val)
        return (a % b) if (a is not None and b is not None and b != 0) else None
    if isinstance(expr, tirx.Call) and len(expr.args) == 2:
        op_n = str(expr.op.name)
        a, b = _eval_1var_tir_int(expr.args[0], var_name, val), _eval_1var_tir_int(expr.args[1], var_name, val)
        if a is None or b is None:
            return None
        if "bitwise_xor" in op_n:
            return a ^ b
        if "bitwise_and" in op_n:
            return a & b
        if "bitwise_or" in op_n:
            return a | b
    return None


def _lower_smem_2d_vectorized_transpose(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    swizzled_smem_bufs: set[str],
) -> Any:
    """Lower 8-bit 2D SMEM-to-SMEM transpose `T.Parallel(H, W)` (`dst[i, j] = src[j_expr, i]`) into
    a bank-conflict-free 2D bilateral vectorized micro-tile (`loc[vr, vc]` + `loc_t[vc, vr]`).

    - Eliminates scalar `ld.shared.b8` / `st.shared.b8` (`64 + 64 -> 0`), emitting `ld.shared.b32` +
      in-register `prmt.b32` + 128-bit `st.shared.v4.b32`!
    - Folds any intra-block `paired_contraction_k` bit permutation (`j_expr = P_k(j)`) into compile-time
      constant register indexing `loc_t[c, r] = loc[perm_table[r], c]` at 0 runtime instructions!
    - Applies diagonal tile swizzle `ib_e = ib ^ (jb * shift)` for 0-way SMEM bank conflicts on both
      source read and transposed destination write, while preserving Swizzle-128B TMA on `src`!
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    root = _find_root_sblock(func)
    if root is None:
        return func
    allocs = {str(b.name): b for b in root.alloc_buffers}

    # Resolve any algebraic `transpose_microtile=(vr, vc)` hints from LayPipe Core contracts
    hint_micro: dict[str, tuple[int, int]] = {}
    for eid, c in layout_plan.contracts.items():
        if len(c.transpose_microtile) == 2 and eid in graph.edges:
            bn = graph.edges[eid].buffer_name
            if bn:
                hint_micro[bn] = (int(c.transpose_microtile[0]), int(c.transpose_microtile[1]))

    extra_locals: list[Any] = []
    seen_local_names: set[str] = {str(b.name) for b in root.alloc_buffers}

    def _rw_transpose(node: Any) -> Any:
        if not (isinstance(node, tirx.For) and int(node.kind) == int(tirx.ForKind.PARALLEL)):
            return None
        inner = node.body
        if not (isinstance(inner, tirx.For) and int(inner.kind) == int(tirx.ForKind.PARALLEL)):
            return None
        st = inner.body
        if not isinstance(st, tirx.BufferStore):
            return None
        val = st.value
        if not isinstance(val, tirx.BufferLoad):
            return None

        dst_buf = st.buffer
        src_buf = val.buffer
        dst_name, src_name = str(dst_buf.name), str(src_buf.name)
        if dst_name == src_name or dst_name not in allocs or src_name not in allocs:
            return None
        if "shared" not in str(dst_buf.scope()) or "shared" not in str(src_buf.scope()):
            return None
        if str(dst_buf.dtype) != str(src_buf.dtype) or _tir_dtype_bits(str(dst_buf.dtype)) != 8:
            return None
        if len(dst_buf.shape) != 2 or len(src_buf.shape) != 2:
            return None
        if len(st.indices) != 2 or len(val.indices) != 2:
            return None

        vi, vj = node.loop_var, inner.loop_var
        h_dim = _as_int(node.extent, 0)
        w_dim = _as_int(inner.extent, 0)
        if _as_int(node.min, -1) != 0 or _as_int(inner.min, -1) != 0:
            return None
        if (
            h_dim != _as_int(dst_buf.shape[0], -1)
            or w_dim != _as_int(dst_buf.shape[1], -1)
            or w_dim != _as_int(src_buf.shape[0], -1)
            or h_dim != _as_int(src_buf.shape[1], -1)
        ):
            return None
        # Must match `dst[i, j] = src[j_expr, i]`
        if str(st.indices[0]) != str(vi) or str(st.indices[1]) != str(vj):
            return None
        if str(val.indices[1]) != str(vi):
            return None

        vr, vc = hint_micro.get(dst_name, (16, 4))
        if w_dim % vr != 0 or h_dim % vc != 0 or vr < 4 or vc < 4:
            return None
        n_ib = h_dim // vc
        n_jb = w_dim // vr
        if n_ib * n_jb < 32:
            return None

        # Verify `val.indices[0]` is either `j` or an exact periodic block permutation of period `vr`
        j_expr = val.indices[0]
        if isinstance(j_expr, tirx.Var) and str(j_expr.name) == str(vj.name):
            perm_table = tuple(range(vr))
        else:
            table: list[int] = []
            for r in range(vr):
                ev = _eval_1var_tir_int(j_expr, str(vj.name), r)
                if ev is None or not (0 <= ev < vr):
                    return None
                table.append(ev)
            if len(set(table)) != vr:
                return None
            # Verify periodicity across every block `jb in 1..n_jb-1`
            for jb_i in range(1, n_jb):
                base = jb_i * vr
                for r in range(vr):
                    ev = _eval_1var_tir_int(j_expr, str(vj.name), base + r)
                    if ev != base + table[r]:
                        return None
            perm_table = tuple(table)

        # Allocate unique thread-private `local` micro-tile buffers `(vr, vc)` and `(vc, vr)`
        loc_base = f"{dst_name}_lp_loc"
        suffix = 0
        while f"{loc_base}{suffix}" in seen_local_names or f"{loc_base}{suffix}_t" in seen_local_names:
            suffix += 1
        loc_name = f"{loc_base}{suffix}"
        loct_name = f"{loc_base}{suffix}_t"
        seen_local_names.add(loc_name)
        seen_local_names.add(loct_name)
        loc_buf = tirx.decl_buffer(
            shape=[tirx.IntImm("int32", vr), tirx.IntImm("int32", vc)],
            dtype=str(dst_buf.dtype),
            name=loc_name,
            scope="local",
        )
        loct_buf = tirx.decl_buffer(
            shape=[tirx.IntImm("int32", vc), tirx.IntImm("int32", vr)],
            dtype=str(dst_buf.dtype),
            name=loct_name,
            scope="local",
        )
        extra_locals.extend([loc_buf, loct_buf])
        swizzled_smem_bufs.add(src_name)

        v_ib = tirx.Var("lp_ib", "int32")
        v_jb = tirx.Var("lp_jb", "int32")
        # Diagonal tile swizzle `ib_e = ib ^ (jb * shift)` -> 0-way SMEM bank conflicts on both read & write!
        if (n_ib & (n_ib - 1)) == 0 and (n_jb & (n_jb - 1)) == 0 and n_jb > 1:
            if n_ib >= n_jb:
                shift = n_ib // n_jb
                jb_term = v_jb if shift == 1 else (v_jb * tirx.IntImm("int32", shift))
                ib_e: Any = tirx.bitwise_xor(v_ib, jb_term)
            else:
                ib_e = tirx.bitwise_xor(v_ib, tirx.floormod(v_jb, tirx.IntImm("int32", n_ib)))
        else:
            ib_e = v_ib

        # Phase 1: Vectorized read `src[jb*vr + r, ib_e*vc + c] -> loc[r, c]`
        r_rd = tirx.Var("lp_r", "int32")
        c_rd = tirx.Var("lp_c", "int32")
        rd_store = tirx.BufferStore(
            loc_buf,
            tirx.BufferLoad(
                src_buf,
                [v_jb * tirx.IntImm("int32", vr) + r_rd, ib_e * tirx.IntImm("int32", vc) + c_rd],
            ),
            [r_rd, c_rd],
        )
        rd_loop = tirx.For(
            r_rd, tirx.IntImm("int32", 0), tirx.IntImm("int32", vr), tirx.ForKind.UNROLLED,
            tirx.For(
                c_rd, tirx.IntImm("int32", 0), tirx.IntImm("int32", vc), tirx.ForKind.VECTORIZED,
                rd_store,
            ),
        )

        # Phase 2: In-register transpose + compile-time `P_k` reorder `loc[perm_table[r], c] -> loc_t[c, r]`
        c_tr = tirx.Var("lp_ct", "int32")
        tr_stmts = [
            tirx.BufferStore(
                loct_buf,
                tirx.BufferLoad(loc_buf, [tirx.IntImm("int32", perm_table[r_i]), c_tr]),
                [c_tr, tirx.IntImm("int32", r_i)],
            )
            for r_i in range(vr)
        ]
        tr_loop = tirx.For(
            c_tr, tirx.IntImm("int32", 0), tirx.IntImm("int32", vc), tirx.ForKind.UNROLLED,
            tirx.SeqStmt(tr_stmts),
        )

        # Phase 3: 128-bit vectorized write `loc_t[c, r] -> dst[ib_e*vc + c, jb*vr + r]`
        c_wr = tirx.Var("lp_cw", "int32")
        r_wr = tirx.Var("lp_rw", "int32")
        wr_store = tirx.BufferStore(
            dst_buf,
            tirx.BufferLoad(loct_buf, [c_wr, r_wr]),
            [ib_e * tirx.IntImm("int32", vc) + c_wr, v_jb * tirx.IntImm("int32", vr) + r_wr],
        )
        wr_loop = tirx.For(
            c_wr, tirx.IntImm("int32", 0), tirx.IntImm("int32", vc), tirx.ForKind.UNROLLED,
            tirx.For(
                r_wr, tirx.IntImm("int32", 0), tirx.IntImm("int32", vr), tirx.ForKind.VECTORIZED,
                wr_store,
            ),
        )

        return tirx.For(
            v_ib, tirx.IntImm("int32", 0), tirx.IntImm("int32", n_ib), tirx.ForKind.PARALLEL,
            tirx.For(
                v_jb, tirx.IntImm("int32", 0), tirx.IntImm("int32", n_jb), tirx.ForKind.PARALLEL,
                tirx.SeqStmt([rd_loop, tr_loop, wr_loop]),
            ),
        )

    new_body = ir_transform(root.body, None, _rw_transpose, ["tirx.For"])
    if not extra_locals:
        return func
    return _update_root_sblock(
        func,
        new_alloc_buffers=list(root.alloc_buffers) + extra_locals,
        new_root_body=new_body,
    )


def _inject_b1_layout_map(
    func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec,
    *,
    lock_fragments: bool = False,
    transposed_bufs: set[str] | None = None,
    paired_k_bufs: set[str] | None = None,
    linear_smem_bufs: set[str] | None = None,
    swizzled_smem_bufs: set[str] | None = None,
    frag_alias_pairs: list[tuple[str, str]] | None = None,
) -> Any:
    """Route B1 Full Strict Lock-In: write LayPipe's exact SMEM `T.Layout` (and Fragment `T.Fragment`
    when `lock_fragments=True`) into `SBlock.annotations['layout_map']` (`strict_layout_map`),
    turning TileLang `LayoutInference` from a heuristic solver into a strict validator + loop adapter!
    """
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit
    from tilelang.layout import swizzle as tl_sw
    from laypipe.core.f2_core import apply_view_forward
    from laypipe.core.infer import infer_conflicts
    from laypipe.core.ir import axis_perm_view_matrix

    t_bufs = transposed_bufs or set()
    pk_bufs = paired_k_bufs or set()
    lin_smem = linear_smem_bufs or set()
    swz_smem = swizzled_smem_bufs or set()
    f_aliases = frag_alias_pairs or []

    root = _find_root_sblock(func)
    if root is None:
        return func

    allocs = {str(b.name): b for b in root.alloc_buffers}
    layout_map: dict[Any, Any] = {}
    if root.annotations and "layout_map" in root.annotations:
        layout_map.update(dict(root.annotations["layout_map"]))

    # Inspect post-rewrite TIR to identify exact WGMMA A / B / C buffers and reduction outputs
    wgmma_a_bufs: set[str] = set()
    wgmma_b_bufs: set[str] = set()
    wgmma_c_bufs: set[str] = set()
    reduce_dst_bufs: set[str] = set()

    def _scan(n: Any) -> None:
        if isinstance(n, tirx.Call):
            op = str(n.op.name)
            if op in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(n.args) >= 3:
                ra, rb, rc = _region_buf_name(n.args[0]), _region_buf_name(n.args[1]), _region_buf_name(n.args[2])
                if ra:
                    wgmma_a_bufs.add(ra)
                if rb:
                    wgmma_b_bufs.add(rb)
                if rc:
                    wgmma_c_bufs.add(rc)
            elif "reduce" in op and len(n.args) >= 2:
                rd = _region_buf_name(n.args[1])
                if rd:
                    reduce_dst_bufs.add(rd)

    post_order_visit(root.body, _scan)

    # 1. Lock ALL SMEM buffers from LayPipe `CarrierContract`s via exact `f2_smem_to_tl_layout`!
    for eid, contract in layout_plan.contracts.items():
        if contract.scope != "shared":
            continue
        edge = graph.edges.get(eid)
        if edge is None or not edge.buffer_name:
            continue
        bname = edge.buffer_name
        buf = allocs.get(bname)
        if buf is None or "shared" not in str(buf.scope()) or len(buf.shape) < 2:
            continue
        if buf.data in layout_map:
            continue
        is_wgmma_op = (bname in wgmma_a_bufs) or (bname in wgmma_b_bufs)
        is_tma = bool(contract.can_async_copy and (arch.supports_tma or arch.mma_isa != "wgmma"))
        elem_bits = int(edge.elem_bits)
        try:
            if bname in lin_smem:
                # Intra-tile 128-bit prepacked SMEM keeps each lane's 32B strictly contiguous -> linear layout!
                layout_map[buf.data] = tl_sw.make_linear_layout(buf)
            else:
                tl_lay = f2_smem_to_tl_layout(
                    buf, contract.smem_map, contract.swizzle, elem_bits,
                    is_wgmma_operand=is_wgmma_op, is_tma_copy=is_tma,
                )
                layout_map[buf.data] = tl_lay
        except Exception:
            continue

    # Also ensure any `linear_smem_bufs` (even if its contract wasn't iterated above) is locked linear!
    for bname in lin_smem:
        buf = allocs.get(bname)
        if buf is not None and "shared" in str(buf.scope()) and buf.data not in layout_map:
            layout_map[buf.data] = tl_sw.make_linear_layout(buf)

    # Ensure 2D vectorized-transpose source SMEM buffers (e.g. `V_s`, `V1_s`, `V2_s`) always receive
    # hardware Swizzle-128B/64B layout so Hopper emits full TMA (`cp.async.bulk.tensor`) with 0 bank conflicts!
    for bname in swz_smem:
        buf = allocs.get(bname)
        if buf is not None and "shared" in str(buf.scope()) and bname not in lin_smem:
            try:
                layout_map[buf.data] = tl_sw.make_swizzled_layout(buf)
            except Exception:
                pass

    # 2. Lock Fragment buffers via exact GF(2) inverse `f2_reg_to_tl_fragment` when single-group (`lock_fragments=True`)!
    #    (Under TileLang `WarpSpecialize=True`, upstream ProducerConsumerWarpSpecialized shifts consumer threads to
    #    [128, 256) without rebinding pre-annotated Fragments; on >128-thread multi-WG blocks GemmWarpPolicy::Square
    #    splits warpgroups across N, so skip fragment locking when WS is enabled or block_threads > 128.)
    block_threads = 128
    if root.annotations and "tl.launch_threads" in root.annotations and root.annotations["tl.launch_threads"]:
        block_threads = max(arch.warp_size, _as_int(root.annotations["tl.launch_threads"][0], 128))

    if lock_fragments and arch.mma_isa != "wgmma":
        # Ampere (`sm_80`, `mma.sync`) Route B1 Fragment Locking:
        # Match TileLang `GemmMMA` (`mma_macro_generator.py`) exact `(m_warp, n_warp)` warp partition,
        # contiguous warp tiles, and `mma_a` / `mma_b` / `mma_c` replicate factors across 128t & 256t!
        from laypipe.core.infer import compute_warp_partition

        num_warps_cta = max(1, block_threads // arch.warp_size)
        gemm_calls: list[tuple[str | None, str | None, str | None, bool, bool, int, int, int, int]] = []

        def _scan_ampere_gemms(n: Any) -> None:
            if isinstance(n, tirx.Call) and str(n.op.name) in ("tl.tileop.gemm", "tl.gemm", "tl.tileop.gemm_py") and len(n.args) >= 8:
                gemm_calls.append((
                    _region_buf_name(n.args[0]),
                    _region_buf_name(n.args[1]),
                    _region_buf_name(n.args[2]),
                    bool(_as_int(n.args[3], 0)),
                    bool(_as_int(n.args[4], 0)),
                    _as_int(n.args[5], 0),
                    _as_int(n.args[6], 0),
                    _as_int(n.args[7], 0),
                    _as_int(n.args[8], 0) if len(n.args) > 8 else 0,
                ))

        post_order_visit(root.body, _scan_ampere_gemms)
        for ra, rb, rc, ta, tb, gm_m, gm_n, _gm_k, pol in gemm_calls:
            part = compute_warp_partition(gm_m, gm_n, num_warps_cta, arch, policy=pol)
            if part is None:
                continue
            mw_a, nw_a = part
            for bn, role, is_tr in ((ra, "mma_a", ta), (rb, "mma_b", tb), (rc, "mma_c", False)):
                if not bn or bn not in allocs or bn in reduce_dst_bufs:
                    continue
                buf = allocs[bn]
                if "fragment" not in str(buf.scope()) or len(buf.shape) != 2 or buf.data in layout_map:
                    continue
                eb = _tir_dtype_bits(str(buf.dtype))
                if arch.mma_isa == "mfma":
                    frag = _build_amd_mfma_fragment(
                        (_as_int(buf.shape[0], 1), _as_int(buf.shape[1], 1)),
                        role, mw_a, nw_a, eb, arch=arch, transposed=is_tr,
                    )
                else:
                    frag = _build_ampere_mma_fragment(
                        (_as_int(buf.shape[0], 1), _as_int(buf.shape[1], 1)),
                        role, mw_a, nw_a, eb, transposed=is_tr,
                    )
                if frag is not None and int(frag.get_thread_size()) == block_threads:
                    layout_map[buf.data] = frag

        for dst_bn, src_bn in f_aliases:
            if dst_bn in allocs and src_bn in allocs:
                sb, db = allocs[src_bn], allocs[dst_bn]
                if sb.data in layout_map and db.data not in layout_map:
                    layout_map[db.data] = layout_map[sb.data]

    elif lock_fragments and block_threads <= 128:
        from laypipe.core.infer import _cta_warp_bits, _mma_rowcol_layout
        _, fwd, bwd = infer_conflicts(graph, arch)
        n_warp_cta = _cta_warp_bits(graph, arch)

        def _post_rewrite_layout(bn: str, eid: int, edge: Any) -> Any | None:
            # Post-rewrite WGMMA accumulators (`C_f`, `CT_f`, `C1T_f`) and dual-transposed WGMMA-RS LHS
            # buffers (`S_s -> S_f`) always hold native WGMMA layout in their post-rewrite `(M_post, N_post)` shape!
            if bn in wgmma_c_bufs:
                buf_sh = tuple(_as_int(d, 1) for d in allocs[bn].shape)
                if bn in t_bufs and len(buf_sh) == 2:
                    return _mma_rowcol_layout(buf_sh, int(edge.elem_bits), n_warp_cta, is_fp8_wgmma_a=False)
                return fwd.get(eid)
            if bn in wgmma_a_bufs and bn in t_bufs:
                buf_sh = tuple(_as_int(d, 1) for d in allocs[bn].shape)
                if len(buf_sh) == 2:
                    return _mma_rowcol_layout(
                        buf_sh, int(edge.elem_bits), n_warp_cta,
                        is_fp8_wgmma_a=(int(edge.elem_bits) == 8 and arch.mma_isa == "wgmma"),
                    )
            # For `paired_contraction_k` LHS (`S_s`), the K-perm was materialized in `T.Parallel`,
            # so post-rewrite `S_s` holds the native consumer WGMMA layout `bwd[eid]` directly!
            if bn in pk_bufs and eid in bwd:
                return bwd[eid]
            # For an edge terminating at `store`, `bwd[eid]` is the HBM Store layout, while on-chip `bn` holds `fwd[eid]`!
            if graph.nodes[edge.dst_op].kind == "store":
                lp_l = fwd.get(eid)
            else:
                lp_l = layout_plan.mutated_layouts.get(eid) or bwd.get(eid) or fwd.get(eid)
            if lp_l is None:
                return None
            # For non-accumulator buffers transposed by `wgmma_bilinear_dual` / `gemm_transpose_dual`,
            # map their GF(2) layout from pre-transpose `(M, N)` space into post-transpose `(N, M)` space!
            if bn in t_bufs and len(edge.shape) == 2 and edge.view_perm != (1, 0):
                return apply_view_forward(lp_l, axis_perm_view_matrix(edge.shape, (1, 0)), (1, 0))
            return lp_l

        # Map buffer_name -> solved LayPipe GF(2) Layout in post-rewrite coordinate space
        buf_to_lp: dict[str, tuple[Any, int]] = {}
        for eid, edge in graph.edges.items():
            bn = edge.buffer_name
            if not bn or bn not in allocs or "fragment" not in str(allocs[bn].scope()):
                continue
            lp_l = _post_rewrite_layout(bn, eid, edge)
            if lp_l is not None:
                buf_sh = tuple(_as_int(d, 1) for d in allocs[bn].shape)
                exp_sh = (edge.shape[1], edge.shape[0]) if (bn in t_bufs and len(edge.shape) == 2) else edge.shape
                if buf_sh == exp_sh:
                    buf_to_lp[bn] = (lp_l, int(edge.elem_bits))

        # Also cover folded fragment sources (e.g. `A_f` after `A_s` shell deletion, `W_f` after `W_s` deletion!)
        for fc in graph.attrs.get("folded_copies", ()):
            s_bn, d_bn = fc["src_buf"], fc["dst_buf"]
            if s_bn in allocs and "fragment" in str(allocs[s_bn].scope()) and s_bn not in buf_to_lp:
                for eid, edge in graph.edges.items():
                    if edge.buffer_name == d_bn:
                        lp_l = _post_rewrite_layout(s_bn, eid, edge)
                        if lp_l is not None:
                            buf_sh = tuple(_as_int(d, 1) for d in allocs[s_bn].shape)
                            exp_sh = (edge.shape[1], edge.shape[0]) if (s_bn in t_bufs and len(edge.shape) == 2) else edge.shape
                            if buf_sh == exp_sh:
                                buf_to_lp[s_bn] = (lp_l, int(edge.elem_bits))
                                break

        for bname, (lp_l, ebits) in buf_to_lp.items():
            buf = allocs[bname]
            if buf.data in layout_map or bname in reduce_dst_bufs:
                continue
            role = "wgmma_a" if bname in wgmma_a_bufs else ("wgmma_c" if bname in wgmma_c_bufs else "generic")
            try:
                frag = f2_reg_to_tl_fragment(tuple(_as_int(d, 1) for d in buf.shape), lp_l, role=role, elem_bits=ebits)
                if frag is not None and int(frag.get_thread_size()) == block_threads:
                    layout_map[buf.data] = frag
            except Exception:
                continue

        # Propagate locked Fragment onto paired alias buffers (e.g. `Wq_s_lp_f` matching `W_f`!)
        for dst_bn, src_bn in f_aliases:
            if dst_bn in allocs and src_bn in allocs:
                sb, db = allocs[src_bn], allocs[dst_bn]
                if sb.data in layout_map and db.data not in layout_map:
                    layout_map[db.data] = layout_map[sb.data]

    if not layout_map:
        return func
    return _update_root_sblock(func, extra_annotations={"layout_map": layout_map})


# ---------------------------------------------------------------------------
# 7. Unified Public Entry: `lower_tilelang_layout_plan(...)`
# ---------------------------------------------------------------------------

def lower_tilelang_layout_plan(
    prim_func: Any,
    graph: Graph,
    layout_plan: LayoutPlan,
    arch: ArchSpec = H100_SPEC,
    *,
    annotate_swizzle: bool = True,
    lock_fragments: bool = False,
) -> tuple[Any, dict[str, Callable[[Any], Any]]]:
    """Deterministically lower `layout_plan` onto `prim_func` (Route B1: strict `layout_map` lock-in ON by default!)."""
    if layout_plan.native_equivalent:
        return prim_func, {}

    cur = prim_func
    repack_fns: dict[str, Callable[[Any], Any]] = {}
    handled_nodes: set[int] = set()
    transposed_bufs: set[str] = set()
    paired_k_bufs: set[str] = set()
    linear_smem_bufs: set[str] = set()
    swizzled_smem_bufs: set[str] = set()
    frag_alias_pairs: list[tuple[str, str]] = []

    # 1. Apply algebraic graph rewrites (Marlin WGMMA dual, Two-GEMM transpose dual, FP8 PairedK)
    for rw in layout_plan.rewrites:
        kind = rw.get("kind", "")
        if kind == "wgmma_bilinear_dual":
            cur = _lower_wgmma_bilinear_dual(
                cur, graph, rw, layout_plan, repack_fns, arch,
                transposed_bufs, linear_smem_bufs, frag_alias_pairs,
            )
            handled_nodes.update(graph.nodes.keys())
        elif kind == "gemm_transpose_dual":
            cur = _lower_gemm_transpose_dual(cur, graph, rw, transposed_bufs)
            handled_nodes.update(graph.nodes.keys())
        elif kind == "paired_contraction_k":
            cur = _lower_paired_contraction_k(cur, graph, rw, repack_fns, arch=arch)
            if "lhs_edge" in rw:
                le = graph.edges[rw["lhs_edge"]]
                handled_nodes.add(le.src_op)
                handled_nodes.add(le.dst_op)
                if le.buffer_name:
                    paired_k_bufs.add(le.buffer_name)
            if "rhs_edge" in rw:
                re_pk = graph.edges[rw["rhs_edge"]]
                if graph.nodes[re_pk.src_op].kind in ("elem", "cast"):
                    handled_nodes.add(re_pk.src_op)

    # 2. Lower any remaining general `node_pis` GF(2) permutations on `elem`/`cast` nodes
    cur = _lower_node_pis(cur, graph, layout_plan, handled_nodes)

    # 2b. Ampere/CDNA (`arch.mma_isa != 'wgmma'`): SR dequant-GEMM intra-tile 128-bit PrepackHBM + FullCol
    if arch.mma_isa != "wgmma":
        cur = _lower_ampere_sr_dequant_prepack(
            cur, graph, layout_plan, repack_fns, arch,
            transposed_bufs, linear_smem_bufs, frag_alias_pairs,
        )

    # 2c. Apply general 2D warp/wavefront grid policies (`FullRow`/`FullCol`/`Square`) from `core/`
    if arch.supports_2d_warp_grid and layout_plan.warp_policies:
        cur = _apply_warp_policies(cur, graph, layout_plan, arch)

    # 3. Lower any standalone PrepackHBM static_weight repacks not covered by dual/paired rewrites
    cur = _lower_standalone_prepacks(cur, graph, layout_plan, repack_fns, transposed_bufs)

    # 4. Materialize shell-copy elimination, direct Load scope switches & SMEM scratch bridges
    cur = _lower_shell_copies_and_scopes(cur, graph, layout_plan)

    # 4b. Split multi-source SMEM-reading `T.Parallel` into explicit `T.copy(S, F)` + reg-only `T.Parallel`
    cur = _lower_smem_to_frag_copy_split(cur, graph, layout_plan, frag_alias_pairs)

    # 4c. Vectorize 8-bit 2D SMEM-to-SMEM transpose loops (`VT_s[i, j] = V_s[P_k(j), i]`) via
    #     bank-conflict-free bilateral micro-tile (`loc[16,4]` + `loc_t[4,16]`) + Swizzle TMA!
    cur = _lower_smem_2d_vectorized_transpose(cur, graph, layout_plan, swizzled_smem_bufs)

    # 5. Materialize Store epilogue `C_s` shell elimination when Store contract selects `scope == "reg"`
    cur = _lower_store_shell_elimination(cur, graph, layout_plan)

    # 6. Route B1: Lock LayPipe's exact SMEM `T.Layout` (and Fragment `T.Fragment` when `lock_fragments=True`
    #    or when in-loop G2R forces single-group execution!) into `SBlock.annotations['layout_map']`!
    if annotate_swizzle:
        eff_lock_frag = lock_fragments or has_inloop_global_to_frag_copy(cur)
        cur = _inject_b1_layout_map(
            cur, graph, layout_plan, arch,
            lock_fragments=eff_lock_frag,
            transposed_bufs=transposed_bufs,
            paired_k_bufs=paired_k_bufs,
            linear_smem_bufs=linear_smem_bufs,
            swizzled_smem_bufs=swizzled_smem_bufs,
            frag_alias_pairs=frag_alias_pairs,
        )

    # 7. Preserve any explicit user-attached repack callables
    for rp in layout_plan.repacks:
        pname = rp.get("param_name") or rp.get("tensor_name")
        if pname and "fn" in rp and callable(rp["fn"]):
            repack_fns[pname] = rp["fn"]

    return cur, repack_fns
