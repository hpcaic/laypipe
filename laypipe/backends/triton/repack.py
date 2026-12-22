"""GF(2) HBM Repackers, SharedLinearLayout Synthesis & Zero-SHFL Axis Permutation (`repack.py`).

Layer 1 of `laypipe/backends/triton/`: delegates all runtime PyTorch tensor repacking to the shared
general GF(2) engine `laypipe.runtime.repack` and `SharedLinearLayout` basis generation to
`laypipe.core.f2_core.f2_matrix_to_shared_linear_bases` — zero dtype-specific or shape-specific hardcoding.
"""

from __future__ import annotations

from typing import Any, Callable

from laypipe.core.f2_core import (
    derive_intra_tile_pack_matrix,
    f2_matrix_to_shared_linear_bases,
)
from laypipe.core.infer import _mma_rowcol_layout
from laypipe.runtime.repack import (
    make_f2_2d_repacker,
    make_f2_axis_repacker,
    make_transpose_repacker,
)

build_f2_shared_linear_bases = f2_matrix_to_shared_linear_bases


def make_w8a16_128b_repacker(*, transpose: bool = True) -> Callable[[Any], Any]:
    """Backward-compatible wrapper delegating directly to general GF(2) `derive_intra_tile_pack_matrix`."""
    L = _mma_rowcol_layout((16, 64), 16, 2, is_fp8_wgmma_a=False)
    spec = derive_intra_tile_pack_matrix(L, (16, 64), src_elem_bits=8, mma_elem_bits=16)
    assert spec is not None
    return make_f2_2d_repacker(
        spec.P_strip.rows, 0, tile_shape=spec.strip_shape, pre_transpose=transpose, elem_bits=8,
    )


def build_w8a16_128b_shared_linear_bases(n_tile: int, k_tile: int) -> list[list[int]]:
    """Backward-compatible wrapper delegating directly to general GF(2) `derive_intra_tile_pack_matrix`."""
    if n_tile < 16 or k_tile < 64 or (n_tile & (n_tile - 1)) != 0 or (k_tile & (k_tile - 1)) != 0:
        raise ValueError(f"GF(2) 128b SharedLinearLayout requires pow2 n_tile>=16, k_tile>=64; got ({n_tile}, {k_tile})")
    nw_bits = max(2, (n_tile // 16).bit_length() - 1)
    L = _mma_rowcol_layout((n_tile, k_tile), 16, nw_bits, is_fp8_wgmma_a=False)
    spec = derive_intra_tile_pack_matrix(L, (n_tile, k_tile), src_elem_bits=8, mma_elem_bits=16)
    if spec is None:
        raise ValueError(f"Cannot derive GF(2) 128b SharedLinearLayout for ({n_tile}, {k_tile})")
    return f2_matrix_to_shared_linear_bases(spec.P_tile, (n_tile, k_tile))


def build_f2_axis_perm_gluon_expr(
    val_expr: str,
    shape_2d: tuple[int, int],
    P_rows: tuple[int, ...],
    c_off: int = 0,
    axis: int = 1,
    *,
    error_cls: type[Exception] = ValueError,
) -> str:
    """Emit zero-SHFL/zero-PRMT Gluon `gl.reshape -> gl.permute -> gl.reshape` computing
    the exact GF(2) bijection `out[j] = in[P @ j]` along `axis` (`0` or `1`) of a 2D tensor.

    For Hopper FP8 `paired_contraction_k` `P_rows=(1, 4, 8, 2)` on `(64, 64)` `axis=1`:
    emits `gl.reshape(gl.permute(gl.reshape(val, (64, 4, 2, 4, 2)), (0, 1, 3, 2, 4)), (64, 64))`.
    """
    if c_off != 0:
        raise error_cls(f"Non-zero c_off={c_off} in paired_contraction_k not yet supported")
    k_bits = len(P_rows)
    if k_bits == 0:
        return val_expr
    h, w = int(shape_2d[0]), int(shape_2d[1])
    dim = w if axis == 1 else h
    blk = 1 << k_bits
    if dim % blk != 0:
        raise error_cls(f"Axis dim {dim} not divisible by block size {blk}")

    # Matrix convention: row `r` gives input bit `r` of `j_src = P @ j_dst`, so if row `r` has
    # its single 1-bit at column `col`, then `j_src[r] = j_dst[col]` -> output bit `col` reads input bit `r`.
    src_bits: list[int] = [-1] * k_bits
    for src_b, mask in enumerate(P_rows):
        if mask <= 0 or (mask & (mask - 1)) != 0:
            raise error_cls(f"Non-permutation GF(2) paired_k P_rows={P_rows} unsupported")
        dst_b = mask.bit_length() - 1
        if dst_b >= k_bits or src_bits[dst_b] != -1:
            raise error_cls(f"Singular paired_k P_rows={P_rows}")
        src_bits[dst_b] = src_b

    # Input bits MSB->LSB are slots `0..k_bits-1` representing input bit `(k_bits - 1 - slot)`.
    raw_slots = [k_bits - 1 - src_bits[k_bits - 1 - p] for p in range(k_bits)]
    if raw_slots == list(range(k_bits)):
        return val_expr

    # Coalesce consecutive increasing bit-runs into power-of-2 grouped dims for minimal tensor rank.
    cuts = {0, k_bits, raw_slots[0], raw_slots[-1] + 1}
    for i in range(len(raw_slots) - 1):
        if raw_slots[i + 1] != raw_slots[i] + 1:
            cuts.add(raw_slots[i] + 1)
            cuts.add(raw_slots[i + 1])
    sorted_cuts = sorted(c for c in cuts if 0 <= c <= k_bits)
    in_groups = [(sorted_cuts[i], sorted_cuts[i + 1] - sorted_cuts[i]) for i in range(len(sorted_cuts) - 1)]
    start_to_gid = {st: gid for gid, (st, _) in enumerate(in_groups)}
    group_sizes = [1 << ln for _, ln in in_groups]

    grp_perm: list[int] = []
    pos = 0
    while pos < k_bits:
        gid = start_to_gid[raw_slots[pos]]
        grp_perm.append(gid)
        pos += in_groups[gid][1]

    if axis == 1:
        in_shape = (h, dim // blk, *group_sizes) if (dim // blk) > 1 else (h, *group_sizes)
        off = 2 if (dim // blk) > 1 else 1
        perm = tuple(range(off)) + tuple(off + g for g in grp_perm)
    else:
        in_shape = (dim // blk, *group_sizes, w) if (dim // blk) > 1 else (*group_sizes, w)
        off = 1 if (dim // blk) > 1 else 0
        tail = off + len(group_sizes)
        perm = tuple(range(off)) + tuple(off + g for g in grp_perm) + (tail,)

    return f"gl.reshape(gl.permute(gl.reshape({val_expr}, {in_shape}), {perm}), ({h}, {w}))"


__all__ = [
    "build_f2_axis_perm_gluon_expr",
    "build_f2_shared_linear_bases",
    "build_w8a16_128b_shared_linear_bases",
    "make_f2_2d_repacker",
    "make_f2_axis_repacker",
    "make_transpose_repacker",
    "make_w8a16_128b_repacker",
]
