"""Shared General GF(2) Runtime Repackers (`laypipe/runtime/repack.py`).

Single source of truth used by BOTH TileLang and Triton/Gluon backends for offline `PrepackHBM`
weight transformations — zero dtype-specific or shape-specific hardcoding:
- `make_f2_2d_repacker`:    Arbitrary 2D intra-tile GF(2) bijection `packed[p] = logical[P @ p ^ c_off]`
                            across ANY power-of-2 strip `(H, W)` and arbitrary global `(..., N, K)`,
                            with optional pre-transpose and optional sub-byte bit-packing (`elem_bits < 8`
                            for W4/INT4/FP4, W2/INT2, etc.).
- `make_f2_axis_repacker`:  Arbitrary 1D GF(2) bijection along any axis (e.g. FP8 `paired_contraction_k`).
- `make_transpose_repacker`: Pure 2D transpose `(..., A, B) -> (..., B, A)`.
- `unpack_subbyte_tensor`:  Exact inverse of sub-byte bit-packing (`uint8` -> unpacked `int8`/`uint8`).
"""

from __future__ import annotations

from typing import Any, Callable


def _build_f2_lut(P_rows: tuple[int, ...], c_off: int) -> list[int]:
    """Compute exact lookup table `lut[idx] = P @ idx ^ c_off` over GF(2) for `0 <= idx < 2**len(P_rows)`."""
    n_bits = len(P_rows)
    size = 1 << n_bits
    lut: list[int] = []
    for idx in range(size):
        src = 0
        for dst_bit, row_mask in enumerate(P_rows):
            if (((row_mask & idx).bit_count() ^ ((c_off >> dst_bit) & 1)) & 1):
                src |= 1 << dst_bit
        lut.append(src)
    return lut


def _pack_subbyte_last_dim(tensor: Any, elem_bits: int) -> Any:
    """Bit-pack `pack_factor = 8 // elem_bits` consecutive low-bit elements along dim `-1` into `uint8`."""
    import torch

    pack_factor = 8 // elem_bits
    mask = (1 << elem_bits) - 1
    u8 = tensor.to(torch.uint8) & mask
    lead = u8.shape[:-1]
    last = u8.shape[-1]
    grouped = u8.reshape(*lead, last // pack_factor, pack_factor)
    packed = torch.zeros((*lead, last // pack_factor), dtype=torch.uint8, device=tensor.device)
    for k in range(pack_factor):
        packed |= grouped[..., k] << (k * elem_bits)
    return packed.contiguous()


def unpack_subbyte_tensor(packed: Any, elem_bits: int, *, signed: bool = False) -> Any:
    """Exact inverse of `_pack_subbyte_last_dim`: unpack `uint8` into `(..., W * (8 // elem_bits))`."""
    import torch

    if elem_bits not in (1, 2, 4):
        raise ValueError(f"unpack_subbyte_tensor expects elem_bits in (1, 2, 4), got {elem_bits}")
    pack_factor = 8 // elem_bits
    mask = (1 << elem_bits) - 1
    parts = [((packed >> (k * elem_bits)) & mask) for k in range(pack_factor)]
    out = torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * pack_factor)
    if signed:
        sign_bit = 1 << (elem_bits - 1)
        out = out.to(torch.int8)
        out = torch.where(out >= sign_bit, out - (1 << elem_bits), out)
    return out.contiguous()


def make_f2_2d_repacker(
    P_rows: tuple[int, ...],
    c_off: int = 0,
    *,
    tile_shape: tuple[int, int],
    pre_transpose: bool = False,
    elem_bits: int = 8,
    pack_subbyte: bool = False,
    expected_in_last_dim: int | None = None,
    input_is_packed: bool = False,
) -> Callable[[Any], Any]:
    """General PyTorch runtime repacker applying ANY 2D GF(2) bijection `packed[p] = logical[P @ p ^ c_off]`
    independently on every `(H, W)` strip of a `(..., N, K)` tensor (supports arbitrary `N % H == 0, K % W == 0`).

    When `pack_subbyte=True` and `elem_bits in (1, 2, 4)`:
    - If `input_is_packed=True` OR `tensor.shape[-1] == expected_in_last_dim // (8 // elem_bits)`,
      transparently unpacks `uint8` before applying `(pre_transpose, P_rows)` and re-packs dim `-1` into `uint8`!
    - Otherwise assumes input is unpacked logical elements, permutes directly, and bit-packs dim `-1` into `uint8`.
    """
    h, w = int(tile_shape[0]), int(tile_shape[1])
    bh = (h - 1).bit_length() if h > 1 else 0
    bw = (w - 1).bit_length() if w > 1 else 0
    if len(P_rows) != bh + bw or (1 << bh) != h or (1 << bw) != w:
        raise ValueError(f"P_rows (len={len(P_rows)}) mismatches power-of-2 tile_shape={tile_shape}")
    if pack_subbyte and elem_bits not in (1, 2, 4):
        raise ValueError(f"pack_subbyte=True requires elem_bits in (1, 2, 4), got {elem_bits}")

    src_lut_cpu = _build_f2_lut(P_rows, int(c_off))
    lut_cache: dict[Any, Any] = {}
    strip_elems = h * w
    pack_factor = (8 // elem_bits) if (elem_bits in (1, 2, 4)) else 1

    def _repack(tensor: Any) -> Any:
        import torch

        t_in = tensor
        if pack_subbyte and pack_factor > 1 and t_in.dtype in (torch.uint8, torch.int8):
            if input_is_packed or (expected_in_last_dim is not None and int(t_in.shape[-1]) * pack_factor == expected_in_last_dim):
                t_in = unpack_subbyte_tensor(t_in.to(torch.uint8), elem_bits)

        t = t_in.transpose(-2, -1).contiguous() if pre_transpose else t_in.contiguous()
        n_dim, k_dim = int(t.shape[-2]), int(t.shape[-1])
        if n_dim % h != 0 or k_dim % w != 0:
            return _pack_subbyte_last_dim(t, elem_bits) if pack_subbyte else t

        dev = t.device
        lut = lut_cache.get(dev)
        if lut is None:
            lut = torch.tensor(src_lut_cpu, device=dev, dtype=torch.long)
            lut_cache[dev] = lut

        lead = t.shape[:-2]
        blocks = (
            t.reshape(*lead, n_dim // h, h, k_dim // w, w)
            .transpose(-3, -2)
            .contiguous()
            .reshape(-1, strip_elems)
        )
        packed = (
            blocks[:, lut]
            .reshape(*lead, n_dim // h, k_dim // w, h, w)
            .transpose(-3, -2)
            .contiguous()
            .reshape(*lead, n_dim, k_dim)
        )
        return _pack_subbyte_last_dim(packed, elem_bits) if pack_subbyte else packed

    return _repack


def make_f2_axis_repacker(
    P_rows: tuple[int, ...],
    c_off: int = 0,
    axis: int = -1,
    *,
    pre_transpose: bool = False,
) -> Callable[[Any], Any]:
    """General PyTorch runtime repacker applying 1D GF(2) bijection `out[j] = in[P @ j ^ c_off]` along `axis`."""
    k = len(P_rows)
    blk = 1 << k
    perm_lut_cpu = _build_f2_lut(P_rows, int(c_off))
    lut_cache: dict[Any, Any] = {}

    def _repack(tensor: Any) -> Any:
        import torch

        t = tensor.transpose(-2, -1).contiguous() if pre_transpose else tensor
        ax = axis if axis >= 0 else t.ndim + axis
        n = int(t.shape[ax])
        if n % blk != 0:
            return t.contiguous()
        dev = t.device
        lut = lut_cache.get(dev)
        if lut is None:
            lut = torch.tensor(perm_lut_cpu, device=dev, dtype=torch.long)
            lut_cache[dev] = lut
        base = torch.arange(0, n, blk, device=dev, dtype=torch.long).unsqueeze(1)
        idx = (base + lut.unsqueeze(0)).reshape(-1)
        return torch.index_select(t, ax, idx).contiguous()

    return _repack


def make_transpose_repacker(
    *,
    elem_bits: int = 8,
    expected_in_last_dim: int | None = None,
) -> Callable[[Any], Any]:
    """Standalone HBM 2D transpose repacker `(..., A, B) -> (..., B, A)` (handles sub-byte packed `uint8`)."""
    if elem_bits >= 8:
        return lambda t: t.transpose(-2, -1).contiguous()
    pack_factor = 8 // elem_bits

    def _repack(tensor: Any) -> Any:
        import torch

        t_in = tensor
        if t_in.dtype in (torch.uint8, torch.int8) and (
            expected_in_last_dim is None or int(t_in.shape[-1]) * pack_factor == expected_in_last_dim
        ):
            t_in = unpack_subbyte_tensor(t_in.to(torch.uint8), elem_bits)
        return _pack_subbyte_last_dim(t_in.transpose(-2, -1).contiguous(), elem_bits)

    return _repack


__all__ = [
    "make_f2_2d_repacker",
    "make_f2_axis_repacker",
    "make_transpose_repacker",
    "unpack_subbyte_tensor",
]
