"""LayPipe Module 1: Flat core IR data structures (pure geometric two-tier ELL, zero domain tag `d`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# 1. Minimal F2 binary matrix representation (bitmask rows for speed & clarity)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class F2Matrix:
    """Binary matrix over GF(2) stored as tuple of integer row bitmasks.

    Row `r` has bit `c` set iff entry (r, c) == 1.
    """

    rows: tuple[int, ...]
    n_cols: int

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def is_identity(self) -> bool:
        return self.n_rows == self.n_cols and all(
            self.rows[i] == (1 << i) for i in range(self.n_rows)
        )

    def col(self, c: int) -> int:
        mask = 1 << c
        out = 0
        for r, row in enumerate(self.rows):
            if row & mask:
                out |= 1 << r
        return out


def eye_f2(n: int) -> F2Matrix:
    """Return n x n GF(2) identity matrix."""
    return F2Matrix(rows=tuple(1 << i for i in range(n)), n_cols=n)


def matmul_f2(a: F2Matrix, b: F2Matrix) -> F2Matrix:
    """Multiply two GF(2) matrices A (m x k) and B (k x n)."""
    if a.n_cols != b.n_rows:
        raise ValueError(f"F2Matrix dim mismatch: ({a.n_rows},{a.n_cols}) x ({b.n_rows},{b.n_cols})")
    out_rows: list[int] = []
    for row_a in a.rows:
        acc = 0
        bits = row_a
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            acc ^= b.rows[idx]
            bits ^= lsb
        out_rows.append(acc)
    return F2Matrix(rows=tuple(out_rows), n_cols=b.n_cols)


def axis_perm_view_matrix(in_shape: tuple[int, ...], perm: tuple[int, ...]) -> F2Matrix | None:
    """Build exact GF(2) view_matrix for an axis permutation `out[k] = in[perm[k]]`.

    Bit layout convention (little-endian per axis, last axis occupies lowest logical bits,
    matching C-contiguous row-major layout where innermost dim is bit 0..log2(atom_last)-1):
      Supports both exact powers of 2 and 8-multiple repeat-factored dimensions (`d = atom * R`,
      `atom = d & -d >= 8`, e.g., `N=48, 96, 192`). Returns None for ragged non-8-multiple extents.
    """
    if len(in_shape) != len(perm) or sorted(perm) != list(range(len(in_shape))):
        raise ValueError(f"Invalid axis permutation {perm} for shape {in_shape}")
    in_bits: list[int] = []
    for d in in_shape:
        if d <= 0:
            return None
        atom_d = d & -d
        if atom_d != d and atom_d < 8:
            return None
        in_bits.append(atom_d.bit_length() - 1)

    # Map each input axis -> starting bit offset (innermost axis at bit 0)
    in_offsets = [0] * len(in_shape)
    cur = 0
    for ax in range(len(in_shape) - 1, -1, -1):
        in_offsets[ax] = cur
        cur += in_bits[ax]
    total_bits = cur
    if total_bits == 0:
        return eye_f2(0)

    # Output axes order is perm[0], ..., perm[r-1]; innermost output axis perm[-1] gets lowest rows
    rows = [0] * total_bits
    out_row = 0
    for out_ax in range(len(perm) - 1, -1, -1):
        src_ax = perm[out_ax]
        src_off = in_offsets[src_ax]
        for b in range(in_bits[src_ax]):
            rows[out_row] = 1 << (src_off + b)
            out_row += 1
    return F2Matrix(rows=tuple(rows), n_cols=total_bits)


# ---------------------------------------------------------------------------
# 2. Five orthogonal flat IR structs (Single Source of Truth)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MmaAtomSpec:
    """Data-driven hardware MMA atom geometry for GF(2) thread/register layout & 2D warp/wave tiling.

    Covers NVIDIA Hopper WGMMA (`m64nNk16/32`), Ampere/Ada `mma.sync` (`m16n8k16/32`),
    and AMD CDNA `mfma` (`16x16x16` fp16 / `16x16x32` fp8/int8, wave64) without arch-specific branches.
    """

    name: str
    m_atom: int
    n_atom: int
    k_bits_atom: int = 256
    lane_bits: int = 5
    acc_lane_map: tuple[tuple[str, int], ...] = (("col", 1), ("col", 2), ("row", 0), ("row", 1), ("row", 2))
    a16_lane_map: tuple[tuple[str, int], ...] = (("col", 1), ("col", 2), ("row", 0), ("row", 1), ("row", 2))
    a8_lane_map: tuple[tuple[str, int], ...] = (("col", 2), ("col", 3), ("row", 0), ("row", 1), ("row", 2))
    acc_f0_prefix: tuple[tuple[str, int], ...] = (("col", 0), ("col", 3), ("row", 3))
    a16_f0_prefix: tuple[tuple[str, int], ...] = (("col", 0), ("col", 3), ("row", 3))
    a8_f0_prefix: tuple[tuple[str, int], ...] = (("col", 0), ("col", 1), ("row", 3))
    warp_row_start: int = 4
    warp_col_start: int = 3


NVIDIA_WGMMA_M64N8 = MmaAtomSpec(
    name="nvidia_wgmma_m64n8",
    m_atom=16,
    n_atom=8,
    k_bits_atom=256,
    lane_bits=5,
)

NVIDIA_MMA_M16N8 = MmaAtomSpec(
    name="nvidia_mma_m16n8",
    m_atom=16,
    n_atom=8,
    k_bits_atom=256,
    lane_bits=5,
)

AMD_MFMA_CDNA2_16X16 = MmaAtomSpec(
    name="amd_mfma_cdna2_16x16",
    m_atom=16,
    n_atom=16,
    k_bits_atom=256,
    lane_bits=6,
    acc_lane_map=(("col", 0), ("col", 1), ("col", 2), ("col", 3), ("row", 2), ("row", 3)),
    a16_lane_map=(("row", 0), ("row", 1), ("row", 2), ("row", 3), ("col", 2), ("col", 3)),
    # CDNA2 (MI250, gfx90a) INT8 MFMA is 16x16x16 (`v_mfma_i32_16x16x16i8`): 4 int8/lane (col[0..1]), lane[4..5]=col[2..3]
    a8_lane_map=(("row", 0), ("row", 1), ("row", 2), ("row", 3), ("col", 2), ("col", 3)),
    acc_f0_prefix=(("row", 0), ("row", 1)),
    a16_f0_prefix=(("col", 0), ("col", 1)),
    a8_f0_prefix=(("col", 0), ("col", 1)),
    warp_row_start=4,
    warp_col_start=4,
)

AMD_MFMA_16X16 = MmaAtomSpec(
    name="amd_mfma_16x16",
    m_atom=16,
    n_atom=16,
    k_bits_atom=256,
    lane_bits=6,
    acc_lane_map=(("col", 0), ("col", 1), ("col", 2), ("col", 3), ("row", 2), ("row", 3)),
    a16_lane_map=(("row", 0), ("row", 1), ("row", 2), ("row", 3), ("col", 2), ("col", 3)),
    a8_lane_map=(("row", 0), ("row", 1), ("row", 2), ("row", 3), ("col", 3), ("col", 4)),
    acc_f0_prefix=(("row", 0), ("row", 1)),
    a16_f0_prefix=(("col", 0), ("col", 1)),
    a8_f0_prefix=(("col", 0), ("col", 1), ("col", 2)),
    warp_row_start=4,
    warp_col_start=4,
)


@dataclass(frozen=True)
class ArchSpec:
    """Single source of truth for GPU hardware capabilities (no scattered arch if-else)."""

    name: str
    mma_isa: str
    port_allowed_scopes: dict[tuple[str, str], frozenset[str]]
    supports_tma: bool
    supports_ws: bool
    ldsm_trans_bits: frozenset[int]
    smem_cap_bytes: int
    smem_2cta_cliff_bytes: int
    reg_file_per_sm: int = 65536
    max_shfl_rounds: int = 3
    max_smem_shfl_rounds: int = 2
    max_tolerable_spill_bytes: int = 64
    wgmma_mn_major_bits: frozenset[int] = frozenset({16})   # H100 WGMMA supports MN-major SMEM for fp16/bf16, NOT fp8!
    ws_reg_profiles: tuple[tuple[int, int], ...] = ((40, 232), (40, 160), (24, 240))
    lane_bits: int = 5                                      # log2(warp/wavefront size): 5 (32) NVIDIA, 6 (64) AMD CDNA
    smem_banks: int = 32                                    # 32 banks x 4B on both NVIDIA SMEM and AMD CDNA LDS
    supports_ldmatrix: bool = True                          # True on SM80/SM90, False on AMD CDNA (ds_read_b128)
    supports_2d_warp_grid: bool = False                     # False for Hopper 1D warpgroup; True for Ampere mma.sync / AMD mfma
    mma_atom: MmaAtomSpec = NVIDIA_MMA_M16N8
    backend_target: str = "cuda"                            # Compiler backend target ("cuda" | "hip")
    isa_target: str = "sm_90a"                              # Target ISA flag ("sm_90a" | "sm_80" | "gfx90a" | "gfx942")

    @property
    def warp_size(self) -> int:
        return 1 << self.lane_bits


def _make_port_scopes(mma_isa: str) -> dict[tuple[str, str], frozenset[str]]:
    reg = frozenset({"reg"})
    shared = frozenset({"shared"})
    both = frozenset({"reg", "shared"})
    if mma_isa == "wgmma":
        return {
            ("load", "out"): both,
            ("store", "in"): both,
            ("wgmma", "lhs"): both,
            ("wgmma", "rhs"): shared,
            ("wgmma", "acc"): reg,
            ("wgmma", "out"): reg,
            ("mma", "lhs"): reg,
            ("mma", "rhs"): reg,
            ("mma", "acc"): reg,
            ("mma", "out"): reg,
            ("elem", "in"): reg,
            ("elem", "out"): reg,
            ("cast", "in"): reg,
            ("cast", "out"): reg,
            ("reduce", "in"): reg,
            ("reduce", "out"): reg,
            ("broadcast", "in"): reg,
            ("broadcast", "out"): reg,
            ("phi", "in"): both,
            ("phi", "out"): both,
        }
    return {
        ("load", "out"): both,
        ("store", "in"): both,
        ("mma", "lhs"): reg,
        ("mma", "rhs"): reg,
        ("mma", "acc"): reg,
        ("mma", "out"): reg,
        ("wgmma", "lhs"): reg,
        ("wgmma", "rhs"): reg,
        ("wgmma", "acc"): reg,
        ("wgmma", "out"): reg,
        ("elem", "in"): reg,
        ("elem", "out"): reg,
        ("cast", "in"): reg,
        ("cast", "out"): reg,
        ("reduce", "in"): reg,
        ("reduce", "out"): reg,
        ("broadcast", "in"): reg,
        ("broadcast", "out"): reg,
        ("phi", "in"): both,
        ("phi", "out"): both,
    }


H100_SPEC = ArchSpec(
    name="H100_sm90a",
    mma_isa="wgmma",
    port_allowed_scopes=_make_port_scopes("wgmma"),
    supports_tma=True,
    supports_ws=True,
    ldsm_trans_bits=frozenset({16}),
    smem_cap_bytes=227 * 1024,
    smem_2cta_cliff_bytes=116_224,
    lane_bits=5,
    smem_banks=32,
    supports_ldmatrix=True,
    supports_2d_warp_grid=False,
    mma_atom=NVIDIA_WGMMA_M64N8,
    backend_target="cuda",
    isa_target="sm_90a",
)

A100_SPEC = ArchSpec(
    name="A100_sm80",
    mma_isa="mma.sync",
    port_allowed_scopes=_make_port_scopes("mma.sync"),
    supports_tma=False,
    supports_ws=False,
    ldsm_trans_bits=frozenset({16}),
    smem_cap_bytes=163 * 1024,
    smem_2cta_cliff_bytes=83_456,
    max_tolerable_spill_bytes=128,
    ws_reg_profiles=(),
    lane_bits=5,
    smem_banks=32,
    supports_ldmatrix=True,
    supports_2d_warp_grid=True,
    mma_atom=NVIDIA_MMA_M16N8,
    backend_target="cuda",
    isa_target="sm_80",
)

MI250_SPEC = ArchSpec(
    name="MI250_gfx90a",
    mma_isa="mfma",
    port_allowed_scopes=_make_port_scopes("mfma"),
    supports_tma=False,
    supports_ws=False,
    ldsm_trans_bits=frozenset(),
    smem_cap_bytes=64 * 1024,
    smem_2cta_cliff_bytes=32 * 1024,
    reg_file_per_sm=512 * 64 * 4,
    wgmma_mn_major_bits=frozenset(),
    ws_reg_profiles=(),
    lane_bits=6,
    smem_banks=32,
    supports_ldmatrix=False,
    supports_2d_warp_grid=True,
    mma_atom=AMD_MFMA_CDNA2_16X16,
    backend_target="hip",
    isa_target="gfx90a",
)

MI300_SPEC = ArchSpec(
    name="MI300X_gfx942",
    mma_isa="mfma",
    port_allowed_scopes=_make_port_scopes("mfma"),
    supports_tma=False,
    supports_ws=False,
    ldsm_trans_bits=frozenset(),
    smem_cap_bytes=64 * 1024,
    smem_2cta_cliff_bytes=32 * 1024,
    reg_file_per_sm=512 * 64 * 4,
    wgmma_mn_major_bits=frozenset(),
    ws_reg_profiles=(),
    lane_bits=6,
    smem_banks=32,
    supports_ldmatrix=False,
    supports_2d_warp_grid=True,
    mma_atom=AMD_MFMA_16X16,
    backend_target="hip",
    isa_target="gfx942",
)


def detect_arch_spec(arch: str = "auto") -> ArchSpec:
    """Detect active GPU ArchSpec (defaults to H100_SPEC if sm_90+ or unavailable)."""
    a = arch.lower().strip()
    if a in ("", "auto", "cuda", "rocm", "hip"):
        try:
            import torch
            if getattr(torch.version, "hip", None):
                if torch.cuda.is_available():
                    gcn = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).lower()
                    if "gfx90a" in gcn or "mi250" in gcn:
                        return MI250_SPEC
                return MI300_SPEC
            if torch.cuda.is_available():
                major, _ = torch.cuda.get_device_capability(0)
                return H100_SPEC if major >= 9 else A100_SPEC
        except Exception:
            pass
        return MI250_SPEC if a in ("rocm", "hip") else H100_SPEC
    if any(k in a for k in ("mi250", "gfx90a", "cdna2")):
        return MI250_SPEC
    if any(k in a for k in ("mi300", "gfx942", "cdna3", "cdna", "amd", "gfx9", "rocm", "hip")):
        return MI300_SPEC
    if "80" in a or "a100" in a or "ampere" in a:
        return A100_SPEC
    return H100_SPEC


@dataclass(frozen=True)
class Layout:
    """Inner on-chip pure geometric layout: L(h) = M @ h ^ b (zero storage-domain tag `d`)."""

    M: F2Matrix
    b: int
    dims: tuple[int, int, int, int]  # (n_slot, n_reg, n_lane, n_warp)
    repeat: tuple[int, ...] = ()


@dataclass(frozen=True)
class HbmBoundary:
    """Outer off-chip HBM boundary (attached strictly to Load/Store nodes)."""

    tensor_name: str
    dtype: str
    elem_bits: int
    base_bytes: int
    bit_strides: tuple[int, ...]        # byte stride per logical bit (innermost bit first)
    valid_shape: tuple[int, ...]        # tile/tail valid box B_valid
    mutability: str = "dynamic"         # "static_weight" | "dynamic" | "output_abi"
    has_mask: bool = False

    def can_fold_to_f2(self) -> bool:
        """Guard 1 (Z -> F2): zero base_bytes, positive static valid_shape, and non-empty distinct pow2 bit strides.

        Supports sub-byte types (`elem_bits < 8`, e.g. INT4/FP4/INT2) whose innermost `log2(8/elem_bits)`
        intra-byte slot bits have byte stride 0 followed by distinct power-of-2 byte strides starting at 1.
        """
        if self.base_bytes != 0 or not self.bit_strides or any(d <= 0 or (d & (d - 1)) != 0 for d in self.valid_shape):
            return False
        sub_bits = (8 // self.elem_bits).bit_length() - 1 if (0 < self.elem_bits < 8 and (8 % self.elem_bits) == 0) else 0
        if sub_bits > 0:
            if len(self.bit_strides) <= sub_bits:
                return False
            if any(s != 0 for s in self.bit_strides[:sub_bits]) or self.bit_strides[sub_bits] != 1:
                return False
            rem = self.bit_strides[sub_bits:]
        else:
            rem = self.bit_strides
        powers = [s for s in rem if s > 0 and (s & (s - 1)) == 0]
        return len(powers) == len(rem) and len(set(powers)) == len(powers)

    def can_tile_g2s_tma(self) -> bool:
        """Guard 1b (Tile-aligned HBM->SMEM TMA & intra-tile PrepackHBM legality).

        Strict superset of `can_fold_to_f2()` that also admits real LLM non-power-of-2 global
        dimensions (e.g., Llama-3 70B `N=14336 = 112 * 128`) and sub-byte precisions (INT4/FP4/INT2) whenever:
        1. `base_bytes == 0` and every tile dimension in `valid_shape` is either a positive power of 2
           or an 8-multiple repeat-factored dimension (`d = atom * R, atom = d & -d >= 8`, with 16B-aligned
           tile byte span) so the on-chip atom box is an exact GF(2) space `F_2^m`;
        2. Within each tile axis, bit strides double linearly (allowing `log2(8/elem_bits)` leading 0-byte
           intra-byte slot bits on the contiguous axis for sub-byte types);
        3. In physical memory order (ascending axis base bit stride), the innermost axis has a power-of-2
           bit stride and every outer axis has a 16-byte TMA-aligned byte stride that is an exact
           integer multiple of the contiguous tile span below it (`N % BN == 0`, zero OOB/overlap).
        """
        if self.can_fold_to_f2():
            return True
        if self.base_bytes != 0 or not self.bit_strides or not self.valid_shape:
            return False
        for d in self.valid_shape:
            if d <= 0:
                return False
            atom_d = d & -d
            if atom_d != d and atom_d < 8:
                return False
        active_dims = [d for d in reversed(self.valid_shape) if d > 1]
        if not active_dims:
            return False
        total_bits = sum(((d & -d).bit_length() - 1) for d in active_dims)
        if len(self.bit_strides) != total_bits:
            return False

        sub_bits = (8 // self.elem_bits).bit_length() - 1 if (0 < self.elem_bits < 8 and (8 % self.elem_bits) == 0) else 0
        axes: list[tuple[int, int]] = []  # (base_bit_stride, tile_byte_span)
        off = 0
        for d in active_dims:
            atom_d = d & -d
            nb = atom_d.bit_length() - 1
            sl = self.bit_strides[off : off + nb]
            off += nb
            if sub_bits > 0 and nb > sub_bits and all(x == 0 for x in sl[:sub_bits]) and sl[sub_bits] > 0:
                s_byte = sl[sub_bits]
                for b in range(sub_bits, nb):
                    if sl[b] != s_byte * (1 << (b - sub_bits)):
                        return False
                base_bit_s = (s_byte * 8) >> sub_bits
                span_bytes = s_byte * (d >> sub_bits)
            else:
                s0 = sl[0]
                if s0 <= 0:
                    return False
                for b, sb in enumerate(sl):
                    if sb != s0 * (1 << b):
                        return False
                base_bit_s = s0 * 8
                span_bytes = s0 * d
            if atom_d != d and (span_bytes % 16) != 0:
                return False
            axes.append((base_bit_s, span_bytes))

        axes.sort(key=lambda x: x[0])
        inner_bit_s, prev_span = axes[0]
        if inner_bit_s <= 0 or (inner_bit_s & (inner_bit_s - 1)) != 0:
            return False
        for outer_bit_s, outer_span in axes[1:]:
            if outer_bit_s % 8 != 0:
                return False
            outer_s = outer_bit_s // 8
            if outer_s < prev_span or (outer_s % 16) != 0 or (outer_s % prev_span) != 0:
                return False
            prev_span = outer_span
        return True


def build_hbm_bit_strides(
    tile_shape: tuple[int, ...],
    elem_strides: tuple[int, ...],
    elem_bits: int,
) -> tuple[int, ...]:
    """Compute per-logical-bit byte strides from tile shape and element strides.

    Innermost dimension occupies lowest bit indices, matching `axis_perm_view_matrix`.
    For sub-byte types (< 8 bits), bit strides for bits within one byte are 0 or fractional;
    we record byte stride for full-byte steps (and 0 for intra-byte packed slots, which live in V_slot).
    """
    if len(tile_shape) != len(elem_strides):
        raise ValueError(f"tile_shape {tile_shape} != elem_strides {elem_strides}")
    strides: list[int] = []
    elem_bytes = elem_bits // 8 if elem_bits >= 8 else 0
    for dim, estride in zip(reversed(tile_shape), reversed(elem_strides)):
        if dim <= 1:
            continue
        # Exact powers of 2 and 8-multiple repeat-factored dims (d = atom * R, atom >= 8) fold
        # their GF(2) atom bits cleanly; ragged dims emit ceil(log2) bits so they fail TMA guards.
        atom_d = dim & -dim
        n_bits = (atom_d.bit_length() - 1) if (atom_d == dim or atom_d >= 8) else (dim - 1).bit_length()
        for b in range(n_bits):
            byte_s = (estride * (1 << b) * elem_bits) // 8 if elem_bytes == 0 else estride * (1 << b) * elem_bytes
            strides.append(int(byte_s))
    return tuple(strides)


@dataclass(frozen=True)
class LoopInfo:
    """Minimal loop metadata aligned with fine-grained pipelining & OverlapPlaner."""

    loop_id: int
    depth: int = 1
    trip_count_est: int | None = None   # None if fully dynamic
    is_pipelined: bool = True
    var_name: str = ""
    step: int = 1


@dataclass(frozen=True)
class CarrierContract:
    """Single source of truth for physical storage scope & exact hardware resource counts."""

    edge_id: int
    scope: str                          # "reg" | "shared"
    loop_id: int | None = None
    loop_depth: int = 0
    phase: str = "in_loop"              # "prologue" | "in_loop" | "epilogue"
    smem_map: F2Matrix | None = None
    swizzle: tuple[int, int, int] | None = None
    tile_bytes: int = 0
    extra_smem_bytes: int = 0
    can_async_copy: bool = False
    last_use_op: int = -1
    early_release: bool = False
    gmem_sectors_32b: int = 0
    shfl_words: int = 0
    bar_ops: int = 0
    bank_conflict_way: int = 1
    prep_action: str | None = None
    call_action: str = ""
    transpose_microtile: tuple[int, int] = ()   # F0 2D bilateral-vectorized micro-tile `(vec_out, vec_in)` for mech3 transpose
    is_m_independent_bridge: bool = False       # True iff in-loop mech3 bridge feeds GEMM RHS (invariant to Consumer M-split)


# ---------------------------------------------------------------------------
# 3. Minimal Computation Graph (shared across TileLang & Triton frontends)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Node:
    """Single tensor-level operation in LayPipe Graph."""

    id: int
    kind: str                           # "load" | "store" | "wgmma" | "mma" | "elem" | "cast" | "reduce" | "broadcast" | "phi"
    name: str
    loop_id: int | None = None
    phase: str = "in_loop"              # "prologue" | "in_loop" | "epilogue"
    shape: tuple[int, ...] = ()
    dtype: str = "float16"
    elem_bits: int = 16
    contraction_axes: tuple[int, ...] = ()
    free_axes: tuple[int, ...] = ()
    hbm_boundary: HbmBoundary | None = None
    linked_meta: tuple[int, ...] = ()   # node IDs of linked scale/zero_point/bias/mask
    allow_reduce_reorder: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    """Directed dataflow edge with folded zero-copy view_matrix and loop back-edge flag."""

    id: int
    src_op: int
    dst_op: int
    dst_port: str = "in"                # "lhs" | "rhs" | "acc" | "in" | "init" | "back"
    shape: tuple[int, ...] = ()
    dtype: str = "float16"
    elem_bits: int = 16
    view_matrix: F2Matrix | None = None # None means identity view; non-None means folded transpose/view
    view_perm: tuple[int, ...] | None = None  # Human-readable axis perm when view_matrix is axis transpose
    is_loop_carried: bool = False
    buffer_name: str = ""               # Frontend buffer / SSA name for traceability & lowering tags


@dataclass
class Graph:
    """Minimal flat computation graph extracted from TileLang TIR or Triton TTIR."""

    name: str
    frontend: str                       # "tilelang" | "triton"
    nodes: dict[int, Node]
    edges: dict[int, Edge]
    loops: dict[int, LoopInfo]
    attrs: dict[str, Any] = field(default_factory=dict)

    def out_edges(self, node_id: int) -> list[Edge]:
        return [e for e in self.edges.values() if e.src_op == node_id]

    def in_edges(self, node_id: int) -> list[Edge]:
        return [e for e in self.edges.values() if e.dst_op == node_id]

    def topo_order(self) -> list[Node]:
        """Topological order ignoring loop-carried back-edges (`is_loop_carried=True`)."""
        indeg: dict[int, int] = {nid: 0 for nid in self.nodes}
        adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges.values():
            if e.is_loop_carried:
                continue
            adj[e.src_op].append(e.dst_op)
            indeg[e.dst_op] += 1
        ready = sorted(nid for nid, d in indeg.items() if d == 0)
        order: list[Node] = []
        while ready:
            u = ready.pop(0)
            order.append(self.nodes[u])
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            ready.sort()
        if len(order) != len(self.nodes):
            remaining = [self.nodes[nid] for nid in sorted(self.nodes) if indeg[nid] > 0]
            order.extend(remaining)
        return order

    def fanout_nodes(self) -> list[tuple[Node, list[Edge]]]:
        """Return nodes with >= 2 outgoing consumer edges (key for bwd_bwd detection)."""
        out = []
        for nid in sorted(self.nodes):
            oe = self.out_edges(nid)
            if len(oe) >= 2:
                out.append((self.nodes[nid], oe))
        return out

    def summary(self) -> str:
        lines = [
            f"Graph({self.name}, frontend={self.frontend}, "
            f"nodes={len(self.nodes)}, edges={len(self.edges)}, loops={len(self.loops)})"
        ]
        for lid, lp in sorted(self.loops.items()):
            lines.append(
                f"  Loop[{lid}]: var={lp.var_name} depth={lp.depth} "
                f"trip={lp.trip_count_est} pipelined={lp.is_pipelined}"
            )
        for nid in sorted(self.nodes):
            n = self.nodes[nid]
            extra = ""
            if n.hbm_boundary is not None:
                hb = n.hbm_boundary
                extra = (
                    f" hbm={hb.tensor_name} valid={hb.valid_shape} "
                    f"f2={hb.can_fold_to_f2()} mut={hb.mutability} mask={hb.has_mask}"
                )
            if n.contraction_axes:
                extra += f" contract={n.contraction_axes}"
            if n.linked_meta:
                extra += f" meta={n.linked_meta}"
            lines.append(
                f"  N{n.id:02d} [{n.kind:9s}] {n.name} phase={n.phase:8s} "
                f"loop={n.loop_id} shape={n.shape} {n.dtype}{extra}"
            )
        for eid in sorted(self.edges):
            e = self.edges[eid]
            flags = []
            if e.view_perm is not None:
                flags.append(f"view_perm={e.view_perm}")
            elif e.view_matrix is not None and not e.view_matrix.is_identity():
                flags.append(f"view_M={e.view_matrix.n_rows}x{e.view_matrix.n_cols}")
            if e.is_loop_carried:
                flags.append("BACK_EDGE")
            if e.buffer_name:
                flags.append(f"buf={e.buffer_name}")
            fstr = (" [" + ", ".join(flags) + "]") if flags else ""
            lines.append(f"  E{e.id:02d}: N{e.src_op:02d} -> N{e.dst_op:02d}.{e.dst_port}{fstr}")
        return "\n".join(lines)


def attach_linked_meta(nodes: dict[int, Node], edges: dict[int, Edge]) -> None:
    """Detect quantized scale/zero_point/bias loads feeding the same elem op as a data load."""
    in_by_dst: dict[int, list[Edge]] = {}
    for e in edges.values():
        in_by_dst.setdefault(e.dst_op, []).append(e)

    meta_links: dict[int, set[int]] = {}
    for nid, node in nodes.items():
        if node.kind != "elem":
            continue
        inc = in_by_dst.get(nid, [])
        if len(inc) < 2:
            continue
        data_loads: list[int] = []
        meta_loads: list[int] = []
        for e in inc:
            cur = nodes[e.src_op]
            while cur.kind in ("cast", "broadcast") and len(in_by_dst.get(cur.id, [])) == 1:
                cur = nodes[in_by_dst[cur.id][0].src_op]
            if cur.kind == "load":
                lname = cur.hbm_boundary.tensor_name.lower() if cur.hbm_boundary else cur.name.lower()
                is_meta = any(k in lname for k in ("scale", "zero", "zp", "bias")) or (
                    len(cur.shape) < len(node.shape)
                )
                if is_meta:
                    meta_loads.append(cur.id)
                else:
                    data_loads.append(cur.id)
        if data_loads and meta_loads:
            for dl in data_loads:
                meta_links.setdefault(dl, set()).update(meta_loads)

    for dl, mset in meta_links.items():
        n = nodes[dl]
        nodes[dl] = Node(
            id=n.id, kind=n.kind, name=n.name, loop_id=n.loop_id, phase=n.phase,
            shape=n.shape, dtype=n.dtype, elem_bits=n.elem_bits,
            contraction_axes=n.contraction_axes, free_axes=n.free_axes,
            hbm_boundary=n.hbm_boundary, linked_meta=tuple(sorted(mset)),
            allow_reduce_reorder=n.allow_reduce_reorder, attrs=n.attrs,
        )


def compact_graph_ids(
    nodes: dict[int, Node],
    edges: dict[int, Edge],
) -> tuple[dict[int, Node], dict[int, Edge]]:
    """Renumber nodes to contiguous 0..N-1 and edges to 0..E-1 (updating linked_meta & endpoints)."""
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(sorted(nodes.keys()))}
    new_nodes: dict[int, Node] = {}
    for old_id, new_id in old_to_new.items():
        n = nodes[old_id]
        new_meta = tuple(old_to_new[m] for m in n.linked_meta if m in old_to_new)
        new_nodes[new_id] = Node(
            id=new_id, kind=n.kind, name=n.name, loop_id=n.loop_id, phase=n.phase,
            shape=n.shape, dtype=n.dtype, elem_bits=n.elem_bits,
            contraction_axes=n.contraction_axes, free_axes=n.free_axes,
            hbm_boundary=n.hbm_boundary, linked_meta=new_meta,
            allow_reduce_reorder=n.allow_reduce_reorder, attrs=n.attrs,
        )
    new_edges: dict[int, Edge] = {}
    for new_eid, old_eid in enumerate(sorted(edges.keys())):
        e = edges[old_eid]
        new_edges[new_eid] = Edge(
            id=new_eid,
            src_op=old_to_new[e.src_op],
            dst_op=old_to_new[e.dst_op],
            dst_port=e.dst_port,
            shape=e.shape,
            dtype=e.dtype,
            elem_bits=e.elem_bits,
            view_matrix=e.view_matrix,
            view_perm=e.view_perm,
            is_loop_carried=e.is_loop_carried,
            buffer_name=e.buffer_name,
        )
    return new_nodes, new_edges


# ---------------------------------------------------------------------------
# 4. Minimal PipelinePlan / LayoutPlan / JointPlan containers (for Module 5-6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LayoutPlan:
    """Whole-graph layout candidate Φ (Stage 2 output; native_equivalent=True marks untouched baseline)."""

    tag: str
    contracts: dict[int, CarrierContract] = field(default_factory=dict)
    mutated_layouts: dict[int, Layout] = field(default_factory=dict)
    node_pis: dict[int, tuple[F2Matrix, int]] = field(default_factory=dict)
    repacks: tuple[dict[str, Any], ...] = ()
    rewrites: tuple[dict[str, Any], ...] = ()
    warp_policies: dict[int, tuple[int, int, int]] = field(default_factory=dict)  # gemm_node_id -> (policy_id, m_warp, n_warp)
    native_equivalent: bool = False


@dataclass(frozen=True)
class PipelinePlan:
    """Fine-grained pipeline plan P(Φ) (synthesized in Module 5)."""

    groups: dict[int, int] = field(default_factory=dict)
    stages: dict[int, int] = field(default_factory=dict)
    orders: dict[int, int] = field(default_factory=dict)
    versions: dict[int, int] = field(default_factory=dict)
    sync_edges: tuple[dict[str, Any], ...] = ()
    num_stages: int = 2
    num_warps: int = 4
    warp_specialize: bool = False
    prep_mode: str = "consumer"         # "consumer" | "producer_unified" | "producer_split" | "producer_transpose"
    num_consumer_groups: int = 1        # 1 (standard) | 2 (Hopper 2-Consumer Split-M WS)
    ping_pong: bool = False             # Cross-WG mbarrier TC/SFU Ping-Pong token handoff (requires num_consumer_groups==2)
    k_sub_stages: int = 1               # 1 | 2 | 4 Sub-K micro-pipelining factor (ALU(sub+1) || MMA(sub))
    async_wgmma_overlap: bool = False   # Hopper async WGMMA (`wgmma_gemm` + deferred `wait_wgmma`) overlapping ALU/multi-GEMM
    cross_iter_compute_overlap: bool = False  # Cross-iter modulo schedule (`GEMM1[k+1] || SFU[k] || GEMM2[k]` + `wait_wgmma(1)`)
    causal_mask_peel: bool = False      # Peel/skip causal mask on guaranteed-unmasked main loop iterations
    per_buf_last_use_prefetch: bool = False  # 1-Group per-buffer prefetch right after each buffer's last_use

    @property
    def num_groups(self) -> int:
        if self.groups:
            base = len(set(self.groups.values()))
            return max(base, 1 + self.num_consumer_groups) if self.warp_specialize else base
        return (1 + self.num_consumer_groups) if self.warp_specialize else 1


@dataclass(frozen=True)
class JointPlan:
    """Joint candidate (u, Φ, P) passed from Module 5 to Module 6 lowering adapters."""

    tile: dict[str, int]
    layout: LayoutPlan
    pipeline: PipelinePlan
    reg_profile: tuple[int, int] | None = None
    tag: str = ""


@dataclass(frozen=True)
class PtxasLedger:
    """Real compiler telemetry parsed from PTX / ptxas output for ptxas-First pruning."""

    regs_per_thread: int = 0
    spill_bytes: int = 0
    smem_bytes: int = 0
    cta_per_sm: int = 0
    async_cp_count: int = 0
    tma_cp_count: int = 0
    wgmma_count: int = 0
    shfl_count: int = 0
    raw_ptx_sha256: str = ""


# ---------------------------------------------------------------------------
# 5. Shared loop-separated 9D Pareto helpers (used by propagate & compose)
# ---------------------------------------------------------------------------

def resource_key(plan: Any) -> tuple[int, ...]:
    """9D exact hardware vector strictly separating in-loop hot costs from out-of-loop one-shot costs."""
    in_c = [c for c in plan.contracts.values() if c.loop_depth > 0]
    out_c = [c for c in plan.contracts.values() if c.loop_depth == 0]
    return (
        sum(c.extra_smem_bytes for c in in_c),
        sum(c.gmem_sectors_32b for c in in_c),
        sum(c.shfl_words for c in in_c),
        sum(c.bar_ops for c in in_c),
        max((c.bank_conflict_way for c in in_c), default=1),
        sum(c.extra_smem_bytes for c in out_c),
        sum(c.gmem_sectors_32b for c in out_c),
        sum(c.shfl_words for c in out_c),
        sum(c.bar_ops for c in out_c),
    )


def est_inloop_reg_words(plan: Any) -> int:
    """Coarse live in-loop per-thread 32-bit register pressure estimate (bucketed to 8 regs).

    Prevents high-register-pressure plans from Pareto-dominating spill-avoiding lower-register
    plans inside the same capability group before `ptxas`-First verification runs.
    """
    mut = getattr(plan, "mutated_layouts", {}) or {}
    total_regs = 0
    for eid, c in plan.contracts.items():
        if c.loop_depth <= 0:
            continue
        if c.scope == "reg":
            lay = mut.get(eid)
            if lay is not None:
                rep_mul = 1
                for r in lay.repeat:
                    rep_mul *= max(1, int(r))
                total_regs += max(1, (1 << int(lay.dims[1])) * rep_mul)
            else:
                total_regs += max(1, (c.tile_bytes + 511) // 512)
        if c.shfl_words > 0:
            total_regs += max(1, min(32, c.shfl_words // 2))
    return (total_regs + 7) // 8


def pareto_resource_key(plan: Any) -> tuple[int, ...]:
    """10D Pareto dominance key: exact 9D `resource_key` + coarse live in-loop register pressure."""
    return resource_key(plan) + (est_inloop_reg_words(plan),)


def capability_group(plan: Any) -> tuple:
    """Capability partition key preserving pipeline-relevant degrees of freedom."""
    edge_caps = tuple(sorted(
        (
            eid,
            c.scope,
            c.can_async_copy if c.loop_depth > 0 else False,
            c.early_release if c.loop_depth > 0 else False,
            c.prep_action is not None,
            c.is_m_independent_bridge if c.loop_depth > 0 else False,
        )
        for eid, c in plan.contracts.items()
    ))
    wpols = getattr(plan, "warp_policies", None)
    if wpols:
        return (edge_caps, tuple(sorted(wpols.items())))
    return edge_caps


def dominates(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """Return True iff exact resource vector `a` Pareto-dominates `b`."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
