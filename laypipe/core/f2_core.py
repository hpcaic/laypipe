"""LayPipe Module 1 Algebraic Core (`f2_core.py`): 4 pure GF(2) primitives for layout resolution.

Implements the exact four algebraic core functions from LAYPIPE_MINIMAL_SYSTEM_DESIGN.md:
1. `solve_right_T(L_s, L_d)`             — 4-level cost-ordered right-inverse (V_reg -> V_slot -> V_lane -> V_warp)
2. `solve_left_pi(L_s, L_d)`             — exact invertible affine left-propagation P @ M_d == M_s
3. `factorize_filtration(...)`           — Law 2 filtration factorization for HBM<->Reg & SMEM<->Reg
4. `synthesize_swizzle(...)`             — Law 1 joint XOR Swizzle synthesis over all read ports
"""

from __future__ import annotations

from dataclasses import dataclass

from laypipe.core.ir import F2Matrix, Layout, eye_f2, matmul_f2


# ---------------------------------------------------------------------------
# 1. Fundamental GF(2) bitmask linear algebra primitives
# ---------------------------------------------------------------------------

def matvec_f2(M: F2Matrix, vec: int) -> int:
    """Multiply GF(2) matrix M (m x n) by bitmask column vector `vec`."""
    out = 0
    for r, row in enumerate(M.rows):
        if (row & vec).bit_count() & 1:
            out |= 1 << r
    return out


def xor_f2(a: F2Matrix, b: F2Matrix) -> F2Matrix:
    if a.n_rows != b.n_rows or a.n_cols != b.n_cols:
        raise ValueError(f"xor_f2 shape mismatch: ({a.n_rows},{a.n_cols}) vs ({b.n_rows},{b.n_cols})")
    return F2Matrix(rows=tuple(ra ^ rb for ra, rb in zip(a.rows, b.rows)), n_cols=a.n_cols)


def from_cols_f2(cols: list[int], n_rows: int) -> F2Matrix:
    """Build an (n_rows x len(cols)) GF(2) matrix from integer column bitmasks."""
    n_cols = len(cols)
    rows = [0] * n_rows
    for c, col_bits in enumerate(cols):
        bits = col_bits
        while bits:
            lsb = bits & -bits
            r = lsb.bit_length() - 1
            if r < n_rows:
                rows[r] |= 1 << c
            bits ^= lsb
    return F2Matrix(rows=tuple(rows), n_cols=n_cols)


def slice_cols_f2(M: F2Matrix, start: int, end: int) -> F2Matrix:
    cols = [M.col(c) for c in range(start, end)]
    return from_cols_f2(cols, M.n_rows)


def rref_f2(M: F2Matrix) -> tuple[list[int], list[int]]:
    """Reduced row echelon form over GF(2). Returns (rref_rows, pivot_cols)."""
    rows = list(M.rows)
    n_rows = len(rows)
    pivots: list[int] = []
    r = 0
    for c in range(M.n_cols):
        if r >= n_rows:
            break
        mask = 1 << c
        piv = -1
        for i in range(r, n_rows):
            if rows[i] & mask:
                piv = i
                break
        if piv == -1:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(n_rows):
            if i != r and (rows[i] & mask):
                rows[i] ^= rows[r]
        pivots.append(c)
        r += 1
    return rows, pivots


def rank_f2(M: F2Matrix) -> int:
    return len(rref_f2(M)[1])


def pivot_col_indices_f2(M: F2Matrix) -> tuple[int, ...]:
    return tuple(rref_f2(M)[1])


def kernel_basis_f2(M: F2Matrix) -> tuple[int, ...]:
    """Return canonical sorted basis of ker(M) over GF(2) (each vector is an n_cols bitmask)."""
    rref_rows, pivots = rref_f2(M)
    piv_set = set(pivots)
    basis: list[int] = []
    for free_c in range(M.n_cols):
        if free_c in piv_set:
            continue
        vec = 1 << free_c
        for r_idx, piv_c in enumerate(pivots):
            if rref_rows[r_idx] & (1 << free_c):
                vec |= 1 << piv_c
        basis.append(vec)
    # Canonicalize ker basis via RREF on row matrix of basis vectors so ker(A) == ker(B) is exact!
    if not basis:
        return ()
    ker_mat = F2Matrix(rows=tuple(basis), n_cols=M.n_cols)
    canon_rows, _ = rref_f2(ker_mat)
    return tuple(row for row in canon_rows if row != 0)


def _insert_echelon_basis(echelon: dict[int, int], vec: int) -> bool:
    """Try inserting `vec` into a bit-indexed GF(2) echelon basis; return True if linearly independent."""
    v = vec
    while v:
        msb = v.bit_length() - 1
        if msb in echelon:
            v ^= echelon[msb]
        else:
            echelon[msb] = v
            return True
    return False


def in_span_f2(basis_vecs: list[int], target: int) -> bool:
    """Check whether `target` lies in span(basis_vecs) over GF(2)."""
    echelon: dict[int, int] = {}
    for b in basis_vecs:
        _insert_echelon_basis(echelon, b)
    v = target
    while v:
        msb = v.bit_length() - 1
        if msb in echelon:
            v ^= echelon[msb]
        else:
            return False
    return True


def invert_f2(M: F2Matrix) -> F2Matrix | None:
    """Invert square GF(2) matrix M; returns None if singular."""
    if M.n_rows != M.n_cols:
        return None
    n = M.n_rows
    left = list(M.rows)
    right = [1 << i for i in range(n)]
    for c in range(n):
        mask = 1 << c
        piv = -1
        for i in range(c, n):
            if left[i] & mask:
                piv = i
                break
        if piv == -1:
            return None
        left[c], left[piv] = left[piv], left[c]
        right[c], right[piv] = right[piv], right[c]
        for i in range(n):
            if i != c and (left[i] & mask):
                left[i] ^= left[c]
                right[i] ^= right[c]
    return F2Matrix(rows=tuple(right), n_cols=n)


def extend_to_invertible_f2(
    src_cols: list[int],
    dst_cols: list[int],
    n_rows: int,
) -> F2Matrix | None:
    """Construct invertible P in GL(n_rows, F2) satisfying P @ src_cols[k] == dst_cols[k] for all k."""
    if len(src_cols) != len(dst_cols):
        return None
    s_ech: dict[int, int] = {}
    d_ech: dict[int, int] = {}
    s_full = list(src_cols)
    d_full = list(dst_cols)
    for sc, dc in zip(src_cols, dst_cols):
        if not _insert_echelon_basis(s_ech, sc) or not _insert_echelon_basis(d_ech, dc):
            return None

    for bit in range(n_rows):
        u = 1 << bit
        if _insert_echelon_basis(s_ech, u):
            s_full.append(u)
    for bit in range(n_rows):
        u = 1 << bit
        if _insert_echelon_basis(d_ech, u):
            d_full.append(u)

    if len(s_full) != n_rows or len(d_full) != n_rows:
        return None
    S_inv = invert_f2(from_cols_f2(s_full, n_rows))
    if S_inv is None:
        return None
    return matmul_f2(from_cols_f2(d_full, n_rows), S_inv)


def apply_left_pi(
    lay: Layout,
    P: F2Matrix,
    c: int,
    *,
    new_repeat: tuple[int, ...] | None = None,
) -> Layout:
    """Apply left affine permutation pi(y) = P @ y ^ c directly onto Layout."""
    return Layout(
        M=matmul_f2(P, lay.M),
        b=matvec_f2(P, lay.b) ^ c,
        dims=lay.dims,
        repeat=(new_repeat if new_repeat is not None else lay.repeat),
    )


def _permute_repeat(repeat: tuple[int, ...], view_perm: tuple[int, ...] | None, *, inverse: bool = False) -> tuple[int, ...]:
    if not repeat or view_perm is None or len(view_perm) != len(repeat):
        return repeat
    if not inverse:
        return tuple(repeat[p] for p in view_perm)
    inv = [0] * len(view_perm)
    for k, p in enumerate(view_perm):
        inv[p] = k
    return tuple(repeat[i] for i in inv)


def apply_view_forward(
    lay: Layout,
    view_matrix: F2Matrix | None,
    view_perm: tuple[int, ...] | None = None,
) -> Layout:
    """Push Layout forward through a folded zero-copy Edge.view_matrix (permuting outer repeat when set)."""
    new_rep = _permute_repeat(lay.repeat, view_perm, inverse=False)
    if view_matrix is None or view_matrix.is_identity():
        return Layout(M=lay.M, b=lay.b, dims=lay.dims, repeat=new_rep) if new_rep != lay.repeat else lay
    return Layout(
        M=matmul_f2(view_matrix, lay.M),
        b=matvec_f2(view_matrix, lay.b),
        dims=lay.dims,
        repeat=new_rep,
    )


def apply_view_backward(
    lay: Layout,
    view_matrix: F2Matrix | None,
    view_perm: tuple[int, ...] | None = None,
) -> Layout:
    """Pull Layout backward through an invertible Edge.view_matrix (inverse-permuting outer repeat when set)."""
    new_rep = _permute_repeat(lay.repeat, view_perm, inverse=True)
    if view_matrix is None or view_matrix.is_identity():
        return Layout(M=lay.M, b=lay.b, dims=lay.dims, repeat=new_rep) if new_rep != lay.repeat else lay
    inv_v = invert_f2(view_matrix)
    if inv_v is None:
        raise ValueError("Non-invertible view_matrix cannot be pulled backward")
    return Layout(
        M=matmul_f2(inv_v, lay.M),
        b=matvec_f2(inv_v, lay.b),
        dims=lay.dims,
        repeat=new_rep,
    )


def check_affine_preserves_box(P: F2Matrix, c: int, valid_shape: tuple[int, ...]) -> bool:
    """Guard 2 (B_valid tail-block safety): check whether affine pi(y) = P@y ^ c satisfies pi(B_valid) == B_valid."""
    if not valid_shape:
        return True
    # Fast exact path: if every dim is a power of 2, B_valid is the entire F2 hypercube -> every bijection preserves it!
    if all(d > 0 and (d & (d - 1)) == 0 for d in valid_shape):
        return invert_f2(P) is not None

    # Repeat-factored 8-multiple tile (`d = atom * R`, `atom = d & -d >= 8`, e.g., N=48, 96, 192):
    # P operates strictly inside the power-of-2 atom box F_2^{m_atom}, replicated cleanly across R strips!
    if all(d > 0 and ((d & -d) == d or (d & -d) >= 8) for d in valid_shape):
        atom_bits = sum(((d & -d).bit_length() - 1) for d in valid_shape if d > 1)
        if P.n_rows == atom_bits:
            return invert_f2(P) is not None

    # General tail-block check: verify each non-power-of-2 axis stays fixed (identity on its bit slice)
    # or check directly when total box size is small.
    axis_bit_ranges: list[tuple[int, int, int]] = []  # (start_bit, n_bits, dim)
    cur = 0
    for d in reversed(valid_shape):
        nb = (d - 1).bit_length() if d > 1 else 0
        axis_bit_ranges.append((cur, nb, d))
        cur += nb
    if cur != P.n_rows:
        return False

    # Sufficient & fast exact check when non-power-of-2 axes are untouched by P and c
    all_non_pow2_fixed = True
    for start, nb, d in axis_bit_ranges:
        if d > 0 and (d & (d - 1)) == 0:
            continue
        for b in range(start, start + nb):
            if P.rows[b] != (1 << b) or ((c >> b) & 1) != 0:
                all_non_pow2_fixed = False
                break
    if all_non_pow2_fixed:
        return invert_f2(P) is not None

    # Small-box exact enumeration fallback (<= 4096 points)
    total_pts = 1
    for d in valid_shape:
        total_pts *= max(1, d)
    if total_pts > 4096:
        return False
    for idx in range(total_pts):
        rem = idx
        y = 0
        for start, nb, d in axis_bit_ranges:
            coord = rem % d
            rem //= d
            y |= coord << start
        y2 = matvec_f2(P, y) ^ c
        for start, nb, d in axis_bit_ranges:
            coord2 = (y2 >> start) & ((1 << nb) - 1) if nb > 0 else 0
            if coord2 >= d:
                return False
    return True


# ---------------------------------------------------------------------------
# 2. Core Function 1: 4-level cost-ordered right-inverse `solve_right_T`
# ---------------------------------------------------------------------------

def _build_right_inverse_f2(
    x_basis: list[int],
    y_basis: list[int],
    n_in: int,
    n_out: int,
) -> F2Matrix:
    """Build J* (n_in x n_out) satisfying J* @ y_basis[k] == x_basis[k] for all k (and 0 on complement)."""
    # Extend y_basis to a full basis of F2^{n_out} mapping complement vectors to 0
    ech: dict[int, int] = {}
    y_full = list(y_basis)
    x_full = list(x_basis)
    for yv in y_basis:
        _insert_echelon_basis(ech, yv)
    for bit in range(n_out):
        u = 1 << bit
        if _insert_echelon_basis(ech, u):
            y_full.append(u)
            x_full.append(0)
    Y_inv = invert_f2(from_cols_f2(y_full, n_out))
    assert Y_inv is not None
    return matmul_f2(from_cols_f2(x_full, n_in), Y_inv)


def solve_right_T(L_s: Layout, L_d: Layout) -> tuple[F2Matrix, int] | None:
    """Core Function 1 (Right-multiplication data movement): solve L_s(T(h)) == L_d(h).

    Extracts basis in strict hardware-cost order:
      V_reg (0-instr rename) -> V_slot (prmt/shift) -> V_lane (SHFL) -> V_warp (SMEM)
    so when L_s carries broadcast replicas, the single closed-form solution T* achieves
    provably minimal communication rank at EVERY hardware hierarchy tier simultaneously.
    """
    if L_s.M.n_rows != L_d.M.n_rows or L_s.dims != L_d.dims or L_s.repeat != L_d.repeat:
        return None
    n_slot, n_reg, n_lane, n_warp = L_s.dims
    total = sum(L_s.dims)
    n_out = L_s.M.n_rows

    # Key: V_reg before V_slot inside F0 -> prefer 0-instruction register rename over prmt/shift
    col_order = (
        list(range(n_slot, n_slot + n_reg))
        + list(range(0, n_slot))
        + list(range(n_slot + n_reg, n_slot + n_reg + n_lane))
        + list(range(n_slot + n_reg + n_lane, total))
    )
    echelon: dict[int, int] = {}
    y_basis: list[int] = []
    x_basis: list[int] = []
    for c in col_order:
        v = L_s.M.col(c)
        if _insert_echelon_basis(echelon, v):
            y_basis.append(v)
            x_basis.append(1 << c)

    # Verify im(M_d) <= im(M_s) and (b_d ^ b_s) in im(M_s)
    for c in range(total):
        if not in_span_f2(y_basis, L_d.M.col(c)):
            return None
    if not in_span_f2(y_basis, L_d.b ^ L_s.b):
        return None

    J_star = _build_right_inverse_f2(x_basis, y_basis, total, n_out)
    diff_M = xor_f2(L_d.M, L_s.M)
    T_mat = xor_f2(eye_f2(total), matmul_f2(J_star, diff_M))
    t_vec = matvec_f2(J_star, L_d.b ^ L_s.b)
    return T_mat, t_vec


def classify_right_T(T_mat: F2Matrix, t_vec: int, dims: tuple[int, int, int, int]) -> str:
    """Classify the exact hardware tier required to execute h_src = T_mat @ h_dst ^ t_vec."""
    n_slot, n_reg, n_lane, n_warp = dims
    total = sum(dims)
    delta = xor_f2(T_mat, eye_f2(total))
    if all(r == 0 for r in delta.rows) and t_vec == 0:
        return "identity"

    s_end = n_slot
    r_end = s_end + n_reg
    l_end = r_end + n_lane

    def _rows_active(lo: int, hi: int) -> bool:
        return any(delta.rows[r] != 0 or ((t_vec >> r) & 1) != 0 for r in range(lo, hi))

    if _rows_active(l_end, total):
        return "cross_warp_smem"
    if _rows_active(r_end, l_end):
        return "intra_warp_shfl"
    if _rows_active(0, s_end):
        return "intra_thread_slot"
    # Only V_reg rows change: 0-instr compile-time rename iff V_reg depends ONLY on V_reg (not lane/warp/slot)
    non_reg_mask = ((1 << total) - 1) ^ (((1 << n_reg) - 1) << n_slot)
    if any((delta.rows[r] & non_reg_mask) != 0 for r in range(s_end, r_end)):
        return "intra_thread_select"
    return "zero_reg_rename"


def extract_bfly_shfl_rounds(
    T_mat: F2Matrix,
    dims: tuple[int, int, int, int],
    t_vec: int = 0,
) -> tuple[int, tuple[int, ...]]:
    """Compute exact minimum warp-SHFL round count and butterfly masks.

    - Each linearly independent column of `T[lane <- F0]` requires 1 butterfly exchange round (`shfl.sync.bfly`).
    - If any lane row NOT already participating in `T[lane <- F0]` changes via `T[lane <- lane]` or `t_lane`,
      an extra `shfl.sync.idx` / `shfl.sync.bfly` round handles the pure lane-to-lane permutation.
    """
    n_slot, n_reg, n_lane, _ = dims
    n_f0 = n_slot + n_reg
    if n_lane == 0:
        return 0, ()
    f0_mask = (1 << n_f0) - 1
    lane_mask = ((1 << n_lane) - 1) << n_f0
    t_lane = (t_vec >> n_f0) & ((1 << n_lane) - 1)

    sub_rows = tuple(T_mat.rows[n_f0 + i] & f0_mask for i in range(n_lane))
    sub = F2Matrix(rows=sub_rows, n_cols=n_f0)
    r_f0 = rank_f2(sub)
    masks: list[int] = []
    for c in pivot_col_indices_f2(sub):
        m = sub.col(c)
        if m != 0:
            masks.append(m)

    # Check whether any lane row NOT touched by F0->lane has a lane->lane or constant shift
    untouched_changed = False
    pure_lane_identity = True
    for i in range(n_lane):
        lane_part = (T_mat.rows[n_f0 + i] & lane_mask) >> n_f0
        if lane_part != (1 << i):
            pure_lane_identity = False
        if sub_rows[i] == 0:
            if lane_part != (1 << i) or ((t_lane >> i) & 1) != 0:
                untouched_changed = True

    rounds = r_f0
    if r_f0 == 0:
        if not pure_lane_identity or t_lane != 0:
            rounds = 1
            if pure_lane_identity and t_lane != 0:
                masks.append(t_lane)
    elif untouched_changed:
        rounds += 1
    return rounds, tuple(masks)


# ---------------------------------------------------------------------------
# 3. Core Function 2: Invertible left-propagation `solve_left_pi`
# ---------------------------------------------------------------------------

def solve_left_pi(L_s: Layout, L_d: Layout) -> tuple[F2Matrix, int] | None:
    """Core Function 2 (Left-multiplication propagation): solve invertible pi(y) = P@y ^ c with pi(L_d(h)) == L_s(h).

    Necessary & sufficient condition: L_s.repeat == L_d.repeat and ker(M_s) == ker(M_d).
    Strict direction convention: P @ M_d == M_s (prevents inverse-cycle direction bugs).
    """
    if L_s.repeat != L_d.repeat or L_s.M.n_rows != L_d.M.n_rows or L_s.M.n_cols != L_d.M.n_cols:
        return None
    if kernel_basis_f2(L_s.M) != kernel_basis_f2(L_d.M):
        return None
    pivots = pivot_col_indices_f2(L_d.M)
    src_cols = [L_d.M.col(c) for c in pivots]
    dst_cols = [L_s.M.col(c) for c in pivots]
    P = extend_to_invertible_f2(src_cols, dst_cols, L_d.M.n_rows)
    if P is None or matmul_f2(P, L_d.M) != L_s.M:
        return None
    c = L_s.b ^ matvec_f2(P, L_d.b)
    return P, c


def _is_block_diag_for_slices(P: F2Matrix, axis_slices: list[tuple[int, int]]) -> bool:
    total = sum(nb for _, nb in axis_slices)
    if P.n_rows != total or P.n_cols != total:
        return False
    for st, nb in axis_slices:
        if nb == 0:
            continue
        ax_mask = ((1 << nb) - 1) << st
        for r in range(st, st + nb):
            if (P.rows[r] & ~ax_mask) != 0:
                return False
    return True


def solve_left_pi_mod_reg(
    L_s: Layout,
    L_d: Layout,
    axis_slices: list[tuple[int, int]] | None = None,
) -> tuple[F2Matrix, int] | None:
    """Quotient Left-Propagation modulo zero-cost intra-thread register rename `GL(V_reg)`.

    Solves invertible `pi(y) = P@y ^ c` (block-diagonal on `axis_slices` when provided) such that
    there exists an invertible intra-thread register rename `R_reg = diag(I_slot, Q_reg, I_lane, I_warp)`
    satisfying `P @ M_d @ R_reg == M_s` and `P @ b_d ^ c == b_s`.

    Fast path: if exact `solve_left_pi(L_s, L_d)` already satisfies the block-diagonal requirement,
    returns it identically (100% invariant on aligned column orderings).
    """
    if (
        L_s.repeat != L_d.repeat
        or L_s.M.n_rows != L_d.M.n_rows
        or L_s.M.n_cols != L_d.M.n_cols
    ):
        return None

    exact = solve_left_pi(L_s, L_d)
    if exact is not None and (axis_slices is None or _is_block_diag_for_slices(exact[0], axis_slices)):
        return exact
    if L_s.dims != L_d.dims:
        return exact

    n_rows = L_s.M.n_rows
    slices = axis_slices if axis_slices is not None else [(0, n_rows)]
    if sum(nb for _, nb in slices) != n_rows:
        return exact

    n_slot, n_reg, n_lane, n_warp = L_s.dims
    total_cols = n_slot + n_reg + n_lane + n_warp
    fixed_cols = list(range(0, n_slot)) + list(range(n_slot + n_reg, total_cols))
    reg_cols = list(range(n_slot, n_slot + n_reg))

    full_rows = [1 << r for r in range(n_rows)]
    for st, nb in slices:
        if nb == 0:
            continue
        mask = (1 << nb) - 1

        # 1. Fixed hardware columns (V_slot, V_lane, V_warp) uniquely pin P_a on their span U_a
        pivot_map: dict[int, tuple[int, int]] = {}
        for col_i in fixed_cols:
            ud = (L_d.M.col(col_i) >> st) & mask
            us = (L_s.M.col(col_i) >> st) & mask
            x, y = ud, us
            while x:
                p = x.bit_length() - 1
                if p in pivot_map:
                    px, py = pivot_map[p]
                    x ^= px
                    y ^= py
                else:
                    pivot_map[p] = (x, y)
                    break
            else:
                if y != 0:
                    return exact  # Inconsistent on hardware-fixed columns -> no block-diag P exists

        src_vecs = [px for px, _ in pivot_map.values()]
        dst_vecs = [py for _, py in pivot_map.values()]

        # 2. Pair remaining V_reg basis directions modulo U_a (preferring identity v -> v first!)
        d_ech: dict[int, int] = {}
        s_ech: dict[int, int] = {}
        for sv, dv in zip(src_vecs, dst_vecs):
            if not _insert_echelon_basis(d_ech, sv) or not _insert_echelon_basis(s_ech, dv):
                return exact

        d_extra: list[int] = []
        s_extra: list[int] = []
        for col_i in reg_cols:
            vd = (L_d.M.col(col_i) >> st) & mask
            if _insert_echelon_basis(d_ech, vd):
                d_extra.append(vd)
            vs = (L_s.M.col(col_i) >> st) & mask
            if _insert_echelon_basis(s_ech, vs):
                s_extra.append(vs)

        if len(d_extra) != len(s_extra):
            return exact

        # Preserve identity on unchanged V_reg bits before pairing remaining basis vectors
        s_rem = list(s_extra)
        d_rem: list[int] = []
        for vd in d_extra:
            if vd in s_rem:
                src_vecs.append(vd)
                dst_vecs.append(vd)
                s_rem.remove(vd)
            else:
                d_rem.append(vd)
        for vd, vs in zip(d_rem, s_rem):
            src_vecs.append(vd)
            dst_vecs.append(vs)

        P_a = extend_to_invertible_f2(src_vecs, dst_vecs, nb)
        if P_a is None:
            return exact
        for k in range(nb):
            full_rows[st + k] = P_a.rows[k] << st

    P = F2Matrix(rows=tuple(full_rows), n_cols=n_rows)
    if invert_f2(P) is None:
        return exact
    c_off = L_s.b ^ matvec_f2(P, L_d.b)
    L_d_moved = apply_left_pi(L_d, P, c_off)

    # Exact bilateral algebraic verification: L_d_moved and L_s MUST differ ONLY by invertible GL(V_reg)!
    rt_fwd = solve_right_T(L_d_moved, L_s)
    rt_bwd = solve_right_T(L_s, L_d_moved)
    if (
        rt_fwd is not None
        and rt_bwd is not None
        and classify_right_T(rt_fwd[0], rt_fwd[1], L_d.dims) in ("identity", "zero_reg_rename")
        and classify_right_T(rt_bwd[0], rt_bwd[1], L_d.dims) in ("identity", "zero_reg_rename")
    ):
        return P, c_off
    return exact


# ---------------------------------------------------------------------------
# 4. Core Function 3: Law 2 Filtration Factorization `factorize_filtration`
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FiltrationResult:
    L_mid: Layout
    rounds: int
    masks: tuple[int, ...]
    bank_conflict_way: int


def eval_bank_conflict_way(
    smem_elem_addr_mat: F2Matrix,
    dims: tuple[int, int, int, int],
    elem_bits: int,
    *,
    access_bytes: int = 4,
    smem_banks: int = 32,
) -> int:
    """Exact N-bank SMEM/LDS bank-conflict way (properly ignoring same-word broadcasts).

    Supports both 32-lane NVIDIA warps (`n_lane=5`) and 64-lane AMD CDNA wavefronts (`n_lane=6`):
    - `access_bytes=4` (default): `smem_banks`-lane single-phase 32-bit transaction (`ld.shared.b32` / `ds_read_b32`).
    - `access_bytes=16`: 128-bit vector transaction (`ld.shared.v4` / `ldmatrix` / `ds_read_b128`), issued in
      sub-wavefront phases of `smem_banks // 4` lanes (8 lanes for 32 banks) where each lane fetches 4 banks.
    """
    n_slot, n_reg, n_lane, _ = dims
    n_f0 = n_slot + n_reg
    if n_lane == 0:
        return 1
    ebits = max(1, elem_bits)
    banks = max(1, int(smem_banks))
    bank_mask = banks - 1
    n_lanes = 1 << n_lane
    words_per_lane = max(1, access_bytes // 4)
    lanes_per_wave = max(1, min(n_lanes, banks // words_per_lane))

    worst_way = 1
    for wave_start in range(0, n_lanes, lanes_per_wave):
        words_per_bank: dict[int, set[int]] = {}
        for lane in range(wave_start, min(n_lanes, wave_start + lanes_per_wave)):
            h = lane << n_f0
            elem_idx = matvec_f2(smem_elem_addr_mat, h)
            base_word = (elem_idx * ebits) >> 5
            for w in range(words_per_lane):
                word_addr = base_word + w
                bank = (word_addr & bank_mask) if (banks & bank_mask) == 0 else (word_addr % banks)
                words_per_bank.setdefault(bank, set()).add(word_addr)
        way = max((len(ws) for ws in words_per_bank.values()), default=1)
        if way > worst_way:
            worst_way = way
    return worst_way


def factorize_filtration(
    L_reg: Layout,
    elem_bits: int,
    vec_logic_bits: tuple[int, ...],
    max_rounds: int,
    *,
    direction: str = "load",
    smem_addr_mat: F2Matrix | None = None,
    access_bytes: int = 16,
    smem_banks: int = 32,
) -> FiltrationResult | None:
    """Core Function 3 (Law 2): unified HBM<->Reg and SMEM<->Reg 128-bit coalesced load/store + min Warp-SHFL.

    Necessary & sufficient theorem:
      V_vec(vec_logic_bits) <= span(M_reg[:, F1])  AND  len(vec_logic_bits) <= dim(F0).
    Uses exact minimal basis replacement so unaffected lane columns stay fixed at their exact lane indices,
    achieving provably minimal SHFL round count = dim(V_vec / (V_vec ∩ span(F0))) with zero spurious lane shifts.
    """
    n_slot, n_reg, n_lane, n_warp = L_reg.dims
    n_f0 = n_slot + n_reg
    n_f1 = n_f0 + n_lane
    n_out = L_reg.M.n_rows

    if len(vec_logic_bits) > n_f0:
        return None
    f0_cols = [L_reg.M.col(c) for c in range(n_f0)]
    lane_cols = [L_reg.M.col(c) for c in range(n_f0, n_f1)]
    f1_cols = f0_cols + lane_cols
    for b in vec_logic_bits:
        if b < 0 or b >= n_out or not in_span_f2(f1_cols, 1 << b):
            return None

    # Step 1: Build mid_f0 = vec_logic_bits + independent original F0 columns; collect evicted F0 columns.
    f0_ech: dict[int, int] = {}
    mid_f0: list[int] = []
    for b in vec_logic_bits:
        u = 1 << b
        if _insert_echelon_basis(f0_ech, u):
            mid_f0.append(u)

    evicted_f0: list[int] = []
    for col_v in f0_cols:
        if len(mid_f0) < n_f0:
            if _insert_echelon_basis(f0_ech, col_v):
                mid_f0.append(col_v)
            # Duplicate/dependent original F0 cols are already in span(mid_f0)
        else:
            if not in_span_f2(mid_f0, col_v):
                evicted_f0.append(col_v)
    while len(mid_f0) < n_f0:
        mid_f0.append(0)

    # Step 2: Keep every unaffected lane column in its exact lane index; drop evicted_f0 into vacated lane slots!
    f1_ech = dict(f0_ech)
    mid_lane: list[int | None] = [None] * n_lane
    vacated_slots: list[int] = []
    for i, l_col in enumerate(lane_cols):
        if _insert_echelon_basis(f1_ech, l_col):
            mid_lane[i] = l_col
        else:
            vacated_slots.append(i)

    # Filter evicted_f0 to those not yet in f1_ech and place directly into vacated lane slots
    ev_iter = [v for v in evicted_f0 if _insert_echelon_basis(f1_ech, v)]
    for slot_idx in vacated_slots:
        if ev_iter:
            mid_lane[slot_idx] = ev_iter.pop(0)
        else:
            # Original lane column was a broadcast replica; keep it to preserve broadcast structure
            mid_lane[slot_idx] = lane_cols[slot_idx]

    mid_f1_cols = mid_f0 + [c if c is not None else 0 for c in mid_lane]
    warp_cols = [L_reg.M.col(c) for c in range(n_f1, n_f1 + n_warp)]
    L_mid = Layout(
        M=from_cols_f2(mid_f1_cols + warp_cols, n_out),
        b=L_reg.b,
        dims=L_reg.dims,
        repeat=L_reg.repeat,
    )

    res = solve_right_T(L_mid, L_reg) if direction == "load" else solve_right_T(L_reg, L_mid)
    if res is None:
        return None
    T_local, t_local = res
    if classify_right_T(T_local, t_local, L_reg.dims) == "cross_warp_smem":
        return None

    rounds, masks = extract_bfly_shfl_rounds(T_local, L_reg.dims, t_local)
    if rounds > max_rounds:
        return None

    bc_way = (
        eval_bank_conflict_way(
            matmul_f2(smem_addr_mat, L_mid.M), L_reg.dims, elem_bits,
            access_bytes=access_bytes, smem_banks=smem_banks,
        )
        if smem_addr_mat is not None
        else 1
    )
    return FiltrationResult(L_mid=L_mid, rounds=rounds, masks=masks, bank_conflict_way=bc_way)


# ---------------------------------------------------------------------------
# 5. Core Function 4: Law 1 Joint XOR Swizzle Synthesis `synthesize_swizzle`
# ---------------------------------------------------------------------------

def make_xor_swizzle_f2(num_bits: int, b_bits: int, m_base: int, s_shift: int) -> F2Matrix:
    """Build GF(2) CuTe/Hopper Swizzle<B, M, S> matrix: bit (m_base+k) ^= bit (m_base+s_shift+k) for k in 0..B-1."""
    rows = [1 << i for i in range(num_bits)]
    for k in range(b_bits):
        dst = m_base + k
        src = m_base + s_shift + k
        if 0 <= dst < num_bits and 0 <= src < num_bits and dst != src:
            rows[dst] |= 1 << src
    return F2Matrix(rows=tuple(rows), n_cols=num_bits)


def legal_swizzles_for_dtype(elem_bits: int, num_bits: int, tma_restricted: bool) -> list[tuple[int, int, int]]:
    """Return legal CuTe/Hopper XOR Swizzles (B, M, S) in element-index space for `elem_bits`.

    16B atom = 128 bits -> M_atom = log2(128 / elem_bits) (3 for fp16, 4 for fp8, 2 for fp32).
    Hopper TMA supports None (B=0), 32B (B=1), 64B (B=2), 128B (B=3) across any tile row-stride shift S >= B.
    When `tma_restricted=False`, also allows 4B-atom swizzles (M_word) for 32-bit scalar SMEM loads.
    """
    m_atom = max(0, (128 // max(1, elem_bits)).bit_length() - 1)
    m_word = max(0, (32 // max(1, elem_bits)).bit_length() - 1)
    cands: list[tuple[int, int, int]] = [(0, m_atom, 3)]
    seen: set[tuple[int, int, int]] = set(cands)
    m_list = (m_atom,) if tma_restricted else (m_atom, m_word)
    for m_base in m_list:
        max_b = 3 if m_base == m_atom else min(5, num_bits - m_base)
        for b in range(1, max_b + 1):
            for s in range(b, num_bits - m_base - b + 1):
                cand = (b, m_base, s)
                if cand not in seen:
                    seen.add(cand)
                    cands.append(cand)
    return cands


def synthesize_swizzle(
    read_ports: list[tuple[F2Matrix, tuple[int, int, int, int]]],
    num_bits: int,
    elem_bits: int,
    *,
    tma_restricted: bool = False,
    access_bytes: int = 16,
    smem_banks: int = 32,
) -> tuple[tuple[int, int, int], int]:
    """Core Function 4 (Law 1): jointly choose XOR Swizzle (B, M, S) minimizing total bank conflicts across all read ports."""
    if not read_ports:
        m_atom = max(0, (128 // max(1, elem_bits)).bit_length() - 1)
        return (0, m_atom, 3), 1
    candidates = legal_swizzles_for_dtype(elem_bits, num_bits, tma_restricted)
    best_sw = candidates[0]
    best_bc = 10**9
    for sw in candidates:
        S = make_xor_swizzle_f2(num_bits, *sw)
        total_bc = sum(
            eval_bank_conflict_way(
                matmul_f2(S, port_phi), port_dims, elem_bits,
                access_bytes=access_bytes, smem_banks=smem_banks,
            )
            for port_phi, port_dims in read_ports
        )
        if total_bc < best_bc:
            best_sw = sw
            best_bc = total_bc
            if total_bc == len(read_ports):  # All read ports are 1-way conflict-free!
                break
    return best_sw, best_bc


# ---------------------------------------------------------------------------
# 6. General Algebraic Intra-Tile Coalesced Packing Derivation (Any elem_bits & Layout)
# ---------------------------------------------------------------------------

def ptx_mma_f0_sort_key(
    vec: int,
    col_nb: int,
    orig_c: int,
    mma_elem_bits: int,
    role: str = "wgmma_a",
) -> tuple[int, int]:
    """Canonical NVIDIA PTX `m16n8` intra-thread `F0` register ordering for any `mma_elem_bits`.

    Derived purely from PTX MMA geometry (zero dtype-specific branches):
      - `k_vec  = max(1, 32 // max(1, mma_elem_bits))`   (elements packed per 32-bit register: 2 for fp16, 4 for fp8)
      - `k_atom = max(8, 256 // max(1, mma_elem_bits))`  (K span of one m16n8 MMA atom: 16 for fp16, 32 for fp8)
    Order: [inner k_vec col bits, row_3, remaining k_atom col bits (or all cols for acc), high rows, high cols].
    """
    if vec == 0 or (vec & (vec - 1)) != 0:
        return (9, orig_c)
    lb = vec.bit_length() - 1
    is_row = lb >= col_nb
    ax_bit = (lb - col_nb) if is_row else lb
    n_kvec = max(1, (max(1, 32 // max(1, mma_elem_bits))).bit_length() - 1)
    n_katom = (max(8, 256 // max(1, mma_elem_bits))).bit_length() - 1
    if role == "mma_b_k_major":
        # Triton/Gluon DotOperandLayout(1, version=2) in spatial-reduction (N, K) coords:
        # all K-axis register bits contiguous before N-axis atom/warp bits -> pure 128b ld.shared.v4 + 1-way bank!
        if not is_row and ax_bit < n_kvec:
            return (0, ax_bit)
        if not is_row:
            return (1, ax_bit)
        return (2, ax_bit)
    if role == "mma_b":
        # Ampere mma.sync B-operand in spatial-reduction (N, K) coords:
        # [k_vec col bits, remaining k_atom col bits, row_3 (n8->n16), high rows (warp N), high cols (warp K)]
        if not is_row and ax_bit < n_kvec:
            return (0, ax_bit)
        if not is_row and ax_bit < n_katom:
            return (1, ax_bit)
        if is_row and ax_bit == 3:
            return (2, 0)
        if is_row:
            return (3, ax_bit)
        return (4, ax_bit)
    if not is_row and ax_bit < n_kvec:
        return (0, ax_bit)
    if is_row and ax_bit == 3:
        return (1, 0)
    if role == "wgmma_a":
        if not is_row and ax_bit < n_katom:
            return (2, ax_bit)
        if is_row:
            return (3, ax_bit)
        return (4, ax_bit)
    # Accumulator (`wgmma_c`): all remaining col bits before high row bits
    if not is_row:
        return (2, ax_bit)
    return (3, ax_bit)


def mma_f0_sort_key(
    vec: int,
    col_nb: int,
    orig_c: int,
    mma_elem_bits: int,
    role: str = "wgmma_a",
    *,
    mma_isa: str = "wgmma",
) -> tuple[int, int]:
    """Cross-architecture intra-thread `F0` register ordering (NVIDIA `wgmma`/`mma.sync` & AMD CDNA `mfma`)."""
    if mma_isa != "mfma":
        return ptx_mma_f0_sort_key(vec, col_nb, orig_c, mma_elem_bits, role=role)
    if vec == 0 or (vec & (vec - 1)) != 0:
        return (9, orig_c)
    lb = vec.bit_length() - 1
    is_row = lb >= col_nb
    ax_bit = (lb - col_nb) if is_row else lb
    # AMD CDNA MFMA 16x16 (wave64):
    # - A / B operands in (spatial, K) coords: contiguous K-block per thread (`k_vec` = 64/eb bits), then high K, then high spatial.
    # - C accumulator in (M, N) coords: 4 contiguous rows (`row[0..1]`) per thread, then high cols, then high rows.
    if role in ("wgmma_c", "mma_c"):
        if is_row and ax_bit < 2:
            return (0, ax_bit)
        if not is_row:
            return (1, ax_bit)
        return (2, ax_bit)
    n_kvec = max(1, (max(1, 64 // max(1, mma_elem_bits))).bit_length() - 1)
    if not is_row and ax_bit < n_kvec:
        return (0, ax_bit)
    if not is_row:
        return (1, ax_bit)
    return (2, ax_bit)


@dataclass(frozen=True)
class IntraTilePackSpec:
    """Exact GF(2) intra-tile coalesced PrepackHBM specification derived purely from a target `Layout`."""

    tile_shape: tuple[int, int]   # Full on-chip 2D tile `(H, W)`
    strip_shape: tuple[int, int]  # Minimal atomic warp-strip `(strip_H, strip_W)` tiled across global HBM
    P_tile: F2Matrix              # Full tile bijection: `logical_coord = P_tile @ packed_coord`
    P_tile_inv: F2Matrix          # Exact inverse: `packed_coord = P_tile_inv @ logical_coord`
    P_strip: F2Matrix             # Strip bijection on `strip_shape`: `logical_strip = P_strip @ packed_strip`
    n_f0_strip_bits: int          # Contiguous intra-thread bits at packed_col[0..n_f0_strip_bits-1]
    src_elem_bits: int            # Element bitwidth of the prepacked HBM/SMEM tensor (2, 4, 8, 16, ...)


def derive_intra_tile_pack_matrix(
    L_target: Layout,
    tile_shape: tuple[int, int],
    src_elem_bits: int,
    *,
    mma_elem_bits: int | None = None,
    role: str = "wgmma_a",
    mma_isa: str = "wgmma",
    min_lane_bits: int = 128,
    prefer_lane_bits: int = 256,
) -> IntraTilePackSpec | None:
    """Derive the exact GF(2) intra-tile 128b/256b coalesced packing matrix `P_tile` for ANY `src_elem_bits`
    (W2, W4/INT4/FP4, W8/FP8/INT8, W16, ...) and ANY full-rank 2D target register `Layout`.

    Places each thread's intra-strip `F0` elements (`V_slot` + low `V_reg`) contiguously at packed inner bits
    `0 .. n_f0_strip_bits-1` so `ld.shared.v4` / `ld.global.v4` is 100% 128-bit coalesced with zero scalar loads,
    while preserving identity high-order strip tiling across arbitrary global shapes `(N % strip_H == 0, K % strip_W == 0)`.
    """
    h_full, w_full = int(tile_shape[0]), int(tile_shape[1])
    if h_full <= 0 or w_full <= 0:
        return None
    h, w = (h_full & -h_full), (w_full & -w_full)
    if (h != h_full and h < 8) or (w != w_full and w < 8):
        return None
    bh = h.bit_length() - 1
    bw = w.bit_length() - 1
    total = bh + bw
    if total == 0 or L_target.M.n_rows != total:
        return None

    n_slot, n_reg, n_lane, _ = L_target.dims
    n_f0 = n_slot + n_reg
    f0_active = [c for c in range(n_f0) if L_target.M.col(c) != 0]
    lane_vecs = [L_target.M.col(c) for c in range(n_f0, n_f0 + n_lane) if L_target.M.col(c) != 0]
    if not f0_active or not lane_vecs:
        return None

    # Identify warp-strip row ceiling: all lane row bits plus at most 1 intra-atom row bit (e.g. r3 for m16n8)
    lane_row_bits = [((v >> bw).bit_length() - 1) for v in lane_vecs if (v >> bw) != 0]
    atom_max_r = (max(lane_row_bits) + 1) if lane_row_bits else 0

    strip_f0_cols = [c for c in f0_active if (L_target.M.col(c) >> (bw + atom_max_r + 1)) == 0]
    if mma_elem_bits is not None:
        strip_f0_cols = sorted(
            strip_f0_cols,
            key=lambda c: mma_f0_sort_key(
                L_target.M.col(c), bw, c, mma_elem_bits, role=role, mma_isa=mma_isa
            ),
        )
    strip_f0_vecs = [L_target.M.col(c) for c in strip_f0_cols]

    eb = max(1, int(src_elem_bits))
    req_min = max(1, (max(1, min_lane_bits // eb)).bit_length() - 1)
    req_pref = max(req_min, (max(1, prefer_lane_bits // eb)).bit_length() - 1)
    k_cands = [req_pref] if req_pref == req_min else [req_pref, req_min]
    # Compact tiles (e.g. wave64 256-thread 64x64 uint4 = 64b/thread) fall back to max contiguous >= 32b per thread
    if len(strip_f0_vecs) < req_min and (1 << len(strip_f0_vecs)) * eb >= 32:
        k_cands.append(len(strip_f0_vecs))

    col_all_mask = (1 << bw) - 1
    for k in k_cands:
        if k > len(strip_f0_vecs):
            continue
        chosen_f0 = strip_f0_vecs[:k]
        strip_vecs = chosen_f0 + lane_vecs
        union_mask = 0
        for v in strip_vecs:
            union_mask |= v
        strip_bw = (union_mask & col_all_mask).bit_length()
        strip_bh = (union_mask >> bw).bit_length()
        if strip_bh > bh or strip_bw > bw:
            continue
        if len(strip_vecs) != strip_bh + strip_bw or k > strip_bw:
            continue
        if rank_f2(from_cols_f2(strip_vecs, total)) != strip_bh + strip_bw:
            continue

        n_lane_in_col = strip_bw - k
        col_part = chosen_f0 + lane_vecs[:n_lane_in_col] + [1 << b for b in range(strip_bw, bw)]
        row_part = lane_vecs[n_lane_in_col:] + [1 << (bw + r) for r in range(strip_bh, bh)]
        P_tile = from_cols_f2(col_part + row_part, total)
        P_tile_inv = invert_f2(P_tile)
        if P_tile_inv is None:
            continue

        strip_col_mask = (1 << strip_bw) - 1
        strip_row_mask = (1 << strip_bh) - 1
        strip_cols = [
            (((v >> bw) & strip_row_mask) << strip_bw) | (v & strip_col_mask)
            for v in strip_vecs
        ]
        P_strip = from_cols_f2(strip_cols, strip_bh + strip_bw)
        return IntraTilePackSpec(
            tile_shape=(h, w),
            strip_shape=(1 << strip_bh, 1 << strip_bw),
            P_tile=P_tile,
            P_tile_inv=P_tile_inv,
            P_strip=P_strip,
            n_f0_strip_bits=k,
            src_elem_bits=eb,
        )
    return None


def f2_matrix_to_shared_linear_bases(
    P_tile: F2Matrix,
    tile_shape: tuple[int, int],
) -> list[list[int]]:
    """Convert ANY 2D GF(2) bijection `P_tile` (`logical = P_tile @ packed`) into Gluon
    `SharedLinearLayout(offset_bases=...)` basis vectors `[[row_off, col_off], ...]`."""
    h, w = int(tile_shape[0]), int(tile_shape[1])
    bh = (h - 1).bit_length() if h > 1 else 0
    bw = (w - 1).bit_length() if w > 1 else 0
    if P_tile.n_rows != bh + bw or P_tile.n_cols != bh + bw:
        raise ValueError(f"P_tile shape ({P_tile.n_rows},{P_tile.n_cols}) mismatches tile {tile_shape}")
    col_mask = (1 << bw) - 1
    return [[P_tile.col(c) >> bw, P_tile.col(c) & col_mask] for c in range(bh + bw)]
