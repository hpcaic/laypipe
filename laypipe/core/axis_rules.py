"""LayPipe Module 3 Propagation Core (`axis_rules.py`): 1 Einsum Axis-Equivariance Law + 3 Guards + WGMMA Dual.

Unifies layout propagation across all ops (elem, cast, GEMM/WGMMA, reduce, broadcast, view, phi)
under a single mathematical rule over 3 axis classes:
  1. Free axes        -> all connected ports take the same left permutation pi (forming AND subgoals on multi-input/output)
  2. Contraction axes -> block-diagonal pure-axis Q_k on all connected inputs, output unchanged (single-input -> Mech 0!)
  3. Structural axes  -> conjugate across Edge.view_matrix; broadcast-dropped / kernel axes -> Mech 0!
Plus 1 hardware algebraic exception: Hopper WGMMA bilinear duality (A B)^T = B^T A^T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from laypipe.core.f2_core import (
    apply_left_pi,
    apply_view_backward,
    apply_view_forward,
    classify_right_T,
    invert_f2,
    matvec_f2,
    rank_f2,
    slice_cols_f2,
    solve_left_pi_mod_reg,
    solve_right_T,
)
from laypipe.core.infer import (
    _axis_bit_slices,
    _cta_warp_bits,
    _mma_rowcol_layout,
    factor_shape_pow2,
    get_hardware_port_layout,
    project_rows_layout,
    repack_cast_layout,
)
from laypipe.core.ir import (
    ArchSpec,
    Edge,
    F2Matrix,
    Graph,
    Layout,
    Node,
    axis_perm_view_matrix,
    eye_f2,
    matmul_f2,
)


# ---------------------------------------------------------------------------
# 1. Flat propagation step & footprint record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PropStep:
    """Single edge step produced by `apply_axis_equivariance`."""

    edge_id: int
    L_s: Layout
    L_d: Layout
    dirs: frozenset[str]                    # Allowed next propagation directions on this edge
    mutated_node_id: int                    # Node whose logical coordinates were left-multiplied
    node_pi: tuple[F2Matrix, int]           # Affine (P, c) applied in mutated_node_id's output space
    tag: str                                # Human-readable rule tag (e.g. "contraction_k", "free_up", "wgmma_dual")
    rewrite: dict[str, Any] | None = None   # Optional Layer-A IR rewrite metadata (e.g. paired_contraction_k / wgmma_dual)
    target_scope: str | None = None         # Optional overridden dst scope (e.g. after WGMMA dual moves rhs -> lhs!)


@dataclass(frozen=True)
class Mech0Hit:
    """Zero-cost algebraic absorption directly inside an operator (Reduce K-axis, Broadcast dropped axis, view cancel)."""

    op_id: int
    edge_id: int
    reason: str
    mutated_layout: Layout


# ---------------------------------------------------------------------------
# 2. Axis-slice algebra & 3 General Legality Guards
# ---------------------------------------------------------------------------

def axis_bit_slices(shape: tuple[int, ...]) -> list[tuple[int, int]]:
    """Return [(start_bit, n_bits), ...] for each axis (innermost axis at bit 0)."""
    atom_shape, _ = factor_shape_pow2(shape)
    return _axis_bit_slices(atom_shape)


def is_block_diagonal_on_axes(P: F2Matrix, shape: tuple[int, ...]) -> bool:
    """Return True iff P does NOT mix bits across different axes of `shape` (e.g., rejects (m, k ^ m))."""
    slices = axis_bit_slices(shape)
    total = sum(nb for _, nb in slices)
    if total != P.n_rows or total != P.n_cols:
        return False
    for st, nb in slices:
        if nb == 0:
            continue
        ax_mask = ((1 << nb) - 1) << st
        for r in range(st, st + nb):
            if (P.rows[r] & ~ax_mask) != 0:
                return False
    return True


def extract_axis_sub_pi(
    P: F2Matrix,
    c: int,
    shape: tuple[int, ...],
    axis: int,
) -> tuple[F2Matrix, int] | None:
    """Extract independent (P_ax, c_ax) on `axis`; returns None if `axis` is coupled with any other axis."""
    slices = axis_bit_slices(shape)
    if axis < 0 or axis >= len(slices):
        return None
    st, nb = slices[axis]
    if nb == 0:
        return eye_f2(0), 0
    ax_mask = ((1 << nb) - 1) << st
    # Check both rows (axis output depends only on axis) and cols (other axes do not depend on axis)
    sub_rows: list[int] = []
    for r in range(st, st + nb):
        if (P.rows[r] & ~ax_mask) != 0:
            return None
        sub_rows.append((P.rows[r] >> st) & ((1 << nb) - 1))
    for r in range(P.n_rows):
        if not (st <= r < st + nb) and (P.rows[r] & ax_mask) != 0:
            return None
    sub_c = (c >> st) & ((1 << nb) - 1)
    return F2Matrix(rows=tuple(sub_rows), n_cols=nb), sub_c


def axis_is_identity(P: F2Matrix, c: int, shape: tuple[int, ...], axis: int) -> bool:
    """Return True iff (P, c) leaves `axis` bit-for-bit untouched."""
    slices = axis_bit_slices(shape)
    if axis < 0 or axis >= len(slices):
        return True
    st, nb = slices[axis]
    for r in range(st, st + nb):
        if P.rows[r] != (1 << r) or ((c >> r) & 1) != 0:
            return False
    return True


def embed_axis_pis(
    target_shape: tuple[int, ...],
    axis_map: dict[int, tuple[F2Matrix, int]],
) -> tuple[F2Matrix, int] | None:
    """Build block-diagonal (P, c) on `target_shape` placing `axis_map[ax]` on axis `ax` and identity elsewhere."""
    slices = axis_bit_slices(target_shape)
    total = sum(nb for _, nb in slices)
    rows = [1 << r for r in range(total)]
    c_out = 0
    for ax, (sub_P, sub_c) in axis_map.items():
        if ax < 0 or ax >= len(slices):
            return None
        st, nb = slices[ax]
        if sub_P.n_rows != nb or sub_P.n_cols != nb:
            return None
        for k in range(nb):
            rows[st + k] = sub_P.rows[k] << st
        c_out |= (sub_c & ((1 << nb) - 1)) << st
    return F2Matrix(rows=tuple(rows), n_cols=total), c_out


def conjugate_pi_across_view(
    P: F2Matrix,
    c: int,
    view_matrix: F2Matrix | None,
    *,
    forward: bool,
) -> tuple[F2Matrix, int] | None:
    """Conjugate affine pi across Edge.view_matrix V:
    - forward (src -> dst): P' = V @ P @ V^{-1}, c' = V @ c
    - backward (dst -> src): P' = V^{-1} @ P @ V, c' = V^{-1} @ c
    """
    if view_matrix is None or view_matrix.is_identity():
        return P, c
    V_inv = invert_f2(view_matrix)
    if V_inv is None:
        return None
    if forward:
        P2 = matmul_f2(matmul_f2(view_matrix, P), V_inv)
        c2 = matvec_f2(view_matrix, c)
    else:
        P2 = matmul_f2(matmul_f2(V_inv, P), view_matrix)
        c2 = matvec_f2(V_inv, c)
    return P2, c2


def missing_warp_dims_on_axes(lay: Layout, shape: tuple[int, ...], axes: tuple[int, ...]) -> int:
    """Guard 1 (Reduce Warp Locality): dim(im(M) on K) - dim(M(F1) on K) = K bits scattered across warps."""
    slices = axis_bit_slices(shape)
    k_rows: list[int] = []
    for ax in axes:
        st, nb = slices[ax]
        for r in range(st, st + nb):
            if r < lay.M.n_rows:
                k_rows.append(lay.M.rows[r])
    if not k_rows:
        return 0
    M_k = F2Matrix(rows=tuple(k_rows), n_cols=lay.M.n_cols)
    n_f1 = lay.dims[0] + lay.dims[1] + lay.dims[2]
    M_k_f1 = slice_cols_f2(M_k, 0, n_f1)
    return rank_f2(M_k) - rank_f2(M_k_f1)


def _check_repeat_guard(P: F2Matrix, c: int, lay: Layout, shape: tuple[int, ...]) -> bool:
    """Guard 2 (Non-pow2 repeat safety): do not mix bits out of any axis carrying repeat > 1."""
    if not lay.repeat:
        return True
    slices = axis_bit_slices(shape)
    for ax, rep in enumerate(lay.repeat):
        if rep > 1 and ax < len(slices):
            if extract_axis_sub_pi(P, c, shape, ax) is None:
                return False
    return True


def _effective_edge_shape(edge: Edge) -> tuple[int, ...]:
    if edge.view_perm is not None and len(edge.view_perm) == len(edge.shape):
        return tuple(edge.shape[ax] for ax in edge.view_perm)
    return edge.shape


# ---------------------------------------------------------------------------
# 3. Core Law: 1 Einsum Axis-Equivariance Rule `apply_axis_equivariance`
# ---------------------------------------------------------------------------

def apply_axis_equivariance(
    graph: Graph,
    op: Node,
    edge: Edge | None,
    direction: str,
    L_s: Layout,
    L_d: Layout,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    arch: ArchSpec,
) -> tuple[list[Mech0Hit], list[list[PropStep]]]:
    """Unified 1-law axis-equivariance propagation across `op`.

    Returns `(mech0_hits, or_branches)`:
    - `mech0_hits`: zero-cost algebraic absorptions directly inside `op` (Reduce K-axis, Broadcast dropped axis).
    - `or_branches`: list of OR alternatives, where each alternative is a list of AND `PropStep`s
      that must ALL be satisfied simultaneously.
    """
    mech0: list[Mech0Hit] = []
    or_branches: list[list[PropStep]] = []

    # Case 3 (early handle): Broadcast upward (handles both rank-changing 1D-vs-2D and same-rank 2D-vs-2D).
    # For `B[i, j] = S[j]`, every thread `h` computing `(i, j) = ld_op(h)` needs `S[j]` at `proj_{free_axes}(ld_op(h))`.
    if op.kind == "broadcast" and direction == "up":
        in_es = graph.in_edges(op.id)
        if in_es and in_es[0].id in fwd:
            in_e = in_es[0]
            in_ls = apply_view_forward(fwd[in_e.id], in_e.view_matrix, in_e.view_perm)
            ld_op = apply_view_backward(L_d, edge.view_matrix, edge.view_perm) if edge is not None else L_d
            in_ld = project_rows_layout(ld_op, op.shape, op.free_axes, dst_elem_bits=in_e.elem_bits)
            if in_ls == in_ld:
                mech0.append(Mech0Hit(op_id=op.id, edge_id=(edge.id if edge else in_e.id),
                                      reason="broadcast_dropped_axis_absorb", mutated_layout=L_d))
            else:
                or_branches.append([
                    PropStep(in_e.id, in_ls, in_ld, frozenset({"up"}), op.id,
                             (eye_f2(in_ls.M.n_rows), 0), "bcast_proj_up")
                ])
            return mech0, or_branches
        # Unseeded input edge (e.g., synthetic broadcast test): check pure dropped-axis Mech 0 absorption
        pi_b = solve_left_pi_mod_reg(
            L_d, L_s,
            axis_slices=axis_bit_slices(_effective_edge_shape(edge) if edge is not None else op.shape),
        )
        if pi_b is not None:
            conj_b = conjugate_pi_across_view(
                pi_b[0], pi_b[1], edge.view_matrix if edge is not None else None, forward=False
            )
            if conj_b is not None and is_block_diagonal_on_axes(conj_b[0], op.shape) and all(
                axis_is_identity(conj_b[0], conj_b[1], op.shape, ax) for ax in op.free_axes
            ):
                mech0.append(Mech0Hit(op_id=op.id, edge_id=(edge.id if edge else -1),
                                      reason="broadcast_dropped_axis_absorb", mutated_layout=L_d))
        return mech0, or_branches

    # Compute exact left affine map pi in the active port's coordinate space (modulo zero-cost GL(V_reg)
    # so arbitrary intra-thread register column orderings never block block-diagonal axis equivariance!):
    # - direction == "down": change op's input from L_d -> L_s => pi_dn(L_d) == L_s (mod GL(V_reg))
    # - direction == "up":   change op's output from L_s -> L_d => pi_up(L_s) == L_d (mod GL(V_reg))
    needs_blk_diag = op.kind in ("wgmma", "mma", "reduce", "broadcast")
    if direction == "down":
        port_shape = _effective_edge_shape(edge) if edge is not None else op.shape
        ax_sl = axis_bit_slices(port_shape) if needs_blk_diag else None
        pi = solve_left_pi_mod_reg(L_s, L_d, axis_slices=ax_sl)
        if pi is None:
            return mech0, or_branches
        P_port, c_port = pi
        if op.kind not in ("elem", "cast", "phi") and not _check_repeat_guard(P_port, c_port, L_d, port_shape):
            return mech0, or_branches
    else:
        eff_sh = _effective_edge_shape(edge) if edge is not None else op.shape
        ax_sl = axis_bit_slices(eff_sh) if needs_blk_diag else None
        pi_raw = solve_left_pi_mod_reg(L_d, L_s, axis_slices=ax_sl)
        if pi_raw is None:
            return mech0, or_branches
        # Pull pi backward across edge.view_matrix into op's own output coordinate space!
        conj = conjugate_pi_across_view(
            pi_raw[0], pi_raw[1], edge.view_matrix if edge is not None else None, forward=False
        )
        if conj is None:
            return mech0, or_branches
        P_port, c_port = conj
        port_shape = op.shape
        if op.kind not in ("elem", "cast", "phi") and not _check_repeat_guard(P_port, c_port, L_s, port_shape):
            return mech0, or_branches

    # -----------------------------------------------------------------------
    # Case 1: GEMM / WGMMA (free axes M, N + contraction axis K!)
    # -----------------------------------------------------------------------
    if op.kind in ("wgmma", "mma"):
        if direction == "down" and edge is not None:
            if edge.dst_port in ("lhs", "rhs"):
                # lhs shape=(M, K): free=axis 0 (M), contract=axis 1 (K)
                # rhs shape=(K, N): contract=axis 0 (K), free=axis 1 (N)
                k_ax = 1 if edge.dst_port == "lhs" else 0
                free_ax = 0 if edge.dst_port == "lhs" else 1
                sub_k = extract_axis_sub_pi(P_port, c_port, port_shape, k_ax)
                sub_f = extract_axis_sub_pi(P_port, c_port, port_shape, free_ax)
                if sub_k is None or sub_f is None:
                    return mech0, or_branches  # Reject coupled (m, k ^ m) non-block-diagonal maps!

                k_moved = not axis_is_identity(P_port, c_port, port_shape, k_ax)
                f_moved = not axis_is_identity(P_port, c_port, port_shape, free_ax)
                and_steps: list[PropStep] = []

                # 1a. Contraction axis K: sibling backward turn to the other operand (output C unchanged!)
                if k_moved:
                    if not op.allow_reduce_reorder:
                        return mech0, or_branches
                    sib_port = "rhs" if edge.dst_port == "lhs" else "lhs"
                    sib_edges = [e for e in graph.in_edges(op.id) if e.dst_port == sib_port]
                    if not sib_edges:
                        return mech0, or_branches
                    sib_e = sib_edges[0]
                    sib_shape = _effective_edge_shape(sib_e)
                    sib_k_ax = 0 if sib_port == "rhs" else 1
                    sib_pi = embed_axis_pis(sib_shape, {sib_k_ax: sub_k})
                    if sib_pi is None or sib_e.id not in bwd:
                        return mech0, or_branches
                    sib_L_d_new = apply_left_pi(bwd[sib_e.id], sib_pi[0], sib_pi[1])
                    sib_L_s = (
                        apply_view_forward(fwd[sib_e.id], sib_e.view_matrix, sib_e.view_perm)
                        if sib_e.id in fwd
                        else bwd[sib_e.id]
                    )
                    lhs_e = edge if edge.dst_port == "lhs" else sib_e
                    rhs_e = sib_e if edge.dst_port == "lhs" else edge
                    rw = {
                        "kind": "paired_contraction_k",
                        "op_id": op.id,
                        "lhs_edge": lhs_e.id,
                        "rhs_edge": rhs_e.id,
                        "P_k_rows": sub_k[0].rows,
                        "c_k": sub_k[1],
                    }
                    and_steps.append(
                        PropStep(
                            edge_id=sib_e.id,
                            L_s=sib_L_s,
                            L_d=sib_L_d_new,
                            dirs=frozenset({"up"}),
                            mutated_node_id=op.id,
                            node_pi=(eye_f2(sum(nb for _, nb in axis_bit_slices(op.shape))), 0),
                            tag="contraction_k_sibling",
                            rewrite=rw,
                        )
                    )

                # 1b. Free axis M (from lhs) or N (from rhs): push downstream to output C (+ acc AND)
                if f_moved:
                    out_ax = 0 if edge.dst_port == "lhs" else 1
                    c_pi = embed_axis_pis(op.shape, {out_ax: sub_f})
                    if c_pi is None:
                        return mech0, or_branches
                    for oe in graph.out_edges(op.id):
                        if oe.id not in fwd:
                            continue
                        new_ls = apply_view_forward(apply_left_pi(fwd[oe.id], c_pi[0], c_pi[1]), oe.view_matrix, oe.view_perm)
                        cur_ld = bwd.get(oe.id, apply_view_forward(fwd[oe.id], oe.view_matrix, oe.view_perm))
                        and_steps.append(
                            PropStep(
                                edge_id=oe.id, L_s=new_ls, L_d=cur_ld,
                                dirs=frozenset({"down"}), mutated_node_id=op.id,
                                node_pi=c_pi, tag="gemm_free_down",
                            )
                        )
                    for ae in graph.in_edges(op.id):
                        if ae.dst_port == "acc" and ae.id in bwd:
                            acc_ls = apply_view_forward(fwd[ae.id], ae.view_matrix, ae.view_perm) if ae.id in fwd else bwd[ae.id]
                            acc_ld = apply_left_pi(bwd[ae.id], c_pi[0], c_pi[1])
                            and_steps.append(
                                PropStep(
                                    edge_id=ae.id, L_s=acc_ls, L_d=acc_ld,
                                    dirs=frozenset({"up"}), mutated_node_id=op.id,
                                    node_pi=c_pi, tag="gemm_acc_sibling",
                                )
                            )

                if and_steps:
                    or_branches.append(and_steps)
                return mech0, or_branches

        elif direction == "up":
            # Special exact GEMM transpose identity: (A @ B)^T = B^T @ A^T!
            # Allows pushing a (1, 0) transpose UP across GEMM1 (e.g. act(A@B)^T @ D) to Load(A), Load(B)
            # with 0 inter-GEMM SMEM transpose bridge (handles BOTH square M==N and rectangular M!=N tiles!).
            m_dual_gran = (arch.mma_atom.m_atom * 4) if arch.mma_isa == "wgmma" else arch.mma_atom.m_atom
            V_c_t = (
                axis_perm_view_matrix(op.shape, (1, 0))
                if (len(op.shape) == 2 and op.shape[1] % m_dual_gran == 0)
                else None
            )
            is_transpose_dual = False
            if V_c_t is not None:
                if c_port == 0 and P_port == V_c_t:
                    is_transpose_dual = True
                else:
                    n_warp_chk = _cta_warp_bits(graph, arch)
                    ct_acc = _mma_rowcol_layout(
                        (op.shape[1], op.shape[0]), op.elem_bits, n_warp_chk,
                        is_fp8_wgmma_a=False, arch=arch, port="acc",
                    )
                    ct_in_orig = apply_view_backward(ct_acc, V_c_t, (1, 0))
                    ld_op_chk = apply_view_backward(L_d, edge.view_matrix, edge.view_perm) if edge is not None else L_d
                    if ct_in_orig.dims != ld_op_chk.dims and (
                        ct_in_orig.dims[0] + ct_in_orig.dims[1] == ld_op_chk.dims[0] + ld_op_chk.dims[1]
                    ):
                        ct_in_orig = Layout(
                            M=ct_in_orig.M, b=ct_in_orig.b, dims=ld_op_chk.dims, repeat=ct_in_orig.repeat
                        )
                    rt_chk = solve_right_T(ct_in_orig, ld_op_chk)
                    if rt_chk is not None and classify_right_T(rt_chk[0], rt_chk[1], ct_in_orig.dims) in (
                        "identity", "zero_reg_rename"
                    ):
                        is_transpose_dual = True
            if is_transpose_dual and V_c_t is not None:
                lhs_es = [e for e in graph.in_edges(op.id) if e.dst_port == "lhs"]
                rhs_es = [e for e in graph.in_edges(op.id) if e.dst_port == "rhs"]
                if lhs_es and rhs_es:
                    lhs_e, rhs_e = lhs_es[0], rhs_es[0]
                    n_warp = _cta_warp_bits(graph, arch)
                    # New GEMM computes B^T (N, K) @ A^T (K, M) = C^T (N, M)
                    b_sh = _effective_edge_shape(rhs_e)  # (K, N)
                    a_sh = _effective_edge_shape(lhs_e)  # (M, K)
                    bt_sh = (b_sh[1], b_sh[0])
                    at_sh = (a_sh[1], a_sh[0])
                    V_b = axis_perm_view_matrix(b_sh, (1, 0))
                    V_a = axis_perm_view_matrix(a_sh, (1, 0))
                    if V_b is None or V_a is None:
                        return mech0, or_branches
                    # B^T moves to lhs, A^T moves to rhs
                    b_req = apply_view_backward(
                        get_hardware_port_layout(op, "lhs", bt_sh, rhs_e.elem_bits, arch, n_warp), V_b, (1, 0)
                    )
                    a_req = apply_view_backward(
                        get_hardware_port_layout(op, "rhs", at_sh, lhs_e.elem_bits, arch, n_warp), V_a, (1, 0)
                    )
                    b_ls = apply_view_forward(fwd[rhs_e.id], rhs_e.view_matrix, rhs_e.view_perm) if rhs_e.id in fwd else bwd[rhs_e.id]
                    a_ls = apply_view_forward(fwd[lhs_e.id], lhs_e.view_matrix, lhs_e.view_perm) if lhs_e.id in fwd else bwd[lhs_e.id]
                    rw_t = {
                        "kind": "gemm_transpose_dual",
                        "op_id": op.id,
                        "lhs_edge": lhs_e.id,
                        "rhs_edge": rhs_e.id,
                    }
                    or_branches.append([
                        PropStep(rhs_e.id, b_ls, b_req, frozenset({"up"}), op.id, (V_c_t, 0), "gemm_t_dual_b", rewrite=rw_t, target_scope="shared"),
                        PropStep(lhs_e.id, a_ls, a_req, frozenset({"up"}), op.id, (V_c_t, 0), "gemm_t_dual_a", rewrite=rw_t, target_scope="shared"),
                    ])
                    return mech0, or_branches

            # Pull output C permutation backward into GEMM iff block-diagonal diag(P_M, P_N)
            sub_m = extract_axis_sub_pi(P_port, c_port, op.shape, 0)
            sub_n = extract_axis_sub_pi(P_port, c_port, op.shape, 1)
            if sub_m is None or sub_n is None:
                return mech0, or_branches
            m_moved = not axis_is_identity(P_port, c_port, op.shape, 0)
            n_moved = not axis_is_identity(P_port, c_port, op.shape, 1)
            and_steps = []
            for ie in graph.in_edges(op.id):
                if ie.id not in bwd:
                    continue
                esh = _effective_edge_shape(ie)
                if ie.dst_port == "lhs" and m_moved:
                    l_pi = embed_axis_pis(esh, {0: sub_m})
                    if l_pi is None:
                        return mech0, or_branches
                    ls = apply_view_forward(fwd[ie.id], ie.view_matrix, ie.view_perm) if ie.id in fwd else bwd[ie.id]
                    and_steps.append(
                        PropStep(ie.id, ls, apply_left_pi(bwd[ie.id], l_pi[0], l_pi[1]),
                                 frozenset({"up"}), op.id, (P_port, c_port), "gemm_m_up")
                    )
                elif ie.dst_port == "rhs" and n_moved:
                    r_pi = embed_axis_pis(esh, {1: sub_n})
                    if r_pi is None:
                        return mech0, or_branches
                    ls = apply_view_forward(fwd[ie.id], ie.view_matrix, ie.view_perm) if ie.id in fwd else bwd[ie.id]
                    and_steps.append(
                        PropStep(ie.id, ls, apply_left_pi(bwd[ie.id], r_pi[0], r_pi[1]),
                                 frozenset({"up"}), op.id, (P_port, c_port), "gemm_n_up")
                    )
                elif ie.dst_port == "acc" and (m_moved or n_moved):
                    ls = apply_view_forward(fwd[ie.id], ie.view_matrix, ie.view_perm) if ie.id in fwd else bwd[ie.id]
                    and_steps.append(
                        PropStep(ie.id, ls, apply_left_pi(bwd[ie.id], P_port, c_port),
                                 frozenset({"up"}), op.id, (P_port, c_port), "gemm_acc_up")
                    )
            if and_steps:
                or_branches.append(and_steps)
            return mech0, or_branches

    # -----------------------------------------------------------------------
    # Case 2: Reduce (single-input contraction axis -> Mech 0! Free axes -> propagate)
    # -----------------------------------------------------------------------
    if op.kind == "reduce":
        if direction == "down" and edge is not None:
            if not is_block_diagonal_on_axes(P_port, port_shape):
                return mech0, or_branches
            k_moved = any(not axis_is_identity(P_port, c_port, port_shape, ax) for ax in op.contraction_axes)
            f_moved = any(not axis_is_identity(P_port, c_port, port_shape, ax) for ax in op.free_axes)
            if k_moved:
                if not op.allow_reduce_reorder:
                    return mech0, or_branches
                # Guard 1: Reduce Warp locality (must not scatter reduction dim across more warps)
                if missing_warp_dims_on_axes(L_s, port_shape, op.contraction_axes) > missing_warp_dims_on_axes(L_d, port_shape, op.contraction_axes):
                    return mech0, or_branches
            if not f_moved:
                # Pure contraction-axis permutation on single-input Reduce -> Mech 0 zero-cost absorption!
                mech0.append(Mech0Hit(op_id=op.id, edge_id=edge.id, reason="reduce_contraction_absorb", mutated_layout=L_s))
                return mech0, or_branches
            # Free axes also moved -> propagate free-axis sub-permutation downstream
            out_axis_map: dict[int, tuple[F2Matrix, int]] = {}
            for out_idx, in_ax in enumerate(sorted(op.free_axes)):
                sub = extract_axis_sub_pi(P_port, c_port, port_shape, in_ax)
                if sub is None:
                    return mech0, or_branches
                out_axis_map[out_idx] = sub
            out_pi = embed_axis_pis(op.shape, out_axis_map)
            if out_pi is None:
                return mech0, or_branches
            and_steps = []
            for oe in graph.out_edges(op.id):
                if oe.id in fwd:
                    new_ls = apply_view_forward(apply_left_pi(fwd[oe.id], out_pi[0], out_pi[1]), oe.view_matrix, oe.view_perm)
                    cur_ld = bwd.get(oe.id, apply_view_forward(fwd[oe.id], oe.view_matrix, oe.view_perm))
                    and_steps.append(PropStep(oe.id, new_ls, cur_ld, frozenset({"down"}), op.id, out_pi, "reduce_free_down"))
            if and_steps:
                or_branches.append(and_steps)
            return mech0, or_branches

        elif direction == "up":
            # Lift free-axis permutation to input as diag(pi_free, I_K)
            in_es = graph.in_edges(op.id)
            if not in_es:
                return mech0, or_branches
            in_e = in_es[0]
            in_shape = _effective_edge_shape(in_e)
            if not is_block_diagonal_on_axes(P_port, op.shape):
                return mech0, or_branches
            in_axis_map: dict[int, tuple[F2Matrix, int]] = {}
            for out_idx, in_ax in enumerate(sorted(op.free_axes)):
                sub = extract_axis_sub_pi(P_port, c_port, op.shape, out_idx)
                if sub is None:
                    return mech0, or_branches
                in_axis_map[in_ax] = sub
            in_pi = embed_axis_pis(in_shape, in_axis_map)
            if in_pi is None or in_e.id not in fwd:
                return mech0, or_branches
            in_ls = apply_view_forward(fwd[in_e.id], in_e.view_matrix, in_e.view_perm)
            or_branches.append([
                PropStep(in_e.id, in_ls, apply_left_pi(in_ls, in_pi[0], in_pi[1]),
                         frozenset({"up"}), op.id, (P_port, c_port), "reduce_free_up")
            ])
            return mech0, or_branches

    # -----------------------------------------------------------------------
    # Case 4: Free-axis pointwise ops (`elem`, `cast`, `phi`)
    # -----------------------------------------------------------------------
    if op.kind in ("elem", "cast", "phi"):
        if direction == "up":
            ld_op = apply_view_backward(L_d, edge.view_matrix, edge.view_perm) if edge is not None else L_d
            and_steps = []
            for ie in graph.in_edges(op.id):
                src_n = graph.nodes[ie.src_op]
                # Skip broadcast sibling whose kept_axes are 100% untouched by (P_port, c_port)!
                if src_n.kind == "broadcast":
                    if is_block_diagonal_on_axes(P_port, op.shape) and all(
                        axis_is_identity(P_port, c_port, op.shape, ax) for ax in src_n.free_axes
                    ):
                        continue
                cur_ld_base = bwd.get(ie.id)
                cur_ls = apply_view_forward(fwd[ie.id], ie.view_matrix, ie.view_perm) if ie.id in fwd else None
                if cur_ld_base is None and cur_ls is None:
                    continue
                target_ld = repack_cast_layout(ld_op, ie.elem_bits) if op.kind == "cast" else ld_op
                if cur_ls is None:
                    cur_ls = cur_ld_base
                and_steps.append(
                    PropStep(
                        edge_id=ie.id,
                        L_s=cur_ls,
                        L_d=target_ld,
                        dirs=frozenset({"up"}),
                        mutated_node_id=op.id,
                        node_pi=(P_port, c_port),
                        tag=f"{op.kind}_up",
                    )
                )
            if and_steps:
                or_branches.append(and_steps)
            return mech0, or_branches

        elif direction == "down" and edge is not None:
            and_steps = []
            # 4a. Push down to every outgoing edge of `op`
            for oe in graph.out_edges(op.id):
                out_ls_raw = repack_cast_layout(L_s, op.elem_bits) if op.kind == "cast" else L_s
                out_ls = apply_view_forward(out_ls_raw, oe.view_matrix, oe.view_perm)
                if oe.id in bwd:
                    out_ld = bwd[oe.id]
                else:
                    out_ld_raw = repack_cast_layout(L_d, op.elem_bits) if op.kind == "cast" else L_d
                    out_ld = apply_view_forward(out_ld_raw, oe.view_matrix, oe.view_perm)
                and_steps.append(
                    PropStep(
                        edge_id=oe.id,
                        L_s=out_ls,
                        L_d=out_ld,
                        dirs=frozenset({"down"}),
                        mutated_node_id=op.id,
                        node_pi=(P_port, c_port),
                        tag=f"{op.kind}_down",
                    )
                )
            # 4b. Multi-input elem/phi: sibling incoming edges must ALSO match `L_s` via upward propagation!
            for ie in graph.in_edges(op.id):
                if ie.id == edge.id:
                    continue
                src_n = graph.nodes[ie.src_op]
                if src_n.kind == "broadcast":
                    if is_block_diagonal_on_axes(P_port, op.shape) and all(
                        axis_is_identity(P_port, c_port, op.shape, ax) for ax in src_n.free_axes
                    ):
                        continue
                sib_ls = apply_view_forward(fwd[ie.id], ie.view_matrix, ie.view_perm) if ie.id in fwd else bwd.get(ie.id)
                if sib_ls is None:
                    continue
                and_steps.append(
                    PropStep(
                        edge_id=ie.id,
                        L_s=sib_ls,
                        L_d=L_s,
                        dirs=frozenset({"up"}),
                        mutated_node_id=op.id,
                        node_pi=(P_port, c_port),
                        tag=f"{op.kind}_sibling_up",
                    )
                )
            if and_steps:
                or_branches.append(and_steps)
            return mech0, or_branches

    return mech0, or_branches


# ---------------------------------------------------------------------------
# 4. Hardware Algebraic Exception: Hopper WGMMA Bilinear Duality (A B)^T = B^T A^T
# ---------------------------------------------------------------------------

def try_wgmma_bilinear_dual(
    graph: Graph,
    op: Node,
    edge: Edge,
    L_s: Layout,
    L_d: Layout,
    fwd: dict[int, Layout],
    bwd: dict[int, Layout],
    arch: ArchSpec,
) -> list[list[PropStep]]:
    """Hopper WGMMA Bilinear Duality: when RHS is trapped in registers (`elem{"reg"} -> wgmma.rhs{"shared"}`),
    swap (A, B) -> (B^T, A^T) so the register operand moves to WGMMA.lhs (which allows "reg") and
    output C becomes C^T (pushed downstream to be absorbed outside the loop / at Store!).
    """
    if arch.mma_isa != "wgmma" or op.kind != "wgmma" or edge.dst_port != "rhs":
        return []
    lhs_edges = [e for e in graph.in_edges(op.id) if e.dst_port == "lhs"]
    if not lhs_edges or len(op.shape) != 2:
        return []
    lhs_e = lhs_edges[0]
    lhs_src = graph.nodes[lhs_e.src_op]
    lhs_out_scopes = arch.port_allowed_scopes.get((lhs_src.kind, "out"), frozenset({"reg"}))
    # Dual only avoids R2S if the OTHER operand (former lhs) can reside in SMEM ("shared")!
    if "shared" not in lhs_out_scopes:
        return []

    # Hopper WGMMA dual puts original N on M_dual -> requires N % 64 == 0 (e.g. 64, 128, 192, 256; rejects 96)
    m_dual_gran = arch.mma_atom.m_atom * 4
    if op.shape[1] % m_dual_gran != 0:
        return []
    V_c = axis_perm_view_matrix(op.shape, (1, 0))
    n_warp = _cta_warp_bits(graph, arch)
    b_sh = _effective_edge_shape(edge)  # (K, N)
    bt_sh = (b_sh[1], b_sh[0])          # (N, K) -> B^T becomes WGMMA.lhs (RS mode in registers!)
    V_b = axis_perm_view_matrix(b_sh, (1, 0))
    if V_c is None or V_b is None:
        return []
    b_marlin_req = apply_view_backward(
        get_hardware_port_layout(op, "lhs", bt_sh, edge.elem_bits, arch, n_warp), V_b, (1, 0)
    )
    rw = {
        "kind": "wgmma_bilinear_dual",
        "op_id": op.id,
        "orig_lhs_edge": lhs_e.id,
        "orig_rhs_edge": edge.id,
    }
    and_steps: list[PropStep] = []
    # 1) Upstream Marlin/FP8-dual derivation: push WGMMA-RS lhs layout backward through dequant/elem OR direct FP8 Load!
    if graph.nodes[edge.src_op].kind in ("elem", "cast", "load"):
        and_steps.append(
            PropStep(
                edge_id=edge.id,
                L_s=L_s,
                L_d=b_marlin_req,
                dirs=frozenset({"up"}),
                mutated_node_id=op.id,
                node_pi=(V_c, 0),
                tag="wgmma_dual_marlin_up",
                rewrite=rw,
                target_scope="reg",
            )
        )
    # 2) Downstream output C^T hoisting: skip const_init=0 loop-carried back-edges (0^T == 0, loop-invariant!)
    for oe in graph.out_edges(op.id):
        if oe.id not in fwd:
            continue
        if oe.is_loop_carried and graph.nodes[oe.dst_op].attrs.get("const_init", False):
            continue
        c_ls = apply_view_forward(apply_left_pi(fwd[oe.id], V_c, 0), oe.view_matrix, oe.view_perm)
        c_ld = bwd.get(oe.id, apply_view_forward(fwd[oe.id], oe.view_matrix, oe.view_perm))
        and_steps.append(
            PropStep(
                edge_id=oe.id,
                L_s=c_ls,
                L_d=c_ld,
                dirs=frozenset({"down"}),
                mutated_node_id=op.id,
                node_pi=(V_c, 0),
                tag="wgmma_bilinear_dual",
                rewrite=rw,
            )
        )
    if not and_steps:
        and_steps.append(
            PropStep(
                edge_id=edge.id,
                L_s=L_s,
                L_d=L_s,
                dirs=frozenset(),
                mutated_node_id=op.id,
                node_pi=(V_c, 0),
                tag="wgmma_bilinear_dual",
                rewrite=rw,
            )
        )
    return [and_steps]
