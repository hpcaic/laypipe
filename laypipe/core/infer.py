"""LayPipe Module 2 (`infer.py`): Set-propagation dual-table layout inference & 2D orthogonal conflict detection.

O(|V| + |E|) two-pass inference strictly matching LAYPIPE_MINIMAL_SYSTEM_DESIGN.md:
- Pass 1 (Forward): seeds Load (128-bit coalesced soft seed), MMA/WGMMA acc (hard seed), Reduce (projection),
  propagates only when incoming set |S_fwd| == 1 (handling broadcast compatibility on kept_axes), stops on
  divergence (join_stops), plus loop-header phi back-edge tail check.
- Pass 2 (Backward): seeds MMA/WGMMA/Store hard anchors, propagates backward only when outgoing set |S_bwd| == 1,
  stops on divergence (fork_stops), plus symmetric loop back-edge tail check.
- Pass 3 (Orthogonal Extraction & Chain Dedup): detects Geometry M mismatch OR Scope empty-intersection across
  all 3 structural conflict classes (`bwd_bwd`, `fwd_fwd`, `fwd_bwd`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from laypipe.core.f2_core import (
    apply_view_backward,
    apply_view_forward,
    from_cols_f2,
)
from laypipe.core.ir import (
    ArchSpec,
    Edge,
    F2Matrix,
    Graph,
    H100_SPEC,
    Layout,
    Node,
)


# ---------------------------------------------------------------------------
# 1. Conflict data structure (covers fwd_bwd, bwd_bwd, fwd_fwd x {geom, scope})
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Conflict:
    """Single deduplicated layout and/or storage-scope conflict."""

    id: int
    kind: str                                   # "fwd_bwd" | "bwd_bwd" | "fwd_fwd"
    has_geom_conflict: bool
    has_scope_conflict: bool
    # For fwd_bwd:
    edge_id: int | None = None
    L_src: Layout | None = None
    L_dst: Layout | None = None
    src_scopes: frozenset[str] = frozenset()
    dst_scopes: frozenset[str] = frozenset()
    chain_edges: tuple[int, ...] = ()
    # For bwd_bwd (fork) & fwd_fwd (join):
    node_id: int | None = None
    L_fwd: Layout | None = None
    up_allowed_scopes: frozenset[str] = frozenset()
    consumer_edges: tuple[tuple[int, Layout | None, frozenset[str]], ...] = ()
    producer_edges: tuple[tuple[int, Layout | None, frozenset[str]], ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)

    def summary(self, graph: Graph) -> str:
        reasons = []
        if self.has_geom_conflict:
            reasons.append("GEOM")
        if self.has_scope_conflict:
            reasons.append("SCOPE")
        rstr = "+".join(reasons)
        if self.kind == "fwd_bwd" and self.edge_id is not None:
            e = graph.edges[self.edge_id]
            s = graph.nodes[e.src_op]
            d = graph.nodes[e.dst_op]
            return (
                f"C{self.id} [fwd_bwd:{rstr}] E{e.id}: {s.name} -> {d.name}.{e.dst_port} "
                f"(src_sc={set(self.src_scopes)}, dst_sc={set(self.dst_scopes)}, chain={self.chain_edges})"
            )
        n = graph.nodes[self.node_id] if self.node_id is not None else None
        nname = n.name if n else "?"
        if self.kind == "bwd_bwd":
            cons_str = ", ".join(
                f"E{eid}->{graph.nodes[graph.edges[eid].dst_op].name}.{graph.edges[eid].dst_port}"
                for eid, _, _ in self.consumer_edges
            )
            return f"C{self.id} [bwd_bwd:{rstr}] Fork N{self.node_id}({nname}) -> [{cons_str}]"
        prod_str = ", ".join(
            f"E{eid}({graph.nodes[graph.edges[eid].src_op].name})"
            for eid, _, _ in self.producer_edges
        )
        return f"C{self.id} [fwd_fwd:{rstr}] Join N{self.node_id}({nname}) <- [{prod_str}]"


# ---------------------------------------------------------------------------
# 2. Pure geometric hardware layout builders (ZERO storage-domain tag `d`!)
# ---------------------------------------------------------------------------

def factor_shape_pow2(shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Factor shape into (pow2_atom_shape, odd_repeat_factors). Returns repeat=() if all power-of-2."""
    atoms: list[int] = []
    reps: list[int] = []
    any_rep = False
    for d in shape:
        if d <= 0:
            atoms.append(1)
            reps.append(1)
            continue
        lsb = d & -d
        rep = d // lsb
        atoms.append(lsb)
        reps.append(rep)
        if rep > 1:
            any_rep = True
    return tuple(atoms), (tuple(reps) if any_rep else ())


def _axis_bit_slices(atom_shape: tuple[int, ...]) -> list[tuple[int, int]]:
    """Return [(start_bit, n_bits), ...] for each axis (innermost axis at bit 0)."""
    slices = [(0, 0)] * len(atom_shape)
    cur = 0
    for ax in range(len(atom_shape) - 1, -1, -1):
        nb = (atom_shape[ax] - 1).bit_length() if atom_shape[ax] > 1 else 0
        slices[ax] = (cur, nb)
        cur += nb
    return slices


def _slot_bits_for_dtype(elem_bits: int) -> int:
    """Sub-32-bit packing bits in V_slot: fp32->0, fp16/bf16->1, fp8->2, fp4->3."""
    if elem_bits >= 32 or elem_bits <= 0:
        return 0
    return (32 // elem_bits).bit_length() - 1


def _build_layout_from_bit_assignment(
    total_log_bits: int,
    slot_bits: list[int],
    reg_bits: list[int],
    lane_bits: list[int],
    warp_bits: list[int],
    repeat: tuple[int, ...] = (),
) -> Layout:
    """Construct pure geometric Layout(M, b=0, dims, repeat) from per-tier logical bit lists.

    Any column assigned `-1` represents a replicated (broadcast) hardware bit in ker(M).
    """
    cols: list[int] = []
    for bit_idx in slot_bits + reg_bits + lane_bits + warp_bits:
        cols.append((1 << bit_idx) if 0 <= bit_idx < total_log_bits else 0)
    M = from_cols_f2(cols, total_log_bits)
    dims = (len(slot_bits), len(reg_bits), len(lane_bits), len(warp_bits))
    return Layout(M=M, b=0, dims=dims, repeat=repeat)


def _cta_warp_bits(graph: Graph, arch: ArchSpec) -> int:
    """Consistent CTA warp bit width (2 bits = 4 warps = 1 Hopper WG by default)."""
    nw = int(graph.attrs.get("num_warps", 4 if arch.mma_isa == "wgmma" else 4))
    return max(1, (max(1, nw) - 1).bit_length())


def make_128b_coalesced_layout(
    shape: tuple[int, ...],
    elem_bits: int,
    n_warp: int = 2,
    *,
    contiguous_axis: int | None = None,
) -> Layout:
    """Soft seed for Load / hard anchor for Store: 128-bit coalesced full-bandwidth geometric layout."""
    atom_shape, repeat = factor_shape_pow2(shape)
    slices = _axis_bit_slices(atom_shape)
    total_log = sum(nb for _, nb in slices)
    n_lane = 5
    n_slot_target = min(_slot_bits_for_dtype(elem_bits), total_log)

    # Order logical bits starting from physically contiguous axis (default innermost dim = ndim - 1)
    ndim = len(atom_shape)
    c_ax = (ndim - 1) if contiguous_axis is None else (contiguous_axis % max(1, ndim))
    axis_order = [c_ax] + [ax for ax in range(ndim - 1, -1, -1) if ax != c_ax]
    ordered_bits: list[int] = []
    for ax in axis_order:
        st, nb = slices[ax]
        ordered_bits.extend(range(st, st + nb))

    # 128-bit vector width per thread = log2(128 / elem_bits) bits (split into V_slot + low V_reg)
    vec_bits = max(n_slot_target, (128 // max(1, elem_bits)).bit_length() - 1)
    avail = list(ordered_bits)

    # 1. Assign V_slot from lowest contiguous bits
    slot_bits: list[int] = []
    for _ in range(n_slot_target):
        slot_bits.append(avail.pop(0) if avail else -1)

    # 2. Reserve low V_reg for rest of 128-bit vector word
    low_reg_count = max(0, vec_bits - len(slot_bits))
    low_reg_bits: list[int] = []
    for _ in range(low_reg_count):
        if len(avail) > n_lane + n_warp:
            low_reg_bits.append(avail.pop(0))
        elif avail and len(avail) > n_lane:
            low_reg_bits.append(avail.pop(0))

    # 3. Assign 5 V_lane bits (32 threads coalesce along contiguous dimension!)
    lane_bits: list[int] = []
    for _ in range(n_lane):
        lane_bits.append(avail.pop(0) if avail else -1)

    # 4. Assign V_warp bits from outermost remaining bits (warps split outer rows cleanly)
    warp_bits: list[int] = []
    for _ in range(n_warp):
        warp_bits.append(avail.pop(-1) if avail else -1)

    # 5. Remaining logical bits go to V_reg
    reg_bits = low_reg_bits + avail
    return _build_layout_from_bit_assignment(
        total_log, slot_bits, reg_bits, lane_bits, warp_bits, repeat=repeat
    )


def _mma_rowcol_layout(
    shape: tuple[int, ...],
    elem_bits: int,
    n_warp: int,
    *,
    is_fp8_wgmma_a: bool = False,
) -> Layout:
    """Real NVIDIA WGMMA / mma.sync 2D fragment thread layout (M rows x N/K cols).

    Acc (fp32) & FP16 WGMMA-RS A-operand (m64nNk16):
      - col bit 0 -> F0[0] (V_reg[0] in fp32, packed into V_slot[0] in fp16)
      - col bits 1, 2 -> V_lane[0, 1] (lane % 4)
      - row bits 0, 1, 2 -> V_lane[2, 3, 4] (lane // 4)
      - col bit 3 -> F0[1] (next 8-col half; in fp8 cast this lands in V_slot[1]!)
      - row bit 3 -> next V_reg (second 8 rows of 16-row tile)
      - row bits 4.. -> V_warp (4 warps x 16 rows = 64 rows per WG)
      - remaining col/row bits -> remaining V_reg
    FP8 WGMMA-RS A-operand (m64nNk32):
      - col bits 0, 1 -> V_slot[0, 1] (4 contiguous FP8 tokens per 32-bit reg!)
      - col bits 2, 3 -> V_lane[0, 1] (lane % 4 x 4 tokens = 16 tokens)
      - row bits 0, 1, 2 -> V_lane[2, 3, 4]
      - row bit 3 -> V_reg[0]
      - row bits 4.. -> V_warp
    """
    if len(shape) != 2:
        return make_128b_coalesced_layout(shape, elem_bits, n_warp)

    atom_shape, repeat = factor_shape_pow2(shape)
    slices = _axis_bit_slices(atom_shape)
    total_log = sum(nb for _, nb in slices)
    row_st, row_nb = slices[0]
    col_st, col_nb = slices[1]
    row_all = list(range(row_st, row_st + row_nb))
    col_all = list(range(col_st, col_st + col_nb))

    used: set[int] = set()

    def take(pool: list[int], idx: int) -> int:
        if 0 <= idx < len(pool) and pool[idx] not in used:
            used.add(pool[idx])
            return pool[idx]
        return -1

    n_slot = min(_slot_bits_for_dtype(elem_bits), total_log)
    f0_ordered: list[int] = []
    lane_bits: list[int] = []
    warp_bits: list[int] = []

    if is_fp8_wgmma_a and elem_bits == 8 and col_nb >= 4 and row_nb >= 3:
        # Hopper FP8 WGMMA-RS A-operand (m64nNk32): 4 contiguous tokens in V_slot[0,1], lane%4 on bits 2,3
        f0_ordered.append(take(col_all, 0))
        f0_ordered.append(take(col_all, 1))
        lane_bits = [
            take(col_all, 2), take(col_all, 3),
            take(row_all, 0), take(row_all, 1), take(row_all, 2),
        ]
        # row bit 3 in V_reg[0]
        r3 = take(row_all, 3)
        if r3 != -1:
            f0_ordered.append(r3)
        for w in range(n_warp):
            warp_bits.append(take(row_all, 4 + w))
    else:
        # Standard NVIDIA MMA Acc (fp32) & FP16/BF16 WGMMA-RS A-operand (m64nNk16)
        c0 = take(col_all, 0)
        if c0 != -1:
            f0_ordered.append(c0)
        lane_bits = [
            take(col_all, 1), take(col_all, 2),
            take(row_all, 0), take(row_all, 1), take(row_all, 2),
        ]
        # col bit 3 sits at F0[1] (identical for fp32 acc, fp16 A, and fp32->fp8 cast output!)
        c3 = take(col_all, 3)
        if c3 != -1:
            f0_ordered.append(c3)
        r3 = take(row_all, 3)
        if r3 != -1:
            f0_ordered.append(r3)
        for w in range(n_warp):
            warp_bits.append(take(row_all, 4 + w))

    # Append any remaining unassigned col then row bits into V_reg
    for b in col_all + row_all:
        if b not in used:
            used.add(b)
            f0_ordered.append(b)

    # Split F0 into (V_slot, V_reg)
    while len(f0_ordered) < n_slot:
        f0_ordered.append(-1)
    slot_bits = f0_ordered[:n_slot]
    reg_bits = f0_ordered[n_slot:]
    return _build_layout_from_bit_assignment(
        total_log, slot_bits, reg_bits, lane_bits, warp_bits, repeat=repeat
    )


def get_hardware_port_layout(
    node: Node,
    port: str,
    edge_shape: tuple[int, ...],
    edge_elem_bits: int,
    arch: ArchSpec,
    n_warp: int,
) -> Layout:
    """Return exact pure-geometric hardware layout for MMA/WGMMA/Store hard anchor ports."""
    if node.kind == "store":
        contig_ax = _contiguous_axis_from_node(node, edge_shape)
        return make_128b_coalesced_layout(edge_shape, edge_elem_bits, n_warp, contiguous_axis=contig_ax)

    if node.kind in ("wgmma", "mma"):
        if port == "acc":
            return _mma_rowcol_layout(node.shape, node.elem_bits, n_warp, is_fp8_wgmma_a=False)
        if port == "lhs":
            # LHS logical shape after edge view is (M, K)
            return _mma_rowcol_layout(
                edge_shape, edge_elem_bits, n_warp,
                is_fp8_wgmma_a=(edge_elem_bits == 8 and arch.mma_isa == "wgmma"),
            )
        if port == "rhs":
            # Canonical K-major B-operand layout: dim 0 (K) is contiguous in B[K, N]!
            # Pulling back through transpose_B=True gives dim 1 contiguous; without transpose gives dim 0 contiguous ->
            # cleanly exposes MLA's bwd_bwd fan-out conflict on shared KV/C!
            return make_128b_coalesced_layout(edge_shape, edge_elem_bits, n_warp, contiguous_axis=0)

    return make_128b_coalesced_layout(edge_shape, edge_elem_bits, n_warp)


def repack_cast_layout(lay: Layout, dst_elem_bits: int) -> Layout:
    """Repack F0 = V_slot + V_reg across a precision cast (e.g. fp32 -> fp16 / fp8) without moving data!"""
    n_slot, n_reg, n_lane, n_warp = lay.dims
    n_f0 = n_slot + n_reg
    new_slot = min(_slot_bits_for_dtype(dst_elem_bits), n_f0)
    new_reg = n_f0 - new_slot
    return Layout(M=lay.M, b=lay.b, dims=(new_slot, new_reg, n_lane, n_warp), repeat=lay.repeat)


def project_rows_layout(
    lay: Layout,
    in_shape: tuple[int, ...],
    kept_axes: tuple[int, ...],
    *,
    dst_elem_bits: int | None = None,
) -> Layout:
    """Project a Layout onto `kept_axes` (used by Reduce forward and Broadcast compatibility).

    Drops reduced-out zero `F0` (intra-thread register/slot) columns while preserving hardware
    `V_lane` and `V_warp` columns exactly, so e.g. `reduce(acc_s (64,64))` and `proj(acc_o (64,128))`
    produce bit-for-bit identical 1D `(64,)` layouts (`n_reg=1`, 2 fp32 regs/thread).
    """
    atom_shape, _ = factor_shape_pow2(in_shape)
    slices = _axis_bit_slices(atom_shape)
    ordered_kept = sorted(set(kept_axes))
    out_rows: list[int] = []
    out_b = 0
    out_bit = 0
    for ax in reversed(ordered_kept):
        st, nb = slices[ax]
        for k in range(nb):
            src_r = st + k
            out_rows.append(lay.M.rows[src_r] if src_r < lay.M.n_rows else 0)
            if (lay.b >> src_r) & 1:
                out_b |= 1 << out_bit
            out_bit += 1
    raw_M = F2Matrix(rows=tuple(out_rows), n_cols=lay.M.n_cols)

    # Compact intra-thread F0 columns: keep only non-zero F0 columns (reduced axes no longer consume regs!)
    n_slot, n_reg, n_lane, n_warp = lay.dims
    n_f0 = n_slot + n_reg
    kept_f0_cols = [raw_M.col(c) for c in range(n_f0) if raw_M.col(c) != 0]
    lane_cols = [raw_M.col(c) for c in range(n_f0, n_f0 + n_lane)]
    warp_cols = [raw_M.col(c) for c in range(n_f0 + n_lane, n_f0 + n_lane + n_warp)]

    new_slot = min(_slot_bits_for_dtype(dst_elem_bits), len(kept_f0_cols)) if dst_elem_bits is not None else min(n_slot, len(kept_f0_cols))
    new_reg = len(kept_f0_cols) - new_slot
    compacted_M = from_cols_f2(kept_f0_cols + lane_cols + warp_cols, len(out_rows))

    out_shape = tuple(in_shape[ax] for ax in ordered_kept)
    _, out_rep = factor_shape_pow2(out_shape)
    return Layout(
        M=compacted_M,
        b=out_b,
        dims=(new_slot, new_reg, n_lane, n_warp),
        repeat=out_rep,
    )


def _layouts_agree_with_broadcast(
    full_lay: Layout,
    full_shape: tuple[int, ...],
    bcast_src_lay: Layout,
    kept_axes: tuple[int, ...],
) -> bool:
    """Check whether a broadcast operand agrees with a full-rank operand on all kept_axes."""
    if not kept_axes:
        return True
    proj = project_rows_layout(full_lay, full_shape, kept_axes)
    # Match exact thread ownership (V_lane + V_warp) & intra-thread register bit set (F0)
    if proj.b != bcast_src_lay.b or proj.dims[2:] != bcast_src_lay.dims[2:]:
        return False
    p_f0 = proj.dims[0] + proj.dims[1]
    b_f0 = bcast_src_lay.dims[0] + bcast_src_lay.dims[1]
    # Check V_lane and V_warp columns bit-for-bit
    n_lw = proj.dims[2] + proj.dims[3]
    for k in range(n_lw):
        if proj.M.col(p_f0 + k) != bcast_src_lay.M.col(b_f0 + k):
            return False
    # Check intra-thread F0 columns span the exact same logical bits (register order within a thread is free)
    p_set = {proj.M.col(c) for c in range(p_f0) if proj.M.col(c) != 0}
    b_set = {bcast_src_lay.M.col(c) for c in range(b_f0) if bcast_src_lay.M.col(c) != 0}
    return p_set == b_set


def _edge_logical_out_shape(edge: Edge) -> tuple[int, ...]:
    if edge.view_perm is not None and len(edge.view_perm) == len(edge.shape):
        return tuple(edge.shape[ax] for ax in edge.view_perm)
    return edge.shape


def _contiguous_axis_from_node(node: Node, shape: tuple[int, ...] | None = None) -> int:
    """Determine physically contiguous HBM axis from `elem_strides` or `HbmBoundary.bit_strides`."""
    sh = shape if shape is not None else node.shape
    ndim = len(sh)
    if ndim <= 1:
        return 0
    es = node.attrs.get("elem_strides")
    if isinstance(es, tuple) and len(es) == ndim:
        pos = [(st, ax) for ax, st in enumerate(es) if st > 0]
        if pos:
            return min(pos)[1]
    if node.hbm_boundary is not None and node.hbm_boundary.bit_strides:
        # Map bit_strides back to axes (innermost axis occupies lowest bit indices)
        bs = node.hbm_boundary.bit_strides
        cur = 0
        best_ax = ndim - 1
        best_stride = 1 << 60
        for ax in range(ndim - 1, -1, -1):
            d = sh[ax]
            nb = (d - 1).bit_length() if d > 1 else 0
            if nb > 0 and cur < len(bs):
                ax_min = min((s for s in bs[cur:cur + nb] if s > 0), default=1 << 60)
                if ax_min < best_stride:
                    best_stride = ax_min
                    best_ax = ax
            cur += nb
        return best_ax
    return ndim - 1


def _port_scopes(arch: ArchSpec, kind: str, port: str) -> frozenset[str]:
    key = (kind, port)
    if key in arch.port_allowed_scopes:
        return arch.port_allowed_scopes[key]
    fallback = (kind, "in" if port not in ("out",) else "out")
    return arch.port_allowed_scopes.get(fallback, frozenset({"reg"}))


# ---------------------------------------------------------------------------
# 3. Main Module 2 Algorithm: `infer_conflicts(graph, arch)`
# ---------------------------------------------------------------------------

def infer_conflicts(
    graph: Graph,
    arch: ArchSpec = H100_SPEC,
) -> tuple[list[Conflict], dict[int, Layout], dict[int, Layout]]:
    """Set-propagation dual-table layout inference + 2D orthogonal conflict detection, O(|V|+|E|)."""
    n_warp = _cta_warp_bits(graph, arch)
    fwd: dict[int, Layout] = {}
    bwd: dict[int, Layout] = {}
    # Broadcast outputs carry (src_layout, kept_axes) so multi-input elem merges broadcast cleanly!
    bcast_fwd_info: dict[int, tuple[Layout, tuple[int, ...]]] = {}
    join_stops: dict[int, list[tuple[int, Layout]]] = {}
    fork_stops: dict[int, list[tuple[int, Layout]]] = {}

    topo = graph.topo_order()

    # Zero-dimensional scalar nodes (scalar loads/reduces/phis/elementwise) carry no distributed
    # layout; exclude edges touching them from geometric/scope layout inference so they do not
    # create spurious conflicts or require rank-0 layouts.
    def _in_edges(nid: int) -> list[Edge]:
        return [
            e for e in graph.in_edges(nid)
            if len(graph.nodes[e.src_op].shape) > 0 and len(graph.nodes[e.dst_op].shape) > 0
        ]

    def _out_edges(nid: int) -> list[Edge]:
        return [
            e for e in graph.out_edges(nid)
            if len(graph.nodes[e.src_op].shape) > 0 and len(graph.nodes[e.dst_op].shape) > 0
        ]

    def _merge_fwd_inputs(node: Node) -> tuple[Layout | None, list[tuple[int, Layout]]]:
        """Merge incoming fwd layouts at elem/cast/phi (respecting broadcast kept_axes)."""
        full_mapped: list[tuple[int, Layout]] = []
        bcast_mapped: list[tuple[int, Layout, tuple[int, ...]]] = []
        for e in _in_edges(node.id):
            if e.id in bcast_fwd_info:
                src_l, kept = bcast_fwd_info[e.id]
                bcast_mapped.append((e.id, src_l, kept))
            elif e.id in fwd:
                lay = apply_view_forward(fwd[e.id], e.view_matrix)
                if node.kind == "cast":
                    lay = repack_cast_layout(lay, node.elem_bits)
                full_mapped.append((e.id, lay))

        if not full_mapped:
            return None, []
        uniq = {lay for _, lay in full_mapped}
        if len(uniq) >= 2:
            return None, full_mapped
        cand = next(iter(uniq))
        # Verify every broadcast operand agrees with `cand` on its `kept_axes`!
        for eid, b_lay, kept in bcast_mapped:
            if not _layouts_agree_with_broadcast(cand, node.shape, b_lay, kept):
                return None, full_mapped + [(eid, b_lay)]
        return cand, full_mapped

    # --- Pass 1 (Forward): seed Load / MMA acc / Reduce proj; propagate iff |S_fwd| == 1 ---
    def _forward_sweep(only_in_loop: bool = False) -> None:
        for node in topo:
            if only_in_loop and node.loop_id is None:
                continue
            if node.kind == "load":
                if not only_in_loop and len(node.shape) > 0:
                    contig = _contiguous_axis_from_node(node)
                    seed = make_128b_coalesced_layout(
                        node.shape, node.elem_bits, n_warp, contiguous_axis=contig
                    )
                    for e in _out_edges(node.id):
                        fwd[e.id] = seed
            elif node.kind in ("wgmma", "mma"):
                if not only_in_loop:
                    seed = get_hardware_port_layout(node, "acc", node.shape, node.elem_bits, arch, n_warp)
                    for e in _out_edges(node.id):
                        fwd[e.id] = seed
            elif node.kind == "reduce":
                in_es = _in_edges(node.id)
                if in_es and in_es[0].id in fwd:
                    in_e = in_es[0]
                    in_lay = apply_view_forward(fwd[in_e.id], in_e.view_matrix)
                    in_shape = _edge_logical_out_shape(in_e)
                    proj = project_rows_layout(
                        in_lay, in_shape, node.free_axes, dst_elem_bits=node.elem_bits
                    )
                    for e in _out_edges(node.id):
                        fwd[e.id] = proj
            elif node.kind == "broadcast":
                in_es = _in_edges(node.id)
                if in_es and in_es[0].id in fwd:
                    in_e = in_es[0]
                    src_l = apply_view_forward(fwd[in_e.id], in_e.view_matrix)
                    for e in _out_edges(node.id):
                        bcast_fwd_info[e.id] = (src_l, node.free_axes)
            elif node.kind in ("elem", "cast", "phi"):
                merged, mapped = _merge_fwd_inputs(node)
                if merged is not None:
                    for e in _out_edges(node.id):
                        fwd[e.id] = merged
                elif len(mapped) >= 2:
                    join_stops[node.id] = mapped

    _forward_sweep(only_in_loop=False)
    # Pass 1 loop-body tail sweep: now that loop-carried back-edges are seeded, propagate const-init
    # phi layouts through the loop body AND catch init-vs-back phi join_stops in O(|V_loop|+|E_loop|).
    if any(e.is_loop_carried and e.id in fwd for e in graph.edges.values()):
        _forward_sweep(only_in_loop=True)

    # --- Pass 2 (Backward): seed MMA/WGMMA/Store hard anchors; propagate iff |S_bwd| == 1 ---
    def _backward_sweep(only_in_loop: bool = False) -> None:
        for node in reversed(topo):
            if only_in_loop and (node.loop_id is None or node.kind in ("wgmma", "mma", "store")):
                continue
            if node.kind in ("wgmma", "mma", "store"):
                for e in _in_edges(node.id):
                    eff_shape = _edge_logical_out_shape(e)
                    req = get_hardware_port_layout(node, e.dst_port, eff_shape, e.elem_bits, arch, n_warp)
                    bwd[e.id] = req
                continue

            # Rank-changing ops (reduce / broadcast) do not pull higher-rank bwd upstream into lower-rank chains;
            # broadcast-vs-bwd compatibility is already checked directly on broadcast's outgoing edge in Pass 3.
            if node.kind in ("reduce", "broadcast"):
                continue

            mapped: list[tuple[int, Layout]] = []
            for e in _out_edges(node.id):
                if e.id not in bwd:
                    continue
                pulled = apply_view_backward(bwd[e.id], e.view_matrix)
                if node.kind == "cast":
                    in_es = _in_edges(node.id)
                    if in_es:
                        pulled = repack_cast_layout(pulled, in_es[0].elem_bits)
                mapped.append((e.id, pulled))

            uniq = {lay for _, lay in mapped}
            if len(uniq) >= 2:
                fork_stops[node.id] = mapped
            elif len(uniq) == 1 and node.kind in ("elem", "cast", "phi"):
                lay = next(iter(uniq))
                for e in _in_edges(node.id):
                    if only_in_loop:
                        bwd.setdefault(e.id, lay)
                    else:
                        bwd[e.id] = lay

    _backward_sweep(only_in_loop=False)
    # Pass 2 symmetric tail check: feed bwd[back_edge] back into loop body to catch loop-carried forks
    if any(e.is_loop_carried and e.id in bwd for e in graph.edges.values()):
        _backward_sweep(only_in_loop=True)

    # --- Pass 3 (Orthogonal 2D extraction & chain dedup: Geometry M mismatch OR Scope empty-intersection) ---
    conflicts: list[Conflict] = []
    next_cid = 0
    claimed_edges: set[int] = set()

    # 3.1 bwd_bwd (Fork conflicts): geometry fork_stops OR multi-consumer scope total intersection == empty
    fork_candidates: set[int] = set(fork_stops.keys())
    for nid, node in graph.nodes.items():
        oe = _out_edges(nid)
        if len(oe) >= 2:
            total_sc = _port_scopes(arch, node.kind, "out")
            for e in oe:
                total_sc = total_sc & _port_scopes(arch, graph.nodes[e.dst_op].kind, e.dst_port)
            if not total_sc:
                fork_candidates.add(nid)

    for nid in sorted(fork_candidates):
        node = graph.nodes[nid]
        oe = _out_edges(nid)
        src_sc = _port_scopes(arch, node.kind, "out")
        total_sc = src_sc
        cons_entries: list[tuple[int, Layout | None, frozenset[str]]] = []
        for e in oe:
            dsc = _port_scopes(arch, graph.nodes[e.dst_op].kind, e.dst_port)
            total_sc = total_sc & dsc
            pulled = apply_view_backward(bwd[e.id], e.view_matrix) if e.id in bwd else None
            cons_entries.append((e.id, pulled, dsc))
            claimed_edges.add(e.id)
        l_fwd = fwd.get(oe[0].id) if oe else None
        has_geom = (nid in fork_stops) or (
            l_fwd is not None and any(p is not None and p != l_fwd for _, p, _ in cons_entries)
        )
        conflicts.append(
            Conflict(
                id=next_cid,
                kind="bwd_bwd",
                has_geom_conflict=has_geom,
                has_scope_conflict=(len(total_sc) == 0),
                node_id=nid,
                L_fwd=l_fwd,
                up_allowed_scopes=src_sc,
                consumer_edges=tuple(cons_entries),
            )
        )
        next_cid += 1

    # 3.2 fwd_fwd (Join conflicts): join_stops NOT covered by unique bwd OR multi-producer scope total intersection == empty
    #     Only apply join scope checks to true join ops (`elem`, `phi`), NOT multi-port ops (`wgmma`, `mma`)!
    join_candidates: set[int] = set()
    for nid in join_stops:
        oe = _out_edges(nid)
        has_unique_bwd = bool(oe) and any(e.id in bwd for e in oe) and (nid not in fork_stops)
        if not has_unique_bwd:
            join_candidates.add(nid)
    for nid, node in graph.nodes.items():
        if node.kind not in ("elem", "phi"):
            continue
        ie = _in_edges(nid)
        if len(ie) >= 2:
            total_sc = _port_scopes(arch, node.kind, "in")
            for e in ie:
                total_sc = total_sc & _port_scopes(arch, graph.nodes[e.src_op].kind, "out")
            if not total_sc:
                join_candidates.add(nid)

    for nid in sorted(join_candidates):
        node = graph.nodes[nid]
        ie = _in_edges(nid)
        dst_sc = _port_scopes(arch, node.kind, "in")
        total_sc = dst_sc
        prod_entries: list[tuple[int, Layout | None, frozenset[str]]] = []
        for e in ie:
            ssc = _port_scopes(arch, graph.nodes[e.src_op].kind, "out")
            total_sc = total_sc & ssc
            pushed = apply_view_forward(fwd[e.id], e.view_matrix) if e.id in fwd else None
            prod_entries.append((e.id, pushed, ssc))
            claimed_edges.add(e.id)
        conflicts.append(
            Conflict(
                id=next_cid,
                kind="fwd_fwd",
                has_geom_conflict=(nid in join_stops),
                has_scope_conflict=(len(total_sc) == 0),
                node_id=nid,
                up_allowed_scopes=dst_sc,
                producer_edges=tuple(prod_entries),
            )
        )
        next_cid += 1

    # 3.3 fwd_bwd (Single-edge / pass-through chain conflicts): Geometry M mismatch OR single-edge scope empty-intersection
    raw_fwd_bwd: dict[int, tuple[bool, bool, Layout | None, Layout | None, frozenset[str], frozenset[str]]] = {}
    for eid, e in sorted(graph.edges.items()):
        if eid in claimed_edges:
            continue
        src_n, dst_n = graph.nodes[e.src_op], graph.nodes[e.dst_op]
        src_sc = _port_scopes(arch, src_n.kind, "out")
        dst_sc = _port_scopes(arch, dst_n.kind, e.dst_port)
        scope_bad = len(src_sc & dst_sc) == 0

        geom_bad = False
        l_s = apply_view_forward(fwd[eid], e.view_matrix) if eid in fwd else None
        l_d = bwd.get(eid)
        if l_s is not None and l_d is not None:
            geom_bad = (l_s != l_d)
        elif eid in bcast_fwd_info and l_d is not None:
            # Broadcast edge vs downstream bwd: conflict iff kept_axes disagree!
            b_src_l, kept = bcast_fwd_info[eid]
            geom_bad = not _layouts_agree_with_broadcast(l_d, dst_n.shape, b_src_l, kept)
            l_s = b_src_l

        if geom_bad or scope_bad:
            raw_fwd_bwd[eid] = (geom_bad, scope_bad, l_s, l_d, src_sc, dst_sc)

    # Wave-front chain deduplication: group raw_fwd_bwd geometry edges connected through non-stop pass-through
    # nodes (v not in join_stops and v not in fork_stops) into a single canonical conflict!
    pass_through_kinds = {"elem", "cast", "phi"}
    geom_edges = {eid for eid, info in raw_fwd_bwd.items() if info[0]}
    visited_e: set[int] = set()

    # 3.3a Emit pure scope-only conflicts directly (never collapsed away by geometry chains)
    for eid in sorted(raw_fwd_bwd.keys()):
        geom_b, scope_b, l_s, l_d, src_sc, dst_sc = raw_fwd_bwd[eid]
        if scope_b and not geom_b:
            visited_e.add(eid)
            conflicts.append(
                Conflict(
                    id=next_cid, kind="fwd_bwd",
                    has_geom_conflict=False, has_scope_conflict=True,
                    edge_id=eid, L_src=l_s, L_dst=l_d,
                    src_scopes=src_sc, dst_scopes=dst_sc, chain_edges=(eid,),
                )
            )
            next_cid += 1

    # 3.3b Connected-component wave-front dedup for geometry conflicts
    def _is_transparent(nid: int) -> bool:
        return (
            graph.nodes[nid].kind in pass_through_kinds
            and nid not in join_stops
            and nid not in fork_stops
        )

    for eid in sorted(geom_edges):
        if eid in visited_e:
            continue
        comp: list[int] = []
        queue = [eid]
        visited_e.add(eid)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            ce = graph.edges[cur]
            for adj_nid in (ce.src_op, ce.dst_op):
                if not _is_transparent(adj_nid):
                    continue
                for nb in _in_edges(adj_nid) + _out_edges(adj_nid):
                    if nb.id in geom_edges and nb.id not in visited_e:
                        visited_e.add(nb.id)
                        queue.append(nb.id)

        comp_set = set(comp)
        comp_sorted = tuple(sorted(comp))
        # Sink edges in this component: edges whose dst_op has no outgoing edge inside the component
        sinks = [
            e_i for e_i in comp_sorted
            if not any(oe.id in comp_set for oe in _out_edges(graph.edges[e_i].dst_op))
        ]
        sources = [
            e_i for e_i in comp_sorted
            if not any(ie.id in comp_set for ie in _in_edges(graph.edges[e_i].src_op))
        ]
        if len(sinks) == 1:
            reps = [sinks[0]]
        elif len(sources) == 1:
            reps = [sources[0]]
        else:
            reps = sinks if sinks else [comp_sorted[-1]]

        any_scope = any(raw_fwd_bwd[ce][1] for ce in comp_sorted)
        for rep_eid in reps:
            r_geom, r_scope, r_ls, r_ld, r_ssc, r_dsc = raw_fwd_bwd[rep_eid]
            conflicts.append(
                Conflict(
                    id=next_cid,
                    kind="fwd_bwd",
                    has_geom_conflict=r_geom,
                    has_scope_conflict=(r_scope or (len(reps) == 1 and any_scope)),
                    edge_id=rep_eid,
                    L_src=r_ls,
                    L_dst=r_ld,
                    src_scopes=r_ssc,
                    dst_scopes=r_dsc,
                    chain_edges=comp_sorted,
                )
            )
            next_cid += 1

    return conflicts, fwd, bwd
