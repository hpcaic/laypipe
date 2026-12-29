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
    A100_SPEC,
    ArchSpec,
    Edge,
    F2Matrix,
    Graph,
    H100_SPEC,
    Layout,
    NVIDIA_WGMMA_M64N8,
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
    """Consistent CTA warp/wavefront bit width (default 4 warps = 1 Hopper WG)."""
    nw = int(graph.attrs.get("num_warps", 4 if arch.mma_isa == "wgmma" else 4))
    return max(1, (max(1, nw) - 1).bit_length())


# ---------------------------------------------------------------------------
# 2b. Cross-Architecture 2D Warp/Wavefront Grid Partition & Fan-Out Model
# ---------------------------------------------------------------------------

_POLICY_NAME_TO_ID = {"square": 0, "full_row": 1, "fullrow": 1, "full_col": 2, "fullcol": 2}
_POLICY_ID_TO_NAME = {0: "Square", 1: "FullRow", 2: "FullCol"}


def compute_warp_partition(
    m_dim: int,
    n_dim: int,
    num_warps: int,
    arch: ArchSpec = A100_SPEC,
    *,
    policy: int | str = 0,
) -> tuple[int, int] | None:
    """Compute exact 2D `(m_warp, n_warp)` CTA warp/wavefront partition for any `ArchSpec`.

    - On 1D warpgroup architectures (`supports_2d_warp_grid=False`, e.g. Hopper WGMMA): returns `(num_warps, 1)`.
    - On 2D warp/wave architectures (Ampere `mma.sync` 16x8, AMD CDNA `mfma` 16x16): matches
      Square (`0`), FullRow (`1`), and FullCol (`2`) partition rules using `arch.mma_atom.(m_atom, n_atom)`.
    """
    if num_warps <= 0:
        return None
    k_m = max(1, int(arch.mma_atom.m_atom))
    k_n = max(1, int(arch.mma_atom.n_atom))
    if not arch.supports_2d_warp_grid:
        return (num_warps, 1) if (m_dim % (num_warps * k_m) == 0 and n_dim % k_n == 0) else None
    if m_dim % k_m != 0 or n_dim % k_n != 0:
        return None
    pol_id = _POLICY_NAME_TO_ID.get(policy.lower(), 0) if isinstance(policy, str) else int(policy)

    def _valid(mw: int, nw: int) -> bool:
        return mw * nw == num_warps and m_dim % (mw * k_m) == 0 and n_dim % (nw * k_n) == 0

    if pol_id == 1:  # FullRow
        for mw in range(num_warps, 0, -1):
            if num_warps % mw == 0 and _valid(mw, num_warps // mw):
                return mw, num_warps // mw
        return None
    if pol_id == 2:  # FullCol
        for nw in range(num_warps, 0, -1):
            if num_warps % nw == 0 and _valid(num_warps // nw, nw):
                return num_warps // nw, nw
        return None
    # Square (pol_id == 0)
    ideal = float(m_dim) / float(n_dim) if n_dim > 0 else 1.0
    best: tuple[int, int] | None = None
    best_bal = float("inf")
    for mw in range(1, num_warps + 1):
        if num_warps % mw != 0:
            continue
        nw = num_warps // mw
        if not _valid(mw, nw):
            continue
        m_pw = float(m_dim) / float(mw * k_m)
        n_pw = float(n_dim) / float(nw * k_n)
        bal = abs(m_pw / n_pw - ideal)
        if bal < best_bal:
            best_bal = bal
            best = (mw, nw)
    return best


def enumerate_warp_grid_policies(
    m_dim: int,
    n_dim: int,
    num_warps: int,
    arch: ArchSpec = A100_SPEC,
) -> list[tuple[int, str, int, int]]:
    """Return distinct valid `(policy_id, policy_name, m_warp, n_warp)` choices for a GEMM tile."""
    if not arch.supports_2d_warp_grid:
        part = compute_warp_partition(m_dim, n_dim, num_warps, arch, policy=1)
        return [(1, "FullRow", part[0], part[1])] if part is not None else []
    out: list[tuple[int, str, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pid in (0, 1, 2):
        part = compute_warp_partition(m_dim, n_dim, num_warps, arch, policy=pid)
        if part is not None and part not in seen:
            seen.add(part)
            out.append((pid, _POLICY_ID_TO_NAME[pid], part[0], part[1]))
    return out


def warp_grid_smem_fanout(m_warp: int, n_warp: int, port: str) -> int:
    """Exact cross-warp SMEM/LDS read fan-out multiplier (`lhs` replicated `n_warp`x, `rhs` replicated `m_warp`x)."""
    if port == "lhs":
        return max(1, int(n_warp))
    if port == "rhs":
        return max(1, int(m_warp))
    return 1


def _analyze_warp_policy_topology(
    graph: Graph,
    contracts: dict[int, Any],
    rewrites: tuple[dict[str, Any], ...],
    repacks: tuple[dict[str, Any], ...],
) -> tuple[list[Node], set[int], set[int], dict[int, set[int]]]:
    """Single-source-of-truth topology analysis for 2D warp-grid selection & conflict enumeration.

    Returns `(gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers)`.
    """
    pk_ops = {int(rw["op_id"]) for rw in rewrites if rw.get("kind") == "paired_contraction_k" and "op_id" in rw}
    repack_loads = {int(rp["load_node"]) for rp in repacks if rp.get("load_node") is not None}

    def _has_row_reduce_consumer(gemm_id: int) -> bool:
        stack = [gemm_id]
        seen: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for oe in graph.out_edges(u):
                dn = graph.nodes[oe.dst_op]
                if dn.kind == "reduce" and dn.attrs.get("dim", dn.attrs.get("axis", 1)) == 1:
                    return True
                if dn.kind in ("elem", "cast") or (dn.kind in ("mma", "wgmma") and oe.dst_port == "acc"):
                    stack.append(dn.id)
        return False

    def _downstream_reg_mma_lhs_targets(gemm_id: int) -> set[int]:
        targets: set[int] = set()
        stack = [gemm_id]
        seen: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for oe in graph.out_edges(u):
                c = contracts.get(oe.id)
                if c is not None and c.scope != "reg":
                    continue
                dn = graph.nodes[oe.dst_op]
                if dn.kind in ("mma", "wgmma") and oe.dst_port == "lhs":
                    targets.add(dn.id)
                elif dn.kind in ("elem", "cast") or (dn.kind in ("mma", "wgmma") and oe.dst_port == "acc"):
                    stack.append(dn.id)
        return targets

    def _has_reg_rhs_dequant(gemm_id: int) -> bool:
        rhs_es = [e for e in graph.in_edges(gemm_id) if e.dst_port == "rhs"]
        if not rhs_es:
            return False
        re = rhs_es[0]
        c = contracts.get(re.id)
        if c is not None and c.scope != "reg":
            return False
        src = graph.nodes[re.src_op]
        if src.kind not in ("elem", "cast"):
            return False
        stack = [src.id]
        seen: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for ie in graph.in_edges(u):
                sn = graph.nodes[ie.src_op]
                if sn.kind == "load" and (sn.id in repack_loads or sn.elem_bits < re.elem_bits):
                    return True
                if sn.kind in ("elem", "cast"):
                    stack.append(sn.id)
        return False

    def _downstream_row_reduce_coupled_gemms(gemm_id: int) -> set[int]:
        """Find downstream GEMMs coupled to `gemm_id` via row-wise `reduce(dim=1)` (e.g. online softmax `alpha -> acc_o`)."""
        targets: set[int] = set()
        stack: list[tuple[int, bool]] = [(gemm_id, False)]
        seen: set[tuple[int, bool]] = set()
        while stack:
            u, passed_red = stack.pop()
            if (u, passed_red) in seen:
                continue
            seen.add((u, passed_red))
            for oe in graph.out_edges(u):
                dn = graph.nodes[oe.dst_op]
                if dn.kind == "reduce" and dn.attrs.get("dim", dn.attrs.get("axis", 1)) == 1:
                    stack.append((dn.id, True))
                elif passed_red and dn.kind in ("mma", "wgmma") and oe.dst_port in ("acc", "lhs"):
                    targets.add(dn.id)
                elif dn.kind in ("elem", "cast", "broadcast", "phi"):
                    stack.append((dn.id, passed_red))
                elif (not passed_red) and dn.kind in ("mma", "wgmma") and oe.dst_port == "acc":
                    stack.append((dn.id, False))
        return targets

    gemm_nodes = [n for n in graph.nodes.values() if n.kind in ("mma", "wgmma") and len(n.shape) == 2]
    chained_fullrow_ops: set[int] = set()
    row_reduce_couplings: list[set[int]] = []
    for gn in gemm_nodes:
        tgts = _downstream_reg_mma_lhs_targets(gn.id)
        if tgts:
            chained_fullrow_ops.add(gn.id)
            chained_fullrow_ops.update(tgts)
        rtgts = _downstream_row_reduce_coupled_gemms(gn.id)
        if rtgts:
            chained_fullrow_ops.add(gn.id)
            chained_fullrow_ops.update(rtgts)
            row_reduce_couplings.append({gn.id} | rtgts)

    fullrow_triggers = {
        gn.id for gn in gemm_nodes
        if gn.id in pk_ops or gn.id in chained_fullrow_ops or _has_row_reduce_consumer(gn.id)
    }
    fullcol_triggers = {
        gn.id for gn in gemm_nodes if _has_reg_rhs_dequant(gn.id)
    }

    gemm_consumers: dict[int, set[int]] = {}
    for idx_rc, rc_set in enumerate(row_reduce_couplings):
        gemm_consumers[-(idx_rc + 1)] = set(rc_set)
    for gn in gemm_nodes:
        stack = [gn.id]
        seen: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for oe in graph.out_edges(u):
                dn = graph.nodes[oe.dst_op]
                if dn.kind in ("elem", "cast") or (dn.kind in ("mma", "wgmma") and oe.dst_port == "acc"):
                    gemm_consumers.setdefault(dn.id, set()).add(gn.id)
                    if dn.kind in ("mma", "wgmma") and oe.dst_port == "acc":
                        gemm_consumers[dn.id].add(dn.id)
                    stack.append(dn.id)

    return gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers


def _resolve_warp_policies_from_raw(
    gemm_nodes: list[Node],
    raw_pol: dict[int, int],
    num_warps: int,
    arch: ArchSpec,
) -> dict[int, tuple[int, int, int]]:
    policies: dict[int, tuple[int, int, int]] = {}
    for gn in gemm_nodes:
        pid = raw_pol[gn.id]
        part = compute_warp_partition(int(gn.shape[0]), int(gn.shape[1]), num_warps, arch, policy=pid)
        if part is None and pid != 0:
            pid = 0
            part = compute_warp_partition(int(gn.shape[0]), int(gn.shape[1]), num_warps, arch, policy=0)
        if part is not None:
            policies[gn.id] = (pid, part[0], part[1])
    return policies


def _compute_primary_warp_policies(
    gemm_nodes: list[Node],
    fullrow_triggers: set[int],
    fullcol_triggers: set[int],
    gemm_consumers: dict[int, set[int]],
    num_warps: int,
    arch: ArchSpec,
) -> dict[int, tuple[int, int, int]]:
    raw_pol: dict[int, int] = {}
    for gn in gemm_nodes:
        if gn.id in fullrow_triggers:
            raw_pol[gn.id] = 1  # FullRow
        elif gn.id in fullcol_triggers:
            raw_pol[gn.id] = 2  # FullCol
        else:
            raw_pol[gn.id] = int(gn.attrs.get("policy", 0))

    # Propagate FullCol / FullRow across sibling GEMMs whose outputs fuse in a shared downstream `elem`
    # (e.g. partial-prepack SwiGLU `silu(Cg_f) * Cu_f`) so accumulator warp layouts remain identical!
    for gset in gemm_consumers.values():
        if len(gset) < 2:
            continue
        if any(raw_pol.get(gid) == 2 for gid in gset):
            for gid in gset:
                if raw_pol.get(gid, 0) == 0:
                    raw_pol[gid] = 2
        elif any(raw_pol.get(gid) == 1 for gid in gset):
            for gid in gset:
                if raw_pol.get(gid, 0) == 0:
                    raw_pol[gid] = 1

    return _resolve_warp_policies_from_raw(gemm_nodes, raw_pol, num_warps, arch)


def select_graph_warp_policies(
    graph: Graph,
    contracts: dict[int, Any],
    arch: ArchSpec,
    *,
    rewrites: tuple[dict[str, Any], ...] = (),
    repacks: tuple[dict[str, Any], ...] = (),
) -> dict[int, tuple[int, int, int]]:
    """Analytically select 2D `(policy_id, m_warp, n_warp)` per GEMM node on `supports_2d_warp_grid` arches.

    Returns `{}` when `not arch.supports_2d_warp_grid` (leaving H100 WGMMA 100% invariant).
    Rules (purely from graph topology & fan-out):
      1. `paired_contraction_k` or row-wise `reduce(dim=1)` consumer -> `FullRow (1)` (`n_warp == 1`, zero cross-warp reduce).
      2. Register-side `mma.rhs` dequant (`elem`/`cast` or `PrepackHBM` feeding `mma.rhs` in reg) -> `FullCol (2)` (`m_warp == 1`, 1x weight dequant).
      3. Sibling GEMMs sharing a downstream `elem` fusion (e.g. partial-prepack SwiGLU) inherit matching `FullCol`/`FullRow`.
      4. Otherwise preserve explicit node `policy` attr (`Square (0)` by default).
    """
    if not arch.supports_2d_warp_grid:
        return {}
    num_warps = int(graph.attrs.get("num_warps", 4))
    gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers = _analyze_warp_policy_topology(
        graph, contracts, rewrites, repacks
    )
    return _compute_primary_warp_policies(
        gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers, num_warps, arch
    )


def enumerate_graph_warp_policy_candidates(
    graph: Graph,
    contracts: dict[int, Any],
    arch: ArchSpec,
    *,
    rewrites: tuple[dict[str, Any], ...] = (),
    repacks: tuple[dict[str, Any], ...] = (),
) -> list[dict[int, tuple[int, int, int]]]:
    """Conflict-aware multi-policy enumeration for 2D warp/wavefront grids (Blind Spot 2).

    - On 1D warpgroup arches (`not arch.supports_2d_warp_grid`, e.g. H100): returns `[{}]` (100% invariant).
    - On 2D warp-grid arches (A100 / CDNA) when NO GEMM faces competing warp-grid constraints: returns
      ONLY `[select_graph_warp_policies(...)]` (100% bit-for-bit identical to existing A100 behavior!).
    - When a GEMM simultaneously triggers BOTH `FullRow` (row-reduce / chained MMA / Paired-K) AND
      `FullCol` (register-side RHS dequant, e.g. Quantized Attention `Q @ dequant(K) -> softmax` or
      Quantized GEMM -> Row-RMSNorm), emits all distinct valid competing `(FullRow, FullCol, Square)`
      policy maps into the Pareto frontier so the tuner can select the empirically optimal warp grid!
    """
    if not arch.supports_2d_warp_grid:
        return [{}]

    num_warps = int(graph.attrs.get("num_warps", 4))
    gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers = _analyze_warp_policy_topology(
        graph, contracts, rewrites, repacks
    )
    primary = _compute_primary_warp_policies(
        gemm_nodes, fullrow_triggers, fullcol_triggers, gemm_consumers, num_warps, arch
    )
    conflicted_gemms = [
        gn for gn in gemm_nodes
        if gn.id in fullrow_triggers and gn.id in fullcol_triggers
    ]
    if not conflicted_gemms:
        return [primary]

    def _sibling_group(gid: int) -> set[int]:
        grp = {gid}
        for gset in gemm_consumers.values():
            if gid in gset:
                grp.update(gset)
        return grp

    out: list[dict[int, tuple[int, int, int]]] = [primary]
    seen_sigs: set[tuple] = {tuple(sorted(primary.items()))}
    # TileLang row-wise `T.reduce_max/sum(..., dim=1)` on A100 requires `n_warp == 1` (`FullRow`),
    # so skip cross-warp `n_warp > 1` (`FullCol` / `Square`) on TileLang GEMMs feeding a row-reduce!
    has_tl_row_reduce = (graph.frontend == "tilelang") and any(
        n.kind == "reduce" and n.attrs.get("dim", n.attrs.get("axis", 1)) == 1
        for n in graph.nodes.values()
    )
    alt_pids = (1,) if has_tl_row_reduce else (2, 0, 1)
    for alt_pid in alt_pids:  # FullCol, Square, FullRow
        cand = dict(primary)
        valid = True
        for cg in conflicted_gemms:
            for gid in _sibling_group(cg.id):
                gn = graph.nodes[gid]
                part = compute_warp_partition(int(gn.shape[0]), int(gn.shape[1]), num_warps, arch, policy=alt_pid)
                if part is None:
                    valid = False
                    break
                cand[gid] = (alt_pid, part[0], part[1])
            if not valid:
                break
        if valid:
            sig = tuple(sorted(cand.items()))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                out.append(cand)
    return out


def make_128b_coalesced_layout(
    shape: tuple[int, ...],
    elem_bits: int,
    n_warp: int = 2,
    *,
    contiguous_axis: int | None = None,
    n_lane: int = 5,
) -> Layout:
    """Soft seed for Load / hard anchor for Store: 128-bit coalesced full-bandwidth geometric layout."""
    atom_shape, repeat = factor_shape_pow2(shape)
    slices = _axis_bit_slices(atom_shape)
    total_log = sum(nb for _, nb in slices)
    n_lane = max(1, int(n_lane))
    n_slot_target = min(_slot_bits_for_dtype(elem_bits), total_log)

    # Order logical bits starting from physically contiguous axis (default innermost dim = ndim - 1)
    ndim = len(atom_shape)
    if ndim == 0:
        return _build_layout_from_bit_assignment(
            0, [], [], [-1] * n_lane, [-1] * n_warp, repeat=()
        )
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

    # 2. Reserve low V_reg for rest of 128-bit vector word without starving V_lane or V_warp
    low_reg_count = max(0, vec_bits - len(slot_bits))
    low_reg_bits: list[int] = []
    for _ in range(low_reg_count):
        if len(avail) > n_lane + n_warp:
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
    arch: ArchSpec | None = None,
    port: str = "lhs",
    warp_split: tuple[int, int] | None = None,
) -> Layout:
    """Data-driven hardware MMA 2D fragment thread layout across NVIDIA WGMMA, Ampere `mma.sync`, and AMD `mfma`.

    Driven by `arch.mma_atom` (`NVIDIA_WGMMA_M64N8`, `NVIDIA_MMA_M16N8`, `AMD_MFMA_16X16`):
    - When `warp_split is None` (Hopper 1D warpgroup & default inference): assigns all `n_warp` bits
      to spatial row bits starting at `atom.warp_row_start` (bit-for-bit identical to original H100 behavior).
    - When `warp_split = (mw_bits, nw_bits)` (2D warp/wavefront grid): places `block_i` in low `mw_bits`
      and `block_j` in high `nw_bits` of `V_warp`, with orthogonal replication bits in `ker(M)` (`-1`).
    """
    atom = arch.mma_atom if arch is not None else NVIDIA_WGMMA_M64N8
    if len(shape) != 2:
        return make_128b_coalesced_layout(shape, elem_bits, n_warp, n_lane=atom.lane_bits)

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

    def take_spec(ax_name: str, idx: int) -> int:
        return take(row_all if ax_name == "row" else col_all, idx)

    n_slot = min(_slot_bits_for_dtype(elem_bits), total_log)
    f0_ordered: list[int] = []
    lane_bits: list[int] = []
    warp_bits: list[int] = []

    if port == "acc":
        lane_recipe = atom.acc_lane_map
        f0_recipe = atom.acc_f0_prefix
    elif is_fp8_wgmma_a and elem_bits == 8 and col_nb >= 4 and row_nb >= 3:
        lane_recipe = atom.a8_lane_map
        f0_recipe = atom.a8_f0_prefix
    else:
        lane_recipe = atom.a16_lane_map
        f0_recipe = atom.a16_f0_prefix

    for ax_name, idx in f0_recipe:
        b = take_spec(ax_name, idx)
        if b != -1:
            f0_ordered.append(b)
    for ax_name, idx in lane_recipe:
        lane_bits.append(take_spec(ax_name, idx))

    if warp_split is None:
        for w in range(n_warp):
            warp_bits.append(take(row_all, atom.warp_row_start + w))
    else:
        mw_bits, nw_bits = int(warp_split[0]), int(warp_split[1])
        if port == "acc":
            m_base = max(atom.warp_row_start, row_nb - mw_bits)
            n_base = max(atom.warp_col_start, col_nb - nw_bits)
            m_w = [take(row_all, m_base + i) for i in range(mw_bits)]
            n_w = [take(col_all, n_base + j) for j in range(nw_bits)]
            warp_bits = m_w + n_w
        elif port == "rhs":
            # Spatial-reduction `(N, K)` coordinates: row = N (distributed across `nw_bits`), col = K, replicated `mw_bits`x
            n_base = max(atom.warp_col_start, row_nb - nw_bits)
            m_w = [-1] * mw_bits
            n_w = [take(row_all, n_base + j) for j in range(nw_bits)]
            warp_bits = m_w + n_w
        else:
            # `lhs` `(M, K)`: row = M (distributed across `mw_bits`), col = K, replicated `nw_bits`x
            m_base = max(atom.warp_row_start, row_nb - mw_bits)
            m_w = [take(row_all, m_base + i) for i in range(mw_bits)]
            n_w = [-1] * nw_bits
            warp_bits = m_w + n_w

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


def get_mma_operand_reg_layout(
    shape: tuple[int, int],
    elem_bits: int,
    arch: ArchSpec,
    *,
    role: str = "mma_a",
    m_warp: int | None = None,
    n_warp: int | None = None,
) -> Layout:
    """Return exact 2D-warp/wavefront GF(2) register `Layout` for `mma_a`/`mma_b`/`mma_c` on any `ArchSpec`.

    For `mma_b`, `shape` is in spatial-reduction `(N, K)` coordinates (matching `derive_intra_tile_pack_matrix`).
    """
    mw = max(1, int(m_warp)) if m_warp is not None else 4
    nw = max(1, int(n_warp)) if n_warp is not None else 1
    mw_bits = (mw - 1).bit_length()
    nw_bits = (nw - 1).bit_length()
    total_w = mw_bits + nw_bits
    if role in ("mma_c", "wgmma_c", "acc"):
        port = "acc"
        is_8b = False
    elif role in ("mma_b", "rhs"):
        port = "rhs"
        is_8b = (elem_bits == 8 and arch.mma_isa in ("wgmma", "mma.sync", "mfma"))
    else:
        port = "lhs"
        is_8b = (elem_bits == 8 and arch.mma_isa in ("wgmma", "mma.sync", "mfma"))
    wsplit = (mw_bits, nw_bits) if arch.supports_2d_warp_grid else None
    return _mma_rowcol_layout(
        shape, elem_bits, total_w, is_fp8_wgmma_a=is_8b, arch=arch, port=port, warp_split=wsplit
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
        return make_128b_coalesced_layout(
            edge_shape, edge_elem_bits, n_warp, contiguous_axis=contig_ax, n_lane=arch.lane_bits
        )

    if node.kind in ("wgmma", "mma"):
        if port == "acc":
            return _mma_rowcol_layout(
                node.shape, node.elem_bits, n_warp, is_fp8_wgmma_a=False, arch=arch, port="acc"
            )
        if port == "lhs":
            # LHS logical shape after edge view is (M, K)
            return _mma_rowcol_layout(
                edge_shape, edge_elem_bits, n_warp,
                is_fp8_wgmma_a=(edge_elem_bits == 8 and arch.mma_isa in ("wgmma", "mma.sync", "mfma")),
                arch=arch, port="lhs",
            )
        if port == "rhs":
            # Canonical K-major B-operand layout: dim 0 (K) is contiguous in B[K, N]!
            # Pulling back through transpose_B=True gives dim 1 contiguous; without transpose gives dim 0 contiguous ->
            # cleanly exposes MLA's bwd_bwd fan-out conflict on shared KV/C!
            return make_128b_coalesced_layout(
                edge_shape, edge_elem_bits, n_warp, contiguous_axis=0, n_lane=arch.lane_bits
            )

    return make_128b_coalesced_layout(edge_shape, edge_elem_bits, n_warp, n_lane=arch.lane_bits)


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
            atom_d = d & -d if d > 0 else 1
            nb = ((atom_d.bit_length() - 1) if (atom_d == d or atom_d >= 8) else (d - 1).bit_length()) if d > 1 else 0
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
    # Broadcast outputs carry (src_layout, kept_axes, is_hard) so multi-input elem merges broadcast cleanly!
    bcast_fwd_info: dict[int, tuple[Layout, tuple[int, ...], bool]] = {}
    hard_fwd_edges: set[int] = set()
    join_stops: dict[int, list[tuple[int, Layout]]] = {}
    fork_stops: dict[int, list[tuple[int, Layout]]] = {}

    topo = graph.topo_order()

    def _merge_fwd_inputs(node: Node) -> tuple[Layout | None, list[tuple[int, Layout]], bool]:
        """Merge incoming fwd layouts at elem/cast/phi (respecting broadcast kept_axes)."""
        full_mapped: list[tuple[int, Layout]] = []
        bcast_mapped: list[tuple[int, Layout, tuple[int, ...], bool]] = []
        any_hard = False
        for e in graph.in_edges(node.id):
            if e.id in bcast_fwd_info:
                src_l, kept, is_hard = bcast_fwd_info[e.id]
                bcast_mapped.append((e.id, src_l, kept, is_hard))
                any_hard = any_hard or is_hard
            elif e.id in fwd:
                if len(e.shape) == 0 and len(node.shape) > 0:
                    continue
                lay = apply_view_forward(fwd[e.id], e.view_matrix, e.view_perm)
                if node.kind == "cast":
                    lay = repack_cast_layout(lay, node.elem_bits)
                full_mapped.append((e.id, lay))
                if e.id in hard_fwd_edges:
                    any_hard = True

        if not full_mapped:
            return None, [], False
        uniq = {lay for _, lay in full_mapped}
        if len(uniq) >= 2:
            return None, full_mapped, any_hard
        cand = next(iter(uniq))
        cand_is_hard = any(eid in hard_fwd_edges for eid, _ in full_mapped)
        # Verify every broadcast operand agrees with `cand` on its `kept_axes`!
        # Soft 1D load broadcasts (is_hard=False, e.g. per-row/per-col quantization scales) conform to
        # a hard MMA accumulator `cand` (`cand_is_hard=True`) without blocking hard propagation through loops,
        # while soft-vs-soft load disagreements still form a clean join_stop so downstream MMA governs them.
        for eid, b_lay, kept, is_hard in bcast_mapped:
            if (is_hard or not cand_is_hard) and not _layouts_agree_with_broadcast(cand, node.shape, b_lay, kept):
                return None, full_mapped + [(eid, b_lay)], any_hard
        return cand, full_mapped, any_hard

    # --- Pass 1 (Forward): seed Load / MMA acc / Reduce proj; propagate iff |S_fwd| == 1 ---
    def _forward_sweep(only_in_loop: bool = False) -> None:
        for node in topo:
            if only_in_loop and node.loop_id is None:
                continue
            if node.kind == "load":
                if not only_in_loop:
                    contig = _contiguous_axis_from_node(node)
                    seed = make_128b_coalesced_layout(
                        node.shape, node.elem_bits, n_warp, contiguous_axis=contig, n_lane=arch.lane_bits
                    )
                    for e in graph.out_edges(node.id):
                        fwd[e.id] = seed
            elif node.kind in ("wgmma", "mma"):
                if not only_in_loop:
                    seed = get_hardware_port_layout(node, "acc", node.shape, node.elem_bits, arch, n_warp)
                    for e in graph.out_edges(node.id):
                        fwd[e.id] = seed
                        hard_fwd_edges.add(e.id)
            elif node.kind == "reduce":
                in_es = graph.in_edges(node.id)
                if in_es and in_es[0].id in fwd:
                    in_e = in_es[0]
                    in_lay = apply_view_forward(fwd[in_e.id], in_e.view_matrix, in_e.view_perm)
                    in_shape = _edge_logical_out_shape(in_e)
                    proj = project_rows_layout(
                        in_lay, in_shape, node.free_axes, dst_elem_bits=node.elem_bits
                    )
                    is_h = in_e.id in hard_fwd_edges
                    for e in graph.out_edges(node.id):
                        fwd[e.id] = proj
                        if is_h:
                            hard_fwd_edges.add(e.id)
            elif node.kind == "broadcast":
                in_es = graph.in_edges(node.id)
                if in_es and in_es[0].id in fwd:
                    in_e = in_es[0]
                    src_l = apply_view_forward(fwd[in_e.id], in_e.view_matrix, in_e.view_perm)
                    is_h = in_e.id in hard_fwd_edges
                    for e in graph.out_edges(node.id):
                        bcast_fwd_info[e.id] = (src_l, node.free_axes, is_h)
                        if is_h:
                            hard_fwd_edges.add(e.id)
            elif node.kind in ("elem", "cast", "phi"):
                merged, mapped, is_h = _merge_fwd_inputs(node)
                if merged is not None:
                    for e in graph.out_edges(node.id):
                        fwd[e.id] = merged
                        if is_h:
                            hard_fwd_edges.add(e.id)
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
                for e in graph.in_edges(node.id):
                    eff_shape = _edge_logical_out_shape(e)
                    req = get_hardware_port_layout(node, e.dst_port, eff_shape, e.elem_bits, arch, n_warp)
                    bwd[e.id] = req
                continue

            # Rank-changing ops (reduce / broadcast) do not pull higher-rank bwd upstream into lower-rank chains;
            # broadcast-vs-bwd compatibility is already checked directly on broadcast's outgoing edge in Pass 3.
            if node.kind in ("reduce", "broadcast"):
                continue

            mapped: list[tuple[int, Layout]] = []
            for e in graph.out_edges(node.id):
                if e.id not in bwd:
                    continue
                pulled = apply_view_backward(bwd[e.id], e.view_matrix, e.view_perm)
                if node.kind == "cast":
                    in_es = graph.in_edges(node.id)
                    if in_es:
                        pulled = repack_cast_layout(pulled, in_es[0].elem_bits)
                mapped.append((e.id, pulled))

            uniq = {lay for _, lay in mapped}
            if len(uniq) >= 2:
                fork_stops[node.id] = mapped
            elif len(uniq) == 1 and node.kind in ("elem", "cast", "phi"):
                lay = next(iter(uniq))
                for e in graph.in_edges(node.id):
                    if len(e.shape) == 0 and len(node.shape) > 0:
                        continue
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
        oe = graph.out_edges(nid)
        if len(oe) >= 2:
            total_sc = _port_scopes(arch, node.kind, "out")
            for e in oe:
                total_sc = total_sc & _port_scopes(arch, graph.nodes[e.dst_op].kind, e.dst_port)
            if not total_sc:
                fork_candidates.add(nid)

    for nid in sorted(fork_candidates):
        node = graph.nodes[nid]
        oe = graph.out_edges(nid)
        src_sc = _port_scopes(arch, node.kind, "out")
        total_sc = src_sc
        cons_entries: list[tuple[int, Layout | None, frozenset[str]]] = []
        for e in oe:
            dsc = _port_scopes(arch, graph.nodes[e.dst_op].kind, e.dst_port)
            total_sc = total_sc & dsc
            pulled = apply_view_backward(bwd[e.id], e.view_matrix, e.view_perm) if e.id in bwd else None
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
        oe = graph.out_edges(nid)
        has_unique_bwd = bool(oe) and any(e.id in bwd for e in oe) and (nid not in fork_stops)
        if not has_unique_bwd:
            join_candidates.add(nid)
    for nid, node in graph.nodes.items():
        if node.kind not in ("elem", "phi"):
            continue
        ie = graph.in_edges(nid)
        if len(ie) >= 2:
            total_sc = _port_scopes(arch, node.kind, "in")
            for e in ie:
                total_sc = total_sc & _port_scopes(arch, graph.nodes[e.src_op].kind, "out")
            if not total_sc:
                join_candidates.add(nid)

    for nid in sorted(join_candidates):
        node = graph.nodes[nid]
        ie = graph.in_edges(nid)
        dst_sc = _port_scopes(arch, node.kind, "in")
        total_sc = dst_sc
        prod_entries: list[tuple[int, Layout | None, frozenset[str]]] = []
        for e in ie:
            ssc = _port_scopes(arch, graph.nodes[e.src_op].kind, "out")
            total_sc = total_sc & ssc
            pushed = apply_view_forward(fwd[e.id], e.view_matrix, e.view_perm) if e.id in fwd else None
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
        l_s = apply_view_forward(fwd[eid], e.view_matrix, e.view_perm) if eid in fwd else None
        l_d = bwd.get(eid)
        if l_s is not None and l_d is not None:
            geom_bad = (l_s != l_d)
        elif eid in bcast_fwd_info and l_d is not None:
            # Broadcast edge vs downstream bwd: conflict iff kept_axes disagree!
            b_src_l, kept, _ = bcast_fwd_info[eid]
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
                for nb in graph.in_edges(adj_nid) + graph.out_edges(adj_nid):
                    if nb.id in geom_edges and nb.id not in visited_e:
                        visited_e.add(nb.id)
                        queue.append(nb.id)

        comp_set = set(comp)
        comp_sorted = tuple(sorted(comp))
        # Sink edges in this component: edges whose dst_op has no outgoing edge inside the component
        sinks = [
            e_i for e_i in comp_sorted
            if not any(oe.id in comp_set for oe in graph.out_edges(graph.edges[e_i].dst_op))
        ]
        sources = [
            e_i for e_i in comp_sorted
            if not any(ie.id in comp_set for ie in graph.in_edges(graph.edges[e_i].src_op))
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
