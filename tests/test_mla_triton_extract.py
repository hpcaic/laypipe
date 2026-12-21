"""Tests for Triton TTIR frontend graph extraction on real MLA kernels (shared DSL-agnostic core)."""

from __future__ import annotations

import triton
import triton.language as tl

import laypipe
from laypipe import H100_SPEC
from laypipe.frontends.triton import TritonGraphHandle, extract_ttir_graph


@laypipe.optimize(
    tile_space={"M": [64], "T_BLK": [64]},
    static_weights=("C",),
    arch=H100_SPEC,
)
@triton.jit
def mla_triton_fp16(
    Q, QP, C, KP, Y, N,
    H: tl.constexpr, D: tl.constexpr, M: tl.constexpr, T_BLK: tl.constexpr,
):
    b = tl.program_id(0) // (H // M)
    mh = tl.program_id(0) % (H // M) * M + tl.arange(0, M)
    ds = tl.arange(0, D)
    ps = tl.arange(0, 64)
    q = tl.load(Q + (b * H + mh[:, None]) * D + ds[None, :])
    qp = tl.load(QP + (b * H + mh[:, None]) * 64 + ps[None, :])
    a = tl.full((M, D), 0.0, tl.float32)
    m = tl.full((M,), -float("inf"), tl.float32)
    l = tl.full((M,), 0.0, tl.float32)
    for i in tl.range(0, N, T_BLK):
        j = b * N + i + tl.arange(0, T_BLK)
        c = tl.load(C + j[:, None] * D + ds[None, :])
        k = tl.load(KP + j[:, None] * 64 + ps[None, :])
        sc = tl.dot(q, tl.trans(c))
        sc += tl.dot(qp, tl.trans(k))
        sc *= 1.4426950408889634 / ((D + 64) ** 0.5)
        mx = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp2(sc - mx[:, None])
        z = tl.exp2(m - mx)
        a = a * z[:, None]
        l = l * z + tl.sum(p, 1)
        m = mx
        a = tl.dot(p.to(tl.float16), c, a)
    tl.store(Y + (b * H + mh[:, None]) * D + ds[None, :], (a / l[:, None]).to(tl.float16))


@laypipe.optimize(
    tile_space={"M": [64], "T_BLK": [64]},
    arch=H100_SPEC,
)
@triton.jit
def mla_triton_fp8_variants(
    Q, QP, C, KP, Y, N,
    H: tl.constexpr, D: tl.constexpr, M: tl.constexpr, T_BLK: tl.constexpr,
    MODE: tl.constexpr, USE_MASK: tl.constexpr,
):
    b = tl.program_id(0) // (H // M)
    mh = tl.program_id(0) % (H // M) * M + tl.arange(0, M)
    ds = tl.arange(0, D)
    ps = tl.arange(0, 64)
    q = tl.load(Q + (b * H + mh[:, None]) * D + ds[None, :])
    qp = tl.load(QP + (b * H + mh[:, None]) * 64 + ps[None, :])
    a = tl.full((M, D), 0.0, tl.float32)
    m = tl.full((M,), -float("inf"), tl.float32)
    l = tl.full((M,), 0.0, tl.float32)
    for i in tl.range(0, N, T_BLK):
        j = b * N + i + tl.arange(0, T_BLK)
        if USE_MASK:
            msk = (i + tl.arange(0, T_BLK))[:, None] < N
            c = tl.load(C + j[:, None] * D + ds[None, :], mask=msk, other=0.0)
            k = tl.load(KP + j[:, None] * 64 + ps[None, :], mask=msk, other=0.0)
        else:
            c = tl.load(C + j[:, None] * D + ds[None, :])
            k = tl.load(KP + j[:, None] * 64 + ps[None, :])
        sc = tl.dot(q, tl.trans(c))
        sc += tl.dot(qp, tl.trans(k))
        sc *= 1.4426950408889634 / ((D + 64) ** 0.5)
        mx = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp2(sc - mx[:, None])
        z = tl.exp2(m - mx)
        a = a * z[:, None]
        l = l * z + tl.sum(p, 1)
        m = mx
        if MODE == "pair":
            v = tl.reshape(tl.permute(tl.reshape(c, (T_BLK // 16, 2, 4, 2, D)), (0, 2, 1, 3, 4)), (T_BLK, D))
            p_p = tl.reshape(tl.permute(tl.reshape(p, (M, T_BLK // 16, 2, 4, 2)), (0, 1, 3, 2, 4)), (M, T_BLK))
            a = tl.dot(p_p.to(tl.float8e4nv), v, a)
        elif MODE == "xpose":
            v = tl.trans(tl.load(C + ds[:, None] + j[None, :] * D))
            a = tl.dot(p.to(tl.float8e4nv), v, a)
        else:
            a = tl.dot(p.to(tl.float8e4nv), c, a)
    tl.store(Y + (b * H + mh[:, None]) * D + ds[None, :], (a / l[:, None]).to(tl.float16))


def test_triton_mla_fp16_graph_extraction():
    assert isinstance(mla_triton_fp16, TritonGraphHandle)
    sig = {"Q": "*fp16", "QP": "*fp16", "C": "*fp16", "KP": "*fp16", "Y": "*fp16", "N": "i32"}
    consts = {"H": 128, "D": 128, "M": 64, "T_BLK": 64}
    g = mla_triton_fp16.extract_graph(sig, consts)
    print("\n" + g.summary())

    # 1. Loop metadata & zero address-op pollution
    assert g.frontend == "triton"
    assert len(g.loops) == 1
    assert g.loops[0].depth == 1 and g.loops[0].is_pipelined is True and g.loops[0].step == 64
    for n in g.nodes.values():
        assert "addptr" not in n.name and "splat" not in n.name and "make_range" not in n.name

    # 2. Loads, phases, exact HbmBoundary strides recovered backward from addptr
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    assert set(loads.keys()) == {"Q", "QP", "C", "KP"}
    assert loads["Q"].phase == "prologue" and loads["Q"].loop_id is None
    assert loads["QP"].phase == "prologue" and loads["QP"].loop_id is None
    assert loads["C"].phase == "in_loop" and loads["C"].loop_id == 0
    assert loads["KP"].phase == "in_loop" and loads["KP"].loop_id == 0
    assert loads["C"].hbm_boundary.mutability == "static_weight"
    assert loads["Q"].hbm_boundary.mutability == "dynamic"
    assert loads["C"].attrs["elem_strides"] == (128, 1)
    assert loads["KP"].attrs["elem_strides"] == (64, 1)
    assert loads["C"].hbm_boundary.bit_strides[0] == 2
    assert loads["C"].hbm_boundary.can_fold_to_f2() is True

    # 3. Store in epilogue
    stores = [n for n in g.nodes.values() if n.kind == "store"]
    assert len(stores) == 1
    assert stores[0].phase == "epilogue" and stores[0].loop_id is None
    assert stores[0].hbm_boundary.tensor_name == "Y"

    # 4. 3 SSA phi nodes with const_init=True + is_loop_carried back-edges (zero dummy const_* nodes!)
    assert not any(n.name.startswith("const_") for n in g.nodes.values())
    phis = [n for n in g.nodes.values() if n.kind == "phi"]
    assert len(phis) == 3
    for pnode in phis:
        assert pnode.attrs.get("const_init") is True
        inc = g.in_edges(pnode.id)
        assert len(inc) == 1 and inc[0].dst_port == "back" and inc[0].is_loop_carried is True

    # 5. Core MLA bwd_bwd fan-out on C: QK.rhs gets folded (1,0) transpose, PV.rhs gets identity!
    c_out = g.out_edges(loads["C"].id)
    assert len(c_out) == 2
    trans_edges = [e for e in c_out if e.view_perm == (1, 0)]
    ident_edges = [e for e in c_out if e.view_perm is None and e.view_matrix is None]
    assert len(trans_edges) == 1 and len(ident_edges) == 1
    assert trans_edges[0].dst_port == "rhs" and trans_edges[0].view_matrix is not None
    assert trans_edges[0].view_matrix.n_rows == 13 and not trans_edges[0].view_matrix.is_identity()
    assert ident_edges[0].dst_port == "rhs"

    # 6. Core op counts (identical to TileLang MLA!)
    assert len([n for n in g.nodes.values() if n.kind == "wgmma"]) == 3
    assert len([n for n in g.nodes.values() if n.kind == "reduce"]) == 2
    assert len(g.topo_order()) == len(g.nodes)
    connected = {e.src_op for e in g.edges.values()} | {e.dst_op for e in g.edges.values()}
    assert connected == set(g.nodes.keys())
    assert list(sorted(g.nodes.keys())) == list(range(len(g.nodes)))
    assert list(sorted(g.edges.keys())) == list(range(len(g.edges)))


@laypipe.optimize(tile_space={"M": [64], "T_BLK": [64]}, arch=H100_SPEC)
@triton.jit
def mla_triton_with_scf_if_and_scale(
    Q, C, C_scale, Y, N, CAUSAL_LIM,
    H: tl.constexpr, D: tl.constexpr, M: tl.constexpr, T_BLK: tl.constexpr,
):
    b = tl.program_id(0) // (H // M)
    mh = tl.program_id(0) % (H // M) * M + tl.arange(0, M)
    ds = tl.arange(0, D)
    q = tl.load(Q + (b * H + mh[:, None]) * D + ds[None, :])
    a = tl.full((M, D), 0.0, tl.float32)
    m = tl.full((M,), -float("inf"), tl.float32)
    l = tl.full((M,), 0.0, tl.float32)
    for i in tl.range(0, N, T_BLK):
        j = b * N + i + tl.arange(0, T_BLK)
        c = tl.load(C + j[:, None] * D + ds[None, :])
        cs = tl.load(C_scale + j)
        c_deq = c.to(tl.float16) * cs[:, None]
        sc = tl.dot(q, tl.trans(c_deq))
        # Runtime dynamic branch inside scf.for -> produces real scf.if inside scf.for!
        if i >= CAUSAL_LIM:
            sc = sc * 0.5
        mx = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp2(sc - mx[:, None])
        z = tl.exp2(m - mx)
        a = a * z[:, None]
        l = l * z + tl.sum(p, 1)
        m = mx
        a = tl.dot(p.to(tl.float16), c_deq, a)
    tl.store(Y + (b * H + mh[:, None]) * D + ds[None, :], (a / l[:, None]).to(tl.float16))


def test_triton_scf_if_inside_loop_and_linked_meta():
    """Regression: scf.if inside scf.for must NEVER pop loop_stack, and C_scale links to C."""
    sig = {"Q": "*fp16", "C": "*fp8e4nv", "C_scale": "*fp16", "Y": "*fp16", "N": "i32", "CAUSAL_LIM": "i32"}
    consts = {"H": 128, "D": 128, "M": 64, "T_BLK": 64}
    g = mla_triton_with_scf_if_and_scale.extract_graph(sig, consts)
    assert len(g.loops) == 1
    stores = [n for n in g.nodes.values() if n.kind == "store"]
    assert len(stores) == 1 and stores[0].phase == "epilogue" and stores[0].loop_id is None
    # All 3 loop-carried phis MUST still close their back-edges properly after the scf.if!
    phis = [n for n in g.nodes.values() if n.kind == "phi"]
    assert len(phis) == 3
    for pnode in phis:
        assert pnode.attrs.get("const_init") is True
        inc = g.in_edges(pnode.id)
        assert len(inc) == 1 and inc[0].dst_port == "back" and inc[0].is_loop_carried is True
    # Quantized C_scale load linked to C data load
    loads = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "load"}
    assert loads["C_scale"].id in loads["C"].linked_meta


def test_triton_fp8_mask_xpose_and_multidim_pair_view_folding():
    sig = {"Q": "*fp8e4nv", "QP": "*fp8e4nv", "C": "*fp8e4nv", "KP": "*fp8e4nv", "Y": "*fp16", "N": "i32"}

    # Case A: FP8 + tail mask + multi-dim pair (reshape -> permute -> reshape) folded into Edge.view_matrix!
    g_pair = mla_triton_fp8_variants.extract_graph(
        sig, {"H": 128, "D": 128, "M": 64, "T_BLK": 64, "MODE": "pair", "USE_MASK": True}
    )
    loads = {n.hbm_boundary.tensor_name: n for n in g_pair.nodes.values() if n.kind == "load"}
    assert loads["C"].elem_bits == 8 and loads["C"].hbm_boundary.bit_strides[0] == 1
    assert loads["C"].hbm_boundary.has_mask is True
    assert loads["KP"].hbm_boundary.has_mask is True
    c_out = g_pair.out_edges(loads["C"].id)
    assert len(c_out) == 2
    # BOTH edges out of C now have non-identity F2Matrix views: QK has (1,0) trans, PV has 16-token pair perm!
    assert all(e.view_matrix is not None and not e.view_matrix.is_identity() for e in c_out)

    # Case B: xpose transposed HBM load recovers elem_strides == (1, 128)
    g_xpose = mla_triton_fp8_variants.extract_graph(
        sig, {"H": 128, "D": 128, "M": 64, "T_BLK": 64, "MODE": "xpose", "USE_MASK": False}
    )
    c_loads = [n for n in g_xpose.nodes.values() if n.kind == "load" and n.hbm_boundary.tensor_name == "C"]
    assert len(c_loads) == 2
    stride_sets = {n.attrs["elem_strides"] for n in c_loads}
    assert stride_sets == {(128, 1), (1, 128)}


def test_triton_non_uniform_dense_const_table_guard():
    """Verify uniform splat `dense<0.0>` is omitted while non-uniform `dense<[...]` LUT is preserved."""

    ttir = """
module {
  tt.func public @lut_kernel(%X: !tt.ptr<f16>, %Y: !tt.ptr<f16>) {
    %splat = arith.constant dense<0.000000e+00> : tensor<64xf16>
    %lut = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<64xf16>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %px = tt.splat %X : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
    %ptx = tt.addptr %px, %r : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
    %x = tt.load %ptx : tensor<64x!tt.ptr<f16>>
    %t1 = arith.addf %x, %splat : tensor<64xf16>
    %t2 = arith.mulf %t1, %lut : tensor<64xf16>
    %py = tt.splat %Y : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
    %pty = tt.addptr %py, %r : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
    tt.store %pty, %t2 : tensor<64x!tt.ptr<f16>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir)
    names = [n.name for n in g.nodes.values()]
    assert not any("splat" in nm for nm in names)
    lut_nodes = [n for n in g.nodes.values() if n.attrs.get("is_const_table")]
    assert len(lut_nodes) == 1 and lut_nodes[0].shape == (64,)
    assert len(g.out_edges(lut_nodes[0].id)) == 1

