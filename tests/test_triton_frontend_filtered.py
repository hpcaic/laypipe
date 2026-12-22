"""Focused Triton TTIR frontend extraction tests for filtered external kernels.

Covers:
- scalar/splat operand resolution in elementwise nodes
- loop-carried scalar coordinates for TensorDescriptor loads/stores
- scalar `tt.reduce` + scalar arithmetic/cast/extern chains feeding tensor ops
- structured raw pointer address attrs (dynamic strides, 2D/1D) and `tt.clampf`
"""

from __future__ import annotations

from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import H100_SPEC
from laypipe.frontends.triton import extract_ttir_graph


def _node_with_ssa(g, ssa: str):
    matches = [n for n in g.nodes.values() if n.attrs.get("ssa") == ssa]
    assert len(matches) == 1, f"expected one node for {ssa}, got {matches}"
    return matches[0]


def test_scalar_splat_expression_operands_complete():
    ttir = r"""
module {
  tt.func public @scalar_splat_kernel(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %sm_scale: f32) {
    %c = arith.constant 1.44269502 : f32
    %scaled = arith.mulf %sm_scale, %c : f32
    %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %splat_ptr = tt.splat %X : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %ptrs = tt.addptr %splat_ptr, %offs : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %x = tt.load %ptrs : tensor<128x!tt.ptr<f32>>
    %splat_scale = tt.splat %scaled : f32 -> tensor<128xf32>
    %y = arith.mulf %x, %splat_scale : tensor<128xf32>
    %ys = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %yptrs = tt.addptr %ys, %offs : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %yptrs, %y : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    mulf = _node_with_ssa(g, "%y")
    assert mulf.kind == "elem" and mulf.attrs["op"] == "arith.mulf"
    ops = mulf.attrs["expr_operands"]
    assert len(ops) == 2
    assert ops[0][0] == "in" and ops[1][0] == "const"
    assert "sm_scale" in str(ops[1][1]) and "1.44269502" in str(ops[1][1])


def test_scalar_cast_runtime_param_uses_gluon_to_dtype():
    ttir = r"""
module {
  tt.func public @scalar_cast_kernel(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %n_cols: i32) {
    %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %xp = tt.splat %X : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %xptrs = tt.addptr %xp, %offs : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %x = tt.load %xptrs : tensor<128x!tt.ptr<f32>>
    %nc = arith.sitofp %n_cols : i32 to f32
    %nc_splat = tt.splat %nc : f32 -> tensor<128xf32>
    %y = arith.divf %x, %nc_splat : tensor<128xf32>
    %yp = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %yptrs = tt.addptr %yp, %offs : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %yptrs, %y : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    div = _node_with_ssa(g, "%y")
    ops = div.attrs["expr_operands"]
    consts = [str(v) for k, v in ops if k == "const"]
    assert len(consts) == 1
    assert ".to(gl.float32)" in consts[0] and "n_cols" in consts[0]
    all_exprs = " ".join(str(v) for n in g.nodes.values() for k, v in n.attrs.get("expr_operands", ()) if k == "const")
    assert "float(n_cols)" not in all_exprs


def test_descriptor_loop_carried_scalar_coords_resolved():
    ttir = r"""
module {
  tt.func public @desc_loop_coords(%desc_q: !tt.tensordesc<64x64xf16>, %desc_k: !tt.tensordesc<64x64xf16>, %desc_v: !tt.tensordesc<64x64xf16>, %desc_o: !tt.tensordesc<64x64xf16>, %N_CTX: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %pid_y = tt.get_program_id y : i32
    %base = arith.muli %pid_y, %N_CTX : i32
    %q = tt.descriptor_load %desc_q[%base, %c0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16>
    %acc:3 = scf.for %start_n = %c0 to %N_CTX step %c64 iter_args(%acc_0 = %cst, %offsetk_y = %base, %offsetv_y_11 = %base) -> (tensor<64x64xf32>, i32, i32) : i32 {
      %k = tt.descriptor_load %desc_k[%offsetk_y, %c0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16>
      %v = tt.descriptor_load %desc_v[%offsetv_y_11, %c0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16>
      %kv = arith.addf %k, %v : tensor<64x64xf16>
      %acc_next = arith.addf %acc_0, %cst : tensor<64x64xf32>
      %offsetk_next = arith.addi %offsetk_y, %c64 : i32
      %offsetv_next = arith.addi %offsetv_y_11, %c64 : i32
      scf.yield %acc_next, %offsetk_next, %offsetv_next : tensor<64x64xf32>, i32, i32
    }
    %o = tt.descriptor_load %desc_q[%base, %c0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16>
    tt.descriptor_store %desc_o[%base, %c0], %o : !tt.tensordesc<64x64xf16>, tensor<64x64xf16>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    desc_loads = [n for n in g.nodes.values() if n.kind == "load" and n.attrs.get("is_descriptor")]
    # one prologue q, two in-loop k/v, one epilogue q-like load
    assert len(desc_loads) == 4
    in_loop_loads = [n for n in desc_loads if n.loop_id is not None]
    assert len(in_loop_loads) == 2
    for n in desc_loads:
        coords = n.attrs["coord_exprs"]
        assert len(coords) == 2
        assert "offsetk_y" not in coords[0] and "offsetv_y_11" not in coords[0]
        assert "gl.program_id(1)" in coords[0]
        assert coords[1] == "0"
    for n in in_loop_loads:
        assert "k_0" in n.attrs["coord_exprs"][0]
    stores = [n for n in g.nodes.values() if n.kind == "store" and n.attrs.get("is_descriptor")]
    assert len(stores) == 1
    assert stores[0].attrs["coord_exprs"][0] == "(gl.program_id(1) * N_CTX)"
    assert stores[0].attrs["coord_exprs"][1] == "0"


def test_scalar_reduce_and_scalar_chain_nodes():
    ttir = r"""
module {
  tt.func public @rms_like(%X_ptr: !tt.ptr<bf16>, %W_ptr: !tt.ptr<bf16>, %Y_ptr: !tt.ptr<bf16>, %n_cols: i32, %eps: f32, %offset: f32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xbf16>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %xp = tt.splat %X_ptr : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %xptrs = tt.addptr %xp, %offs : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %x = tt.load %xptrs : tensor<1024x!tt.ptr<bf16>>
    %xf = arith.extf %x : tensor<1024xbf16> to tensor<1024xf32>
    %sq = arith.mulf %xf, %xf : tensor<1024xf32>
    %ms = "tt.reduce"(%sq) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<1024xf32>) -> f32
    %nc = arith.sitofp %n_cols : i32 to f32
    %mean = arith.divf %ms, %nc : f32
    %rstd0 = arith.addf %mean, %eps : f32
    %rstd = tt.extern_elementwise %rstd0 {libname = "", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (f32) -> f32
    %rstd_s = tt.splat %rstd : f32 -> tensor<1024xf32>
    %y = arith.mulf %xf, %rstd_s : tensor<1024xf32>
    %off_s = tt.splat %offset : f32 -> tensor<1024xf32>
    %y2 = arith.addf %off_s, %y : tensor<1024xf32>
    %yp = tt.splat %Y_ptr : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %yptrs = tt.addptr %yp, %offs : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %yptrs, %y2 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    red = _node_with_ssa(g, "%ms")
    assert red.kind == "reduce" and red.shape == () and red.attrs["reduce_type"] == "sum"
    assert len(g.in_edges(red.id)) == 1

    div = _node_with_ssa(g, "%mean")
    add = _node_with_ssa(g, "%rstd0")
    rsqrt = _node_with_ssa(g, "%rstd")
    assert div.shape == () and add.shape == () and rsqrt.shape == ()
    assert rsqrt.attrs["op"] == "math.rsqrt"
    assert any(e.src_op == red.id for e in g.in_edges(div.id))
    assert any(e.src_op == div.id for e in g.in_edges(add.id))
    assert any(e.src_op == add.id for e in g.in_edges(rsqrt.id))

    mulf = _node_with_ssa(g, "%y")
    in_srcs = {e.src_op for e in g.in_edges(mulf.id)}
    assert rsqrt.id in in_srcs and len(in_srcs) == 2

    addf = _node_with_ssa(g, "%y2")
    ops = addf.attrs["expr_operands"]
    assert len(ops) == 2 and {k for k, _ in ops} == {"in", "const"}
    assert any("offset" in str(v) for k, v in ops if k == "const")


def test_pointer_address_attrs_and_clampf_chain_act_quant_like():
    ttir = r"""
module {
  tt.func public @act_quant_like(%X_ptr: !tt.ptr<bf16>, %Y_ptr: !tt.ptr<f8E4M3FN>, %S_ptr: !tt.ptr<f32>, %M: i32, %N: i32, %stride_xm: i32, %stride_sm: i32, %n_blocks: i32) {
    %y_0 = arith.constant dense<-4.480000e+02> : tensor<32x128xf32>
    %y = arith.constant dense<4.480000e+02> : tensor<32x128xf32>
    %scale_c = arith.constant dense<0.00223214296> : tensor<32xf32>
    %amax_c = arith.constant dense<9.99999974E-5> : tensor<32xf32>
    %c128 = arith.constant 128 : i32
    %c32 = arith.constant 32 : i32
    %pid = tt.get_program_id x : i32
    %pid_m = arith.divsi %pid, %n_blocks : i32
    %pid_n = arith.remsi %pid, %n_blocks : i32
    %row_start = arith.muli %pid_m, %c32 : i32
    %col_start = arith.muli %pid_n, %c128 : i32
    %row_range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %col_range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %row_splat = tt.splat %row_start : i32 -> tensor<32xi32>
    %col_splat = tt.splat %col_start : i32 -> tensor<128xi32>
    %row_offs = arith.addi %row_splat, %row_range : tensor<32xi32>
    %col_offs = arith.addi %col_splat, %col_range : tensor<128xi32>
    %row_2d = tt.expand_dims %row_offs {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %row_2d_b = tt.broadcast %row_2d : tensor<32x1xi32> -> tensor<32x128xi32>
    %col_2d = tt.expand_dims %col_offs {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %col_2d_b = tt.broadcast %col_2d : tensor<1x128xi32> -> tensor<32x128xi32>
    %sxm = tt.splat %stride_xm : i32 -> tensor<32x128xi32>
    %row_scaled = arith.muli %row_2d_b, %sxm : tensor<32x128xi32>
    %x_splat = tt.splat %X_ptr : !tt.ptr<bf16> -> tensor<32x128x!tt.ptr<bf16>>
    %p1 = tt.addptr %x_splat, %row_scaled : tensor<32x128x!tt.ptr<bf16>>, tensor<32x128xi32>
    %p2 = tt.addptr %p1, %col_2d_b : tensor<32x128x!tt.ptr<bf16>>, tensor<32x128xi32>
    %x = tt.load %p2 : tensor<32x128x!tt.ptr<bf16>>
    %abs = math.absf %x : tensor<32x128xbf16>
    %xf = arith.extf %abs : tensor<32x128xbf16> to tensor<32x128xf32>
    %value = "tt.reduce"(%xf) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32>) -> tensor<32xf32>
    %amax = arith.maxnumf %value, %amax_c : tensor<32xf32>
    %scale = arith.mulf %amax, %scale_c : tensor<32xf32>
    %scale_exp = tt.expand_dims %scale {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %scale_b = tt.broadcast %scale_exp : tensor<32x1xf32> -> tensor<32x128xf32>
    %yf = arith.divf %xf, %scale_b : tensor<32x128xf32>
    %yc = tt.clampf %yf, %y_0, %y : tensor<32x128xf32>
    %yfp8 = tt.fp_to_fp %yc : tensor<32x128xf32> -> tensor<32x128xf8E4M3FN>
    %y_splat = tt.splat %Y_ptr : !tt.ptr<f8E4M3FN> -> tensor<32x128x!tt.ptr<f8E4M3FN>>
    %yp1 = tt.addptr %y_splat, %row_scaled : tensor<32x128x!tt.ptr<f8E4M3FN>>, tensor<32x128xi32>
    %yp2 = tt.addptr %yp1, %col_2d_b : tensor<32x128x!tt.ptr<f8E4M3FN>>, tensor<32x128xi32>
    tt.store %yp2, %yfp8 : tensor<32x128x!tt.ptr<f8E4M3FN>>
    %s_base = tt.addptr %S_ptr, %pid_n : !tt.ptr<f32>, i32
    %s_splat = tt.splat %s_base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %ssm = tt.splat %stride_sm : i32 -> tensor<32xi32>
    %row_sm = arith.muli %row_offs, %ssm : tensor<32xi32>
    %s_ptr = tt.addptr %s_splat, %row_sm : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %s_ptr, %scale : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)

    loads = [n for n in g.nodes.values() if n.kind == "load"]
    assert len(loads) == 1
    ld = loads[0]
    assert ld.attrs["ptr_param"] == "X_ptr"
    assert ld.attrs["ptr_scalar_offset"] == "0"
    assert ld.attrs["axis_start_exprs"] == (
        "((gl.program_id(0) // n_blocks) * 32)",
        "((gl.program_id(0) % n_blocks) * 128)",
    )
    assert ld.attrs["axis_stride_exprs"] == ("stride_xm", "1")
    assert ld.attrs["elem_strides"] == (128, 1)

    y_store = next(n for n in g.nodes.values() if n.kind == "store" and n.hbm_boundary.tensor_name == "Y_ptr")
    assert y_store.attrs["ptr_param"] == "Y_ptr"
    assert y_store.attrs["axis_stride_exprs"] == ("stride_xm", "1")

    s_store = next(n for n in g.nodes.values() if n.kind == "store" and n.hbm_boundary.tensor_name == "S_ptr")
    assert s_store.attrs["ptr_param"] == "S_ptr"
    assert s_store.attrs["ptr_scalar_offset"] == "(gl.program_id(0) % n_blocks)"
    assert s_store.attrs["axis_start_exprs"] == ("((gl.program_id(0) // n_blocks) * 32)",)
    assert s_store.attrs["axis_stride_exprs"] == ("stride_sm",)

    clamp = _node_with_ssa(g, "%yc")
    assert clamp.kind == "elem" and clamp.attrs["op"] == "tt.clampf"
    clamp_ops = clamp.attrs["expr_operands"]
    assert len(clamp_ops) == 3
    assert clamp_ops[0][0] == "in"
    assert clamp_ops[1] == ("const", -448.0)
    assert clamp_ops[2] == ("const", 448.0)

    # Chain: load -> abs -> cast -> reduce -> max -> mul -> broadcast -> div -> clamp -> cast -> store Y
    names = [(n.kind, n.attrs.get("ssa"), n.attrs.get("op")) for n in g.nodes.values()]
    assert ("elem", "%abs", "math.absf") in names
    assert ("cast", "%xf", "arith.extf") in names
    assert ("reduce", "%value", None) in names
    assert any(k == "elem" and s == "%amax" for k, s, _ in names)
    assert any(k == "elem" and s == "%scale" for k, s, _ in names)
    assert any(k == "broadcast" and s == "%scale_b" for k, s, _ in names)
    assert any(k == "elem" and s == "%yf" for k, s, _ in names)
    assert ("cast", "%yfp8", "tt.fp_to_fp") in names
    div_n = _node_with_ssa(g, "%yf")
    clamp_in_srcs = {e.src_op for e in g.in_edges(clamp.id)}
    assert clamp_in_srcs == {div_n.id}
    y_store_srcs = {e.src_op for e in g.in_edges(y_store.id)}
    assert y_store_srcs == {_node_with_ssa(g, "%yfp8").id}
    s_store_srcs = {e.src_op for e in g.in_edges(s_store.id)}
    assert s_store_srcs == {_node_with_ssa(g, "%scale").id}


def test_make_range_cmp_select_and_scalar_store():
    ttir = r"""
module {
  tt.func public @layer_norm_mask(%Mean_ptr: !tt.ptr<f32>, %X_ptr: !tt.ptr<f32>, %n_cols: i32) {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %row = tt.get_program_id x : i32
    %row64 = arith.extsi %row : i32 to i64
    %col_offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %mask = tt.splat %n_cols : i32 -> tensor<1024xi32>
    %mask_2 = arith.cmpi slt, %col_offsets, %mask : tensor<1024xi32>
    %xp = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %xptrs = tt.addptr %xp, %col_offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %X_f32 = tt.load %xptrs : tensor<1024x!tt.ptr<f32>>
    %mean_14 = "tt.reduce"(%X_f32) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<1024xf32>) -> f32
    %X_centered = tt.splat %mean_14 : f32 -> tensor<1024xf32>
    %X_centered_15 = arith.subf %X_f32, %X_centered : tensor<1024xf32>
    %X_centered_masked = arith.select %mask_2, %X_centered_15, %cst_0 : tensor<1024xi1>, tensor<1024xf32>
    %var = arith.mulf %X_centered_masked, %X_centered_masked : tensor<1024xf32>
    %var_16 = "tt.reduce"(%var) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<1024xf32>) -> f32
    %row_Mean_ptr = tt.addptr %Mean_ptr, %row64 : !tt.ptr<f32>, i64
    tt.store %row_Mean_ptr, %var_16 : !tt.ptr<f32>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)

    rng = next(n for n in g.nodes.values() if n.attrs.get("op") == "tt.make_range")
    assert rng.shape == (1024,) and rng.dtype == "int32"
    assert rng.attrs["start"] == 0 and rng.attrs["end"] == 1024

    cmp = _node_with_ssa(g, "%mask_2")
    assert cmp.kind == "elem" and cmp.attrs["op"] == "arith.cmpi"
    assert cmp.attrs["predicate"] == "slt"
    assert cmp.shape == (1024,) and cmp.dtype == "bool" and cmp.elem_bits == 1
    assert len(cmp.attrs["expr_operands"]) == 2
    assert any(e.src_op == rng.id for e in g.in_edges(cmp.id))

    sel = _node_with_ssa(g, "%X_centered_masked")
    assert sel.kind == "elem" and sel.attrs["op"] == "arith.select"
    assert sel.shape == (1024,) and sel.dtype == "float32"
    sel_ops = sel.attrs["expr_operands"]
    assert len(sel_ops) == 3 and sel_ops[2] == ("const", 0.0)
    sel_srcs = {e.src_op for e in g.in_edges(sel.id)}
    assert cmp.id in sel_srcs and _node_with_ssa(g, "%X_centered_15").id in sel_srcs

    var_mul = _node_with_ssa(g, "%var")
    var_red = _node_with_ssa(g, "%var_16")
    assert var_red.kind == "reduce" and var_red.shape == ()
    var_red_srcs = [g.nodes[e.src_op].id for e in g.in_edges(var_red.id)]
    assert var_red_srcs == [var_mul.id]

    sc_store = next(n for n in g.nodes.values() if n.kind == "store" and n.attrs.get("is_scalar_store"))
    assert sc_store.shape == () and sc_store.dtype == "float32"
    assert sc_store.hbm_boundary.tensor_name == "Mean_ptr"
    assert sc_store.attrs["ptr_param"] == "Mean_ptr"
    assert sc_store.attrs["ptr_scalar_offset"] == "gl.program_id(0)"
    assert sc_store.attrs["axis_start_exprs"] == ()
    assert sc_store.attrs["axis_stride_exprs"] == ()
    st_ins = g.in_edges(sc_store.id)
    assert len(st_ins) == 1 and st_ins[0].src_op == var_red.id

    # Scalar store (0-D Node, 1-element edge) must remain safe for generic layout solving.
    conflicts, plans = solve_graph_layouts(g, H100_SPEC)
    assert isinstance(conflicts, list) and plans is not None


def test_cross_entropy_like_scalar_phi_loads_casts_and_const_store():
    ttir = r"""
module {
  tt.func public @ce_like(%X_ptr: !tt.ptr<f32>, %Y_ptr: !tt.ptr<i64>, %loss_ptr: !tt.ptr<f32>, %X_stride: i32, %n_cols: i32) {
    %cst = arith.constant 1.44269502 : f32
    %cst_0 = arith.constant dense<1.44269502> : tensor<1024xf32>
    %cst_2 = arith.constant dense<0xFF800000> : tensor<1024xf32>
    %cst_3 = arith.constant 0xFF800000 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %Y_ptr_7 = tt.addptr %Y_ptr, %pid64 : !tt.ptr<i64>, i64
    %y = tt.load %Y_ptr_7 : !tt.ptr<i64>
    %X_stride64 = arith.extsi %X_stride : i32 to i64
    %row_off = arith.muli %pid64, %X_stride64 : i64
    %X_row_ptr = tt.addptr %X_ptr, %row_off : !tt.ptr<f32>, i64
    %ori = tt.load %X_row_ptr : !tt.ptr<f32>
    %d_others:3 = scf.for %i = %c0_i32 to %n_cols step %c1024_i32 iter_args(%m = %cst_3, %d = %cst_5, %d_other = %cst_5) -> (f32, f32, f32) : i32 {
      %X_offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %i_splat = tt.splat %i : i32 -> tensor<1024xi32>
      %X_offsets_44 = arith.addi %i_splat, %X_offsets : tensor<1024xi32>
      %X_offsets_58 = arith.extsi %X_offsets_44 : tensor<1024xi32> to tensor<1024xi64>
      %y_splat = tt.splat %y : i64 -> tensor<1024xi64>
      %neq = arith.cmpi ne, %X_offsets_58, %y_splat : tensor<1024xi64>
      %sel = arith.select %neq, %cst_0, %cst_4 : tensor<1024xi1>, tensor<1024xf32>
      %red = "tt.reduce"(%sel) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %s = arith.addf %a, %b : f32
        tt.reduce.return %s : f32
      }) : (tensor<1024xf32>) -> f32
      %m_new = arith.maxnumf %m, %red : f32
      %d_new = arith.addf %d, %red : f32
      %d_other_new = arith.addf %d_other, %red : f32
      scf.yield %m_new, %d_new, %d_other_new : f32, f32, f32
    } : i32
    %lse = math.log %d_others#1 : f32
    %lse_15 = arith.addf %d_others#0, %lse : f32
    %u = arith.addf %ori, %cst : f32
    %loss_31 = arith.cmpf oeq, %u, %cst : f32
    %loss_33 = arith.subf %u, %cst : f32
    %loss_34 = arith.select %loss_31, %cst, %loss_33 : f32
    %loss_35 = arith.addf %loss_34, %lse_15 : f32
    %loss_ptr_11 = tt.addptr %loss_ptr, %pid64 : !tt.ptr<f32>, i64
    tt.store %loss_ptr_11, %loss_35 : !tt.ptr<f32>
    %out_splat = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %out_ptrs = tt.addptr %out_splat, %out_offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_ptrs, %cst_4 : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)

    # Scalar float loop-carried iter_args become scalar phi nodes with back edges.
    phis = [n for n in g.nodes.values() if n.kind == "phi"]
    assert len(phis) == 3
    by_iter = {n.attrs["iter_ssa"]: n for n in phis}
    assert by_iter["%m"].shape == () and by_iter["%m"].dtype == "float32"
    assert by_iter["%m"].attrs["const_init"] is True
    assert by_iter["%m"].attrs["init_val"] == float("-inf")
    assert by_iter["%d"].attrs["init_val"] == 0.0
    for pnode in phis:
        assert pnode.attrs["loop_id"] == 0
        back = [e for e in g.in_edges(pnode.id) if e.dst_port == "back"]
        assert len(back) == 1 and back[0].is_loop_carried is True

    # Scalar raw loads.
    scalar_loads = {n.attrs["ssa"]: n for n in g.nodes.values() if n.attrs.get("is_scalar_load")}
    assert set(scalar_loads.keys()) == {"%y", "%ori"}
    ly = scalar_loads["%y"]
    assert ly.kind == "load" and ly.shape == () and ly.dtype == "int64"
    assert ly.attrs["ptr_param"] == "Y_ptr"
    assert ly.attrs["ptr_scalar_offset"] == "gl.program_id(0)"
    assert ly.attrs["axis_start_exprs"] == () and ly.attrs["axis_stride_exprs"] == ()
    lori = scalar_loads["%ori"]
    assert lori.shape == () and lori.dtype == "float32"
    assert lori.attrs["ptr_param"] == "X_ptr"
    assert lori.attrs["ptr_scalar_offset"] == "(gl.program_id(0) * X_stride)"

    # Tensor integer cast feeding cmpi, and splat of scalar load as scalar edge.
    ext_cast = _node_with_ssa(g, "%X_offsets_58")
    assert ext_cast.kind == "cast" and ext_cast.attrs["op"] == "arith.extsi"
    assert ext_cast.shape == (1024,) and ext_cast.dtype == "int64"
    assert len(g.in_edges(ext_cast.id)) == 1
    neq = _node_with_ssa(g, "%neq")
    assert neq.kind == "elem" and neq.attrs["op"] == "arith.cmpi"
    assert neq.attrs["predicate"] == "ne" and neq.dtype == "bool" and neq.elem_bits == 1
    neq_srcs = {e.src_op for e in g.in_edges(neq.id)}
    assert ext_cast.id in neq_srcs and ly.id in neq_srcs

    tsel = _node_with_ssa(g, "%sel")
    assert tsel.attrs["op"] == "arith.select" and tsel.shape == (1024,)
    assert [k for k, _ in tsel.attrs["expr_operands"]] == ["in", "const", "const"]
    assert {e.src_op for e in g.in_edges(tsel.id)} == {neq.id}
    red = _node_with_ssa(g, "%red")
    assert [e.src_op for e in g.in_edges(red.id)] == [tsel.id]

    # Scalar comparison + select nodes.
    scmp = _node_with_ssa(g, "%loss_31")
    assert scmp.kind == "elem" and scmp.attrs["op"] == "arith.cmpf"
    assert scmp.attrs["predicate"] == "oeq" and scmp.shape == () and scmp.dtype == "bool"
    ssel = _node_with_ssa(g, "%loss_34")
    assert ssel.kind == "elem" and ssel.attrs["op"] == "arith.select" and ssel.shape == ()
    assert len(ssel.attrs["expr_operands"]) == 3
    assert any(e.src_op == scmp.id for e in g.in_edges(ssel.id))

    # Scalar store to loss_ptr and tensor store of uniform dense constant.
    sc_store = next(n for n in g.nodes.values() if n.kind == "store" and n.attrs.get("is_scalar_store"))
    assert sc_store.shape == () and sc_store.attrs["ptr_param"] == "loss_ptr"
    assert sc_store.attrs["ptr_scalar_offset"] == "gl.program_id(0)"
    assert any(e.src_op == _node_with_ssa(g, "%loss_35").id for e in g.in_edges(sc_store.id))
    const_store = next(n for n in g.nodes.values() if n.kind == "store" and not n.attrs.get("is_scalar_store"))
    assert const_store.attrs.get("store_const") == 0.0
    assert all(e.src_op != _node_with_ssa(g, "%sel").id for e in g.in_edges(const_store.id))


def test_sequential_loops_reusing_ssa_names_are_scope_isolated():
    ttir = r"""
module {
  tt.func public @two_loops(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32) {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    scf.for %i = %c0 to %N step %c64 : i32 {
      %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %i_splat = tt.splat %i : i32 -> tensor<1024xi32>
      %add = arith.addi %i_splat, %offs : tensor<1024xi32>
      %cmp = arith.cmpi slt, %add, %add : tensor<1024xi32>
      %sel = arith.select %cmp, %cst, %cst : tensor<1024xi1>, tensor<1024xf32>
      %xp = tt.splat %X : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %xptrs = tt.addptr %xp, %add : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %x = tt.load %xptrs, %cmp : tensor<1024x!tt.ptr<f32>>
      %z = arith.addf %x, %sel : tensor<1024xf32>
      %yp = tt.splat %Y : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %yptrs = tt.addptr %yp, %add : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      tt.store %yptrs, %z : tensor<1024x!tt.ptr<f32>>
    }
    scf.for %i = %c0 to %N step %c64 : i32 {
      %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %i_splat = tt.splat %i : i32 -> tensor<1024xi32>
      %add = arith.addi %i_splat, %offs : tensor<1024xi32>
      %cmp = arith.cmpi slt, %add, %add : tensor<1024xi32>
      %sel = arith.select %cmp, %cst, %cst : tensor<1024xi1>, tensor<1024xf32>
      %xp = tt.splat %X : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %xptrs = tt.addptr %xp, %add : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %x = tt.load %xptrs, %cmp : tensor<1024x!tt.ptr<f32>>
      %z = arith.addf %x, %sel : tensor<1024xf32>
      %yp = tt.splat %Y : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %yptrs = tt.addptr %yp, %add : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      tt.store %yptrs, %z : tensor<1024x!tt.ptr<f32>>
    }
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)

    ranges = [n for n in g.nodes.values() if n.attrs.get("op") == "tt.make_range"]
    assert len(ranges) == 2
    assert sorted(n.loop_id for n in ranges) == [0, 1]
    assert len({n.id for n in ranges}) == 2

    adds = [n for n in g.nodes.values() if n.attrs.get("op") == "arith.addi"]
    assert len(adds) == 2 and sorted(n.loop_id for n in adds) == [0, 1]
    for add in adds:
        src_ids = {e.src_op for e in g.in_edges(add.id)}
        assert len(src_ids) == 1
        rng = g.nodes[next(iter(src_ids))]
        assert rng.attrs.get("op") == "tt.make_range" and rng.loop_id == add.loop_id
        consts = [str(v) for k, v in add.attrs["expr_operands"] if k == "const"]
        assert any(f"k_{add.loop_id}" in c for c in consts)

    cmps = [n for n in g.nodes.values() if n.attrs.get("op") == "arith.cmpi"]
    assert len(cmps) == 2 and sorted(n.loop_id for n in cmps) == [0, 1]
    for cmp in cmps:
        src_ids = {e.src_op for e in g.in_edges(cmp.id)}
        assert len(src_ids) == 1
        add_src = g.nodes[next(iter(src_ids))]
        assert add_src.attrs.get("op") == "arith.addi" and add_src.loop_id == cmp.loop_id

    for e in g.edges.values():
        s, d = g.nodes[e.src_op], g.nodes[e.dst_op]
        if s.loop_id is not None and d.loop_id is not None:
            assert s.loop_id == d.loop_id


def test_cf_cond_br_skips_simple_early_return_block():
    ttir = r"""
module {
  tt.func public @cond_branch_kernel(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32, %ignore: i32) {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %cond = arith.cmpi eq, %ignore, %c0 : i32
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    scf.for %i = %c0 to %N step %c64 : i32 {
      %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %xs = tt.splat %X : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %xp = tt.addptr %xs, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      tt.store %xp, %cst : tensor<1024x!tt.ptr<f32>>
    }
    tt.return
  ^bb2:
    scf.for %i = %c0 to %N step %c64 : i32 {
      %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %ys = tt.splat %Y : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %yp = tt.addptr %ys, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      tt.store %yp, %cst : tensor<1024x!tt.ptr<f32>>
    }
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    assert g.attrs.get("skipped_conditional_blocks") == ["^bb1"]
    assert len(g.loops) == 1
    stores = [n for n in g.nodes.values() if n.kind == "store"]
    assert len(stores) == 1
    assert stores[0].hbm_boundary.tensor_name == "Y"
    assert stores[0].loop_id == 0
    assert all(n.hbm_boundary.tensor_name != "X" for n in g.nodes.values() if n.kind == "store")


def test_reduce_over_loop_result_ssa_with_hash_index():
    ttir = r"""
module {
  tt.func public @sum_scale_like(%inp: !tt.ptr<f32>, %out: !tt.ptr<f32>, %mean: !tt.ptr<f32>, %N: i32) {
    %c0 = arith.constant 0 : i32
    %c128 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32>
    %mid:2 = scf.for %off = %c0 to %N step %c128 iter_args(%mid_sum = %cst, %mid_wgt_1 = %cst) -> (tensor<128xf32>, tensor<128xf32>) : i32 {
      %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
      %inp_sp = tt.splat %inp : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
      %p = tt.addptr %inp_sp, %offs : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
      %v = tt.load %p : tensor<128x!tt.ptr<f32>>
      %mid_sum_6 = arith.addf %mid_sum, %v : tensor<128xf32>
      %mid_wgt_8 = arith.addf %mid_wgt_1, %v : tensor<128xf32>
      scf.yield %mid_sum_6, %mid_wgt_8 : tensor<128xf32>, tensor<128xf32>
    } : i32
    %out_val = "tt.reduce"(%mid#0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128xf32>) -> f32
    %scale_val = "tt.reduce"(%mid#1) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128xf32>) -> f32
    tt.store %mean, %scale_val : !tt.ptr<f32>
    %div = arith.divf %out_val, %scale_val : f32
    tt.store %out, %div : !tt.ptr<f32>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    out_val = _node_with_ssa(g, "%out_val")
    scale_val = _node_with_ssa(g, "%scale_val")
    for rn in (out_val, scale_val):
        assert rn.kind == "reduce" and rn.shape == () and rn.dtype == "float32"
        ins = g.in_edges(rn.id)
        assert len(ins) == 1
        assert g.nodes[ins[0].src_op].attrs.get("op") == "arith.addf"
    stores = {n.hbm_boundary.tensor_name: n for n in g.nodes.values() if n.kind == "store"}
    assert {e.src_op for e in g.in_edges(stores["mean"].id)} == {scale_val.id}
    div = _node_with_ssa(g, "%div")
    assert {e.src_op for e in g.in_edges(div.id)} == {out_val.id, scale_val.id}
    assert {e.src_op for e in g.in_edges(stores["out"].id)} == {div.id}


def test_bool_constants_scalar_cmp_and_lazy_bool_ops():
    ttir = r"""
module {
  tt.func public @bool_mask_kernel(%X_ptr: !tt.ptr<i64>, %Y_ptr: !tt.ptr<f32>, %ignore: i32) {
    %c1_i64 = arith.constant 1 : i64
    %ignore_mask = arith.constant dense<true> : tensor<1xi1>
    %pid_d = tt.get_program_id x : i32
    %pid_d_1 = arith.extsi %pid_d : i32 to i64
    %tgt_mask = arith.cmpi slt, %pid_d_1, %c1_i64 : i64
    %tgt_mask_5 = tt.splat %tgt_mask : i1 -> tensor<1xi1>
    %xp = tt.splat %X_ptr : !tt.ptr<i64> -> tensor<1x!tt.ptr<i64>>
    %tgt_6 = tt.load %xp, %tgt_mask_5 : tensor<1x!tt.ptr<i64>>
    %ignore_mask_7 = arith.extsi %ignore : i32 to i64
    %ignore_mask_8 = tt.splat %ignore_mask_7 : i64 -> tensor<1xi64>
    %ignore_mask_9 = arith.cmpi eq, %tgt_6, %ignore_mask_8 : tensor<1xi64>
    %ignore_mask_10 = arith.xori %ignore_mask_9, %ignore_mask : tensor<1xi1>
    %ignore_mask_11 = arith.andi %ignore_mask_10, %tgt_mask_5 : tensor<1xi1>
    %mask_f = arith.uitofp %ignore_mask_11 : tensor<1xi1> to tensor<1xf32>
    %yp = tt.splat %Y_ptr : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %yp, %mask_f, %tgt_mask_5 : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    xori = _node_with_ssa(g, "%ignore_mask_10")
    assert xori.attrs.get("op") == "arith.xori" and xori.dtype == "bool"
    assert xori.attrs["expr_operands"][1] == ("const", True)
    andi = _node_with_ssa(g, "%ignore_mask_11")
    assert andi.attrs.get("op") == "arith.andi" and andi.dtype == "bool"
    and_consts = [str(v) for k, v in andi.attrs["expr_operands"] if k == "const"]
    assert any("gl.program_id(0)" in c and "<" in c for c in and_consts)
    cast_n = _node_with_ssa(g, "%mask_f")
    assert cast_n.kind == "cast" and cast_n.attrs.get("op") == "arith.uitofp"
    assert cast_n.dtype == "float32" and cast_n.shape == (1,)
    assert {e.src_op for e in g.in_edges(cast_n.id)} == {andi.id}
    store_n = next(n for n in g.nodes.values() if n.kind == "store")
    assert {e.src_op for e in g.in_edges(store_n.id)} == {cast_n.id}


def test_scalar_min_si_loop_bound_expression():
    ttir = r"""
module {
  tt.func public @minmax_loop_bound(%N: i32, %LIM: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ub0 = arith.minsi %N, %LIM : i32
    %ub = arith.maxsi %ub0, %c0 : i32
    scf.for %i = %c0 to %ub step %c1 : i32 {
      scf.yield
    } : i32
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    assert len(g.loops) == 1
    ub_expr = g.attrs["loop_bounds"][0]["ub_expr"]
    assert "gl.maximum(gl.minimum(N, LIM), 0)" in ub_expr


def test_mask_attrs_and_lazy_expand_broadcast_chain():
    ttir = r"""
module {
  tt.func public @mask_chain(%X_ptr: !tt.ptr<f32>, %Lim_ptr: !tt.ptr<i32>, %start: i32) {
    %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %off_k = tt.expand_dims %offs {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %k = tt.splat %start : i32 -> tensor<1x128xi32>
    %k_55 = arith.addi %k, %off_k : tensor<1x128xi32>
    %lim_scalar = tt.load %Lim_ptr : !tt.ptr<i32>
    %lim = tt.splat %lim_scalar : i32 -> tensor<1x128xi32>
    %k_57 = arith.cmpi slt, %k_55, %lim : tensor<1x128xi32>
    %k_58 = tt.broadcast %k_57 : tensor<1x128xi1> -> tensor<64x128xi1>
    %other = arith.constant dense<0xFF800000> : tensor<64x128xf32>
    %ptrs = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %ld = tt.load %ptrs, %k_58, %other : tensor<64x128x!tt.ptr<f32>>
    tt.store %ptrs, %ld, %k_58 : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)

    rng = next(n for n in g.nodes.values() if n.attrs.get("op") == "tt.make_range")
    off_k = _node_with_ssa(g, "%off_k")
    assert off_k.kind == "broadcast" and off_k.shape == (1, 128)
    assert off_k.attrs["expanded_axis"] == 0 and off_k.attrs["src_shape"] == (128,)
    assert {e.src_op for e in g.in_edges(off_k.id)} == {rng.id}

    add = _node_with_ssa(g, "%k_55")
    assert add.attrs.get("op") == "arith.addi" and add.shape == (1, 128)
    assert [k for k, _ in add.attrs["expr_operands"]] == ["const", "in"]
    assert {e.src_op for e in g.in_edges(add.id)} == {off_k.id}

    lim_scalar = next(n for n in g.nodes.values() if n.attrs.get("is_scalar_load"))
    assert lim_scalar.shape == () and lim_scalar.dtype == "int32"
    cmp_n = _node_with_ssa(g, "%k_57")
    assert cmp_n.attrs.get("op") == "arith.cmpi" and cmp_n.shape == (1, 128)
    assert [k for k, _ in cmp_n.attrs["expr_operands"]] == ["in", "in"]
    assert {e.src_op for e in g.in_edges(cmp_n.id)} == {add.id, lim_scalar.id}

    bcast = _node_with_ssa(g, "%k_58")
    assert bcast.kind == "broadcast" and bcast.shape == (64, 128)
    assert bcast.attrs.get("expanded_axis") is None
    assert bcast.attrs.get("src_shape") == (1, 128)
    assert {e.src_op for e in g.in_edges(bcast.id)} == {cmp_n.id}

    ld = next(n for n in g.nodes.values() if n.kind == "load" and n.shape == (64, 128))
    assert ld.attrs.get("mask_node") == bcast.id
    assert ld.attrs.get("mask_other") == float("-inf")
    assert ld.hbm_boundary.has_mask is True

    st = next(n for n in g.nodes.values() if n.kind == "store")
    assert st.attrs.get("mask_node") == bcast.id
    assert st.hbm_boundary.has_mask is True


def test_atomic_rmw_reduces_to_store_with_atomic_op():
    ttir = r"""
module {
  tt.func public @atomic_sum(%input_ptr: !tt.ptr<f32>, %output_ptr: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
    %in_s = tt.splat %input_ptr : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    %in_p = tt.addptr %in_s, %offs : tensor<1x!tt.ptr<f32>>, tensor<1xi32>
    %x = tt.load %in_p : tensor<1x!tt.ptr<f32>>
    %output = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<1xf32>) -> f32
    %0 = tt.splat %output_ptr : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    %1 = tt.splat %output : f32 -> tensor<1xf32>
    %2 = tt.atomic_rmw fadd, acq_rel, gpu, %0, %1 : (tensor<1x!tt.ptr<f32>>, tensor<1xf32>) -> tensor<1xf32>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    red = _node_with_ssa(g, "%output")
    atomic_stores = [n for n in g.nodes.values() if n.kind == "store" and n.attrs.get("atomic_op")]
    assert len(atomic_stores) == 1
    st = atomic_stores[0]
    assert st.attrs["atomic_op"] == "add"
    assert st.attrs["ssa"] == "%2"
    assert st.attrs["ptr_param"] == "output_ptr"
    assert st.attrs["ptr_scalar_offset"] == "0"
    assert st.attrs["axis_start_exprs"] == ("0",)
    assert st.attrs["axis_stride_exprs"] == ("1",)
    assert st.attrs["elem_strides"] == (1,)
    assert st.shape == (1,) and st.dtype == "float32"
    assert st.hbm_boundary.tensor_name == "output_ptr"
    assert st.hbm_boundary.mutability == "output_abi"
    assert st.hbm_boundary.valid_shape == (1,)
    assert {e.src_op for e in g.in_edges(st.id)} == {red.id}
    assert red.kind == "reduce" and red.shape == ()


def test_raw_1d_row_load_axis_start_expr():
    ttir = r"""
module {
  tt.func public @row_kernel(%X_ptr: !tt.ptr<f16>, %X_row_stride: i32) {
    %row = tt.get_program_id x : i32
    %row64 = arith.extsi %row : i32 to i64
    %stride64 = arith.extsi %X_row_stride : i32 to i64
    %base_off = arith.muli %row64, %stride64 : i64
    %base = tt.addptr %X_ptr, %base_off : !tt.ptr<f16>, i64
    %sp = tt.splat %base : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %ptrs = tt.addptr %sp, %offs : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %x = tt.load %ptrs : tensor<1024x!tt.ptr<f16>>
    tt.return
  }
}
"""
    g = extract_ttir_graph(ttir, arch=H100_SPEC)
    ld = next(n for n in g.nodes.values() if n.kind == "load")
    assert ld.attrs["ptr_param"] == "X_ptr"
    assert ld.attrs["ptr_scalar_offset"] == "0"
    assert ld.attrs["axis_start_exprs"] == ("(gl.program_id(0) * X_row_stride)",)
    assert ld.attrs["axis_stride_exprs"] == ("1",)
    assert ld.attrs["ptr_base_expr"] == "(gl.program_id(0) * X_row_stride)"
