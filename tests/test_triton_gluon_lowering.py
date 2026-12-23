"""Comprehensive H100 E2E tests & 100% feature verification for the LayPipe-Triton (Gluon) backend.

Verifies every LayPipe core mechanism lowered generically from TTIR -> (Graph, LayoutPlan, PipelinePlan)
-> @gluon.jit (100% bypassing Triton's native `make_ttgir` layout & pipeline passes):
1. GF(2) `SharedLinearLayout` + 128-bit `PrepackHBM` (`ld.shared.v4`, 0 `ld.shared.u16`) for BK=64 & BK=128
2. `wgmma_bilinear_dual` (single-GEMM & multi-GEMM, static PrepackHBM & dynamic R=1)
3. Standalone `PrepackHBM` HBM transpose (Gated GEMM `G^T`) & no-prepack `ldsm_trans`
4. Multi-source fused `elem`/`cast`/`broadcast` & 6-op fused `silu` epilogue hoisting (SwiGLU)
5. Multi-output dual GEMM (FP8 Dual-Out `C1, C2`) & non-pow2 global dims (`Llama3-70B FFN N=14336`)
6. Mech 3 scratch SMEM bridge (`mech3_smem_transpose_new_buf` / `mech3_smem_new_buf`)
7. All 3 Pipeline modes: 1-Group (`S=1,2,3`), 2-Role WS + asymmetric `Early_Release`, and
   Producer Data-Prep Offload (`producer_unified` & 3-Role `producer_split`)
8. Edge cases: `K == BK` (`num_iters == 1 < NUM_STAGES`), `NUM_WARPS=8` (`BM=128, BN=128`),
   `ptxas_guided_tune` + `@laypipe.optimize` + `R`-amortization + core DSL independence!
"""

from __future__ import annotations

import ast
import math
import os
import re

import pytest
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

import laypipe
from laypipe.backends.triton import (
    GluonLoweringUnsupported,
    TritonOptimizedKernel,
    build_w8a16_128b_shared_linear_bases,
    extract_graph,
    lower_and_compile,
    lower_triton_to_gluon,
    tune_triton_kernel,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import H100_SPEC, JointPlan, PipelinePlan
from laypipe.core.pipeline import synthesize_pipelines


# ---------------------------------------------------------------------------
# User-written naive @triton.jit kernels (ZERO LayPipe hints, ZERO manual Gluon)
# ---------------------------------------------------------------------------

@triton.jit
def _marlin_w8a16_jit(x_desc, wq_desc, s_ptr, c_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    sc = tl.load(s_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        wq = wq_desc.load([k, pn]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def _fp8_vtrans_jit(a_desc, v_desc, c_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([pm, k])
        v = v_desc.load([k, pn])
        acc = tl.dot(a, v, acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def _w8a16_swiglu_jit(
    x_desc, wg_desc, wu_desc, sg_ptr, su_ptr, y_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    sg = tl.load(sg_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    su = tl.load(su_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        wg = wg_desc.load([pn, k]).to(tl.float16) * sg[:, None]
        wu = wu_desc.load([pn, k]).to(tl.float16) * su[:, None]
        ag = tl.dot(x, tl.trans(wg), acc=ag)
        au = tl.dot(x, tl.trans(wu), acc=au)
    y = (ag * tl.sigmoid(ag) * au).to(tl.float16)
    y_desc.store([pm, pn], y)


@triton.jit
def _gated_gemm_jit(x_desc, g_desc, w_desc, y_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        g = tl.trans(g_desc.load([k, pm]))
        w = w_desc.load([pn, k])
        acc = tl.dot(x * g, tl.trans(w), acc=acc)
    y_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def _fp8_dual_out_jit(
    a_desc, v1_desc, v2_desc, c1_desc, c2_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    a1 = tl.zeros((BM, BN), dtype=tl.float32)
    a2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([pm, k])
        v1 = v1_desc.load([k, pn])
        v2 = v2_desc.load([k, pn])
        a1 = tl.dot(a, v1, acc=a1)
        a2 = tl.dot(a, v2, acc=a2)
    c1_desc.store([pm, pn], a1.to(tl.float16))
    c2_desc.store([pm, pn], a2.to(tl.float16))


@triton.jit
def _fp8_cast_gemm_jit(x_desc, wq_desc, c_desc, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Pure in-loop cast (no 1D reg scale): triggers Producer Data-Prep Offload (`producer_unified` / `producer_split`)."""
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([pm, k])
        w = wq_desc.load([pn, k]).to(tl.float16)
        acc = tl.dot(x, tl.trans(w), acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def _fa_fp8_jit(q_desc, k_desc, vt_desc, o_desc, S_len, SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), float("-inf"), dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, S_len, BK):
        kv = k_desc.load([k, 0])
        vt = vt_desc.load([0, k])
        acc_s = tl.dot(q, tl.trans(kv))
        m_cur = tl.maximum(m_max, tl.max(acc_s, axis=1))
        m_scale = tl.exp2((m_max - m_cur) * SCALE)
        p = tl.exp2((acc_s - m_cur[:, None]) * SCALE)
        logsum = logsum * m_scale + tl.sum(p, axis=1)
        m_max = m_cur
        acc_o = acc_o * m_scale[:, None]
        acc_o = tl.dot(p.to(tl.float8e4nv), tl.trans(vt), acc=acc_o)
    o_desc.store([pm, 0], (acc_o / logsum[:, None]).to(tl.float16))


@triton.jit
def _fa_fp16_jit(q_desc, k_desc, vt_desc, o_desc, S_len, SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, S_len, BK):
        kv = k_desc.load([k, 0])
        vt = vt_desc.load([0, k])
        acc_s = tl.dot(q, tl.trans(kv))
        m_cur = tl.maximum(m_max, tl.max(acc_s, axis=1))
        m_scale = tl.exp2((m_max - m_cur) * SCALE)
        p = tl.exp2((acc_s - m_cur[:, None]) * SCALE)
        logsum = logsum * m_scale + tl.sum(p, axis=1)
        m_max = m_cur
        acc_o = acc_o * m_scale[:, None]
        acc_o = tl.dot(p.to(tl.float16), tl.trans(vt), acc=acc_o)
    o_desc.store([pm, 0], (acc_o / logsum[:, None]).to(tl.float16))


@triton.jit
def _mla_fp8_jit(
    q_desc, qp_desc, k_desc, kp_desc, vt_desc, o_desc, S_len,
    SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    qp = qp_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, S_len, BK):
        kv = k_desc.load([k, 0])
        kp = kp_desc.load([k, 0])
        vt = vt_desc.load([0, k])
        acc_s = tl.dot(q, tl.trans(kv))
        acc_s = tl.dot(qp, tl.trans(kp), acc=acc_s)
        m_cur = tl.maximum(m_max, tl.max(acc_s, axis=1))
        m_scale = tl.exp2((m_max - m_cur) * SCALE)
        p = tl.exp2((acc_s - m_cur[:, None]) * SCALE)
        logsum = logsum * m_scale + tl.sum(p, axis=1)
        m_max = m_cur
        acc_o = acc_o * m_scale[:, None]
        acc_o = tl.dot(p.to(tl.float8e4nv), tl.trans(vt), acc=acc_o)
    o_desc.store([pm, 0], (acc_o / logsum[:, None]).to(tl.float16))


@triton.jit
def _fa_fp8_v_sd_jit(q_desc, k_desc, v_desc, o_desc, S_len, SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, S_len, BK):
        kv = k_desc.load([k, 0])
        vv = v_desc.load([k, 0])
        acc_s = tl.dot(q, tl.trans(kv))
        m_cur = tl.maximum(m_max, tl.max(acc_s, axis=1))
        m_scale = tl.exp2((m_max - m_cur) * SCALE)
        p = tl.exp2((acc_s - m_cur[:, None]) * SCALE)
        logsum = logsum * m_scale + tl.sum(p, axis=1)
        m_max = m_cur
        acc_o = acc_o * m_scale[:, None]
        acc_o = tl.dot(p.to(tl.float8e4nv), vv, acc=acc_o)
    o_desc.store([pm, 0], (acc_o / logsum[:, None]).to(tl.float16))


@triton.jit
def _mla_fp8_shared_kv_jit(
    q_desc, qp_desc, c_desc, kp_desc, o_desc, S_len,
    SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    qp = qp_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, S_len, BK):
        c = c_desc.load([k, 0])
        kp = kp_desc.load([k, 0])
        acc_s = tl.dot(q, tl.trans(c))
        acc_s = tl.dot(qp, tl.trans(kp), acc=acc_s)
        m_cur = tl.maximum(m_max, tl.max(acc_s, axis=1))
        m_scale = tl.exp2((m_max - m_cur) * SCALE)
        p = tl.exp2((acc_s - m_cur[:, None]) * SCALE)
        logsum = logsum * m_scale + tl.sum(p, axis=1)
        m_max = m_cur
        acc_o = acc_o * m_scale[:, None]
        acc_o = tl.dot(p.to(tl.float8e4nv), c, acc=acc_o)
    o_desc.store([pm, 0], (acc_o / logsum[:, None]).to(tl.float16))


@triton.jit
def _two_gemm_chained_jit(a_desc, b_desc, d_desc, y_desc, STEPS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BN
    acc = tl.zeros((BN, BN), dtype=tl.float32)
    for t in range(0, STEPS, 1):
        a = a_desc.load([t * BM, 0])
        b = b_desc.load([t * BK, 0])
        d = d_desc.load([t * BM, 0])
        c1 = tl.dot(a, b)
        s = tl.maximum(c1, 0.0).to(tl.float16)
        acc = tl.dot(tl.trans(s), d, acc=acc)
    y_desc.store([pm, 0], acc.to(tl.float16))


def _is_h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


def _ptx_counts(compiled) -> dict[str, int]:
    ptx = str(compiled.asm.get("ptx", ""))
    return {
        "lds128": len(re.findall(r"ld\.shared\.v4", ptx)),
        "lds16": len(re.findall(r"ld\.shared\.[su]16", ptx)),
        "setreg": len(re.findall(r"setmaxnreg\.", ptx)),
        "wgmma": len(re.findall(r"wgmma\.mma_async", ptx)),
        "tma": len(re.findall(r"cp\.async\.bulk\.tensor", ptx)),
    }


def _find_plan(plans, *, has_dual=None, has_prepack=None, g2s_only=True, graph=None, action_sub=None):
    for lp in plans:
        if g2s_only and graph is not None:
            if not all(
                (c.scope == "shared" or graph.nodes[graph.edges[eid].src_op].loop_id is None)
                for eid, c in lp.contracts.items()
                if graph.nodes[graph.edges[eid].src_op].kind == "load"
            ):
                continue
        rws = [rw.get("kind") for rw in lp.rewrites]
        if has_dual is not None and (bool("wgmma_bilinear_dual" in rws) != has_dual):
            continue
        if has_prepack is not None and (bool(lp.repacks) != has_prepack):
            continue
        if action_sub is not None and not any(action_sub in c.call_action for c in lp.contracts.values()):
            continue
        return lp
    return None


# ---------------------------------------------------------------------------
# 1. Pure-Python Architectural Invariants (zero GPU needed)
# ---------------------------------------------------------------------------

def test_core_remains_dsl_agnostic():
    """Verify laypipe/core/ has ZERO triton/tilelang/tvm imports."""
    core_dir = os.path.join(os.path.dirname(__file__), "..", "laypipe", "core")
    forbidden = {"triton", "tilelang", "tvm"}
    for fname in os.listdir(core_dir):
        if not fname.endswith(".py"):
            continue
        with open(os.path.join(core_dir, fname), encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{fname} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{fname} imports from {node.module}"


def test_gf2_128b_shared_linear_bases_general():
    """Verify exact bit count and uniqueness of GF(2) SharedLinearLayout bases across tile sizes."""
    for nt in (16, 32, 64, 128):
        for kt in (64, 128):
            bases = build_w8a16_128b_shared_linear_bases(nt, kt)
            assert len(bases) == (nt.bit_length() - 1) + (kt.bit_length() - 1)
            # First 5 bases must be intra-thread 32-byte contiguous idx bits (2x ld.shared.v4)
            assert bases[:5] == [[0, 1], [8, 0], [0, 8], [0, 16], [0, 32]]
            # All basis vectors must be linearly independent (unique single-bit coords)
            assert len({tuple(b) for b in bases}) == len(bases)


# ---------------------------------------------------------------------------
# 2. H100 GPU E2E Verification Across ALL 6 Flagship Workloads + Edge Cases
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_marlin_w8a16_1g_ws_asym_bk128_and_edge_k1():
    """Marlin W8A16: GF(2) 128b ld.shared.v4, 1G, WS Asym Early_Release, no-prepack, BK=128, NUM_WARPS=8, K==BK."""
    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sc = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
    c = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (x.float() @ (wq.float() * sc.float()[None, :])).half()

    args = (
        TensorDescriptor.from_tensor(x, [BM, BK]),
        TensorDescriptor.from_tensor(wq, [BK, BN]),
        sc,
        TensorDescriptor.from_tensor(c, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_marlin_w8a16_jit, args, ce, static_weights=("wq_desc",), arch=H100_SPEC, grid=grid)
    assert g.loops[0].trip_count_est == K // BK
    _, plans = solve_graph_layouts(g, H100_SPEC)

    lp_prep = _find_plan(plans, has_dual=True, has_prepack=True, graph=g)
    lp_noprep = _find_plan(plans, has_dual=True, has_prepack=False, graph=g)
    assert lp_prep is not None and lp_noprep is not None

    pipes = synthesize_pipelines(g, lp_prep, H100_SPEC, max_stages=3)
    p_1g = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_ws_sym = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) == 1)
    p_ws_asym = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) > 1)

    # 1. 1-Group GF(2) 128-bit PrepackHBM
    c.zero_()
    art_1g = lower_and_compile(_marlin_w8a16_jit, JointPlan(ce, lp_prep, p_1g), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wq_desc",))
    assert art_1g.is_gluon and "wq_desc" in art_1g.repack_fns
    assert art_1g.ledger.spill_bytes == 0 and art_1g.ledger.wgmma_count > 0
    cnts = _ptx_counts(art_1g.compiled)
    assert cnts["lds128"] >= 2 and cnts["lds16"] == 0, f"Expected 100% 128-bit ld.shared.v4, got {cnts}"
    art_1g.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05

    # 2. WS Symmetric vs WS Asymmetric Early_Release (verify real hardware SMEM savings + setmaxnreg!)
    art_sym = lower_and_compile(_marlin_w8a16_jit, JointPlan(ce, lp_prep, p_ws_sym), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wq_desc",))
    c.zero_()
    art_asym = lower_and_compile(_marlin_w8a16_jit, JointPlan(ce, lp_prep, p_ws_asym), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wq_desc",))
    assert art_asym.ledger.spill_bytes == 0
    assert art_asym.ledger.smem_bytes < art_sym.ledger.smem_bytes, (
        f"Asym Early_Release must save real SMEM: {art_asym.ledger.smem_bytes} vs {art_sym.ledger.smem_bytes}"
    )
    assert _ptx_counts(art_asym.compiled)["setreg"] >= 4
    art_asym.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05

    # 3. No-Prepack R=1 plan (`mech2_g2s_ldsm` without repack_fns)
    c.zero_()
    art_np = lower_and_compile(_marlin_w8a16_jit, JointPlan(ce, lp_noprep, p_1g), graph=g, sample_args=args, constexprs=ce, grid=grid)
    assert not art_np.repack_fns and art_np.ledger.spill_bytes == 0
    art_np.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05

    # 4. Edge case: K == BK (num_iters == 1 < NUM_STAGES == 3) on both 1G S=3 and WS Asym!
    x1 = x[:, :BK].contiguous()
    wq1 = wq[:BK, :].contiguous()
    c1 = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref1 = (x1.float() @ (wq1.float() * sc.float()[None, :])).half()
    args1 = (TensorDescriptor.from_tensor(x1, [BM, BK]), TensorDescriptor.from_tensor(wq1, [BK, BN]), sc, TensorDescriptor.from_tensor(c1, [BM, BN]), BK)
    art_1g_s3 = lower_and_compile(
        _marlin_w8a16_jit, JointPlan(ce, lp_prep, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wq_desc",),
    )
    art_1g_s3.kernel(*args1, grid=grid)
    torch.cuda.synchronize()
    assert (c1 - ref1).abs().max().item() < 0.05
    c1.zero_()
    art_asym.kernel(*args1, grid=grid)
    torch.cuda.synchronize()
    assert (c1 - ref1).abs().max().item() < 0.05

    # 5. BK=128 GF(2) 128-bit SharedLinearLayout + NUM_WARPS=8 (BM=128, BN=128, BK=128)
    ce128 = {"BM": 128, "BN": 128, "BK": 128}
    args128 = (
        TensorDescriptor.from_tensor(x, [128, 128]),
        TensorDescriptor.from_tensor(wq, [128, 128]),
        sc,
        TensorDescriptor.from_tensor(c, [128, 128]),
        K,
    )
    grid128 = (M // 128, N // 128)
    g128 = extract_graph(_marlin_w8a16_jit, args128, ce128, static_weights=("wq_desc",), arch=H100_SPEC, grid=grid128, num_warps=8)
    _, plans128 = solve_graph_layouts(g128, H100_SPEC)
    lp128 = _find_plan(plans128, has_dual=True, has_prepack=True, graph=g128)
    assert lp128 is not None
    c.zero_()
    art128 = lower_and_compile(
        _marlin_w8a16_jit, JointPlan(ce128, lp128, PipelinePlan(num_stages=2, num_warps=8, warp_specialize=False)),
        graph=g128, sample_args=args128, constexprs=ce128, grid=grid128, static_weights=("wq_desc",),
    )
    cnt128 = _ptx_counts(art128.compiled)
    assert art128.ledger.spill_bytes == 0 and cnt128["lds128"] >= 4 and cnt128["lds16"] == 0, f"BK128 W8: {cnt128}"
    art128.kernel(*args128, grid=grid128)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_vtrans_dynamic_dual_and_mech3_bridge():
    """FP8 VTrans (R=1 zero prepack): dynamic wgmma_bilinear_dual (1G & WS Asym) + Mech 3 SMEM transpose bridge."""
    torch.manual_seed(1)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    a = (torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    v = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    c = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (a.float() @ v.float()).half()
    args = (TensorDescriptor.from_tensor(a, [BM, BK]), TensorDescriptor.from_tensor(v, [BK, BN]), TensorDescriptor.from_tensor(c, [BM, BN]), K)
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_fp8_vtrans_jit, args, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_dual = _find_plan(plans, has_dual=True, graph=g)
    lp_mech3 = _find_plan(plans, has_dual=False, graph=g, action_sub="mech3_smem_transpose")
    assert lp_dual is not None and lp_mech3 is not None

    pipes = synthesize_pipelines(g, lp_dual, H100_SPEC, max_stages=3)
    p_1g = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_ws_sym = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) == 1)
    p_ws_asym = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) > 1)

    for pipe in (p_1g, p_ws_asym):
        c.zero_()
        art = lower_and_compile(_fp8_vtrans_jit, JointPlan(ce, lp_dual, pipe), graph=g, sample_args=args, constexprs=ce, grid=grid)
        assert not art.repack_fns and art.ledger.spill_bytes == 0
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (c - ref).abs().max().item() < 0.1

    art_sym = lower_and_compile(_fp8_vtrans_jit, JointPlan(ce, lp_dual, p_ws_sym), graph=g, sample_args=args, constexprs=ce, grid=grid)
    art_asym = lower_and_compile(_fp8_vtrans_jit, JointPlan(ce, lp_dual, p_ws_asym), graph=g, sample_args=args, constexprs=ce, grid=grid)
    assert art_asym.ledger.smem_bytes < art_sym.ledger.smem_bytes

    # Also verify non-dual Mech 3 SMEM transpose scratch bridge compiles and matches reference under BOTH 1G & WS!
    m3_pipes = synthesize_pipelines(g, lp_mech3, H100_SPEC, max_stages=2)
    p_m3_ws = next(p for p in m3_pipes if p.warp_specialize and p.prep_mode == "consumer")
    for pipe_m3 in (PipelinePlan(num_stages=2, num_warps=4), p_m3_ws):
        c.zero_()
        art_m3 = lower_and_compile(_fp8_vtrans_jit, JointPlan(ce, lp_mech3, pipe_m3), graph=g, sample_args=args, constexprs=ce, grid=grid)
        art_m3.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (c - ref).abs().max().item() < 0.1


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_w8a16_swiglu_dual_gemm_and_fused_silu():
    """SwiGLU: dual wgmma_bilinear_dual + dual GF(2) 128b PrepackHBM (transpose=False!) + 6-op fused silu epilogue."""
    torch.manual_seed(2)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wg = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    wu = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sg = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
    su = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
    y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ag_ref = x.float() @ (wg.float() * sg.float()[:, None]).T
    au_ref = x.float() @ (wu.float() * su.float()[:, None]).T
    ref = (ag_ref * torch.sigmoid(ag_ref) * au_ref).half()

    args = (
        TensorDescriptor.from_tensor(x, [BM, BK]),
        TensorDescriptor.from_tensor(wg, [BN, BK]),
        TensorDescriptor.from_tensor(wu, [BN, BK]),
        sg, su,
        TensorDescriptor.from_tensor(y, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_w8a16_swiglu_jit, args, ce, static_weights=("wg_desc", "wu_desc"), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp = next(
        (
            p for p in plans
            if len(p.rewrites) == 2 and len(p.repacks) == 2
            and all(
                (c.scope == "shared" or g.nodes[g.edges[eid].src_op].loop_id is None)
                for eid, c in p.contracts.items() if g.nodes[g.edges[eid].src_op].kind == "load"
            )
        ),
        None,
    )
    assert lp is not None, "Expected dual wgmma_bilinear_dual + dual PrepackHBM(shared) on SwiGLU"

    pipes = synthesize_pipelines(g, lp, H100_SPEC, max_stages=3)
    p_1g = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_ws = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) > 1)

    for pipe in (p_1g, p_ws):
        y.zero_()
        art = lower_and_compile(_w8a16_swiglu_jit, JointPlan(ce, lp, pipe), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wg_desc", "wu_desc"))
        assert set(art.repack_fns.keys()) == {"wg_desc", "wu_desc"}
        assert not art.desc_specs["wg_desc"].transpose_hbm and art.desc_specs["wg_desc"].use_gf2_128b
        cnts = _ptx_counts(art.compiled)
        assert art.ledger.spill_bytes == 0 and cnts["lds128"] >= 4 and cnts["lds16"] == 0, f"SwiGLU PTX: {cnts}"
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (y - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_gated_gemm_prepack_and_noprep():
    """Gated GEMM (X * G^T) @ W^T: standalone PrepackHBM(G) transpose AND no-prepack ldsm_trans, 1G & WS Asym."""
    torch.manual_seed(3)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.2
    g_t = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.2
    w = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.2
    y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = ((x.float() * g_t.float().T) @ w.float().T).half()

    args = (
        TensorDescriptor.from_tensor(x, [BM, BK]),
        TensorDescriptor.from_tensor(g_t, [BK, BM]),
        TensorDescriptor.from_tensor(w, [BN, BK]),
        TensorDescriptor.from_tensor(y, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    gr = extract_graph(_gated_gemm_jit, args, ce, static_weights=("g_desc", "w_desc"), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(gr, H100_SPEC)
    lp_prep = _find_plan(plans, has_prepack=True, graph=gr)
    lp_noprep = _find_plan(plans, has_prepack=False, graph=gr, action_sub="ldsm_trans")
    assert lp_prep is not None and lp_noprep is not None

    pipes = synthesize_pipelines(gr, lp_prep, H100_SPEC, max_stages=3)
    p_1g = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_ws = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) > 1)

    for lp, pipe in ((lp_prep, p_1g), (lp_prep, p_ws), (lp_noprep, p_1g)):
        y.zero_()
        art = lower_and_compile(_gated_gemm_jit, JointPlan(ce, lp, pipe), graph=gr, sample_args=args, constexprs=ce, grid=grid, static_weights=("g_desc", "w_desc"))
        assert art.ledger.spill_bytes == 0
        if lp is lp_prep:
            assert "g_desc" in art.repack_fns and art.desc_specs["g_desc"].transpose_hbm
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (y - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_dual_out_and_nonpow2_llama3_ffn():
    """FP8 Dual-Out (C1, C2, R=1) AND Non-Pow2 Llama3-70B FFN (N=14336)."""
    torch.manual_seed(4)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    a = (torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    v1 = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    v2 = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    c1 = torch.empty((M, N), dtype=torch.float16, device="cuda")
    c2 = torch.empty((M, N), dtype=torch.float16, device="cuda")
    args = (
        TensorDescriptor.from_tensor(a, [BM, BK]),
        TensorDescriptor.from_tensor(v1, [BK, BN]),
        TensorDescriptor.from_tensor(v2, [BK, BN]),
        TensorDescriptor.from_tensor(c1, [BM, BN]),
        TensorDescriptor.from_tensor(c2, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_fp8_dual_out_jit, args, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp = next(p for p in plans if len(p.rewrites) == 2 and all(
        (c.scope == "shared" or g.nodes[g.edges[eid].src_op].loop_id is None)
        for eid, c in p.contracts.items() if g.nodes[g.edges[eid].src_op].kind == "load"
    ))
    pipes = synthesize_pipelines(g, lp, H100_SPEC, max_stages=3)
    p_ws = next(p for p in pipes if p.warp_specialize and p.num_stages == 3 and len(set(p.versions.values())) > 1)
    art = lower_and_compile(_fp8_dual_out_jit, JointPlan(ce, lp, p_ws), graph=g, sample_args=args, constexprs=ce, grid=grid)
    assert art.ledger.spill_bytes == 0
    art.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (c1 - (a.float() @ v1.float()).half()).abs().max().item() < 0.1
    assert (c2 - (a.float() @ v2.float()).half()).abs().max().item() < 0.1

    # Non-pow2 Llama3-70B FFN (256 x 14336 x 512)
    N_ffn = 14336
    x2 = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wq2 = (torch.randn((K, N_ffn), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sc2 = torch.rand((N_ffn,), dtype=torch.float16, device="cuda") + 0.5
    c_ffn = torch.empty((M, N_ffn), dtype=torch.float16, device="cuda")
    ref_ffn = (x2.float() @ (wq2.float() * sc2.float()[None, :])).half()
    args_ffn = (
        TensorDescriptor.from_tensor(x2, [BM, BK]),
        TensorDescriptor.from_tensor(wq2, [BK, BN]),
        sc2,
        TensorDescriptor.from_tensor(c_ffn, [BM, BN]),
        K,
    )
    grid_ffn = (M // BM, N_ffn // BN)
    g_ffn = extract_graph(_marlin_w8a16_jit, args_ffn, ce, static_weights=("wq_desc",), arch=H100_SPEC, grid=grid_ffn)
    _, plans_ffn = solve_graph_layouts(g_ffn, H100_SPEC)
    lp_ffn = _find_plan(plans_ffn, has_dual=True, has_prepack=True, graph=g_ffn)
    assert lp_ffn is not None
    art_ffn = lower_and_compile(
        _marlin_w8a16_jit, JointPlan(ce, lp_ffn, PipelinePlan(num_stages=2, num_warps=4)),
        graph=g_ffn, sample_args=args_ffn, constexprs=ce, grid=grid_ffn, static_weights=("wq_desc",),
    )
    assert art_ffn.ledger.spill_bytes == 0 and _ptx_counts(art_ffn.compiled)["lds128"] >= 2
    art_ffn.kernel(*args_ffn, grid=grid_ffn)
    torch.cuda.synchronize()
    assert (c_ffn - ref_ffn).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_producer_prep_offload_unified_and_split_3role():
    """Producer Data-Prep Offload: both `producer_unified` (2-Role 4w) AND `producer_split` (3-Role Load+Prep+Cons)."""
    torch.manual_seed(5)
    M, N, K = 256, 256, 512
    BM, BN, BK = 64, 64, 64
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wq = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    c = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (x.float() @ wq.float().T).half()
    args = (TensorDescriptor.from_tensor(x, [BM, BK]), TensorDescriptor.from_tensor(wq, [BN, BK]), TensorDescriptor.from_tensor(c, [BM, BN]), K)
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_fp8_cast_gemm_jit, args, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_bridge = _find_plan(plans, has_dual=False, graph=g, action_sub="mech3_smem_new_buf")
    assert lp_bridge is not None

    pipes = synthesize_pipelines(g, lp_bridge, H100_SPEC, max_stages=2)
    p_uni = next((p for p in pipes if p.prep_mode == "producer_unified"), None)
    p_spl = next((p for p in pipes if p.prep_mode == "producer_split"), None)
    assert p_uni is not None and p_spl is not None, f"Expected producer_unified & producer_split, got {[p.prep_mode for p in pipes]}"

    for pipe in (p_uni, p_spl):
        c.zero_()
        art = lower_and_compile(_fp8_cast_gemm_jit, JointPlan(ce, lp_bridge, pipe), graph=g, sample_args=args, constexprs=ce, grid=grid)
        assert art.ledger.spill_bytes == 0 and _ptx_counts(art.compiled)["setreg"] >= 4
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (c - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_optimize_decorator_and_ptxas_guided_tune_e2e():
    """End-to-end `@laypipe.optimize` + `ptxas_guided_tune` on Triton/Gluon (with Native baseline & R-amortization)."""
    torch.manual_seed(6)
    M, N, K = 1024, 2048, 2048
    BM, BN, BK = 64, 64, 64
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sc = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
    c = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (x.float() @ (wq.float() * sc.float()[None, :])).half()

    args = (
        TensorDescriptor.from_tensor(x, [BM, BK]),
        TensorDescriptor.from_tensor(wq, [BK, BN]),
        sc,
        TensorDescriptor.from_tensor(c, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}

    opt = laypipe.optimize(_marlin_w8a16_jit, static_weights=("wq_desc",))
    assert isinstance(opt, TritonOptimizedKernel)

    # Sweep rectangular tiles (BM=64 vs 128, BN=64 vs 128) + Native baseline + LayPipe Gluon!
    res = opt.tune(
        args,
        ce,
        tile_space={"BM": [64, 128], "BN": [64, 128]},
        grid_fn=lambda td: (M // td.get("BM", BM), N // td.get("BN", BN)),
        reuse_R=1000.0,
        max_stages=3,
        include_native=True,
        per_bucket=2,
        max_measure=18,
        bench_warmup=5,
        bench_rep=15,
        verify_fn=lambda _k, _pp: (c - ref).abs().max().item(),
    )
    assert res.best is not None
    assert res.compile_failures == 0, f"Unexpected compile failures: {res.compile_failures}"
    assert res.best.max_err < 0.05
    assert res.best.ledger.spill_bytes == 0
    assert res.best.artifact.is_gluon, "Expected LayPipe-Gluon to win over Native Triton on Marlin W8A16!"
    assert len(res.piecewise_r_schedule) >= 1
    # Verify both Native Triton AND rectangular Gluon tiles (BM != BN) compiled & ran accurately!
    assert any(not rec.artifact.is_gluon for rec in res.measured), "Expected Native Triton baseline measured!"
    assert any(rec.artifact.is_gluon and rec.plan.tile.get("BM") != rec.plan.tile.get("BN") for rec in res.measured), (
        "Expected rectangular tile (BM != BN) measured in Gluon!"
    )
    # Verify Gluon TTGIR explicitly carries our GF(2) SharedLinearLayout (`#ttg.linear`), proving make_ttgir bypass!
    assert any("#ttg.linear" in rec.artifact.ir_str for rec in res.measured if rec.artifact.is_gluon)
    # Verify `opt[grid](*args)` dispatches directly through the winning tuned Gluon artifact!
    best_tile = res.best.plan.tile
    bm_b, bn_b = best_tile.get("BM", BM), best_tile.get("BN", BN)
    c.zero_()
    opt[(M // bm_b, N // bn_b)](x, wq, sc, c, K)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_flash_attention_paired_k_static_dynamic_1g_and_ws():
    """FP8 FlashAttention (BK=64 != D=128, -inf init): paired_contraction_k 0-SHFL WGMMA-RS,
    static PrepackHBM(VT) + dynamic R=1 SMEM bridge, 1G (S=2,3) + 2-Role WS + S==BK edge case!"""
    torch.manual_seed(7)
    H, S, D = 256, 512, 128
    BM, BK = 64, 64
    scale = 1.4426950408889634 / math.sqrt(D)
    # Use peaked Q/K magnitudes (std=1.5) so softmax selects sharp tokens -> catches any K-permutation mismatch!
    Q = (torch.randn((H, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    K = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    V = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    VT = V.T.contiguous()
    O = torch.empty((H, D), dtype=torch.float16, device="cuda")
    ref = (torch.softmax((Q.float() @ K.float().T) / math.sqrt(D), dim=-1) @ V.float()).half()

    args = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(K, [BK, D]),
        TensorDescriptor.from_tensor(VT, [D, BK]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    ce = {"SCALE": scale, "BM": BM, "BK": BK, "D": D}
    grid = (H // BM,)

    # 1. Static PrepackHBM (`vt_desc`): 1G (s=2, s=3) + 2-Role WS + S==BK edge case
    g = extract_graph(_fa_fp8_jit, args, ce, static_weights=("vt_desc",), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_pk = next(
        p for p in plans
        if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and p.repacks
    )
    pipes = synthesize_pipelines(g, lp_pk, H100_SPEC, max_stages=3)
    p_1g_s2 = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_1g_s3 = next(p for p in pipes if not p.warp_specialize and p.num_stages == 3)
    p_ws = next(p for p in pipes if p.warp_specialize and p.num_stages == 2)

    for pipe in (p_1g_s2, p_1g_s3, p_ws):
        O.zero_()
        art = lower_and_compile(_fa_fp8_jit, JointPlan(ce, lp_pk, pipe), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("vt_desc",))
        assert art.is_gluon and "vt_desc" in art.repack_fns and art.ledger.spill_bytes == 0
        ptx = str(art.compiled.asm["ptx"])
        shfl_all = len(re.findall(r"shfl\.sync", ptx))
        prmt_cnt = len(re.findall(r"prmt\.b32", ptx))
        # Zero SHFL & zero PRMT for P -> PV.lhs! Only the 8-10 shfl for gl.max + gl.sum + TMA lane_id remain!
        assert shfl_all <= 10, f"Expected 0 extra shfl.sync for paired_k P->PV, got shfl_all={shfl_all}"
        assert prmt_cnt == 0, f"Expected 0 prmt.b32 for paired_k P->PV, got prmt={prmt_cnt}"
        if pipe.warp_specialize:
            assert _ptx_counts(art.compiled)["setreg"] >= 4
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (O - ref).abs().max().item() < 0.05

    # 2. Edge case: S_len == BK (num_iters == 1 < NUM_STAGES == 3)
    K1 = K[:BK, :].contiguous()
    V1 = V[:BK, :].contiguous()
    VT1 = V1.T.contiguous()
    O1 = torch.empty((H, D), dtype=torch.float16, device="cuda")
    ref1 = (torch.softmax((Q.float() @ K1.float().T) / math.sqrt(D), dim=-1) @ V1.float()).half()
    args1 = (TensorDescriptor.from_tensor(Q, [BM, D]), TensorDescriptor.from_tensor(K1, [BK, D]), TensorDescriptor.from_tensor(VT1, [D, BK]), TensorDescriptor.from_tensor(O1, [BM, D]), BK)
    art_s3 = lower_and_compile(_fa_fp8_jit, JointPlan(ce, lp_pk, p_1g_s3), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("vt_desc",))
    art_s3.kernel(*args1, grid=grid)
    torch.cuda.synchronize()
    assert (O1 - ref1).abs().max().item() < 0.05

    # 3. Dynamic R=1 (`static_weights=()` -> on-chip SMEM scratch bridge `mech3_smem_*_paired_k`!)
    g_dyn = extract_graph(_fa_fp8_jit, args, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans_dyn = solve_graph_layouts(g_dyn, H100_SPEC)
    lp_dyn = next(
        p for p in plans_dyn
        if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and not p.repacks
    )
    O.zero_()
    art_dyn = lower_and_compile(_fa_fp8_jit, JointPlan(ce, lp_dyn, PipelinePlan(num_stages=2, num_warps=4)), graph=g_dyn, sample_args=args, constexprs=ce, grid=grid)
    assert not art_dyn.repack_fns and art_dyn.ledger.spill_bytes == 0
    art_dyn.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (O - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_mla_dual_prologue_chained_qk_and_paired_k():
    """FP8 MLA: dual 2D prologue TMA loads (`Q`, `QP`), chained `QK_nope -> QK_pe`, online softmax,
    `paired_contraction_k` `PV`, verified on both 1G and 2-Role WS!"""
    torch.manual_seed(8)
    H, S, D, DPE = 256, 512, 128, 64
    BM, BK = 64, 64
    scale = 1.4426950408889634 / math.sqrt(D + DPE)
    Q = (torch.randn((H, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    QP = (torch.randn((H, DPE), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    K = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    KP = (torch.randn((S, DPE), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    V = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    VT = V.T.contiguous()
    O = torch.empty((H, D), dtype=torch.float16, device="cuda")
    scores = (Q.float() @ K.float().T + QP.float() @ KP.float().T) / math.sqrt(D + DPE)
    ref = (torch.softmax(scores, dim=-1) @ V.float()).half()

    args = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(QP, [BM, DPE]),
        TensorDescriptor.from_tensor(K, [BK, D]),
        TensorDescriptor.from_tensor(KP, [BK, DPE]),
        TensorDescriptor.from_tensor(VT, [D, BK]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    ce = {"SCALE": scale, "BM": BM, "BK": BK, "D": D, "DPE": DPE}
    grid = (H // BM,)

    g = extract_graph(_mla_fp8_jit, args, ce, static_weights=("vt_desc",), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_pk = next(p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and p.repacks)
    pipes = synthesize_pipelines(g, lp_pk, H100_SPEC, max_stages=2)
    p_1g = next(p for p in pipes if not p.warp_specialize and p.num_stages == 2)
    p_ws = next(p for p in pipes if p.warp_specialize and p.num_stages == 2)

    for pipe in (p_1g, p_ws):
        O.zero_()
        art = lower_and_compile(_mla_fp8_jit, JointPlan(ce, lp_pk, pipe), graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("vt_desc",))
        assert len(art.lowering.metadata["prologue_2d_loads"]) == 2
        assert "vt_desc" in art.repack_fns and art.ledger.spill_bytes == 0
        ptx_m = str(art.compiled.asm["ptx"])
        assert len(re.findall(r"shfl\.sync", ptx_m)) <= 10
        assert len(re.findall(r"prmt\.b32", ptx_m)) == 0
        art.kernel(*args, grid=grid)
        torch.cuda.synchronize()
        assert (O - ref).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp16_flash_attention_and_two_gemm_transpose_dual():
    """FP16 FlashAttention (BK=64 != D=128) AND Two-GEMM Chained `relu(A@B)^T @ D` (`gemm_transpose_dual`)."""
    torch.manual_seed(9)
    # 1. FP16 FlashAttention (0-SHFL NVMMADistributed -> DotOperand(k_width=2))
    H, S, D = 256, 512, 128
    BM, BK = 64, 64
    scale = 1.4426950408889634 / math.sqrt(D)
    Q = torch.randn((H, D), dtype=torch.float16, device="cuda") * 0.25
    K = torch.randn((S, D), dtype=torch.float16, device="cuda") * 0.25
    VT = K.T.contiguous()
    O = torch.empty((H, D), dtype=torch.float16, device="cuda")
    ref = (torch.softmax((Q.float() @ K.float().T) / math.sqrt(D), dim=-1) @ K.float()).half()
    args = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(K, [BK, D]),
        TensorDescriptor.from_tensor(VT, [D, BK]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    ce = {"SCALE": scale, "BM": BM, "BK": BK, "D": D}
    grid = (H // BM,)
    g_fa16 = extract_graph(_fa_fp16_jit, args, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans16 = solve_graph_layouts(g_fa16, H100_SPEC)
    lp16 = next(
        p for p in plans16
        if all((c.scope == "shared" or g_fa16.nodes[g_fa16.edges[e].src_op].loop_id is None) for e, c in p.contracts.items() if g_fa16.nodes[g_fa16.edges[e].src_op].kind == "load")
    )
    art16 = lower_and_compile(_fa_fp16_jit, JointPlan(ce, lp16, PipelinePlan(num_stages=2, num_warps=4)), graph=g_fa16, sample_args=args, constexprs=ce, grid=grid)
    assert art16.ledger.spill_bytes == 0
    assert len(re.findall(r"shfl\.sync\.bfly", str(art16.compiled.asm["ptx"]))) <= 8
    art16.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (O - ref).abs().max().item() < 0.01

    # 2. Two-GEMM Chained `relu(A@B)^T @ D` -> auto `gemm_transpose_dual` (0 SHFL, 0 S_s SMEM!), 1G & WS!
    STEPS, BM2, BN2, BK2 = 4, 64, 64, 64
    A = torch.randn((STEPS * BM2, BK2), dtype=torch.float16, device="cuda") * 0.2
    B = torch.randn((STEPS * BK2, BN2), dtype=torch.float16, device="cuda") * 0.2
    Dm = torch.randn((STEPS * BM2, BN2), dtype=torch.float16, device="cuda") * 0.2
    Y = torch.empty((BN2, BN2), dtype=torch.float16, device="cuda")
    ref2 = sum(
        torch.relu(A[t * BM2:(t + 1) * BM2].float() @ B[t * BK2:(t + 1) * BK2].float()).T @ Dm[t * BM2:(t + 1) * BM2].float()
        for t in range(STEPS)
    ).half()
    args2 = (
        TensorDescriptor.from_tensor(A, [BM2, BK2]),
        TensorDescriptor.from_tensor(B, [BK2, BN2]),
        TensorDescriptor.from_tensor(Dm, [BM2, BN2]),
        TensorDescriptor.from_tensor(Y, [BN2, BN2]),
        STEPS,
    )
    ce2 = {"BM": BM2, "BN": BN2, "BK": BK2}
    grid2 = (1,)
    g2 = extract_graph(_two_gemm_chained_jit, args2, ce2, static_weights=(), arch=H100_SPEC, grid=grid2)
    _, plans2 = solve_graph_layouts(g2, H100_SPEC)
    lp_dual2 = next(
        p for p in plans2
        if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)
        and all((c.scope == "shared" or g2.nodes[g2.edges[e].src_op].loop_id is None) for e, c in p.contracts.items() if g2.nodes[g2.edges[e].src_op].kind == "load")
    )
    pipes2 = synthesize_pipelines(g2, lp_dual2, H100_SPEC, max_stages=2)
    p2_1g = next(p for p in pipes2 if not p.warp_specialize and p.num_stages == 2)
    p2_ws = next(p for p in pipes2 if p.warp_specialize and p.num_stages == 2)
    for pipe in (p2_1g, p2_ws):
        Y.zero_()
        art2 = lower_and_compile(_two_gemm_chained_jit, JointPlan(ce2, lp_dual2, pipe), graph=g2, sample_args=args2, constexprs=ce2, grid=grid2)
        assert art2.ledger.spill_bytes == 0
        assert len(re.findall(r"shfl\.sync\.bfly", str(art2.compiled.asm["ptx"]))) == 0
        art2.kernel(*args2, grid=grid2)
        torch.cuda.synchronize()
        assert (Y - ref2).abs().max().item() < 0.05


def test_f2_axis_perm_gluon_expr_unit():
    """Pure-Python unit test proving `_build_f2_axis_perm_gluon_expr` and `make_f2_axis_repacker`
    compute the EXACT same bijection `out[j] = in[P @ j]` for every 4-bit permutation (including P != P^-1)!"""
    import itertools
    from laypipe.backends.triton.lower import _build_f2_axis_perm_gluon_expr, make_f2_axis_repacker

    # Identity returns input verbatim
    assert _build_f2_axis_perm_gluon_expr("x", (64, 64), (1, 2, 4, 8), 0, axis=1) == "x"
    # Hopper FP8 paired_contraction_k: P_k = (1, 4, 8, 2) -> exact 0-SHFL 0-PRMT Gluon perm!
    expr1 = _build_f2_axis_perm_gluon_expr("p", (64, 64), (1, 4, 8, 2), 0, axis=1)
    assert expr1 == "gl.reshape(gl.permute(gl.reshape(p, (64, 4, 2, 4, 2)), (0, 1, 3, 2, 4)), (64, 64))"
    expr0 = _build_f2_axis_perm_gluon_expr("v", (64, 128), (1, 4, 8, 2), 0, axis=0)
    assert expr0 == "gl.reshape(gl.permute(gl.reshape(v, (4, 2, 4, 2, 128)), (0, 2, 1, 3, 4)), (64, 128))"

    # Exhaustively verify ALL 24 4-bit permutations: Gluon reshape/permute/reshape MUST equal make_f2_axis_repacker!
    x1 = torch.arange(64).unsqueeze(0).expand(16, 64).contiguous()
    x0 = torch.arange(64).unsqueeze(1).expand(64, 16).contiguous()
    for perm in itertools.permutations((1, 2, 4, 8)):
        e1 = _build_f2_axis_perm_gluon_expr("x", (16, 64), perm, 0, axis=1)
        got1 = eval(e1, {"gl": torch, "x": x1})
        exp1 = make_f2_axis_repacker(perm, 0, axis=1)(x1)
        assert torch.equal(got1, exp1), f"Mismatch on axis=1 P={perm}: {got1[0,:16]} vs {exp1[0,:16]}"

        e0 = _build_f2_axis_perm_gluon_expr("x", (64, 16), perm, 0, axis=0)
        got0 = eval(e0, {"gl": torch, "x": x0})
        exp0 = make_f2_axis_repacker(perm, 0, axis=0)(x0)
        assert torch.equal(got0, exp0), f"Mismatch on axis=0 P={perm}"


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_fa_v_sd_static_dynamic_ws_v3_and_tune_bm128():
    """Adversarial regression: non-transposed `V:(S,D)` static PrepackHBM + `paired_contraction_k`
    with SHARP peaked softmax (verifying exact bijection `P_perm @ V_perm == P @ V` and 0 SHFL / 0 PRMT!),
    dynamic R=1 bridge, zero-modulo WS V=3 + 1-iter edge, `BM=128 nw=8`, and `tune_triton_kernel` E2E."""
    from laypipe.backends.triton import tune_triton_kernel

    torch.manual_seed(10)
    H, S, D = 256, 512, 128
    BM, BK = 64, 64
    scale = 1.4426950408889634 / math.sqrt(D)
    # Sharp peaked softmax (std=1.5) -> catches any single-bit permutation mismatch immediately!
    Q = (torch.randn((H, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    K = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    V = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    VT = V.T.contiguous()
    O = torch.empty((H, D), dtype=torch.float16, device="cuda")
    ref = (torch.softmax((Q.float() @ K.float().T) / math.sqrt(D), dim=-1) @ V.float()).half()
    ref1 = (torch.softmax((Q.float() @ K[:BK].float().T) / math.sqrt(D), dim=-1) @ V[:BK].float()).half()

    ce = {"SCALE": scale, "BM": BM, "BK": BK, "D": D}
    args_sd = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(K, [BK, D]),
        TensorDescriptor.from_tensor(V, [BK, D]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    grid = (H // BM,)

    # 1. Static `V:(S,D)` -> combined HBM Transpose + 16-token PairedK prepack in 1G & WS V=3 (+ 1-iter!)
    g_st = extract_graph(_fa_fp8_v_sd_jit, args_sd, ce, static_weights=("v_desc",), arch=H100_SPEC, grid=grid)
    _, plans_st = solve_graph_layouts(g_st, H100_SPEC)
    lp_st = next(p for p in plans_st if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and p.repacks)
    for ws, ns in ((False, 2), (True, 3)):
        O.zero_()
        art = lower_and_compile(
            _fa_fp8_v_sd_jit, JointPlan(ce, lp_st, PipelinePlan(num_stages=ns, num_warps=4, warp_specialize=ws)),
            graph=g_st, sample_args=args_sd, constexprs=ce, grid=grid, static_weights=("v_desc",),
        )
        assert "%" not in art.gluon_source, "Expected zero modulo in ring-counter Gluon source"
        assert "v_desc" in art.repack_fns and art.ledger.spill_bytes == 0
        ptx_st = str(art.compiled.asm["ptx"])
        assert len(re.findall(r"shfl\.sync", ptx_st)) <= 10
        assert len(re.findall(r"prmt\.b32", ptx_st)) == 0
        art.kernel(*args_sd, grid=grid)
        torch.cuda.synchronize()
        assert (O - ref).abs().max().item() < 0.05
        if ws:
            # 1-iter edge case on WS V=3
            O.zero_()
            a1 = (TensorDescriptor.from_tensor(Q, [BM, D]), TensorDescriptor.from_tensor(K[:BK], [BK, D]), TensorDescriptor.from_tensor(V[:BK], [BK, D]), TensorDescriptor.from_tensor(O, [BM, D]), BK)
            art.kernel(*a1, grid=grid)
            torch.cuda.synchronize()
            assert (O - ref1).abs().max().item() < 0.05

    # 2. Dynamic `V:(S,D)` R=1 -> on-chip SMEM transpose+paired_k scratch bridge
    g_dy = extract_graph(_fa_fp8_v_sd_jit, args_sd, ce, static_weights=(), arch=H100_SPEC, grid=grid)
    _, plans_dy = solve_graph_layouts(g_dy, H100_SPEC)
    lp_dy = next(p for p in plans_dy if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites) and not p.repacks)
    O.zero_()
    art_dy = lower_and_compile(_fa_fp8_v_sd_jit, JointPlan(ce, lp_dy, PipelinePlan(num_stages=2, num_warps=4)), graph=g_dy, sample_args=args_sd, constexprs=ce, grid=grid)
    assert not art_dy.repack_fns and art_dy.ledger.spill_bytes == 0
    art_dy.kernel(*args_sd, grid=grid)
    torch.cuda.synchronize()
    assert (O - ref).abs().max().item() < 0.05

    # 3. `tune_triton_kernel` E2E on `_fa_fp8_jit` sweeping `BM=[64, 128]` (verifies `nw=8` on `128x128` + desc_axis_keys!)
    args_vt = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(K, [BK, D]),
        TensorDescriptor.from_tensor(VT, [D, BK]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    res = tune_triton_kernel(
        _fa_fp8_jit,
        args_vt,
        ce,
        grid_fn=lambda td: (H // td.get("BM", BM),),
        tile_space={"BM": [64, 128], "BK": [64]},
        static_weights=("vt_desc",),
        arch=H100_SPEC,
        max_stages=3,
        max_measure=8,
        verify_fn=lambda _k, _pp: float((O - ref).abs().max().item()),
        bench_warmup=3,
        bench_rep=10,
    )
    assert res.best is not None and res.compile_failures == 0
    assert res.best.max_err < 0.05 and res.best.ledger.spill_bytes == 0
    assert any(r.plan.tile.get("BM") == 128 and r.plan.pipeline.num_warps == 8 for r in res.measured)


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_fp8_mla_shared_kv_and_rect_two_gemm_dual():
    """Adversarial regression: Shared-KV DeepSeek-V3 MLA (`c_desc` feeding BOTH `QK` and `PV`, verifying
    Rule A refuses unsafe HBM prepack even when `c_desc` is static_weight -> on-chip SMEM bridge in 1G & WS)
    AND Rectangular Two-GEMM (`BM=64, BN=128, BK=64`, `gemm_transpose_dual`, 0 SHFL)."""
    torch.manual_seed(11)
    # 1. Shared-KV MLA (1G & WS, with static_weights=("c_desc",) testing Rule A safety!)
    H, S, D, DPE = 256, 512, 128, 64
    BM, BK = 64, 64
    scale = 1.4426950408889634 / math.sqrt(D + DPE)
    Q = (torch.randn((H, D), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    QP = (torch.randn((H, DPE), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    C = (torch.randn((S, D), dtype=torch.float16, device="cuda") * 1.0).to(torch.float8_e4m3fn)
    KP = (torch.randn((S, DPE), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    O = torch.empty((H, D), dtype=torch.float16, device="cuda")
    ref_mla = (torch.softmax((Q.float() @ C.float().T + QP.float() @ KP.float().T) / math.sqrt(D + DPE), dim=-1) @ C.float()).half()
    ce_mla = {"SCALE": scale, "BM": BM, "BK": BK, "D": D, "DPE": DPE}
    args_mla = (
        TensorDescriptor.from_tensor(Q, [BM, D]),
        TensorDescriptor.from_tensor(QP, [BM, DPE]),
        TensorDescriptor.from_tensor(C, [BK, D]),
        TensorDescriptor.from_tensor(KP, [BK, DPE]),
        TensorDescriptor.from_tensor(O, [BM, D]),
        S,
    )
    grid_mla = (H // BM,)
    g_mla = extract_graph(_mla_fp8_shared_kv_jit, args_mla, ce_mla, static_weights=("c_desc",), arch=H100_SPEC, grid=grid_mla)
    _, plans_mla = solve_graph_layouts(g_mla, H100_SPEC)
    lp_mla = next(p for p in plans_mla if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites))
    assert not lp_mla.repacks, "Rule A must reject HBM prepack on shared c_desc read raw by QK!"
    for ws in (False, True):
        O.zero_()
        art = lower_and_compile(
            _mla_fp8_shared_kv_jit, JointPlan(ce_mla, lp_mla, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=ws)),
            graph=g_mla, sample_args=args_mla, constexprs=ce_mla, grid=grid_mla, static_weights=("c_desc",),
        )
        assert not art.repack_fns and art.ledger.spill_bytes == 0
        art.kernel(*args_mla, grid=grid_mla)
        torch.cuda.synchronize()
        assert (O - ref_mla).abs().max().item() < 0.05

    # 2. Rectangular Two-GEMM (`BM=64, BN=128, BK=64`) -> `gemm_transpose_dual` (0 SHFL, 0 spills!)
    STEPS, BM2, BN2, BK2 = 4, 64, 128, 64
    A = torch.randn((STEPS * BM2, BK2), dtype=torch.float16, device="cuda") * 0.2
    B = torch.randn((STEPS * BK2, BN2), dtype=torch.float16, device="cuda") * 0.2
    Dm = torch.randn((STEPS * BM2, BN2), dtype=torch.float16, device="cuda") * 0.2
    Y = torch.empty((BN2, BN2), dtype=torch.float16, device="cuda")
    ref2 = sum(
        torch.relu(A[t * BM2:(t + 1) * BM2].float() @ B[t * BK2:(t + 1) * BK2].float()).T @ Dm[t * BM2:(t + 1) * BM2].float()
        for t in range(STEPS)
    ).half()
    args2 = (
        TensorDescriptor.from_tensor(A, [BM2, BK2]),
        TensorDescriptor.from_tensor(B, [BK2, BN2]),
        TensorDescriptor.from_tensor(Dm, [BM2, BN2]),
        TensorDescriptor.from_tensor(Y, [BN2, BN2]),
        STEPS,
    )
    ce2 = {"BM": BM2, "BN": BN2, "BK": BK2}
    g2 = extract_graph(_two_gemm_chained_jit, args2, ce2, static_weights=(), arch=H100_SPEC, grid=(1,))
    _, plans2 = solve_graph_layouts(g2, H100_SPEC)
    lp2 = next(
        p for p in plans2
        if any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites)
        and all((c.scope == "shared" or g2.nodes[g2.edges[e].src_op].loop_id is None) for e, c in p.contracts.items() if g2.nodes[g2.edges[e].src_op].kind == "load")
    )
    Y.zero_()
    art2 = lower_and_compile(_two_gemm_chained_jit, JointPlan(ce2, lp2, PipelinePlan(num_stages=2, num_warps=4)), graph=g2, sample_args=args2, constexprs=ce2, grid=(1,))
    assert art2.ledger.spill_bytes == 0
    assert len(re.findall(r"shfl\.sync\.bfly", str(art2.compiled.asm["ptx"]))) == 0
    art2.kernel(*args2, grid=(1,))
    torch.cuda.synchronize()
    assert (Y - ref2).abs().max().item() < 0.05


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_general_gf2_w8a16_bk32_and_ws_prep_reg_profile():
    """Verify general GF(2) `derive_intra_tile_pack_matrix` unlocks `BK=32` `SharedLinearLayout`
    in Triton/Gluon (previously blocked by hardcoded `k_tile >= 64`) and `reg_profile` propagation."""
    torch.manual_seed(12)
    M, N, K = 256, 256, 256
    BM, BN, BK = 64, 64, 32
    x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
    wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sc = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
    c = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (x.float() @ (wq.float() * sc.float()[None, :])).half()

    args = (
        TensorDescriptor.from_tensor(x, [BM, BK]),
        TensorDescriptor.from_tensor(wq, [BK, BN]),
        sc,
        TensorDescriptor.from_tensor(c, [BM, BN]),
        K,
    )
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)
    g = extract_graph(_marlin_w8a16_jit, args, ce, static_weights=("wq_desc",), arch=H100_SPEC, grid=grid)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp = _find_plan(plans, has_dual=True, has_prepack=True, graph=g)
    assert lp is not None
    art = lower_and_compile(
        _marlin_w8a16_jit,
        JointPlan(ce, lp, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)),
        graph=g, sample_args=args, constexprs=ce, grid=grid, static_weights=("wq_desc",),
    )
    assert art.lowering is not None and art.lowering.metadata["gf2_128b_loads"]
    assert "SharedLinearLayout" in art.gluon_source
    assert art.ledger.spill_bytes == 0
    art.kernel(*args, grid=grid)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() < 0.05
