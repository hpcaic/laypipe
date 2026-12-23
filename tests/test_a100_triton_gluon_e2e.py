"""A100 (SM80) End-to-End Verification Suite for the LayPipe-Triton (Gluon Ampere) Backend.

Verifies automatic TTIR -> (Graph, LayoutPlan, PipelinePlan) -> @gluon.jit (ampere.mma_v2 + ampere.async_copy)
across 6 real A100 workloads + H100 Hopper Gluon invariance:
  1. Marlin INT8 W8A16 (64x64 t128 s2/s3 & 128x128 t256 s3): 128-bit GF(2) PrepackHBM + FullCol (`ld.shared.v4`, 0 `ld.shared.u8`)
  2. SwiGLU INT8 W8A16 (dual PrepackHBM + fused SiLU epilogue)
  3. Llama3-70B FFN INT8 (non-pow2 global N=384)
  4. Gated GEMM (`X * G^T @ W`, standalone PrepackHBM transpose on `G_t`, register-fused multiply)
  5. Two-GEMM Transpose (`gemm_transpose_dual`, zero inter-GEMM SMEM transpose bridge)
  6. INT8 FlashAttention (`paired_contraction_k`, 2D prologue Q `cp.async`, `FullRow`, `PrepackHBM(VT)`)
  7. H100 Hopper Gluon codegen invariance check (TMA + WGMMA + mbarrier unchanged)
"""

from __future__ import annotations

import re

import pytest
import torch
import triton
import triton.language as tl

from laypipe import A100_SPEC, H100_SPEC, JointPlan, PipelinePlan, resource_key, solve_graph_layouts
from laypipe.backends.triton import extract_graph, lower_and_compile, lower_triton_to_gluon


def _is_sm80() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major == 8


def _is_all_g2s(g, lp) -> bool:
    if lp.native_equivalent:
        return True
    for eid, c in lp.contracts.items():
        if c.loop_depth > 0 and c.scope == "reg":
            e = g.edges.get(eid)
            if e is not None and g.nodes[e.src_op].kind == "load":
                return False
            if "g2r" in c.call_action or "ldg" in c.call_action or "prepack_hbm_reg" in c.call_action:
                return False
    return True


# ---------------------------------------------------------------------------
# User-written naive pointer-based @triton.jit kernels (ZERO LayPipe hints)
# ---------------------------------------------------------------------------

@triton.jit
def _a100_marlin_int8_jit(X_ptr, Wq_ptr, S_ptr, Y_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    offs_m = pm + tl.arange(0, BM)
    offs_n = pn + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    sc = tl.load(S_ptr + offs_n).to(tl.float16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(X_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
        wq = tl.load(Wq_ptr + (k + offs_k)[:, None] * N + offs_n[None, :]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _a100_swiglu_int8_jit(
    X_ptr, Wg_ptr, Wu_ptr, Sg_ptr, Su_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    offs_m = pm + tl.arange(0, BM)
    offs_n = pn + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    sg = tl.load(Sg_ptr + offs_n).to(tl.float16)
    su = tl.load(Su_ptr + offs_n).to(tl.float16)
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(X_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
        wg = tl.load(Wg_ptr + (k + offs_k)[:, None] * N + offs_n[None, :]).to(tl.float16) * sg[None, :]
        wu = tl.load(Wu_ptr + (k + offs_k)[:, None] * N + offs_n[None, :]).to(tl.float16) * su[None, :]
        ag = tl.dot(x, wg, acc=ag)
        au = tl.dot(x, wu, acc=au)
    y = (ag * tl.sigmoid(ag) * au).to(tl.float16)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], y)


@triton.jit
def _a100_gated_gemm_jit(
    X_ptr, G_ptr, W_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    offs_m = pm + tl.arange(0, BM)
    offs_n = pn + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(X_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
        g = tl.trans(tl.load(G_ptr + (k + offs_k)[:, None] * M + offs_m[None, :]))
        w = tl.load(W_ptr + (k + offs_k)[:, None] * N + offs_n[None, :])
        acc = tl.dot(x * g, w, acc=acc)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _a100_two_gemm_t_jit(
    A_ptr, B_ptr, D_ptr, Out_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr,
):
    bid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(0, STEPS):
        base_a = bid * STEPS * BM * BK + s * BM * BK
        base_b = bid * STEPS * BK * BN + s * BK * BN
        base_d = bid * STEPS * BM * BN + s * BM * BN
        a = tl.load(A_ptr + base_a + offs_m[:, None] * BK + offs_k[None, :])
        b = tl.load(B_ptr + base_b + offs_k[:, None] * BN + offs_n[None, :])
        d = tl.load(D_ptr + base_d + offs_m[:, None] * BN + offs_n[None, :])
        s_mat = tl.dot(a, b).to(tl.float16)
        acc = tl.dot(tl.trans(s_mat), d, acc=acc)
    tl.store(Out_ptr + bid * BM * BN + offs_m[:, None] * BN + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _a100_int8_fa_jit(
    Q_ptr, K_ptr, VT_ptr, Out_ptr, S_LEN,
    Q_LEN: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SCALE_VAL: tl.constexpr,
):
    pid = tl.program_id(0)
    num_q = Q_LEN // BM
    by = pid // num_q
    bx = pid % num_q
    offs_m = bx * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    q = tl.load(Q_ptr + by * Q_LEN * D + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    for k in range(0, S_LEN, BN):
        k_t = tl.load(K_ptr + by * S_LEN * D + (k + offs_n)[:, None] * D + offs_d[None, :])
        vt_t = tl.load(VT_ptr + by * D * S_LEN + offs_d[:, None] * S_LEN + (k + offs_n)[None, :])
        s_i32 = tl.dot(q, tl.trans(k_t), out_dtype=tl.int32)
        s_f = s_i32.to(tl.float32) * SCALE_VAL
        m_new = tl.maximum(m_i, tl.max(s_f, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s_f - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_i8 = (p * 127.0).to(tl.int8)
        o_i32 = tl.dot(p_i8, tl.trans(vt_t), out_dtype=tl.int32)
        acc_o = acc_o * alpha[:, None] + o_i32.to(tl.float32)
    out = (acc_o / (l_i[:, None] * 127.0 + 1e-6)).to(tl.float16)
    tl.store(Out_ptr + by * Q_LEN * D + offs_m[:, None] * D + offs_d[None, :], out)


@pytest.mark.skipif(not _is_sm80(), reason="Requires SM80 (A100) GPU")
def test_a100_gluon_marlin_int8_and_nonpow2_llama3():
    """Verify A100 LayPipe-Gluon Marlin INT8 (64x64 s3, 128x128 t256 s3) and non-pow2 Llama3 N=384."""
    torch.manual_seed(0)
    for M, N, K, BM, BN, BK, nw, stg in [
        (256, 256, 256, 64, 64, 64, 4, 3),
        (256, 256, 256, 128, 128, 64, 8, 3),
        (128, 384, 256, 64, 64, 64, 4, 2),
    ]:
        X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
        Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        S = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1
        Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

        ce = {"BM": BM, "BN": BN, "BK": BK}
        grid = (M // BM, N // BN)
        g = extract_graph(
            _a100_marlin_int8_jit, (X, Wq, S, Y, M, N, K), ce,
            static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC, grid=grid, num_warps=nw,
        )
        _, plans = solve_graph_layouts(g, A100_SPEC)
        g2s = sorted([p for p in plans if _is_all_g2s(g, p)], key=lambda p: (resource_key(p), p.tag))
        lp = g2s[0]
        assert any(c.call_action == "mech2_prepack_hbm_shared" for c in lp.contracts.values())

        jp = JointPlan({}, lp, PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
        art = lower_and_compile(
            _a100_marlin_int8_jit, jp, graph=g, sample_args=(X, Wq, S, Y, M, N, K),
            constexprs=ce, grid=grid, static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC,
        )
        assert art.is_gluon and "Wq_ptr" in art.repack_fns
        ptx = str(art.compiled.asm.get("ptx", ""))
        assert len(re.findall(r"cp\.async", ptx)) >= 1
        assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", ptx)) >= 1
        assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", ptx)) == 0
        assert len(re.findall(r"mma\.sync", ptx)) >= 1

        Y.zero_()
        art.kernel(X, Wq, S, Y, M, N, K)
        torch.cuda.synchronize()
        assert (Y - ref).abs().max().item() < 2e-2


@pytest.mark.skipif(not _is_sm80(), reason="Requires SM80 (A100) GPU")
def test_a100_gluon_swiglu_int8_and_gated_gemm():
    """Verify A100 LayPipe-Gluon SwiGLU INT8 (dual PrepackHBM) and Gated GEMM (`G_t` transpose PrepackHBM)."""
    torch.manual_seed(1)
    M, N, K, BM, BN, BK = 256, 256, 256, 64, 64, 64
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    # 1. SwiGLU INT8
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.04
    Wg = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Wu = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    Sg = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Su = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.1 + 0.05
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref_sw = (
        torch.nn.functional.silu(X.float() @ (Wg.float() * Sg.float()[None, :]))
        * (X.float() @ (Wu.float() * Su.float()[None, :]))
    ).half()

    gs = extract_graph(
        _a100_swiglu_int8_jit, (X, Wg, Wu, Sg, Su, Y, M, N, K), ce,
        static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), arch=A100_SPEC, grid=grid, num_warps=4,
    )
    _, s_plans = solve_graph_layouts(gs, A100_SPEC)
    lp_s = sorted([p for p in s_plans if _is_all_g2s(gs, p)], key=lambda p: (resource_key(p), p.tag))[0]
    art_s = lower_and_compile(
        _a100_swiglu_int8_jit,
        JointPlan({}, lp_s, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=gs, sample_args=(X, Wg, Wu, Sg, Su, Y, M, N, K),
        constexprs=ce, grid=grid, static_weights=("Wg_ptr", "Wu_ptr", "Sg_ptr", "Su_ptr"), arch=A100_SPEC,
    )
    assert "Wg_ptr" in art_s.repack_fns and "Wu_ptr" in art_s.repack_fns
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.[su](?:8|16)\b", str(art_s.compiled.asm.get("ptx", "")))) == 0
    Y.zero_()
    art_s.kernel(X, Wg, Wu, Sg, Su, Y, M, N, K)
    torch.cuda.synchronize()
    assert (Y - ref_sw).abs().max().item() < 2e-2

    # 2. Gated GEMM
    G = torch.randn((K, M), dtype=torch.float16, device="cuda") * 0.1
    W = torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.1
    ref_g = ((X.float() * G.float().t()) @ W.float()).half()
    gg = extract_graph(
        _a100_gated_gemm_jit, (X, G, W, Y, M, N, K), ce,
        static_weights=("G_ptr",), arch=A100_SPEC, grid=grid, num_warps=4,
    )
    _, g_plans = solve_graph_layouts(gg, A100_SPEC)
    lp_g = next(p for p in g_plans if _is_all_g2s(gg, p) and any(c.prep_action for c in p.contracts.values()))
    art_g = lower_and_compile(
        _a100_gated_gemm_jit,
        JointPlan({}, lp_g, PipelinePlan(num_stages=3, num_warps=4, warp_specialize=False)),
        graph=gg, sample_args=(X, G, W, Y, M, N, K),
        constexprs=ce, grid=grid, static_weights=("G_ptr",), arch=A100_SPEC,
    )
    assert "G_ptr" in art_g.repack_fns
    Y.zero_()
    art_g.kernel(X, G, W, Y, M, N, K)
    torch.cuda.synchronize()
    assert (Y - ref_g).abs().max().item() < 1e-2


@pytest.mark.skipif(not _is_sm80(), reason="Requires SM80 (A100) GPU")
def test_a100_gluon_two_gemm_transpose_and_int8_fa():
    """Verify A100 LayPipe-Gluon Two-GEMM `gemm_transpose_dual` and INT8 FlashAttention `paired_contraction_k`."""
    torch.manual_seed(3)
    # 1. Two-GEMM Transpose (`gemm_transpose_dual`)
    B, STEPS, BM, BN, BK = 4, 4, 64, 64, 64
    A = torch.randn((B, STEPS, BM, BK), dtype=torch.float16, device="cuda") * 0.1
    Bm = torch.randn((B, STEPS, BK, BN), dtype=torch.float16, device="cuda") * 0.1
    D = torch.randn((B, STEPS, BM, BN), dtype=torch.float16, device="cuda") * 0.1
    Out = torch.empty((B, BM, BN), dtype=torch.float16, device="cuda")
    ref_2g = torch.zeros((B, BM, BN), dtype=torch.float32, device="cuda")
    for s in range(STEPS):
        sm = (A[:, s].float() @ Bm[:, s].float()).half().float()
        ref_2g += sm.transpose(-1, -2) @ D[:, s].float()
    ref_2g = ref_2g.half()

    ce2 = {"BM": BM, "BN": BN, "BK": BK, "STEPS": STEPS}
    g2 = extract_graph(_a100_two_gemm_t_jit, (A, Bm, D, Out), ce2, arch=A100_SPEC, grid=(B,), num_warps=4)
    _, p2 = solve_graph_layouts(g2, A100_SPEC)
    lp2 = next(p for p in p2 if _is_all_g2s(g2, p) and any(rw.get("kind") == "gemm_transpose_dual" for rw in p.rewrites))
    art2 = lower_and_compile(
        _a100_two_gemm_t_jit,
        JointPlan({}, lp2, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)),
        graph=g2, sample_args=(A, Bm, D, Out), constexprs=ce2, grid=(B,), arch=A100_SPEC,
    )
    Out.zero_()
    art2.kernel(A, Bm, D, Out)
    torch.cuda.synchronize()
    assert (Out - ref_2g).abs().max().item() < 2e-2

    # 2. INT8 FlashAttention (`paired_contraction_k`)
    BH, Q_LEN, S_LEN, D_HD, BM_F, BN_F = 2, 64, 256, 128, 64, 64
    scale_val = (1.0 / (D_HD ** 0.5)) * 1.44269504 * 0.01
    Q = torch.randint(-8, 8, (BH, Q_LEN, D_HD), dtype=torch.int8, device="cuda")
    K = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    V = torch.randint(-8, 8, (BH, S_LEN, D_HD), dtype=torch.int8, device="cuda")
    VT = V.transpose(-1, -2).contiguous()
    O_nat = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")
    O_lp = torch.empty((BH, Q_LEN, D_HD), dtype=torch.float16, device="cuda")

    cef = {"Q_LEN": Q_LEN, "D": D_HD, "BM": BM_F, "BN": BN_F, "SCALE_VAL": scale_val}
    grid_f = (BH * (Q_LEN // BM_F),)
    _a100_int8_fa_jit[grid_f](Q, K, VT, O_nat, S_LEN, **cef, num_stages=2, num_warps=4)
    torch.cuda.synchronize()

    gf = extract_graph(
        _a100_int8_fa_jit, (Q, K, VT, O_lp, S_LEN), cef,
        static_weights=("VT_ptr",), arch=A100_SPEC, grid=grid_f, num_warps=4,
    )
    _, pf_plans = solve_graph_layouts(gf, A100_SPEC)
    lp_f = next(
        p for p in pf_plans
        if _is_all_g2s(gf, p) and any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites)
        and any(c.prep_action for c in p.contracts.values())
    )
    art_f = lower_and_compile(
        _a100_int8_fa_jit,
        JointPlan({}, lp_f, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False)),
        graph=gf, sample_args=(Q, K, VT, O_lp, S_LEN), constexprs=cef,
        grid=grid_f, static_weights=("VT_ptr",), arch=A100_SPEC,
    )
    assert "VT_ptr" in art_f.repack_fns
    O_lp.zero_()
    art_f.kernel(Q, K, VT, O_lp, S_LEN)
    torch.cuda.synchronize()
    assert (O_lp - O_nat).abs().max().item() < 1e-2


def test_h100_gluon_codegen_invariance():
    """Verify H100 Hopper Gluon lowering stays 100% TMA + WGMMA + mbarrier with zero pointer_params."""
    from laypipe.frontends.triton import extract_ttir_graph

    hopper_marlin_ttir = """
    module {
      tt.func public @marlin_h100(%x_desc: !tt.tensordesc<tensor<64x64xf16>>, %wq_desc: !tt.tensordesc<tensor<64x64xi8>>, %s_ptr: !tt.ptr<f16>, %c_desc: !tt.tensordesc<tensor<64x64xf16>>, %K: i32) {
        %c0 = arith.constant 0 : i32
        %c64 = arith.constant 64 : i32
        %acc0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
        %pid0 = tt.get_program_id x : i32
        %pm = arith.muli %pid0, %c64 : i32
        %pid1 = tt.get_program_id y : i32
        %pn = arith.muli %pid1, %c64 : i32
        %rng = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
        %spn = tt.splat %pn : i32 -> tensor<64xi32>
        %off = arith.addi %spn, %rng : tensor<64xi32>
        %sp = tt.splat %s_ptr : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
        %sc_p = tt.addptr %sp, %off : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
        %sc = tt.load %sc_p : tensor<64x!tt.ptr<f16>>
        %acc = scf.for %k = %c0 to %K step %c64 iter_args(%a = %acc0) -> (tensor<64x64xf32>) : i32 {
          %x = tt.descriptor_load %x_desc[%pm, %k] : !tt.tensordesc<tensor<64x64xf16>> -> tensor<64x64xf16>
          %wq = tt.descriptor_load %wq_desc[%k, %pn] : !tt.tensordesc<tensor<64x64xi8>> -> tensor<64x64xi8>
          %wf = arith.sitofp %wq : tensor<64x64xi8> to tensor<64x64xf16>
          %se = tt.expand_dims %sc {axis = 0 : i32} : tensor<64xf16> -> tensor<1x64xf16>
          %sb = tt.broadcast %se : tensor<1x64xf16> -> tensor<64x64xf16>
          %w = arith.mulf %wf, %sb : tensor<64x64xf16>
          %an = tt.dot %x, %w, %a : tensor<64x64xf16> * tensor<64x64xf16> -> tensor<64x64xf32>
          scf.yield %an : tensor<64x64xf32>
        }
        %out = arith.truncf %acc : tensor<64x64xf32> to tensor<64x64xf16>
        tt.descriptor_store %c_desc[%pm, %pn], %out : !tt.tensordesc<tensor<64x64xf16>>, tensor<64x64xf16>
        tt.return
      }
    }
    """
    gh = extract_ttir_graph(
        hopper_marlin_ttir,
        static_weights=("wq_desc", "s_ptr"),
        arch=H100_SPEC,
        tensor_strides={"x_desc": (4096, 1), "wq_desc": (4096, 1), "c_desc": (4096, 1)},
    )
    _, ph = solve_graph_layouts(gh, H100_SPEC)
    lp_h = next(p for p in ph if _is_all_g2s(gh, p) and any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites))
    res = lower_triton_to_gluon(gh, lp_h, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=False), arch=H100_SPEC)
    assert res.pointer_params == ()
    assert "hopper.warpgroup_mma" in res.source
    assert "tma.async_copy_global_to_shared" in res.source
    assert "ampere.mma_v2" not in res.source


@pytest.mark.skipif(not _is_sm80(), reason="Requires SM80 (A100) GPU")
def test_a100_backend_audit_regressions():
    """Verify race-free Ampere cp.async barriers (S=1..4 & K=64 single-iter), num_warps=4->8 rescaling, and large-W BlockedLayout."""
    from laypipe.backends.triton.lower import _ampere_blocked_layout_expr

    # 1. Large tile width (w=512 fp16) must retain 128-bit vec=8 (not shrink to vec=1)
    blk = _ampere_blocked_layout_expr((64, 512), 16, num_warps=4)
    assert "size_per_thread=[1, 8]" in blk

    # 2. Race-free Ampere pipeline across S=1,2,3,4 + K=64 (1 iter < S-1) + num_warps=4->8 rescaling
    torch.manual_seed(9)
    M, N, K, BM, BN, BK = 128, 128, 64, 64, 64, 64
    X = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.05
    Wq = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
    S_vec = torch.rand((N,), dtype=torch.float16, device="cuda") * 0.2 + 0.1
    Y = torch.empty((M, N), dtype=torch.float16, device="cuda")
    ref = (X.float() @ (Wq.float() * S_vec.float()[None, :])).half()
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_a100_marlin_int8_jit, (X, Wq, S_vec, Y, M, N, K), ce, static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC, grid=grid, num_warps=4)
    _, plans = solve_graph_layouts(g, A100_SPEC)
    lp = sorted([p for p in plans if _is_all_g2s(g, p)], key=lambda p: (resource_key(p), p.tag))[0]

    for stg, nw in [(1, 4), (2, 4), (3, 4), (4, 4), (2, 8)]:
        jp = JointPlan({}, lp, PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False))
        art = lower_and_compile(
            _a100_marlin_int8_jit, jp, graph=g, sample_args=(X, Wq, S_vec, Y, M, N, K),
            constexprs=ce, grid=grid, static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC,
        )
        # Verify explicit CTA barrier follows wait_group in emitted Gluon source
        assert "async_copy.wait_group" in art.gluon_source and "gl.barrier()" in art.gluon_source
        Y.zero_()
        art.kernel(X, Wq, S_vec, Y, M, N, K)
        torch.cuda.synchronize()
        assert (Y - ref).abs().max().item() < 2e-2, f"Failed for stg={stg}, nw={nw}"
