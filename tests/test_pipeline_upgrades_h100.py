"""Unit & H100 E2E verification tests for LayPipe Pipeline Upgrades (P0 + P1).

Covers:
1. Core (DSL-agnostic): Heterogeneous SchedGraph, Cliff-Constrained Knapsack asymmetric depth solver,
   2-Consumer Split-M / Ping-Pong WS synthesis, Sub-K & Async-WGMMA detection, hard gates, and
   `ptxas`-feedback dynamic `setmaxnreg` rescue & 2-CTA occupancy unlock.
2. H100 TileLang E2E: Sub-K micro-pipelining on GF(2)-prepacked Marlin, Multi-GEMM Async WGMMA overlap
   on W8A16 SwiGLU, 1-Group per-buffer `last_use` prefetch, and Knapsack WS on DeepSeek-V3 MLA.
3. H100 Triton/Gluon E2E: 2-Consumer Split-M & Ping-Pong WS on FP16 FlashAttention, Sub-K micro-pipelining
   on GF(2)-prepacked Marlin & Gated GEMM, and Multi-Depth Knapsack 1-Group & WS on DeepSeek-V3 MLA.
"""

from __future__ import annotations

import math
import pytest
import torch

from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import (
    A100_SPEC,
    CarrierContract,
    Edge,
    Graph,
    H100_SPEC,
    JointPlan,
    LayoutPlan,
    LoopInfo,
    Node,
    PipelinePlan,
    PtxasLedger,
)
from laypipe.core.pipeline import (
    SchedBuf,
    check_hard_gates,
    materialize_sched_graph,
    solve_knapsack_versions,
    synthesize_pipelines,
)
from laypipe.core.tuner import (
    pipeline_mode_tag,
    ptxas_guided_tune,
    suggest_ws_reg_profile,
)


def _is_h100() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 9


# ---------------------------------------------------------------------------
# 1. Core (100% DSL-Agnostic) Unit Tests
# ---------------------------------------------------------------------------

def test_knapsack_versions_mla_and_2cta_cliff():
    """Verify Cliff-Constrained Knapsack finds asymmetric vectors unreachable by symmetric staging."""
    # DeepSeek-V3 MLA scenario: Q_s(32K) + Qpe_s(4K) = 36K fixed;
    # in-loop: K_s(32K, early), Kpe_s(4K, early), VT_s(32K, non-early).
    # Symmetric d=3 = 36 + 3*68 = 240K > 227K (OOM!); Knapsack must find (VT=3, K=2, Kpe=4) <= 227K!
    bufs = [
        SchedBuf(0, 10, "K_s", "shared", 32 * 1024, 0, 0, "in_loop", True, True, True, 2),
        SchedBuf(1, 11, "Kpe_s", "shared", 4 * 1024, 0, 0, "in_loop", True, True, True, 3),
        SchedBuf(2, 12, "VT_s", "shared", 32 * 1024, 0, 0, "in_loop", True, False, True, 8),
    ]
    sols = solve_knapsack_versions(
        bufs,
        early_edges={10, 11},
        first_use_ranks={"K_s": 0, "Kpe_s": 1, "VT_s": 5},
        fixed_smem_bytes=36 * 1024,
        arch=H100_SPEC,
        max_depth=4,
        is_ws=True,
    )
    assert sols, "Expected at least one Knapsack asymmetric depth vector for MLA"
    # Must discover an asymmetric vector where Kpe_s gets deeper depth (4) & VT_s gets 3 while total <= 227K!
    has_deep_kpe_vt = any(
        v[11] == 4 and v[12] >= 3 and (36 * 1024 + v[10] * 32768 + v[11] * 4096 + v[12] * 32768) <= H100_SPEC.smem_cap_bytes
        for v in sols
    )
    assert has_deep_kpe_vt, f"Expected (VT>=3, Kpe=4) Knapsack vector, got {sols}"

    # 2-CTA occupancy cliff scenario (SwiGLU 128x128x64: X=16K non-early, Wg=8K early, Wu=8K early;
    # symmetric d=4 = 128K > 116K cliff, Knapsack discovers <= 116K with V_X=4, V_Wg/Wu in {2,3}!)
    bufs_sw = [
        SchedBuf(0, 20, "X_s", "shared", 16 * 1024, 0, 0, "in_loop", True, False, True, 6),
        SchedBuf(1, 21, "Wg_s", "shared", 8 * 1024, 0, 0, "in_loop", True, True, True, 2),
        SchedBuf(2, 22, "Wu_s", "shared", 8 * 1024, 0, 0, "in_loop", True, True, True, 4),
    ]
    sols_sw = solve_knapsack_versions(
        bufs_sw,
        early_edges={21, 22},
        first_use_ranks={"Wg_s": 0, "X_s": 1, "Wu_s": 2},
        fixed_smem_bytes=0,
        arch=H100_SPEC,
        max_depth=4,
        is_ws=True,
    )
    under_cliff = [
        v for v in sols_sw
        if (v[20] * 16384 + v[21] * 8192 + v[22] * 8192 + (v[20] + v[21] + v[22]) * 16) <= H100_SPEC.smem_2cta_cliff_bytes
        and v[20] == 4
    ]
    assert under_cliff, f"Expected SwiGLU 2-CTA cliff Knapsack vector with V_X=4, got {sols_sw}"


def test_hard_gates_2consumer_pingpong_subk_and_setmaxnreg():
    """Verify physical legality walls and dynamic `setmaxnreg` rescue + 2-CTA unlock."""
    nodes = {
        0: Node(0, "load", "K_ld", loop_id=0, shape=(64, 128), dtype="float16", elem_bits=16),
        1: Node(1, "load", "V_ld", loop_id=0, shape=(64, 128), dtype="float16", elem_bits=16),
        2: Node(2, "load", "Q_ld", loop_id=None, phase="prologue", shape=(128, 128), dtype="float16", elem_bits=16),
        3: Node(3, "wgmma", "QK", loop_id=0, shape=(128, 64), dtype="float32", elem_bits=32),
        4: Node(4, "reduce", "rmax", loop_id=0, shape=(128,), dtype="float32", elem_bits=32, attrs={"axis": 1}),
        5: Node(5, "elem", "exp2", loop_id=0, shape=(128, 64), dtype="float32", elem_bits=32, attrs={"op": "math.exp2"}),
        6: Node(6, "wgmma", "PV", loop_id=0, shape=(128, 128), dtype="float32", elem_bits=32),
    }
    edges = {
        0: Edge(0, 2, 3, "lhs", shape=(128, 128), dtype="float16", elem_bits=16, buffer_name="Q_s"),
        1: Edge(1, 0, 3, "rhs", shape=(64, 128), dtype="float16", elem_bits=16, view_perm=(1, 0), buffer_name="K_s"),
        2: Edge(2, 3, 4, "in", shape=(128, 64), dtype="float32", elem_bits=32),
        3: Edge(3, 4, 5, "in", shape=(128,), dtype="float32", elem_bits=32),
        4: Edge(4, 5, 6, "lhs", shape=(128, 64), dtype="float16", elem_bits=16),
        5: Edge(5, 1, 6, "rhs", shape=(64, 128), dtype="float16", elem_bits=16, buffer_name="V_s"),
    }
    g = Graph("fa16_synth", "triton", nodes, edges, {0: LoopInfo(0, 1, 64, True, "k", 64)}, attrs={"num_warps": 8})
    contracts = {
        0: CarrierContract(0, "shared", None, 0, "prologue", tile_bytes=128 * 128 * 2, can_async_copy=True),
        1: CarrierContract(1, "shared", 0, 1, "in_loop", tile_bytes=64 * 128 * 2, can_async_copy=True, last_use_op=3, early_release=True),
        2: CarrierContract(2, "reg", 0, 1, "in_loop"),
        3: CarrierContract(3, "reg", 0, 1, "in_loop"),
        4: CarrierContract(4, "reg", 0, 1, "in_loop"),
        5: CarrierContract(5, "shared", 0, 1, "in_loop", tile_bytes=64 * 128 * 2, can_async_copy=True, last_use_op=6, early_release=False),
    }
    lp = LayoutPlan("fa16_rs", contracts=contracts)

    sg = materialize_sched_graph(g, lp, H100_SPEC)
    assert sg.has_heavy_sfu, "FA16 must be classified as heavy SFU"
    assert sg.can_split_m_2cons, "BM=128 FA16 must be 2-Consumer Split-M eligible"
    assert sg.sub_k_candidates == (), "Softmax QK->reduce->PV must NOT be Sub-K sliceable!"

    pipes = synthesize_pipelines(g, lp, H100_SPEC, max_stages=3, num_warps=8)
    assert any(p.warp_specialize and p.num_consumer_groups == 2 and not p.ping_pong for p in pipes)
    assert any(p.warp_specialize and p.num_consumer_groups == 2 and p.ping_pong for p in pipes)

    # Hard gates: reject 2-Consumer & Ping-Pong on A100 and on 4-warp plans
    p_2c = next(p for p in pipes if p.num_consumer_groups == 2 and p.ping_pong)
    ok_h100, _ = check_hard_gates(g, JointPlan({}, lp, p_2c, reg_profile=(40, 232)), H100_SPEC, sgraph=sg)
    assert ok_h100
    ok_a100, _ = check_hard_gates(g, JointPlan({}, lp, p_2c), A100_SPEC, sgraph=sg)
    assert not ok_a100
    ok_4w, _ = check_hard_gates(g, JointPlan({}, lp, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True, num_consumer_groups=2)), H100_SPEC, sgraph=sg)
    assert not ok_4w
    ok_aw_a100, _ = check_hard_gates(g, JointPlan({}, lp, PipelinePlan(num_stages=2, num_warps=4, async_wgmma_overlap=True)), A100_SPEC, sgraph=sg)
    assert not ok_aw_a100

    # Dynamic setmaxnreg: spill rescue & 2-CTA occupancy unlock
    jp_ws = JointPlan({}, lp, PipelinePlan(num_stages=2, num_warps=4, warp_specialize=True))
    rp_rescue = suggest_ws_reg_profile(jp_ws, PtxasLedger(regs_per_thread=248, spill_bytes=128, smem_bytes=48000, cta_per_sm=1), H100_SPEC, mode="rescue")
    assert rp_rescue == (24, 240)
    rp_occ = suggest_ws_reg_profile(jp_ws, PtxasLedger(regs_per_thread=96, spill_bytes=0, smem_bytes=48000, cta_per_sm=1), H100_SPEC, mode="occupancy")
    assert rp_occ is not None and (128 * rp_occ[0] + 128 * rp_occ[1]) <= H100_SPEC.reg_file_per_sm // 2

    # Verify dynamic setmaxnreg rescues a spilled WS plan inside `ptxas_guided_tune`!
    seen_profiles: list[tuple[int, int] | None] = []

    def _compile_rescue(jp: JointPlan):
        seen_profiles.append(jp.reg_profile)
        sp = 256 if (jp.pipeline.warp_specialize and jp.reg_profile is None) else 0
        led = PtxasLedger(regs_per_thread=168, spill_bytes=sp, smem_bytes=80 * 1024, cta_per_sm=1, tma_cp_count=2, raw_ptx_sha256="ok")
        return jp, led, f"{pipeline_mode_tag(jp.pipeline)}_{jp.reg_profile}"

    res = ptxas_guided_tune(
        {(("BM", 128), ("BK", 64)): (g, [lp])},
        _compile_rescue,
        lambda art, jp: (0.39 if jp.pipeline.num_consumer_groups == 2 else 0.47, 0.0, 0.0, True),
        H100_SPEC,
        budget=8,
        max_stages=3,
        per_bucket=4,
        include_native=False,
        include_ws_profiles=True,
    )
    assert res.best is not None
    assert res.stats["reg_refinements"] >= 1, f"Expected dynamic setmaxnreg rescue, stats={res.stats}"
    assert res.best.plan.pipeline.num_consumer_groups == 2


# ---------------------------------------------------------------------------
# 2. H100 TileLang E2E GPU Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _is_h100(), reason="Requires NVIDIA H100 (sm_90a)")
def test_h100_tilelang_subk_marlin_and_async_swiglu():
    """Verify TileLang Sub-K micro-pipeline on GF(2)-prepacked Marlin + Async WGMMA overlap on W8A16 SwiGLU."""
    from benchmarks.bench_joint_ablation import _make_marlin_pf, _make_w8a16_swiglu_pf
    from laypipe.backends.tilelang import extract_graph, lower_and_compile

    torch.manual_seed(0)
    M, N, K = 512, 512, 512
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    S = torch.randn(N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref_m = (X @ (Wq.half() * S[None, :])).half()

    pf_m = _make_marlin_pf(M, N, K, 64, 64, 64, 128)
    g_m = extract_graph(pf_m, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_m = solve_graph_layouts(g_m, H100_SPEC)
    lp_dual = next(
        p for p in plans_m
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    pipes_m = synthesize_pipelines(g_m, lp_dual, H100_SPEC, max_stages=3, num_warps=4)
    p_subk = next(p for p in pipes_m if not p.warp_specialize and p.k_sub_stages == 2)

    art_m = lower_and_compile(pf_m, JointPlan({"BM": 64, "BN": 64, "BK": 64}, lp_dual, p_subk), graph=g_m, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    assert "wgmma_gemm" in art_m.ir_str and "wait_wgmma" in art_m.ir_str
    assert "Wq_s_lp_f_sub" in art_m.ir_str, "PrepackHBM intermediate fragment must be co-sliced with W_f"
    Wq_p = art_m.repack_fns["Wq_t"](Wq) if "Wq_t" in art_m.repack_fns else Wq
    Y.zero_()
    art_m.kernel(X, Wq_p, S, Y)
    torch.cuda.synchronize()
    assert (Y - ref_m).abs().max().item() < 1e-2

    # Regression: PrepackHBM + WS + Sub-K (`k_sub=2`, 256 threads `128x128x64`) must co-slice `Wq_s_lp_f`
    # cleanly without TileLang WS LayoutInference 16B mismatch (`err == 0.0`)!
    pf_m256 = _make_marlin_pf(M, N, K, 128, 128, 64, 256)
    g_m256 = extract_graph(pf_m256, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, plans_m256 = solve_graph_layouts(g_m256, H100_SPEC)
    lp_dual256 = next(
        p for p in plans_m256
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    pipes_m256 = synthesize_pipelines(g_m256, lp_dual256, H100_SPEC, max_stages=3, num_warps=8)
    p_ws_subk = next(p for p in pipes_m256 if p.warp_specialize and p.k_sub_stages == 2)
    art_m256 = lower_and_compile(
        pf_m256, JointPlan({"BM": 128, "BN": 128, "BK": 64}, lp_dual256, p_ws_subk),
        graph=g_m256, static_weights=("Wq_t", "S_t"), arch=H100_SPEC,
    )
    Wq_p256 = art_m256.repack_fns["Wq_t"](Wq)
    Y.zero_()
    art_m256.kernel(X, Wq_p256, S, Y)
    torch.cuda.synchronize()
    assert (Y - ref_m).abs().max().item() < 1e-2

    # W8A16 SwiGLU multi-GEMM Async WGMMA overlap (dequant Wu || WGMMA Cg!)
    Wg = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Wu = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Sg = torch.randn(N, device="cuda", dtype=torch.float16) * 0.05
    Su = torch.randn(N, device="cuda", dtype=torch.float16) * 0.05
    ref_sw = (torch.nn.functional.silu((X @ (Wg.half() * Sg[None, :])).float()) * (X @ (Wu.half() * Su[None, :])).float()).half()

    pf_sw = _make_w8a16_swiglu_pf(M, N, K, 64, 64, 64, 128)
    g_sw = extract_graph(pf_sw, static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"), arch=H100_SPEC)
    _, plans_sw = solve_graph_layouts(g_sw, H100_SPEC)
    lp_sw = next(
        p for p in plans_sw
        if len([rw for rw in p.rewrites if rw.get("kind") == "wgmma_bilinear_dual"]) >= 2
        and not materialize_sched_graph(g_sw, p, H100_SPEC).has_inloop_g2r
    )
    pipes_sw = synthesize_pipelines(g_sw, lp_sw, H100_SPEC, max_stages=3, num_warps=4)
    p_aw = next(p for p in pipes_sw if not p.warp_specialize and p.k_sub_stages == 1 and p.async_wgmma_overlap)
    art_sw = lower_and_compile(pf_sw, JointPlan({"BM": 64, "BN": 64, "BK": 64}, lp_sw, p_aw), graph=g_sw, static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"), arch=H100_SPEC)
    assert "wgmma_gemm" in art_sw.ir_str and "wait_wgmma" in art_sw.ir_str
    assert "tl_pipelined_num_stages" in art_sw.ir_str
    Wg_p = art_sw.repack_fns["Wgq_t"](Wg) if "Wgq_t" in art_sw.repack_fns else Wg
    Wu_p = art_sw.repack_fns["Wuq_t"](Wu) if "Wuq_t" in art_sw.repack_fns else Wu
    Y.zero_()
    art_sw.kernel(X, Wg_p, Sg, Wu_p, Su, Y)
    torch.cuda.synchronize()
    assert (Y - ref_sw).abs().max().item() < 5e-2


@pytest.mark.skipif(not _is_h100(), reason="Requires NVIDIA H100 (sm_90a)")
def test_h100_tilelang_knapsack_ws_mla():
    """Verify TileLang Knapsack asymmetric depth WS on DeepSeek-V3 MLA (`V_K=2, V_VT=3, V_Kpe=4` <= 227K)."""
    from benchmarks.bench_joint_ablation import _make_fp8_mla_pf
    from laypipe.backends.tilelang import extract_graph, lower_and_compile

    torch.manual_seed(0)
    B, H, Sq, D, D_pe = 2, 128, 512, 512, 64
    Q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpe = (torch.randn(B, H, D_pe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    K_t = (torch.randn(B, Sq, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpe = (torch.randn(B, Sq, D_pe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V_t = (torch.randn(B, Sq, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    VT = V_t.transpose(1, 2).contiguous()
    O = torch.empty(B, H, D, device="cuda", dtype=torch.float16)
    sc = 1.0 / math.sqrt(D + D_pe)
    ref = (torch.softmax((Q[0].float() @ K_t[0].float().T + Qpe[0].float() @ Kpe[0].float().T) * sc, dim=-1) @ V_t[0].float()).half()

    pf = _make_fp8_mla_pf(B, H, Sq, D, D_pe, 64, 64, 128)
    g = extract_graph(pf, static_weights=("VT_t",), arch=H100_SPEC)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp_pk = next(p for p in plans if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites))
    pipes = synthesize_pipelines(g, lp_pk, H100_SPEC, max_stages=4, num_warps=4)
    p_knap = next(p for p in pipes if p.warp_specialize and len(set(p.versions.values())) >= 2 and max(p.versions.values()) >= 3)

    art = lower_and_compile(pf, JointPlan({"BM": 64, "BK": 64}, lp_pk, p_knap), graph=g, static_weights=("VT_t",), arch=H100_SPEC)
    VT_p = art.repack_fns["VT_t"](VT) if "VT_t" in art.repack_fns else VT
    O.zero_()
    art.kernel(Q, Qpe, K_t, Kpe, VT_p, O)
    torch.cuda.synchronize()
    assert (O[0] - ref).abs().max().item() < 5e-2


# ---------------------------------------------------------------------------
# 3. H100 Triton/Gluon E2E GPU Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _is_h100(), reason="Requires NVIDIA H100 (sm_90a)")
def test_h100_gluon_2consumer_split_m_and_pingpong_fa16():
    """Verify Triton/Gluon automatic lowering to Hopper 2-Consumer Split-M & Ping-Pong WS on FP16 FlashAttention."""
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor
    from laypipe.backends.triton import extract_graph, lower_and_compile

    @triton.jit
    def fa16_tma_kernel(Q_desc, K_desc, V_desc, O_desc, H, S, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
        pid_h = tl.program_id(0)
        bid = tl.program_id(1)
        q_row = bid * H + pid_h * BM
        q = Q_desc.load([q_row, 0])
        acc_o = tl.zeros([BM, D], dtype=tl.float32)
        m_i = tl.full([BM], -1e9, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        for k in range(0, S, BK):
            k_tile = K_desc.load([bid * S + k, 0])
            v_tile = V_desc.load([bid * S + k, 0])
            qk = tl.dot(q, tl.trans(k_tile))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2((m_i - m_new) * SCALE)
            p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float16), v_tile)
        O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))

    torch.manual_seed(0)
    B, H, Sq, D = 2, 256, 512, 128
    BM, BK = 128, 64
    scale_fa = 1.4426950408889634 / math.sqrt(D)
    Q = torch.randn(B * H, D, device="cuda", dtype=torch.float16) * 0.4
    K_t = torch.randn(B * Sq, D, device="cuda", dtype=torch.float16) * 0.4
    V_t = torch.randn(B * Sq, D, device="cuda", dtype=torch.float16) * 0.4
    O = torch.empty(B * H, D, device="cuda", dtype=torch.float16)
    ref0 = (torch.softmax((Q[:H].float() @ K_t[:Sq].float().T) / math.sqrt(D), dim=-1) @ V_t[:Sq].float()).half()

    dq = TensorDescriptor.from_tensor(Q, [BM, D])
    dk = TensorDescriptor.from_tensor(K_t, [BK, D])
    dv = TensorDescriptor.from_tensor(V_t, [BK, D])
    do = TensorDescriptor.from_tensor(O, [BM, D])
    ce = {"BM": BM, "BK": BK, "D": D, "SCALE": scale_fa}
    grid = (H // BM, B)

    g = extract_graph(fa16_tma_kernel, (dq, dk, dv, do, H, Sq), ce, arch=H100_SPEC, grid=grid, num_warps=8)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp = plans[0]
    pipes = synthesize_pipelines(g, lp, H100_SPEC, max_stages=3, num_warps=8)

    for pp_flag in (False, True):
        p_2c = next(p for p in pipes if p.warp_specialize and p.num_consumer_groups == 2 and p.ping_pong == pp_flag)
        art = lower_and_compile(
            fa16_tma_kernel,
            JointPlan({"BM": BM, "BK": BK}, lp, p_2c),
            sample_args=(dq, dk, dv, do, H, Sq),
            constexprs=ce,
            graph=g,
            arch=H100_SPEC,
            grid=grid,
        )
        assert "worker_num_warps=[4, 4]" in art.gluon_source
        assert "count=2)" in art.gluon_source
        if pp_flag:
            assert "_tok0" in art.gluon_source and "_tok1" in art.gluon_source
        O.zero_()
        art.kernel(dq, dk, dv, do, H, Sq)
        torch.cuda.synchronize()
        assert (O[:H] - ref0).abs().max().item() < 5e-3


@pytest.mark.skipif(not _is_h100(), reason="Requires NVIDIA H100 (sm_90a)")
def test_h100_gluon_subk_marlin_gf2_and_knapsack_1g_mla():
    """Verify Triton/Gluon Sub-K on GF(2)-prepacked Marlin + Multi-Depth Knapsack 1G on DeepSeek-V3 MLA."""
    from tests.test_triton_gluon_lowering import _marlin_w8a16_jit, _mla_fp8_jit
    from triton.tools.tensor_descriptor import TensorDescriptor
    from laypipe.backends.triton import extract_graph, lower_and_compile

    torch.manual_seed(0)
    # 1. Marlin W8A16 GF(2) 128b Prepack + Sub-K (`BK=128, k_sub_stages=2 -> sub_k=64`, strip_K=64 aligned!)
    M, N, K = 256, 256, 512
    BM, BN, BK = 128, 64, 128
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    S = torch.randn(N, device="cuda", dtype=torch.float16) * 0.1
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref_m = (X @ (Wq.half() * S[None, :])).half()

    dx = TensorDescriptor.from_tensor(X, [BM, BK])
    dw = TensorDescriptor.from_tensor(Wq, [BK, BN])
    dy = TensorDescriptor.from_tensor(Y, [BM, BN])
    ce_m = {"BM": BM, "BN": BN, "BK": BK}
    grid_m = (M // BM, N // BN)

    g_m = extract_graph(_marlin_w8a16_jit, (dx, dw, S, dy, K), ce_m, static_weights=("wq_desc", "s_ptr"), arch=H100_SPEC, grid=grid_m, num_warps=4)
    _, plans_m = solve_graph_layouts(g_m, H100_SPEC)
    lp_dual = next(
        p for p in plans_m
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )
    pipes_m = synthesize_pipelines(g_m, lp_dual, H100_SPEC, max_stages=3, num_warps=4)
    p_subk = next(p for p in pipes_m if not p.warp_specialize and p.k_sub_stages == 2)

    art_m = lower_and_compile(
        _marlin_w8a16_jit,
        JointPlan({"BM": BM, "BN": BN, "BK": BK}, lp_dual, p_subk),
        sample_args=(dx, dw, S, dy, K),
        constexprs=ce_m,
        graph=g_m,
        static_weights=("wq_desc", "s_ptr"),
        arch=H100_SPEC,
        grid=grid_m,
    )
    assert "for _ks in gl.static_range(2):" in art_m.gluon_source
    assert ".slice(_ks * 64, 64" in art_m.gluon_source
    assert "_reinterpret(" in art_m.gluon_source
    assert "is_async=True" not in art_m.gluon_source
    Y.zero_()
    art_m.kernel(dx, dw, S, dy, K)
    torch.cuda.synchronize()
    assert (Y - ref_m).abs().max().item() < 1e-2

    # 2. DeepSeek-V3 MLA Multi-Depth Knapsack 1-Group (`len(set(versions.values())) >= 2`)
    H, Sq, D, D_pe = 128, 512, 512, 64
    Q = (torch.randn(H, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Qpe = (torch.randn(H, D_pe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    K_t = (torch.randn(Sq, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpe = (torch.randn(Sq, D_pe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    V_t = (torch.randn(Sq, D, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    VT = V_t.T.contiguous()
    O = torch.empty(H, D, device="cuda", dtype=torch.float16)
    sc = 1.4426950408889634 / math.sqrt(D + D_pe)
    ref_mla = (torch.softmax((Q.float() @ K_t.float().T + Qpe.float() @ Kpe.float().T) / math.sqrt(D + D_pe), dim=-1) @ V_t.float()).half()

    dq = TensorDescriptor.from_tensor(Q, [64, D])
    dqpe = TensorDescriptor.from_tensor(Qpe, [64, D_pe])
    dk = TensorDescriptor.from_tensor(K_t, [64, D])
    dkpe = TensorDescriptor.from_tensor(Kpe, [64, D_pe])
    dvt = TensorDescriptor.from_tensor(VT, [D, 64])
    do = TensorDescriptor.from_tensor(O, [64, D])
    ce_mla = {"BM": 64, "BK": 64, "D": D, "DPE": D_pe, "SCALE": sc}
    grid_mla = (H // 64,)

    g_mla = extract_graph(_mla_fp8_jit, (dq, dqpe, dk, dkpe, dvt, do, Sq), ce_mla, static_weights=("vt_desc",), arch=H100_SPEC, grid=grid_mla, num_warps=4)
    _, plans_mla = solve_graph_layouts(g_mla, H100_SPEC)
    lp_mla = next(p for p in plans_mla if any(rw.get("kind") == "paired_contraction_k" for rw in p.rewrites))
    pipes_mla = synthesize_pipelines(g_mla, lp_mla, H100_SPEC, max_stages=4, num_warps=4)
    p_knap_1g = next(p for p in pipes_mla if (not p.warp_specialize) and len(set(p.versions.values())) >= 2)

    art_mla = lower_and_compile(
        _mla_fp8_jit,
        JointPlan({"BM": 64, "BK": 64}, lp_mla, p_knap_1g),
        sample_args=(dq, dqpe, dk, dkpe, dvt, do, Sq),
        constexprs=ce_mla,
        graph=g_mla,
        static_weights=("vt_desc",),
        arch=H100_SPEC,
        grid=grid_mla,
    )
    assert "_bars_g1" in art_mla.gluon_source, "Expected multi-depth Knapsack mbarrier groups in 1G Gluon"
    O.zero_()
    art_mla.kernel(dq, dqpe, dk, dkpe, dvt, do, Sq)
    torch.cuda.synchronize()
    assert (O - ref_mla).abs().max().item() < 5e-2


def test_propagate_async_wgmma_partial_drain_retains_newest():
    """Verify `_propagate_async_wgmma_deps` keeps newest in-flight WGMMA deps across `wait_wgmma(1)`."""
    from laypipe.backends.tilelang.pipeline_lower import _StmtInfo, _propagate_async_wgmma_deps

    infos = [
        _StmtInfo("wgmma_async", frozenset({"W0", "X_s"}), frozenset({"C_f"}), False),
        _StmtInfo("wgmma_async", frozenset({"W1", "X_s"}), frozenset({"C_f"}), False),
        _StmtInfo("wait_wgmma", frozenset(), frozenset(), False, wait_pending=1),
        _StmtInfo("wgmma_async", frozenset({"W2", "X_s"}), frozenset({"C_f"}), False),
        _StmtInfo("wait_wgmma", frozenset(), frozenset(), False, wait_pending=0),
    ]
    prop = _propagate_async_wgmma_deps(infos)
    # wait_wgmma(1) covers W0, W1, X_s; wait_wgmma(0) MUST still retain W1 (kept pending by wait(1)) + W2 + X_s!
    assert {"W0", "W1", "X_s"}.issubset(prop[2].reads)
    assert {"W1", "W2", "X_s"}.issubset(prop[4].reads)
    assert "C_f" in prop[4].writes


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_triton_rs_wgmma_sync_no_war_race():
    """Regression: RS-WGMMA (`a_is_smem=False`) must never emit `is_async=True` across loop back-edges or Sub-K."""
    from tests.test_triton_gluon_lowering import _marlin_w8a16_jit
    from triton.tools.tensor_descriptor import TensorDescriptor
    from laypipe.backends.triton import extract_graph, lower_and_compile

    torch.manual_seed(0)
    M, N, K = 512, 512, 512
    BM, BN, BK = 128, 128, 64
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    dx = TensorDescriptor.from_tensor(X, [BM, BK])
    dw = TensorDescriptor.from_tensor(Wq, [BK, BN])
    dy = TensorDescriptor.from_tensor(Y, [BM, BN])
    ce = {"BM": BM, "BN": BN, "BK": BK}
    grid = (M // BM, N // BN)

    g = extract_graph(_marlin_w8a16_jit, (dx, dw, S, dy, K), ce, static_weights=("wq_desc", "s_ptr"), arch=H100_SPEC, grid=grid, num_warps=8)
    _, plans = solve_graph_layouts(g, H100_SPEC)
    lp = next(
        p for p in plans
        if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites)
        and any(c.call_action == "mech2_prepack_hbm_shared" for c in p.contracts.values())
    )

    for pp in (
        PipelinePlan(num_stages=3, num_warps=8, warp_specialize=True),
        PipelinePlan(num_stages=2, num_warps=8, warp_specialize=False, per_buf_last_use_prefetch=True),
    ):
        art = lower_and_compile(
            _marlin_w8a16_jit,
            JointPlan({"BM": BM, "BN": BN, "BK": BK}, lp, pp),
            sample_args=(dx, dw, S, dy, K),
            constexprs=ce,
            graph=g,
            static_weights=("wq_desc", "s_ptr"),
            arch=H100_SPEC,
            grid=grid,
        )
        assert "is_async=True" not in art.gluon_source, f"RS-WGMMA emitted unsafe is_async=True for {pp}"
        pre = {k: rfn(Wq) for k, rfn in art.repack_fns.items()}
        launch = art.prepare_launch(dx, dw, S, dy, K, grid=grid, prepacked=pre)
        for _ in range(30):
            Y.zero_()
            launch()
            torch.cuda.synchronize()
            assert (Y - ref).abs().max().item() < 2e-2
