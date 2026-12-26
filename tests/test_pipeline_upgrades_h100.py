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


@pytest.mark.skipif(not _is_h100(), reason="Requires Hopper H100 GPU")
def test_tilelang_2consumer_pingpong_and_core_parity_h100():
    """Verify Core is 100% DSL-agnostic and TileLang honors 2-Consumer Split-M + Cross-WG Ping-Pong + producer_transpose."""
    import math
    import pathlib
    import tilelang.language as T
    from benchmarks.bench_joint_ablation import _make_fp8_fa_online_v_pf
    from laypipe.backends.tilelang import extract_graph, lower_and_compile

    # 1. Core must contain zero `graph.frontend` branches
    core_dir = pathlib.Path(__file__).resolve().parents[1] / "laypipe" / "core"
    for p in core_dir.glob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert ".frontend ==" not in src and ".frontend !=" not in src, f"Core frontend branch in {p.name}"

    torch.manual_seed(7)
    BH, S, D = 4, 512, 128
    scale = 1.4426950408889634 / math.sqrt(D)

    def _pf16_fn(Q_t, K_t, V_t, O_t):
        with T.Kernel(S // 128, BH, threads=256) as (bx, by):
            Q_s = T.alloc_shared((128, D), "float16")
            K_s = T.alloc_shared((64, D), "float16")
            V_s = T.alloc_shared((64, D), "float16")
            S_f = T.alloc_fragment((128, 64), "float16")
            acc_s = T.alloc_fragment((128, 64), "float32")
            acc_o = T.alloc_fragment((128, D), "float32")
            O_s = T.alloc_shared((128, D), "float16")
            m_max = T.alloc_fragment((128,), "float32")
            m_prev = T.alloc_fragment((128,), "float32")
            m_scale = T.alloc_fragment((128,), "float32")
            s_sum = T.alloc_fragment((128,), "float32")
            logsum = T.alloc_fragment((128,), "float32")
            T.copy(Q_t[by, bx * 128:(bx + 1) * 128, :], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(logsum, 0.0)
            T.fill(m_max, -1e9)
            for k in T.Pipelined(S // 64, num_stages=2):
                T.copy(K_t[by, k * 64:(k + 1) * 64, :], K_s)
                T.copy(V_t[by, k * 64:(k + 1) * 64, :], V_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                T.copy(m_max, m_prev)
                T.reduce_max(acc_s, m_max, dim=1, clear=False)
                for i in T.Parallel(128):
                    m_scale[i] = T.exp2((m_prev[i] - m_max[i]) * scale)
                for i, j in T.Parallel(128, 64):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_max[i]) * scale)
                T.reduce_sum(acc_s, s_sum, dim=1)
                for i in T.Parallel(128):
                    logsum[i] = logsum[i] * m_scale[i] + s_sum[i]
                T.copy(acc_s, S_f)
                for i, j in T.Parallel(128, D):
                    acc_o[i, j] *= m_scale[i]
                T.gemm(S_f, V_s, acc_o)
            for i, j in T.Parallel(128, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * 128:(bx + 1) * 128, :])

    _pf16_fn.__annotations__ = {
        "Q_t": T.Tensor((BH, S, D), "float16"),
        "K_t": T.Tensor((BH, S, D), "float16"),
        "V_t": T.Tensor((BH, S, D), "float16"),
        "O_t": T.Tensor((BH, S, D), "float16"),
    }
    pf16 = T.prim_func(_pf16_fn)

    # 2. TileLang FP16 FlashAttention: 2-Consumer Split-M & Ping-Pong via T.WSSchedule + shared.barrier
    g16 = extract_graph(pf16, static_weights=(), arch=H100_SPEC)
    _, plans16 = solve_graph_layouts(g16, H100_SPEC)
    lp16 = next(p for p in plans16 if not p.native_equivalent)
    sg16 = materialize_sched_graph(g16, lp16, H100_SPEC)
    assert sg16.can_split_m_2cons
    pipes16 = synthesize_pipelines(g16, lp16, H100_SPEC, max_stages=3, num_warps=8)

    Q16 = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.2
    K16 = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.2
    V16 = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.2
    ref16 = torch.nn.functional.scaled_dot_product_attention(
        Q16.unsqueeze(0), K16.unsqueeze(0), V16.unsqueeze(0), scale=D ** -0.5
    ).squeeze(0)

    for pp_flag in (False, True):
        pp = next(p for p in pipes16 if p.warp_specialize and p.num_consumer_groups == 2 and p.ping_pong == pp_flag and p.num_stages == 2)
        art = lower_and_compile(pf16, JointPlan({"BM": 128, "BN": 64}, lp16, pp), graph=g16, arch=H100_SPEC)
        assert art.ledger.spill_bytes == 0
        assert ("lp_pp_tok" in art.cuda_source) == pp_flag
        O16 = torch.empty(BH, S, D, device="cuda", dtype=torch.float16)
        for _ in range(10):
            O16.zero_()
            art.kernel(Q16, K16, V16, O16)
        torch.cuda.synchronize()
        assert (O16 - ref16).abs().max().item() < 1e-3

    # 3. TileLang FP8 FlashAttention V:(S,D): producer_transpose + 2-Consumer + Ping-Pong (zero ld.b8, zero spill)
    from benchmarks.bench_joint_ablation import is_all_g2s_tma_layout
    pf8 = _make_fp8_fa_online_v_pf(BH, S, S, D, 128, 64, 256)
    g8 = extract_graph(pf8, static_weights=(), arch=H100_SPEC)
    _, plans8 = solve_graph_layouts(g8, H100_SPEC)
    lp8 = next(p for p in plans8 if (not p.native_equivalent) and is_all_g2s_tma_layout(g8, p))
    pipes8 = synthesize_pipelines(g8, lp8, H100_SPEC, max_stages=3, num_warps=8)
    pp8 = next(
        p for p in pipes8
        if p.warp_specialize and p.prep_mode == "producer_transpose" and p.num_consumer_groups == 2 and p.ping_pong and p.num_stages == 2
    )
    art8 = lower_and_compile(pf8, JointPlan({"BM": 128, "BN": 64}, lp8, pp8), graph=g8, arch=H100_SPEC, extract_ptx=True)
    assert art8.ledger.spill_bytes == 0
    assert "lp_pp_tok" in art8.cuda_source
    Q8 = (torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    K8 = (torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    V8 = (torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    ref8 = torch.nn.functional.scaled_dot_product_attention(
        Q8.float().unsqueeze(0), K8.float().unsqueeze(0), V8.float().unsqueeze(0), scale=D ** -0.5
    ).squeeze(0).half()
    O8 = torch.empty(BH, S, D, device="cuda", dtype=torch.float16)
    for _ in range(10):
        O8.zero_()
        art8.kernel(Q8, K8, V8, O8)
    torch.cuda.synchronize()
    assert (O8 - ref8).abs().max().item() < 5e-3

    # 4. Cross-Iteration Compute Modulo Scheduling (`cross_iter_compute_overlap=True`, `wait_wgmma(1)`) on TileLang
    pp16_cm = next(
        p for p in pipes16
        if p.warp_specialize and p.num_consumer_groups == 2 and p.cross_iter_compute_overlap and p.num_stages == 2
    )
    art16_cm = lower_and_compile(pf16, JointPlan({"BM": 128, "BN": 64}, lp16, pp16_cm), graph=g16, arch=H100_SPEC)
    assert art16_cm.ledger.spill_bytes == 0
    assert "wait_wgmma<1>" in art16_cm.cuda_source
    O16_cm = torch.empty(BH, S, D, device="cuda", dtype=torch.float16)
    for _ in range(10):
        O16_cm.zero_()
        art16_cm.kernel(Q16, K16, V16, O16_cm)
    torch.cuda.synchronize()
    assert (O16_cm - ref16).abs().max().item() < 1e-3


def test_causal_mask_peeling_parity_h100():
    """Verify Causal Attention dynamic loop peeling (`causal_mask_peel=True`, `_cp` & `_cm_cp`) on BOTH
    Triton/Gluon and TileLang backends with identical synthesized tags and exact H100 accuracy."""
    import torch
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor
    import tilelang.language as T
    from laypipe import H100_SPEC, JointPlan, solve_graph_layouts, synthesize_pipelines
    from laypipe.backends.triton import extract_graph as tr_extract, lower_and_compile as tr_compile
    from laypipe.backends.tilelang import extract_graph as tl_extract, lower_and_compile as tl_compile
    from laypipe.core.tuner import pipeline_mode_tag

    BH, S, D, BM, BN = 2, 512, 128, 128, 64
    sm_scale = D ** -0.5

    @triton.jit
    def _tr_causal_fa(Q_d, K_d, V_d, O_d, S_len, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SM_SCALE: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        q_off = pid_bh * S_len + pid_m * BM
        kv_base = pid_bh * S_len
        q = Q_d.load([q_off, 0])
        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        offs_m = pid_m * BM + tl.arange(0, BM)
        k_end = tl.minimum(S_len, (pid_m + 1) * BM)
        for k in range(0, k_end, BN):
            k_t = K_d.load([kv_base + k, 0])
            qk = tl.dot(q, tl.trans(k_t)) * SM_SCALE
            offs_n = k + tl.arange(0, BN)
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = V_d.load([kv_base + k, 0])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_ij
        acc = acc / l_i[:, None]
        O_d.store([q_off, 0], acc.to(tl.float16))

    @T.prim_func
    def _tl_causal_fa(
        Q: T.Tensor((BH, S, D), "float16"),
        K: T.Tensor((BH, S, D), "float16"),
        V: T.Tensor((BH, S, D), "float16"),
        O: T.Tensor((BH, S, D), "float16"),
    ):
        with T.Kernel(S // BM, BH, threads=256) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            K_s = T.alloc_shared((BN, D), "float16")
            V_s = T.alloc_shared((BN, D), "float16")
            acc_s = T.alloc_fragment((BM, BN), "float32")
            acc_p = T.alloc_fragment((BM, BN), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BN)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K[by, k * BN, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BN + j, acc_s[i, j] * sm_scale, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.exp(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BN):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.copy(V[by, k * BN, 0], V_s)
                T.gemm(acc_p, V_s, acc_o)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O[by, bx * BM, 0])

    torch.manual_seed(7)
    Q = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    K = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    V = torch.randn(BH, S, D, device="cuda", dtype=torch.float16) * 0.25
    ref = torch.nn.functional.scaled_dot_product_attention(
        Q.float().unsqueeze(0), K.float().unsqueeze(0), V.float().unsqueeze(0),
        is_causal=True, scale=sm_scale,
    ).squeeze(0).half()

    Q2, K2, V2 = Q.reshape(BH * S, D).contiguous(), K.reshape(BH * S, D).contiguous(), V.reshape(BH * S, D).contiguous()
    O_tr = torch.empty_like(Q2)
    Qd, Kd, Vd, Od = (
        TensorDescriptor.from_tensor(Q2, [BM, D]),
        TensorDescriptor.from_tensor(K2, [BN, D]),
        TensorDescriptor.from_tensor(V2, [BN, D]),
        TensorDescriptor.from_tensor(O_tr, [BM, D]),
    )
    g_tr = tr_extract(
        _tr_causal_fa, (Qd, Kd, Vd, Od, S),
        constexprs={"BM": BM, "BN": BN, "D": D, "SM_SCALE": sm_scale}, grid=(S // BM, BH), num_warps=8, arch=H100_SPEC,
    )
    g_tl = tl_extract(_tl_causal_fa, arch=H100_SPEC)
    _, lps_tr = solve_graph_layouts(g_tr, H100_SPEC)
    _, lps_tl = solve_graph_layouts(g_tl, H100_SPEC)
    lp_tr = next(p for p in lps_tr if all(p.contracts[e.id].scope == "shared" for e in g_tr.edges.values() if g_tr.nodes[e.src_op].kind == "load"))
    lp_tl = next(p for p in lps_tl if all(p.contracts[e.id].scope == "shared" for e in g_tl.edges.values() if g_tl.nodes[e.src_op].kind == "load"))
    pipes_tr = synthesize_pipelines(g_tr, lp_tr, H100_SPEC, max_stages=3, num_warps=8)
    pipes_tl = synthesize_pipelines(g_tl, lp_tl, H100_SPEC, max_stages=3, num_warps=8)
    assert all(p.causal_mask_peel for p in pipes_tr) and all(p.causal_mask_peel for p in pipes_tl)
    assert sorted(pipeline_mode_tag(p) for p in pipes_tr) == sorted(pipeline_mode_tag(p) for p in pipes_tl)

    # Verify Modulo + Causal Peeling (`_cm_cp`) on BOTH Triton/Gluon and TileLang
    pp_tr = next(p for p in pipes_tr if p.warp_specialize and p.num_consumer_groups == 2 and p.cross_iter_compute_overlap and p.num_stages == 2)
    art_tr = tr_compile(
        _tr_causal_fa, JointPlan({}, lp_tr, pp_tr),
        sample_args=(Qd, Kd, Vd, Od, S),
        constexprs={"BM": BM, "BN": BN, "D": D, "SM_SCALE": sm_scale}, grid=(S // BM, BH), arch=H100_SPEC, graph=g_tr,
    )
    art_tr.prepare_launch(Q2, K2, V2, O_tr, S)()
    torch.cuda.synchronize()
    assert (O_tr.reshape(BH, S, D) - ref).abs().max().item() < 1e-3

    pp_tl = next(p for p in pipes_tl if p.warp_specialize and p.num_consumer_groups == 2 and p.cross_iter_compute_overlap and p.num_stages == 2)
    art_tl = tl_compile(_tl_causal_fa, JointPlan({}, lp_tl, pp_tl), graph=g_tl, arch=H100_SPEC)
    O_tl = torch.empty(BH, S, D, device="cuda", dtype=torch.float16)
    art_tl.kernel(Q, K, V, O_tl)
    torch.cuda.synchronize()
    assert (O_tl - ref).abs().max().item() < 1e-3


def test_generic_subbyte_and_group_blockwise_scale_h100():
    """Verify generic parameterized sub-byte (`W4A16 g=128` & `W2A16 g=128`) and DeepSeek-V3 FP8
    Blockwise (`1x128` Sa + `128x128` Sb) end-to-end across BOTH Triton/Gluon and TileLang on H100."""
    import re
    import torch
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor
    import tilelang.language as T
    from laypipe import H100_SPEC, JointPlan, solve_graph_layouts, synthesize_pipelines
    from laypipe.backends.triton import extract_graph as tr_extract, lower_and_compile as tr_compile
    from laypipe.backends.tilelang import extract_graph as tl_extract, lower_and_compile as tl_compile
    from laypipe.runtime.repack import _pack_subbyte_last_dim

    M, N, K, BM, BN, BK, G = 256, 256, 256, 64, 64, 64, 128

    @triton.jit
    def _tr_w4(X_d, Wq_d, S_ptr, Y_d, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k in range(0, K, BK):
            x = X_d.load([pid_m * BM, k])
            wq = Wq_d.load([k, pid_n * (BN // 2)])
            w = tl.interleave((wq & 0x0F).to(tl.float16) - 8.0, ((wq >> 4) & 0x0F).to(tl.float16) - 8.0)
            s = tl.load(S_ptr + (k // G) * N + offs_n)
            acc = tl.dot(x, w * s[None, :], acc=acc)
        Y_d.store([pid_m * BM, pid_n * BN], acc.to(tl.float16))

    @triton.jit
    def _tr_w2(X_d, Wq_d, S_ptr, Y_d, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k in range(0, K, BK):
            x = X_d.load([pid_m * BM, k])
            wq = Wq_d.load([k, pid_n * (BN // 4)])
            w0 = (wq & 0x03).to(tl.float16) - 2.0
            w1 = ((wq >> 2) & 0x03).to(tl.float16) - 2.0
            w2 = ((wq >> 4) & 0x03).to(tl.float16) - 2.0
            w3 = ((wq >> 6) & 0x03).to(tl.float16) - 2.0
            w = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
            s = tl.load(S_ptr + (k // G) * N + offs_n)
            acc = tl.dot(x, w * s[None, :], acc=acc)
        Y_d.store([pid_m * BM, pid_n * BN], acc.to(tl.float16))

    @T.prim_func
    def _tl_w4_g128(
        X: T.Tensor((M, K), "float16"),
        Wq: T.Tensor((K, N), "uint4"),
        S: T.Tensor((K // G, N), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "uint4")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X[by * BM, k * BK], X_s)
                T.copy(Wq[k * BK, bx * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = (T.cast(Wq_s[i, j], "float16") - T.float16(8.0)) * S[(k * BK) // G, bx * BN + j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y[by * BM, bx * BN])

    torch.manual_seed(3)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    S_g = torch.rand(K // G, N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    W4 = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.uint8)
    Wq4_p = _pack_subbyte_last_dim(W4, 4)
    ref4 = (X.float() @ ((W4.float() - 8.0) * S_g.float().repeat_interleave(G, dim=0))).half()

    # 1. Triton/Gluon W4A16 g=128 (`lds128 >= 1`, `shfl == 0`, `sp == 0`)
    Y_tmp = torch.empty(M, N, device="cuda", dtype=torch.float16)
    Xd, W4d, Yd = TensorDescriptor.from_tensor(X, [BM, BK]), TensorDescriptor.from_tensor(Wq4_p, [BK, BN // 2]), TensorDescriptor.from_tensor(Y_tmp, [BM, BN])
    g4_tr = tr_extract(_tr_w4, (Xd, W4d, S_g, Yd, K, N), constexprs={"BM": BM, "BN": BN, "BK": BK, "G": G}, static_weights=("Wq_d",), arch=H100_SPEC)
    _, lps4_tr = solve_graph_layouts(g4_tr, H100_SPEC)
    lp4_tr = next(p for p in lps4_tr if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites) and p.contracts[0].scope == "shared" and p.contracts[0].prep_action is not None)
    pp4_tr = next(p for p in synthesize_pipelines(g4_tr, lp4_tr, H100_SPEC) if (not p.warp_specialize) and p.k_sub_stages == 1 and p.num_stages == 3)
    art4_tr = tr_compile(_tr_w4, JointPlan({}, lp4_tr, pp4_tr), sample_args=(Xd, W4d, S_g, Yd, K, N), constexprs={"BM": BM, "BN": BN, "BK": BK, "G": G}, grid=(M // BM, N // BN), arch=H100_SPEC, graph=g4_tr)
    art4_tr.prepare_launch(X, Wq4_p, S_g, Y_tmp, K, N)()
    torch.cuda.synchronize()
    assert (Y_tmp - ref4).abs().max().item() < 5e-2
    ptx4_tr = art4_tr.compiled.asm.get("ptx", "")
    assert len(re.findall(r"ld\.shared\.v4\.b32|ld\.shared\.b128", ptx4_tr)) >= 1
    assert len(re.findall(r"shfl\.sync", ptx4_tr)) == 0 and art4_tr.ledger.spill_bytes == 0

    # 2. Triton/Gluon W2A16 g=128 (`pack_factor=4`, zero W2-specific hardcoding!)
    W2 = torch.randint(0, 4, (K, N), device="cuda", dtype=torch.uint8)
    Wq2_p = _pack_subbyte_last_dim(W2, 2)
    ref2 = (X.float() @ ((W2.float() - 2.0) * S_g.float().repeat_interleave(G, dim=0))).half()
    W2d = TensorDescriptor.from_tensor(Wq2_p, [BK, BN // 4])
    g2_tr = tr_extract(_tr_w2, (Xd, W2d, S_g, Yd, K, N), constexprs={"BM": BM, "BN": BN, "BK": BK, "G": G}, static_weights=("Wq_d",), arch=H100_SPEC)
    _, lps2_tr = solve_graph_layouts(g2_tr, H100_SPEC)
    lp2_tr = next(p for p in lps2_tr if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites) and p.contracts[0].scope == "shared" and p.contracts[0].prep_action is not None)
    pp2_tr = next(p for p in synthesize_pipelines(g2_tr, lp2_tr, H100_SPEC) if (not p.warp_specialize) and p.k_sub_stages == 1 and p.num_stages == 3)
    art2_tr = tr_compile(_tr_w2, JointPlan({}, lp2_tr, pp2_tr), sample_args=(Xd, W2d, S_g, Yd, K, N), constexprs={"BM": BM, "BN": BN, "BK": BK, "G": G}, grid=(M // BM, N // BN), arch=H100_SPEC, graph=g2_tr)
    Y_w2 = torch.empty_like(Y_tmp)
    art2_tr.prepare_launch(X, Wq2_p, S_g, Y_w2, K, N)()
    torch.cuda.synchronize()
    assert (Y_w2 - ref2).abs().max().item() < 5e-2
    assert art2_tr.ledger.spill_bytes == 0

    # 3. TileLang W4A16 g=128 (auto-disables TMA for uint4 + 128-bit PrepackHBM)
    g4_tl = tl_extract(_tl_w4_g128, static_weights=("Wq",), arch=H100_SPEC)
    _, lps4_tl = solve_graph_layouts(g4_tl, H100_SPEC)
    wq_eid = next(e.id for e in g4_tl.edges.values() if g4_tl.nodes[e.src_op].kind == "load" and g4_tl.nodes[e.src_op].hbm_boundary.tensor_name == "Wq")
    lp4_tl = next(p for p in lps4_tl if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites) and p.contracts[wq_eid].scope == "shared" and p.contracts[wq_eid].prep_action is not None)
    pp4_tl = next(p for p in synthesize_pipelines(g4_tl, lp4_tl, H100_SPEC) if (not p.warp_specialize) and p.num_stages == 3 and p.k_sub_stages == 1)
    art4_tl = tl_compile(_tl_w4_g128, JointPlan({}, lp4_tl, pp4_tl), graph=g4_tl, arch=H100_SPEC, extract_ptx=True)
    Y_tl = torch.empty_like(Y_tmp)
    art4_tl.kernel(X, art4_tl.repack_fns["Wq"](Wq4_p), S_g, Y_tl)
    torch.cuda.synchronize()
    assert (Y_tl - ref4).abs().max().item() < 5e-2
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", str(art4_tl.kernel._get_ptx()))) >= 1

    # 4. DeepSeek-V3 FP8 Blockwise (`1x128` Sa + `128x128` Sb) on BOTH Triton/Gluon and TileLang
    DM, DN, DK, DBM, DBN, DBK = 256, 256, 256, 128, 128, 128

    @triton.jit
    def _tr_ds_fp8(Ad, Bd, Sa_p, Sb_p, Cd, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        kblks, nblks = K // BK, N // BN
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k in range(0, K, BK):
            a = Ad.load([pm * BM, k])
            b = Bd.load([pn * BN, k])
            kb = k // BK
            sa = tl.load(Sa_p + om * kblks + kb)
            sb = tl.load(Sb_p + kb * nblks + pn)
            acc = acc + tl.dot(a, tl.trans(b)) * (sa[:, None] * sb)
        Cd.store([pm * BM, pn * BN], acc.to(tl.float16))

    @T.prim_func
    def _tl_ds_fp8(
        A: T.Tensor((DM, DK), "float8_e4m3fn"),
        B: T.Tensor((DN, DK), "float8_e4m3fn"),
        Sa: T.Tensor((DM, DK // DBK), "float32"),
        Sb: T.Tensor((DK // DBK, DN // DBN), "float32"),
        C: T.Tensor((DM, DN), "float16"),
    ):
        with T.Kernel(DN // DBN, DM // DBM, threads=128) as (bx, by):
            A_s = T.alloc_shared((DBM, DBK), "float8_e4m3fn")
            B_s = T.alloc_shared((DBN, DBK), "float8_e4m3fn")
            C_f = T.alloc_fragment((DBM, DBN), "float32")
            Acc_f = T.alloc_fragment((DBM, DBN), "float32")
            C_s = T.alloc_shared((DBM, DBN), "float16")
            T.clear(Acc_f)
            for k in T.Pipelined(DK // DBK, num_stages=2):
                T.copy(A[by * DBM, k * DBK], A_s)
                T.copy(B[bx * DBN, k * DBK], B_s)
                T.gemm(A_s, B_s, C_f, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(DBM, DBN):
                    Acc_f[i, j] = Acc_f[i, j] + C_f[i, j] * (Sa[by * DBM + i, k] * Sb[k, bx])
            T.copy(Acc_f, C_s)
            T.copy(C_s, C[by * DBM, bx * DBN])

    A8 = (torch.randn(DM, DK, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    B8 = (torch.randn(DN, DK, device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Sa = torch.rand(DM, DK // DBK, device="cuda", dtype=torch.float32) * 0.5 + 0.5
    Sb = torch.rand(DK // DBK, DN // DBN, device="cuda", dtype=torch.float32) * 0.5 + 0.5
    C_ref = torch.zeros(DM, DN, device="cuda", dtype=torch.float32)
    for kb in range(DK // DBK):
        C_ref += (A8[:, kb * DBK:(kb + 1) * DBK].float() @ B8[:, kb * DBK:(kb + 1) * DBK].float().T) * (Sa[:, kb:kb + 1] * Sb[kb].repeat_interleave(DBN)[None, :])
    C_ref = C_ref.half()

    C_tr = torch.empty(DM, DN, device="cuda", dtype=torch.float16)
    Ad, Bd, Cd = TensorDescriptor.from_tensor(A8, [DBM, DBK]), TensorDescriptor.from_tensor(B8, [DBN, DBK]), TensorDescriptor.from_tensor(C_tr, [DBM, DBN])
    gd_tr = tr_extract(_tr_ds_fp8, (Ad, Bd, Sa, Sb, Cd, DM, DN, DK), constexprs={"BM": DBM, "BN": DBN, "BK": DBK}, num_warps=8, arch=H100_SPEC)
    _, lpsd_tr = solve_graph_layouts(gd_tr, H100_SPEC)
    lpd_tr = next(p for p in lpsd_tr if all(p.contracts[e.id].scope == "shared" for e in gd_tr.edges.values() if gd_tr.nodes[e.src_op].kind == "load" and len(e.shape) == 2))
    ppd_tr = next(p for p in synthesize_pipelines(gd_tr, lpd_tr, H100_SPEC, num_warps=8) if (not p.warp_specialize) and p.num_stages == 2)
    artd_tr = tr_compile(_tr_ds_fp8, JointPlan({}, lpd_tr, ppd_tr), sample_args=(Ad, Bd, Sa, Sb, Cd, DM, DN, DK), constexprs={"BM": DBM, "BN": DBN, "BK": DBK}, grid=(DM // DBM, DN // DBN), arch=H100_SPEC, graph=gd_tr)
    artd_tr.prepare_launch(A8, B8, Sa, Sb, C_tr, DM, DN, DK)()
    torch.cuda.synchronize()
    assert (C_tr - C_ref).abs().max().item() < 5e-2 and artd_tr.ledger.spill_bytes == 0

    gd_tl = tl_extract(_tl_ds_fp8, arch=H100_SPEC)
    _, lpsd_tl = solve_graph_layouts(gd_tl, H100_SPEC)
    lpd_tl = next(p for p in lpsd_tl if all(p.contracts[e.id].scope == "shared" for e in gd_tl.edges.values() if gd_tl.nodes[e.src_op].kind == "load" and len(e.shape) == 2))
    ppd_tl = next(p for p in synthesize_pipelines(gd_tl, lpd_tl, H100_SPEC) if p.warp_specialize and p.num_stages == 2)
    artd_tl = tl_compile(_tl_ds_fp8, JointPlan({}, lpd_tl, ppd_tl), graph=gd_tl, arch=H100_SPEC)
    C_tl = torch.empty(DM, DN, device="cuda", dtype=torch.float16)
    artd_tl.kernel(A8, B8, Sa, Sb, C_tl)
    torch.cuda.synchronize()
    assert (C_tl - C_ref).abs().max().item() < 5e-2


def test_gf2_repeat_factor_and_parallel_compile_pool_h100():
    """Verify GF(2) outer repeat factor (`BN=96`, `BN=192`, Marlin W8A16 `BN=192` dual + 128b PrepackHBM)
    AND deterministic parallel wave compilation (`compile_workers=4` vs `compile_workers=1`)."""
    import re
    import torch
    import tilelang.language as T
    from laypipe import H100_SPEC, JointPlan, solve_graph_layouts, synthesize_pipelines
    from laypipe.backends.tilelang import extract_graph, lower_and_compile, tune_tilelang_kernel
    from laypipe.core.verify import verify_plan

    M, N, K, BM, BK = 256, 384, 256, 64, 64  # 384 = 4*96 = 2*192

    @T.prim_func
    def _gemm_n96(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"), C: T.Tensor((M, N), "float16")):
        with T.Kernel(N // 96, M // BM, threads=128) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float16")
            B_s = T.alloc_shared((BK, 96), "float16")
            C_f = T.alloc_fragment((BM, 96), "float32")
            C_s = T.alloc_shared((BM, 96), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(A[by * BM, k * BK], A_s)
                T.copy(B[k * BK, bx * 96], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, C[by * BM, bx * 96])

    @T.prim_func
    def _marlin_n192(
        X: T.Tensor((M, K), "float16"),
        Wq: T.Tensor((K, N), "int8"),
        S: T.Tensor((N,), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // 192, M // BM, threads=128) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, 192), "int8")
            W_f = T.alloc_fragment((BK, 192), "float16")
            W_s = T.alloc_shared((BK, 192), "float16")
            Sc_f = T.alloc_fragment((192,), "float16")
            C_f = T.alloc_fragment((BM, 192), "float32")
            C_s = T.alloc_shared((BM, 192), "float16")
            T.clear(C_f)
            T.copy(S[bx * 192], Sc_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X[by * BM, k * BK], X_s)
                T.copy(Wq[k * BK, bx * 192], Wq_s)
                for i, j in T.Parallel(BK, 192):
                    W_f[i, j] = T.cast(Wq_s[i, j], "float16") * Sc_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y[by * BM, bx * 192])

    torch.manual_seed(9)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    B = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.1
    C_ref = (A.float() @ B.float()).half()

    # 1. BN=96 FP16 GEMM (`repeat=(1, 3)`, Route B1 fragment lock!)
    g96 = extract_graph(_gemm_n96, arch=H100_SPEC)
    _, lps96 = solve_graph_layouts(g96, H100_SPEC)
    assert lps96 and all(verify_plan(g96, lp, H100_SPEC)[0] for lp in lps96)
    lp96 = next(p for p in lps96 if all(p.contracts[e.id].scope == "shared" for e in g96.edges.values() if g96.nodes[e.src_op].kind == "load"))
    assert lp96.mutated_layouts[1].repeat == (1, 3)
    pp96 = next(p for p in synthesize_pipelines(g96, lp96, H100_SPEC) if (not p.warp_specialize) and p.num_stages == 2)
    art96 = lower_and_compile(_gemm_n96, JointPlan({}, lp96, pp96), graph=g96, arch=H100_SPEC)
    C96 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    art96.kernel(A, B, C96)
    torch.cuda.synchronize()
    assert (C96 - C_ref).abs().max().item() < 2e-3

    # 2. BN=192 Marlin W8A16 (`repeat=(3, 1)`, wgmma_bilinear_dual + 128b PrepackHBM + Route B1 fragment lock!)
    Wq8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Sc = torch.rand(N, device="cuda", dtype=torch.float16) * 0.2 + 0.1
    Y_ref8 = (A.float() @ (Wq8.float() * Sc.float()[None, :])).half()
    g192 = extract_graph(_marlin_n192, static_weights=("Wq",), arch=H100_SPEC)
    _, lps192 = solve_graph_layouts(g192, H100_SPEC)
    wq_eid = next(e.id for e in g192.edges.values() if g192.nodes[e.src_op].kind == "load" and g192.nodes[e.src_op].hbm_boundary.tensor_name == "Wq")
    lp192 = next(p for p in lps192 if any(rw.get("kind") == "wgmma_bilinear_dual" for rw in p.rewrites) and p.contracts[wq_eid].scope == "shared" and p.contracts[wq_eid].prep_action is not None)
    pp192 = next(p for p in synthesize_pipelines(g192, lp192, H100_SPEC) if (not p.warp_specialize) and p.num_stages == 2 and p.k_sub_stages == 1)
    art192 = lower_and_compile(_marlin_n192, JointPlan({}, lp192, pp192), graph=g192, arch=H100_SPEC, extract_ptx=True)
    Y192 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    art192.kernel(A, art192.repack_fns["Wq"](Wq8), Sc, Y192)
    torch.cuda.synchronize()
    assert (Y192 - Y_ref8).abs().max().item() < 2e-2
    assert len(re.findall(r"ld\.shared(?:\.\w+)*\.v4", str(art192.kernel._get_ptx()))) >= 1
    assert art192.ledger.spill_bytes == 0

    # 3. Deterministic parallel wave compilation pool (`compile_workers=4` matches `compile_workers=1` IR sequence!)
    C_t = torch.empty(M, N, device="cuda", dtype=torch.float16)
    r1 = tune_tilelang_kernel(_gemm_n96, (A, B, C_t), arch=H100_SPEC, max_measure=4, per_bucket=2, extract_ptx=False, bench_warmup=2, bench_rep=5, compile_workers=1)
    r4 = tune_tilelang_kernel(_gemm_n96, (A, B, C_t), arch=H100_SPEC, max_measure=4, per_bucket=2, extract_ptx=False, bench_warmup=2, bench_rep=5, compile_workers=4)
    assert r1.best is not None and r4.best is not None
    assert r4.stats["compile_workers"] == 4
    assert [m.ir_sha256 for m in r1.measured] == [m.ir_sha256 for m in r4.measured]
