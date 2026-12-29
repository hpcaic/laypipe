"""AMD CDNA2 (`MI250_SPEC`, `gfx90a`) End-to-End GPU Tests (`tests/test_cdna2_e2e.py`).

Covers BOTH TileLang (HIP/ROCm + Route B1 MFMA Fragment lock-in + clang resource_usage telemetry)
and Triton/Gluon (`@gluon.jit` + wave64 `AMDMFMALayout(version=2)` + `cdna3.mfma` + double-buffered
register prefetch + AMDGCN ISA telemetry) on real CDNA2 hardware (MI210 / MI250 `gfx90a`),
plus static H100/A100 backend invariance checks.
"""

import math
import pytest
import torch
import tilelang.language as T
import triton
import triton.language as tl

import laypipe
from laypipe import (
    A100_SPEC,
    H100_SPEC,
    MI250_SPEC,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    detect_arch_spec,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
    tune_tilelang_kernel,
)
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
    lower_triton_to_gluon,
    tune_triton_kernel,
)


def _is_cdna2_gpu() -> bool:
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return False
    spec = detect_arch_spec("auto")
    return spec.backend_target == "hip" and spec.isa_target == "gfx90a"


requires_cdna2 = pytest.mark.skipif(not _is_cdna2_gpu(), reason="Requires AMD CDNA2 (gfx90a) GPU")


def _make_marlin_tl(M=256, N=256, K=256, BM=64, BN=64, BK=64, threads=128):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "int8"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "int8")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def _make_gated_gemm_tl(M=256, N=256, K=256, BM=64, BN=64, BK=32, threads=128):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        G_t: T.Tensor((K, M), "float16"),
        W_t: T.Tensor((K, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            G_s = T.alloc_shared((BK, BM), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            A_f = T.alloc_fragment((BM, BK), "float16")
            A_s = T.alloc_shared((BM, BK), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(G_t[k * BK:(k + 1) * BK, by * BM:(by + 1) * BM], G_s)
                T.copy(W_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], W_s)
                for i, j in T.Parallel(BM, BK):
                    A_f[i, j] = X_s[i, j] * G_s[j, i]
                T.copy(A_f, A_s)
                T.gemm(A_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])

    return main


def _make_two_gemm_tl(BATCH=4, STEPS=4, M=64, N=64, K=64, threads=128):
    @T.prim_func
    def main(
        A_t: T.Tensor((BATCH, STEPS, M, K), "float16"),
        B_t: T.Tensor((BATCH, STEPS, K, N), "float16"),
        D_t: T.Tensor((BATCH, STEPS, M, N), "float16"),
        Y_t: T.Tensor((BATCH, N, N), "float16"),
    ):
        with T.Kernel(BATCH, threads=threads) as bx:
            A_s = T.alloc_shared((M, K), "float16")
            B_s = T.alloc_shared((K, N), "float16")
            D_s = T.alloc_shared((M, N), "float16")
            C1_f = T.alloc_fragment((M, N), "float32")
            S_s = T.alloc_shared((M, N), "float16")
            O_f = T.alloc_fragment((N, N), "float32")
            T.clear(O_f)
            for t in T.Pipelined(STEPS, num_stages=2):
                T.copy(A_t[bx, t, 0:M, 0:K], A_s)
                T.copy(B_t[bx, t, 0:K, 0:N], B_s)
                T.copy(D_t[bx, t, 0:M, 0:N], D_s)
                T.clear(C1_f)
                T.gemm(A_s, B_s, C1_f)
                for i, j in T.Parallel(M, N):
                    S_s[i, j] = T.Cast("float16", T.max(C1_f[i, j], T.float32(0.0)))
                T.gemm(S_s, D_s, O_f, transpose_A=True)
            T.copy(O_f, Y_t[bx, 0:N, 0:N])

    return main


@triton.jit
def _tr_marlin_w8a16_cdna2(
    X_ptr, Wq_ptr, S_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sc = tl.load(S_ptr + pn).to(tl.float16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * N + pn[None, :]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))


@triton.jit
def _tr_w8a8_int8_cdna2(
    X_ptr, W_ptr, Sx_ptr, Sw_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sx = tl.load(Sx_ptr + pm)
    sw = tl.load(Sw_ptr + pn)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        w = tl.load(W_ptr + pk[:, None] * N + pn[None, :])
        acc = tl.dot(x, w, acc=acc, out_dtype=tl.int32)
    out = (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.float16)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], out)


@triton.jit
def _tr_fp16_fa_causal_cdna2(
    Q_ptr, K_ptr, V_ptr, O_ptr, S_len,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    q_off = pid_bh * S_len * D
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, D)
    q = tl.load(Q_ptr + q_off + rm[:, None] * D + rd[None, :])
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    kv_end = (pid_m + 1) * BM
    for n in range(0, kv_end, BN):
        rn = n + tl.arange(0, BN)
        k = tl.load(K_ptr + q_off + rn[:, None] * D + rd[None, :])
        v = tl.load(V_ptr + q_off + rn[:, None] * D + rd[None, :])
        qk = tl.dot(q, tl.trans(k)) * SCALE
        qk = tl.where(rm[:, None] >= rn[None, :], qk, -1.0e9)
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
        acc = tl.dot(p.to(tl.float16), v, acc=acc)
    out = (acc / l_i[:, None]).to(tl.float16)
    tl.store(O_ptr + q_off + rm[:, None] * D + rd[None, :], out)


def _filter_g2s_plans(g, lplans):
    return [
        lp for lp in lplans
        if all(
            (c.scope == "shared" or not (g.nodes[g.edges[eid].src_op].loop_id is not None and len(g.nodes[g.edges[eid].src_op].shape) == 2))
            for eid, c in lp.contracts.items()
            if g.nodes[g.edges[eid].src_op].kind == "load"
        )
    ]


@requires_cdna2
def test_cdna2_auto_detect_and_tilelang_e2e():
    arch = detect_arch_spec("auto")
    assert arch == MI250_SPEC
    assert arch.backend_target == "hip"
    assert arch.warp_size == 64

    # 1. Marlin W8A16 PrepackHBM + Route B1 MFMA fragment lock-in
    M, N, K = 256, 256, 256
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    pf = _make_marlin_tl(M, N, K, 64, 64, 64, 128)
    g = tl_extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=arch)
    _, plans = solve_graph_layouts(g, arch=arch)
    assert len(plans) >= 2
    pipes = synthesize_pipelines(g, plans[0], arch=arch, max_stages=2, num_warps=2)
    assert any(p.num_stages == 1 for p in pipes)

    jp = JointPlan(tile={"BM": 64, "BN": 64, "BK": 64}, layout=plans[0], pipeline=pipes[0])
    art = tl_lower_and_compile(pf, jp, graph=g, static_weights=("Wq_t", "S_t"), arch=arch)
    assert "Wq_t" in art.repack_fns
    assert art.ledger.regs_per_thread > 0
    assert art.ledger.wgmma_count >= 1
    assert art.ledger.cta_per_sm >= 1
    wqp = art.repack_fns["Wq_t"](Wq)
    Y.zero_()
    art.kernel(X, wqp, S, Y)
    torch.cuda.synchronize()
    assert (Y - ref).abs().max().item() < 0.05

    # 2. Gated GEMM + Two-GEMM
    G = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    Y2 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref2 = ((X * G.T).float() @ W.float()).half()
    pf2 = _make_gated_gemm_tl(M, N, K, 64, 64, 32, 128)
    g2 = tl_extract_graph(pf2, static_weights=("W_t",), arch=arch)
    _, plans2 = solve_graph_layouts(g2, arch=arch)
    pipes2 = synthesize_pipelines(g2, plans2[0], arch=arch, max_stages=2, num_warps=2)
    art2 = tl_lower_and_compile(
        pf2, JointPlan(tile={"BM": 64, "BN": 64, "BK": 32}, layout=plans2[0], pipeline=pipes2[0]),
        graph=g2, static_weights=("W_t",), arch=arch,
    )
    wp = art2.repack_fns["W_t"](W) if "W_t" in art2.repack_fns else W
    Y2.zero_()
    art2.kernel(X, G, wp, Y2)
    torch.cuda.synchronize()
    assert (Y2 - ref2).abs().max().item() < 0.01

    B3, S3, M3, N3, K3 = 4, 4, 64, 64, 64
    A3 = torch.randn(B3, S3, M3, K3, device="cuda", dtype=torch.float16) * 0.2
    B3t = torch.randn(B3, S3, K3, N3, device="cuda", dtype=torch.float16) * 0.2
    D3 = torch.randn(B3, S3, M3, N3, device="cuda", dtype=torch.float16) * 0.2
    O3 = torch.empty(B3, N3, N3, device="cuda", dtype=torch.float16)
    acc_ref = torch.zeros(B3, N3, N3, device="cuda", dtype=torch.float32)
    for si in range(S3):
        c1 = torch.relu(A3[:, si].float() @ B3t[:, si].float()).half().float()
        acc_ref += c1.transpose(-1, -2) @ D3[:, si].float()
    pf3 = _make_two_gemm_tl(B3, S3, M3, N3, K3, 128)
    g3 = tl_extract_graph(pf3, arch=arch)
    _, plans3 = solve_graph_layouts(g3, arch=arch)
    pipes3 = synthesize_pipelines(g3, plans3[0], arch=arch, max_stages=2, num_warps=2)
    art3 = tl_lower_and_compile(
        pf3, JointPlan(tile={"M": M3, "N": N3, "K": K3}, layout=plans3[0], pipeline=pipes3[0]),
        graph=g3, arch=arch,
    )
    O3.zero_()
    art3.kernel(A3, B3t, D3, O3)
    torch.cuda.synchronize()
    assert (O3 - acc_ref.half()).abs().max().item() < 0.01


@requires_cdna2
def test_cdna2_tilelang_joint_tuner():
    arch = MI250_SPEC
    M, N, K = 256, 256, 256
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    def _verify(kern, prepacked):
        wqp = prepacked.get("Wq_t", Wq)
        Y.zero_()
        kern(X, wqp, S, Y)
        torch.cuda.synchronize()
        return (Y - ref).abs().max().item()

    res = tune_tilelang_kernel(
        _make_marlin_tl,
        (X, Wq, S, Y),
        factory_kwargs={"M": M, "N": N, "K": K, "threads": 128},
        tile_space={"BM": [64], "BN": [64], "BK": [64]},
        static_weights=("Wq_t", "S_t"),
        arch=arch,
        max_stages=2,
        per_bucket=2,
        max_measure=4,
        verify_fn=_verify,
        max_err_tol=0.05,
        bench_warmup=3,
        bench_rep=10,
    )
    assert res.best is not None
    assert res.best.ledger.regs_per_thread > 0
    assert res.best.ledger.wgmma_count >= 1
    assert res.best.t_call_ms > 0.0


@requires_cdna2
def test_cdna2_triton_gluon_e2e_marlin_int8_and_fa():
    arch = MI250_SPEC
    M, N, K = 256, 256, 256
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    # 1. Marlin W8A16: PrepackHBM + s=1/s=2 double-buffered prefetch + Sub-K
    args = (X, Wq, S, Y, M, N, K)
    ce = {"BM": 64, "BN": 64, "BK": 64}
    grid = (M // 64, N // 64)
    g = tr_extract_graph(_tr_marlin_w8a16_cdna2, args, ce, static_weights=("Wq_ptr", "S_ptr"), arch=arch, grid=grid, num_warps=4)
    _, lplans = solve_graph_layouts(g, arch=arch)
    g2s = _filter_g2s_plans(g, lplans)
    assert g2s
    pipes = synthesize_pipelines(g, g2s[0], arch=arch, max_stages=2, num_warps=4)
    for st in (1, 2):
        pp = next(p for p in pipes if p.num_stages == st and p.k_sub_stages == 1)
        art = tr_lower_and_compile(
            _tr_marlin_w8a16_cdna2, JointPlan(tile=ce, layout=g2s[0], pipeline=pp),
            sample_args=args, constexprs=ce, grid=grid, graph=g, static_weights=("Wq_ptr", "S_ptr"), arch=arch,
        )
        assert art.is_gluon
        assert "AMDMFMALayout(version=2" in art.gluon_source
        assert "cdna3.mfma(" in art.gluon_source
        assert "Wq_ptr" in art.repack_fns
        assert art.ledger.regs_per_thread > 0
        assert art.ledger.wgmma_count >= 1
        Y.zero_()
        art.kernel(*args)
        torch.cuda.synchronize()
        assert (Y - ref).abs().max().item() < 0.05

    # 2. W8A8 INT8 MFMA (`v_mfma_i32_16x16x16i8`)
    X8 = torch.randint(-8, 8, (M, K), device="cuda", dtype=torch.int8)
    W8 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Sx = torch.rand(M, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sw = torch.rand(N, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Y8 = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref8 = ((X8.float() @ W8.float()) * Sx[:, None] * Sw[None, :]).half()
    args8 = (X8, W8, Sx, Sw, Y8, M, N, K)
    g8 = tr_extract_graph(_tr_w8a8_int8_cdna2, args8, ce, static_weights=("W_ptr",), arch=arch, grid=grid, num_warps=4)
    _, lp8 = solve_graph_layouts(g8, arch=arch)
    g2s8 = _filter_g2s_plans(g8, lp8)
    pipes8 = synthesize_pipelines(g8, g2s8[0], arch=arch, max_stages=2, num_warps=4)
    art8 = tr_lower_and_compile(
        _tr_w8a8_int8_cdna2, JointPlan(tile=ce, layout=g2s8[0], pipeline=pipes8[-1]),
        sample_args=args8, constexprs=ce, grid=grid, graph=g8, static_weights=("W_ptr",), arch=arch,
    )
    assert art8.ledger.wgmma_count >= 1
    Y8.zero_()
    art8.kernel(*args8)
    torch.cuda.synchronize()
    assert (Y8 - ref8).abs().max().item() < 0.05

    # 3. FP16 Causal FlashAttention (online softmax + causal mask peeling + prologue Q hoisting)
    BH, SQ, D = 8, 256, 64
    Q = torch.randn(BH, SQ, D, device="cuda", dtype=torch.float16) * 0.2
    Kf = torch.randn(BH, SQ, D, device="cuda", dtype=torch.float16) * 0.2
    Vf = torch.randn(BH, SQ, D, device="cuda", dtype=torch.float16) * 0.2
    Of = torch.empty_like(Q)
    sm_scale = 1.0 / math.sqrt(D)
    sc = torch.matmul(Q.float(), Kf.float().transpose(-1, -2)) * sm_scale
    sc.masked_fill_(torch.triu(torch.ones(SQ, SQ, device="cuda", dtype=torch.bool), diagonal=1)[None], float("-inf"))
    ref_fa = torch.matmul(torch.softmax(sc, dim=-1), Vf.float()).half()

    args_fa = (Q, Kf, Vf, Of, SQ)
    ce_fa = {"BM": 64, "BN": 64, "D": D, "SCALE": sm_scale * 1.44269504}
    grid_fa = (SQ // 64, BH)
    g_fa = tr_extract_graph(_tr_fp16_fa_causal_cdna2, args_fa, ce_fa, arch=arch, grid=grid_fa, num_warps=4)
    _, lp_fa = solve_graph_layouts(g_fa, arch=arch)
    g2s_fa = _filter_g2s_plans(g_fa, lp_fa)
    pipes_fa = synthesize_pipelines(g_fa, g2s_fa[0], arch=arch, max_stages=2, num_warps=4)
    art_fa = tr_lower_and_compile(
        _tr_fp16_fa_causal_cdna2, JointPlan(tile=ce_fa, layout=g2s_fa[0], pipeline=pipes_fa[-1]),
        sample_args=args_fa, constexprs=ce_fa, grid=grid_fa, graph=g_fa, arch=arch,
    )
    assert art_fa.ledger.wgmma_count >= 1
    Of.zero_()
    art_fa.kernel(*args_fa)
    torch.cuda.synchronize()
    assert (Of - ref_fa).abs().max().item() < 0.01


@requires_cdna2
def test_cdna2_triton_joint_tuner():
    arch = MI250_SPEC
    M, N, K = 256, 256, 256
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()
    args = (X, Wq, S, Y, M, N, K)

    def _verify(kern, _td):
        Y.zero_()
        kern(*args)
        torch.cuda.synchronize()
        return (Y - ref).abs().max().item()

    res = tune_triton_kernel(
        _tr_marlin_w8a16_cdna2,
        args,
        constexprs={"BM": 64, "BN": 64, "BK": 64},
        grid_fn=lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
        tile_space={"BM": [64], "BN": [64], "BK": [64]},
        static_weights=("Wq_ptr", "S_ptr"),
        arch=arch,
        max_stages=2,
        per_bucket=2,
        max_measure=4,
        verify_fn=_verify,
        max_err_tol=0.05,
        bench_warmup=3,
        bench_rep=10,
    )
    assert res.best is not None
    assert res.best.ledger.regs_per_thread > 0
    assert res.best.ledger.wgmma_count >= 1
    assert res.best.t_call_ms > 0.0


def test_h100_and_a100_gluon_codegen_invariance():
    """Verify H100 and A100 Gluon codegen paths remain 100% untouched (zero AMD/CDNA leakage)."""
    from laypipe.frontends.triton import extract_triton_graph

    sig = {"X_ptr": "*fp16", "Wq_ptr": "*i8", "S_ptr": "*fp16", "Y_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32"}
    ce = {"BM": 64, "BN": 64, "BK": 64}

    # A100 SM80 invariance
    g_a100 = extract_triton_graph(_tr_marlin_w8a16_cdna2, sig, ce, static_weights=("Wq_ptr", "S_ptr"), arch=A100_SPEC)
    _, lp_a100 = solve_graph_layouts(g_a100, arch=A100_SPEC)
    g2s_a100 = _filter_g2s_plans(g_a100, lp_a100)
    pp_a100 = synthesize_pipelines(g_a100, g2s_a100[0], arch=A100_SPEC, max_stages=2, num_warps=4)[0]
    res_a100 = lower_triton_to_gluon(g_a100, JointPlan(tile=ce, layout=g2s_a100[0], pipeline=pp_a100), arch=A100_SPEC)
    assert "ampere.mma_v2(" in res_a100.source
    assert "async_copy.async_copy_global_to_shared" in res_a100.source
    assert "AMDMFMALayout" not in res_a100.source
    assert "cdna3" not in res_a100.source

    # H100 SM90a invariance (pipeline synthesis + TileLang layout/WS pipeline untouched)
    from laypipe.backends.tilelang.lower import lower_tilelang_layout_plan
    from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan

    pf_h100 = _make_marlin_tl(256, 256, 256, 64, 64, 64, 128)
    g_h100 = tl_extract_graph(pf_h100, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)
    _, lp_h100 = solve_graph_layouts(g_h100, arch=H100_SPEC)
    assert lp_h100
    ws_pair = next(
        (
            (lp, p)
            for lp in lp_h100
            for p in synthesize_pipelines(g_h100, lp, arch=H100_SPEC, max_stages=3, num_warps=4)
            if p.warp_specialize
        ),
        None,
    )
    assert ws_pair is not None
    lp_ws, ws_pipe = ws_pair
    low_pf, _ = lower_tilelang_layout_plan(pf_h100, g_h100, lp_ws, arch=H100_SPEC)
    ws_pf, used_ws = lower_tilelang_pipeline_plan(low_pf, ws_pipe, arch=H100_SPEC)
    assert used_ws or ws_pf is not None

    # CDNA2 MI250 static codegen check
    g_mi = extract_triton_graph(_tr_marlin_w8a16_cdna2, sig, ce, static_weights=("Wq_ptr", "S_ptr"), arch=MI250_SPEC)
    _, lp_mi = solve_graph_layouts(g_mi, arch=MI250_SPEC)
    g2s_mi = _filter_g2s_plans(g_mi, lp_mi)
    pp_mi = synthesize_pipelines(g_mi, g2s_mi[0], arch=MI250_SPEC, max_stages=2, num_warps=4)[0]
    res_mi = lower_triton_to_gluon(g_mi, JointPlan(tile=ce, layout=g2s_mi[0], pipeline=pp_mi), arch=MI250_SPEC)
    assert "AMDMFMALayout(version=2" in res_mi.source
    assert "cdna3.mfma(" in res_mi.source
    assert "cdna3.buffer_load(" in res_mi.source
    assert "ampere" not in res_mi.source
    assert "hopper" not in res_mi.source


@requires_cdna2
def test_cdna2_triton_g2r_direct_and_buffer_load():
    """Verify CDNA2 zero-LDS 128-bit G2R Direct (`PrepackHBM`) + `cdna3.buffer_load` on W8A16 & W8A8 (s=1 & s=2)."""
    arch = MI250_SPEC
    M, N, K = 256, 256, 256

    # 1. Marlin W8A16: Wq uses zero-LDS G2R Direct (only X occupies 8KB LDS at s=1!)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    S = torch.rand(N, device="cuda", dtype=torch.float16) * 0.1 + 0.05
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (X.float() @ (Wq.float() * S.float()[None, :])).half()

    args = (X, Wq, S, Y, M, N, K)
    ce = {"BM": 64, "BN": 128, "BK": 64}
    grid = (M // 64, N // 128)
    g = tr_extract_graph(_tr_marlin_w8a16_cdna2, args, ce, static_weights=("Wq_ptr", "S_ptr"), arch=arch, grid=grid, num_warps=4)
    _, lplans = solve_graph_layouts(g, arch=arch)
    lp_g2r = next(
        lp for lp in lplans
        if any(c.scope == "reg" and c.prep_action is not None for c in lp.contracts.values())
        and all(
            (c.scope == "shared" or (c.scope == "reg" and c.prep_action is not None) or len(g.nodes[g.edges[eid].src_op].shape) < 2)
            for eid, c in lp.contracts.items() if g.nodes[g.edges[eid].src_op].kind == "load"
        )
    )
    for s in (1, 2):
        jp = JointPlan(tile={**ce, "num_warps": 4}, layout=lp_g2r, pipeline=PipelinePlan(num_stages=s, num_warps=4))
        art = tr_lower_and_compile(
            _tr_marlin_w8a16_cdna2, jp, graph=g, sample_args=args, constexprs=ce,
            grid=grid, static_weights=("Wq_ptr", "S_ptr"), arch=arch,
        )
        assert "_cdna2_g2r_dll_" in art.gluon_source
        assert "cdna3.buffer_load(" in art.gluon_source
        assert "buffer_load" in art.compiled.asm.get("amdgcn", "")
        assert art.ledger.smem_bytes == (8192 if s == 1 else 16384)
        Y.zero_()
        art.prepare_launch(*args)()
        torch.cuda.synchronize()
        assert (Y - ref).abs().max().item() < 0.05

    # 2. W8A8 INT8 MFMA: W uses zero-LDS G2R Direct (only X occupies 4KB/8KB LDS!)
    Xi = torch.randint(-8, 8, (M, K), device="cuda", dtype=torch.int8)
    Wi = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Sx = torch.rand(M, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Sw = torch.rand(N, device="cuda", dtype=torch.float32) * 0.015 + 0.005
    Yi = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref_i = ((Xi.float() @ Wi.float()) * Sx[:, None] * Sw[None, :]).half()
    args_i = (Xi, Wi, Sx, Sw, Yi, M, N, K)
    g_i = tr_extract_graph(_tr_w8a8_int8_cdna2, args_i, ce, static_weights=("W_ptr",), arch=arch, grid=grid, num_warps=4)
    _, lp_i_all = solve_graph_layouts(g_i, arch=arch)
    lp_i_g2r = next(
        lp for lp in lp_i_all
        if any(c.scope == "reg" and c.prep_action is not None for c in lp.contracts.values())
        and all(
            (c.scope == "shared" or (c.scope == "reg" and c.prep_action is not None) or len(g_i.nodes[g_i.edges[eid].src_op].shape) < 2)
            for eid, c in lp.contracts.items() if g_i.nodes[g_i.edges[eid].src_op].kind == "load"
        )
    )
    for s in (1, 2):
        jp_i = JointPlan(tile={**ce, "num_warps": 4}, layout=lp_i_g2r, pipeline=PipelinePlan(num_stages=s, num_warps=4))
        art_i = tr_lower_and_compile(
            _tr_w8a8_int8_cdna2, jp_i, graph=g_i, sample_args=args_i, constexprs=ce,
            grid=grid, static_weights=("W_ptr",), arch=arch,
        )
        assert "_cdna2_g2r_dll_" in art_i.gluon_source
        assert "buffer_load" in art_i.compiled.asm.get("amdgcn", "")
        Yi.zero_()
        art_i.prepare_launch(*args_i)()
        torch.cuda.synchronize()
        assert (Yi - ref_i).abs().max().item() < 0.02


@requires_cdna2
def test_cdna2_triton_w4_g2r_direct_mfma32_and_cse():
    """Verify CDNA2 4-bit sub-byte G2R Direct (`W4A16` + `QServe W4A8`), `32x32x8` MFMA (`Gated GEMM` + `FA 128x64`),
    and SMEM-A CSE on multi-MFMA SwiGLU without touching H100/A100 paths."""
    import math
    from laypipe.runtime.repack import _pack_subbyte_last_dim
    from benchmarks.bench_a100_triton_gluon import gated_gemm_kernel
    from benchmarks.bench_a100_unified_eval import _tr_fp16_fa_causal_ptr, _tr_w4_g128_ptr
    from benchmarks.bench_cdna2_unified_eval import _tr_qserve_w4a8_cdna2, _tr_w8a8_swiglu_sq_cdna2

    arch = MI250_SPEC
    M, N, K = 256, 256, 256

    # 1. W4A16 g=128 zero-LDS 4-bit G2R Direct (s=1 & s=2)
    X = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.05
    W4u = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.uint8)
    W4p = _pack_subbyte_last_dim(W4u, 4).contiguous()
    Sg = torch.rand(K // 128, N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref4 = (X.float() @ ((W4u.float() - 8.0) * Sg.float().repeat_interleave(128, dim=0))).half()
    ce4 = {"BM": 64, "BN": 128, "BK": 64, "G": 128}
    grid4 = (M // 64, N // 128)
    args4 = (X, W4p, Sg, Y, M, N, K)
    g4 = tr_extract_graph(_tr_w4_g128_ptr, args4, ce4, static_weights=("Wq_ptr",), arch=arch, grid=grid4, num_warps=4)
    _, lp4 = solve_graph_layouts(g4, arch=arch)
    for s in (1, 2):
        art4 = tr_lower_and_compile(
            _tr_w4_g128_ptr, JointPlan({**ce4, "num_warps": 4}, lp4[0], PipelinePlan(num_stages=s, num_warps=4)),
            graph=g4, sample_args=args4, constexprs=ce4, grid=grid4, static_weights=("Wq_ptr",), arch=arch,
        )
        assert "_cdna2_g2r_dll_" in art4.gluon_source
        assert "gl.join(" in art4.gluon_source
        Y.zero_()
        art4.prepare_launch(*args4)()
        torch.cuda.synchronize()
        assert (Y - ref4).abs().max().item() < 0.05

    # 2. QServe W4A8 g=128 (4-bit G2R Direct + 1D->(1,128) int8->fp16 scale cast + INT8 MFMA)
    Xi = torch.randint(-8, 8, (M, K), device="cuda", dtype=torch.int8)
    Sgi = torch.randint(1, 4, (K // 128, N), device="cuda", dtype=torch.int8)
    Sx = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 0.005
    Sch = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 0.005
    w8_ref = ((W4u.float() - 8.0) * Sgi.float().repeat_interleave(128, dim=0)).to(torch.int8).float()
    ref_q48 = ((Xi.float() @ w8_ref) * Sx[:, None] * Sch[None, :]).half()
    args_q48 = (Xi, W4p, Sgi, Sx, Sch, Y, M, N, K)
    gq = tr_extract_graph(_tr_qserve_w4a8_cdna2, args_q48, ce4, static_weights=("Wq_ptr",), arch=arch, grid=grid4, num_warps=4)
    _, lpq = solve_graph_layouts(gq, arch=arch)
    art_q = tr_lower_and_compile(
        _tr_qserve_w4a8_cdna2, JointPlan({**ce4, "num_warps": 4}, lpq[0], PipelinePlan(num_stages=1, num_warps=4)),
        graph=gq, sample_args=args_q48, constexprs=ce4, grid=grid4, static_weights=("Wq_ptr",), arch=arch,
    )
    assert "_cdna2_g2r_dll_" in art_q.gluon_source
    Y.zero_()
    art_q.prepare_launch(*args_q48)()
    torch.cuda.synchronize()
    assert (Y - ref_q48).abs().max().item() < 0.02

    # 3. Gated GEMM FP16 (`BK=32` -> `32x32x8` MFMA + G2R Direct)
    G_mat = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
    W_fp = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
    ref_gg = ((X * G_mat.T).float() @ W_fp.float()).half()
    ce_gg = {"BM": 64, "BN": 128, "BK": 32}
    args_gg = (X, G_mat, W_fp, Y, M, N, K)
    ggg = tr_extract_graph(gated_gemm_kernel, args_gg, ce_gg, static_weights=("W_ptr",), arch=arch, grid=grid4, num_warps=4)
    _, lpgg = solve_graph_layouts(ggg, arch=arch)
    art_gg = tr_lower_and_compile(
        gated_gemm_kernel, JointPlan({**ce_gg, "num_warps": 4}, lpgg[0], PipelinePlan(num_stages=2, num_warps=4)),
        graph=ggg, sample_args=args_gg, constexprs=ce_gg, grid=grid4, static_weights=("W_ptr",), arch=arch,
    )
    assert "instr_shape=[32, 32, 8]" in art_gg.gluon_source
    assert "_cdna2_g2r_dll_" in art_gg.gluon_source
    Y.zero_()
    art_gg.prepare_launch(*args_gg)()
    torch.cuda.synchronize()
    assert (Y - ref_gg).abs().max().item() < 0.01

    # 4. FP16 Causal FA `128x64` (`32x32x8` MFMA + causal mask peeling)
    Q = torch.randn(2, 256, 64, device="cuda", dtype=torch.float16) * 0.2
    Kf = torch.randn(2, 256, 64, device="cuda", dtype=torch.float16) * 0.2
    Vf = torch.randn(2, 256, 64, device="cuda", dtype=torch.float16) * 0.2
    O = torch.empty(2, 256, 64, device="cuda", dtype=torch.float16)
    qi = torch.arange(256, device="cuda")[:, None]; ki = torch.arange(256, device="cuda")[None, :]
    ref_fa = (torch.softmax(((Q[0].float() @ Kf[0].float().T) / math.sqrt(64)).masked_fill(qi < ki, float("-inf")), dim=-1) @ Vf[0].float()).half()
    ce_fa = {"BM": 128, "BN": 64, "D": 64, "SCALE": 1.4426950408889634 / math.sqrt(64)}
    args_fa = (Q, Kf, Vf, O, 256)
    gfa = tr_extract_graph(_tr_fp16_fa_causal_ptr, args_fa, ce_fa, arch=arch, grid=(2, 2), num_warps=4)
    _, lpfa = solve_graph_layouts(gfa, arch=arch)
    art_fa = tr_lower_and_compile(
        _tr_fp16_fa_causal_ptr, JointPlan({**ce_fa, "num_warps": 4}, lpfa[0], PipelinePlan(num_stages=1, num_warps=4, causal_mask_peel=True)),
        graph=gfa, sample_args=args_fa, constexprs=ce_fa, grid=(2, 2), arch=arch,
    )
    assert "instr_shape=[32, 32, 8]" in art_fa.gluon_source
    O.zero_()
    art_fa.prepare_launch(*args_fa)()
    torch.cuda.synchronize()
    assert (O[0] - ref_fa).abs().max().item() < 0.01

    # 5. W8A8 SwiGLU: verify SMEM-A CSE (only 1 `_smem_*.load(_dot_a0)` for 2 MFMAs!) + epilogue bridge fix on lp[2]
    Wi1 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    Wi2 = torch.randint(-8, 8, (K, N), device="cuda", dtype=torch.int8)
    args_sw = (Xi, Wi1, Wi2, Sx, Sch, Sch, Y, M, N, K)
    ce_sw = {"BM": 64, "BN": 128, "BK": 64}
    gsw = tr_extract_graph(_tr_w8a8_swiglu_sq_cdna2, args_sw, ce_sw, static_weights=("Wg_ptr", "Wu_ptr"), arch=arch, grid=grid4, num_warps=4)
    _, lpsw = solve_graph_layouts(gsw, arch=arch)
    for lp_cand in lpsw[:4]:
        art_sw = tr_lower_and_compile(
            _tr_w8a8_swiglu_sq_cdna2, JointPlan({**ce_sw, "num_warps": 4}, lp_cand, PipelinePlan(num_stages=1, num_warps=4)),
            graph=gsw, sample_args=args_sw, constexprs=ce_sw, grid=grid4, static_weights=("Wg_ptr", "Wu_ptr"), arch=arch,
        )
        assert art_sw.gluon_source.count(".load(_dot_a0)") == 1
        Y.zero_()
        art_sw.prepare_launch(*args_sw)()
        torch.cuda.synchronize()
