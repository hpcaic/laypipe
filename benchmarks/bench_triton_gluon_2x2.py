"""H100 Same-Backend Cross-Compiler Benchmark: Native Triton (`make_ttgir`) vs LayPipe-Triton (`@gluon.jit`).

Runs ALL 6 flagship comfort-zone workloads through the EXACT same Triton 3.7.1 LLVM/PTX/`ptxas`
compiler backend, eliminating every cross-compiler noise factor:
  - Native Triton (`make_ttgir`): best tuned unmodified `@triton.jit` across the identical tile space & stages.
  - LayPipe-Triton (Gluon): 100% auto-generated from the exact same `@triton.jit` via LayPipe's
    DSL-agnostic `core/` solver + `laypipe/backends/triton/` Gluon lowering (bypassing `make_ttgir`!).
Also reports pure Layout-only (1G s=2) vs Joint Layout+Pipeline (tuned 1G/WS Asym Early_Release) attribution!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from laypipe.backends.triton import lower_and_compile, tune_triton_kernel
from laypipe.core.ir import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan


def _triton_alloc(size: int, align: int, stream) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


triton.set_allocator(_triton_alloc)


# ---------------------------------------------------------------------------
# Naive User @triton.jit Kernels (Identical Input to Native Triton & LayPipe-Triton!)
# Each loop uses `tl.range(..., warp_specialize=WS)` so Native Triton gets its FULL
# Hopper tuning space (tiles x stages=2..4 x warps=4/8 x WS=False/True), while
# LayPipe extracts clean TTIR (`WS=False`) and lowers to `@gluon.jit` (bypassing `make_ttgir`)!
# ---------------------------------------------------------------------------

@triton.jit
def marlin_w8a16_kernel(
    x_desc, wq_desc, s_ptr, c_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    sc = tl.load(s_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = x_desc.load([pm, k])
        wq = wq_desc.load([k, pn]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def fp8_vtrans_kernel(
    a_desc, v_desc, c_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        a = a_desc.load([pm, k])
        v = v_desc.load([k, pn])
        acc = tl.dot(a, v, acc=acc)
    c_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def w8a16_swiglu_kernel(
    x_desc, wg_desc, wu_desc, sg_ptr, su_ptr, y_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    sg = tl.load(sg_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    su = tl.load(su_ptr + pn + tl.arange(0, BN)).to(tl.float16)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = x_desc.load([pm, k])
        wg = wg_desc.load([pn, k]).to(tl.float16) * sg[:, None]
        wu = wu_desc.load([pn, k]).to(tl.float16) * su[:, None]
        ag = tl.dot(x, tl.trans(wg), acc=ag)
        au = tl.dot(x, tl.trans(wu), acc=au)
    y = (ag * tl.sigmoid(ag) * au).to(tl.float16)
    y_desc.store([pm, pn], y)


@triton.jit
def gated_gemm_kernel(
    x_desc, g_desc, w_desc, y_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = x_desc.load([pm, k])
        g = tl.trans(g_desc.load([k, pm]))
        w = w_desc.load([pn, k])
        acc = tl.dot(x * g, tl.trans(w), acc=acc)
    y_desc.store([pm, pn], acc.to(tl.float16))


@triton.jit
def fp8_dual_out_kernel(
    a_desc, v1_desc, v2_desc, c1_desc, c2_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    pn = tl.program_id(1) * BN
    a1 = tl.zeros((BM, BN), dtype=tl.float32)
    a2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        a = a_desc.load([pm, k])
        v1 = v1_desc.load([k, pn])
        v2 = v2_desc.load([k, pn])
        a1 = tl.dot(a, v1, acc=a1)
        a2 = tl.dot(a, v2, acc=a2)
    c1_desc.store([pm, pn], a1.to(tl.float16))
    c2_desc.store([pm, pn], a2.to(tl.float16))


@triton.jit
def fa_fp8_v_sd_kernel(
    q_desc, k_desc, v_desc, o_desc, S_len,
    SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.range(0, S_len, BK, warp_specialize=WS):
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
def fa_fp8_vt_kernel(
    q_desc, k_desc, vt_desc, o_desc, S_len,
    SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.range(0, S_len, BK, warp_specialize=WS):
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
def mla_fp8_kernel(
    q_desc, qp_desc, k_desc, kp_desc, vt_desc, o_desc, S_len,
    SCALE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BM
    q = q_desc.load([pm, 0])
    qp = qp_desc.load([pm, 0])
    acc_o = tl.zeros((BM, D), dtype=tl.float32)
    m_max = tl.full((BM,), -1e9, dtype=tl.float32)
    logsum = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.range(0, S_len, BK, warp_specialize=WS):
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
def two_gemm_chained_kernel(
    a_desc, b_desc, d_desc, y_desc, STEPS,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pm = tl.program_id(0) * BN
    acc = tl.zeros((BN, BN), dtype=tl.float32)
    for t in tl.range(0, STEPS, 1, warp_specialize=WS):
        a = a_desc.load([t * BM, 0])
        b = b_desc.load([t * BK, 0])
        d = d_desc.load([t * BM, 0])
        c1 = tl.dot(a, b)
        s = tl.maximum(c1, 0.0).to(tl.float16)
        acc = tl.dot(tl.trans(s), d, acc=acc)
    y_desc.store([pm, 0], acc.to(tl.float16))


def _ptx_tags(compiled) -> str:
    ptx = str(compiled.asm.get("ptx", ""))
    lds128 = len(re.findall(r"ld\.shared\.v4", ptx))
    lds16 = len(re.findall(r"ld\.shared\.[su]16", ptx))
    shfl = len(re.findall(r"shfl\.sync", ptx))
    prmt = len(re.findall(r"prmt\.b32", ptx))
    setreg = len(re.findall(r"setmaxnreg\.", ptx))
    return f"lds128={lds128},lds16={lds16},shfl={shfl},prmt={prmt},setreg={setreg}"


def _bench_ms(fn, warmup=15, rep=60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(rep):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return float(st.elapsed_time(ed)) / float(rep)


def _sweep_native_best(
    jit_fn, args_fn, tile_cfgs, grid_fn, base_ce,
    *, verify_fn=None, max_err_tol: float = 0.1, safe_ws_fn=None,
):
    """Strongest fair Native Triton baseline across FULL (tile x stages=2..4 x warps=4/8 x WS=False/True)."""
    best_ms = 1e9
    best_info = ""
    best_art = None
    for td in tile_cfgs:
        t_args = args_fn(td)
        g_t = grid_fn(td)
        ws_opts = (False, True) if (safe_ws_fn is None or safe_ws_fn(td)) else (False,)
        for ws in ws_opts:
            ce = {**base_ce, **td, "WS": ws}
            for nw in (4, 8):
                for ns in (2, 3, 4):
                    jp = JointPlan(td, LayoutPlan(tag="native_equivalent", native_equivalent=True), PipelinePlan(num_stages=ns, num_warps=nw, warp_specialize=False))
                    try:
                        art = lower_and_compile(jit_fn, jp, sample_args=t_args, constexprs=ce, grid=g_t)
                        fn = art.prepare_launch(*t_args, grid=g_t)
                        if verify_fn is not None:
                            fn()
                            torch.cuda.synchronize()
                            err = float(verify_fn())
                            if not math.isfinite(err) or err > max_err_tol:
                                continue
                        ms = _bench_ms(fn, warmup=10, rep=40)
                        if ms < best_ms:
                            best_ms = ms
                            best_art = art
                            t_tag = f"{td.get('BM', base_ce.get('BM'))}x{td.get('BN', base_ce.get('BN', base_ce.get('D')))}x{td.get('BK', base_ce.get('BK'))}"
                            ptx = str(art.compiled.asm.get("ptx", ""))
                            shfl_n = len(re.findall(r"shfl\.sync", ptx))
                            prmt_n = len(re.findall(r"prmt\.b32", ptx))
                            lds128 = len(re.findall(r"ld\.shared\.v4", ptx))
                            lds16 = len(re.findall(r"ld\.shared\.[su]16", ptx))
                            setreg = len(re.findall(r"setmaxnreg\.", ptx))
                            best_info = (
                                f"{t_tag} s={ns} w={nw} ws={int(ws)} regs={art.ledger.regs_per_thread} "
                                f"sp={art.ledger.spill_bytes}B smem={art.ledger.smem_bytes//1024}K "
                                f"lds128={lds128},lds16={lds16},shfl={shfl_n},prmt={prmt_n},setreg={setreg}"
                            )
                    except Exception:
                        continue
    return best_ms, best_info, best_art


def run_benchmark(*, only_attn: bool = False, save_json: str = "") -> None:
    torch.manual_seed(42)
    print("=" * 136)
    print("H100 Fair Same-Backend 2x2 Benchmark: Native Triton (TMA + Full Tile/Stages/Warps/WS Sweep) vs LayPipe-Triton (@gluon.jit)")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Triton {triton.__version__}")
    print("=" * 136)

    rows = []

    if not only_attn:
        # --- 1. Marlin W8A16 (1024 x 4096 x 4096) ---
        M, N, K = 1024, 4096, 4096
        x = torch.randn((M, K), dtype=torch.float16, device="cuda") * 0.1
        wq = (torch.randn((K, N), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sc = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        c = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ref = (x.float() @ (wq.float() * sc.float()[None, :])).half()
        tspace = {"BM": [64, 128], "BN": [64, 128]}
        tcfgs = [{"BM": bm, "BN": bn, "BK": 64} for bm in (64, 128) for bn in (64, 128)]
        afn = lambda td: (
            TensorDescriptor.from_tensor(x, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wq, [td.get("BK", 64), td["BN"]]),
            sc,
            TensorDescriptor.from_tensor(c, [td["BM"], td["BN"]]),
            K,
        )
        gfn = lambda td: (M // td["BM"], N // td["BN"])
        nat_ms, nat_inf, _ = _sweep_native_best(
            marlin_w8a16_kernel, afn, tcfgs, gfn, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: (c - ref).abs().max().item(),
        )
        res = tune_triton_kernel(
            marlin_w8a16_kernel, afn({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn, args_fn=afn, tile_space=tspace, static_weights=("wq_desc",),
            max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: (c - ref).abs().max().item(),
        )
        rows.append(("1. Marlin W8A16 (1024x4096x4096)", nat_ms, nat_inf, res))

        # --- 2. FP8 VTrans R=1 Dynamic (2048 x 4096 x 4096) ---
        M2, N2, K2 = 2048, 4096, 4096
        a8 = (torch.randn((M2, K2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        v8 = (torch.randn((K2, N2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        c2 = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        ref2 = (a8.float() @ v8.float()).half()
        tcfgs2 = [{"BM": bm, "BN": bn, "BK": bk} for bm in (64, 128) for bn in (64, 128) for bk in (64, 128)]
        afn2 = lambda td: (
            TensorDescriptor.from_tensor(a8, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(v8, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(c2, [td["BM"], td["BN"]]),
            K2,
        )
        gfn2 = lambda td: (M2 // td["BM"], N2 // td["BN"])
        nat_ms, nat_inf, _ = _sweep_native_best(
            fp8_vtrans_kernel, afn2, tcfgs2, gfn2, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: (c2[:64, :64] - ref2[:64, :64]).abs().max().item(),
            safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
        )
        res = tune_triton_kernel(
            fp8_vtrans_kernel, afn2({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn2, args_fn=afn2, tile_space={"BM": [64, 128], "BN": [64, 128], "BK": [64, 128]},
            static_weights=(), max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: (c2 - ref2).abs().max().item(),
        )
        rows.append(("2. FP8 VTrans R=1 (2048x4096x4096)", nat_ms, nat_inf, res))

        # --- 3. W8A16 SwiGLU Dual-GEMM (1024 x 4096 x 4096) ---
        wg = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        wu = (torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sg = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        su = torch.rand((N,), dtype=torch.float16, device="cuda") + 0.5
        ys = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ag_r = x.float() @ (wg.float() * sg.float()[:, None]).T
        au_r = x.float() @ (wu.float() * su.float()[:, None]).T
        refs = (ag_r * torch.sigmoid(ag_r) * au_r).half()
        afn3 = lambda td: (
            TensorDescriptor.from_tensor(x, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wg, [td["BN"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wu, [td["BN"], td.get("BK", 64)]),
            sg, su,
            TensorDescriptor.from_tensor(ys, [td["BM"], td["BN"]]),
            K,
        )
        nat_ms, nat_inf, _ = _sweep_native_best(
            w8a16_swiglu_kernel, afn3, tcfgs, gfn, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: (ys[:64, :64] - refs[:64, :64]).abs().max().item(),
        )
        res = tune_triton_kernel(
            w8a16_swiglu_kernel, afn3({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn, args_fn=afn3, tile_space=tspace, static_weights=("wg_desc", "wu_desc"),
            max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: (ys - refs).abs().max().item(),
        )
        rows.append(("3. W8A16 SwiGLU (1024x4096x4096)", nat_ms, nat_inf, res))

        # --- 4. Gated GEMM (X * G^T) @ W^T (2048 x 4096 x 4096, aligned with TileLang!) ---
        xg = torch.randn((M2, K2), dtype=torch.float16, device="cuda") * 0.1
        gt = torch.randn((K2, M2), dtype=torch.float16, device="cuda") * 0.2
        wnk = torch.randn((N2, K2), dtype=torch.float16, device="cuda") * 0.2
        yg = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        refg = ((xg[:64].float() * gt[:, :64].float().T) @ wnk[:64].float().T).half()
        afn4 = lambda td: (
            TensorDescriptor.from_tensor(xg, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(gt, [td.get("BK", 64), td["BM"]]),
            TensorDescriptor.from_tensor(wnk, [td["BN"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(yg, [td["BM"], td["BN"]]),
            K2,
        )
        nat_ms, nat_inf, _ = _sweep_native_best(
            gated_gemm_kernel, afn4, tcfgs, gfn2, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: (yg[:64, :64] - refg).abs().max().item(),
        )
        res = tune_triton_kernel(
            gated_gemm_kernel, afn4({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn2, args_fn=afn4, tile_space=tspace, static_weights=("g_desc", "w_desc"),
            max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: (yg[:64, :64] - refg).abs().max().item(),
        )
        rows.append(("4. Gated GEMM (2048x4096x4096)", nat_ms, nat_inf, res))

        # --- 5. FP8 Dual-Out R=1 Dynamic (2048 x 4096 x 4096) ---
        v8b = (torch.randn((K2, N2), dtype=torch.float16, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        c2b = torch.empty((M2, N2), dtype=torch.float16, device="cuda")
        ref2b = (a8.float() @ v8b.float()).half()
        afn5 = lambda td: (
            TensorDescriptor.from_tensor(a8, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(v8, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(v8b, [td.get("BK", 64), td["BN"]]),
            TensorDescriptor.from_tensor(c2, [td["BM"], td["BN"]]),
            TensorDescriptor.from_tensor(c2b, [td["BM"], td["BN"]]),
            K2,
        )
        nat_ms, nat_inf, _ = _sweep_native_best(
            fp8_dual_out_kernel, afn5, tcfgs2, gfn2, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: max((c2[:64, :64] - ref2[:64, :64]).abs().max().item(), (c2b[:64, :64] - ref2b[:64, :64]).abs().max().item()),
            safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
        )
        res = tune_triton_kernel(
            fp8_dual_out_kernel, afn5({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn2, args_fn=afn5, tile_space={"BM": [64, 128], "BN": [64, 128], "BK": [64, 128]},
            static_weights=(), max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: max((c2 - ref2).abs().max().item(), (c2b - ref2b).abs().max().item()),
        )
        rows.append(("5. FP8 Dual-Out R=1 (2048x4096x4096)", nat_ms, nat_inf, res))

        # --- 6. W8A16 Llama3-70B FFN (256 x 14336 x 4096, non-pow2 N=14336) ---
        M6, N6, K6 = 256, 14336, 4096
        x6 = torch.randn((M6, K6), dtype=torch.float16, device="cuda") * 0.1
        wq6 = (torch.randn((K6, N6), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sc6 = torch.rand((N6,), dtype=torch.float16, device="cuda") + 0.5
        c6 = torch.empty((M6, N6), dtype=torch.float16, device="cuda")
        ref6 = (x6.float() @ (wq6.float() * sc6.float()[None, :])).half()
        afn6 = lambda td: (
            TensorDescriptor.from_tensor(x6, [td["BM"], td.get("BK", 64)]),
            TensorDescriptor.from_tensor(wq6, [td.get("BK", 64), td["BN"]]),
            sc6,
            TensorDescriptor.from_tensor(c6, [td["BM"], td["BN"]]),
            K6,
        )
        gfn6 = lambda td: (M6 // td["BM"], N6 // td["BN"])
        nat_ms, nat_inf, _ = _sweep_native_best(
            marlin_w8a16_kernel, afn6, tcfgs, gfn6, {"BM": 64, "BN": 64, "BK": 64},
            verify_fn=lambda: (c6[:64, :64] - ref6[:64, :64]).abs().max().item(),
        )
        res = tune_triton_kernel(
            marlin_w8a16_kernel, afn6({"BM": 64, "BN": 64, "BK": 64}), {"BM": 64, "BN": 64, "BK": 64},
            grid_fn=gfn6, args_fn=afn6, tile_space=tspace, static_weights=("wq_desc",),
            max_stages=4, include_native=False, per_bucket=3, max_measure=24,
            verify_fn=lambda _k, _p: (c6 - ref6).abs().max().item(),
        )
        rows.append(("6. Llama3-70B FFN (256x14336x4096)", nat_ms, nat_inf, res))

    # --- 7. FP8 FlashAttention V:(S,D) Static (H=8192, S=4096, D=128 — full H100 SM saturation!) ---
    H_a, S_a, D_a, DPE_a = 8192, 4096, 128, 64
    scale_fa = 1.4426950408889634 / math.sqrt(D_a)
    Q_a = (torch.randn((H_a, D_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    K_a = (torch.randn((S_a, D_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    V_a = (torch.randn((S_a, D_a), dtype=torch.float16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    VT_a = V_a.T.contiguous()
    O_a = torch.empty((H_a, D_a), dtype=torch.float16, device="cuda")
    ref_fa = (torch.softmax((Q_a[:256].float() @ K_a.float().T) / math.sqrt(D_a), dim=-1) @ V_a.float()).half()
    ce_fa = {"SCALE": scale_fa, "BM": 64, "BK": 64, "D": D_a}
    tcfgs_fa = [{"BM": bm, "BK": bk} for bm in (64, 128) for bk in (64, 128)]
    gfn_fa = lambda td: (H_a // td.get("BM", 64),)
    afn_fa_sd = lambda td: (
        TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
        TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
        TensorDescriptor.from_tensor(V_a, [td.get("BK", 64), D_a]),
        TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
        S_a,
    )
    nat_ms, nat_inf, _ = _sweep_native_best(
        fa_fp8_v_sd_kernel, afn_fa_sd, tcfgs_fa, gfn_fa, ce_fa,
        verify_fn=lambda: (O_a[:256] - ref_fa).abs().max().item(),
        safe_ws_fn=lambda td: td["BM"] >= 128,
    )
    res = tune_triton_kernel(
        fa_fp8_v_sd_kernel, afn_fa_sd({"BM": 64, "BK": 64}), ce_fa,
        grid_fn=gfn_fa, args_fn=afn_fa_sd, tile_space={"BM": [64, 128], "BK": [64, 128]},
        static_weights=("v_desc",), max_stages=4, include_native=False, per_bucket=3, max_measure=24,
        verify_fn=lambda _k, _p: (O_a[:256] - ref_fa).abs().max().item(),
    )
    rows.append(("7. FP8 FA V:(S,D) (8192x4096x128)", nat_ms, nat_inf, res))

    # --- 8. FP8 FlashAttention VT:(D,S) Static (H=8192, S=4096, D=128) ---
    afn_fa_vt = lambda td: (
        TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
        TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
        TensorDescriptor.from_tensor(VT_a, [D_a, td.get("BK", 64)]),
        TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
        S_a,
    )
    nat_ms, nat_inf, _ = _sweep_native_best(
        fa_fp8_vt_kernel, afn_fa_vt, tcfgs_fa, gfn_fa, ce_fa,
        verify_fn=lambda: (O_a[:256] - ref_fa).abs().max().item(),
        safe_ws_fn=lambda td: td["BM"] >= 128,
    )
    res = tune_triton_kernel(
        fa_fp8_vt_kernel, afn_fa_vt({"BM": 64, "BK": 64}), ce_fa,
        grid_fn=gfn_fa, args_fn=afn_fa_vt, tile_space={"BM": [64, 128], "BK": [64, 128]},
        static_weights=("vt_desc",), max_stages=4, include_native=False, per_bucket=3, max_measure=24,
        verify_fn=lambda _k, _p: (O_a[:256] - ref_fa).abs().max().item(),
    )
    rows.append(("8. FP8 FA VT:(D,S) (8192x4096x128)", nat_ms, nat_inf, res))

    # --- 9. DeepSeek-V3 FP8 MLA (H=8192, S=4096, D=128, DPE=64) ---
    scale_mla = 1.4426950408889634 / math.sqrt(D_a + DPE_a)
    QP_a = (torch.randn((H_a, DPE_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    KP_a = (torch.randn((S_a, DPE_a), dtype=torch.float16, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    ref_mla = (torch.softmax((Q_a[:256].float() @ K_a.float().T + QP_a[:256].float() @ KP_a.float().T) / math.sqrt(D_a + DPE_a), dim=-1) @ V_a.float()).half()
    ce_mla = {"SCALE": scale_mla, "BM": 64, "BK": 64, "D": D_a, "DPE": DPE_a}
    afn_mla = lambda td: (
        TensorDescriptor.from_tensor(Q_a, [td.get("BM", 64), D_a]),
        TensorDescriptor.from_tensor(QP_a, [td.get("BM", 64), DPE_a]),
        TensorDescriptor.from_tensor(K_a, [td.get("BK", 64), D_a]),
        TensorDescriptor.from_tensor(KP_a, [td.get("BK", 64), DPE_a]),
        TensorDescriptor.from_tensor(VT_a, [D_a, td.get("BK", 64)]),
        TensorDescriptor.from_tensor(O_a, [td.get("BM", 64), D_a]),
        S_a,
    )
    nat_ms, nat_inf, _ = _sweep_native_best(
        mla_fp8_kernel, afn_mla, tcfgs_fa, gfn_fa, ce_mla,
        verify_fn=lambda: (O_a[:256] - ref_mla).abs().max().item(),
        safe_ws_fn=lambda td: td["BM"] >= 128,
    )
    res = tune_triton_kernel(
        mla_fp8_kernel, afn_mla({"BM": 64, "BK": 64}), ce_mla,
        grid_fn=gfn_fa, args_fn=afn_mla, tile_space={"BM": [64, 128], "BK": [64, 128]},
        static_weights=("vt_desc",), max_stages=4, include_native=False, per_bucket=3, max_measure=24,
        verify_fn=lambda _k, _p: (O_a[:256] - ref_mla).abs().max().item(),
    )
    rows.append(("9. DeepSeek-V3 FP8 MLA (8192x4096)", nat_ms, nat_inf, res))

    # --- 10. Two-GEMM Chained R=1 Dynamic relu(A@B)^T @ D (B=256, STEPS=32, 64x128x64) ---
    B_2g, STEPS_2g, BM_2g, BN_2g, BK_2g = 256, 32, 64, 128, 64
    A_2g = torch.randn((STEPS_2g * BM_2g, BK_2g), dtype=torch.float16, device="cuda") * 0.1
    B_2g_t = torch.randn((STEPS_2g * BK_2g, BN_2g), dtype=torch.float16, device="cuda") * 0.1
    D_2g = torch.randn((STEPS_2g * BM_2g, BN_2g), dtype=torch.float16, device="cuda") * 0.1
    Y_2g = torch.empty((B_2g * BN_2g, BN_2g), dtype=torch.float16, device="cuda")
    ref_2g_tile = sum(
        torch.relu(A_2g[t * BM_2g:(t + 1) * BM_2g].float() @ B_2g_t[t * BK_2g:(t + 1) * BK_2g].float()).T @ D_2g[t * BM_2g:(t + 1) * BM_2g].float()
        for t in range(STEPS_2g)
    ).half()
    ce_2g = {"BM": BM_2g, "BN": BN_2g, "BK": BK_2g}
    args_2g = (
        TensorDescriptor.from_tensor(A_2g, [BM_2g, BK_2g]),
        TensorDescriptor.from_tensor(B_2g_t, [BK_2g, BN_2g]),
        TensorDescriptor.from_tensor(D_2g, [BM_2g, BN_2g]),
        TensorDescriptor.from_tensor(Y_2g, [BN_2g, BN_2g]),
        STEPS_2g,
    )
    nat_ms, nat_inf, _ = _sweep_native_best(
        two_gemm_chained_kernel, lambda _td: args_2g, [ce_2g], lambda _td: (B_2g,), ce_2g,
        verify_fn=lambda: (Y_2g[:BN_2g] - ref_2g_tile).abs().max().item(),
    )
    res = tune_triton_kernel(
        two_gemm_chained_kernel, args_2g, ce_2g,
        grid_fn=(B_2g,), tile_space={"num_warps": [4, 8]}, static_weights=(),
        max_stages=3, include_native=False, per_bucket=3, max_measure=16,
        verify_fn=lambda _k, _p: (Y_2g[:BN_2g] - ref_2g_tile).abs().max().item(),
    )
    rows.append(("10. Two-GEMM Chained R=1 (256x32)", nat_ms, nat_inf, res))

    print("\n" + "=" * 144)
    print(f"{'Workload':<36} | {'Native Triton':>13} | {'LP (Lay-Only)':>13} | {'LP (Joint)':>10} | {'LayGn':>6} | {'PipGn':>6} | {'Total':>6} | {'t_prep':>8} | {'R*':>6} | {'Err':>6}")
    print("-" * 144)
    json_rows = []
    for name, nat_ms, nat_inf, res in rows:
        best = res.best
        l_only = [r for r in res.measured if (not r.plan.pipeline.warp_specialize) and r.plan.pipeline.num_stages == 2]
        l_ms = min(l_only, key=lambda r: r.t_call_ms).t_call_ms if l_only else best.t_call_ms
        lay_gn = nat_ms / l_ms
        pip_gn = l_ms / best.t_call_ms
        tot_gn = nat_ms / best.t_call_ms
        t_prep = best.t_prep_ms
        r_star = (t_prep / (nat_ms - best.t_call_ms)) if (t_prep > 0 and nat_ms > best.t_call_ms) else 0.0
        pt = _ptx_tags(best.artifact.compiled)
        ws_tag = f"WS({best.artifact.lowering.metadata['load_depths']})" if best.plan.pipeline.warp_specialize else f"1G(s={best.plan.pipeline.num_stages})"
        det = f"{best.plan.tile} {ws_tag} w={best.plan.pipeline.num_warps} r={best.ledger.regs_per_thread} sp={best.ledger.spill_bytes}B sm={best.ledger.smem_bytes//1024}K {pt}"
        r_str = f"{r_star:5.1f}" if t_prep > 0 else "  R=1"
        print(
            f"{name:<36} | {nat_ms:10.4f} ms | {l_ms:10.4f} ms | {best.t_call_ms:7.4f} ms | "
            f"{lay_gn:5.2f}x | {pip_gn:5.2f}x | {tot_gn:5.2f}x | {t_prep:5.2f} ms | {r_str:>6} | {best.max_err:6.4f}"
        )
        print(f"    LP-Gluon best: {det}")
        print(f"    Native   best: {nat_inf} | pruned={res.pruned_by_ptxas} dedup={res.deduped_ir} fails={res.compile_failures}")
        json_rows.append({
            "name": name, "native_ms": nat_ms, "native_info": nat_inf,
            "layout_only_ms": l_ms, "joint_ms": best.t_call_ms,
            "layout_gain": lay_gn, "pipeline_gain": pip_gn, "total_speedup": tot_gn,
            "t_prep_ms": t_prep, "break_even_R": r_star, "max_err": best.max_err,
            "lp_details": det, "compile_failures": res.compile_failures,
        })
    print("=" * 144)
    if save_json:
        with open(save_json, "w", encoding="utf-8") as fp:
            json.dump(json_rows, fp, indent=2)
        print(f"Saved JSON report to: {save_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-attn", action="store_true")
    ap.add_argument("--save-json", type=str, default="")
    cli = ap.parse_args()
    run_benchmark(only_attn=cli.only_attn, save_json=cli.save_json)
