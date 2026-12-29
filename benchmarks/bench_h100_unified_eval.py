"""Unified H100 Paper-Grade Evaluation (`benchmarks/bench_h100_unified_eval.py`).

Evaluates the latest upgraded LayPipe system (TileLang + Triton/Gluon backends) on mainstream
LLM / Transformer workloads and shapes across an exact 3-way comparison:
  [1] Native Best            : Strongest native TileLang (SS + RS, tiles x s=2..4 x WS={F,T})
                               or native Triton TMA (`@triton.jit`, tiles x s=2..4 x nw={4,8} x WS={F,T})
  [2] Layout-Only + NatPipe  : Strictly decoupled 2-stage:
                                 (a) Tune (tile, layout) via LayPipe Layout-Only under default 1G s=2
                                 (b) Lock (tile_L*, layout_L*) and sweep ONLY the native/symmetric
                                     pipeline pass (s=2..max x WS={F,T}, zero LayPipe pipeline upgrades)
  [3] LayPipe Full Joint     : Complete upgraded LayPipe joint co-tuning of Tile x Layout x Pipeline
                               (2-Consumer Split-M/Ping-Pong, Sub-K, Async-WGMMA overlap, Cliff Knapsack,
                                Early_Release, Producer Prep Offload / Split-WG0, 1G last_use, dynamic setmaxnreg)

Also logs `best_lay_natpipe` (oracle joint layout + native pipeline pass) in JSON for prose attribution.
"""

import argparse
import ast
import json
import math
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from benchmarks.bench_joint_ablation import (
    _make_fp8_dual_out_pf,
    _make_fp8_fa_online_v_pf,
    _make_fp8_mla_pf,
    _make_fp8_vtrans_pf,
    _make_gated_gemm_pf,
    _make_marlin_pf,
    _make_two_gemm_pf,
    _make_w8a16_swiglu_pf,
    bench_ms,
    is_all_g2s_tma_layout,
)
from benchmarks.bench_triton_gluon_2x2 import (
    fp8_dual_out_kernel,
    fp8_vtrans_kernel,
    gated_gemm_kernel,
    marlin_w8a16_kernel,
    two_gemm_chained_kernel,
    w8a16_swiglu_kernel,
)
from benchmarks.eval_h100_tilelang import (
    _make_fp8_fa_online_v_rs_pf,
    _make_fp8_mla_rs_pf,
    _make_gated_gemm_rs_pf,
)
from laypipe.backends.tilelang import (
    extract_graph as tl_extract_graph,
    lower_and_compile as tl_lower_and_compile,
)
from laypipe.backends.triton import (
    extract_graph as tr_extract_graph,
    lower_and_compile as tr_lower_and_compile,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import H100_SPEC, JointPlan, LayoutPlan, PipelinePlan, resource_key
from laypipe.core.tuner import layout_family_tag, pipeline_mode_tag, ptxas_guided_tune
from laypipe.runtime.cache import StaticWeightCache


def _triton_alloc(size: int, align: int, stream) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


triton.set_allocator(_triton_alloc)


# ---------------------------------------------------------------------------
# Batched Attention @triton.jit Kernels (Identical Shapes to TileLang + Full WS Support)
# ---------------------------------------------------------------------------

@triton.jit
def _tr_fa16_causal_tma(
    Q_desc, K_desc, V_desc, O_desc, H, S,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    offs_m = pid_h * BM + tl.arange(0, BM)
    k_end = tl.minimum(S, (pid_h + 1) * BM)
    for k in tl.range(0, k_end, BK, warp_specialize=WS):
        k_t = K_desc.load([bid * S + k, 0])
        qk = tl.dot(q, tl.trans(k_t)) * SCALE
        offs_n = k + tl.arange(0, BK)
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = V_desc.load([bid * S + k, 0])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_ij
    acc = acc / l_i[:, None]
    O_desc.store([q_row, 0], acc.to(tl.float16))


@triton.jit
def _tr_w4_g128_tma(
    X_desc, Wq_desc, S_ptr, Y_desc, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr, WS: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = X_desc.load([pid_m * BM, k])
        wq = Wq_desc.load([k, pid_n * (BN // 2)])
        w = tl.interleave((wq & 0x0F).to(tl.float16) - 8.0, ((wq >> 4) & 0x0F).to(tl.float16) - 8.0)
        s = tl.load(S_ptr + (k // G) * N + offs_n)
        acc = tl.dot(x, w * s[None, :], acc=acc)
    Y_desc.store([pid_m * BM, pid_n * BN], acc.to(tl.float16))


def _make_fp16_fa_causal_pf(B: int, H: int, S: int, D: int, BM: int, BK: int, threads: int):
    import tilelang.language as T

    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def _fa16_causal_pf(
        Q_t: T.Tensor((B, H, D), "float16"),
        K_t: T.Tensor((B, S, D), "float16"),
        V_t: T.Tensor((B, S, D), "float16"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float16")
            K_s = T.alloc_shared((BK, D), "float16")
            V_s = T.alloc_shared((BK, D), "float16")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            acc_p = T.alloc_fragment((BM, BK), "float16")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    acc_p[i, j] = T.cast(acc_s[i, j], "float16")
                T.copy(V_t[by, k * BK, 0], V_s)
                T.gemm(acc_p, V_s, acc_o)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _fa16_causal_pf


def _make_marlin_w4_g128_pf(M: int, N: int, K: int, G: int, BM: int, BN: int, BK: int, threads: int):
    import tilelang.language as T

    @T.prim_func
    def _marlin_w4_g128_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "uint4"),
        S_t: T.Tensor((K // G, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "uint4")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM, k * BK], X_s)
                T.copy(Wq_t[k * BK, bx * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = (T.cast(Wq_s[i, j], "float16") - T.float16(8.0)) * S_t[(k * BK) // G, bx * BN + j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM, bx * BN])

    return _marlin_w4_g128_pf


@triton.jit
def _tr_fa16_tma(
    Q_desc, K_desc, V_desc, O_desc, H, S,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in tl.range(0, S, BK, warp_specialize=WS):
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


@triton.jit
def _tr_fa8_v_sd_tma(
    Q_desc, K_desc, V_desc, O_desc, H, S,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in tl.range(0, S, BK, warp_specialize=WS):
        k_tile = K_desc.load([bid * S + k, 0])
        v_tile = V_desc.load([bid * S + k, 0])
        qk = tl.dot(q, tl.trans(k_tile))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v_tile)
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_mla8_tma(
    Q_desc, Qpe_desc, K_desc, Kpe_desc, VT_desc, O_desc, H, S,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    qpe = Qpe_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in tl.range(0, S, BK, warp_specialize=WS):
        k_tile = K_desc.load([bid * S + k, 0])
        kpe_tile = Kpe_desc.load([bid * S + k, 0])
        vt_tile = VT_desc.load([bid * D, k])
        qk = tl.dot(q, tl.trans(k_tile))
        qk = tl.dot(qpe, tl.trans(kpe_tile), acc=qk)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), tl.trans(vt_tile))
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


# ---------------------------------------------------------------------------
# 5 Curated Sweet-Spot Workloads (Both TileLang & Triton, 100% Aligned Shapes)
# ---------------------------------------------------------------------------

@triton.jit
def _tr_mla_shared_tma(
    Q_desc, Qpe_desc, C_desc, Kpe_desc, O_desc, H, S,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    q_row = bid * H + pid_h * BM
    q = Q_desc.load([q_row, 0])
    qpe = Qpe_desc.load([q_row, 0])
    acc_o = tl.zeros([BM, D], dtype=tl.float32)
    m_i = tl.full([BM], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    for k in tl.range(0, S, BK, warp_specialize=WS):
        c_tile = C_desc.load([bid * S + k, 0])
        kpe_tile = Kpe_desc.load([bid * S + k, 0])
        qk = tl.dot(q, tl.trans(c_tile))
        qk = tl.dot(qpe, tl.trans(kpe_tile), acc=qk)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2((m_i - m_new) * SCALE)
        p = tl.math.exp2((qk - m_new[:, None]) * SCALE)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), c_tile)
    O_desc.store([q_row, 0], (acc_o / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_fp8_gqa_causal_tma(
    Q_desc, K_desc, V_desc, O_desc, S, GQA: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, WS: tl.constexpr = False,
):
    pid_h = tl.program_id(0)
    bid = tl.program_id(1)
    kv_bid = bid // GQA
    q_row = bid * S + pid_h * BM
    q = Q_desc.load([q_row, 0])
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    offs_m = pid_h * BM + tl.arange(0, BM)
    k_end = tl.minimum(S, (pid_h + 1) * BM)
    for k in tl.range(0, k_end, BK, warp_specialize=WS):
        k_t = K_desc.load([kv_bid * S + k, 0])
        qk = tl.dot(q, tl.trans(k_t)) * SCALE
        offs_n = k + tl.arange(0, BK)
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        v = V_desc.load([kv_bid * S + k, 0])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
    O_desc.store([q_row, 0], (acc / l_i[:, None]).to(tl.float16))


@triton.jit
def _tr_w4a16_swiglu_tma(
    X_desc, Wgq_desc, Wuq_desc, Sg_ptr, Su_ptr, Y_desc, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr, WS: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    cg = tl.zeros([BM, BN], dtype=tl.float32)
    cu = tl.zeros([BM, BN], dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = X_desc.load([pid_m * BM, k])
        wgq = Wgq_desc.load([k, pid_n * (BN // 2)])
        wg = tl.interleave((wgq & 0x0F).to(tl.float16) - 8.0, ((wgq >> 4) & 0x0F).to(tl.float16) - 8.0)
        sg = tl.load(Sg_ptr + (k // G) * N + offs_n)
        cg = tl.dot(x, wg * sg[None, :], acc=cg)
        wuq = Wuq_desc.load([k, pid_n * (BN // 2)])
        wu = tl.interleave((wuq & 0x0F).to(tl.float16) - 8.0, ((wuq >> 4) & 0x0F).to(tl.float16) - 8.0)
        su = tl.load(Su_ptr + (k // G) * N + offs_n)
        cu = tl.dot(x, wu * su[None, :], acc=cu)
    out = cg * tl.sigmoid(cg) * cu
    Y_desc.store([pid_m * BM, pid_n * BN], out.to(tl.float16))


@triton.jit
def _tr_fp8_two_gemm_tma(
    A_desc, BT_desc, D_desc, Y_desc, STEPS,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    bid = tl.program_id(0)
    acc_o = tl.zeros([BN, BN], dtype=tl.float32)
    for t in tl.range(0, STEPS, 1, warp_specialize=WS):
        a = A_desc.load([bid * STEPS * BM + t * BM, 0])
        bt = BT_desc.load([bid * STEPS * BN + t * BN, 0])
        d = D_desc.load([bid * STEPS * BM + t * BM, 0])
        c1 = tl.dot(a, tl.trans(bt))
        s = tl.maximum(c1, 0.0).to(tl.float8e4nv)
        acc_o = tl.dot(tl.trans(s), d, acc=acc_o)
    Y_desc.store([bid * BN, 0], acc_o.to(tl.float16))


@triton.jit
def _tr_w8a16_qkv_tma(
    X_desc, Wq_desc, Wk_desc, Wv_desc, Sq_ptr, Sk_ptr, Sv_ptr,
    Yq_desc, Yk_desc, Yv_desc, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    sq = tl.load(Sq_ptr + offs_n)
    sk = tl.load(Sk_ptr + offs_n)
    sv = tl.load(Sv_ptr + offs_n)
    cq = tl.zeros([BM, BN], dtype=tl.float32)
    ck = tl.zeros([BM, BN], dtype=tl.float32)
    cv = tl.zeros([BM, BN], dtype=tl.float32)
    for k in tl.range(0, K, BK, warp_specialize=WS):
        x = X_desc.load([pid_m * BM, k])
        wq = Wq_desc.load([pid_n * BN, k]).to(tl.float16) * sq[:, None]
        cq = tl.dot(x, tl.trans(wq), acc=cq)
        wk = Wk_desc.load([pid_n * BN, k]).to(tl.float16) * sk[:, None]
        ck = tl.dot(x, tl.trans(wk), acc=ck)
        wv = Wv_desc.load([pid_n * BN, k]).to(tl.float16) * sv[:, None]
        cv = tl.dot(x, tl.trans(wv), acc=cv)
    Yq_desc.store([pid_m * BM, pid_n * BN], cq.to(tl.float16))
    Yk_desc.store([pid_m * BM, pid_n * BN], ck.to(tl.float16))
    Yv_desc.store([pid_m * BM, pid_n * BN], cv.to(tl.float16))


def _make_deepseek_mla_shared_pf(B: int, H: int, S: int, D: int, Dpe: int, BM: int, BK: int, threads: int):
    import tilelang.language as T

    sc = 1.4426950408889634 / math.sqrt(D + Dpe)

    @T.prim_func
    def _tl_mla_shared_pf(
        Q_t: T.Tensor((B, H, D), "float8_e4m3fn"),
        Qpe_t: T.Tensor((B, H, Dpe), "float8_e4m3fn"),
        C_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        Kpe_t: T.Tensor((B, S, Dpe), "float8_e4m3fn"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            Qpe_s = T.alloc_shared((BM, Dpe), "float8_e4m3fn")
            C_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            CT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            Kpe_s = T.alloc_shared((BK, Dpe), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            S_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.copy(Qpe_t[by, bx * BM, 0], Qpe_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(C_t[by, k * BK, 0], C_s)
                T.copy(Kpe_t[by, k * BK, 0], Kpe_s)
                T.gemm(Q_s, C_s, acc_s, transpose_B=True, clear_accum=True)
                T.gemm(Qpe_s, Kpe_s, acc_s, transpose_B=True)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_i[i]) * sc)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_i[i]) * sc)
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    S_s[i, j] = T.cast(acc_s[i, j], "float8_e4m3fn")
                for i, j in T.Parallel(D, BK):
                    CT_s[i, j] = C_s[j, i]
                T.gemm(S_s, CT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_mla_shared_pf


def _make_deepseek_mla_shared_rs_pf(B: int, H: int, S: int, D: int, Dpe: int, BM: int, BK: int, threads: int):
    import tilelang.language as T

    sc = 1.4426950408889634 / math.sqrt(D + Dpe)

    @T.prim_func
    def _tl_mla_shared_rs_pf(
        Q_t: T.Tensor((B, H, D), "float8_e4m3fn"),
        Qpe_t: T.Tensor((B, H, Dpe), "float8_e4m3fn"),
        C_t: T.Tensor((B, S, D), "float8_e4m3fn"),
        Kpe_t: T.Tensor((B, S, Dpe), "float8_e4m3fn"),
        O_t: T.Tensor((B, H, D), "float16"),
    ):
        with T.Kernel(H // BM, B, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            Qpe_s = T.alloc_shared((BM, Dpe), "float8_e4m3fn")
            C_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            CT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            Kpe_s = T.alloc_shared((BK, Dpe), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            S_f = T.alloc_fragment((BM, BK), "float8_e4m3fn")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.copy(Qpe_t[by, bx * BM, 0], Qpe_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            for k in T.Pipelined(S // BK, num_stages=2):
                T.copy(C_t[by, k * BK, 0], C_s)
                T.copy(Kpe_t[by, k * BK, 0], Kpe_s)
                T.gemm(Q_s, C_s, acc_s, transpose_B=True, clear_accum=True)
                T.gemm(Qpe_s, Kpe_s, acc_s, transpose_B=True)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2((m_prev[i] - m_i[i]) * sc)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - m_i[i]) * sc)
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                T.copy(acc_s, S_f)
                for i, j in T.Parallel(D, BK):
                    CT_s[i, j] = C_s[j, i]
                T.gemm(S_f, CT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_mla_shared_rs_pf


def _make_fp8_gqa_causal_pf(HQ: int, HKV: int, S: int, D: int, BM: int, BK: int, threads: int):
    import tilelang.language as T

    gqa = HQ // HKV
    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def _tl_fp8_gqa_causal_pf(
        Q_t: T.Tensor((HQ, S, D), "float8_e4m3fn"),
        K_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        V_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        O_t: T.Tensor((HQ, S, D), "float16"),
    ):
        with T.Kernel(S // BM, HQ, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            S_s = T.alloc_shared((BM, BK), "float8_e4m3fn")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by // gqa, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                for i, j in T.Parallel(BM, BK):
                    S_s[i, j] = T.cast(acc_s[i, j], "float8_e4m3fn")
                T.copy(V_t[by // gqa, k * BK, 0], V_s)
                for i, j in T.Parallel(D, BK):
                    VT_s[i, j] = V_s[j, i]
                T.gemm(S_s, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_fp8_gqa_causal_pf


def _make_fp8_gqa_causal_rs_pf(HQ: int, HKV: int, S: int, D: int, BM: int, BK: int, threads: int):
    import tilelang.language as T

    gqa = HQ // HKV
    sc = 1.4426950408889634 / math.sqrt(D)

    @T.prim_func
    def _tl_fp8_gqa_causal_rs_pf(
        Q_t: T.Tensor((HQ, S, D), "float8_e4m3fn"),
        K_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        V_t: T.Tensor((HKV, S, D), "float8_e4m3fn"),
        O_t: T.Tensor((HQ, S, D), "float16"),
    ):
        with T.Kernel(S // BM, HQ, threads=threads) as (bx, by):
            Q_s = T.alloc_shared((BM, D), "float8_e4m3fn")
            K_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            V_s = T.alloc_shared((BK, D), "float8_e4m3fn")
            VT_s = T.alloc_shared((D, BK), "float8_e4m3fn")
            acc_s = T.alloc_fragment((BM, BK), "float32")
            S_f = T.alloc_fragment((BM, BK), "float8_e4m3fn")
            acc_o = T.alloc_fragment((BM, D), "float32")
            m_i = T.alloc_fragment((BM,), "float32")
            m_prev = T.alloc_fragment((BM,), "float32")
            l_i = T.alloc_fragment((BM,), "float32")
            l_cur = T.alloc_fragment((BM,), "float32")
            m_scale = T.alloc_fragment((BM,), "float32")
            O_s = T.alloc_shared((BM, D), "float16")
            T.copy(Q_t[by, bx * BM, 0], Q_s)
            T.fill(acc_o, 0.0)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1.0e9)
            loop_range = T.ceildiv((bx + 1) * BM, BK)
            for k in T.Pipelined(loop_range, num_stages=2):
                T.copy(K_t[by // gqa, k * BK, 0], K_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BK + j, acc_s[i, j] * sc, -1.0e9)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m_scale[i] = T.exp2(m_prev[i] - m_i[i])
                for i, j in T.Parallel(BM, BK):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_cur, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_i[i] = l_i[i] * m_scale[i] + l_cur[i]
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] = acc_o[i, j] * m_scale[i]
                T.copy(acc_s, S_f)
                T.copy(V_t[by // gqa, k * BK, 0], V_s)
                for i, j in T.Parallel(D, BK):
                    VT_s[i, j] = V_s[j, i]
                T.gemm(S_f, VT_s, acc_o, transpose_B=True)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O_s)
            T.copy(O_s, O_t[by, bx * BM, 0])

    return _tl_fp8_gqa_causal_rs_pf


def _make_w4a16_swiglu_pf(M: int, N: int, K: int, G: int, BM: int, BN: int, BK: int, threads: int):
    import tilelang.language as T

    @T.prim_func
    def _tl_w4a16_swiglu_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wgq_t: T.Tensor((K, N), "uint4"),
        Sg_t: T.Tensor((K // G, N), "float16"),
        Wuq_t: T.Tensor((K, N), "uint4"),
        Su_t: T.Tensor((K // G, N), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wgq_s = T.alloc_shared((BK, BN), "uint4")
            Wuq_s = T.alloc_shared((BK, BN), "uint4")
            Wg_f = T.alloc_fragment((BK, BN), "float16")
            Wu_f = T.alloc_fragment((BK, BN), "float16")
            Wg_s = T.alloc_shared((BK, BN), "float16")
            Wu_s = T.alloc_shared((BK, BN), "float16")
            Cg_f = T.alloc_fragment((BM, BN), "float32")
            Cu_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.clear(Cg_f)
            T.clear(Cu_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM, k * BK], X_s)
                T.copy(Wgq_t[k * BK, bx * BN], Wgq_s)
                for i, j in T.Parallel(BK, BN):
                    Wg_f[i, j] = (T.cast(Wgq_s[i, j], "float16") - T.float16(8.0)) * Sg_t[(k * BK) // G, bx * BN + j]
                T.copy(Wg_f, Wg_s)
                T.gemm(X_s, Wg_s, Cg_f)
                T.copy(Wuq_t[k * BK, bx * BN], Wuq_s)
                for i, j in T.Parallel(BK, BN):
                    Wu_f[i, j] = (T.cast(Wuq_s[i, j], "float16") - T.float16(8.0)) * Su_t[(k * BK) // G, bx * BN + j]
                T.copy(Wu_f, Wu_s)
                T.gemm(X_s, Wu_s, Cu_f)
            for i, j in T.Parallel(BM, BN):
                C_s[i, j] = T.cast(Cg_f[i, j] * T.sigmoid(Cg_f[i, j]) * Cu_f[i, j], "float16")
            T.copy(C_s, Y_t[by * BM, bx * BN])

    return _tl_w4a16_swiglu_pf


def _make_fp8_two_gemm_pf(B: int, STEPS: int, M: int, N: int, K: int, threads: int):
    import tilelang.language as T

    @T.prim_func
    def _tl_fp8_two_gemm_pf(
        A_t: T.Tensor((B, STEPS, M, K), "float8_e4m3fn"),
        BT_t: T.Tensor((B, STEPS, N, K), "float8_e4m3fn"),
        D_t: T.Tensor((B, STEPS, M, N), "float8_e4m3fn"),
        Y_t: T.Tensor((B, N, N), "float16"),
    ):
        with T.Kernel(B, threads=threads) as bx:
            A_s = T.alloc_shared((M, K), "float8_e4m3fn")
            BT_s = T.alloc_shared((N, K), "float8_e4m3fn")
            D_s = T.alloc_shared((M, N), "float8_e4m3fn")
            DT_s = T.alloc_shared((N, M), "float8_e4m3fn")
            C1_f = T.alloc_fragment((M, N), "float32")
            S_s = T.alloc_shared((M, N), "float8_e4m3fn")
            ST_s = T.alloc_shared((N, M), "float8_e4m3fn")
            O_f = T.alloc_fragment((N, N), "float32")
            O_s = T.alloc_shared((N, N), "float16")
            T.clear(O_f)
            for t in T.Pipelined(STEPS, num_stages=2):
                T.copy(A_t[bx, t, 0:M, 0:K], A_s)
                T.copy(BT_t[bx, t, 0:N, 0:K], BT_s)
                T.copy(D_t[bx, t, 0:M, 0:N], D_s)
                T.gemm(A_s, BT_s, C1_f, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(M, N):
                    S_s[i, j] = T.cast(T.max(C1_f[i, j], T.float32(0.0)), "float8_e4m3fn")
                for i, j in T.Parallel(N, M):
                    ST_s[i, j] = S_s[j, i]
                for i, j in T.Parallel(N, M):
                    DT_s[i, j] = D_s[j, i]
                T.gemm(ST_s, DT_s, O_f, transpose_B=True)
            T.copy(O_f, O_s)
            T.copy(O_s, Y_t[bx, 0:N, 0:N])

    return _tl_fp8_two_gemm_pf


def _make_w8a16_qkv_pf(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    import tilelang.language as T

    @T.prim_func
    def _tl_w8a16_qkv_pf(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "float8_e4m3fn"),
        Sq_t: T.Tensor((N,), "float16"),
        Wk_t: T.Tensor((K, N), "float8_e4m3fn"),
        Sk_t: T.Tensor((N,), "float16"),
        Wv_t: T.Tensor((K, N), "float8_e4m3fn"),
        Sv_t: T.Tensor((N,), "float16"),
        Yq_t: T.Tensor((M, N), "float16"),
        Yk_t: T.Tensor((M, N), "float16"),
        Yv_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            Wk_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            Wv_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            Wq_f = T.alloc_fragment((BK, BN), "float16")
            Wk_f = T.alloc_fragment((BK, BN), "float16")
            Wv_f = T.alloc_fragment((BK, BN), "float16")
            Wq_d = T.alloc_shared((BK, BN), "float16")
            Wk_d = T.alloc_shared((BK, BN), "float16")
            Wv_d = T.alloc_shared((BK, BN), "float16")
            Sq_f = T.alloc_fragment((BN,), "float16")
            Sk_f = T.alloc_fragment((BN,), "float16")
            Sv_f = T.alloc_fragment((BN,), "float16")
            Cq_f = T.alloc_fragment((BM, BN), "float32")
            Ck_f = T.alloc_fragment((BM, BN), "float32")
            Cv_f = T.alloc_fragment((BM, BN), "float32")
            Cq_s = T.alloc_shared((BM, BN), "float16")
            Ck_s = T.alloc_shared((BM, BN), "float16")
            Cv_s = T.alloc_shared((BM, BN), "float16")
            T.copy(Sq_t[bx * BN:(bx + 1) * BN], Sq_f)
            T.copy(Sk_t[bx * BN:(bx + 1) * BN], Sk_f)
            T.copy(Sv_t[bx * BN:(bx + 1) * BN], Sv_f)
            T.clear(Cq_f)
            T.clear(Ck_f)
            T.clear(Cv_f)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(X_t[by * BM, k * BK], X_s)
                T.copy(Wq_t[k * BK, bx * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    Wq_f[i, j] = T.cast(Wq_s[i, j], "float16") * Sq_f[j]
                T.copy(Wq_f, Wq_d)
                T.gemm(X_s, Wq_d, Cq_f)
                T.copy(Wk_t[k * BK, bx * BN], Wk_s)
                for i, j in T.Parallel(BK, BN):
                    Wk_f[i, j] = T.cast(Wk_s[i, j], "float16") * Sk_f[j]
                T.copy(Wk_f, Wk_d)
                T.gemm(X_s, Wk_d, Ck_f)
                T.copy(Wv_t[k * BK, bx * BN], Wv_s)
                for i, j in T.Parallel(BK, BN):
                    Wv_f[i, j] = T.cast(Wv_s[i, j], "float16") * Sv_f[j]
                T.copy(Wv_f, Wv_d)
                T.gemm(X_s, Wv_d, Cv_f)
            T.copy(Cq_f, Cq_s)
            T.copy(Cq_s, Yq_t[by * BM, bx * BN])
            T.copy(Ck_f, Ck_s)
            T.copy(Ck_s, Yk_t[by * BM, bx * BN])
            T.copy(Cv_f, Cv_s)
            T.copy(Cv_s, Yv_t[by * BM, bx * BN])

    return _tl_w8a16_qkv_pf


def _check_gpu_interference() -> tuple[bool, list[str]]:
    """Detect any foreign compute processes on the active CUDA GPU (returns `(busy, apps)`)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader", "-i", vis],
            text=True,
            timeout=5,
        ).strip()
        me = str(os.getpid())
        others = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith(me + ",")]
        return (len(others) > 0), others
    except Exception:
        return False, []


CURATED_WORKLOADS: tuple[str, ...] = (
    "marlin",
    "llama3_70b_ffn",
    "w8a16_swiglu",
    "marlin_w4_g128",
    "w4a16_swiglu",
    "w8a16_qkv",
    "fp8_vtrans",
    "fp8_two_gemm",
    "fp8_fa_v_sd",
    "fp8_gqa_causal",
    "deepseek_mla_shared",
    "fp16_fa3_causal",
)


# ---------------------------------------------------------------------------
# Common Formatting & Plan Key Helpers
# ---------------------------------------------------------------------------

def _jp_cache_key(jp: JointPlan) -> tuple:
    p = jp.pipeline
    return (
        tuple(sorted(jp.tile.items())),
        jp.layout.native_equivalent,
        jp.layout.tag,
        tuple(sorted(rw.get("kind", "") for rw in jp.layout.rewrites)),
        pipeline_mode_tag(p),
        p.num_warps,
        tuple(sorted(p.versions.items())),
        tuple(sorted((se.get("buf_name", ""), se.get("depth", 0), bool(se.get("early_release", False))) for se in p.sync_edges)),
        jp.reg_profile,
    )


def _parse_native_cfg(cfg: str, backend: str) -> tuple[dict[str, int], int, int, bool]:
    """Parse saved `native_cfg` string into `(tile_dict, stages, num_warps, warp_specialize)`."""
    m_dict = re.search(r"(\{[^}]*\})", cfg)
    td = ast.literal_eval(m_dict.group(1)) if m_dict else {}
    m_s = re.search(r"\bs=(\d+)", cfg)
    m_w = re.search(r"\bw=(\d+)", cfg)
    m_ws = re.search(r"\bws=(\d+)", cfg)
    stg = int(m_s.group(1)) if m_s else 2
    ws = bool(int(m_ws.group(1))) if m_ws else False
    if m_w:
        nw = int(m_w.group(1))
    else:
        nw = int(td.get("threads", 128)) // 32 if backend == "TileLang" else int(td.get("num_warps", 4))
    return td, stg, nw, ws


_ADD_PIPEFIRST_MAP: dict[tuple[str, str], dict[str, Any]] | None = None


def _pack_result(
    backend: str,
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    nat_ms: float,
    nat_cfg: str,
    pf_ms: float,
    pf_cfg: str,
    lo_np_ms: float,
    lo_np_cfg: str,
    bl_np_ms: float,
    bl_np_cfg: str,
    jnt_ms: float,
    jnt_cfg: str,
    jnt_meta: dict[str, Any],
    err: float,
    wall_s: float,
    interference_apps: list[str] | None = None,
) -> dict[str, Any]:
    nat_tf = flops / (max(1e-9, nat_ms) * 1e9)
    pf_tf = flops / (max(1e-9, pf_ms) * 1e9)
    lo_tf = flops / (max(1e-9, lo_np_ms) * 1e9)
    bl_tf = flops / (max(1e-9, bl_np_ms) * 1e9)
    jnt_tf = flops / (max(1e-9, jnt_ms) * 1e9)
    sp_nat = nat_ms / max(1e-9, jnt_ms)
    sp_pf = pf_ms / max(1e-9, jnt_ms)
    sp_lo = lo_np_ms / max(1e-9, jnt_ms)
    sp_bl = bl_np_ms / max(1e-9, jnt_ms)
    interf = bool(interference_apps)
    if interf:
        print(f"    [WARN-INTERFERENCE] Foreign GPU apps during {backend}:{wid}: {interference_apps}", flush=True)
    print(
        f"[{backend:<8}] {name:<24} ({shape_str:<20}) | "
        f"Native={nat_ms:7.4f}ms ({nat_tf:5.1f}TF) | "
        f"Pipe1st={pf_ms:7.4f}ms ({pf_tf:5.1f}TF) | "
        f"Lay1st+NP={lo_np_ms:7.4f}ms ({lo_tf:5.1f}TF) | "
        f"Joint={jnt_ms:7.4f}ms ({jnt_tf:5.1f}TF) | "
        f"vsNat={sp_nat:5.2f}x | vsPF={sp_pf:5.2f}x | vsLayNP={sp_lo:5.2f}x | "
        f"err={err:.4f} | {wall_s:.1f}s",
        flush=True,
    )
    print(f"    Native   : {nat_cfg}", flush=True)
    print(f"    PipeFirst: {pf_cfg}", flush=True)
    print(f"    LayOnlyNP: {lo_np_cfg}", flush=True)
    print(f"    BestLayNP: {bl_np_cfg}", flush=True)
    print(f"    Joint    : {jnt_cfg}", flush=True)
    return {
        "backend": backend,
        "id": wid,
        "name": name,
        "shape": shape_str,
        "flops": flops,
        "native_ms": round(nat_ms, 5),
        "native_tf": round(nat_tf, 1),
        "native_cfg": nat_cfg,
        "pipefirst_ms": round(pf_ms, 5),
        "pipefirst_tf": round(pf_tf, 1),
        "pipefirst_cfg": pf_cfg,
        "layonly_natpipe_ms": round(lo_np_ms, 5),
        "layonly_natpipe_tf": round(lo_tf, 1),
        "layonly_natpipe_cfg": lo_np_cfg,
        "bestlay_natpipe_ms": round(bl_np_ms, 5),
        "bestlay_natpipe_tf": round(bl_tf, 1),
        "bestlay_natpipe_cfg": bl_np_cfg,
        "joint_ms": round(jnt_ms, 5),
        "joint_tf": round(jnt_tf, 1),
        "joint_cfg": jnt_cfg,
        "joint_meta": jnt_meta,
        "speedup_vs_native": round(sp_nat, 4),
        "speedup_vs_pipefirst": round(sp_pf, 4),
        "speedup_vs_layonly_natpipe": round(sp_lo, 4),
        "speedup_vs_bestlay_natpipe": round(sp_bl, 4),
        "max_err": round(err, 6),
        "wall_s": round(wall_s, 1),
        "interference_detected": interf,
        "interference_apps": list(interference_apps or ()),
    }


def _filter_representative_layouts(g: Any, lps: list[LayoutPlan], max_per_family: int = 1) -> list[LayoutPlan]:
    """Keep All-G2S/TMA Pareto layouts across EVERY distinct (rewrite, layout_family) group."""
    g2s = [lp for lp in lps if is_all_g2s_tma_layout(g, lp)]
    base = g2s if g2s else list(lps)

    def _lp_rank(lp: LayoutPlan) -> tuple:
        in_trans = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and "trans" in c.call_action)
        in_prep = sum(1 for c in lp.contracts.values() if c.loop_depth > 0 and c.prep_action is not None)
        return (resource_key(lp), in_trans, -in_prep)

    by_sig: dict[tuple[Any, ...], list[LayoutPlan]] = {}
    for lp in sorted(base, key=_lp_rank):
        sig = (tuple(sorted(rw.get("kind", "") for rw in lp.rewrites)), layout_family_tag(lp, g))
        by_sig.setdefault(sig, [])
        if len(by_sig[sig]) < max_per_family:
            by_sig[sig].append(lp)
    out: list[LayoutPlan] = []
    for lst in by_sig.values():
        out.extend(lst)
    return out


# ---------------------------------------------------------------------------
# TileLang Unified 3-Way Evaluator
# ---------------------------------------------------------------------------

def eval_tl_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    tile_configs: list[dict[str, Any]],
    make_pf_fn: Callable[[dict[str, Any]], Any],
    run_args_fn: Callable[[Any], tuple[Callable[[], None], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    make_rs_pf_fn: Callable[[dict[str, Any]], Any] | None = None,
    err_tol: float = 0.08,
    max_stages: int = 4,
    budget: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, pre_apps = _check_gpu_interference()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    pf_by_tile: dict[tuple[tuple[str, int], ...], Any] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        pf = make_pf_fn(tc)
        g = tl_extract_graph(pf, static_weights=static_weights, arch=H100_SPEC)
        _, lps = solve_graph_layouts(g, H100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        pf_by_tile[tkey] = pf

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    comp_lock = threading.Lock()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}

    def _compile(jp: JointPlan, *, extract_ptx: bool = True):
        ck = (_jp_cache_key(jp), extract_ptx)
        with comp_lock:
            if ck in comp_fail:
                raise RuntimeError("cached fail")
            hit = comp_cache.get(ck)
        if hit is not None:
            return hit
        tkey = tuple(sorted(jp.tile.items()))
        g = graph_by_tile[tkey][0]
        try:
            art = tl_lower_and_compile(
                pf_by_tile[tkey], jp, graph=g, static_weights=static_weights, arch=H100_SPEC, extract_ptx=extract_ptx
            )
        except Exception:
            with comp_lock:
                comp_fail.add(ck)
            raise
        val = (art, art.ledger, art.ir_sha256)
        with comp_lock:
            comp_cache[ck] = val
        return val

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            launch, clear_fn, err_fn = run_args_fn(art)
            clear_fn()
            launch()
            torch.cuda.synchronize()
            err = float(err_fn())
            if not math.isfinite(err) or err > err_tol:
                bench_cache[sha] = (1e9, 0.0, err, False)
            else:
                ms = bench_ms(launch, warmup=12, rep=40)
                bench_cache[sha] = (ms, 0.0, err, True)
        return bench_cache[sha]

    def _eval_one(jp: JointPlan, *, extract_ptx: bool = False) -> tuple[float, float, Any] | None:
        try:
            art, _, _ = _compile(jp, extract_ptx=extract_ptx)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art)
        except Exception:
            pass
        return None

    # Fast incremental `--add-pipefirst` path: keep existing Native/LayOnly+NP/Joint untouched,
    # measure ONLY Pipeline-First on the saved native optimal `(tile*, s*, ws*)`!
    if _ADD_PIPEFIRST_MAP is not None and ("tilelang", wid) in _ADD_PIPEFIRST_MAP:
        prev_r = dict(_ADD_PIPEFIRST_MAP[("tilelang", wid)])
        td_p, stg_p, nw_p, ws_p = _parse_native_cfg(prev_r["native_cfg"], "TileLang")
        tkey_p = tuple(sorted(td_p.items()))
        pf_best = (float(prev_r["native_ms"]), f"fallback_native ({prev_r['native_cfg']})", float(prev_r.get("max_err", 0.0)))
        if tkey_p in graph_by_tile:
            p_locked = PipelinePlan(num_stages=stg_p, num_warps=nw_p, warp_specialize=ws_p)
            for lp in graph_by_tile[tkey_p][1]:
                r = _eval_one(JointPlan(td_p, lp, p_locked))
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_p} {lp.tag[:32]} pf_s{stg_p}_ws{int(ws_p)}", r[1])
        pf_tf = flops / (max(1e-9, pf_best[0]) * 1e9)
        sp_pf = pf_best[0] / max(1e-9, float(prev_r["joint_ms"]))
        prev_r["pipefirst_ms"] = round(pf_best[0], 5)
        prev_r["pipefirst_tf"] = round(pf_tf, 1)
        prev_r["pipefirst_cfg"] = pf_best[1]
        prev_r["speedup_vs_pipefirst"] = round(sp_pf, 4)
        print(
            f"[TileLang] {name:<24} | PipeFirst={pf_best[0]:7.4f}ms ({pf_tf:5.1f}TF) | "
            f"Joint={prev_r['joint_ms']:7.4f}ms | vsPF={sp_pf:5.2f}x | {pf_best[1]}",
            flush=True,
        )
        return prev_r

    # [1] Strongest Native TileLang (SS + optional RS across all tiles x stages=2..max x WS={F,T})
    nat_best = (1e9, "N/A", 0.0)
    nat_meta: tuple[dict[str, int], int, int, bool] | None = None
    for tkey in graph_by_tile:
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws))
                r = _eval_one(jp)
                if r is not None and r[0] < nat_best[0]:
                    nat_best = (r[0], f"SS {td} s={stg} ws={int(ws)}", r[1])
                    nat_meta = (td, stg, nw, ws)
        if make_rs_pf_fn is not None:
            pf_rs = make_rs_pf_fn(td)
            for stg in range(2, max_stages + 1):
                for ws in (False, True):
                    jp_rs = JointPlan(td, LayoutPlan("native_equivalent", native_equivalent=True), PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=ws))
                    try:
                        art_rs = tl_lower_and_compile(pf_rs, jp_rs, static_weights=static_weights, arch=H100_SPEC, extract_ptx=False)
                        ms, _, err, ok = _bench(art_rs, jp_rs)
                        if ok and ms < nat_best[0]:
                            nat_best = (ms, f"RS {td} s={stg} ws={int(ws)}", err)
                            nat_meta = (td, stg, nw, ws)
                    except Exception:
                        pass

    # [1b] Pipeline-First (TileLang pass-order decoupled baseline):
    #      Lock Native best `(tile*, stages*, ws*)`, sweep LayPipe All-TMA Pareto layouts!
    pf_best = (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    if nat_meta is not None:
        td_p, stg_p, nw_p, ws_p = nat_meta
        tkey_p = tuple(sorted(td_p.items()))
        if tkey_p in graph_by_tile:
            p_locked = PipelinePlan(num_stages=stg_p, num_warps=nw_p, warp_specialize=ws_p)
            for lp in graph_by_tile[tkey_p][1]:
                r = _eval_one(JointPlan(td_p, lp, p_locked))
                if r is not None and r[0] < pf_best[0]:
                    pf_best = (r[0], f"{td_p} {lp.tag[:32]} pf_s{stg_p}_ws{int(ws_p)}", r[1])

    # [2] Strictly Decoupled Layout-Only + Native TileLang Pipeline Pass:
    #     Step 2a: Independently tune (tile, layout) under default pipeline (1G, s=2, ws=False)
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("threads", 128)) // 32
        p_def = PipelinePlan(num_stages=2, num_warps=nw, warp_specialize=False)
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def))
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    #     Step 2b: Lock (tile_L*, layout_L*) and sweep ONLY Native TileLang's pipeline pass (s=2..max x WS={F,T})
    lo_np_best = (1e9, "N/A", 0.0)
    if seed_best is not None:
        _, td_l, lp_l = seed_best
        nw_l = int(td_l.get("threads", 128)) // 32
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                jp = JointPlan(td_l, lp_l, PipelinePlan(num_stages=stg, num_warps=nw_l, warp_specialize=ws))
                r = _eval_one(jp)
                if r is not None and r[0] < lo_np_best[0]:
                    lo_np_best = (r[0], f"{td_l} {lp_l.tag[:32]} natpipe_s{stg}_ws{int(ws)}", r[1])

    # [3] LayPipe Full Joint (`ptxas_guided_tune` across full Tile x Layout x Upgraded Pipeline)
    res = ptxas_guided_tune(
        graph_by_tile, lambda jp: _compile(jp, extract_ptx=True), _bench, H100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=False, include_ws_profiles=True,
        compile_workers=4,
    )
    jnt = res.best
    assert jnt is not None

    # Diagnostic: BestLay + Native Pipeline Pass (oracle joint layout + native pipeline pass ONLY)
    bl_np_best = (1e9, "N/A", 0.0)
    td_j, lp_j = dict(jnt.plan.tile), jnt.plan.layout
    nw_j = int(td_j.get("threads", 128)) // 32
    for stg in range(2, max_stages + 1):
        for ws in (False, True):
            jp = JointPlan(td_j, lp_j, PipelinePlan(num_stages=stg, num_warps=nw_j, warp_specialize=ws))
            r = _eval_one(jp)
            if r is not None and r[0] < bl_np_best[0]:
                bl_np_best = (r[0], f"{td_j} {lp_j.tag[:32]} natpipe_s{stg}_ws{int(ws)}", r[1])

    jnt_ms = jnt.t_call_ms
    jnt_err = jnt.max_err
    jnt_plan = jnt.plan
    jnt_led = jnt.ledger
    rp_str = f"_r{jnt_plan.reg_profile[0]}_{jnt_plan.reg_profile[1]}" if jnt_plan.reg_profile else ""
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)}{rp_str} "
        f"vers={dict(jnt_plan.pipeline.versions)}"
    )

    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "reg_profile": list(jnt_plan.reg_profile) if jnt_plan.reg_profile else None,
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    _, post_apps = _check_gpu_interference()
    return _pack_result(
        "TileLang", wid, name, shape_str, flops,
        nat_best[0], nat_best[1],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt_ms, jnt_cfg, jnt_meta, jnt_err, time.perf_counter() - t0,
        interference_apps=sorted(set(pre_apps + post_apps)),
    )


# ---------------------------------------------------------------------------
# Triton / Gluon Unified 3-Way Evaluator
# ---------------------------------------------------------------------------

def eval_tr_workload(
    wid: str,
    name: str,
    shape_str: str,
    flops: float,
    jit_fn: Any,
    tile_configs: list[dict[str, Any]],
    make_ctx_fn: Callable[[dict[str, Any]], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]],
    static_weights: tuple[str, ...],
    *,
    safe_ws_fn: Callable[[dict[str, Any]], bool] | None = None,
    err_tol: float = 0.08,
    max_stages: int = 4,
    budget: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, pre_apps = _check_gpu_interference()
    wcache = StaticWeightCache()
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, list[LayoutPlan]]] = {}
    ctx_by_tile: dict[tuple[tuple[str, int], ...], tuple[tuple[Any, ...], dict[str, Any], tuple[int, ...], Callable[[], None], Callable[[], float]]] = {}

    for tc in tile_configs:
        tkey = tuple(sorted(tc.items()))
        args, ce, grid, clear_fn, err_fn = make_ctx_fn(tc)
        nw = int(tc.get("num_warps", 4))
        ce_clean = {**ce, "WS": False}
        g = tr_extract_graph(jit_fn, args, ce_clean, static_weights=static_weights, arch=H100_SPEC, grid=grid, num_warps=nw)
        _, lps = solve_graph_layouts(g, H100_SPEC)
        graph_by_tile[tkey] = (g, _filter_representative_layouts(g, lps))
        ctx_by_tile[tkey] = (args, ce, grid, clear_fn, err_fn)

    comp_cache: dict[tuple, tuple[Any, Any, str]] = {}
    comp_fail: set[tuple] = set()
    bench_cache: dict[str, tuple[float, float, float, bool]] = {}

    def _compile(jp: JointPlan):
        ck = _jp_cache_key(jp)
        if ck in comp_fail:
            raise RuntimeError("cached fail")
        if ck not in comp_cache:
            tkey = tuple(sorted(jp.tile.items()))
            g = graph_by_tile[tkey][0]
            args, ce, grid, _, _ = ctx_by_tile[tkey]
            ce_run = {**ce, "WS": False}
            try:
                art = tr_lower_and_compile(
                    jit_fn, jp, sample_args=args, constexprs=ce_run, graph=g,
                    static_weights=static_weights, arch=H100_SPEC, grid=grid, weight_cache=wcache,
                )
            except Exception:
                comp_fail.add(ck)
                raise
            comp_cache[ck] = (art, art.ledger, art.ir_sha256)
        return comp_cache[ck]

    def _bench(art: Any, jp: JointPlan):
        sha = art.ir_sha256
        if sha not in bench_cache:
            tkey = tuple(sorted(jp.tile.items()))
            args, _, grid, clear_fn, err_fn = ctx_by_tile[tkey]
            arg_names = list(getattr(jit_fn, "arg_names", ()))
            bound = {arg_names[i]: args[i] for i in range(min(len(arg_names), len(args)))}
            prepacked: dict[str, Any] = {}
            if art.repack_fns:
                for pn, rfn in art.repack_fns.items():
                    raw = bound[pn].base if hasattr(bound[pn], "base") else bound[pn]
                    prepacked[pn] = rfn(raw)
            launch = art.prepare_launch(*args, grid=grid, prepacked=prepacked)
            clear_fn()
            launch()
            torch.cuda.synchronize()
            err = float(err_fn())
            if not math.isfinite(err) or err > err_tol:
                bench_cache[sha] = (1e9, 0.0, err, False)
            else:
                ms = bench_ms(launch, warmup=12, rep=40)
                bench_cache[sha] = (ms, 0.0, err, True)
        return bench_cache[sha]

    def _eval_one(jp: JointPlan) -> tuple[float, float, Any] | None:
        try:
            art, _, _ = _compile(jp)
            ms, _, err, ok = _bench(art, jp)
            if ok:
                return (ms, err, art)
        except Exception:
            pass
        return None

    def _run_pipefirst_tr(td_clean: dict[str, int], stg_p: int, nw_p: int, ws_p: bool, nat_ms_f: float, nat_cfg_s: str, nat_err_f: float) -> tuple[float, str, float]:
        pf_b = (nat_ms_f, f"fallback_native ({nat_cfg_s})", nat_err_f)
        td_pf = {**td_clean, "num_warps": nw_p}
        tkey_pf = tuple(sorted(td_pf.items()))
        if tkey_pf not in graph_by_tile:
            try:
                args_pf, ce_pf, grid_pf, clr_pf, err_pf = make_ctx_fn(td_pf)
                g_pf = tr_extract_graph(jit_fn, args_pf, {**ce_pf, "WS": False}, static_weights=static_weights, arch=H100_SPEC, grid=grid_pf, num_warps=nw_p)
                _, lps_pf = solve_graph_layouts(g_pf, H100_SPEC)
                graph_by_tile[tkey_pf] = (g_pf, _filter_representative_layouts(g_pf, lps_pf))
                ctx_by_tile[tkey_pf] = (args_pf, ce_pf, grid_pf, clr_pf, err_pf)
            except Exception:
                return pf_b
        p_locked = PipelinePlan(
            num_stages=stg_p, num_warps=nw_p, warp_specialize=ws_p,
            num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
            async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
            prep_mode="consumer", sync_edges=(), versions={},
        )
        for lp in graph_by_tile[tkey_pf][1]:
            r = _eval_one(JointPlan(td_pf, lp, p_locked, reg_profile=None))
            if r is not None and r[0] < pf_b[0]:
                pf_b = (r[0], f"{td_pf} {lp.tag[:32]} pf_s{stg_p}_ws{int(ws_p)}", r[1])
        return pf_b

    # Fast incremental `--add-pipefirst` path on Triton
    if _ADD_PIPEFIRST_MAP is not None and ("triton", wid) in _ADD_PIPEFIRST_MAP:
        prev_r = dict(_ADD_PIPEFIRST_MAP[("triton", wid)])
        td_p, stg_p, nw_p, ws_p = _parse_native_cfg(prev_r["native_cfg"], "Triton")
        pf_best = _run_pipefirst_tr(td_p, stg_p, nw_p, ws_p, float(prev_r["native_ms"]), prev_r["native_cfg"], float(prev_r.get("max_err", 0.0)))
        pf_tf = flops / (max(1e-9, pf_best[0]) * 1e9)
        sp_pf = pf_best[0] / max(1e-9, float(prev_r["joint_ms"]))
        prev_r["pipefirst_ms"] = round(pf_best[0], 5)
        prev_r["pipefirst_tf"] = round(pf_tf, 1)
        prev_r["pipefirst_cfg"] = pf_best[1]
        prev_r["speedup_vs_pipefirst"] = round(sp_pf, 4)
        print(
            f"[Triton  ] {name:<24} | PipeFirst={pf_best[0]:7.4f}ms ({pf_tf:5.1f}TF) | "
            f"Joint={prev_r['joint_ms']:7.4f}ms | vsPF={sp_pf:5.2f}x | {pf_best[1]}",
            flush=True,
        )
        return prev_r

    # [1] Strongest Native Triton TMA (`@triton.jit` across unique tiles x stages=2..max x nw={4,8} x WS={F,T})
    nat_best = (1e9, "N/A", 0.0)
    nat_meta: tuple[dict[str, int], int, int, bool] | None = None
    seen_nat_tile: set[tuple[tuple[str, int], ...]] = set()
    for tkey in graph_by_tile:
        td_clean = {k: v for k, v in dict(tkey).items() if k != "num_warps"}
        ntk = tuple(sorted(td_clean.items()))
        if ntk in seen_nat_tile:
            continue
        seen_nat_tile.add(ntk)
        args, ce, grid, clear_fn, err_fn = ctx_by_tile[tkey]
        ws_opts = (False, True) if (safe_ws_fn is None or safe_ws_fn(td_clean)) else (False,)
        for ws in ws_opts:
            ce_nat = {**ce, "WS": ws}
            for nw in (4, 8):
                for stg in range(2, max_stages + 1):
                    jp_n = JointPlan(
                        td_clean, LayoutPlan("native_equivalent", native_equivalent=True),
                        PipelinePlan(num_stages=stg, num_warps=nw, warp_specialize=False),
                    )
                    try:
                        art = tr_lower_and_compile(jit_fn, jp_n, sample_args=args, constexprs=ce_nat, grid=grid, arch=H100_SPEC)
                        fn = art.prepare_launch(*args, grid=grid)
                        clear_fn()
                        fn()
                        torch.cuda.synchronize()
                        err = float(err_fn())
                        if not math.isfinite(err) or err > err_tol:
                            continue
                        ms = bench_ms(fn, warmup=12, rep=40)
                        if ms < nat_best[0]:
                            nat_best = (ms, f"{td_clean} s={stg} w={nw} ws={int(ws)}", err)
                            nat_meta = (td_clean, stg, nw, ws)
                    except Exception:
                        pass

    # [1b] Pipeline-First: Lock Native best `(tile*, s*, nw*, ws*)`, sweep LayPipe layouts!
    pf_best = (
        _run_pipefirst_tr(nat_meta[0], nat_meta[1], nat_meta[2], nat_meta[3], nat_best[0], nat_best[1], nat_best[2])
        if nat_meta is not None else (nat_best[0], f"fallback_native ({nat_best[1]})", nat_best[2])
    )

    def _sweep_native_sym_pipe(td: dict[str, int], lp: LayoutPlan) -> tuple[float, str, float]:
        best = (1e9, "N/A", 0.0)
        nw = int(td.get("num_warps", 4))
        for stg in range(2, max_stages + 1):
            for ws in (False, True):
                p_sym = PipelinePlan(
                    num_stages=stg, num_warps=nw, warp_specialize=ws,
                    num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
                    async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
                    prep_mode="consumer", sync_edges=(), versions={},
                )
                r = _eval_one(JointPlan(td, lp, p_sym, reg_profile=None))
                if r is not None and r[0] < best[0]:
                    best = (r[0], f"{td} {lp.tag[:32]} sym_s{stg}_ws{int(ws)}", r[1])
        return best

    # [2] Strictly Decoupled Layout-Only + Native Symmetric Pipeline:
    #     Step 2a: Tune (tile, layout) under default 1G s=2, ws=False
    seed_best: tuple[float, dict[str, int], LayoutPlan] | None = None
    for tkey, (_, lps) in graph_by_tile.items():
        td = dict(tkey)
        nw = int(td.get("num_warps", 4))
        p_def = PipelinePlan(
            num_stages=2, num_warps=nw, warp_specialize=False,
            num_consumer_groups=1, ping_pong=False, k_sub_stages=1,
            async_wgmma_overlap=False, per_buf_last_use_prefetch=False,
            prep_mode="consumer", sync_edges=(), versions={},
        )
        for lp in lps:
            r = _eval_one(JointPlan(td, lp, p_def, reg_profile=None))
            if r is not None and (seed_best is None or r[0] < seed_best[0]):
                seed_best = (r[0], td, lp)

    #     Step 2b: Lock (tile_L*, layout_L*) and sweep ONLY symmetric static pipeline (s=2..max x WS={F,T})
    lo_np_best = _sweep_native_sym_pipe(seed_best[1], seed_best[2]) if seed_best is not None else (1e9, "N/A", 0.0)

    # [3] LayPipe Full Joint (`ptxas_guided_tune` across Tile x Layout x Upgraded Pipeline)
    res = ptxas_guided_tune(
        graph_by_tile, _compile, _bench, H100_SPEC,
        budget=budget, max_stages=max_stages, per_bucket=5,
        include_native=False, include_ws_profiles=True,
    )
    jnt = res.best
    assert jnt is not None

    # Diagnostic: BestLay + Symmetric Pipeline ONLY
    bl_np_best = _sweep_native_sym_pipe(dict(jnt.plan.tile), jnt.plan.layout)

    jnt_ms = jnt.t_call_ms
    jnt_err = jnt.max_err
    jnt_plan = jnt.plan
    jnt_led = jnt.ledger
    rp_str = f"_r{jnt_plan.reg_profile[0]}_{jnt_plan.reg_profile[1]}" if jnt_plan.reg_profile else ""
    jnt_cfg = (
        f"{jnt_plan.tile} {jnt_plan.layout.tag[:32]} "
        f"{pipeline_mode_tag(jnt_plan.pipeline)}{rp_str} "
        f"vers={dict(jnt_plan.pipeline.versions)}"
    )

    jnt_meta = {
        "tile": dict(jnt_plan.tile),
        "layout_tag": jnt_plan.layout.tag,
        "rewrites": [rw.get("kind", "") for rw in jnt_plan.layout.rewrites],
        "pipeline_tag": pipeline_mode_tag(jnt_plan.pipeline),
        "versions": dict(jnt_plan.pipeline.versions),
        "reg_profile": list(jnt_plan.reg_profile) if jnt_plan.reg_profile else None,
        "regs": int(jnt_led.regs_per_thread),
        "spill_bytes": int(jnt_led.spill_bytes),
        "smem_bytes": int(jnt_led.smem_bytes),
        "cta_per_sm": int(jnt_led.cta_per_sm),
        "gpu_measured": len(res.measured),
        "pruned_by_ptxas": int(res.pruned_by_ptxas),
    }

    _, post_apps = _check_gpu_interference()
    return _pack_result(
        "Triton", wid, name, shape_str, flops,
        nat_best[0], nat_best[1],
        pf_best[0], pf_best[1],
        lo_np_best[0], lo_np_best[1],
        bl_np_best[0], bl_np_best[1],
        jnt_ms, jnt_cfg, jnt_meta, jnt_err, time.perf_counter() - t0,
        interference_apps=sorted(set(pre_apps + post_apps)),
    )


# ---------------------------------------------------------------------------
# Main Suite: Common Mainstream LLM Shapes Across Both TileLang & Triton
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified H100 Evaluation (Latest LayPipe System)")
    parser.add_argument("--backends", nargs="+", default=["tilelang", "triton"], choices=["tilelang", "triton"])
    parser.add_argument("--workloads", nargs="+", default=None)
    parser.add_argument("--save-json", type=str, default="results/H100/h100_unified_eval.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--add-pipefirst", action="store_true", help="Incrementally measure ONLY Pipeline-First onto existing JSON entries.")
    args = parser.parse_args()

    global _ADD_PIPEFIRST_MAP
    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
    results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.add_pipefirst and os.path.exists(args.save_json):
        prev = json.load(open(args.save_json, encoding="utf-8"))
        _ADD_PIPEFIRST_MAP = {}
        for r in prev.get("workloads", []):
            key = (r["backend"].lower(), r["id"])
            if "pipefirst_ms" in r:
                results.append(r)
                done_keys.add(key)
            else:
                _ADD_PIPEFIRST_MAP[key] = r
    elif args.resume and os.path.exists(args.save_json):
        prev = json.load(open(args.save_json, encoding="utf-8"))
        for r in prev.get("workloads", []):
            results.append(r)
            done_keys.add((r["backend"].lower(), r["id"]))

    def _save() -> None:
        all_rows = list(results)
        if _ADD_PIPEFIRST_MAP:
            have = {(r["backend"].lower(), r["id"]) for r in all_rows}
            for k, v in _ADD_PIPEFIRST_MAP.items():
                if k not in have:
                    all_rows.append(v)
        with open(args.save_json, "w", encoding="utf-8") as fp:
            json.dump({"gpu": torch.cuda.get_device_name(0), "triton_version": triton.__version__, "workloads": all_rows}, fp, indent=2)

    selected_workloads: set[str] | None = (
        None
        if (args.workloads is not None and "all" in args.workloads)
        else (set(args.workloads) if args.workloads is not None else set(CURATED_WORKLOADS))
    )

    def _should_run(backend: str, wid: str) -> bool:
        if backend not in args.backends:
            return False
        if selected_workloads is not None and wid not in selected_workloads:
            return False
        if (backend, wid) in done_keys:
            print(f"[RESUME] Skipping {backend}:{wid}")
            return False
        return True

    torch.manual_seed(0)
    busy0, apps0 = _check_gpu_interference()
    print("=" * 136, flush=True)
    print(f"H100 UNIFIED EVALUATION (LATEST LAYPIPE) | GPU: {torch.cuda.get_device_name(0)} | Triton {triton.__version__} | Curated={args.workloads is None}", flush=True)
    if busy0:
        print(f"[WARN] Foreign GPU processes detected at start: {apps0}", flush=True)
    else:
        print("[INFO] GPU is 100% exclusive/idle at start.", flush=True)
    print("=" * 136, flush=True)

    # =========================================================================
    # Shared Tensors for 2048x4096x4096 GEMM-family Workloads
    # =========================================================================
    M, N, K = 2048, 4096, 4096
    X16 = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
    Wq8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
    S16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
    Y16 = torch.empty(M, N, device="cuda", dtype=torch.float16)

    # 1. Marlin W8A16 GEMM (2048x4096x4096)
    ref_marlin = (X16[:128].float() @ (Wq8[:, :128].float() * S16[:128].float()[None, :])).half()
    if _should_run("tilelang", "marlin"):
        results.append(eval_tl_workload(
            "marlin", "Marlin W8A16 GEMM", "2048x4096x4096", 2.0 * M * N * K,
            [
                {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
            ],
            lambda tc: _make_marlin_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
            lambda art: (
                (lambda wp: (lambda: art.kernel(X16, wp, S16, Y16)))(art.repack_fns["Wq_t"](Wq8) if "Wq_t" in art.repack_fns else Wq8),
                lambda: Y16[:128, :128].zero_(),
                lambda: (Y16[:128, :128] - ref_marlin).abs().max().item(),
            ),
            static_weights=("Wq_t", "S_t"),
        ))
        _save()

    if _should_run("triton", "marlin"):
        results.append(eval_tr_workload(
            "marlin", "Marlin W8A16 GEMM", "2048x4096x4096", 2.0 * M * N * K,
            marlin_w8a16_kernel,
            [
                {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                {"BM": 128, "BN": 64, "BK": 128, "num_warps": 4},
            ],
            lambda tc: (
                (TensorDescriptor.from_tensor(X16, [tc["BM"], tc["BK"]]),
                 TensorDescriptor.from_tensor(Wq8, [tc["BK"], tc["BN"]]),
                 S16, TensorDescriptor.from_tensor(Y16, [tc["BM"], tc["BN"]]), K),
                {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                (M // tc["BM"], N // tc["BN"]),
                lambda: Y16[:128, :128].zero_(),
                lambda: (Y16[:128, :128] - ref_marlin).abs().max().item(),
            ),
            static_weights=("wq_desc",),
        ))
        _save()

    # 2. Llama-3 70B FFN W8A16 (512x14336x8192)
    M70, N70, K70 = 512, 14336, 8192
    if _should_run("tilelang", "llama3_70b_ffn") or _should_run("triton", "llama3_70b_ffn"):
        X70 = torch.randn(M70, K70, device="cuda", dtype=torch.float16) * 0.08
        Wq70 = (torch.randn(K70, N70, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        S70 = torch.rand(N70, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Y70 = torch.empty(M70, N70, device="cuda", dtype=torch.float16)
        ref70 = (X70[:128].float() @ (Wq70[:, :128].float() * S70[:128].float()[None, :])).half()
        if _should_run("tilelang", "llama3_70b_ffn"):
            results.append(eval_tl_workload(
                "llama3_70b_ffn", "Llama-3 70B FFN W8A16", "512x14336x8192", 2.0 * M70 * N70 * K70,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_marlin_pf(M70, N70, K70, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(X70, wp, S70, Y70)))(art.repack_fns["Wq_t"](Wq70) if "Wq_t" in art.repack_fns else Wq70),
                    lambda: Y70[:128, :128].zero_(),
                    lambda: (Y70[:128, :128] - ref70).abs().max().item(),
                ),
                static_weights=("Wq_t", "S_t"),
            ))
            _save()
        if _should_run("triton", "llama3_70b_ffn"):
            results.append(eval_tr_workload(
                "llama3_70b_ffn", "Llama-3 70B FFN W8A16", "512x14336x8192", 2.0 * M70 * N70 * K70,
                marlin_w8a16_kernel,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                    {"BM": 64, "BN": 128, "BK": 128, "num_warps": 4},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(X70, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wq70, [tc["BK"], tc["BN"]]),
                     S70, TensorDescriptor.from_tensor(Y70, [tc["BM"], tc["BN"]]), K70),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M70 // tc["BM"], N70 // tc["BN"]),
                    lambda: Y70[:128, :128].zero_(),
                    lambda: (Y70[:128, :128] - ref70).abs().max().item(),
                ),
                static_weights=("wq_desc",),
            ))
            _save()
        del X70, Wq70, S70, Y70, ref70
        torch.cuda.empty_cache()

    # 3. W8A16 SwiGLU Fused MLP (2048x4096x4096)
    if _should_run("tilelang", "w8a16_swiglu") or _should_run("triton", "w8a16_swiglu"):
        Wg8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Wu8 = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Sg16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Su16 = torch.rand(N, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        cg_r = X16[:128].float() @ (Wg8[:, :128].float() * Sg16[:128].float()[None, :])
        cu_r = X16[:128].float() @ (Wu8[:, :128].float() * Su16[:128].float()[None, :])
        ref_sw = (torch.nn.functional.silu(cg_r) * cu_r).half()
        if _should_run("tilelang", "w8a16_swiglu"):
            results.append(eval_tl_workload(
                "w8a16_swiglu", "W8A16 SwiGLU MLP", "2048x4096x4096", 4.0 * M * N * K,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_w8a16_swiglu_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wgp, wup: (lambda: art.kernel(X16, wgp, Sg16, wup, Su16, Y16)))(
                        art.repack_fns["Wgq_t"](Wg8) if "Wgq_t" in art.repack_fns else Wg8,
                        art.repack_fns["Wuq_t"](Wu8) if "Wuq_t" in art.repack_fns else Wu8,
                    ),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                ),
                static_weights=("Wgq_t", "Wuq_t", "Sg_t", "Su_t"),
                err_tol=0.12,
            ))
            _save()
        if _should_run("triton", "w8a16_swiglu"):
            Wg8_nk = Wg8.T.contiguous()
            Wu8_nk = Wu8.T.contiguous()
            results.append(eval_tr_workload(
                "w8a16_swiglu", "W8A16 SwiGLU MLP", "2048x4096x4096", 4.0 * M * N * K,
                w8a16_swiglu_kernel,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(X16, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wg8_nk, [tc["BN"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wu8_nk, [tc["BN"], tc["BK"]]),
                     Sg16, Su16, TensorDescriptor.from_tensor(Y16, [tc["BM"], tc["BN"]]), K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_sw).abs().max().item(),
                ),
                static_weights=("wg_desc", "wu_desc"),
                err_tol=0.12,
            ))
            _save()
        del Wg8, Wu8, Sg16, Su16, ref_sw

    # 4. Gated GEMM (2048x4096x4096) — TileLang native sweeps SS + RS!
    if _should_run("tilelang", "gated_gemm") or _should_run("triton", "gated_gemm"):
        G16 = torch.randn(K, M, device="cuda", dtype=torch.float16) * 0.2
        W16 = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2
        ref_gg = ((X16[:128].float() * G16[:, :128].float().T) @ W16[:, :128].float()).half()
        if _should_run("tilelang", "gated_gemm"):
            results.append(eval_tl_workload(
                "gated_gemm", "Gated GEMM", "2048x4096x4096", 2.0 * M * N * K,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_gated_gemm_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda gp: (lambda: art.kernel(X16, gp, W16, Y16)))(art.repack_fns["G_t"](G16) if "G_t" in art.repack_fns else G16),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                ),
                static_weights=("G_t",),
                make_rs_pf_fn=lambda tc: _make_gated_gemm_rs_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                err_tol=0.1,
            ))
            _save()
        if _should_run("triton", "gated_gemm"):
            W16_nk = W16.T.contiguous()
            results.append(eval_tr_workload(
                "gated_gemm", "Gated GEMM", "2048x4096x4096", 2.0 * M * N * K,
                gated_gemm_kernel,
                [
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(X16, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(G16, [tc["BK"], tc["BM"]]),
                     TensorDescriptor.from_tensor(W16_nk, [tc["BN"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Y16, [tc["BM"], tc["BN"]]), K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    lambda: Y16[:128, :128].zero_(),
                    lambda: (Y16[:128, :128] - ref_gg).abs().max().item(),
                ),
                static_weights=("g_desc", "w_desc"),
                err_tol=0.1,
            ))
            _save()
        del G16, W16, ref_gg

    # 5. FP8 VTrans GEMM (R=1) & 6. FP8 Dual-Out GEMM (R=1) (2048x4096x4096)
    if any(_should_run(b, w) for b in ("tilelang", "triton") for w in ("fp8_vtrans", "fp8_dual_out")):
        A8 = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        V8a = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        V8b = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        C1 = torch.empty(M, N, device="cuda", dtype=torch.float16)
        C2 = torch.empty(M, N, device="cuda", dtype=torch.float16)
        ref_v1 = (A8[:128].float() @ V8a[:, :128].float()).half()
        ref_v2 = (A8[:128].float() @ V8b[:, :128].float()).half()

        if _should_run("tilelang", "fp8_vtrans"):
            results.append(eval_tl_workload(
                "fp8_vtrans", "FP8 VTrans GEMM (R=1)", "2048x4096x4096", 2.0 * M * N * K,
                [
                    {"BM": 64, "BN": 128, "BK": 128, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                    {"BM": 128, "BN": 128, "BK": 128, "threads": 256},
                ],
                lambda tc: _make_fp8_vtrans_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(A8, V8a, C1),
                    lambda: C1[:128, :128].zero_(),
                    lambda: (C1[:128, :128] - ref_v1).abs().max().item(),
                ),
                static_weights=(),
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "fp8_vtrans"):
            results.append(eval_tr_workload(
                "fp8_vtrans", "FP8 VTrans GEMM (R=1)", "2048x4096x4096", 2.0 * M * N * K,
                fp8_vtrans_kernel,
                [
                    {"BM": 64, "BN": 128, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BN": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(A8, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(V8a, [tc["BK"], tc["BN"]]),
                     TensorDescriptor.from_tensor(C1, [tc["BM"], tc["BN"]]), K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    lambda: C1[:128, :128].zero_(),
                    lambda: (C1[:128, :128] - ref_v1).abs().max().item(),
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
                err_tol=0.1,
            ))
            _save()

        def _clear_dual() -> None:
            C1[:64, :64].zero_()
            C2[:64, :64].zero_()

        def _err_dual() -> float:
            return max(
                (C1[:64, :64] - ref_v1[:64, :64]).abs().max().item(),
                (C2[:64, :64] - ref_v2[:64, :64]).abs().max().item(),
            )

        if _should_run("tilelang", "fp8_dual_out"):
            results.append(eval_tl_workload(
                "fp8_dual_out", "FP8 Dual-Out GEMM (R=1)", "2048x4096x4096", 4.0 * M * N * K,
                [
                    {"BM": 64, "BN": 128, "BK": 128, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 128, "threads": 256},
                ],
                lambda tc: _make_fp8_dual_out_pf(M, N, K, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (lambda: art.kernel(A8, V8a, V8b, C1, C2), _clear_dual, _err_dual),
                static_weights=(),
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "fp8_dual_out"):
            results.append(eval_tr_workload(
                "fp8_dual_out", "FP8 Dual-Out GEMM (R=1)", "2048x4096x4096", 4.0 * M * N * K,
                fp8_dual_out_kernel,
                [
                    {"BM": 64, "BN": 128, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BN": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(A8, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(V8a, [tc["BK"], tc["BN"]]),
                     TensorDescriptor.from_tensor(V8b, [tc["BK"], tc["BN"]]),
                     TensorDescriptor.from_tensor(C1, [tc["BM"], tc["BN"]]),
                     TensorDescriptor.from_tensor(C2, [tc["BM"], tc["BN"]]), K),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (M // tc["BM"], N // tc["BN"]),
                    _clear_dual, _err_dual,
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128 and td["BN"] >= 128,
                err_tol=0.1,
            ))
            _save()

        del A8, V8a, V8b, C1, C2, ref_v1, ref_v2
        torch.cuda.empty_cache()

    del X16, Wq8, S16, Y16, ref_marlin
    torch.cuda.empty_cache()

    # =========================================================================
    # 7. FP8 FlashAttention V:(S,D) (R=1 dynamic, B=16, Q=4096, KV=4096, D=128)
    # =========================================================================
    Ba, Ha, Sa, Da = 16, 4096, 4096, 128
    sc_fa = 1.4426950408889634 / math.sqrt(Da)
    if _should_run("tilelang", "fp8_fa_v_sd") or _should_run("triton", "fp8_fa_v_sd"):
        Q8 = (torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        K8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        V8 = (torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        O8 = torch.empty(Ba, Ha, Da, device="cuda", dtype=torch.float16)
        ref_fa8 = (torch.softmax((Q8[0, :256].float() @ K8[0].float().T) / math.sqrt(Da), dim=-1) @ V8[0].float()).half()
        flops_fa = 4.0 * Ba * Ha * Sa * Da

        if _should_run("tilelang", "fp8_fa_v_sd"):
            results.append(eval_tl_workload(
                "fp8_fa_v_sd", "FP8 FA V:(S,D) (R=1)", "16x4096x4096x128", flops_fa,
                [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                    {"BM": 128, "BK": 128, "threads": 256},
                ],
                lambda tc: _make_fp8_fa_online_v_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Q8, K8, V8, O8),
                    lambda: O8[0, :256].zero_(),
                    lambda: (O8[0, :256] - ref_fa8).abs().max().item(),
                ),
                static_weights=(),
                make_rs_pf_fn=lambda tc: _make_fp8_fa_online_v_rs_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "fp8_fa_v_sd"):
            Q8f, K8f, V8f, O8f = Q8.view(Ba * Ha, Da), K8.view(Ba * Sa, Da), V8.view(Ba * Sa, Da), O8.view(Ba * Ha, Da)
            results.append(eval_tr_workload(
                "fp8_fa_v_sd", "FP8 FA V:(S,D) (R=1)", "16x4096x4096x128", flops_fa,
                _tr_fa8_v_sd_tma,
                [
                    {"BM": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Q8f, [tc["BM"], Da]),
                     TensorDescriptor.from_tensor(K8f, [tc["BK"], Da]),
                     TensorDescriptor.from_tensor(V8f, [tc["BK"], Da]),
                     TensorDescriptor.from_tensor(O8f, [tc["BM"], Da]), Ha, Sa),
                    {"BM": tc["BM"], "BK": tc["BK"], "D": Da, "SCALE": sc_fa},
                    (Ha // tc["BM"], Ba),
                    lambda: O8f[:256].zero_(),
                    lambda: (O8f[:256] - ref_fa8).abs().max().item(),
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        del Q8, K8, V8, O8, ref_fa8
        torch.cuda.empty_cache()

    # =========================================================================
    # 8. DeepSeek-V3 FP8 MLA (B=8, H=1024, S=4096, D=512, D_pe=64)
    # =========================================================================
    Bm, Hm, Sm, Dm, Dpe = 8, 1024, 4096, 512, 64
    sc_m = 1.4426950408889634 / math.sqrt(Dm + Dpe)
    if _should_run("tilelang", "deepseek_mla") or _should_run("triton", "deepseek_mla"):
        Qm = (torch.randn(Bm, Hm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        Qpm = (torch.randn(Bm, Hm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        Km = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        Kpm = (torch.randn(Bm, Sm, Dpe, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        Vm = (torch.randn(Bm, Sm, Dm, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        VTm = Vm.transpose(1, 2).contiguous()
        Om = torch.empty(Bm, Hm, Dm, device="cuda", dtype=torch.float16)
        ref_mla = (torch.softmax((Qm[0, :256].float() @ Km[0].float().T + Qpm[0, :256].float() @ Kpm[0].float().T) / math.sqrt(Dm + Dpe), dim=-1) @ Vm[0].float()).half()
        flops_mla = 2.0 * Bm * Hm * Sm * (2 * Dm + Dpe)

        if _should_run("tilelang", "deepseek_mla"):
            results.append(eval_tl_workload(
                "deepseek_mla", "DeepSeek-V3 FP8 MLA", "8x1024x4096 D512+64", flops_mla,
                [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_fp8_mla_pf(Bm, Hm, Sm, Dm, Dpe, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda vp: (lambda: art.kernel(Qm, Qpm, Km, Kpm, vp, Om)))(art.repack_fns["VT_t"](VTm) if "VT_t" in art.repack_fns else VTm),
                    lambda: Om[0, :256].zero_(),
                    lambda: (Om[0, :256] - ref_mla).abs().max().item(),
                ),
                static_weights=("VT_t",),
                make_rs_pf_fn=lambda tc: _make_fp8_mla_rs_pf(Bm, Hm, Sm, Dm, Dpe, tc["BM"], tc["BK"], tc["threads"]),
                max_stages=4,
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "deepseek_mla"):
            B_mp, H_mp, S_mp, D_mp, Dpe_mp = 16, 4096, 4096, 128, 64
            sc_mp = 1.4426950408889634 / math.sqrt(D_mp + Dpe_mp)
            Qmp = (torch.randn(B_mp * H_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
            Qpmp = (torch.randn(B_mp * H_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
            Kmp = (torch.randn(B_mp * S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
            Kpmp = (torch.randn(B_mp * S_mp, Dpe_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
            Vmp = (torch.randn(B_mp, S_mp, D_mp, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
            VTmp = Vmp.transpose(1, 2).contiguous().view(B_mp * D_mp, S_mp)
            Omp = torch.empty(B_mp * H_mp, D_mp, device="cuda", dtype=torch.float16)
            ref_mp = (torch.softmax((Qmp[:256].float() @ Kmp[:S_mp].float().T + Qpmp[:256].float() @ Kpmp[:S_mp].float().T) / math.sqrt(D_mp + Dpe_mp), dim=-1) @ Vmp[0].float()).half()
            flops_mp = 2.0 * B_mp * H_mp * S_mp * (2 * D_mp + Dpe_mp)
            results.append(eval_tr_workload(
                "deepseek_mla", "DeepSeek-V3 FP8 MLA", "16x4096x4096 D128+64", flops_mp,
                _tr_mla8_tma,
                [
                    {"BM": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Qmp, [tc["BM"], D_mp]),
                     TensorDescriptor.from_tensor(Qpmp, [tc["BM"], Dpe_mp]),
                     TensorDescriptor.from_tensor(Kmp, [tc["BK"], D_mp]),
                     TensorDescriptor.from_tensor(Kpmp, [tc["BK"], Dpe_mp]),
                     TensorDescriptor.from_tensor(VTmp, [D_mp, tc["BK"]]),
                     TensorDescriptor.from_tensor(Omp, [tc["BM"], D_mp]), H_mp, S_mp),
                    {"BM": tc["BM"], "BK": tc["BK"], "D": D_mp, "DPE": Dpe_mp, "SCALE": sc_mp},
                    (H_mp // tc["BM"], B_mp),
                    lambda: Omp[:256].zero_(),
                    lambda: (Omp[:256] - ref_mp).abs().max().item(),
                ),
                static_weights=("VT_desc",),
                safe_ws_fn=lambda td: td["BM"] >= 128,
                max_stages=4,
                err_tol=0.1,
            ))
            _save()
            del Qmp, Qpmp, Kmp, Kpmp, Vmp, VTmp, Omp, ref_mp
            torch.cuda.empty_cache()

        del Qm, Qpm, Km, Kpm, Vm, VTm, Om, ref_mla
        torch.cuda.empty_cache()

    # =========================================================================
    # 9. Two-GEMM Chained (R=1 dynamic — Dual-RS Spill vs Pipeline Nash)
    # =========================================================================
    if _should_run("tilelang", "two_gemm"):
        B2, S2, M2, N2, K2 = 512, 16, 128, 128, 64
        A2 = torch.randn(B2, S2, M2, K2, device="cuda", dtype=torch.float16) * 0.1
        B2_t = torch.randn(B2, S2, K2, N2, device="cuda", dtype=torch.float16) * 0.1
        D2 = torch.randn(B2, S2, M2, N2, device="cuda", dtype=torch.float16) * 0.1
        Y2 = torch.empty((B2, N2, N2), device="cuda", dtype=torch.float16)
        ref2 = torch.zeros((1, N2, N2), device="cuda", dtype=torch.float32)
        for step in range(S2):
            s_ref = torch.relu(A2[0, step].float() @ B2_t[0, step].float()).to(torch.float16).float()
            ref2[0] += s_ref.t() @ D2[0, step].float()
        ref2 = ref2.to(torch.float16)
        flops_2tl = float(B2 * S2 * (2 * M2 * N2 * K2 + 2 * N2 * N2 * M2))
        results.append(eval_tl_workload(
            "two_gemm", "Two-GEMM Chained (R=1)", "512x16x128x128x64", flops_2tl,
            [{"threads": 128}, {"threads": 256}],
            lambda tc: _make_two_gemm_pf(B2, S2, M2, N2, K2, tc["threads"]),
            lambda art: (
                lambda: art.kernel(A2, B2_t, D2, Y2),
                lambda: Y2[:1].zero_(),
                lambda: (Y2[:1] - ref2).abs().max().item(),
            ),
            static_weights=(),
            max_stages=3,
            err_tol=0.05,
            budget=20,
        ))
        _save()
        del A2, B2_t, D2, Y2, ref2
        torch.cuda.empty_cache()

    if _should_run("triton", "two_gemm"):
        B2t, S2t, BM2t, BN2t, BK2t = 256, 32, 64, 128, 64
        A2t = torch.randn((S2t * BM2t, BK2t), dtype=torch.float16, device="cuda") * 0.1
        B2tt = torch.randn((S2t * BK2t, BN2t), dtype=torch.float16, device="cuda") * 0.1
        D2t = torch.randn((S2t * BM2t, BN2t), dtype=torch.float16, device="cuda") * 0.1
        Y2t = torch.empty((B2t * BN2t, BN2t), dtype=torch.float16, device="cuda")
        ref2t = sum(
            torch.relu(A2t[t * BM2t:(t + 1) * BM2t].float() @ B2tt[t * BK2t:(t + 1) * BK2t].float()).T @ D2t[t * BM2t:(t + 1) * BM2t].float()
            for t in range(S2t)
        ).half()
        flops_2tr = float(B2t * S2t * (2 * BM2t * BN2t * BK2t + 2 * BN2t * BN2t * BM2t))
        args_2tr = (
            TensorDescriptor.from_tensor(A2t, [BM2t, BK2t]),
            TensorDescriptor.from_tensor(B2tt, [BK2t, BN2t]),
            TensorDescriptor.from_tensor(D2t, [BM2t, BN2t]),
            TensorDescriptor.from_tensor(Y2t, [BN2t, BN2t]),
            S2t,
        )
        results.append(eval_tr_workload(
            "two_gemm", "Two-GEMM Chained (R=1)", "256x32x64x128x64", flops_2tr,
            two_gemm_chained_kernel,
            [{"num_warps": 4}, {"num_warps": 8}],
            lambda _tc: (
                args_2tr,
                {"BM": BM2t, "BN": BN2t, "BK": BK2t},
                (B2t,),
                lambda: Y2t[:BN2t].zero_(),
                lambda: (Y2t[:BN2t] - ref2t).abs().max().item(),
            ),
            static_weights=(),
            max_stages=3,
            err_tol=0.05,
            budget=20,
        ))
        _save()
        del A2t, B2tt, D2t, Y2t, ref2t
        torch.cuda.empty_cache()

    # =========================================================================
    # 10. FP16 FlashAttention-3 (Triton, B=16, Q=4096, KV=4096, D=128)
    # =========================================================================
    if _should_run("triton", "fp16_fa3"):
        Q16 = torch.randn(Ba * Ha, Da, device="cuda", dtype=torch.float16) * 0.35
        K16 = torch.randn(Ba * Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        V16 = torch.randn(Ba * Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        O16 = torch.empty(Ba * Ha, Da, device="cuda", dtype=torch.float16)
        ref_fa16 = (torch.softmax((Q16[:256].float() @ K16[:Sa].float().T) / math.sqrt(Da), dim=-1) @ V16[:Sa].float()).half()
        results.append(eval_tr_workload(
            "fp16_fa3", "FP16 FlashAttention-3", "16x4096x4096x128", 4.0 * Ba * Ha * Sa * Da,
            _tr_fa16_tma,
            [
                {"BM": 64, "BK": 64, "num_warps": 4},
                {"BM": 128, "BK": 64, "num_warps": 8},
            ],
            lambda tc: (
                (TensorDescriptor.from_tensor(Q16, [tc["BM"], Da]),
                 TensorDescriptor.from_tensor(K16, [tc["BK"], Da]),
                 TensorDescriptor.from_tensor(V16, [tc["BK"], Da]),
                 TensorDescriptor.from_tensor(O16, [tc["BM"], Da]), Ha, Sa),
                {"BM": tc["BM"], "BK": tc["BK"], "D": Da, "SCALE": sc_fa},
                (Ha // tc["BM"], Ba),
                lambda: O16[:256].zero_(),
                lambda: (O16[:256] - ref_fa16).abs().max().item(),
            ),
            static_weights=(),
            safe_ws_fn=lambda td: td["BM"] >= 128,
            max_stages=3,
            err_tol=0.05,
        ))
        _save()
        del Q16, K16, V16, O16, ref_fa16
        torch.cuda.empty_cache()

    # =========================================================================
    # 11. FP16 Causal FlashAttention-3 (TileLang + Triton, 16x4096x4096x128)
    # =========================================================================
    if _should_run("tilelang", "fp16_fa3_causal") or _should_run("triton", "fp16_fa3_causal"):
        Qc = torch.randn(Ba, Ha, Da, device="cuda", dtype=torch.float16) * 0.35
        Kc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        Vc = torch.randn(Ba, Sa, Da, device="cuda", dtype=torch.float16) * 0.35
        Oc = torch.empty(Ba, Ha, Da, device="cuda", dtype=torch.float16)
        q_idx = torch.arange(256, device="cuda")[:, None]
        k_idx = torch.arange(Sa, device="cuda")[None, :]
        scores_c = (Qc[0, :256].float() @ Kc[0].float().T) / math.sqrt(Da)
        scores_c = scores_c.masked_fill(q_idx < k_idx, float("-inf"))
        ref_fac = (torch.softmax(scores_c, dim=-1) @ Vc[0].float()).half()
        flops_fac = 2.0 * Ba * Ha * Sa * Da

        if _should_run("tilelang", "fp16_fa3_causal"):
            results.append(eval_tl_workload(
                "fp16_fa3_causal", "FP16 Causal FA3", "16x4096x4096x128", flops_fac,
                [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_fp16_fa_causal_pf(Ba, Ha, Sa, Da, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qc, Kc, Vc, Oc),
                    lambda: Oc[0, :256].zero_(),
                    lambda: (Oc[0, :256] - ref_fac).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3,
                err_tol=0.05,
            ))
            _save()

        if _should_run("triton", "fp16_fa3_causal"):
            Qcf, Kcf, Vcf, Ocf = Qc.view(Ba * Ha, Da), Kc.view(Ba * Sa, Da), Vc.view(Ba * Sa, Da), Oc.view(Ba * Ha, Da)
            results.append(eval_tr_workload(
                "fp16_fa3_causal", "FP16 Causal FA3", "16x4096x4096x128", flops_fac,
                _tr_fa16_causal_tma,
                [
                    {"BM": 64, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Qcf, [tc["BM"], Da]),
                     TensorDescriptor.from_tensor(Kcf, [tc["BK"], Da]),
                     TensorDescriptor.from_tensor(Vcf, [tc["BK"], Da]),
                     TensorDescriptor.from_tensor(Ocf, [tc["BM"], Da]), Ha, Sa),
                    {"BM": tc["BM"], "BK": tc["BK"], "D": Da, "SCALE": sc_fa},
                    (Ha // tc["BM"], Ba),
                    lambda: Ocf[:256].zero_(),
                    lambda: (Ocf[:256] - ref_fac).abs().max().item(),
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
                max_stages=3,
                err_tol=0.05,
            ))
            _save()

        del Qc, Kc, Vc, Oc, ref_fac, scores_c
        torch.cuda.empty_cache()

    # =========================================================================
    # 12. Marlin W4A16 Group-Wise g=128 (TileLang + Triton, 256x4096x4096)
    # =========================================================================
    if _should_run("tilelang", "marlin_w4_g128") or _should_run("triton", "marlin_w4_g128"):
        from laypipe.runtime.repack import _pack_subbyte_last_dim

        Mw, Nw, Kw, Gw = 256, 4096, 4096, 128
        Xw = torch.randn(Mw, Kw, device="cuda", dtype=torch.float16) * 0.1
        Wqu = torch.randint(0, 16, (Kw, Nw), device="cuda", dtype=torch.uint8)
        Wqp = _pack_subbyte_last_dim(Wqu, 4)
        Sgw = torch.rand(Kw // Gw, Nw, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Yw = torch.empty(Mw, Nw, device="cuda", dtype=torch.float16)
        ref_w4 = (Xw[:128].float() @ ((Wqu[:, :128].float() - 8.0) * Sgw[:, :128].float().repeat_interleave(Gw, dim=0))).half()
        flops_w4 = 2.0 * Mw * Nw * Kw

        if _should_run("tilelang", "marlin_w4_g128"):
            results.append(eval_tl_workload(
                "marlin_w4_g128", "Marlin W4A16 g=128", "256x4096x4096", flops_w4,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 128},
                ],
                lambda tc: _make_marlin_w4_g128_pf(Mw, Nw, Kw, Gw, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wp: (lambda: art.kernel(Xw, wp, Sgw, Yw)))(art.repack_fns["Wq_t"](Wqp) if "Wq_t" in art.repack_fns else Wqp),
                    lambda: Yw[:128, :128].zero_(),
                    lambda: (Yw[:128, :128] - ref_w4).abs().max().item(),
                ),
                static_weights=("Wq_t",),
                err_tol=0.15,
            ))
            _save()

        if _should_run("triton", "marlin_w4_g128"):
            results.append(eval_tr_workload(
                "marlin_w4_g128", "Marlin W4A16 g=128", "256x4096x4096", flops_w4,
                _tr_w4_g128_tma,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Xw, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wqp, [tc["BK"], tc["BN"] // 2]),
                     Sgw, TensorDescriptor.from_tensor(Yw, [tc["BM"], tc["BN"]]), Kw, Nw),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": Gw},
                    (Mw // tc["BM"], Nw // tc["BN"]),
                    lambda: Yw[:128, :128].zero_(),
                    lambda: (Yw[:128, :128] - ref_w4).abs().max().item(),
                ),
                static_weights=("Wq_desc",),
                err_tol=0.15,
            ))
            _save()

        del Xw, Wqu, Wqp, Sgw, Yw, ref_w4
        torch.cuda.empty_cache()

    # =========================================================================
    # 13. W4A16 g=128 SwiGLU Fused MLP (512x4096x4096, TileLang + Triton)
    # =========================================================================
    if _should_run("tilelang", "w4a16_swiglu") or _should_run("triton", "w4a16_swiglu"):
        from laypipe.runtime.repack import _pack_subbyte_last_dim

        M4s, N4s, K4s, G4s = 512, 4096, 4096, 128
        X4s = torch.randn(M4s, K4s, device="cuda", dtype=torch.float16) * 0.015
        Wgu4 = torch.randint(0, 16, (K4s, N4s), device="cuda", dtype=torch.uint8)
        Wuu4 = torch.randint(0, 16, (K4s, N4s), device="cuda", dtype=torch.uint8)
        Wgp4 = _pack_subbyte_last_dim(Wgu4, 4)
        Wup4 = _pack_subbyte_last_dim(Wuu4, 4)
        Sg4 = torch.rand(K4s // G4s, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Su4 = torch.rand(K4s // G4s, N4s, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Y4s = torch.empty(M4s, N4s, device="cuda", dtype=torch.float16)
        cg4_r = X4s[:128].float() @ ((Wgu4[:, :128].float() - 8.0) * Sg4[:, :128].float().repeat_interleave(G4s, dim=0))
        cu4_r = X4s[:128].float() @ ((Wuu4[:, :128].float() - 8.0) * Su4[:, :128].float().repeat_interleave(G4s, dim=0))
        ref_w4sw = (torch.nn.functional.silu(cg4_r) * cu4_r).half()
        flops_w4sw = 4.0 * M4s * N4s * K4s

        if _should_run("tilelang", "w4a16_swiglu"):
            results.append(eval_tl_workload(
                "w4a16_swiglu", "W4A16 g=128 SwiGLU MLP", "512x4096x4096", flops_w4sw,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_w4a16_swiglu_pf(M4s, N4s, K4s, G4s, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wgp, wup: (lambda: art.kernel(X4s, wgp, Sg4, wup, Su4, Y4s)))(
                        art.repack_fns["Wgq_t"](Wgp4) if "Wgq_t" in art.repack_fns else Wgp4,
                        art.repack_fns["Wuq_t"](Wup4) if "Wuq_t" in art.repack_fns else Wup4,
                    ),
                    lambda: Y4s[:128, :128].zero_(),
                    lambda: (Y4s[:128, :128] - ref_w4sw).abs().max().item(),
                ),
                static_weights=("Wgq_t", "Wuq_t"),
                err_tol=0.2,
            ))
            _save()

        if _should_run("triton", "w4a16_swiglu"):
            results.append(eval_tr_workload(
                "w4a16_swiglu", "W4A16 g=128 SwiGLU MLP", "512x4096x4096", flops_w4sw,
                _tr_w4a16_swiglu_tma,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(X4s, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wgp4, [tc["BK"], tc["BN"] // 2]),
                     TensorDescriptor.from_tensor(Wup4, [tc["BK"], tc["BN"] // 2]),
                     Sg4, Su4, TensorDescriptor.from_tensor(Y4s, [tc["BM"], tc["BN"]]), K4s, N4s),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"], "G": G4s},
                    (M4s // tc["BM"], N4s // tc["BN"]),
                    lambda: Y4s[:128, :128].zero_(),
                    lambda: (Y4s[:128, :128] - ref_w4sw).abs().max().item(),
                ),
                static_weights=("Wgq_desc", "Wuq_desc"),
                err_tol=0.2,
            ))
            _save()

        del X4s, Wgu4, Wuu4, Wgp4, Wup4, Sg4, Su4, Y4s, ref_w4sw, cg4_r, cu4_r
        torch.cuda.empty_cache()

    # =========================================================================
    # 14. W8A16 Fused QKV Projection (512x4096x4096, TileLang + Triton)
    # =========================================================================
    if _should_run("tilelang", "w8a16_qkv") or _should_run("triton", "w8a16_qkv"):
        Mq, Nq, Kq = 512, 4096, 4096
        Xq = torch.randn(Mq, Kq, device="cuda", dtype=torch.float16) * 0.08
        Wq8q = (torch.randn(Kq, Nq, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Wk8q = (torch.randn(Kq, Nq, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Wv8q = (torch.randn(Kq, Nq, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Sqq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Skq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Svq = torch.rand(Nq, device="cuda", dtype=torch.float16) * 0.5 + 0.5
        Yq = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Yk = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        Yv = torch.empty(Mq, Nq, device="cuda", dtype=torch.float16)
        ref_qq = (Xq[:128].float() @ (Wq8q[:, :128].float() * Sqq[:128].float()[None, :])).half()
        ref_kq = (Xq[:128].float() @ (Wk8q[:, :128].float() * Skq[:128].float()[None, :])).half()
        ref_vq = (Xq[:128].float() @ (Wv8q[:, :128].float() * Svq[:128].float()[None, :])).half()
        flops_qkv = 6.0 * Mq * Nq * Kq

        def _clear_qkv() -> None:
            Yq[:128, :128].zero_()
            Yk[:128, :128].zero_()
            Yv[:128, :128].zero_()

        def _err_qkv() -> float:
            return max(
                (Yq[:128, :128] - ref_qq).abs().max().item(),
                (Yk[:128, :128] - ref_kq).abs().max().item(),
                (Yv[:128, :128] - ref_vq).abs().max().item(),
            )

        if _should_run("tilelang", "w8a16_qkv"):
            results.append(eval_tl_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", "512x4096x4096", flops_qkv,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BN": 128, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 64, "BK": 64, "threads": 128},
                    {"BM": 128, "BN": 128, "BK": 64, "threads": 256},
                ],
                lambda tc: _make_w8a16_qkv_pf(Mq, Nq, Kq, tc["BM"], tc["BN"], tc["BK"], tc["threads"]),
                lambda art: (
                    (lambda wqp, wkp, wvp: (lambda: art.kernel(Xq, wqp, Sqq, wkp, Skq, wvp, Svq, Yq, Yk, Yv)))(
                        art.repack_fns["Wq_t"](Wq8q) if "Wq_t" in art.repack_fns else Wq8q,
                        art.repack_fns["Wk_t"](Wk8q) if "Wk_t" in art.repack_fns else Wk8q,
                        art.repack_fns["Wv_t"](Wv8q) if "Wv_t" in art.repack_fns else Wv8q,
                    ),
                    _clear_qkv,
                    _err_qkv,
                ),
                static_weights=("Wq_t", "Wk_t", "Wv_t", "Sq_t", "Sk_t", "Sv_t"),
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "w8a16_qkv"):
            Wq8_nk, Wk8_nk, Wv8_nk = Wq8q.T.contiguous(), Wk8q.T.contiguous(), Wv8q.T.contiguous()
            results.append(eval_tr_workload(
                "w8a16_qkv", "W8A16 Fused QKV Proj", "512x4096x4096", flops_qkv,
                _tr_w8a16_qkv_tma,
                [
                    {"BM": 64, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BN": 128, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4},
                    {"BM": 128, "BN": 128, "BK": 64, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Xq, [tc["BM"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wq8_nk, [tc["BN"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wk8_nk, [tc["BN"], tc["BK"]]),
                     TensorDescriptor.from_tensor(Wv8_nk, [tc["BN"], tc["BK"]]),
                     Sqq, Skq, Svq,
                     TensorDescriptor.from_tensor(Yq, [tc["BM"], tc["BN"]]),
                     TensorDescriptor.from_tensor(Yk, [tc["BM"], tc["BN"]]),
                     TensorDescriptor.from_tensor(Yv, [tc["BM"], tc["BN"]]), Kq),
                    {"BM": tc["BM"], "BN": tc["BN"], "BK": tc["BK"]},
                    (Mq // tc["BM"], Nq // tc["BN"]),
                    _clear_qkv,
                    _err_qkv,
                ),
                static_weights=("Wq_desc", "Wk_desc", "Wv_desc"),
                err_tol=0.1,
            ))
            _save()
            del Wq8_nk, Wk8_nk, Wv8_nk

        del Xq, Wq8q, Wk8q, Wv8q, Sqq, Skq, Svq, Yq, Yk, Yv, ref_qq, ref_kq, ref_vq
        torch.cuda.empty_cache()

    # =========================================================================
    # 15. FP8 Chained Two-GEMM: act(A @ BT^T)^T @ D (512x16x64x128x64, R=1)
    # =========================================================================
    if _should_run("tilelang", "fp8_two_gemm") or _should_run("triton", "fp8_two_gemm"):
        B2f, S2f, M2f, N2f, K2f = 512, 16, 64, 128, 64
        A2f = (torch.randn(B2f, S2f, M2f, K2f, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        BT2f = (torch.randn(B2f, S2f, N2f, K2f, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        D2f = (torch.randn(B2f, S2f, M2f, N2f, device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
        Y2f = torch.empty(B2f, N2f, N2f, device="cuda", dtype=torch.float16)
        ref2f = sum(
            torch.relu(A2f[0, t].float() @ BT2f[0, t].float().T).to(torch.float8_e4m3fn).float().T @ D2f[0, t].float()
            for t in range(S2f)
        ).half()
        flops_2f = float(B2f * S2f * (2 * M2f * N2f * K2f + 2 * N2f * N2f * M2f))

        if _should_run("tilelang", "fp8_two_gemm"):
            results.append(eval_tl_workload(
                "fp8_two_gemm", "FP8 Chained Two-GEMM", "512x16x64x128x64", flops_2f,
                [{"threads": 128}, {"threads": 256}],
                lambda tc: _make_fp8_two_gemm_pf(B2f, S2f, M2f, N2f, K2f, tc["threads"]),
                lambda art: (
                    lambda: art.kernel(A2f, BT2f, D2f, Y2f),
                    lambda: Y2f[0].zero_(),
                    lambda: (Y2f[0] - ref2f).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3,
                err_tol=0.1,
                budget=20,
            ))
            _save()

        if _should_run("triton", "fp8_two_gemm"):
            A2f_v = A2f.view(B2f * S2f * M2f, K2f)
            BT2f_v = BT2f.view(B2f * S2f * N2f, K2f)
            D2f_v = D2f.view(B2f * S2f * M2f, N2f)
            Y2f_v = Y2f.view(B2f * N2f, N2f)
            args_2f = (
                TensorDescriptor.from_tensor(A2f_v, [M2f, K2f]),
                TensorDescriptor.from_tensor(BT2f_v, [N2f, K2f]),
                TensorDescriptor.from_tensor(D2f_v, [M2f, N2f]),
                TensorDescriptor.from_tensor(Y2f_v, [N2f, N2f]),
                S2f,
            )
            results.append(eval_tr_workload(
                "fp8_two_gemm", "FP8 Chained Two-GEMM", "512x16x64x128x64", flops_2f,
                _tr_fp8_two_gemm_tma,
                [{"num_warps": 4}, {"num_warps": 8}],
                lambda _tc: (
                    args_2f,
                    {"BM": M2f, "BN": N2f, "BK": K2f},
                    (B2f,),
                    lambda: Y2f[0].zero_(),
                    lambda: (Y2f[0] - ref2f).abs().max().item(),
                ),
                static_weights=(),
                max_stages=3,
                err_tol=0.1,
                budget=20,
            ))
            _save()

        del A2f, BT2f, D2f, Y2f, ref2f
        torch.cuda.empty_cache()

    # =========================================================================
    # 16. FP8 Causal 8:1 GQA FlashAttention V:(S,D) (32x4096x4096x128, R=1)
    # =========================================================================
    if _should_run("tilelang", "fp8_gqa_causal") or _should_run("triton", "fp8_gqa_causal"):
        HQg, HKVg, Sg, Dg = 32, 4, 4096, 128
        GQA_r = HQg // HKVg
        sc_gqa = 1.4426950408889634 / math.sqrt(Dg)
        Qg = (torch.randn(HQg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Kg = (torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Vg = (torch.randn(HKVg, Sg, Dg, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Og = torch.empty(HQg, Sg, Dg, device="cuda", dtype=torch.float16)
        q_ig = torch.arange(256, device="cuda")[:, None]
        k_ig = torch.arange(Sg, device="cuda")[None, :]
        sc_rg = ((Qg[9, :256].float() @ Kg[1].float().T) / math.sqrt(Dg)).masked_fill(q_ig < k_ig, float("-inf"))
        ref_gqa = (torch.softmax(sc_rg, dim=-1) @ Vg[1].float()).half()
        flops_gqa = 2.0 * HQg * Sg * Sg * Dg

        if _should_run("tilelang", "fp8_gqa_causal"):
            results.append(eval_tl_workload(
                "fp8_gqa_causal", "FP8 Causal GQA V:(S,D)", "32x4096x4096x128", flops_gqa,
                [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                    {"BM": 128, "BK": 128, "threads": 256},
                ],
                lambda tc: _make_fp8_gqa_causal_pf(HQg, HKVg, Sg, Dg, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qg, Kg, Vg, Og),
                    lambda: Og[9, :256].zero_(),
                    lambda: (Og[9, :256] - ref_gqa).abs().max().item(),
                ),
                static_weights=(),
                make_rs_pf_fn=lambda tc: _make_fp8_gqa_causal_rs_pf(HQg, HKVg, Sg, Dg, tc["BM"], tc["BK"], tc["threads"]),
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "fp8_gqa_causal"):
            Qgf, Kgf, Vgf, Ogf = Qg.view(HQg * Sg, Dg), Kg.view(HKVg * Sg, Dg), Vg.view(HKVg * Sg, Dg), Og.view(HQg * Sg, Dg)
            results.append(eval_tr_workload(
                "fp8_gqa_causal", "FP8 Causal GQA V:(S,D)", "32x4096x4096x128", flops_gqa,
                _tr_fp8_gqa_causal_tma,
                [
                    {"BM": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Qgf, [tc["BM"], Dg]),
                     TensorDescriptor.from_tensor(Kgf, [tc["BK"], Dg]),
                     TensorDescriptor.from_tensor(Vgf, [tc["BK"], Dg]),
                     TensorDescriptor.from_tensor(Ogf, [tc["BM"], Dg]), Sg),
                    {"GQA": GQA_r, "BM": tc["BM"], "BK": tc["BK"], "D": Dg, "SCALE": sc_gqa},
                    (Sg // tc["BM"], HQg),
                    lambda: Og[9, :256].zero_(),
                    lambda: (Og[9, :256] - ref_gqa).abs().max().item(),
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        del Qg, Kg, Vg, Og, ref_gqa, sc_rg
        torch.cuda.empty_cache()

    # =========================================================================
    # 17. DeepSeek-V3 FP8 Shared-KV MLA C:(B,S,D) (16x4096x4096 D128+64, R=1)
    # =========================================================================
    if _should_run("tilelang", "deepseek_mla_shared") or _should_run("triton", "deepseek_mla_shared"):
        Bms, Hms, Sms, Dms, Dpems = 16, 4096, 4096, 128, 64
        sc_ms = 1.4426950408889634 / math.sqrt(Dms + Dpems)
        Qms = (torch.randn(Bms, Hms, Dms, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Qpms = (torch.randn(Bms, Hms, Dpems, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Cms = (torch.randn(Bms, Sms, Dms, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Kpms = (torch.randn(Bms, Sms, Dpems, device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Oms = torch.empty(Bms, Hms, Dms, device="cuda", dtype=torch.float16)
        ref_ms = (
            torch.softmax(
                (Qms[0, :256].float() @ Cms[0].float().T + Qpms[0, :256].float() @ Kpms[0].float().T)
                / math.sqrt(Dms + Dpems),
                dim=-1,
            )
            @ Cms[0].float()
        ).half()
        flops_ms = 2.0 * Bms * Hms * Sms * (2 * Dms + Dpems)

        if _should_run("tilelang", "deepseek_mla_shared"):
            results.append(eval_tl_workload(
                "deepseek_mla_shared", "DeepSeek Shared-KV MLA", "16x4096x4096 D128+64", flops_ms,
                [
                    {"BM": 64, "BK": 64, "threads": 128},
                    {"BM": 64, "BK": 128, "threads": 128},
                    {"BM": 128, "BK": 64, "threads": 256},
                    {"BM": 128, "BK": 128, "threads": 256},
                ],
                lambda tc: _make_deepseek_mla_shared_pf(Bms, Hms, Sms, Dms, Dpems, tc["BM"], tc["BK"], tc["threads"]),
                lambda art: (
                    lambda: art.kernel(Qms, Qpms, Cms, Kpms, Oms),
                    lambda: Oms[0, :256].zero_(),
                    lambda: (Oms[0, :256] - ref_ms).abs().max().item(),
                ),
                static_weights=(),
                make_rs_pf_fn=lambda tc: _make_deepseek_mla_shared_rs_pf(Bms, Hms, Sms, Dms, Dpems, tc["BM"], tc["BK"], tc["threads"]),
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        if _should_run("triton", "deepseek_mla_shared"):
            Qmsf = Qms.view(Bms * Hms, Dms)
            Qpmsf = Qpms.view(Bms * Hms, Dpems)
            Cmsf = Cms.view(Bms * Sms, Dms)
            Kpmsf = Kpms.view(Bms * Sms, Dpems)
            Omsf = Oms.view(Bms * Hms, Dms)
            results.append(eval_tr_workload(
                "deepseek_mla_shared", "DeepSeek Shared-KV MLA", "16x4096x4096 D128+64", flops_ms,
                _tr_mla_shared_tma,
                [
                    {"BM": 64, "BK": 64, "num_warps": 4},
                    {"BM": 64, "BK": 128, "num_warps": 4},
                    {"BM": 128, "BK": 64, "num_warps": 8},
                    {"BM": 128, "BK": 128, "num_warps": 8},
                ],
                lambda tc: (
                    (TensorDescriptor.from_tensor(Qmsf, [tc["BM"], Dms]),
                     TensorDescriptor.from_tensor(Qpmsf, [tc["BM"], Dpems]),
                     TensorDescriptor.from_tensor(Cmsf, [tc["BK"], Dms]),
                     TensorDescriptor.from_tensor(Kpmsf, [tc["BK"], Dpems]),
                     TensorDescriptor.from_tensor(Omsf, [tc["BM"], Dms]), Hms, Sms),
                    {"BM": tc["BM"], "BK": tc["BK"], "D": Dms, "DPE": Dpems, "SCALE": sc_ms},
                    (Hms // tc["BM"], Bms),
                    lambda: Oms[0, :256].zero_(),
                    lambda: (Oms[0, :256] - ref_ms).abs().max().item(),
                ),
                static_weights=(),
                safe_ws_fn=lambda td: td["BM"] >= 128,
                max_stages=3,
                err_tol=0.1,
            ))
            _save()

        del Qms, Qpms, Cms, Kpms, Oms, ref_ms
        torch.cuda.empty_cache()

    # Final Summary Print
    print("\n" + "#" * 150, flush=True)
    print(f"{'Backend':<8} | {'Workload':<24} | {'Shape':<20} | {'Native ms':>9} | {'Pipe1st':>9} | {'Lay+NP ms':>9} | {'Joint ms':>9} | {'vsNat':>6} | {'vsPF':>6} | {'vsLayNP':>7}", flush=True)
    print("-" * 150, flush=True)
    for b_filter in ("TileLang", "Triton", None):
        sub = [r for r in results if (b_filter is None or r["backend"] == b_filter)]
        if not sub:
            continue
        if b_filter is not None:
            for r in sub:
                pf_v = r.get("pipefirst_ms", r["native_ms"])
                sp_pf = r.get("speedup_vs_pipefirst", r["speedup_vs_native"])
                print(
                    f"{r['backend']:<8} | {r['name']:<24} | {r['shape']:<20} | "
                    f"{r['native_ms']:9.4f} | {pf_v:9.4f} | {r['layonly_natpipe_ms']:9.4f} | {r['joint_ms']:9.4f} | "
                    f"{r['speedup_vs_native']:5.2f}x | {sp_pf:5.2f}x | {r['speedup_vs_layonly_natpipe']:6.2f}x",
                    flush=True,
                )
        gm_nat = math.exp(sum(math.log(r["speedup_vs_native"]) for r in sub) / len(sub))
        gm_pf = math.exp(sum(math.log(r.get("speedup_vs_pipefirst", r["speedup_vs_native"])) for r in sub) / len(sub))
        gm_lo = math.exp(sum(math.log(r["speedup_vs_layonly_natpipe"]) for r in sub) / len(sub))
        lbl = f"GEOMEAN ({b_filter or 'ALL'}, n={len(sub)})"
        print(f"{lbl:<58} | {'':>9} | {'':>9} | {'':>9} | {'':>9} | {gm_nat:5.2f}x | {gm_pf:5.2f}x | {gm_lo:6.2f}x", flush=True)
        print("-" * 150, flush=True)
    print(f"Saved unified H100 evaluation JSON -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
