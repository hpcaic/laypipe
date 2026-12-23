"""Publication-Quality Figure Generator for H100 Dual-Backend LayPipe Evaluation (`plot_paper_results.py`).

Reads `results/H100/h100_tilelang_eval.json` and `results/H100/h100_triton_eval.json` and emits 6 crisp 300-DPI figures:
  1. fig1_e2e_dual_backend.png    — End-to-End Speedup (TileLang + Triton, 10 workloads each + GeoMean)
  2. fig2_ablation_necessity.png  — Joint Layout x Pipeline Ablation (6-way TileLang + 4-way Triton)
  3. fig3_hardware_breakdown.png  — Microarchitectural PTX Counter & SMEM/Occupancy/TFLOPS Root-Cause Analysis
  4. fig4_tuner_funnel_and_time.png — 4-Stage Search-Space Funnel + Real Wall-Clock Tuning Speedup
  5. fig5_tuner_convergence.png   — Convergence Curves (% of Exhaustive Oracle vs Measurement Budget B=1..16)
  6. fig6_reuse_r_amortization.png — Reuse-R Piecewise Lower-Envelope Amortization J(R) = t_call + t_prep/R
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean academic matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SHORT_LABELS = {
    "marlin": "Marlin\nW8A16",
    "llama3_ffn": "Llama3-70B\nFFN",
    "w8a16_swiglu": "W8A16\nSwiGLU",
    "gated_gemm": "Gated\nGEMM",
    "fp8_vtrans": "FP8\nVTrans",
    "fp8_dual_out": "FP8\nDual-Out",
    "two_gemm": "Two-GEMM\nChained",
    "fp8_fa_vt": "FP8 FA\nVT:(D,S)",
    "fp8_fa_online_v": "FP8 FA\nV:(S,D)",
    "fp8_fa_v_sd": "FP8 FA\nV:(S,D)",
    "deepseek_mla": "DeepSeek\nFP8 MLA",
}


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0 and math.isfinite(v)]
    if not pos:
        return 1.0
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


COMPACT_LABELS = {
    "marlin": "Marlin\nW8A16",
    "llama3_ffn": "Llama3\nFFN",
    "w8a16_swiglu": "SwiGLU\nW8A16",
    "gated_gemm": "Gated\nGEMM",
    "fp8_vtrans": "FP8\nVTrans",
    "fp8_dual_out": "FP8\nDualOut",
    "two_gemm": "Two-\nGEMM",
    "fp8_fa_vt": "FA\nVT",
    "fp8_fa_online_v": "FA\nV(S,D)",
    "fp8_fa_v_sd": "FA\nV(S,D)",
    "deepseek_mla": "DS-V3\nMLA",
}


def _compact(wid: str) -> str:
    return COMPACT_LABELS.get(wid, wid)


def _short(wid: str) -> str:
    return SHORT_LABELS.get(wid, wid)


# ---------------------------------------------------------------------------
# Figure 1: Dual-Backend End-to-End Speedup over Strongest Tuned Native
# ---------------------------------------------------------------------------

def plot_fig1_e2e(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), gridspec_kw={"hspace": 0.44})

    panels = [
        (
            axes[0],
            tl_data["workloads"],
            "native_tl",
            "laypipe_joint",
            "(a) TileLang Backend: LayPipe-TileLang vs. Strongest Tuned Native TileLang (Full Tile × Stage × WS × SS/RS Sweep)",
            "#2B5B84",
            "#1B3B5F",
        ),
        (
            axes[1],
            tr_data["workloads"],
            "native_triton",
            "laypipe_joint",
            "(b) Triton Backend: LayPipe-Triton (@gluon.jit) vs. Strongest Tuned Native Triton (Full TMA × Tile × Stage × Warp × WS Sweep)",
            "#C85A32",
            "#8F3A1D",
        ),
    ]

    for ax, workloads, nat_key, lp_key, title, bar_col, gm_col in panels:
        labels = [_short(w["id"]) for w in workloads] + ["GeoMean"]
        speedups = [w[nat_key]["ms"] / w[lp_key]["ms"] for w in workloads]
        gm = _geomean(speedups)
        vals = speedups + [gm]
        x = np.arange(len(vals))
        colors = [bar_col] * len(speedups) + [gm_col]

        bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="#222222", linewidth=0.6, zorder=3)
        ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=2, label="Strongest Native Baseline (1.00×)")

        ymax = max(vals) * 1.24
        ax.set_ylim(0, max(1.6, ymax))
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Speedup over Native (×)")
        ax.set_title(title, pad=8)

        for idx, (b, v) in enumerate(zip(bars, vals)):
            if idx < len(workloads):
                w = workloads[idx]
                txt = f"{v:.2f}×\n({w[nat_key]['ms']:.3f}→{w[lp_key]['ms']:.3f})"
                fs = 7.4
            else:
                txt = f"{v:.2f}×"
                fs = 9.0
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + ymax * 0.018,
                txt,
                ha="center", va="bottom", fontsize=fs,
                fontweight="bold" if (v >= 1.20 or idx == len(workloads)) else "normal",
                color="#111111",
            )
        ax.axvline(len(workloads) - 0.5, color="#888888", linestyle=":", linewidth=1.0)

    out_path = os.path.join(out_dir, "fig1_e2e_dual_backend.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Ablation Study — Necessity of Joint Layout x Pipeline Co-Tuning
# ---------------------------------------------------------------------------

def plot_fig2_ablation(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(14.0, 8.2), gridspec_kw={"hspace": 0.45})

    # Panel (a): TileLang 6-Way Ablation (normalized speedup vs Native = 1.0)
    ax = axes[0]
    w_tl = tl_data["workloads"]
    labels_tl = [_short(w["id"]) for w in w_tl] + ["GeoMean"]
    series_tl = [
        ("Pipeline-First (Native Pipe → LP Layout)", "pipeline_first", "#8DA0CB"),
        ("Layout-Only + Native TL Pipe Pass", "layout_only_natpipe", "#FC8D62"),
        ("Best-Layout + Native TL Pipe Pass", "best_lay_natpipe", "#E5C494"),
        ("Alternating CD (3 Iters)", "alternating_cd", "#66C2A5"),
        ("LayPipe Full Joint (Layout × Pipeline)", "laypipe_joint", "#1F4E79"),
    ]
    x = np.arange(len(labels_tl))
    width = 0.155
    offsets = np.linspace(-2 * width, 2 * width, len(series_tl))
    max_y = 1.5
    for off, (lbl, key, col) in zip(offsets, series_tl):
        sp = [w["native_tl"]["ms"] / w[key]["ms"] for w in w_tl]
        vals = sp + [_geomean(sp)]
        max_y = max(max_y, max(vals))
        bars = ax.bar(x + off, vals, width=width, label=lbl, color=col, edgecolor="#222222", linewidth=0.45, zorder=3)
        if key == "laypipe_joint":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0, zorder=2)
    ax.axvline(len(w_tl) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_tl)
    ax.set_ylim(0, max_y * 1.22)
    ax.set_ylabel("Speedup vs. Native TL (×)")
    ax.set_title("(a) TileLang Ablation: Does Layout-Only + Native TileLang Pipeline Pass Suffice? (Higher is Better)", pad=8)
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92)

    # Panel (b): Triton 4-Way Ablation
    ax = axes[1]
    w_tr = tr_data["workloads"]
    labels_tr = [_short(w["id"]) for w in w_tr] + ["GeoMean"]
    series_tr = [
        ("Layout-First Greedy (Pick @1G s=2 → Pipe)", "layout_first_greedy", "#E69F00"),
        ("LayPipe Layout-Only + Sym 1G Pipe", "layout_only_sym_pipe", "#56B4E9"),
        ("LayPipe-Triton Full Joint (Layout × Pipeline)", "laypipe_joint", "#C84B31"),
    ]
    x2 = np.arange(len(labels_tr))
    w2 = 0.24
    offs2 = [-w2, 0.0, w2]
    max_y2 = 1.5
    for off, (lbl, key, col) in zip(offs2, series_tr):
        sp = [w["native_triton"]["ms"] / w[key]["ms"] for w in w_tr]
        vals = sp + [_geomean(sp)]
        max_y2 = max(max_y2, max(vals))
        bars = ax.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, zorder=3)
        if key == "laypipe_joint":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0, zorder=2)
    ax.axvline(len(w_tr) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels_tr)
    ax.set_ylim(0, max_y2 * 1.29)
    ax.set_ylabel("Speedup vs. Native Triton (×)")
    ax.set_title("(b) Triton/Gluon Ablation: Layout-First Greedy Trap vs. Layout-Only Sym-Pipe vs. Full Joint Co-Tuning", pad=8)
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92)

    out_path = os.path.join(out_dir, "fig2_ablation_necessity.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Microarchitectural Hardware Counter & SMEM/TFLOPS Breakdown
# ---------------------------------------------------------------------------

def plot_fig3_hardware(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4), gridspec_kw={"hspace": 0.42, "wspace": 0.24})

    tr_by_id = {w["id"]: w for w in tr_data["workloads"]}
    tl_by_id = {w["id"]: w for w in tl_data["workloads"]}

    # (a) Triton PTX st.shared + prmt.b32 Elimination on standout kernels
    ax = axes[0, 0]
    k_ids_a = [k for k in ("marlin", "w8a16_swiglu", "fp8_vtrans", "fp8_dual_out", "fp8_fa_v_sd", "fp8_fa_vt", "deepseek_mla") if k in tr_by_id]
    xa = np.arange(len(k_ids_a))
    nat_ov = [tr_by_id[k]["native_triton"]["sts"] + tr_by_id[k]["native_triton"]["prmt"] + tr_by_id[k]["native_triton"]["shfl"] for k in k_ids_a]
    lp_ov = [tr_by_id[k]["laypipe_joint"]["sts"] + tr_by_id[k]["laypipe_joint"]["prmt"] + tr_by_id[k]["laypipe_joint"]["shfl"] for k in k_ids_a]
    b1 = ax.bar(xa - 0.19, nat_ov, width=0.36, label="Native Triton", color="#D95F02", edgecolor="#222", linewidth=0.5, zorder=3)
    b2 = ax.bar(xa + 0.19, lp_ov, width=0.36, label="LayPipe-Triton", color="#1B9E77", edgecolor="#222", linewidth=0.5, zorder=3)
    for b, v in zip(b1, nat_ov):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=7.8)
    for b, v in zip(b2, lp_ov):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([_short(k) for k in k_ids_a], fontsize=8)
    ax.set_ylim(0, max(nat_ov) * 1.18)
    ax.set_ylabel("PTX Static Inst Count\n(st.shared + prmt + shfl)")
    ax.set_title("(a) Triton PTX Layout-Conflict Overhead Eliminated")
    ax.legend(frameon=True)

    # (b) Triton SMEM Footprint (KiB) vs H100 113.5 KiB 2-CTA Occupancy Cliff
    ax = axes[0, 1]
    k_ids_b = [k for k in ("marlin", "llama3_ffn", "w8a16_swiglu", "fp8_vtrans", "fp8_dual_out", "fp8_fa_v_sd") if k in tr_by_id]
    xb = np.arange(len(k_ids_b))
    nat_sm = [tr_by_id[k]["native_triton"]["smem_bytes"] / 1024.0 for k in k_ids_b]
    lp_sm = [tr_by_id[k]["laypipe_joint"]["smem_bytes"] / 1024.0 for k in k_ids_b]
    b1 = ax.bar(xb - 0.19, nat_sm, width=0.36, label="Native Triton SMEM", color="#B2ABD2", edgecolor="#222", linewidth=0.5, zorder=3)
    b2 = ax.bar(xb + 0.19, lp_sm, width=0.36, label="LayPipe-Triton SMEM", color="#5E3C99", edgecolor="#222", linewidth=0.5, zorder=3)
    ax.axhline(113.5, color="#C44E52", linestyle="--", linewidth=1.2, label="H100 2-CTA/SM Cliff (113.5 KiB)")
    for k_i, (b_n, b_l) in enumerate(zip(b1, b2)):
        k = k_ids_b[k_i]
        cn = tr_by_id[k]["native_triton"]["cta_per_sm"]
        cl = tr_by_id[k]["laypipe_joint"]["cta_per_sm"]
        ax.text(b_n.get_x() + b_n.get_width() / 2, nat_sm[k_i] + 2.5, f"{int(nat_sm[k_i])}K\n({cn}c)", ha="center", va="bottom", fontsize=7.2)
        ax.text(b_l.get_x() + b_l.get_width() / 2, lp_sm[k_i] + 2.5, f"{int(lp_sm[k_i])}K\n({cl}c)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([_compact(k) for k in k_ids_b], fontsize=8.2)
    ax.set_ylim(0, max(nat_sm + [125.0]) * 1.28)
    ax.set_ylabel("Dynamic Shared Memory (KiB)")
    ax.set_title("(b) SMEM Reduction & Occupancy Boost (CTA/SM)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # (c) TileLang Achieved TFLOPS (Native vs LayPipe)
    ax = axes[1, 0]
    w_tl = tl_data["workloads"]
    xc = np.arange(len(w_tl))
    tl_ntf = [w["native_tl"]["tflops"] for w in w_tl]
    tl_ltf = [w["laypipe_joint"]["tflops"] for w in w_tl]
    ax.bar(xc - 0.19, tl_ntf, width=0.36, label="Native TileLang Best", color="#9ECAE1", edgecolor="#222", linewidth=0.5, zorder=3)
    ax.bar(xc + 0.19, tl_ltf, width=0.36, label="LayPipe-TileLang Joint", color="#08519C", edgecolor="#222", linewidth=0.5, zorder=3)
    ax.set_xticks(xc)
    ax.set_xticklabels([_compact(w["id"]) for w in w_tl], fontsize=7.6)
    ax.set_ylim(0, max(tl_ntf + tl_ltf) * 1.24)
    ax.set_ylabel("Effective Throughput (TFLOPS)")
    ax.set_title("(c) TileLang Backend: Effective TFLOPS on H100 PCIe")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (d) Triton Achieved TFLOPS (Native vs LayPipe)
    ax = axes[1, 1]
    w_tr = tr_data["workloads"]
    xd = np.arange(len(w_tr))
    tr_ntf = [w["native_triton"]["tflops"] for w in w_tr]
    tr_ltf = [w["laypipe_joint"]["tflops"] for w in w_tr]
    ax.bar(xd - 0.19, tr_ntf, width=0.36, label="Native Triton Best", color="#FDBE85", edgecolor="#222", linewidth=0.5, zorder=3)
    ax.bar(xd + 0.19, tr_ltf, width=0.36, label="LayPipe-Triton Joint", color="#A63603", edgecolor="#222", linewidth=0.5, zorder=3)
    ax.set_xticks(xd)
    ax.set_xticklabels([_compact(w["id"]) for w in w_tr], fontsize=7.6)
    ax.set_ylim(0, max(tr_ntf + tr_ltf) * 1.22)
    ax.set_ylabel("Effective Throughput (TFLOPS)")
    ax.set_title("(d) Triton Backend: Effective TFLOPS on H100 PCIe")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    out_path = os.path.join(out_dir, "fig3_hardware_breakdown.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Search-Space Reduction Funnel & Wall-Clock Tuning Speedup
# ---------------------------------------------------------------------------

def plot_fig4_funnel_and_time(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"wspace": 0.26})

    # Panel (a): 4-Stage Search-Space Funnel on Triton (all 10 workloads with exact Oracle)
    ax = axes[0]
    w_tr = tr_data["workloads"]
    x = np.arange(len(w_tr))
    w = 0.20
    s_naive = [max(1, it["funnel"]["naive_cartesian"]) for it in w_tr]
    s_gates = [max(1, it["funnel"]["after_4_hard_gates"]) for it in w_tr]
    s_uniq = [max(1, it["funnel"]["unique_ir_oracle"]) for it in w_tr]
    s_meas = [max(1, it["funnel"]["gpu_measured"]) for it in w_tr]

    ax.bar(x - 1.5 * w, s_naive, width=w, label="Naive Cartesian", color="#BDBDBD", edgecolor="#222", linewidth=0.4, zorder=3)
    ax.bar(x - 0.5 * w, s_gates, width=w, label="Conditional + 4 Hard Gates", color="#6BAED6", edgecolor="#222", linewidth=0.4, zorder=3)
    ax.bar(x + 0.5 * w, s_uniq, width=w, label="Unique IR (Oracle Pool)", color="#3182BD", edgecolor="#222", linewidth=0.4, zorder=3)
    ax.bar(x + 1.5 * w, s_meas, width=w, label="LayPipe GPU Measured (B≤16)", color="#08519C", edgecolor="#222", linewidth=0.4, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1, max(s_naive) * 16.0)
    ax.set_xticks(x)
    ax.set_xticklabels([_compact(it["id"]) for it in w_tr], fontsize=7.6)
    ax.set_ylabel("Candidate Count (Log Scale)")
    ax.set_title("(a) 4-Stage Search-Space Reduction Funnel (Triton 10 Workloads)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel (b): Real Cold-Compile Wall-Clock Tuning Time (Exhaustive Oracle vs LayPipe Full)
    ax = axes[1]
    time_entries: list[tuple[str, float, float]] = []
    # Add TileLang exhaustive-oracle workloads first (marked [TL]), then top Triton workloads (marked [TR])
    for it in tl_data["workloads"]:
        f = it["funnel"]
        if f.get("oracle_time_s", 0) > 0 and f.get("laypipe_time_s", 0) > 0:
            time_entries.append((f"[TL]\n{_short(it['id'])}", f["oracle_time_s"], f["laypipe_time_s"]))
    for it in tr_data["workloads"]:
        if it["id"] in ("marlin", "w8a16_swiglu", "fp8_dual_out", "fp8_fa_v_sd", "deepseek_mla"):
            f = it["funnel"]
            if f.get("oracle_time_s", 0) > 0 and f.get("laypipe_time_s", 0) > 0:
                time_entries.append((f"[TR]\n{_short(it['id'])}", f["oracle_time_s"], f["laypipe_time_s"]))

    xt = np.arange(len(time_entries))
    t_ora = [e[1] for e in time_entries]
    t_lp = [e[2] for e in time_entries]
    b1 = ax.bar(xt - 0.19, t_ora, width=0.36, label="Exhaustive Legal Oracle (s)", color="#E66101", edgecolor="#222", linewidth=0.45, zorder=3)
    b2 = ax.bar(xt + 0.19, t_lp, width=0.36, label="LayPipe ptxas-First Tuner (s)", color="#5E3C99", edgecolor="#222", linewidth=0.45, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(t_ora) * 5.0)
    for idx, (o_s, l_s) in enumerate(zip(t_ora, t_lp)):
        sp = o_s / max(1e-6, l_s)
        ax.text(xt[idx], max(o_s, l_s) * 1.25, f"{sp:.1f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222")
    ax.set_xticks(xt)
    ax.set_xticklabels([e[0] for e in time_entries], fontsize=7.3)
    ax.set_ylabel("Wall-Clock Tuning Time (seconds, Log Scale)")
    ax.set_title("(b) Real Wall-Clock Tuning Time: Exhaustive Oracle vs. LayPipe")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    out_path = os.path.join(out_dir, "fig4_tuner_funnel_and_time.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: Tuner Convergence Curves (% of Oracle vs GPU Measurement Budget)
# ---------------------------------------------------------------------------

def plot_fig5_convergence(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"wspace": 0.24})
    budgets = [1, 2, 4, 6, 8, 12, 16]

    def _agg_conv(workloads: list[dict[str, Any]]) -> dict[str, list[float]]:
        valid = [w for w in workloads if all(str(b) in w.get("convergence", {}) for b in budgets) and w.get("oracle_ms", 0) > 0]
        if not valid:
            return {}
        out: dict[str, list[float]] = {k: [] for k in ("random", "random_lo", "random_hi", "global_topk", "strat_no_ptxas", "laypipe_full")}
        for b in budgets:
            sb = str(b)
            # Express quality as % of Oracle Speed (oracle_ms / achieved_ms * 100%, closer to 100% is better!)
            r_pcts = [min(100.0, w["oracle_ms"] / max(1e-9, w["convergence"][sb]["random_ms"]) * 100.0) for w in valid]
            r_lo = [min(100.0, w["oracle_ms"] / max(1e-9, w["convergence"][sb]["random_ms"] + w["convergence"][sb].get("random_std_ms", 0.0)) * 100.0) for w in valid]
            r_hi = [min(100.0, w["oracle_ms"] / max(1e-9, max(w["oracle_ms"], w["convergence"][sb]["random_ms"] - w["convergence"][sb].get("random_std_ms", 0.0))) * 100.0) for w in valid]
            g_pcts = [min(100.0, w["oracle_ms"] / max(1e-9, w["convergence"][sb]["global_topk_ms"]) * 100.0) for w in valid]
            n_pcts = [min(100.0, w["oracle_ms"] / max(1e-9, w["convergence"][sb]["strat_no_ptxas_ms"]) * 100.0) for w in valid]
            f_pcts = [min(100.0, w["oracle_ms"] / max(1e-9, w["convergence"][sb]["laypipe_full_ms"]) * 100.0) for w in valid]
            out["random"].append(float(np.mean(r_pcts)))
            out["random_lo"].append(float(np.mean(r_lo)))
            out["random_hi"].append(float(np.mean(r_hi)))
            out["global_topk"].append(float(np.mean(g_pcts)))
            out["strat_no_ptxas"].append(float(np.mean(n_pcts)))
            out["laypipe_full"].append(float(np.mean(f_pcts)))
        out["count"] = [len(valid)]
        return out

    panels = [
        (axes[0], tr_data["workloads"], "(a) Triton/Gluon Convergence (% of Exhaustive Oracle)"),
        (axes[1], tl_data["workloads"], "(b) TileLang Convergence (% of Exhaustive Oracle)"),
    ]
    for ax, wlist, title in panels:
        agg = _agg_conv(wlist)
        if not agg:
            ax.text(0.5, 0.5, "No full oracle curves", ha="center", va="center", transform=ax.transAxes)
            continue
        cnt = agg["count"][0]
        ax.axhline(100.0, color="#333333", linestyle="--", linewidth=1.0, label="Exhaustive Oracle (100%)")
        ax.plot(budgets, agg["random"], marker="o", linestyle=":", color="#888888", linewidth=1.8, label="Random Search (10-seed mean)")
        ax.fill_between(budgets, agg["random_lo"], agg["random_hi"], color="#AAAAAA", alpha=0.22)
        ax.plot(budgets, agg["global_topk"], marker="s", linestyle="-.", color="#E69F00", linewidth=1.8, label="Analytical Score Top-K (No Strat)")
        ax.plot(budgets, agg["strat_no_ptxas"], marker="^", linestyle="--", color="#56B4E9", linewidth=1.9, label="LayPipe Stratified (w/o ptxas-First)")
        ax.plot(budgets, agg["laypipe_full"], marker="D", linestyle="-", color="#C44E52", linewidth=2.4, label="LayPipe Full (Stratified + ptxas-First)")

        for b_i in (3, 4, 6):  # B=6, 8, 16
            ax.annotate(
                f"{agg['laypipe_full'][b_i]:.1f}%",
                (budgets[b_i], agg["laypipe_full"][b_i]),
                textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color="#C44E52",
            )
        ax.set_xticks(budgets)
        ax.set_xlabel("GPU Measurement Budget (# Measured Candidates)")
        ax.set_ylabel("Achieved % of Exhaustive Oracle Performance")
        ax.set_ylim(max(40.0, min(agg["random_lo"] + agg["global_topk"]) - 6.0), 104.5)
        ax.set_title(f"{title} [N={cnt}]")
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    out_path = os.path.join(out_dir, "fig5_tuner_convergence.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: Reuse-R Piecewise Lower-Envelope Amortization J(R)
# ---------------------------------------------------------------------------

def plot_fig6_reuse_r(tl_data: dict[str, Any], tr_data: dict[str, Any], out_dir: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), gridspec_kw={"hspace": 0.38, "wspace": 0.24})
    r_grid = np.logspace(0, 3, 300)  # R from 1 to 1000

    tr_by_id = {w["id"]: w for w in tr_data["workloads"]}
    tl_by_id = {w["id"]: w for w in tl_data["workloads"]}

    # Pick 4 representative static-weight kernels showing clean PrepackHBM amortization crossovers
    specs = [
        (axes[0, 0], tr_by_id.get("marlin"), "native_triton", "(a) Triton Marlin W8A16 (1024×4096×4096)"),
        (axes[0, 1], tr_by_id.get("w8a16_swiglu"), "native_triton", "(b) Triton W8A16 SwiGLU (1024×4096×4096)"),
        (axes[1, 0], tr_by_id.get("fp8_fa_v_sd"), "native_triton", "(c) Triton FP8 FA V:(S,D) (8192×4096×128)"),
        (axes[1, 1], tl_by_id.get("marlin"), "native_tl", "(d) TileLang Marlin W8A16 (1024×4096×4096)"),
    ]

    for ax, w, nat_key, title in specs:
        if w is None:
            continue
        nat_ms = w[nat_key]["ms"]
        lp_ms = w["laypipe_joint"]["ms"]
        lp_prep = w["laypipe_joint"]["t_prep_ms"]
        pw = w.get("piecewise_r", [])

        # Native horizontal reference
        ax.plot(r_grid, np.full_like(r_grid, nat_ms), linestyle="--", color="#555555", linewidth=1.7, label=f"Native Best ({nat_ms:.4f} ms)")

        # Zero-prepack dynamic plan (if present in piecewise_r)
        zero_segs = [s for s in pw if s["t_prep_ms"] <= 1e-9]
        if zero_segs:
            z_ms = min(s["t_call_ms"] for s in zero_segs)
            ax.plot(r_grid, np.full_like(r_grid, z_ms), linestyle="-.", color="#2B8CBE", linewidth=1.6, label=f"LayPipe Dynamic R=1 ({z_ms:.4f} ms)")

        # PrepackHBM amortized curve J(R) = t_call + t_prep / R
        if lp_prep > 0:
            j_prep = lp_ms + lp_prep / r_grid
            ax.plot(r_grid, j_prep, linestyle=":", color="#E66101", linewidth=1.8, label=f"LayPipe PrepackHBM ({lp_ms:.4f} + {lp_prep:.3f}/R)")

        # Exact LayPipe piecewise lower envelope across all segments
        env = np.full_like(r_grid, nat_ms)
        for s in pw:
            env = np.minimum(env, s["t_call_ms"] + s["t_prep_ms"] / r_grid)
        ax.plot(r_grid, env, color="#C44E52", linewidth=2.5, label="LayPipe Lower Envelope J*(R)")

        # Mark exact R_break where PrepackHBM beats Native (or dynamic)
        if lp_prep > 0 and nat_ms > lp_ms:
            r_cross = lp_prep / (nat_ms - lp_ms)
            if 1.0 <= r_cross <= 1000.0:
                ax.axvline(r_cross, color="#C44E52", linestyle=":", linewidth=1.2)
                ax.annotate(
                    f"R_break = {r_cross:.1f}",
                    (r_cross, nat_ms),
                    textcoords="offset points", xytext=(8, 10), fontsize=8.2, fontweight="bold", color="#C44E52",
                )
            elif r_cross < 1.0:
                ax.annotate(
                    f"Pays off at R=1!\n(R_break={r_cross:.2f})",
                    (1.3, lp_ms + lp_prep / 1.3),
                    textcoords="offset points", xytext=(10, 12), fontsize=8.0, fontweight="bold", color="#C44E52",
                )

        ax.set_xscale("log")
        ax.set_xlabel("Weight Reuse Count R (log scale)")
        ax.set_ylabel("Amortized Latency J(R) (ms)")
        y_cap = min(max(nat_ms * 1.9, lp_ms + lp_prep / 1.0 * 0.5), nat_ms * 2.6)
        ax.set_ylim(lp_ms * 0.72, y_cap)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    out_path = os.path.join(out_dir, "fig6_reuse_r_amortization.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    tl_path = "results/H100/h100_tilelang_eval.json"
    tr_path = "results/H100/h100_triton_eval.json"
    out_dir = "results/H100/figures"
    os.makedirs(out_dir, exist_ok=True)

    tl_data = json.load(open(tl_path, encoding="utf-8"))
    tr_data = json.load(open(tr_path, encoding="utf-8"))

    paths = [
        plot_fig1_e2e(tl_data, tr_data, out_dir),
        plot_fig2_ablation(tl_data, tr_data, out_dir),
        plot_fig3_hardware(tl_data, tr_data, out_dir),
        plot_fig4_funnel_and_time(tl_data, tr_data, out_dir),
        plot_fig5_convergence(tl_data, tr_data, out_dir),
        plot_fig6_reuse_r(tl_data, tr_data, out_dir),
    ]
    for p in paths:
        print("Generated:", p)


if __name__ == "__main__":
    main()
