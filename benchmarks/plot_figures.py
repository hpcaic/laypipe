"""Publication-grade figure generator for A100-SXM4-80GB LayPipe Evaluation (TileLang & Triton/Gluon).

Generates 4 high-DPI (300 DPI) figures into `results/A100/figures/` (and copies to `--artifact-dir` if given):
  1. fig1_e2e_speedup.png      : Strongest Native-Naive & Native-Expert vs LayPipe across 8 TileLang + 8 Triton workloads
  2. fig2_ptx_attribution.png  : 4-panel causal PTX hardware telemetry (st.shared, ldu8/ldmatrix, regs/spill/cta, TFLOP/s)
  3. fig3_joint_ablation.png   : Dual-backend 6-way Joint Layout x Pipeline necessity ablation (incl. Native Pipeline Pass arms)
  4. fig4_tuning_efficiency.png: 4-panel tuning study (4-stage funnel, Oracle convergence, real wall-clock speedup, Reuse-R)
"""

import argparse
import json
import math
import os
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SHORT_NAMES = {
    "Marlin W8A16 INT8 Prefill (1024x4096x4096)": "Marlin\nW8A16",
    "Marlin W8A16 INT8 (1024x4096x4096)": "Marlin\nW8A16",
    "Marlin W8A16 INT8 Decode (64x4096x4096)": "Marlin\nDecode",
    "Marlin W4A16 UINT4 (1024x4096x4096)": "Marlin\nW4A16",
    "Llama3-70B FFN W4A16 (256x14336x4096)": "Llama3-70B\nW4A16",
    "Llama3-70B FFN INT8 (256x14336x4096)": "Llama3-70B\nINT8",
    "W8A16 SwiGLU INT8 (1024x4096x4096)": "SwiGLU\nW8A16",
    "Gated GEMM FP16 (2048x4096x4096)": "Gated\nGEMM",
    "Two-GEMM Transpose FP16 (512x16, 128x128x64)": "Two-GEMM\nTranspose",
    "INT8 FlashAttention GQA-Decode (B=16, H=64, S=4096, D=128)": "INT8 FA\nDecode",
    "INT8 FlashAttention (B=16, H=64, S=4096, D=128)": "INT8 FA\nDecode",
    "INT8 FlashAttention Prefill (B=4, H=8, S=4096, D=128)": "INT8 FA\nPrefill",
}


def short(name: str) -> str:
    return SHORT_NAMES.get(name, name[:18])


def geomean(vals: list[float]) -> float:
    clean = [v for v in vals if v > 0 and math.isfinite(v)]
    return math.exp(sum(math.log(v) for v in clean) / len(clean)) if clean else 1.0


def load_json(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _merge_tl_exp2(res_dir: str) -> list[dict[str, Any]]:
    full = os.path.join(res_dir, "exp2_tl_ablation.json")
    if os.path.exists(full):
        return load_json(full)
    items = []
    for part in ("exp2_tl_p1.json", "exp2_tl_p2.json", "exp2_tl_p3.json"):
        p = os.path.join(res_dir, part)
        if os.path.exists(p):
            items.extend(load_json(p))
    return items


# ===========================================================================
# Figure 1: End-to-End Speedup (TileLang 8 + Triton 8, vs Naive & Expert)
# ===========================================================================

def plot_fig1(tl_rows: list[dict[str, Any]], tr_rows: list[dict[str, Any]], out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 8.2), dpi=300)
    fig.subplots_adjust(hspace=0.40, top=0.92, bottom=0.10, left=0.07, right=0.98)

    def _draw_panel(ax, rows, title, lp_color, lp_label, exp_color):
        labels = [short(r["name"]) for r in rows] + ["Geomean"]
        sp_exp = [r["native_naive"]["ms"] / r["native_expert"]["ms"] for r in rows]
        sp_lp = [r["speedup_vs_naive"] for r in rows]
        sp_lp_vs_exp = [r["speedup_vs_expert"] for r in rows]
        sp_exp.append(geomean(sp_exp))
        sp_lp.append(geomean(sp_lp))
        gm_vs_exp = geomean(sp_lp_vs_exp)

        x = np.arange(len(labels))
        w = 0.27
        b0 = ax.bar(x - w, [1.0] * len(labels), width=w, color="#B0B8C1", edgecolor="#444444", linewidth=0.7, label="Native-Naive Best (1.00×)")
        b1 = ax.bar(x, sp_exp, width=w, color=exp_color, edgecolor="#2B4C7E", linewidth=0.7, label="Native-Expert Best (Tile + Stage + Policy + MemHier/Layout)")
        b2 = ax.bar(x + w, sp_lp, width=w, color=lp_color, edgecolor="#143D2B", linewidth=0.7, label=lp_label)

        ax.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
        ax.axvline(len(rows) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Speedup vs Native-Naive (×)")
        ax.set_title(title, pad=10)
        ax.grid(axis="y", zorder=0)

        ymax = max(max(sp_lp), max(sp_exp))
        ax.set_ylim(0, ymax * 1.28)

        for i, rect in enumerate(b1):
            h = rect.get_height()
            if h > 1.015:
                y_off = ymax * 0.015
                if i < len(rows) and abs(h - sp_lp[i]) < ymax * 0.08:
                    y_off = ymax * 0.010
                ax.text(rect.get_x() + rect.get_width() * 0.42, h + y_off, f"{h:.2f}×",
                        ha="center", va="bottom", fontsize=7.0, color="#1F3A60", fontweight="bold")
        for i, rect in enumerate(b2):
            h = rect.get_height()
            vs_e = sp_lp_vs_exp[i] if i < len(rows) else gm_vs_exp
            txt = f"{h:.2f}×\n({vs_e:.2f}×E)" if (i == len(rows) or abs(h - vs_e) > 0.015) else f"{h:.2f}×"
            y_off = ymax * 0.015
            if i < len(rows) and sp_exp[i] > 1.015 and abs(h - sp_exp[i]) < ymax * 0.08:
                y_off = ymax * 0.045
            ax.text(rect.get_x() + rect.get_width() * 0.62, h + y_off, txt,
                    ha="center", va="bottom", fontsize=7.2, color="#0B2B1E", fontweight="bold")

        ax.legend(loc="upper left", ncol=3)

    _draw_panel(
        ax1, tl_rows,
        "(a) TileLang Backend on A100-SXM4-80GB: Native-Naive vs Native-Expert vs LayPipe-Auto (×E = vs Native-Expert)",
        "#1B9E77", "LayPipe-Auto (Zero-Intrusion TIR Lowering)", "#5B8EC9",
    )
    _draw_panel(
        ax2, tr_rows,
        "(b) Triton / Gluon Backend on A100-SXM4-80GB: Native-Triton vs Native-Expert vs LayPipe-Gluon (×E = vs Native-Expert)",
        "#D95F02", "LayPipe-Gluon (Direct @gluon.jit Bypassing make_ttgir)", "#6A9EC9",
    )

    fig.suptitle("End-to-End Performance vs Strongest Native Compiler Baselines on NVIDIA A100-SXM4-80GB", fontsize=12.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# ===========================================================================
# Figure 2: Causal PTX Telemetry & Effective TFLOP/s Attribution
# ===========================================================================

def plot_fig2(tl_rows: list[dict[str, Any]], tr_rows: list[dict[str, Any]], out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.26, top=0.91, bottom=0.10, left=0.07, right=0.97)

    # (a) TileLang st.shared elimination
    ax = axes[0, 0]
    tl_sub = [r for r in tl_rows if r["native_naive"]["tel"]["sts"] > 0]
    xl = np.arange(len(tl_sub))
    w = 0.27
    ax.bar(xl - w, [r["native_naive"]["tel"]["sts"] for r in tl_sub], width=w, color="#B0B8C1", edgecolor="#444", label="Native-Naive")
    ax.bar(xl, [r["native_expert"]["tel"]["sts"] for r in tl_sub], width=w, color="#5B8EC9", edgecolor="#2B4C7E", label="Native-Expert")
    b_lp = ax.bar(xl + w, [r["laypipe"]["tel"]["sts"] for r in tl_sub], width=w, color="#1B9E77", edgecolor="#143D2B", label="LayPipe-Auto")
    for rect in b_lp:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 2.5, f"{int(h)}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0B2B1E")
    ax.set_xticks(xl)
    ax.set_xticklabels([short(r["name"]) for r in tl_sub], fontsize=7.8)
    ax.set_ylabel("Static st.shared Instructions / Kernel")
    ax.set_title("(a) TileLang: SMEM Bridge Store Elimination (st.shared)")
    ax.set_ylim(0, max(max(r["native_naive"]["tel"]["sts"], r["native_expert"]["tel"]["sts"]) for r in tl_sub) * 1.32)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8)

    # (b) Triton scalar ld.shared.u8 elimination & ldmatrix activation
    ax = axes[0, 1]
    tr_q = [r for r in tr_rows if "Marlin" in r["name"] or "Llama3" in r["name"] or "SwiGLU" in r["name"]]
    xq = np.arange(len(tr_q))
    w = 0.20
    ax.bar(xq - 1.5 * w, [r["native_naive"]["tel"]["ldu8_16"] for r in tr_q], width=w, color="#C0392B", edgecolor="#641E16", label="Native ld.shared.u8 (scalar)")
    ax.bar(xq - 0.5 * w, [r["laypipe"]["tel"]["ldu8_16"] for r in tr_q], width=w, color="#F5B7B1", edgecolor="#922B21", label="LayPipe ld.shared.u8 (0!)")
    ax.bar(xq + 0.5 * w, [r["native_naive"]["tel"]["ldm"] for r in tr_q], width=w, color="#85929E", edgecolor="#34495E", label="Native ldmatrix")
    b_ldm = ax.bar(xq + 1.5 * w, [r["laypipe"]["tel"]["ldm"] for r in tr_q], width=w, color="#D95F02", edgecolor="#6E2C00", label="LayPipe ldmatrix (128b!)")
    for i, r in enumerate(tr_q):
        ax.text(xq[i] - 1.5 * w, r["native_naive"]["tel"]["ldu8_16"] + 2.5, f"{r['native_naive']['tel']['ldu8_16']}", ha="center", va="bottom", fontsize=7.6, color="#78281F", fontweight="bold")
        ax.text(xq[i] + 1.5 * w, r["laypipe"]["tel"]["ldm"] + 2.5, f"{r['laypipe']['tel']['ldm']}", ha="center", va="bottom", fontsize=7.6, color="#6E2C00", fontweight="bold")
    ax.set_xticks(xq)
    ax.set_xticklabels([short(r["name"]) for r in tr_q])
    ax.set_ylabel("PTX Instruction Count")
    ax.set_title("(b) Triton: Scalar ld.shared.u8 Elimination & ldmatrix Unlock")
    ax.set_ylim(0, max(r["native_naive"]["tel"]["ldu8_16"] for r in tr_q) * 1.28)
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.6)

    # (c) Triton Register & Occupancy (CTA/SM) + Spill elimination
    ax = axes[1, 0]
    tr_occ = [r for r in tr_rows if any(k in r["name"] for k in ("Marlin W8A16 INT8 Prefill", "Marlin W8A16 INT8 Decode", "Llama3", "SwiGLU", "Gated"))]
    xo = np.arange(len(tr_occ))
    w = 0.34
    nat_regs = [r["native_naive"]["tel"]["regs"] for r in tr_occ]
    lp_regs = [r["laypipe"]["tel"]["regs"] for r in tr_occ]
    nat_cta = [r["native_naive"]["tel"]["cta"] for r in tr_occ]
    lp_cta = [r["laypipe"]["tel"]["cta"] for r in tr_occ]
    nat_sp = [r["native_naive"]["tel"]["spill"] for r in tr_occ]
    lp_sp = [r["laypipe"]["tel"]["spill"] for r in tr_occ]

    ax.bar(xo - w / 2, nat_regs, width=w, color="#95A5A6", edgecolor="#444", label="Native-Triton Regs/Thread")
    ax.bar(xo + w / 2, lp_regs, width=w, color="#E67E22", edgecolor="#7E5109", label="LayPipe-Gluon Regs/Thread")
    ax.axhline(128, color="#1F618D", linestyle="--", linewidth=1.0, label="A100 4-CTA/SM Reg Cliff (128 regs)")
    for i in range(len(tr_occ)):
        t_n = f"{nat_cta[i]}CTA" + (f"\n{nat_sp[i]}B sp!" if nat_sp[i] > 0 else "")
        t_l = f"{lp_cta[i]}CTA" + ("\n0B sp" if nat_sp[i] > 0 else "")
        dx = 0.04 if nat_sp[i] > 0 else 0.0
        ax.text(xo[i] - w / 2 - dx, nat_regs[i] + 4, t_n, ha="center", va="bottom", fontsize=7.2, color="#333", fontweight="bold")
        ax.text(xo[i] + w / 2 + dx, lp_regs[i] + 4, t_l, ha="center", va="bottom", fontsize=7.2, color="#7E3F00", fontweight="bold")
    ax.set_xticks(xo)
    ax.set_xticklabels([short(r["name"]) for r in tr_occ])
    ax.set_ylabel("Registers per Thread (ptxas)")
    ax.set_ylim(0, 315)
    ax.set_title("(c) Triton: Register Pressure, Spill Elimination & CTA/SM Occupancy")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.6)

    # (d) Achieved Effective TFLOP/s on A100 across shared major workloads
    ax = axes[1, 1]
    shared_pairs = [
        ("Marlin\nW8A16", "Marlin W8A16 INT8 Prefill", "Marlin W8A16 INT8 Prefill"),
        ("SwiGLU\nW8A16", "W8A16 SwiGLU INT8", "W8A16 SwiGLU INT8"),
        ("Gated\nGEMM", "Gated GEMM FP16", "Gated GEMM FP16"),
        ("Two-GEMM\nTrans", "Two-GEMM Transpose FP16", "Two-GEMM Transpose FP16"),
    ]
    def _find(rows, sub):
        return next((r for r in rows if sub in r["name"]), None)

    xs = np.arange(len(shared_pairs))
    w = 0.20
    tl_nat_tf, tl_lp_tf, tr_nat_tf, tr_lp_tf = [], [], [], []
    for _, k_tl, k_tr in shared_pairs:
        rt = _find(tl_rows, k_tl)
        rr = _find(tr_rows, k_tr)
        tl_nat_tf.append(rt["flops"] / (rt["native_expert"]["ms"] * 1e9))
        tl_lp_tf.append(rt["flops"] / (rt["laypipe"]["ms"] * 1e9))
        tr_nat_tf.append(rr["flops"] / (rr["native_expert"]["ms"] * 1e9))
        tr_lp_tf.append(rr["flops"] / (rr["laypipe"]["ms"] * 1e9))

    ax.bar(xs - 1.5 * w, tl_nat_tf, width=w, color="#8FBCE6", edgecolor="#2B4C7E", label="TileLang Expert")
    ax.bar(xs - 0.5 * w, tl_lp_tf, width=w, color="#1B9E77", edgecolor="#143D2B", label="LayPipe-TileLang")
    ax.bar(xs + 0.5 * w, tr_nat_tf, width=w, color="#F0B27A", edgecolor="#7E5109", label="Triton Expert")
    ax.bar(xs + 1.5 * w, tr_lp_tf, width=w, color="#D95F02", edgecolor="#6E2C00", label="LayPipe-Gluon")
    for i in range(len(shared_pairs)):
        ax.text(xs[i] - 0.5 * w, tl_lp_tf[i] + 3, f"{tl_lp_tf[i]:.0f}", ha="center", va="bottom", fontsize=7.6, color="#0B2B1E", fontweight="bold")
        ax.text(xs[i] + 1.5 * w, tr_lp_tf[i] + 3, f"{tr_lp_tf[i]:.0f}", ha="center", va="bottom", fontsize=7.6, color="#6E2C00", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([p[0] for p in shared_pairs])
    ax.set_ylabel("Effective Throughput (TFLOP/s)")
    ax.set_ylim(0, max(max(tl_lp_tf), max(tr_lp_tf)) * 1.24)
    ax.set_title("(d) Effective Tensor-Core Throughput on A100-SXM4 (Peak 312 TF16)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=2, fontsize=7.8)

    fig.suptitle("Causal Hardware PTX Attribution: Where LayPipe's A100 Performance Gains Come From", fontsize=12.5, fontweight="bold", y=0.975)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# ===========================================================================
# Figure 3: Joint Layout x Pipeline Necessity Ablation (TileLang & Triton)
# ===========================================================================

def plot_fig3(tl_ab: list[dict[str, Any]], tr_ab: list[dict[str, Any]], out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 8.6), dpi=300)
    fig.subplots_adjust(hspace=0.42, top=0.91, bottom=0.09, left=0.065, right=0.98)

    # (a) TileLang 6-Way Ablation
    tl_arms = [
        ("pipeline_first", "Pipeline-First (Lock Native Tile/Stage)", "#95A5A6"),
        ("layout_only_s2", "Layout-Only (Static Φ*, Fixed s=2)", "#F1C40F"),
        ("layout_first_native_pp", "Layout-First (Static Φ*) + Native TileLang PP", "#E67E22"),
        ("all_layouts_native_pp", "All Pareto Layouts + Native TileLang PP", "#3498DB"),
        ("laypipe_full_joint", "LayPipe Full Joint (Layout × Cond. Pipeline)", "#1B9E77"),
    ]
    labels1 = [short(r["name"]) for r in tl_ab] + ["Geomean"]
    x1 = np.arange(len(labels1))
    w = 0.16
    for j, (key, lbl, col) in enumerate(tl_arms):
        vals = [r["native_best"]["ms"] / r[key]["ms"] for r in tl_ab]
        vals.append(geomean(vals))
        offs = (j - 2.0) * w
        bars = ax1.bar(x1 + offs, vals, width=w, color=col, edgecolor="#333", linewidth=0.6, label=lbl)
        if key in ("layout_first_native_pp", "laypipe_full_joint"):
            for idx_b, rect in enumerate(bars):
                h = rect.get_height()
                ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.04, f"{h:.2f}×",
                         ha="center", va="bottom", fontsize=7.0, rotation=0,
                         fontweight="bold" if key == "laypipe_full_joint" else "normal",
                         color="#0B2B1E" if key == "laypipe_full_joint" else "#7E3F00")
    ax1.axhline(1.0, color="#444", linestyle="--", linewidth=0.9)
    ax1.axvline(len(tl_ab) - 0.5, color="#888", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1)
    ax1.set_ylabel("Speedup vs Native-Best (×)")
    ymax1 = max(r["native_best"]["ms"] / min(r[k]["ms"] for k, _, _ in tl_arms) for r in tl_ab)
    ax1.set_ylim(0, ymax1 * 1.28)
    ax1.set_title("(a) TileLang Ablation: Static Layout-First + Native Pipeline Pass vs Joint Layout × Pipeline Co-Design")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", ncol=3, fontsize=8.0)

    # (b) Triton 6-Way Ablation
    tr_arms = [
        ("pipeline_first", "Pipeline-First (Lock Native Tile/Stage)", "#95A5A6"),
        ("layout_only_s2", "Layout-Only (Static Φ*, Fixed s=2)", "#F1C40F"),
        ("layout_first_stage_sweep", "Layout-First (Static Φ*) + Stage Sweep", "#5B8EC9"),
        ("rewrite_native_triton_pp", "Offline-Rewrite + Native Triton PP", "#C0392B"),
        ("laypipe_full_joint", "LayPipe-Gluon Full Joint", "#D95F02"),
    ]
    labels2 = [short(r["name"]) for r in tr_ab] + ["Geomean"]
    x2 = np.arange(len(labels2))
    for j, (key, lbl, col) in enumerate(tr_arms):
        vals = []
        valid_for_gm = []
        for r in tr_ab:
            if r.get(key) is not None:
                v = r["native_best"]["ms"] / r[key]["ms"]
                vals.append(v)
                valid_for_gm.append(v)
            else:
                vals.append(0.0)
        vals.append(geomean(valid_for_gm))
        offs = (j - 2.0) * w
        bars = ax2.bar(x2 + offs, vals, width=w, color=col, edgecolor="#333", linewidth=0.6, label=lbl)
        if key in ("rewrite_native_triton_pp", "laypipe_full_joint"):
            for idx_b, rect in enumerate(bars):
                h = rect.get_height()
                if h > 0.01:
                    ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}×",
                             ha="center", va="bottom", fontsize=7.2,
                             fontweight="bold" if key == "laypipe_full_joint" else "normal",
                             color="#6E2C00" if key == "laypipe_full_joint" else "#78281F")
    ax2.axhline(1.0, color="#444", linestyle="--", linewidth=0.9)
    ax2.axvline(len(tr_ab) - 0.5, color="#888", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2)
    ax2.set_ylabel("Speedup vs Native-Triton-Best (×)")
    ax2.set_ylim(0, 2.58)
    ax2.set_title("(b) Triton Ablation: Offline Layout Rewrite + Native Triton Pipeline Pass vs LayPipe-Gluon Full Joint")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", ncol=3, fontsize=8.0)

    fig.suptitle("Ablation Study: Necessity of Joint Layout × Pipeline Co-Optimization (A100-SXM4-80GB)", fontsize=12.5, fontweight="bold", y=0.975)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# ===========================================================================
# Figure 4: Tuning Effectiveness, Wall-Clock Efficiency, Funnel & Reuse-R
# ===========================================================================

def plot_fig4(tl_t: list[dict[str, Any]], tr_t: list[dict[str, Any]], out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.25, top=0.91, bottom=0.09, left=0.07, right=0.97)

    # (a) 4-Stage Search-Space Funnel (Log Scale)
    ax = axes[0, 0]
    comb = [(f"TL: {short(r['name']).replace(chr(10), ' ')}", r) for r in tl_t] + \
           [(f"TR: {short(r['name']).replace(chr(10), ' ')}", r) for r in tr_t]
    xf = np.arange(len(comb))
    w = 0.20
    s0 = [r["funnel"]["naive_cartesian_full"] for _, r in comb]
    s1 = [r["funnel"]["after_4_hard_gates"] for _, r in comb]
    s2 = [r["funnel"]["unique_ir_in_pool"] for _, r in comb]
    s3 = [r["funnel"]["b12_measured"] for _, r in comb]
    ax.bar(xf - 1.5 * w, s0, width=w, color="#B0B8C1", edgecolor="#444", label="Naive Cartesian (Full)")
    ax.bar(xf - 0.5 * w, s1, width=w, color="#5B8EC9", edgecolor="#2B4C7E", label="After 4 Hard Gates")
    ax.bar(xf + 0.5 * w, s2, width=w, color="#F39C12", edgecolor="#7E5109", label="Unique Compiled IRs")
    ax.bar(xf + 1.5 * w, s3, width=w, color="#1B9E77", edgecolor="#143D2B", label="GPU Measured (B=12)")
    ax.set_yscale("log")
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for lbl, _ in comb], rotation=24, ha="right", fontsize=7.6)
    ax.set_ylabel("Candidate Count (log scale)")
    ax.set_ylim(1, max(s0) * 14.0)
    ax.set_title("(a) 4-Stage Search-Space Reduction Funnel (350×–768× Compression)")
    ax.grid(axis="y", which="both")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4)

    # (b) Convergence to Oracle (% of Oracle vs Measured Budget B)
    ax = axes[0, 1]
    bs = [2, 4, 6, 8, 12, 16, 20, 24]

    def _agg_conv(rows, field, sub=None):
        ys = []
        for b in bs:
            vals = []
            for r in rows:
                c = r["convergence"][str(b)]
                vals.append(c[field] if sub is None else c[field][sub])
            ys.append(sum(vals) / len(vals))
        return ys

    ax.plot(bs, _agg_conv(tr_t, "laypipe_full", "pct_oracle"), "-o", color="#D95F02", linewidth=2.2, markersize=5.5, label="Triton: LayPipe Full (Strat+ptxas+Dedup)")
    ax.plot(bs, _agg_conv(tr_t, "global_topk", "pct_oracle"), "--s", color="#E59866", linewidth=1.5, markersize=4.5, label="Triton: Global-Score Top-K")
    ax.plot(bs, _agg_conv(tr_t, "random_pct_oracle"), ":^", color="#B9770E", linewidth=1.4, markersize=4.5, label="Triton: Random (30-seed mean)")
    ax.plot(bs, _agg_conv(tl_t, "laypipe_full", "pct_oracle"), "-o", color="#1B9E77", linewidth=2.2, markersize=5.5, label="TileLang: LayPipe Full (Strat+ptxas+Dedup)")
    ax.plot(bs, _agg_conv(tl_t, "global_topk", "pct_oracle"), "--s", color="#5B8EC9", linewidth=1.5, markersize=4.5, label="TileLang: Global-Score Top-K")
    ax.plot(bs, _agg_conv(tl_t, "random_pct_oracle"), ":^", color="#7F8C8D", linewidth=1.4, markersize=4.5, label="TileLang: Random (30-seed mean)")
    ax.axhline(100.0, color="#222", linestyle="--", linewidth=0.8)
    ax.set_xlabel("GPU Measurement Budget B (# kernels benchmarked)")
    ax.set_ylabel("Mean % of Exhaustive Oracle Performance")
    ax.set_ylim(60, 103.5)
    ax.set_xticks(bs)
    ax.set_title("(b) Search Quality Convergence to Oracle (4 TL + 4 TR Workloads)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.4)

    # (c) Real Wall-Clock Tuning Time: Exhaustive vs LayPipe (B=8, B=12)
    ax = axes[1, 0]
    xw = np.arange(len(comb))
    w = 0.27
    ex_s = [r["exhaustive_total_s"] for _, r in comb]
    b8_s = [r["convergence"]["8"]["laypipe_full"]["wall_s"] for _, r in comb]
    b12_s = [r["convergence"]["12"]["laypipe_full"]["wall_s"] for _, r in comb]
    ax.bar(xw - w, ex_s, width=w, color="#95A5A6", edgecolor="#444", label="Exhaustive Grid (Oracle)")
    ax.bar(xw, b12_s, width=w, color="#5B8EC9", edgecolor="#2B4C7E", label="LayPipe Full (B=12)")
    ax.bar(xw + w, b8_s, width=w, color="#1B9E77", edgecolor="#143D2B", label="LayPipe Full (B=8)")
    ax.set_yscale("log")
    for i in range(len(comb)):
        sp = ex_s[i] / max(0.01, b8_s[i])
        ax.text(xw[i] - w, ex_s[i] * 1.15, f"{sp:.0f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0B2B1E")
    ax.set_xticks(xw)
    ax.set_xticklabels([lbl for lbl, _ in comb], rotation=24, ha="right", fontsize=7.6)
    ax.set_ylabel("Real Wall-Clock Tuning Time (s, log)")
    ax.set_ylim(0.1, max(ex_s) * 8.0)
    ax.set_title("(c) End-to-End Real Wall-Clock Tuning Time (Speedup Badge = B=8)")
    ax.grid(axis="y", which="both")
    ax.legend(loc="upper right", fontsize=7.8)

    # (d) Reuse-R Piecewise Lower-Envelope Amortization Curves J(R) / Native
    ax = axes[1, 1]
    r_picks = []
    for tag_p, rows, sub, col in [
        ("TR Marlin W8A16", tr_t, "Marlin W8A16", "#D95F02"),
        ("TR Llama3-70B", tr_t, "Llama3-70B", "#E67E22"),
        ("TR SwiGLU W8A16", tr_t, "SwiGLU", "#C0392B"),
        ("TL Marlin W8A16", tl_t, "Marlin W8A16", "#1B9E77"),
        ("TL SwiGLU W8A16", tl_t, "SwiGLU", "#2E86C1"),
        ("TL Marlin W4A16", tl_t, "W4A16", "#8E44AD"),
    ]:
        rec = next((r for r in rows if sub in r["name"]), None)
        if rec is not None and len(rec["r_segments"]) >= 2:
            r_picks.append((tag_p, rec, col))

    R_dense = np.logspace(0, 3, 250)
    for lbl, rec, col in r_picks:
        nat = rec["native_best_ms"]
        segs = rec["r_segments"]
        y_env = np.minimum.reduce([s["t_call_ms"] + s["t_prep_ms"] / R_dense for s in segs]) / nat
        repack_seg = max(segs, key=lambda s: s["t_prep_ms"])
        y_rep = (repack_seg["t_call_ms"] + repack_seg["t_prep_ms"] / R_dense) / nat
        knots = [s["r_hi"] for s in segs[:-1] if s["r_hi"] is not None]
        k_str = "/".join(f"{k:.1f}" for k in knots)
        ax.plot(R_dense, y_env, "-", color=col, linewidth=2.0, label=f"{lbl} (R*={k_str})")
        ax.plot(R_dense, y_rep, ":", color=col, linewidth=0.95, alpha=0.50)
        for s in segs[:-1]:
            r_star = s["r_hi"]
            if r_star is not None and 1 <= r_star <= 1000:
                y_star = (s["t_call_ms"] + s["t_prep_ms"] / r_star) / nat
                ax.scatter([r_star], [y_star], color=col, edgecolor="black", s=34, zorder=5)

    ax.axhline(1.0, color="#444", linestyle="--", linewidth=0.9, label="Native-Best Baseline (1.00)")
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0.68, 1.32)
    ax.set_xlabel("Static Weight Reuse Factor R (calls per repack, log scale)")
    ax.set_ylabel("Amortized Latency J(R) / Native-Best (lower is better)")
    ax.set_title("(d) Reuse-R Piecewise Lower Envelope & Exact R* Crossovers (dots)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle("Tuning Effectiveness, Wall-Clock Efficiency & Reuse-R Dispatch on A100-SXM4-80GB", fontsize=12.5, fontweight="bold", y=0.975)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/A100")
    ap.add_argument("--out-dir", default="results/A100/figures")
    ap.add_argument("--artifact-dir", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tl_e1 = load_json(os.path.join(args.results_dir, "exp1_tl_p1.json")) + load_json(os.path.join(args.results_dir, "exp1_tl_p2.json"))
    tr_e1 = load_json(os.path.join(args.results_dir, "exp1_tr_p1.json")) + load_json(os.path.join(args.results_dir, "exp1_tr_p2.json"))
    tl_e2 = _merge_tl_exp2(args.results_dir)
    tr_e2 = load_json(os.path.join(args.results_dir, "exp2_tr_ablation.json"))
    tl_e3 = load_json(os.path.join(args.results_dir, "exp3_tl_tuning.json"))
    tr_e3 = load_json(os.path.join(args.results_dir, "exp3_tr_tuning.json"))

    figs = [
        ("fig1_e2e_speedup.png", lambda p: plot_fig1(tl_e1, tr_e1, p)),
        ("fig2_ptx_attribution.png", lambda p: plot_fig2(tl_e1, tr_e1, p)),
        ("fig3_joint_ablation.png", lambda p: plot_fig3(tl_e2, tr_e2, p)),
        ("fig4_tuning_efficiency.png", lambda p: plot_fig4(tl_e3, tr_e3, p)),
    ]
    for fname, fn in figs:
        dst = os.path.join(args.out_dir, fname)
        fn(dst)
        if args.artifact_dir:
            os.makedirs(args.artifact_dir, exist_ok=True)
            shutil.copy2(dst, os.path.join(args.artifact_dir, fname))


if __name__ == "__main__":
    main()
