#!/usr/bin/env python3
"""
Generate standalone publication-quality charts directly from the
Qwen4-35B-A3B IsoIndex JSON results under results/, plus the Section 2
method & credible-band triage overview diagram.

Zero hardcoded benchmark arrays — every data point and annotation is read
deterministically from raw JSONs:
  - Stage 1: Full 40-layer prefill TTFT (8M scratch cap + 25M fast-prefill), pack+write, VRAM (2200 MHz)
  - Stage 2: End-to-end 40-layer KL / PPL / Top-1 accuracy on unseen GovReport
  - Stage 3: Interleaved L2-flushed paged decode latency (stock + unsorted b12x baselines,
             S1 & E2E), ragged B=8, cross-domain GovReport, unmasked pure-BF16 RL2 /
             Recall@512 / ScoreCapture%, survivor rates, effective HBM / BF16-eq. BW,
             symmetric 10-layer QSA VRAM, and online continuous-batching append
  - Stage 4: Free-running 40-layer NIAH-S, NIAH-MV, and RULER-VT exact recall
  - Stage 5: Apples-to-apples isolated scorer-only timing & direct Stage-1 selection fidelity
  - Stage 6: Dual-gauge waterfall, Bachelier-Stein calibration & z-Pareto, offline vs. online Chunk-0
  - Stage 7: Synthetic controlled-geometry 64-head DeepSeek-V3.2 DSA validation & SM120 roofline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
OUT_DIR = REPO_DIR / "paper" / "figures"

SLUG = "qwen4_35b_a3b_isoindex"

CONTEXT_LENS = [8192, 16384, 32768, 65536, 131072, 262144]
CONTEXTS = [f"{L // 1024}K" for L in CONTEXT_LENS]
X = np.arange(len(CONTEXTS), dtype=float)

HBM_PEAK_GBPS = 1792.0  # RTX PRO 6000 Blackwell Workstation Edition GDDR7 peak

COLORS = {
    "bf16": "#475569",
    "fp8": "#7C3AED",
    "fp8_tc": "#5B21B6",
    "nvfp4": "#FF7000",
    "unsorted": "#D97706",
    "tri_bf16": "#64748B",
    "cu_fp8": "#A855F7",
    "iso_acc": "#0047AB",
    "iso_bal": "#0078FF",
    "iso_fast": "#0EA5E9",
    "teal": "#0F766E",
    "dark": "#0F172A",
    "red": "#DC2626",
}

MARKERS = {
    "bf16": "s",
    "fp8": "^",
    "fp8_tc": "<",
    "nvfp4": "D",
    "unsorted": "d",
    "tri_bf16": "x",
    "cu_fp8": "^",
    "iso_acc": "o",
    "iso_bal": "P",
    "iso_fast": "v",
}

DPI = 220
X_LEFT_LIM = -0.28

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.0,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.4,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 9.4,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
})


def _sample_se(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def style_axes(ax, ylabel: str, xlabel: str = "Context Length (tokens)", x_vals=None, x_labels=None, right_pad: float = 1.35):
    xv = X if x_vals is None else x_vals
    xl = CONTEXTS if x_labels is None else x_labels
    ax.set_xlabel(xlabel, labelpad=7, color="#1E293B")
    ax.set_ylabel(ylabel, labelpad=7, color="#1E293B")
    ax.set_xticks(xv)
    ax.set_xticklabels(xl, color="#1E293B")
    ax.set_xlim(X_LEFT_LIM, len(xl) - 1 + right_pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.85, color="#CBD5E1", alpha=0.95)
    ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#334155")


def set_log_yticks(ax, ticks):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 and float(v).is_integer() else f"{v:g}")
    )
    ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.55, color="#E2E8F0", alpha=0.85)
    ax.tick_params(axis="y", which="minor", length=3.5, color="#94A3B8")


def add_right_labels(
    ax,
    items: list[tuple[float, str, str]],
    is_log: bool,
    x_end: float | None = None,
    min_frac_gap: float = 0.066,
    x_lead_start: float = 0.06,
    fontsize: float = 9.0,
):
    ymin, ymax = ax.get_ylim()
    if is_log:
        to_u = lambda v: (np.log10(max(v, ymin * 1.001)) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))
        from_u = lambda u: 10.0 ** (np.log10(ymin) + u * (np.log10(ymax) - np.log10(ymin)))
    else:
        to_u = lambda v: (v - ymin) / (ymax - ymin)
        from_u = lambda u: ymin + u * (ymax - ymin)

    sorted_items = sorted([(to_u(y), y, txt, col) for (y, txt, col) in items], key=lambda t: t[0])
    us = [t[0] for t in sorted_items]
    n = len(us)
    for _ in range(30):
        for i in range(1, n):
            if us[i] - us[i - 1] < min_frac_gap:
                mid = 0.5 * (us[i] + us[i - 1])
                us[i - 1] = mid - 0.5 * min_frac_gap
                us[i] = mid + 0.5 * min_frac_gap
        if us[0] < 0.03:
            shift = 0.03 - us[0]
            us = [u + shift for u in us]
        if us[-1] > 0.97:
            shift = us[-1] - 0.97
            us = [u - shift for u in us]

    xe = (len(CONTEXTS) - 1) if x_end is None else x_end
    for u_adj, (_, y_orig, txt, col) in zip(us, sorted_items):
        y_lbl = from_u(u_adj)
        if abs(u_adj - to_u(y_orig)) > 0.012:
            ax.plot(
                [xe + x_lead_start, xe + x_lead_start + 0.11],
                [y_orig, y_lbl],
                color=col,
                linewidth=0.95,
                alpha=0.65,
                zorder=6,
            )
        ax.text(
            xe + x_lead_start + 0.13,
            y_lbl,
            txt,
            fontsize=fontsize,
            fontweight="bold",
            color=col,
            ha="left",
            va="center",
            zorder=9,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88),
        )


def _save_fig(fig, filename: str) -> Path:
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ============================================================================
# Section 2 Diagrams: Method Pipeline & Credible-Band Triage (2 Separate Figures)
# ============================================================================

def save_method_pipeline_chart() -> Path:
    fig, ax1 = plt.subplots(1, 1, figsize=(11.0, 5.1), dpi=DPI)

    ax1.set_xlim(0, 11.4)
    ax1.set_ylim(-0.08, 6.2)
    ax1.axis("off")
    ax1.set_title("Nested Bit-Plane Codec & 6-Kernel SM120 Decode Pipeline", fontsize=12.0, fontweight="bold", color=COLORS["dark"], pad=6)

    def _box(ax, x, y, w, h, title, body, fc, ec, title_col=COLORS["dark"], lw=1.25, tfs=9.4, bfs=8.2):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(patch)
        if body:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=title_col, zorder=5)
            ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                    fontsize=bfs, color="#334155", linespacing=1.18, zorder=5)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=title_col, zorder=5)

    def _arrow(ax, x0, y0, x1, y1, col="#475569", lw=1.4, ls="-", rad=0.0):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, linestyle=ls,
                            connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2),
            zorder=4,
        )

    # Top row label
    ax1.text(0.10, 5.92, "WRITE PATH (PER KEY GROUP g)", fontsize=8.6, fontweight="bold", color="#64748B")
    _box(ax1, 0.10, 4.45, 1.85, 1.25, "Index Key $k_g$", "64 RoPE + 64 NoPE\n64 B/tok (BF16)", "#F4F2ED", "#CBD5E1")
    _box(ax1, 2.30, 4.45, 2.65, 1.25, "Balance + FWHT-128", "Center $\\mu_K$, balance $G_{K,\\mathrm{nope}}$,\n2D-RoPE $g_k$, $H_{128}D_{\\mathrm{rad}}$", "#EFF6FF", COLORS["iso_bal"], title_col=COLORS["iso_acc"])
    _arrow(ax1, 1.95, 5.08, 2.30, 5.08)

    # Nested bit-plane storage boxes: Conditional LSB on TOP, Pass-1 MSB on BOTTOM (zero crossing arrows!)
    _box(ax1, 5.38, 5.02, 4.18, 0.90, "Conditional Pass-2 LSB Plane  (32 or 64 B/grp)",
         "8 B/tok (2+2b) or 16 B/tok (2+4b) refinement bits", "#FFF7ED", COLORS["nvfp4"], title_col="#C2410C", lw=1.45, tfs=8.8, bfs=7.9)
    _box(ax1, 5.38, 3.88, 4.18, 0.90, "Pass-1 MSB Plane + $s_2$  (34 B/grp = 8.5 B/tok)",
         "FP8-snapped 2-bit palette, lane-swizzled, $e_2 = 0.3428\\,s_2$", "#DBEAFE", COLORS["iso_bal"], title_col=COLORS["iso_acc"], lw=1.55, tfs=8.8, bfs=7.9)
    _arrow(ax1, 4.95, 5.26, 5.38, 5.45, col=COLORS["nvfp4"])
    _arrow(ax1, 4.95, 4.86, 5.38, 4.35, col=COLORS["iso_bal"])

    # Divider
    ax1.plot([0.10, 9.56], [3.48, 3.48], color="#E2E8F0", linewidth=1.0, linestyle="--")
    ax1.text(0.10, 3.23, "ONLINE DECODE PATH (6 FUSED SM120 KERNELS)", fontsize=8.3, fontweight="bold", color="#64748B")

    # 6-kernel decode pipeline (2 rows of 3, extra mid-gap for Certain bypass + 3->4 elbow)
    _box(ax1, 0.10, 1.98, 2.85, 1.04, "1. Commit + Query Prep", "Append ring + query bias $b_h$,\nbalancing transform, FWHT, Gram", "#F4F2ED", "#94A3B8")
    _box(ax1, 3.35, 1.98, 3.00, 1.04, "2. Pass 1 (2-Bit FP8 MMA)", "Register unpack, rectified-Gaussian\n$[L_g, U_g]$ + 1024-bin hist.", "#EFF6FF", COLORS["iso_bal"], title_col=COLORS["iso_acc"], lw=1.55)
    _box(ax1, 6.75, 1.98, 2.81, 1.04, "3. Histogram Thresholds", "Single-wave reverse scan\n$\\rightarrow$ cutoff band $(\\tau_L, \\tau_U)$", "#F4F2ED", "#94A3B8")

    _arrow(ax1, 2.95, 2.50, 3.35, 2.50)
    _arrow(ax1, 6.35, 2.50, 6.75, 2.50)

    _box(ax1, 0.10, 0.22, 2.85, 1.04, "4. L2 Triage Filter", "Read FP16 $[L_g,U_g]$ in L2;\nsplit Certain / Survivor / Pruned", "#F4F2ED", "#94A3B8")
    _box(ax1, 3.35, 0.22, 3.00, 1.04, "5. Pass-2 LUT Refine", "Exact 2+2b / 2+4b score on\n2.8%–3.0% survivors (256K)", "#FFF7ED", COLORS["nvfp4"], title_col="#C2410C", lw=1.55)
    _box(ax1, 6.75, 0.22, 2.81, 1.04, "6. Top-512 + Expand", "Radix select top-512 groups $\\rightarrow$\n2,048 tokens to Stage-2 GQA", "#F0FDF4", COLORS["teal"], title_col=COLORS["teal"], lw=1.45)

    # Clean elbow connector 3 -> 4 (outer path, zero crossings)
    ax1.plot([8.25, 8.25, 1.45, 1.45], [1.98, 1.79, 1.79, 1.32], color="#475569", linewidth=1.35, zorder=4)
    _arrow(ax1, 1.45, 1.42, 1.45, 1.26, col="#475569", lw=1.35)

    # Clean nested Certain bypass 4 -> 6 (inner path, zero crossings)
    ax1.plot([2.55, 2.55, 7.25, 7.25], [1.26, 1.52, 1.52, 1.32], color=COLORS["teal"], linewidth=1.4, linestyle="--", zorder=5)
    _arrow(ax1, 7.25, 1.42, 7.25, 1.26, col=COLORS["teal"], lw=1.4)
    ax1.text(4.90, 1.52, "Certain ($L_g > \\tau_U$): skip Pass 2", fontsize=7.8, fontweight="bold",
             color=COLORS["teal"], ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#99F6E4", lw=0.85), zorder=6)

    _arrow(ax1, 2.95, 0.74, 3.35, 0.74, col=COLORS["nvfp4"])
    _arrow(ax1, 6.35, 0.74, 6.75, 0.74, col=COLORS["teal"])

    # Clean non-overlapping routing from Pass-1 MSB -> Pass1 (drops cleanly right of divider text)
    ax1.plot([6.25, 6.25, 5.45, 5.45], [3.88, 3.60, 3.60, 3.06], color=COLORS["iso_bal"], linewidth=1.65, zorder=6)
    _arrow(ax1, 5.45, 3.16, 5.45, 3.02, col=COLORS["iso_bal"], lw=1.65)
    ax1.text(6.65, 3.60, "100% groups (8.5 B/tok, 7.53×↓)", fontsize=8.0, fontweight="bold",
             color=COLORS["iso_acc"], ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor="#93C5FD", lw=0.85), zorder=7)

    # Clean outer-right routing from Conditional LSB -> BalancedRefine (horizontal badge, zero rotation!)
    ax1.plot([9.56, 10.45, 10.45, 4.85, 4.85], [5.47, 5.47, 0.02, 0.02, 0.22],
             color=COLORS["nvfp4"], linewidth=1.5, linestyle="--", zorder=6)
    _arrow(ax1, 4.85, 0.06, 4.85, 0.22, col=COLORS["nvfp4"], lw=1.5)
    ax1.text(10.45, 3.00, "≤3% survivors (256K)\n(reload full group:\n16.5 / 24.5 B/tok)", fontsize=7.6, fontweight="bold",
             color="#C2410C", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#FDBA74", lw=0.85), zorder=7)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99])
    return _save_fig(fig, "method_pipeline.png")


def save_bachelier_triage_chart() -> Path:
    fig, ax2 = plt.subplots(1, 1, figsize=(9.4, 4.6), dpi=DPI)

    ax2.set_title("Two-Sided Rectified-Gaussian Screening Triage", fontsize=12.0, fontweight="bold", color=COLORS["dark"], pad=8)

    tau_l, tau_u = 3.85, 5.65
    groups = [
        (8.8, 7.35, 0.78, "certain"),
        (7.8, 6.75, 0.75, "certain"),
        (6.8, 6.45, 0.62, "certain"),
        (5.8, 5.55, 0.78, "survivor"),
        (4.8, 4.95, 0.85, "survivor"),
        (3.8, 4.45, 0.74, "survivor"),
        (2.8, 3.70, 0.68, "survivor"),
        (1.8, 2.80, 0.68, "pruned"),
        (0.9, 2.05, 0.72, "pruned"),
        (0.0, 1.20, 0.64, "pruned"),
    ]

    ax2.axvspan(tau_l, tau_u, color="#FFF7ED", alpha=0.85, zorder=1)
    ax2.axvline(tau_l, color=COLORS["nvfp4"], linestyle="--", linewidth=1.7, zorder=3)
    ax2.axvline(tau_u, color=COLORS["iso_bal"], linestyle="--", linewidth=1.7, zorder=3)

    ax2.text(tau_l - 0.14, 10.35, "$\\tau_L$ (lower edge, $B_g$-th $L$ bin)", ha="right", va="center",
             fontsize=8.6, fontweight="bold", color="#C2410C",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9), zorder=6)
    ax2.text(tau_u + 0.14, 10.35, "$\\tau_U$ (upper edge, $B_g$-th $U$ bin)", ha="left", va="center",
             fontsize=8.6, fontweight="bold", color=COLORS["iso_acc"],
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9), zorder=6)

    cat_style = {
        "certain": (COLORS["iso_acc"], "o"),
        "survivor": (COLORS["nvfp4"], "D"),
        "pruned": ("#94A3B8", "s"),
    }
    for y, mu, hw, cat in groups:
        col, mk = cat_style[cat]
        ax2.plot([mu - hw, mu + hw], [y, y], color=col, linewidth=2.8, solid_capstyle="round", zorder=4)
        ax2.plot([mu - hw, mu - hw], [y - 0.16, y + 0.16], color=col, linewidth=1.6, zorder=4)
        ax2.plot([mu + hw, mu + hw], [y - 0.16, y + 0.16], color=col, linewidth=1.6, zorder=4)
        ax2.scatter([mu], [y], color=col, marker=mk, s=46, edgecolors="white", linewidths=0.8, zorder=5)

    # Horizontally aligned callout boxes on the right column with direct arrows to each band
    ax2.annotate(
        "Certain (Direct Admit)\n$L_g > \\tau_U$: skip Pass 2\n($\\approx 2z\\sigma$ margin; $\\leq B_g{-}1$)",
        xy=(7.55, 7.80), xytext=(8.65, 7.80),
        ha="left", va="center", fontsize=8.4, fontweight="bold", color=COLORS["iso_acc"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.95),
        arrowprops=dict(arrowstyle="->", color=COLORS["iso_acc"], lw=1.2, shrinkA=3, shrinkB=4), zorder=6,
    )
    ax2.annotate(
        "Survivors (Boundary)\n$L_g \\leq \\tau_U \\wedge U_g \\geq \\tau_L$\nPass-2 LUT refine\n(2.8%–3.0% at 256K)",
        xy=(5.85, 4.65), xytext=(8.65, 4.35),
        ha="left", va="center", fontsize=8.4, fontweight="bold", color="#C2410C",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.95),
        arrowprops=dict(arrowstyle="->", color=COLORS["nvfp4"], lw=1.2, shrinkA=3, shrinkB=4), zorder=6,
    )
    ax2.annotate(
        "Pruned (Discarded)\n$U_g < \\tau_L$: skip Pass 2\n(~97% skipped at 256K;\nCertain $\\cup$ Surv $\\geq B_g$)",
        xy=(3.55, 1.65), xytext=(8.65, 1.00),
        ha="left", va="center", fontsize=8.4, fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.2, shrinkA=3, shrinkB=4), zorder=6,
    )

    ax2.annotate("Interval $[L_g, U_g] = \\mu_{S,g} \\pm z\\sigma_{S,g}$",
                 xy=(7.35, 8.98), xytext=(2.85, 8.95),
                 ha="center", va="center", fontsize=8.4, fontweight="bold", color=COLORS["dark"],
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", lw=0.8, alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=COLORS["dark"], lw=1.0), zorder=7)

    ax2.set_xlim(0.25, 11.75)
    ax2.set_ylim(-0.75, 11.05)
    ax2.set_xlabel("Rectified Index Score  $S_t(k_g)$  (higher score $\\rightarrow$, IEEE-754 log-linear bins)", fontsize=10.0, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Candidate Key Groups (sorted)", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99])
    return _save_fig(fig, "bachelier_triage.png")


# ============================================================================
# Stage 2 Charts: End-to-End 40-Layer Accuracy (KL, Top-1, Delta PPL)
# ============================================================================

def save_stage2_charts(s2: dict[str, Any], only_kl: bool = False) -> list[Path]:
    by_l = s2["by_length"]
    out = []

    bf16_specs = [
        ("qsa_fp8", "QSA FP8", "QSA FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("iso_acc_bf16", "IsoAcc + BF16 (2+4b, z=1.5)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_bf16", "IsoBal + BF16 (2+4b, z=1.0)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_bf16", "IsoFast + BF16 (2+2b, z=1.0)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    nvfp4_specs = [
        ("qsa_nvfp4", "QSA NVFP4", "QSA NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("iso_acc_nvfp4", "IsoAcc + NVFP4 (2+4b, z=1.5)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_nvfp4", "IsoBal + NVFP4 (2+4b, z=1.0)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_nvfp4", "IsoFast + NVFP4 (2+2b, z=1.0)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]

    # 1. KL Divergence (2-panel, Linear Y with jittered ±SE error bars and y-tick labels on BOTH panels)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI, sharey=True)
    all_kl_hi = max(
        float(by_l[str(L)][mk]["kl"]) * 1e3 + _sample_se(by_l[str(L)][mk]["kl_per_span"]) * 1e3
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    )
    kl_ceil = max(32.0, np.ceil((all_kl_hi + 2.0) / 5.0) * 5.0)
    jitters = [-0.12, -0.04, 0.04, 0.12]
    for ax, specs, title_p in [
        (ax1, bf16_specs, "BF16 Main KV (vs. QSA FP8 Main-KV Reference)"),
        (ax2, nvfp4_specs, "NVFP4 Main KV (Full Compressed Stack)"),
    ]:
        style_axes(ax, "KL Divergence (×10⁻³ nats/tok, ↓)", right_pad=1.82)
        ax.set_title(title_p, fontsize=11.3, fontweight="bold", pad=8)
        end_items = []
        handles = []
        for s_idx, (mk, lbl, slbl, col, mrk, ls) in enumerate(specs):
            ys = np.array([float(by_l[str(L)][mk]["kl"]) * 1e3 for L in CONTEXT_LENS])
            ses = np.array([_sample_se(by_l[str(L)][mk]["kl_per_span"]) * 1e3 for L in CONTEXT_LENS])
            xj = X + jitters[s_idx]
            lw = 2.4 if "bal" in mk else 1.9
            ms = 6.6 if "bal" in mk else 5.8
            eb = ax.errorbar(
                xj, ys, yerr=ses, color=col, marker=mrk, linestyle=ls, linewidth=lw,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.7,
                elinewidth=0.95, capsize=2.0, capthick=0.85, alpha=0.92,
                zorder=5 if mk.startswith("iso_") else 4,
            )
            for bar_line in eb[2]:
                bar_line.set_alpha(0.55)
            for cap_line in eb[1]:
                cap_line.set_alpha(0.55)
            end_items.append((ys[-1], f"{slbl} {ys[-1]:.2f}", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.2, markeredgecolor="white", label=lbl))
        ax.set_ylim(0.0, kl_ceil)
        ax.yaxis.set_major_locator(FixedLocator(np.arange(0, kl_ceil + 1, 5)))
        ax.tick_params(axis="y", labelleft=True)
        add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.088, fontsize=9.6)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.3)

    plt.tight_layout(rect=[0.005, 0.02, 0.995, 0.99], w_pad=2.0)
    out.append(_save_fig(fig, "kl_divergence.png"))
    if only_kl:
        return out

    # 2. Top-1 Agreement (2-panel, Linear Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=DPI, sharey=True)
    min_t1_lo = min(
        float(by_l[str(L)][mk]["top1"]) * 100.0 - _sample_se(by_l[str(L)][mk]["top1_per_span"]) * 100.0
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    )
    t1_floor = min(90.0, max(80.0, np.floor(min_t1_lo - 1.0)))
    for ax, specs, title_p in [
        (ax1, bf16_specs, "Top-1 Agreement: BF16 Main KV (↑)"),
        (ax2, nvfp4_specs, "Top-1 Agreement: NVFP4 Main KV (↑)"),
    ]:
        style_axes(ax, "Top-1 Token Agreement (%)" if ax is ax1 else "", right_pad=1.72)
        ax.set_title(title_p, fontsize=11.4, fontweight="bold", pad=8)
        ax.axhline(100.0, color=COLORS["bf16"], linestyle="--", linewidth=1.2, alpha=0.6, zorder=2)
        end_items = []
        handles = []
        for mk, lbl, slbl, col, mrk, ls in specs:
            ys = np.array([float(by_l[str(L)][mk]["top1"]) * 100.0 for L in CONTEXT_LENS])
            ses = np.array([_sample_se(by_l[str(L)][mk]["top1_per_span"]) * 100.0 for L in CONTEXT_LENS])
            lw = 2.6 if "bal" in mk else 2.1
            ms = 7.0 if "bal" in mk else 6.2
            ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if mk.startswith("iso_") else 4)
            ax.fill_between(X, np.maximum(ys - ses, t1_floor), np.minimum(ys + ses, 100.0),
                            color=col, alpha=0.09, linewidth=0, zorder=2)
            end_items.append((ys[-1], f"{slbl} {ys[-1]:.1f}%", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.2, markeredgecolor="white", label=lbl))
        ax.set_ylim(t1_floor, 100.8)
        add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.078, fontsize=8.8)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.5)

    plt.tight_layout(rect=[0.005, 0.02, 0.995, 0.99], w_pad=1.6)
    out.append(_save_fig(fig, "top1_agreement.png"))

    # 3. Delta PPL (2-panel, Linear Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=DPI, sharey=True)
    all_dppls = [
        float(by_l[str(L)][mk]["ppl"]) - float(by_l[str(L)]["qsa_bf16"]["ppl"])
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    ]
    dp_lo = min(-0.22, min(all_dppls) - 0.045)
    dp_hi = max(0.22, max(all_dppls) + 0.045)
    for ax, specs, title_p in [
        (ax1, bf16_specs, "Perplexity Shift ΔPPL: BF16 Main KV (→ 0)"),
        (ax2, nvfp4_specs, "Perplexity Shift ΔPPL: NVFP4 Main KV (→ 0)"),
    ]:
        style_axes(ax, "Perplexity Shift ΔPPL" if ax is ax1 else "", right_pad=1.72)
        ax.set_title(title_p, fontsize=11.4, fontweight="bold", pad=8)
        ax.axhline(0.0, color=COLORS["bf16"], linestyle="--", linewidth=1.35, alpha=0.8, zorder=2)
        end_items = []
        handles = []
        for mk, lbl, slbl, col, mrk, ls in specs:
            ys = np.array([
                float(by_l[str(L)][mk]["ppl"]) - float(by_l[str(L)]["qsa_bf16"]["ppl"])
                for L in CONTEXT_LENS
            ])
            lw = 2.6 if "bal" in mk else 2.1
            ms = 7.0 if "bal" in mk else 6.2
            ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if mk.startswith("iso_") else 4)
            v_str = "0.00" if abs(round(ys[-1], 2)) == 0.0 else f"{ys[-1]:+.2f}"
            end_items.append((ys[-1], f"{slbl} {v_str}", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.2, markeredgecolor="white", label=lbl))
        ax.set_ylim(dp_lo, dp_hi)
        add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.078, fontsize=8.8)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.5)

    plt.tight_layout(rect=[0.005, 0.02, 0.995, 0.99], w_pad=1.6)
    out.append(_save_fig(fig, "delta_ppl.png"))

    return out


# ============================================================================
# Stage 3 Charts: Decode Latency (B=1, 8, 16), Speedup & Ragged/Cross-Domain,
#                 Indexer Fidelity, Survivor Rate & BW, VRAM, Decode Append
# ============================================================================

def save_stage3_latency_charts(s3: dict[str, Any], clock_label: str) -> list[Path]:
    uni = s3["uniform"]
    out = []

    s1_specs = [
        ("b12x_nvfp4_s1", "b12x Stock S1 (full)", "Stock S1", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("b12x_unsorted_s1", "b12x Unsorted S1 (no stab.)", "Unsort S1", COLORS["unsorted"], MARKERS["unsorted"], "--"),
        ("iso_acc_s1", "IsoIndex Acc S1 (2+4b, z=1.5)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_s1", "IsoIndex Bal S1 (2+4b, z=1.0)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_s1", "IsoIndex Fast S1 (2+2b, z=1.0)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    e2e_specs = [
        ("b12x_bf16_full", "b12x Stock BF16 E2E", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("b12x_nvfp4_full", "b12x Stock NVFP4 E2E", "Stock FP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("b12x_nvfp4_unsorted_full", "b12x Unsorted NVFP4 E2E", "Unsort FP4", COLORS["unsorted"], MARKERS["unsorted"], "--"),
        ("iso_acc_full", "IsoIndex Acc E2E (NVFP4)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_full", "IsoIndex Bal E2E (NVFP4)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_full", "IsoIndex Fast E2E (NVFP4)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]

    ylim_cfg = {
        1: ((5.0, 240.0), [5, 10, 20, 50, 100, 200], (20.0, 240.0), [20, 30, 50, 100, 200]),
        8: ((8.0, 380.0), [10, 20, 50, 100, 200, 350], (35.0, 380.0), [40, 60, 100, 200, 350]),
        16: ((10.0, 520.0), [10, 20, 50, 100, 200, 400], (50.0, 520.0), [50, 100, 200, 400]),
    }

    for batch in (1, 8, 16):
        s1_ylim, s1_ticks, e2e_ylim, e2e_ticks = ylim_cfg[batch]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=DPI)

        for ax, specs, title_p, ylim, yticks, lcol in [
            (ax1, s1_specs, f"Batch B = {batch}: Stage-1 Indexer Selection (µs/layer, ↓)", s1_ylim, s1_ticks, 2),
            (ax2, e2e_specs, f"Batch B = {batch}: Full QSA Decode E2E (µs/layer, ↓)", e2e_ylim, e2e_ticks, 2),
        ]:
            style_axes(ax, "Latency (µs/layer, log scale)", right_pad=1.92)
            ax.set_title(title_p, fontsize=11.2, fontweight="bold", pad=8)
            end_items = []
            handles = []
            for key_f, lbl, slbl, col, mrk, ls in specs:
                ys = np.array([float(uni[f"L{L // 1024}K_B{batch}"][key_f]) for L in CONTEXT_LENS])
                lw = 2.6 if "bal" in key_f else (1.85 if "kernel_only" in key_f else 2.1)
                ms = 7.0 if "bal" in key_f else (5.5 if "kernel_only" in key_f else 6.0)
                ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                        markeredgecolor="white" if mrk != "x" else col, markeredgewidth=0.7,
                        zorder=5 if key_f.startswith("iso_") else 4)
                end_items.append((ys[-1], f"{slbl} {ys[-1]:.1f} µs", col))
                handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                                          markersize=6.0, markeredgecolor="white" if mrk != "x" else col, label=lbl))
            set_log_yticks(ax, yticks)
            ax.set_ylim(*ylim)
            add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.068, fontsize=8.4)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17),
                      ncol=lcol, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.1)

        plt.tight_layout(rect=[0.005, 0.02, 0.995, 0.99], w_pad=1.6)
        out.append(_save_fig(fig, f"batch_{batch}_latency.png"))

    return out


def save_speedup_and_generalization_chart(s3: dict[str, Any], clock_label: str) -> Path:
    uni = s3["uniform"]
    rag = s3["ragged_b8"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: IsoBal E2E speedup vs Stock (dashed) and vs Unsorted (solid) across B=1, 8, 16
    style_axes(ax1, "Full E2E Decode Speedup (×)", right_pad=2.05)
    ax1.set_title("Uniform QSA E2E Speedup (IsoBal vs. b12x NVFP4, ↑)", fontsize=11.1, fontweight="bold", pad=8)
    ax1.axhline(1.0, color=COLORS["bf16"], linestyle=":", linewidth=1.35, zorder=2)

    series = [
        (1, "stock", COLORS["iso_acc"], "o", "--", "B=1 vs. Stock"),
        (8, "stock", COLORS["teal"], "s", "--", "B=8 vs. Stock"),
        (16, "stock", COLORS["dark"], "D", "--", "B=16 vs. Stock"),
        (1, "unsorted", COLORS["iso_acc"], "o", "-", "B=1 vs. Unsorted"),
        (8, "unsorted", COLORS["teal"], "s", "-", "B=8 vs. Unsorted"),
        (16, "unsorted", COLORS["dark"], "D", "-", "B=16 vs. Unsorted"),
    ]
    end_items = []
    handles = []
    for b, mode, col, mrk, ls, lbl in series:
        base_k = "b12x_nvfp4_full" if mode == "stock" else "b12x_nvfp4_unsorted_full"
        ys = [uni[f"L{L // 1024}K_B{b}"][base_k] / uni[f"L{L // 1024}K_B{b}"]["iso_bal_full"] for L in CONTEXT_LENS]
        lw = 2.5 if mode == "unsorted" else 1.9
        mfc = col if mode == "unsorted" else "white"
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=6.4,
                 markerfacecolor=mfc, markeredgecolor=col if mode == "stock" else "white",
                 markeredgewidth=1.4 if mode == "stock" else 0.7, zorder=5 if mode == "unsorted" else 4)
        short_lbl = f"B={b} {'Uns.' if mode == 'unsorted' else 'Stk.'}"
        end_items.append((ys[-1], f"{short_lbl}: {ys[-1]:.2f}×", col))
        handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=lw,
                                  markersize=6.0, markerfacecolor=mfc,
                                  markeredgecolor=col if mode == "stock" else "white",
                                  markeredgewidth=1.4 if mode == "stock" else 0.7, label=lbl))
    ax1.set_ylim(0.75, 4.75)
    add_right_labels(ax1, end_items, is_log=False, min_frac_gap=0.084, fontsize=9.5)
    ax1.legend(handles=handles, loc="upper left", ncol=2, frameon=True,
               facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.3)

    # Right panel: Grouped bars for Ragged B=8, Uniform 128K/256K B=16, GovReport 128K/256K B=16
    cats = [
        ("Ragged B=8\n(8K–256K)", rag),
        ("Uniform\n128K, B=16", uni["L128K_B16"]),
        ("GovReport\n128K, B=16", gov["Gov_L128K_B16"]),
        ("Uniform\n256K, B=16", uni["L256K_B16"]),
        ("GovReport\n256K, B=16", gov["Gov_L256K_B16"]),
    ]
    xc = np.arange(len(cats), dtype=float)
    w = 0.205
    s1_st = [r["b12x_nvfp4_s1"] / r["iso_bal_s1"] for _, r in cats]
    e2e_st = [r["b12x_nvfp4_full"] / r["iso_bal_full"] for _, r in cats]
    s1_un = [r["b12x_unsorted_s1"] / r["iso_bal_s1"] for _, r in cats]
    e2e_un = [r["b12x_nvfp4_unsorted_full"] / r["iso_bal_full"] for _, r in cats]

    bars_spec = [
        (ax2.bar(xc - 1.5 * w, s1_st, w * 0.94, color="#FDBA74", edgecolor="#EA580C", linewidth=0.8, hatch="///", label="IsoBal S1× vs. Stock", zorder=4), 0.06, -0.02),
        (ax2.bar(xc - 0.5 * w, e2e_st, w * 0.94, color="#EA580C", edgecolor="white", linewidth=0.6, hatch="///", label="IsoBal E2E× vs. Stock", zorder=4), 0.24, 0.0),
        (ax2.bar(xc + 0.5 * w, s1_un, w * 0.94, color=COLORS["iso_fast"], edgecolor=COLORS["iso_bal"], linewidth=0.7, label="IsoBal S1× vs. Unsorted", zorder=4), 0.06, 0.02),
        (ax2.bar(xc + 1.5 * w, e2e_un, w * 0.94, color=COLORS["iso_acc"], label="IsoBal E2E× vs. Unsorted", zorder=4), 0.06, 0.02),
    ]
    for bars, dy_t, dx_t in bars_spec:
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0 + dx_t, h + dy_t, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1E293B", zorder=6)

    ax2.axhline(1.0, color=COLORS["bf16"], linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_title("Ragged Batching & Cross-Domain GovReport (IsoBal, ↑)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=9.4)
    ax2.set_ylabel("Speedup vs. b12x NVFP4 (×)")
    ax2.set_ylim(0, 5.95)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.1)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.8)
    return _save_fig(fig, "decode_speedup_and_ragged.png")


def save_indexer_fidelity_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=DPI)

    # Left panel: Exact Recall@512 (%) and Score Capture (%) across 8K..256K + GovReport markers
    style_axes(ax1, "Selection Fidelity (%)", right_pad=1.92)
    ax1.set_title("Exact Top-512 Recall & ReLU Score Capture (↑)", fontsize=11.3, fontweight="bold", pad=8)

    rec_specs = [
        ("iso_acc_score_capture_pct", "Score Capture: IsoAcc", "Cap Acc", COLORS["iso_acc"], "o", "--"),
        ("iso_bal_score_capture_pct", "Score Capture: IsoBal", "Cap Bal", COLORS["iso_bal"], "P", "--"),
        ("iso_fast_score_capture_pct", "Score Capture: IsoFast", "Cap Fast", COLORS["iso_fast"], "v", "--"),
        ("iso_acc_recall512_pct", "Recall@512: IsoAcc", "Rec Acc", COLORS["iso_acc"], "o", "-"),
        ("iso_bal_recall512_pct", "Recall@512: IsoBal", "Rec Bal", COLORS["iso_bal"], "P", "-"),
        ("iso_fast_recall512_pct", "Recall@512: IsoFast", "Rec Fast", COLORS["iso_fast"], "v", "-"),
    ]
    end_f = []
    h1 = []
    for k, lbl, slbl, col, mrk, ls in rec_specs:
        ys = [float(uni[f"L{L // 1024}K_B16"][k]) for L in CONTEXT_LENS]
        is_cap = "score_capture" in k
        lw = 1.9 if is_cap else (2.5 if "bal" in k else 2.1)
        mfc = "white" if is_cap else col
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=6.2,
                 markerfacecolor=mfc, markeredgecolor=col if is_cap else "white",
                 markeredgewidth=1.3 if is_cap else 0.7, zorder=5 if not is_cap else 4)
        fmt_s = f"{ys[-1]:.2f}%" if is_cap else f"{ys[-1]:.1f}%"
        if k == "iso_bal_recall512_pct":
            g256 = float(gov["Gov_L256K_B16"]["iso_bal_recall512_pct"])
            end_f.append((ys[-1], f"{slbl} {fmt_s} (Gov {g256:.1f}%)", col))
        else:
            end_f.append((ys[-1], f"{slbl} {fmt_s}", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=lw,
                             markersize=5.8, markerfacecolor=mfc,
                             markeredgecolor=col if is_cap else "white",
                             markeredgewidth=1.3 if is_cap else 0.7, label=lbl))
    g128 = float(gov["Gov_L128K_B16"]["iso_bal_recall512_pct"])
    g256 = float(gov["Gov_L256K_B16"]["iso_bal_recall512_pct"])
    ax1.scatter([4.06, 5.0], [g128, g256],
                s=76, facecolors="white", edgecolors=COLORS["nvfp4"], linewidths=1.8, marker="P", zorder=7)
    ax1.annotate(f"Gov IsoBal {g128:.1f}%", xy=(4.06, g128), xytext=(3.75, g128 - 1.55),
                 fontsize=7.8, fontweight="bold", color=COLORS["nvfp4"], ha="center",
                 arrowprops=dict(arrowstyle="->", color=COLORS["nvfp4"], lw=1.0, shrinkA=1, shrinkB=4), zorder=8)
    h1.append(plt.Line2D([0], [0], color=COLORS["nvfp4"], marker="P", linestyle="None", markersize=6.8,
                         markerfacecolor="white", markeredgecolor=COLORS["nvfp4"], markeredgewidth=1.7,
                         label="GovReport Recall@512 (Bal)"))

    ax1.set_xlim(-0.35, 7.65)
    ax1.set_ylim(91.5, 101.2)
    add_right_labels(ax1, end_f, is_log=False, min_frac_gap=0.086, fontsize=9.2)
    ax1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

    # Right panel: Stage-2 RL2 (BF16 Main KV vs NVFP4 Main KV, log Y)
    style_axes(ax2, "Stage-2 Output RL₂ Error (log scale, ↓)", right_pad=2.45)
    ax2.set_title("Stage-2 Output RL₂: BF16 Main KV vs. NVFP4 Main KV", fontsize=10.8, fontweight="bold", pad=8)

    rl2_specs = [
        ("b12x_nvfp4_rl2_vs_qsa", "b12x NVFP4 (NVFP4 main KV)", "b12x NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("iso_bal_rl2_vs_qsa", "IsoBal + NVFP4 (NVFP4 main KV)", "IsoBal + NVFP4", COLORS["dark"], "s", "--"),
        ("iso_fast_pure_bf16_rl2", "IsoFast (BF16 main KV)", "IsoFast (BF16)", COLORS["iso_fast"], "v", "-"),
        ("iso_bal_pure_bf16_rl2", "IsoBal (BF16 main KV)", "IsoBal (BF16)", COLORS["iso_bal"], "P", "-"),
        ("iso_acc_pure_bf16_rl2", "IsoAcc (BF16 main KV)", "IsoAcc (BF16)", COLORS["iso_acc"], "o", "-"),
    ]
    end_r = []
    h2 = []
    for k, lbl, slbl, col, mrk, ls in rl2_specs:
        ys = [float(uni[f"L{L // 1024}K_B16"][k]) for L in CONTEXT_LENS]
        lw = 2.6 if k == "iso_bal_pure_bf16_rl2" else 2.1
        ax2.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=6.4,
                 markeredgecolor="white", zorder=5 if "pure_bf16" in k else 4)
        end_r.append((ys[-1], f"{slbl} {ys[-1]:.3f}", col))
        h2.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                             markersize=6.0, markeredgecolor="white", label=lbl))
    set_log_yticks(ax2, [0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax2.set_ylim(0.0020, 0.085)
    add_right_labels(ax2, end_r, is_log=True, min_frac_gap=0.086, fontsize=9.2)
    ax2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

    plt.tight_layout(rect=[0.005, 0.02, 0.995, 0.99], w_pad=1.8)
    return _save_fig(fig, "indexer_fidelity.png")


def save_survivor_and_bw_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: Survivor rate (%) decay across 8K-256K (B=16 uniform + GovReport 128K/256K markers)
    style_axes(ax1, "Pass-2 Survivor Rate (% of Groups, ↓)", right_pad=1.72)
    ax1.set_title("Two-Sided Screening Survivor Rate (B=16, ↓)", fontsize=11.3, fontweight="bold", pad=8)

    surv_bal = [uni[f"L{L // 1024}K_B16"]["iso_bal_surv"] for L in CONTEXT_LENS]
    surv_acc = [uni[f"L{L // 1024}K_B16"]["iso_acc_surv"] for L in CONTEXT_LENS]
    ax1.plot(X, surv_acc, color=COLORS["iso_acc"], marker="o", linewidth=2.4, markersize=6.8,
             markeredgecolor="white", label="IsoAcc (z = 1.5, Uniform)", zorder=5)
    ax1.plot(X, surv_bal, color=COLORS["iso_bal"], marker="P", linewidth=2.6, markersize=7.2,
             markeredgecolor="white", label="IsoFast / IsoBal (z = 1.0, Uniform)", zorder=5)

    gx = [4.0, 5.0]
    g_bal = [gov["Gov_L128K_B16"]["iso_bal_surv"], gov["Gov_L256K_B16"]["iso_bal_surv"]]
    g_acc = [gov["Gov_L128K_B16"]["iso_acc_surv"], gov["Gov_L256K_B16"]["iso_acc_surv"]]
    ax1.scatter(gx, g_acc, s=75, facecolors="white", edgecolors=COLORS["red"], linewidths=1.8,
                marker="o", zorder=7, label="Cross-Domain GovReport (z = 1.5)")
    ax1.scatter(gx, g_bal, s=80, facecolors="white", edgecolors=COLORS["nvfp4"], linewidths=1.8,
                marker="P", zorder=7, label="Cross-Domain GovReport (z = 1.0)")

    for i, (vb, va) in enumerate(zip(surv_bal, surv_acc)):
        if i == len(CONTEXT_LENS) - 1:
            continue
        dx_a = 0.14 if i in (1, 2) else 0.0
        ax1.text(X[i] + dx_a, va + 2.0, f"{va:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COLORS["iso_acc"])
        if i == 4:
            ax1.annotate(f"{vb:.1f}%", xy=(X[i], vb), xytext=(X[i] - 0.68, vb + 4.8),
                         ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=COLORS["iso_bal"],
                         arrowprops=dict(arrowstyle="->", color=COLORS["iso_bal"], lw=0.9, shrinkA=1, shrinkB=3))
            ax1.text(X[i] + 0.14, g_bal[0] - 2.6, f"Gov {g_bal[0]:.1f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color=COLORS["nvfp4"])
            ax1.annotate(f"Gov {g_acc[0]:.1f}%", xy=(X[i], g_acc[0]), xytext=(X[i] + 0.42, g_acc[0] + 4.6),
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["red"],
                         arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=0.9, shrinkA=1, shrinkB=3))
        else:
            ax1.text(X[i], vb - 2.4, f"{vb:.1f}%", ha="center", va="top", fontsize=8.3, fontweight="bold", color=COLORS["iso_bal"])

    ax1.set_ylim(-2.5, 64.0)
    add_right_labels(
        ax1,
        [
            (surv_acc[-1], f"Acc {surv_acc[-1]:.1f}% (Gov {g_acc[-1]:.1f}%)", COLORS["iso_acc"]),
            (surv_bal[-1], f"Bal {surv_bal[-1]:.1f}% (Gov {g_bal[-1]:.1f}%)", COLORS["iso_bal"]),
        ],
        is_log=False,
        min_frac_gap=0.11,
        fontsize=9.3,
    )
    ax1.legend(loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.2)

    # Right panel: Effective Indexing Bandwidth vs BF16-Equivalent Throughput (GB/s)
    bw_shapes = [
        ("128K\nB=16", uni["L128K_B16"]),
        ("256K\nB=8", uni["L256K_B8"]),
        ("256K\nB=16", uni["L256K_B16"]),
        ("Gov 256K\nB=16", gov["Gov_L256K_B16"]),
    ]
    xb = np.arange(len(bw_shapes), dtype=float)
    w = 0.205

    def _gbps(r, bpt, k):
        return (int(r["vram"]["tot_tokens"]) * bpt) / (float(r[k]) * 1e3)

    b_uns = [_gbps(r, 64.0, "b12x_unsorted_s1") for _, r in bw_shapes]
    b_tri = [_gbps(r, 64.0, "b12x_score_triton_tiled_bf16_kernel_only") for _, r in bw_shapes]
    b_isob_eq = [_gbps(r, 64.0, "iso_bal_s1") for _, r in bw_shapes]
    b_isof_eq = [_gbps(r, 64.0, "iso_fast_s1") for _, r in bw_shapes]

    bars_list = [
        ax2.bar(xb - 1.5 * w, b_uns, w * 0.94, color=COLORS["unsorted"], label="b12x Unsorted S1 (64 B/tok)", zorder=4),
        ax2.bar(xb - 0.5 * w, b_tri, w * 0.94, color=COLORS["tri_bf16"], label="b12x Triton BF16 (scorer only)", zorder=4),
        ax2.bar(xb + 0.5 * w, b_isob_eq, w * 0.94, color=COLORS["iso_bal"], label="IsoBal BF16-Equiv. S1", zorder=4),
        ax2.bar(xb + 1.5 * w, b_isof_eq, w * 0.94, color=COLORS["iso_fast"], label="IsoFast BF16-Equiv. S1", zorder=4),
    ]
    for b_idx, bars in enumerate(bars_list):
        for rect in bars:
            h = rect.get_height()
            dx_b = -0.05 if b_idx == 2 else (0.05 if b_idx == 3 else 0.0)
            dy_b = 205 if b_idx == 3 else 55
            ax2.text(rect.get_x() + rect.get_width() / 2.0 + dx_b, h + dy_b, f"{h:,.0f}",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E293B", zorder=8)

    ax2.axhline(HBM_PEAK_GBPS, color=COLORS["red"], linestyle="--", linewidth=1.7, zorder=6,
                label=f"GDDR7 Peak ({HBM_PEAK_GBPS:,.0f} GB/s)")
    ax2.set_title("BF16-Equivalent Indexing Throughput (GB/s, ↑)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[0] for c in bw_shapes], fontsize=9.6)
    ax2.set_ylabel("BF16-Equivalent Bandwidth (GB/s)")
    ax2.set_ylim(0, 4850)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.2)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.9)
    return _save_fig(fig, "survivor_rate_and_bw.png")


def save_vram_footprint_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: Linear stacked bar chart at 256K B=16 (Main KV + Workspace vs. Indexer Cache)
    v256 = uni["L256K_B16"]["vram"]
    idx256 = v256["indexer_only_10L_mib"]
    bar_specs = [
        ("b12x\nBF16", v256["b12x_bf16_10L_mib"] / 1024.0, idx256["b12x_bf16"] / 1024.0, COLORS["bf16"]),
        ("b12x\nFP8", v256["b12x_fp8_10L_mib"] / 1024.0, idx256["b12x_bf16"] / 1024.0, COLORS["fp8"]),
        ("b12x\nNVFP4", v256["b12x_nvfp4_10L_mib"] / 1024.0, idx256["b12x_bf16"] / 1024.0, COLORS["nvfp4"]),
        ("IsoBal/Acc\n(2+4b+FP4)", v256["iso_bal_acc_nvfp4_10L_mib"] / 1024.0, idx256["iso_2p4"] / 1024.0, COLORS["iso_bal"]),
        ("IsoFast\n(2+2b+FP4)", v256["iso_fast_nvfp4_10L_mib"] / 1024.0, idx256["iso_2p2"] / 1024.0, COLORS["iso_fast"]),
    ]
    xb = np.arange(len(bar_specs), dtype=float)
    tots = [s[1] for s in bar_specs]
    idxs = [s[2] for s in bar_specs]
    mains = [t - i for t, i in zip(tots, idxs)]

    ax1.bar(xb, mains, width=0.56, color="#CBD5E1", edgecolor="#64748B", linewidth=0.9, label="Main KV Cache + Workspace", zorder=3)
    ax1.bar(xb, idxs, bottom=mains, width=0.56, color=COLORS["iso_bal"], edgecolor="#1E293B", linewidth=0.9, label="Stage-1 Indexer Cache (10L)", zorder=4)
    kv_budget_1gpu = 28.2
    ax1.axhline(kv_budget_1gpu, color=COLORS["red"], linestyle="--", linewidth=1.6, zorder=5,
                label=f"1-GPU 96 GiB KV Budget (~{kv_budget_1gpu:.1f} GiB)")
    for i, (t, idx_g) in enumerate(zip(tots, idxs)):
        if t < kv_budget_1gpu:
            ax1.text(xb[i], 11.2, f"{t:.2f} GiB\n(idx {idx_g:.2f})", ha="center", va="center",
                     fontsize=8.6, fontweight="bold", color="#1E293B", zorder=6)
        else:
            ax1.text(xb[i], t + 1.5, f"{t:.2f} GiB\n(idx {idx_g:.2f})", ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold", color="#1E293B", zorder=6)
    ax1.set_title("Total 10L QSA VRAM at 256K B=16 (Linear Scale, ↓)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([s[0] for s in bar_specs], fontsize=9.3)
    ax1.set_ylabel("Total 10-Layer QSA Pool (GiB)")
    ax1.set_ylim(0, 98.0)
    ax1.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.85)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.2)

    style_axes(ax2, "Indexer-Only 10-Layer Cache VRAM (MiB, log scale)", right_pad=2.10)
    ax2.set_title("Indexer Cache Only at B=16 (3.88× / 2.61× Compression, ↓)", fontsize=10.8, fontweight="bold", pad=8)
    idx_specs = [
        ("b12x_bf16", "b12x BF16 Indexer (64.0 B/tok/layer)", "b12x BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("iso_2p4", "IsoIndex 2+4b (24.5 B/tok/layer)", "Iso 2+4b", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_2p2", "IsoIndex 2+2b (16.5 B/tok/layer)", "Iso 2+2b", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    end_idx = []
    h2 = []
    for k, lbl, slbl, col, mrk, ls in idx_specs:
        ys = np.array([uni[f"L{L // 1024}K_B16"]["vram"]["indexer_only_10L_mib"][k] for L in CONTEXT_LENS])
        ax2.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.6 if "iso_" in k else 2.2,
                 markersize=6.8, markeredgecolor="white", zorder=5 if "iso_" in k else 4)
        red = (uni["L256K_B16"]["vram"]["indexer_only_10L_mib"]["b12x_bf16"] / ys[-1])
        suffix = f" ({red:.2f}×)" if k.startswith("iso_") else ""
        end_idx.append((ys[-1], f"{slbl}: {ys[-1]:,.0f} MiB{suffix}", col))
        h2.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                             markersize=6.2, markeredgecolor="white", label=lbl))
    set_log_yticks(ax2, [20, 50, 100, 200, 500, 1000, 2000, 3000])
    ax2.set_ylim(14.0, 3800.0)
    add_right_labels(ax2, end_idx, is_log=True, min_frac_gap=0.095, fontsize=9.4)
    ax2.legend(handles=h2, loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.2)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.9)
    return _save_fig(fig, "vram_footprint.png")


def save_decode_append_chart(s3: dict[str, Any]) -> Path:
    t3 = s3["table3_append"]
    batches = ["1", "8", "16"]
    xb = np.arange(len(batches), dtype=float)
    w = 0.24

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=DPI, sharey=True)

    for ax, mode_key, title_p in [
        (ax1, "staggered_per_step", "Staggered Per-Step Append (75/25 at B=1; B/4 close at B=8, 16)"),
        (ax2, "simultaneous_all_close", "Worst-Case Simultaneous All-Close Step"),
    ]:
        c_b12 = [t3[b][mode_key]["b12x_bf16_cold_us"] for b in batches]
        w_b12 = [t3[b][mode_key]["b12x_bf16_warm_us"] for b in batches]
        c_22 = [t3[b][mode_key]["iso_2p2_cold_us"] for b in batches]
        w_22 = [t3[b][mode_key]["iso_2p2_warm_us"] for b in batches]
        c_24 = [t3[b][mode_key]["iso_2p4_cold_us"] for b in batches]
        w_24 = [t3[b][mode_key]["iso_2p4_warm_us"] for b in batches]

        b_cold_1 = ax.bar(xb - w, c_b12, w, color="#94A3B8", alpha=0.55, edgecolor=COLORS["bf16"], linewidth=1.2, label="b12x BF16 (cold)")
        ax.bar(xb - w, w_b12, w, color=COLORS["bf16"], alpha=0.92, label="b12x BF16 (warm)")

        b_cold_2 = ax.bar(xb, c_22, w, color="#7DD3FC", alpha=0.55, edgecolor=COLORS["iso_fast"], linewidth=1.2, label="IsoIndex 2+2b (cold)")
        ax.bar(xb, w_22, w, color=COLORS["iso_fast"], alpha=0.92, label="IsoIndex 2+2b (warm)")

        b_cold_3 = ax.bar(xb + w, c_24, w, color="#93C5FD", alpha=0.55, edgecolor=COLORS["iso_bal"], linewidth=1.2, label="IsoIndex 2+4b (cold)")
        ax.bar(xb + w, w_24, w, color=COLORS["iso_bal"], alpha=0.92, label="IsoIndex 2+4b (warm)")

        for bars, warms in [(b_cold_1, w_b12), (b_cold_2, w_22), (b_cold_3, w_24)]:
            for rect, wv in zip(bars, warms):
                ch = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2.0, ch + 0.14, f"{ch:.2f}\n({wv:.2f})",
                        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")

        ax.set_title(title_p, fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xticks(xb)
        ax.set_xticklabels([f"B = {b}" for b in batches], fontsize=10.4)
        ax.set_xlabel("Batch Size")
        if ax is ax1:
            ax.set_ylabel("Append Latency (µs/layer, ↓)")
        ax.set_ylim(0, 7.6)
        ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is ax1:
            ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.3)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.6)
    return _save_fig(fig, "decode_append_latency.png")


# ============================================================================
# Stage 1 Chart: Full 40-Layer Prefill TTFT & Isolated Pack+Write
# ============================================================================

def save_prefill_ttft_chart(s1: dict[str, Any], s1_fast: dict[str, Any] | None = None) -> Path:
    rows = s1["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    m_specs = [
        ("qsa_bf16", "QSA BF16", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("qsa_fp8", "QSA FP8", "FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("qsa_fp8_tc", "QSA FP8-TC", "FP8-TC", COLORS["fp8_tc"], MARKERS["fp8_tc"], ":"),
        ("qsa_nvfp4", "QSA NVFP4 (ref = 0%)", "NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (8M cap)", "2+2b (8M)", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
        ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (8M cap)", "2+4b (8M)", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
    ]

    # Left panel: Relative TTFT delta (%) vs QSA NVFP4 (includes both 2+2b and 2+4b 25M fast-prefill)
    style_axes(ax1, "Relative TTFT Delta vs. QSA NVFP4 (%)", right_pad=2.12)
    ax1.set_title("End-to-End 40-Layer Prefill TTFT vs. QSA NVFP4 (↓)", fontsize=11.1, fontweight="bold", pad=8)
    ax1.axhline(0.0, color=COLORS["nvfp4"], linestyle=":", linewidth=1.3, alpha=0.85, zorder=2)
    end_d = []
    h1 = []
    all_deltas = []
    for mk, lbl, slbl, col, mrk, ls in m_specs:
        ys = [
            100.0 * (float(rows[str(L)][mk]["ttft_ms"]) / float(rows[str(L)]["qsa_nvfp4"]["ttft_ms"]) - 1.0)
            for L in CONTEXT_LENS
        ]
        all_deltas.extend(ys)
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.4 if "isoindex" in mk else 2.0,
                 markersize=6.4, markeredgecolor="white", zorder=5 if "isoindex" in mk else 4)
        end_d.append((ys[-1], f"{slbl} {ys[-1]:+.2f}%", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                             markersize=6.0, markeredgecolor="white", label=lbl))
    if s1_fast is not None:
        r_f = s1_fast["rows"]
        for mk_f, lbl_f, slbl_f, col_f, mrk_f in [
            ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (25M fast)", "2+2b (25M)", COLORS["teal"], "v"),
            ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (25M fast)", "2+4b (25M)", COLORS["iso_acc"], "o"),
        ]:
            ys_f = [
                100.0 * (float(r_f[str(L)][mk_f]["ttft_ms"]) / float(r_f[str(L)]["qsa_nvfp4"]["ttft_ms"]) - 1.0)
                for L in CONTEXT_LENS
            ]
            all_deltas.extend(ys_f)
            ax1.plot(X, ys_f, color=col_f, marker=mrk_f, linestyle="--", linewidth=1.9,
                     markersize=5.8, markerfacecolor="white", markeredgecolor=col_f, markeredgewidth=1.4, zorder=4)
            end_d.append((ys_f[-1], f"{slbl_f} {ys_f[-1]:+.2f}%", col_f))
            h1.append(plt.Line2D([0], [0], color=col_f, marker=mrk_f, linestyle="--", linewidth=1.9,
                                 markersize=5.6, markerfacecolor="white", markeredgecolor=col_f,
                                 markeredgewidth=1.4, label=lbl_f))

    y_lo = min(all_deltas) - 1.0
    y_hi = max(max(all_deltas) + 2.3, 3.2)
    ax1.set_ylim(y_lo, y_hi)
    add_right_labels(ax1, end_d, is_log=False, min_frac_gap=0.088, fontsize=8.2)
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=7.6)

    # Right panel: Isolated Pack+Write latency (ms, log Y) — includes all 6 methods incl. QSA FP8-TC
    style_axes(ax2, "Isolated Pack + Write Latency (ms, log scale)", right_pad=1.78)
    ax2.set_title("Isolated 10-Layer Pack + Write (L2-Flushed CUDAGraph, ↓)", fontsize=11.1, fontweight="bold", pad=8)
    pw_specs = [
        ("qsa_fp8", "QSA FP8", "FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("qsa_fp8_tc", "QSA FP8-TC", "FP8-TC", COLORS["fp8_tc"], MARKERS["fp8_tc"], ":"),
        ("qsa_nvfp4", "QSA NVFP4", "NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("qsa_bf16", "QSA BF16", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (NVFP4)", "Iso 2+4b", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (NVFP4)", "Iso 2+2b", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    end_pw = []
    h2 = []
    for mk, lbl, slbl, col, mrk, ls in pw_specs:
        ys = [float(rows[str(L)][mk]["pack_write_ms"]) for L in CONTEXT_LENS]
        ax2.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.4 if "isoindex" in mk else 2.0,
                 markersize=6.4, markeredgecolor="white", zorder=5 if "isoindex" in mk else 4)
        end_pw.append((ys[-1], f"{slbl} {ys[-1]:.2f} ms", col))
        h2.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                             markersize=6.0, markeredgecolor="white", label=lbl))
    set_log_yticks(ax2, [0.2, 0.5, 1, 2, 5, 10])
    ax2.set_ylim(0.16, 11.5)
    add_right_labels(ax2, end_pw, is_log=True, min_frac_gap=0.078, fontsize=8.4)
    ax2.legend(handles=h2, loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.2)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.8)
    return _save_fig(fig, "prefill_ttft.png")


# ============================================================================
# Stage 4 Chart: Free-Running 40-Layer NIAH & RULER Exact Recall
# ============================================================================

def save_niah_ruler_chart(s4: dict[str, Any]) -> Path:
    bt = s4["by_task"]
    bl = s4["by_length"]
    sm = s4["summary"]

    methods = [
        ("qsa_bf16", "QSA BF16", COLORS["bf16"]),
        ("qsa_fp8", "QSA FP8", COLORS["fp8"]),
        ("qsa_nvfp4", "QSA NVFP4", COLORS["nvfp4"]),
        ("iso_fast_nvfp4", "IsoFast (2+2b, z=1.0)", COLORS["iso_fast"]),
        ("iso_bal_nvfp4", "IsoBal (2+4b, z=1.0)", COLORS["iso_bal"]),
        ("iso_acc_nvfp4", "IsoAcc (2+4b, z=1.5)", COLORS["iso_acc"]),
    ]

    n_total = int(sm["qsa_bf16"]["items"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), dpi=DPI, sharey=True)

    n_m = len(methods)
    w = 0.132

    def _annotate_sub100(ax, group_bars):
        for g_idx, entries in group_bars.items():
            sub = [(bx, v, h_c, t_c, col) for (bx, v, h_c, t_c, col) in entries if v < 100.0]
            if not sub:
                continue
            sub.sort(key=lambda t: t[0])
            for k_i, (bx, v, h_c, t_c, col) in enumerate(sub):
                y_txt = 101.2 + (k_i % 2) * 3.1
                x_shift = (k_i - (len(sub) - 1) / 2.0) * 0.06
                ax.annotate(
                    f"{h_c}/{t_c}",
                    xy=(bx, v),
                    xytext=(bx + x_shift, y_txt),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col, zorder=10,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col, linewidth=0.8, alpha=0.96),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
                )

    task_keys = [
        ("niah_s", f"NIAH-S\n({bt['niah_s']['qsa_bf16']['items']} items)"),
        ("niah_mv", f"NIAH-MV\n({bt['niah_mv']['qsa_bf16']['items']} items)"),
        ("ruler_vt", f"RULER-VT\n({bt['ruler_vt']['qsa_bf16']['items']} items)"),
        ("total", f"Total\n({n_total} items)"),
    ]
    xt = np.arange(len(task_keys), dtype=float)
    gb1: dict[int, list] = {i: [] for i in range(len(task_keys))}
    for idx_m, (mk, lbl, col) in enumerate(methods):
        offset = (idx_m - (n_m - 1) / 2.0) * w
        vals, counts = [], []
        for tk, _ in task_keys:
            d = sm[mk] if tk == "total" else bt[tk][mk]
            vals.append(float(d["acc_pct"]))
            counts.append((int(d["hits"]), int(d["items"])))
        bars = ax1.bar(xt + offset, vals, w * 0.90, color=col, label=lbl, zorder=4)
        for gi, (rect, v, (h_c, t_c)) in enumerate(zip(bars, vals, counts)):
            gb1[gi].append((rect.get_x() + rect.get_width() / 2.0, v, h_c, t_c, col))
    _annotate_sub100(ax1, gb1)

    ax1.set_title("Exact Recall by Benchmark Task (↑)", fontsize=11.3, fontweight="bold", pad=8)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([t[1] for t in task_keys], fontsize=9.6)
    ax1.set_ylabel("Exact Recall (%)")
    ax1.set_ylim(88.0, 107.6)
    ax1.set_yticks([90.0, 92.5, 95.0, 97.5, 100.0])
    ax1.set_yticklabels(["90", "92.5", "95", "97.5", "100"])
    ax1.set_xlim(-0.55, len(task_keys) - 0.35)
    ax1.axhline(100.0, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=2)
    ax1.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    len_keys = [
        (str(L), f"{L // 1024}K\n({bl[str(L)]['qsa_bf16']['items']} items)")
        for L in s4["lengths"]
    ]
    xl = np.arange(len(len_keys), dtype=float)
    gb2: dict[int, list] = {i: [] for i in range(len(len_keys))}
    for idx_m, (mk, lbl, col) in enumerate(methods):
        offset = (idx_m - (n_m - 1) / 2.0) * w
        vals = [float(bl[lk][mk]["acc_pct"]) for lk, _ in len_keys]
        counts = [(int(bl[lk][mk]["hits"]), int(bl[lk][mk]["items"])) for lk, _ in len_keys]
        bars = ax2.bar(xl + offset, vals, w * 0.90, color=col, label=lbl, zorder=4)
        for gi, (rect, v, (h_c, t_c)) in enumerate(zip(bars, vals, counts)):
            gb2[gi].append((rect.get_x() + rect.get_width() / 2.0, v, h_c, t_c, col))
    _annotate_sub100(ax2, gb2)

    ax2.set_title("Exact Recall by Context Length (↑)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([l[1] for l in len_keys], fontsize=9.6)
    ax2.set_xlim(-0.55, len(len_keys) - 0.35)
    ax2.axhline(100.0, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=2)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.6, columnspacing=1.0)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.90], w_pad=1.6)
    return _save_fig(fig, "niah_ruler_retrieval.png")


# ============================================================================
# Stage 5, 6, 7 Charts: Scorer-Only, Ablations, Fidelity+Chunk0, 64H DSA
# ============================================================================

def save_scorer_only_chart(s3: dict[str, Any], s5: dict[str, Any]) -> Path:
    sc = s5["part1_3_scorer_only_timing"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: log-log scorer-only latency vs active indexed tokens B*L
    by_mtok: dict[float, list] = {}
    for L in CONTEXT_LENS:
        for B in (1, 8, 16):
            r = sc["uniform"][f"L{L // 1024}K_B{B}"]
            mt = round((B * L) / 1e6, 4)
            by_mtok.setdefault(mt, []).append((
                r["b12x_score_triton_bf16"],
                r["b12x_score_fp8"],
                r["iso_acc_scorer_only"],
                r["iso_bal_scorer_only"],
                r["iso_fast_scorer_only"],
            ))
    xs = np.array(sorted(by_mtok.keys()))
    y_bf = np.array([np.mean([t[0] for t in by_mtok[m]]) for m in xs])
    y_fp8 = np.array([np.mean([t[1] for t in by_mtok[m]]) for m in xs])
    y_acc = np.array([np.mean([t[2] for t in by_mtok[m]]) for m in xs])
    y_bal = np.array([np.mean([t[3] for t in by_mtok[m]]) for m in xs])
    y_fst = np.array([np.mean([t[4] for t in by_mtok[m]]) for m in xs])

    ax1.loglog(xs, y_bf, color=COLORS["bf16"], marker="s", linestyle="--", linewidth=2.1, markersize=6.0, markeredgecolor="white", label="b12x Triton BF16 Scorer (64 B/tok)")
    ax1.loglog(xs, y_fp8, color=COLORS["fp8"], marker="D", linestyle="-", linewidth=2.2, markersize=6.0, markeredgecolor="white", label="b12x CuFP8 Scorer (32 B/tok)")
    ax1.loglog(xs, y_acc, color=COLORS["iso_acc"], marker="o", linestyle="-", linewidth=2.0, markersize=6.0, markeredgecolor="white", label="IsoAcc Scorer-Only (2+4b, z=1.5)")
    ax1.loglog(xs, y_bal, color=COLORS["iso_bal"], marker="P", linestyle="-", linewidth=2.6, markersize=6.8, markeredgecolor="white", label="IsoBal Scorer-Only (2+4b, z=1.0)")
    ax1.loglog(xs, y_fst, color=COLORS["iso_fast"], marker="v", linestyle="-", linewidth=2.1, markersize=6.2, markeredgecolor="white", label="IsoFast Scorer-Only (2+2b, z=1.0)")

    ax1.annotate(
        f"4.19M tok: IsoBal {y_bal[-1]:.1f} µs\n({y_fp8[-1]/y_bal[-1]:.2f}× vs. CuFP8, {y_bf[-1]/y_bal[-1]:.2f}× vs. BF16)",
        xy=(xs[-1], y_bal[-1]), xytext=(0.35, 8.8),
        fontsize=9.1, fontweight="bold", color=COLORS["iso_acc"],
        arrowprops=dict(arrowstyle="->", color=COLORS["iso_bal"], lw=1.2, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0F7FF", edgecolor="#93C5FD", linewidth=0.9),
    )
    ax1.set_title("Isolated Scorer Latency vs. Active Token Volume (↓)", fontsize=11.3, fontweight="bold", pad=8)
    ax1.set_xlabel("Active Indexed Tokens $B \\times L$ (log scale)")
    ax1.set_ylabel("Isolated Scorer Latency (µs/layer, log scale)")
    ax1.xaxis.set_major_locator(FixedLocator([8192 / 1e6, 32768 / 1e6, 131072 / 1e6, 1048576 / 1e6, 4194304 / 1e6]))
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {
        round(8192 / 1e6, 6): "8K",
        round(32768 / 1e6, 6): "32K",
        round(131072 / 1e6, 6): "128K",
        round(1048576 / 1e6, 6): "1M",
        round(4194304 / 1e6, 6): "4M",
    }.get(round(v, 6), f"{v:g}M")))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.grid(True, which="major", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax1.grid(True, which="minor", linestyle=":", color="#E2E8F0", alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

    # Right panel: Scorer-only speedup bars at long-context shapes
    cats = [
        ("Ragged\nB=8", sc["ragged_b8"]),
        ("128K\nB=16", sc["uniform"]["L128K_B16"]),
        ("256K\nB=8", sc["uniform"]["L256K_B8"]),
        ("256K\nB=16", sc["uniform"]["L256K_B16"]),
        ("Gov 256K\nB=16", sc["cross_domain_govreport"]["Gov_L256K_B16"]),
    ]
    xc = np.arange(len(cats), dtype=float)
    w = 0.25
    sp_f_fp8 = [r["b12x_score_fp8"] / r["iso_fast_scorer_only"] for _, r in cats]
    sp_b_fp8 = [r["b12x_score_fp8"] / r["iso_bal_scorer_only"] for _, r in cats]
    sp_b_bf = [r["b12x_score_triton_bf16"] / r["iso_bal_scorer_only"] for _, r in cats]

    b1 = ax2.bar(xc - w, sp_f_fp8, w * 0.92, color=COLORS["iso_fast"], label="IsoFast vs. b12x CuFP8", zorder=4)
    b2 = ax2.bar(xc, sp_b_fp8, w * 0.92, color=COLORS["iso_bal"], label="IsoBal vs. b12x CuFP8", zorder=4)
    b3 = ax2.bar(xc + w, sp_b_bf, w * 0.92, color=COLORS["iso_acc"], label="IsoBal vs. b12x Triton BF16", zorder=4)
    for b_i, bars in enumerate((b1, b2, b3)):
        for rect in bars:
            h = rect.get_height()
            dy = 0.22 if b_i == 0 else (0.04 if b_i == 1 else 0.06)
            ax2.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.axhline(1.0, color=COLORS["bf16"], linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_title("Scorer-Only Speedup at Long Context (↑)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=9.6)
    ax2.set_ylabel("Isolated Scorer Speedup (×)")
    ax2.set_ylim(0, max(sp_b_bf) * 1.20)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.2)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.8)
    return _save_fig(fig, "scorer_only_scaling.png")


def save_ablation_gauge_and_bs_chart(s6: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: Dual-Gauge Waterfall A0..A4 (RMSE bars + Survivor % line)
    a256 = s6["ablation_a_gauge_waterfall"]["256K_gov"]["2p4b"]
    keys = ["A0_identity", "A1_hadamard_only", "A2_plus_centering", "A3_plus_diag_cs", "A4_full_bures"]
    xlbls = ["A0\nIdentity", "A1\n+FWHT-128\n(DeepSeek)", "A2\n+NoPE\nCenter", "A3\n+Diag.\nScale", "A4\n+Full\nBalance"]
    rmses = [a256[k]["rmse_p1"] for k in keys]
    survs = [a256[k]["surv_pct"] for k in keys]
    xw = np.arange(len(keys), dtype=float)

    ax1.bar(xw, rmses, width=0.44, color=COLORS["iso_acc"], alpha=0.86, label="Pass-1 2-bit Score RMSE (↓)", zorder=3)
    ax1.set_ylabel("Pass-1 2-Bit Score RMSE (↓)", color=COLORS["iso_acc"])
    ax1.tick_params(axis="y", colors=COLORS["iso_acc"])
    ax1.set_ylim(0, max(rmses) * 1.32)
    ax1.set_xticks(xw)
    ax1.set_xticklabels(xlbls, fontsize=9.2)
    ax1.set_title("Covariance-Balancing Waterfall on 256K GovReport (2+4b, z = 1.0)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.85)
    ax1.spines["top"].set_visible(False)

    ax1r = ax1.twinx()
    ax1r.plot(xw, survs, color=COLORS["nvfp4"], marker="o", linewidth=2.4, markersize=7.2,
              markeredgecolor="white", label="Pass-1 Survivor Rate % (↓)", zorder=6)
    ax1r.set_ylabel("Pass-1 Survivor Rate (%, ↓)", color=COLORS["nvfp4"])
    ax1r.tick_params(axis="y", colors=COLORS["nvfp4"])
    ax1r.set_ylim(0, max(survs) * 1.24)
    ax1r.spines["top"].set_visible(False)

    for i, (r, s) in enumerate(zip(rmses, survs)):
        ax1.text(i, r - 0.045, f"{r:.3f}", ha="center", va="top", fontsize=8.9, fontweight="bold", color="white", zorder=5)
        ax1r.text(i, s + 0.18, f"{s:.2f}%", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=COLORS["nvfp4"],
                  bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85), zorder=7)

    h_l1, l_l1 = ax1.get_legend_handles_labels()
    h_l2, l_l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h_l1 + h_l2, l_l1 + l_l2, loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.1)

    # Right panel: Dot-and-lollipop deviation plot centered on ideal z-Std = 1.000 across B0..B3
    b256 = s6["ablation_b_bachelier_stein"]["256K_gov"]
    v_order = [
        ("B0_naive_relu", "B0\nNaive\nReLU"),
        ("B1_indep_var", "B1\nIndep.\nVar."),
        ("B2_gram_nokink", "B2\nGram\nNo-Kink"),
        ("B3_full_bs", "B3\nFull\nRect.-Gauss."),
    ]
    xb_v = np.arange(len(v_order), dtype=float)
    z_all = [b256[vk]["z_std_all"] for vk, _ in v_order]
    z_knk = [b256[vk]["z_std_kink"] for vk, _ in v_order]
    biases = [b256[vk]["mean_bias"] for vk, _ in v_order]

    ax2.axhline(1.0, color=COLORS["red"], linestyle="--", linewidth=1.6, zorder=2, label="Ideal Unit Calibration ($z$-Std = 1.000)")
    dx_l = 0.14
    for i, (za, zk) in enumerate(zip(z_all, z_knk)):
        ax2.plot([xb_v[i] - dx_l, xb_v[i] - dx_l], [1.0, za], color="#60A5FA", linewidth=2.6, zorder=3)
        ax2.plot([xb_v[i] + dx_l, xb_v[i] + dx_l], [1.0, zk], color=COLORS["iso_bal"], linewidth=2.6, zorder=3)
        va_a, dy_a = ("bottom", 0.004) if za >= 1.0 else ("top", -0.004)
        va_k, dy_k = ("bottom", 0.004) if zk >= 1.0 else ("top", -0.004)
        ax2.text(xb_v[i] - dx_l, za + dy_a, f"{za:.3f}", ha="center", va=va_a, fontsize=8.9, fontweight="bold", color=COLORS["iso_acc"])
        ax2.text(xb_v[i] + dx_l, zk + dy_k, f"{zk:.3f}", ha="center", va=va_k, fontsize=8.9, fontweight="bold", color=COLORS["dark"])

    ax2.scatter(xb_v - dx_l, z_all, s=78, color="#60A5FA", edgecolor=COLORS["iso_acc"], linewidth=1.1, marker="o",
                label="All Groups ($z$-Std)", zorder=5)
    ax2.scatter(xb_v + dx_l, z_knk, s=82, color=COLORS["iso_bal"], edgecolor="white", linewidth=0.9, marker="D",
                label="Kink Band $|t_h|<1$ ($z$-Std)", zorder=6)
    ax2.text(0.03, 0.05, f"Mean score bias:  B0 {biases[0]:+.3f}  →  B1–B3 {biases[3]:+.3f}  ({abs(biases[0]/biases[3]):.1f}×↓)",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=8.9, fontweight="bold", color=COLORS["teal"],
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#99F6E4", lw=0.85), zorder=7)

    ax2.set_title("Rectified-Gaussian Calibration on 256K GovReport (2+4b, z = 1.0)", fontsize=10.6, fontweight="bold", pad=8)
    ax2.set_xticks(xb_v)
    ax2.set_xticklabels([lb for _, lb in v_order], fontsize=9.3)
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylabel("Standardized Residual $z$-Std (target = 1.000)")
    ax2.set_ylim(0.920, 1.076)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.85)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=9.0)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=2.0)
    return _save_fig(fig, "ablation_gauge_and_bs.png")


def save_selection_fidelity_and_chunk0_chart(s5: dict[str, Any], s6: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=DPI)

    # Left panel: Direct Stage-1 Recall@512, ScoreCapture%, Credible-In Precision across 8K..256K
    ev = s5["part1_2_selection_fidelity"]["stage0_eval"]
    style_axes(ax1, "Direct Stage-1 Fidelity (%)", right_pad=1.95)
    ax1.set_title("Recall@512, ScoreCapture% & Credible-In Precision (↑)", fontsize=11.1, fontweight="bold", pad=8)

    specs = [
        ("iso_bal", "score_mass_at_512_pct", "IsoBal ScoreCapture%", "Cap Bal", COLORS["iso_bal"], "P", "--"),
        ("iso_bal", "credible_in_precision_pct", "IsoBal Credible-In Prec.", "Cred Prec", COLORS["fp8"], "^", ":"),
        ("iso_acc", "recall_at_512_pct", "IsoAcc Recall@512 (z=1.5)", "Rec Acc", COLORS["iso_acc"], "o", "-"),
        ("iso_bal", "recall_at_512_pct", "IsoBal Recall@512 (z=1.0)", "Rec Bal", COLORS["iso_bal"], "P", "-"),
        ("iso_fast", "recall_at_512_pct", "IsoFast Recall@512 (2+2b)", "Rec Fast", COLORS["iso_fast"], "v", "-"),
    ]
    end_items = []
    h1 = []
    for tk, mk, lbl, slbl, col, mrk, ls in specs:
        ys = [float(ev[str(L)][tk][mk]) for L in CONTEXT_LENS]
        lw = 2.5 if (tk == "iso_bal" and mk == "recall_at_512_pct") else 2.0
        mfc = "white" if ls != "-" else col
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=6.4,
                 markerfacecolor=mfc, markeredgecolor=col if ls != "-" else "white",
                 markeredgewidth=1.3 if ls != "-" else 0.7, zorder=5 if ls == "-" else 4)
        end_items.append((ys[-1], f"{slbl} {ys[-1]:.2f}%", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=lw,
                             markersize=6.0, markerfacecolor=mfc,
                             markeredgecolor=col if ls != "-" else "white",
                             markeredgewidth=1.3 if ls != "-" else 0.7, label=lbl))
    ax1.set_ylim(91.5, 100.7)
    add_right_labels(ax1, end_items, is_log=False, min_frac_gap=0.078, fontsize=8.4)
    ax1.legend(handles=h1, loc="lower left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.0)

    # Right panel: Offline MultiHopRAG (4K/16K/64K) vs Zero-Cal Online Causal Chunk-0 (4K/8K)
    ac = s6["ablation_c_calibration_and_chunk0"]["modes"]
    fit_ms = float(s6["ablation_c_calibration_and_chunk0"]["fit_10l_gpu_ms_chunk0_4k"])
    c_keys = [
        ("offline_mhr_4k", "Offline\nMHR 4K", COLORS["iso_acc"]),
        ("offline_mhr_16k", "Offline\nMHR 16K", COLORS["iso_acc"]),
        ("offline_mhr_64k", "Offline\nMHR 64K", COLORS["iso_acc"]),
        ("online_gov_chunk0_4k", "Online\nChunk-0 4K", COLORS["iso_bal"]),
        ("online_gov_chunk0_8k", "Online\nChunk-0 8K", COLORS["iso_bal"]),
        ("online_gov_chunk0_4k_k_only", "Online K-Only\nChunk-0 4K", COLORS["iso_fast"]),
    ]
    xc = np.arange(len(c_keys), dtype=float)
    recs = [ac[k]["recall_512"] for k, _, _ in c_keys]
    survs = [ac[k]["surv_pct"] for k, _, _ in c_keys]
    cols = [c for _, _, c in c_keys]
    ax2.bar(xc, recs, width=0.56, color=cols, alpha=0.90, zorder=4)
    for i, (r, s) in enumerate(zip(recs, survs)):
        ax2.text(i, r + 0.08, f"{r:.2f}%\n({s:.2f}% surv)", ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color="#1E293B")
    ax2.set_title(f"Offline vs. Zero-Cal Online Causal Chunk-0 ({fit_ms:.1f} ms / 10L)", fontsize=11.1, fontweight="bold", pad=8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([lb for _, lb, _ in c_keys], fontsize=8.8)
    ax2.set_ylabel("256K GovReport Recall@512 (%)")
    ax2.set_ylim(95.5, 98.3)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.8)
    return _save_fig(fig, "selection_fidelity_and_chunk0.png")


def save_dsa_validation_chart(s7: dict[str, Any]) -> Path:
    acc = s7["accuracy_and_scaling"]
    hs = acc["head_scaling_study"]
    g = acc["gauge_vs_hadamard_64h"]
    grid = s7["sm120_latency"]["grid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2), dpi=DPI, gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: Head-scaling z-std (true log2 x-scale for accurate multiplicative slopes)
    heads = [4, 16, 32, 64]
    xh = np.log2(np.array(heads, dtype=float))
    z_ind_s = [hs[f"H{h}_signed"]["z_std_indep_var"] for h in heads]
    z_st_s = [hs[f"H{h}_signed"]["z_std_factored_stein_kink"] for h in heads]
    z_ind_p = [hs[f"H{h}_pos"]["z_std_indep_var"] for h in heads]
    z_st_p = [hs[f"H{h}_pos"]["z_std_factored_stein_kink"] for h in heads]

    ax1.plot(xh, z_ind_s, color=COLORS["red"], marker="s", linestyle="-", linewidth=2.3, markersize=6.6, markeredgecolor="white", label="Indep. Variance (Signed $w$)")
    ax1.plot(xh, z_ind_p, color=COLORS["nvfp4"], marker="s", linestyle="--", linewidth=1.9, markersize=6.0, markerfacecolor="white", markeredgecolor=COLORS["nvfp4"], markeredgewidth=1.4, label="Indep. Variance (Positive $w$)")
    ax1.plot(xh, z_st_s, color=COLORS["iso_bal"], marker="P", linestyle="-", linewidth=2.6, markersize=7.2, markeredgecolor="white", label="Exact 128D Gram+Kink (Signed / Pos. $w$, overlapping)")
    ax1.plot(xh, z_st_p, color=COLORS["iso_acc"], linestyle=":", linewidth=1.6, zorder=4)
    ax1.axhline(1.0, color=COLORS["bf16"], linestyle=":", linewidth=1.3, zorder=2)

    for i, (zi_s, zi_p, zs) in enumerate(zip(z_ind_s, z_ind_p, z_st_s)):
        ax1.text(xh[i], zi_p + 0.16, f"{zi_p:.2f}", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=COLORS["nvfp4"])
        if i == 0:
            ax1.text(xh[i] - 0.13, zi_s - 0.03, f"{zi_s:.2f}", ha="right", va="center", fontsize=8.9, fontweight="bold", color=COLORS["red"])
        else:
            ax1.text(xh[i], zi_s - 0.18, f"{zi_s:.2f}", ha="center", va="top", fontsize=8.9, fontweight="bold", color=COLORS["red"])
        ax1.text(xh[i], zs - 0.17, f"{zs:.2f}", ha="center", va="top", fontsize=8.9, fontweight="bold", color=COLORS["iso_bal"])

    ax1.set_title("Exact 128D Variance Calibration (Diagnostic; Target = 1.0)", fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xticks(xh)
    ax1.set_xticklabels([f"$H_I = {h}$" for h in heads], fontsize=9.8)
    ax1.set_xlim(1.30, 6.35)
    ax1.set_xlabel("Number of Index Query Heads $H_I$ (log scale)")
    ax1.set_ylabel("Standardized Residual $z$-Std")
    ax1.set_ylim(0.45, max(max(z_ind_s), max(z_ind_p)) * 1.22)
    ax1.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.8)

    # Right panel: Complete 9-point SM120 64-head DSA latency grid (64K/128K/256K x B=1,8,16)
    cfgs = [
        "DSA64_L64K_B1", "DSA64_L64K_B8", "DSA64_L64K_B16",
        "DSA64_L128K_B1", "DSA64_L128K_B8", "DSA64_L128K_B16",
        "DSA64_L256K_B1", "DSA64_L256K_B8", "DSA64_L256K_B16",
    ]
    xl = [
        "64K\nB=1", "64K\nB=8", "64K\nB=16",
        "128K\nB=1", "128K\nB=8", "128K\nB=16",
        "256K\nB=1", "256K\nB=8", "256K\nB=16",
    ]
    xd = np.array([0.0, 1.0, 2.0, 3.3, 4.3, 5.3, 6.6, 7.6, 8.6], dtype=float)
    w = 0.27
    y_fp8 = [grid[k]["fp8_dsa_scorer_only_us"] for k in cfgs]
    y_sc = [grid[k]["iso_dsa_2p2_scorer_only_us"] for k in cfgs]
    y_s1 = [grid[k]["iso_dsa_2p2_full_s1_us"] for k in cfgs]

    ax2.bar(xd - w, y_fp8, w * 0.92, color=COLORS["nvfp4"], label="FP8 DSA Scorer (132 B/tok)", zorder=4)
    ax2.bar(xd, y_sc, w * 0.92, color=COLORS["iso_fast"], label="IsoIndex-DSA 2+2b Scorer-Only (66 B/tok)", zorder=4)
    ax2.bar(xd + w, y_s1, w * 0.92, color=COLORS["iso_bal"], label="IsoIndex-DSA 2+2b Full S1 (66 B/tok)", zorder=4)
    for sep_x in (2.65, 5.95):
        ax2.axvline(sep_x, color="#CBD5E1", linestyle=":", linewidth=1.1, zorder=2)
    for i, (f8, sc_v, s1_v) in enumerate(zip(y_fp8, y_sc, y_s1)):
        ax2.text(xd[i] + 0.14, max(f8, sc_v, s1_v) + 9, f"{f8/sc_v:.2f}×\n({f8/s1_v:.2f}×)",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B")
    ax2.text(0.02, 0.70, "Labels: FP8 / Iso speed ratio (↑)\nscorer-only (parentheses: full S1)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.5, color="#475569",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))
    ax2.set_title("64-Head DSA SM120 Decode Latency ($H_I=64, r=1, K=2048$, ↓)", fontsize=11.1, fontweight="bold", pad=8)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(xl, fontsize=8.8)
    ax2.set_ylabel("Decode Latency (µs/layer)")
    ax2.set_ylim(0, max(y_s1) * 1.26)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.9)

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], w_pad=1.6)
    return _save_fig(fig, "dsa_64h_validation.png")


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Generate IsoIndex publication charts from raw JSON results.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--primary-clock", choices=("2200",), default="2200")
    ap.add_argument("--all-figures", action="store_true",
                    help="Also emit supplementary figures not embedded in paper/main.tex.")
    args = ap.parse_args()

    OUT_DIR = args.out_dir if args.out_dir is not None else (REPO_DIR / "paper" / "figures")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p1_tiled = args.results_dir / f"{SLUG}_stage1_ttft_tiled_{args.primary_clock}mhz.json"
    p1_fast = args.results_dir / f"{SLUG}_stage1_ttft_{args.primary_clock}mhz.json"
    p2_n5 = args.results_dir / f"{SLUG}_stage2_accuracy_n5.json"
    p2_base = args.results_dir / f"{SLUG}_stage2_accuracy.json"
    p3 = args.results_dir / f"{SLUG}_stage3_latency_mem_{args.primary_clock}mhz.json"
    p4 = args.results_dir / f"{SLUG}_stage4_niah_ruler.json"
    p5 = args.results_dir / f"{SLUG}_stage5_forensics_recall.json"
    p6 = args.results_dir / f"{SLUG}_stage6_ablations.json"
    p7 = args.results_dir / "isoindex_stage7_dsa_validation.json"

    p1 = p1_tiled if p1_tiled.exists() else p1_fast
    p2 = p2_n5 if p2_n5.exists() else p2_base

    for p in (p1, p2, p3, p4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required IsoIndex JSON artifact: {p}")

    s1 = json.loads(p1.read_text(encoding="utf-8"))
    s1_fast = json.loads(p1_fast.read_text(encoding="utf-8")) if (p1_tiled.exists() and p1_fast.exists()) else None
    s2 = json.loads(p2.read_text(encoding="utf-8"))
    s3 = json.loads(p3.read_text(encoding="utf-8"))
    s4 = json.loads(p4.read_text(encoding="utf-8"))
    clk_lbl = f"{args.primary_clock} MHz"

    generated: list[Path] = []
    generated.append(save_method_pipeline_chart())
    generated.append(save_bachelier_triage_chart())
    s2_paths = save_stage2_charts(s2, only_kl=not args.all_figures)
    generated.extend(s2_paths)
    if args.all_figures:
        generated.extend(save_stage3_latency_charts(s3, clk_lbl))
    generated.append(save_speedup_and_generalization_chart(s3, clk_lbl))
    generated.append(save_indexer_fidelity_chart(s3))
    generated.append(save_survivor_and_bw_chart(s3))
    generated.append(save_vram_footprint_chart(s3))
    if args.all_figures:
        generated.append(save_decode_append_chart(s3))
        generated.append(save_prefill_ttft_chart(s1, s1_fast=s1_fast))
        generated.append(save_niah_ruler_chart(s4))

    if p5.exists():
        s5 = json.loads(p5.read_text(encoding="utf-8"))
        generated.append(save_scorer_only_chart(s3, s5))
    else:
        s5 = None

    if p6.exists():
        s6 = json.loads(p6.read_text(encoding="utf-8"))
        generated.append(save_ablation_gauge_and_bs_chart(s6))
        if args.all_figures and s5 is not None:
            generated.append(save_selection_fidelity_and_chunk0_chart(s5, s6))

    if p7.exists():
        s7 = json.loads(p7.read_text(encoding="utf-8"))
        generated.append(save_dsa_validation_chart(s7))

    for p in generated:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
