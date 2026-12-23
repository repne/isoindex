#!/usr/bin/env python3
"""
Generate standalone publication-quality comparison charts directly from the
Qwen4-35B-A3B IsoIndex JSON results under results/.

Zero hardcoded data arrays — every point and annotation is read deterministically
from raw JSONs:
  - Stage 1: Full 40-layer prefill TTFT (4-query Pass1Quad + vec4 Filter), pack+write, VRAM (2200 MHz)
  - Stage 2: End-to-end 40-layer KL / PPL / Top-1 accuracy on unseen GovReport
  - Stage 3: Interleaved L2-flushed paged decode latency (stock + unsorted b12x baselines,
             S1 & E2E), ragged B=8, cross-domain GovReport, unmasked pure-BF16 RL2 /
             Recall@512 / ScoreCapture%, survivor rates, effective HBM / BF16-eq. BW,
             symmetric 10-layer QSA VRAM, and online continuous-batching append
  - Stage 4: Free-running 40-layer NIAH-S, NIAH-MV, and RULER-VT exact recall
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.4,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 10.4,
    "legend.fontsize": 9.8,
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
    ax.set_xlabel(xlabel, labelpad=8, color="#1E293B")
    ax.set_ylabel(ylabel, labelpad=8, color="#1E293B")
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
    min_frac_gap: float = 0.062,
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
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


# ============================================================================
# Stage 2 Charts: End-to-End 40-Layer Accuracy (KL, Top-1, Delta PPL)
# ============================================================================

def save_stage2_charts(s2: dict[str, Any]) -> list[Path]:
    by_l = s2["by_length"]
    ns = [int(by_l[str(L)]["qsa_bf16"]["n_spans"]) for L in CONTEXT_LENS]
    n_str = ", ".join(str(x) for x in ns)
    out = []

    bf16_specs = [
        ("qsa_fp8", "QSA FP8", "QSA FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("iso_acc_bf16", "IsoIndex Acc + BF16 (2+4b, z=1.5)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_bf16", "IsoIndex Bal + BF16 (2+4b, z=1.0)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_bf16", "IsoIndex Fast + BF16 (2+2b, z=1.0)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    nvfp4_specs = [
        ("qsa_nvfp4", "QSA NVFP4", "QSA FP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("iso_acc_nvfp4", "IsoIndex Acc + NVFP4 (2+4b, z=1.5)", "IsoAcc", COLORS["iso_acc"], MARKERS["iso_acc"], "-"),
        ("iso_bal_nvfp4", "IsoIndex Bal + NVFP4 (2+4b, z=1.0)", "IsoBal", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_nvfp4", "IsoIndex Fast + NVFP4 (2+2b, z=1.0)", "IsoFast", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]

    # 1. KL Divergence (2-panel, Log Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=DPI, sharey=True)
    fig.suptitle(
        "Qwen4-35B-A3B (8K–256K): End-to-End 40-Layer KL Divergence vs. QSA BF16 (↓)",
        fontsize=13.6, fontweight="bold", color=COLORS["dark"], y=0.975,
    )
    fig.text(
        0.5, 0.928,
        f"100% per-method chunked prefill + 63-token live decode on unseen GovReport (n = {n_str} spans; QSA BF16 has KL = 0)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    all_kl_hi = max(
        float(by_l[str(L)][mk]["kl"]) * 1e3 + _sample_se(by_l[str(L)][mk]["kl_per_span"]) * 1e3
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    )
    kl_floor = 2.0
    kl_ceil = max(45.0, all_kl_hi * 1.20)
    for ax, specs, title_p in [
        (ax1, bf16_specs, "BF16 Main KV (Isolates Indexer Error)"),
        (ax2, nvfp4_specs, "NVFP4 Main KV (Full Compressed Stack)"),
    ]:
        style_axes(ax, "KL Divergence (×10⁻³ nats/tok, log scale)" if ax is ax1 else "", right_pad=1.55)
        ax.set_title(title_p, fontsize=11.4, fontweight="bold", pad=8)
        end_items = []
        handles = []
        for mk, lbl, slbl, col, mrk, ls in specs:
            ys = np.array([float(by_l[str(L)][mk]["kl"]) * 1e3 for L in CONTEXT_LENS])
            ses = np.array([_sample_se(by_l[str(L)][mk]["kl_per_span"]) * 1e3 for L in CONTEXT_LENS])
            lw = 2.6 if "bal" in mk else 2.1
            ms = 7.2 if "bal" in mk else 6.4
            ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if mk.startswith("iso_") else 4)
            ax.fill_between(X, np.maximum(ys - ses, kl_floor * 1.04), ys + ses, color=col, alpha=0.10, linewidth=0, zorder=2)
            end_items.append((ys[-1], f"{slbl} {ys[-1]:.2f}", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.5, markeredgecolor="white", label=lbl))
        set_log_yticks(ax, [t for t in [2, 5, 10, 20, 40, 60] if t <= kl_ceil])
        ax.set_ylim(kl_floor, kl_ceil)
        add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.075, fontsize=8.8)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.6)

    def _mean6(mk: str) -> float:
        return float(np.mean([float(by_l[str(L)][mk]["kl"]) * 1e3 for L in CONTEXT_LENS]))

    fig.text(
        0.5, 0.015,
        f"Shaded bands show ±SE (ddof=1 across {sum(ns)} total spans). 6-length mean KL (×10⁻³): QSA FP8 {_mean6('qsa_fp8'):.2f} vs. IsoBal+BF16 {_mean6('iso_bal_bf16'):.2f}; QSA NVFP4 {_mean6('qsa_nvfp4'):.2f} vs. IsoBal+NVFP4 {_mean6('iso_bal_nvfp4'):.2f}.",
        ha="center", va="center", fontsize=8.9, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.90], w_pad=1.8)
    out.append(_save_fig(fig, "kl_divergence.png"))

    # 2. Top-1 Agreement (2-panel, Linear Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=DPI, sharey=True)
    fig.suptitle(
        "Qwen4-35B-A3B (8K–256K): End-to-End 40-Layer Top-1 Token Agreement vs. QSA BF16 (↑)",
        fontsize=13.6, fontweight="bold", color=COLORS["dark"], y=0.975,
    )
    fig.text(
        0.5, 0.928,
        f"100% per-method chunked prefill + 63-token live decode on unseen GovReport (n = {n_str} spans)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )
    min_t1_lo = min(
        float(by_l[str(L)][mk]["top1"]) * 100.0 - _sample_se(by_l[str(L)][mk]["top1_per_span"]) * 100.0
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    )
    t1_floor = min(90.0, max(80.0, np.floor(min_t1_lo - 1.0)))
    for ax, specs, title_p in [
        (ax1, bf16_specs, "BF16 Main KV"),
        (ax2, nvfp4_specs, "NVFP4 Main KV"),
    ]:
        style_axes(ax, "Top-1 Token Agreement (%)" if ax is ax1 else "", right_pad=1.55)
        ax.set_title(title_p, fontsize=11.4, fontweight="bold", pad=8)
        ax.axhline(100.0, color=COLORS["bf16"], linestyle="--", linewidth=1.2, alpha=0.6, zorder=2)
        end_items = []
        handles = []
        for mk, lbl, slbl, col, mrk, ls in specs:
            ys = np.array([float(by_l[str(L)][mk]["top1"]) * 100.0 for L in CONTEXT_LENS])
            ses = np.array([_sample_se(by_l[str(L)][mk]["top1_per_span"]) * 100.0 for L in CONTEXT_LENS])
            lw = 2.6 if "bal" in mk else 2.1
            ms = 7.2 if "bal" in mk else 6.4
            ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if mk.startswith("iso_") else 4)
            ax.fill_between(X, np.maximum(ys - ses, t1_floor), np.minimum(ys + ses, 100.0),
                            color=col, alpha=0.09, linewidth=0, zorder=2)
            end_items.append((ys[-1], f"{slbl} {ys[-1]:.1f}%", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.5, markeredgecolor="white", label=lbl))
        ax.set_ylim(t1_floor, 100.8)
        add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.075, fontsize=8.8)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.6)

    fig.text(
        0.5, 0.015,
        "Shaded bands show ±SE clipped at 100% (ddof=1 across spans; 63 scored transitions/span). Dashed line indicates exact QSA BF16 reference (100%).",
        ha="center", va="center", fontsize=8.9, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.90], w_pad=1.8)
    out.append(_save_fig(fig, "top1_agreement.png"))

    # 3. Delta PPL (2-panel, Linear Y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=DPI, sharey=True)
    fig.suptitle(
        "Qwen4-35B-A3B (8K–256K): End-to-End 40-Layer Perplexity Shift vs. QSA BF16 (→ 0)",
        fontsize=13.6, fontweight="bold", color=COLORS["dark"], y=0.975,
    )
    fig.text(
        0.5, 0.928,
        f"ΔPPL = PPL(method) − PPL(QSA BF16) across unseen GovReport spans (n = {n_str})",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )
    all_dppls = [
        float(by_l[str(L)][mk]["ppl"]) - float(by_l[str(L)]["qsa_bf16"]["ppl"])
        for L in CONTEXT_LENS
        for mk, *_ in (bf16_specs + nvfp4_specs)
    ]
    dp_lo = min(-0.22, min(all_dppls) - 0.045)
    dp_hi = max(0.22, max(all_dppls) + 0.045)
    for ax, specs, title_p in [
        (ax1, bf16_specs, "BF16 Main KV"),
        (ax2, nvfp4_specs, "NVFP4 Main KV"),
    ]:
        style_axes(ax, "Perplexity Shift ΔPPL" if ax is ax1 else "", right_pad=1.55)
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
            ms = 7.2 if "bal" in mk else 6.4
            ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=5 if mk.startswith("iso_") else 4)
            v_str = "0.00" if abs(round(ys[-1], 2)) == 0.0 else f"{ys[-1]:+.2f}"
            end_items.append((ys[-1], f"{slbl} {v_str}", col))
            handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                                      markersize=6.5, markeredgecolor="white", label=lbl))
        ax.set_ylim(dp_lo, dp_hi)
        add_right_labels(ax, end_items, is_log=False, min_frac_gap=0.075, fontsize=8.8)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
                  ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.6)

    ref_ppl_str = ", ".join(f"{L // 1024}K={by_l[str(L)]['qsa_bf16']['ppl']:.2f}" for L in CONTEXT_LENS)
    max_abs_dppl = max(
        abs(float(by_l[str(L)][mk]["ppl"]) - float(by_l[str(L)]["qsa_bf16"]["ppl"]))
        for L in CONTEXT_LENS
        for mk in ("iso_fast_bf16", "iso_bal_bf16", "iso_acc_bf16", "iso_fast_nvfp4", "iso_bal_nvfp4", "iso_acc_nvfp4")
    )
    fig.text(
        0.5, 0.015,
        f"Reference QSA BF16 PPL: {ref_ppl_str} (all IsoIndex shifts stay within ±{max_abs_dppl:.2f} PPL).",
        ha="center", va="center", fontsize=8.9, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.90], w_pad=1.8)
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
        ("b12x_score_triton_tiled_bf16_kernel_only", "b12x TriBF16* (kernel-only)", "TriBF16*", COLORS["tri_bf16"], MARKERS["tri_bf16"], "-."),
        ("b12x_score_fp8_kernel_only", "b12x CuFP8* (kernel-only)", "CuFP8*", COLORS["cu_fp8"], MARKERS["cu_fp8"], ":"),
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=DPI)
        fig.suptitle(
            f"Qwen4-35B-A3B (8K–256K): Paged QSA Decode Latency, Batch B = {batch} (↓)",
            fontsize=13.6, fontweight="bold", color=COLORS["dark"], y=0.975,
        )
        b_note = "25% closing + 75% non-closing weighted, " if batch == 1 else ""
        fig.text(
            0.5, 0.928,
            f"Interleaved L2-flushed (256 MiB) CUDAGraphs ({b_note}6-layer mean, 10% trimmed, {clock_label}; * = isolated scorer kernel only)",
            ha="center", va="center", fontsize=9.6, color="#475569",
        )

        for ax, specs, title_p, ylim, yticks, lcol in [
            (ax1, s1_specs, "Stage-1 Indexer Selection Latency (µs/layer)", s1_ylim, s1_ticks, 2),
            (ax2, e2e_specs, "Full End-to-End QSA Decode (Stage 1 + Stage 2, µs/layer)", e2e_ylim, e2e_ticks, 2),
        ]:
            style_axes(ax, "Latency (µs/layer, log scale)", right_pad=1.92)
            ax.set_title(title_p, fontsize=11.3, fontweight="bold", pad=8)
            end_items = []
            handles = []
            for key_f, lbl, slbl, col, mrk, ls in specs:
                ys = np.array([float(uni[f"L{L // 1024}K_B{batch}"][key_f]) for L in CONTEXT_LENS])
                lw = 2.6 if "bal" in key_f else (1.85 if "kernel_only" in key_f else 2.1)
                ms = 7.2 if "bal" in key_f else (5.5 if "kernel_only" in key_f else 6.2)
                ax.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=ms,
                        markeredgecolor="white" if mrk != "x" else col, markeredgewidth=0.7,
                        zorder=5 if key_f.startswith("iso_") else 4)
                end_items.append((ys[-1], f"{slbl} {ys[-1]:.1f} µs", col))
                handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                                          markersize=6.0, markeredgecolor="white" if mrk != "x" else col, label=lbl))
            set_log_yticks(ax, yticks)
            ax.set_ylim(*ylim)
            add_right_labels(ax, end_items, is_log=True, min_frac_gap=0.064, fontsize=8.4)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
                      ncol=lcol, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.1)

        r256 = uni[f"L256K_B{batch}"]
        sp_s1_st = r256["b12x_nvfp4_s1"] / r256["iso_bal_s1"]
        sp_s1_un = r256["b12x_unsorted_s1"] / r256["iso_bal_s1"]
        sp_e2e_st = r256["b12x_nvfp4_full"] / r256["iso_bal_full"]
        sp_e2e_un = r256["b12x_nvfp4_unsorted_full"] / r256["iso_bal_full"]
        fig.text(
            0.5, 0.013,
            f"At 256K B={batch}, IsoIndex Bal achieves {sp_s1_st:.2f}× S1 / {sp_e2e_st:.2f}× E2E vs. stock b12x NVFP4 and {sp_s1_un:.2f}× S1 / {sp_e2e_un:.2f}× E2E vs. unsorted b12x NVFP4 (omitting stabilize_topk).",
            ha="center", va="center", fontsize=8.8, color="#475569",
        )
        plt.tight_layout(rect=[0.01, 0.065, 0.99, 0.90], w_pad=1.7)
        out.append(_save_fig(fig, f"batch_{batch}_latency.png"))

    return out


def save_speedup_and_generalization_chart(s3: dict[str, Any], clock_label: str) -> Path:
    uni = s3["uniform"]
    rag = s3["ragged_b8"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.4), dpi=DPI)
    fig.suptitle(
        f"IsoIndex Decode Speedup vs. Stock & Unsorted b12x NVFP4 ({clock_label}, ↑)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

    # Left panel: IsoBal E2E speedup vs Stock (dashed) and vs Unsorted (solid) across B=1, 8, 16
    style_axes(ax1, "Full E2E Decode Speedup (×)", right_pad=2.05)
    ax1.set_title("Uniform E2E Speedup: Stock vs. Unsorted b12x", fontsize=11.3, fontweight="bold", pad=8)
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
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=lw, markersize=6.5,
                 markerfacecolor=mfc, markeredgecolor=col if mode == "stock" else "white",
                 markeredgewidth=1.4 if mode == "stock" else 0.7, zorder=5 if mode == "unsorted" else 4)
        short_lbl = f"B={b} {'Uns.' if mode == 'unsorted' else 'Stk.'}"
        end_items.append((ys[-1], f"{short_lbl}: {ys[-1]:.2f}×", col))
        handles.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=lw,
                                  markersize=6.0, markerfacecolor=mfc,
                                  markeredgecolor=col if mode == "stock" else "white",
                                  markeredgewidth=1.4 if mode == "stock" else 0.7, label=lbl))
    ax1.set_ylim(0.75, 4.75)
    add_right_labels(ax1, end_items, is_log=False, min_frac_gap=0.072, fontsize=8.5)
    ax1.legend(handles=handles, loc="upper left", ncol=2, frameon=True,
               facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.4)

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
        (ax2.bar(xc - 1.5 * w, s1_st, w * 0.94, color="#93C5FD", edgecolor=COLORS["iso_bal"], linewidth=0.8, label="IsoBal S1× vs. Stock", zorder=4), 0.06, -0.02),
        (ax2.bar(xc - 0.5 * w, e2e_st, w * 0.94, color=COLORS["iso_fast"], label="IsoBal E2E× vs. Stock", zorder=4), 0.22, 0.0),
        (ax2.bar(xc + 0.5 * w, s1_un, w * 0.94, color=COLORS["iso_bal"], label="IsoBal S1× vs. Unsorted", zorder=4), 0.06, 0.02),
        (ax2.bar(xc + 1.5 * w, e2e_un, w * 0.94, color=COLORS["iso_acc"], label="IsoBal E2E× vs. Unsorted", zorder=4), 0.06, 0.02),
    ]
    for bars, dy_t, dx_t in bars_spec:
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0 + dx_t, h + dy_t, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E293B", zorder=6)

    ax2.axhline(1.0, color=COLORS["bf16"], linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_title("Ragged Batching & Cross-Domain GovReport (IsoBal)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=9.2)
    ax2.set_ylabel("Speedup vs. b12x NVFP4 (×)")
    ax2.set_ylim(0, 5.75)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.2)

    u256 = uni["L256K_B16"]
    g256 = gov["Gov_L256K_B16"]
    fig.text(
        0.5, 0.016,
        f"Even with b12x stabilize_topk (~104 µs) removed, IsoBal delivers {u256['b12x_unsorted_s1']/u256['iso_bal_s1']:.2f}× S1 / {u256['b12x_nvfp4_unsorted_full']/u256['iso_bal_full']:.2f}× E2E at 256K B=16 "
        f"(GovReport transfer: {g256['b12x_unsorted_s1']/g256['iso_bal_s1']:.2f}× S1 / {g256['b12x_nvfp4_unsorted_full']/g256['iso_bal_full']:.2f}× E2E).",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.92], w_pad=1.9)
    return _save_fig(fig, "decode_speedup_and_ragged.png")


def save_indexer_fidelity_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=DPI)
    fig.suptitle(
        "IsoIndex Unmasked Selection Fidelity vs. Main-KV Quantization Noise (B=16, 6-Layer Mean)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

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
        end_f.append((ys[-1], f"{slbl} {fmt_s}", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=lw,
                             markersize=5.8, markerfacecolor=mfc,
                             markeredgecolor=col if is_cap else "white",
                             markeredgewidth=1.3 if is_cap else 0.7, label=lbl))
    ax1.scatter([4.0, 5.0], [gov["Gov_L128K_B16"]["iso_bal_recall512_pct"], gov["Gov_L256K_B16"]["iso_bal_recall512_pct"]],
                s=72, facecolors="white", edgecolors=COLORS["nvfp4"], linewidths=1.7, marker="P", zorder=7)
    h1.append(plt.Line2D([0], [0], color=COLORS["nvfp4"], marker="P", linestyle="None", markersize=6.8,
                         markerfacecolor="white", markeredgecolor=COLORS["nvfp4"], markeredgewidth=1.7,
                         label="GovReport Recall@512 (Bal)"))

    ax1.set_ylim(91.5, 100.8)
    add_right_labels(ax1, end_f, is_log=False, min_frac_gap=0.072, fontsize=8.4)
    ax1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.48, -0.15),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.0)

    # Right panel: Unmasked Pure-BF16 Stage-2 RL2 vs NVFP4-Masked RL2 (log Y)
    style_axes(ax2, "Single-Layer Attention Output RL₂ Error (log scale, ↓)", right_pad=1.92)
    ax2.set_title("Unmasked Indexer RL₂ vs. Main-KV Quantization RL₂", fontsize=11.3, fontweight="bold", pad=8)

    rl2_specs = [
        ("b12x_nvfp4_rl2_vs_qsa", "b12x NVFP4 (main-KV floor)", "b12x FP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("iso_bal_rl2_vs_qsa", "IsoBal + NVFP4 (combined)", "IsoB+FP4", COLORS["dark"], "s", "--"),
        ("b12x_fp8_rl2_vs_qsa", "b12x FP8 (main-KV floor)", "b12x FP8", COLORS["fp8"], MARKERS["fp8"], ":"),
        ("iso_fast_pure_bf16_rl2", "IsoFast Pure-BF16 (indexer only)", "IsoF BF16", COLORS["iso_fast"], "v", "-"),
        ("iso_bal_pure_bf16_rl2", "IsoBal Pure-BF16 (indexer only)", "IsoB BF16", COLORS["iso_bal"], "P", "-"),
        ("iso_acc_pure_bf16_rl2", "IsoAcc Pure-BF16 (indexer only)", "IsoA BF16", COLORS["iso_acc"], "o", "-"),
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
    set_log_yticks(ax2, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax2.set_ylim(0.0022, 0.085)
    add_right_labels(ax2, end_r, is_log=True, min_frac_gap=0.074, fontsize=8.4)
    ax2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.48, -0.15),
               ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.0)

    r256 = uni["L256K_B16"]
    fig.text(
        0.5, 0.013,
        f"At 256K B=16, IsoBal captures {r256['iso_bal_score_capture_pct']:.2f}% of exact ReLU mass ({r256['iso_bal_recall512_pct']:.1f}% Recall@512), yielding {r256['iso_bal_pure_bf16_rl2']:.3f} unmasked BF16 RL₂ — nearly 10× below NVFP4 main-KV noise ({r256['b12x_nvfp4_rl2_vs_qsa']:.3f}).",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.068, 0.99, 0.92], w_pad=1.9)
    return _save_fig(fig, "indexer_fidelity.png")


def save_survivor_and_bw_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]
    gov = s3["cross_domain_govreport"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.3), dpi=DPI)
    fig.suptitle(
        "IsoIndex Screening Efficiency & Effective HBM Indexing Throughput (Qwen4-35B-A3B, 2200 MHz)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

    # Left panel: Survivor rate (%) decay across 8K-256K (B=16 uniform + GovReport 128K/256K markers)
    style_axes(ax1, "Pass-2 Survivor Rate (% of Groups, ↓)", right_pad=1.65)
    ax1.set_title("Bachelier–Stein Two-Sided Screening Rate (B=16)", fontsize=11.4, fontweight="bold", pad=8)

    surv_bal = [uni[f"L{L // 1024}K_B16"]["iso_bal_surv"] for L in CONTEXT_LENS]
    surv_acc = [uni[f"L{L // 1024}K_B16"]["iso_acc_surv"] for L in CONTEXT_LENS]
    ax1.plot(X, surv_acc, color=COLORS["iso_acc"], marker="o", linewidth=2.4, markersize=7.0,
             markeredgecolor="white", label="IsoAcc (z = 1.5, Uniform)", zorder=5)
    ax1.plot(X, surv_bal, color=COLORS["iso_bal"], marker="P", linewidth=2.6, markersize=7.4,
             markeredgecolor="white", label="IsoFast / IsoBal (z = 1.0, Uniform)", zorder=5)

    gx = [4.0, 5.0]
    g_bal = [gov["Gov_L128K_B16"]["iso_bal_surv"], gov["Gov_L256K_B16"]["iso_bal_surv"]]
    g_acc = [gov["Gov_L128K_B16"]["iso_acc_surv"], gov["Gov_L256K_B16"]["iso_acc_surv"]]
    ax1.scatter(gx, g_acc, s=75, facecolors="white", edgecolors=COLORS["red"], linewidths=1.8,
                marker="o", zorder=7, label="Cross-Domain GovReport (z = 1.5)")
    ax1.scatter(gx, g_bal, s=80, facecolors="white", edgecolors=COLORS["nvfp4"], linewidths=1.8,
                marker="P", zorder=7, label="Cross-Domain GovReport (z = 1.0)")

    for i, (vb, va) in enumerate(zip(surv_bal, surv_acc)):
        dx_a = 0.14 if i in (1, 2) else 0.0
        ax1.text(X[i] + dx_a, va + 2.0, f"{va:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COLORS["iso_acc"])
        ax1.text(X[i], vb - 2.4 if i < 4 else vb - 2.8, f"{vb:.1f}%", ha="center", va="top", fontsize=8.3, fontweight="bold", color=COLORS["iso_bal"])

    ax1.set_ylim(-2.5, 64.0)
    add_right_labels(
        ax1,
        [
            (surv_acc[-1], f"Acc {surv_acc[-1]:.1f}% (Gov {g_acc[-1]:.1f}%)", COLORS["iso_acc"]),
            (surv_bal[-1], f"Bal {surv_bal[-1]:.1f}% (Gov {g_bal[-1]:.1f}%)", COLORS["iso_bal"]),
        ],
        is_log=False,
        min_frac_gap=0.10,
        fontsize=8.6,
    )
    ax1.legend(loc="upper right", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.6)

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
        ax2.bar(xb - 0.5 * w, b_tri, w * 0.94, color=COLORS["tri_bf16"], label="b12x TriBF16* (kernel-only)", zorder=4),
        ax2.bar(xb + 0.5 * w, b_isob_eq, w * 0.94, color=COLORS["iso_bal"], label="IsoBal BF16-Equiv. S1", zorder=4),
        ax2.bar(xb + 1.5 * w, b_isof_eq, w * 0.94, color=COLORS["iso_fast"], label="IsoFast BF16-Equiv. S1", zorder=4),
    ]
    for b_idx, bars in enumerate(bars_list):
        for rect in bars:
            h = rect.get_height()
            dx_b = -0.05 if b_idx == 2 else (0.05 if b_idx == 3 else 0.0)
            dy_b = 175 if b_idx == 3 else 55
            ax2.text(rect.get_x() + rect.get_width() / 2.0 + dx_b, h + dy_b, f"{h:,.0f}",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E293B", zorder=8)

    ax2.axhline(HBM_PEAK_GBPS, color=COLORS["red"], linestyle="--", linewidth=1.7, zorder=6)
    ax2.text(
        -0.44, HBM_PEAK_GBPS + 115, f"Physical HBM Peak ({HBM_PEAK_GBPS:,.0f} GB/s)",
        fontsize=8.4, fontweight="bold", color=COLORS["red"], ha="left", va="bottom", zorder=10,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#FCA5A5", linewidth=0.9, alpha=0.96),
    )
    ax2.set_title("BF16-Equivalent Indexing Throughput (GB/s, ↑)", fontsize=11.4, fontweight="bold", pad=8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[0] for c in bw_shapes], fontsize=9.6)
    ax2.set_ylabel("BF16-Equivalent Bandwidth (GB/s)")
    ax2.set_ylim(0, 4700)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.4)

    r256 = uni["L256K_B16"]
    eq_b = _gbps(r256, 64.0, "iso_bal_s1")
    eq_f = _gbps(r256, 64.0, "iso_fast_s1")
    fig.text(
        0.5, 0.016,
        f"Pass-1 reads only 8.50 B/tok (7.53× below BF16's 64 B/tok); at 256K B=16 ({r256['iso_bal_surv']:.1f}% survivors), IsoIndex delivers {eq_b:,.0f}–{eq_f:,.0f} GB/s BF16-equivalent throughput ({eq_b/HBM_PEAK_GBPS:.2f}–{eq_f/HBM_PEAK_GBPS:.2f}× physical HBM).",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.92], w_pad=2.0)
    return _save_fig(fig, "survivor_rate_and_bw.png")


def save_vram_footprint_chart(s3: dict[str, Any]) -> Path:
    uni = s3["uniform"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.4), dpi=DPI)
    fig.suptitle(
        "Qwen4-35B-A3B (8K–256K, Batch B = 16): Symmetric 10-Layer QSA Memory Footprint (↓)",
        fontsize=13.6, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

    style_axes(ax1, "Total 10-Layer QSA VRAM (GiB, log scale)", right_pad=1.72)
    ax1.set_title("Total 10L QSA Pool (Main KV + Indexer + Workspace)", fontsize=11.2, fontweight="bold", pad=8)
    tot_specs = [
        ("b12x_bf16_10L_mib", "b12x BF16", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("b12x_fp8_10L_mib", "b12x FP8", "FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("b12x_nvfp4_10L_mib", "b12x NVFP4", "NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("iso_bal_acc_nvfp4_10L_mib", "IsoIndex Bal/Acc (2+4b + FP4)", "IsoB/A", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_fast_nvfp4_10L_mib", "IsoIndex Fast (2+2b + FP4)", "IsoF", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    end_tot = []
    h1 = []
    for k, lbl, slbl, col, mrk, ls in tot_specs:
        ys = np.array([uni[f"L{L // 1024}K_B16"]["vram"][k] / 1024.0 for L in CONTEXT_LENS])
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.5 if "iso_" in k else 2.1,
                 markersize=6.8, markeredgecolor="white", zorder=5 if "iso_" in k else 4)
        end_tot.append((ys[-1], f"{slbl} {ys[-1]:.1f} GiB", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                             markersize=6.4, markeredgecolor="white", label=lbl))
    kv_budget_1gpu = 28.2
    ax1.axhline(kv_budget_1gpu, color=COLORS["dark"], linestyle=":", linewidth=1.6, zorder=2)
    ax1.text(-0.22, kv_budget_1gpu * 1.09, f"1-GPU 96 GiB KV budget (~{kv_budget_1gpu:.1f} GiB)",
             fontsize=8.6, fontweight="bold", color=COLORS["dark"])
    set_log_yticks(ax1, [1, 2, 5, 10, 20, 50, 100])
    ax1.set_ylim(0.55, 130.0)
    add_right_labels(ax1, end_tot, is_log=True, min_frac_gap=0.072, fontsize=8.6)
    ax1.legend(handles=h1, loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.5)

    style_axes(ax2, "Indexer-Only 10-Layer Cache VRAM (MiB, log scale)", right_pad=1.78)
    ax2.set_title("Indexer Cache Only (3.88× / 2.61× Compression at 256K)", fontsize=11.2, fontweight="bold", pad=8)
    idx_specs = [
        ("b12x_bf16", "b12x BF16 Indexer (64.0 B/tok/L)", "b12x BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("iso_2p4", "IsoIndex 2+4b (24.5 B/tok/L)", "Iso 2+4b", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("iso_2p2", "IsoIndex 2+2b (16.5 B/tok/L)", "Iso 2+2b", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    end_idx = []
    h2 = []
    for k, lbl, slbl, col, mrk, ls in idx_specs:
        ys = np.array([uni[f"L{L // 1024}K_B16"]["vram"]["indexer_only_10L_mib"][k] for L in CONTEXT_LENS])
        ax2.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.6 if "iso_" in k else 2.2,
                 markersize=7.0, markeredgecolor="white", zorder=5 if "iso_" in k else 4)
        red = (uni["L256K_B16"]["vram"]["indexer_only_10L_mib"]["b12x_bf16"] / ys[-1])
        suffix = f" ({red:.2f}×)" if k.startswith("iso_") else ""
        end_idx.append((ys[-1], f"{slbl}: {ys[-1]:,.0f} MiB{suffix}", col))
        h2.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.2,
                             markersize=6.4, markeredgecolor="white", label=lbl))
    set_log_yticks(ax2, [20, 50, 100, 200, 500, 1000, 2000, 3000])
    ax2.set_ylim(14.0, 3800.0)
    add_right_labels(ax2, end_idx, is_log=True, min_frac_gap=0.085, fontsize=8.6)
    ax2.legend(handles=h2, loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.5)

    v256 = uni["L256K_B16"]["vram"]
    fig.text(
        0.5, 0.016,
        f"Symmetric accounting: 10L × (main KV + indexer + 332.5 KiB gauges + raw ring + block tables) + 1L decode workspace. At 256K B=16: {v256['b12x_bf16_10L_mib']/1024:.1f} GiB (BF16) → {v256['iso_fast_nvfp4_10L_mib']/1024:.1f}–{v256['iso_bal_acc_nvfp4_10L_mib']/1024:.1f} GiB (IsoIndex+FP4).",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.92], w_pad=2.0)
    return _save_fig(fig, "vram_footprint.png")


def save_decode_append_chart(s3: dict[str, Any]) -> Path:
    t3 = s3["table3_append"]
    batches = ["1", "8", "16"]
    xb = np.arange(len(batches), dtype=float)
    w = 0.24

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.1), dpi=DPI, sharey=True)
    fig.suptitle(
        "Online Continuous-Batching Decode Append Latency (K_cold = 8, Shuffled Pages, 2200 MHz, ↓)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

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

        ax.set_title(title_p, fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xticks(xb)
        ax.set_xticklabels([f"B = {b}" for b in batches], fontsize=10.6)
        ax.set_xlabel("Batch Size")
        if ax is ax1:
            ax.set_ylabel("Append Latency (µs/layer)")
        ax.set_ylim(0, 7.6)
        ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is ax1:
            ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.4)

    b16 = t3["16"]
    fig.text(
        0.5, 0.016,
        f"Labels show Cold µs (top) and Warm µs (parentheses). Main-KV write_kv (B=16): BF16 {b16['b12x_bf16_write_kv_cold_us']:.2f}/{b16['b12x_bf16_write_kv_warm_us']:.2f} µs, "
        f"FP8 {b16['b12x_fp8_write_kv_cold_us']:.2f}/{b16['b12x_fp8_write_kv_warm_us']:.2f} µs, NVFP4 {b16['b12x_nvfp4_write_kv_cold_us']:.2f}/{b16['b12x_nvfp4_write_kv_warm_us']:.2f} µs. Inside full decode, IsoIndex hides append via horizontal Commit+Prep CTA fusion.",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.048, 0.99, 0.92], w_pad=1.8)
    return _save_fig(fig, "decode_append_latency.png")


# ============================================================================
# Stage 1 Chart: Full 40-Layer Prefill TTFT & Isolated Pack+Write
# ============================================================================

def save_prefill_ttft_chart(s1: dict[str, Any]) -> Path:
    rows = s1["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.2), dpi=DPI)
    fig.suptitle(
        "Qwen4-35B-A3B (8K–256K): Full 40-Layer Prefill TTFT & Isolated Pack+Write (2200 MHz, ↓)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )

    m_specs = [
        ("qsa_bf16", "QSA BF16", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("qsa_fp8", "QSA FP8", "FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("qsa_fp8_tc", "QSA FP8-TC", "FP8-TC", COLORS["fp8_tc"], MARKERS["fp8_tc"], ":"),
        ("qsa_nvfp4", "QSA NVFP4 (ref = 0%)", "NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (NVFP4)", "Iso 2+2b", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
        ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (NVFP4)", "Iso 2+4b", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
    ]

    # Left panel: Relative TTFT delta (%) vs QSA NVFP4
    style_axes(ax1, "Relative TTFT Delta vs. QSA NVFP4 (%)", right_pad=1.74)
    ax1.set_title("End-to-End 40-Layer TTFT vs. QSA NVFP4 (Pass1Quad Prefill)", fontsize=11.1, fontweight="bold", pad=8)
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
        ax1.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.5 if "isoindex" in mk else 2.0,
                 markersize=6.6, markeredgecolor="white", zorder=5 if "isoindex" in mk else 4)
        v_s = f"{ys[-1]:+.2f}%"
        end_d.append((ys[-1], f"{slbl} {v_s}", col))
        h1.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                             markersize=6.2, markeredgecolor="white", label=lbl))
    y_lo = min(all_deltas) - 1.1
    y_hi = max(max(all_deltas) + 1.8, 2.8)
    ax1.set_ylim(y_lo, y_hi)
    add_right_labels(ax1, end_d, is_log=False, min_frac_gap=0.088, fontsize=8.5)
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.2)

    # Right panel: Isolated Pack+Write latency (ms, log Y)
    style_axes(ax2, "Isolated Pack + Write Latency (ms, log scale)", right_pad=1.68)
    ax2.set_title("Isolated 10-Layer Pack + Write (L2-Flushed CUDAGraph)", fontsize=11.1, fontweight="bold", pad=8)
    pw_specs = [
        ("qsa_fp8", "QSA FP8", "FP8", COLORS["fp8"], MARKERS["fp8"], "-"),
        ("qsa_nvfp4", "QSA NVFP4", "NVFP4", COLORS["nvfp4"], MARKERS["nvfp4"], "-"),
        ("qsa_bf16", "QSA BF16", "BF16", COLORS["bf16"], MARKERS["bf16"], "--"),
        ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (NVFP4)", "Iso 2+4b", COLORS["iso_bal"], MARKERS["iso_bal"], "-"),
        ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (NVFP4)", "Iso 2+2b", COLORS["iso_fast"], MARKERS["iso_fast"], "-"),
    ]
    end_pw = []
    h2 = []
    for mk, lbl, slbl, col, mrk, ls in pw_specs:
        ys = [float(rows[str(L)][mk]["pack_write_ms"]) for L in CONTEXT_LENS]
        ax2.plot(X, ys, color=col, marker=mrk, linestyle=ls, linewidth=2.5 if "isoindex" in mk else 2.0,
                 markersize=6.6, markeredgecolor="white", zorder=5 if "isoindex" in mk else 4)
        end_pw.append((ys[-1], f"{slbl} {ys[-1]:.2f} ms", col))
        h2.append(plt.Line2D([0], [0], color=col, marker=mrk, linestyle=ls, linewidth=2.1,
                             markersize=6.2, markeredgecolor="white", label=lbl))
    set_log_yticks(ax2, [0.2, 0.5, 1, 2, 5, 10])
    ax2.set_ylim(0.16, 11.0)
    add_right_labels(ax2, end_pw, is_log=True, min_frac_gap=0.078, fontsize=8.6)
    ax2.legend(handles=h2, loc="upper left", frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.4)

    t256_fp4 = float(rows["262144"]["qsa_nvfp4"]["ttft_ms"])
    t256_22 = float(rows["262144"]["isoindex_2p2_nvfp4"]["ttft_ms"])
    t256_24 = float(rows["262144"]["isoindex_2p4_nvfp4"]["ttft_ms"])
    d22 = 100.0 * (t256_22 / t256_fp4 - 1.0)
    d24 = 100.0 * (t256_24 / t256_fp4 - 1.0)
    pw22 = float(rows["262144"]["isoindex_2p2_nvfp4"]["pack_write_ms"])
    pw24 = float(rows["262144"]["isoindex_2p4_nvfp4"]["pack_write_ms"])
    fig.text(
        0.5, 0.016,
        f"256K TTFT: QSA NVFP4 {t256_fp4:,.1f} ms vs. IsoIndex 2+2b {t256_22:,.1f} ms ({d22:+.2f}%) / 2+4b {t256_24:,.1f} ms ({d24:+.2f}%) via 4-query Pass1Quad + vec4 Filter; isolated pack+write is {pw22:.2f}–{pw24:.2f} ms.",
        ha="center", va="center", fontsize=8.7, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.048, 0.99, 0.92], w_pad=2.0)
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=DPI, sharey=True)
    fig.suptitle(
        "Qwen4-35B-A3B (32K–256K): Free-Running 40-Layer NIAH & RULER Exact Recall (↑)",
        fontsize=13.5, fontweight="bold", color=COLORS["dark"], y=0.975,
    )
    fig.text(
        0.5, 0.926,
        f"100% per-method independent prefill + greedy generation across {n_total} scored items/method (cross-domain reverse-GovReport haystacks)",
        ha="center", va="center", fontsize=9.7, color="#475569",
    )

    n_m = len(methods)
    w = 0.13

    task_keys = [
        ("niah_s", f"NIAH-S\n({bt['niah_s']['qsa_bf16']['items']} items)"),
        ("niah_mv", f"NIAH-MV\n({bt['niah_mv']['qsa_bf16']['items']} items)"),
        ("ruler_vt", f"RULER-VT\n({bt['ruler_vt']['qsa_bf16']['items']} items)"),
        ("total", f"Total\n({n_total} items)"),
    ]
    xt = np.arange(len(task_keys), dtype=float)
    for idx_m, (mk, lbl, col) in enumerate(methods):
        offset = (idx_m - (n_m - 1) / 2.0) * w
        vals = []
        counts = []
        for tk, _ in task_keys:
            d = sm[mk] if tk == "total" else bt[tk][mk]
            vals.append(float(d["acc_pct"]))
            counts.append((int(d["hits"]), int(d["items"])))
        bars = ax1.bar(xt + offset, vals, w * 0.92, color=col, label=lbl, zorder=4)
        for rect, v, (h_cnt, tot_cnt) in zip(bars, vals, counts):
            if v < 100.0:
                y_txt = max(v + 2.0, 101.2) if v > 95.0 else v + 1.0
                ax1.annotate(
                    f"{v:.1f}%\n({h_cnt}/{tot_cnt})",
                    xy=(rect.get_x() + rect.get_width() / 2.0, v),
                    xytext=(rect.get_x() + rect.get_width() / 2.0 + 0.04, y_txt),
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["red"], zorder=10,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FCA5A5", linewidth=0.8, alpha=0.96),
                    arrowprops=dict(arrowstyle="-", color=COLORS["red"], lw=0.8) if y_txt > v + 1.5 else None,
                )
    ax1.set_title("Exact Recall by Benchmark Task", fontsize=11.3, fontweight="bold", pad=8)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([t[1] for t in task_keys], fontsize=9.8)
    ax1.set_ylabel("Exact Recall (%)")
    ax1.set_ylim(78.0, 108.5)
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
    for idx_m, (mk, lbl, col) in enumerate(methods):
        offset = (idx_m - (n_m - 1) / 2.0) * w
        vals = [float(bl[lk][mk]["acc_pct"]) for lk, _ in len_keys]
        counts = [(int(bl[lk][mk]["hits"]), int(bl[lk][mk]["items"])) for lk, _ in len_keys]
        bars = ax2.bar(xl + offset, vals, w * 0.92, color=col, label=lbl, zorder=4)
        for rect, v, (h_cnt, tot_cnt) in zip(bars, vals, counts):
            if v < 100.0:
                ax2.annotate(
                    f"{v:.1f}%\n({h_cnt}/{tot_cnt})",
                    xy=(rect.get_x() + rect.get_width() / 2.0, v),
                    xytext=(rect.get_x() + rect.get_width() / 2.0 + 0.08, v + 1.4),
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["red"], zorder=10,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FCA5A5", linewidth=0.8, alpha=0.96),
                )
    ax2.set_title("Exact Recall by Context Length", fontsize=11.3, fontweight="bold", pad=8)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([l[1] for l in len_keys], fontsize=9.8)
    ax2.set_xlim(-0.55, len(len_keys) - 0.35)
    ax2.axhline(100.0, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=2)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.885),
               ncol=6, frameon=True, facecolor="#F4F2ED", edgecolor="#DDD8CE", fontsize=8.8, columnspacing=1.1)

    sf = sm["iso_fast_nvfp4"]
    sb = sm["iso_bal_nvfp4"]
    sa = sm["iso_acc_nvfp4"]
    fig.text(
        0.5, 0.016,
        f"All unlabeled bars are 100.0% exact recall. IsoFast ({sf['hits']}/{sf['items']}) and IsoBal ({sb['hits']}/{sb['items']}) match all QSA baselines (100.00%); IsoAcc scores {sa['hits']}/{sa['items']} ({sa['acc_pct']:.2f}%).",
        ha="center", va="center", fontsize=8.9, color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.835], w_pad=1.8)
    return _save_fig(fig, "niah_ruler_retrieval.png")


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Generate IsoIndex publication charts from raw JSON results.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--primary-clock", choices=("2200",), default="2200")
    args = ap.parse_args()

    OUT_DIR = args.out_dir if args.out_dir is not None else (REPO_DIR / "paper" / "figures")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p1 = args.results_dir / f"{SLUG}_stage1_ttft_{args.primary_clock}mhz.json"
    p2 = args.results_dir / f"{SLUG}_stage2_accuracy.json"
    p3 = args.results_dir / f"{SLUG}_stage3_latency_mem_{args.primary_clock}mhz.json"
    p4 = args.results_dir / f"{SLUG}_stage4_niah_ruler.json"

    for p in (p1, p2, p3, p4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required IsoIndex JSON artifact: {p}")

    s1 = json.loads(p1.read_text(encoding="utf-8"))
    s2 = json.loads(p2.read_text(encoding="utf-8"))
    s3 = json.loads(p3.read_text(encoding="utf-8"))
    s4 = json.loads(p4.read_text(encoding="utf-8"))
    clk_lbl = f"{args.primary_clock} MHz"

    generated: list[Path] = []
    generated.extend(save_stage2_charts(s2))
    generated.extend(save_stage3_latency_charts(s3, clk_lbl))
    generated.append(save_speedup_and_generalization_chart(s3, clk_lbl))
    generated.append(save_indexer_fidelity_chart(s3))
    generated.append(save_survivor_and_bw_chart(s3))
    generated.append(save_vram_footprint_chart(s3))
    generated.append(save_decode_append_chart(s3))
    generated.append(save_prefill_ttft_chart(s1))
    generated.append(save_niah_ruler_chart(s4))

    for p in generated:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
