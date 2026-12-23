#!/usr/bin/env python3
"""
Deterministic paper table & metric generator directly from raw IsoIndex JSON results.

Zero hardcoded numbers — every table cell is derived deterministically from:
  - Stage 1: Full 40-layer prefill TTFT (capped-scratch 8M tiled primary + 25M fast-prefill Pareto)
  - Stage 2: End-to-end 40-layer KL / PPL / Top-1 accuracy on unseen GovReport (auto-loads n5 + pooled)
  - Stage 3: Interleaved L2-flushed paged decode latency (stock + unsorted b12x, ragged B=8,
             cross-domain GovReport), effective HBM / BF16-eq. BW, symmetric 10L VRAM, decode append
  - Stage 4: Free-running 40-layer NIAH-S, NIAH-MV, and RULER-VT exact recall (68 items)
  - Stage 5: Apples-to-apples scorer-only timing + direct Stage-1 selection fidelity (Recall/Jaccard/Mass/Credible-In)
  - Stage 6: Dual-gauge waterfall (A0..A4), Bachelier-Stein calibration & z-Pareto (B0..B3),
             and Offline MultiHopRAG vs. Zero-Cal Online Causal Chunk-0 calibration
  - Stage 7: Synthetic 64-head DeepSeek-V3.2 DSA head-scaling, gauge comparison, and SM120 latency

Generates standalone editorial LaTeX tables (`--out-tex-dir`) and optional Markdown previews
(`--out-md` / `--inject-md`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_SLUG = "qwen4_35b_a3b_isoindex"

CONTEXT_LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
LENGTH_LABELS = {
    8192: "8K",
    16384: "16K",
    32768: "32K",
    65536: "64K",
    131072: "128K",
    262144: "256K",
}

STAGE1_METHODS = [
    ("qsa_bf16", "QSA BF16", False),
    ("qsa_fp8", "QSA FP8", False),
    ("qsa_fp8_tc", "QSA FP8-TC", False),
    ("qsa_nvfp4", "QSA NVFP4", False),
    ("isoindex_2p2_nvfp4", "IsoIndex 2+2b (NVFP4)", True),
    ("isoindex_2p4_nvfp4", "IsoIndex 2+4b (NVFP4)", True),
]

STAGE2_BASELINES = [
    ("qsa_fp8", "QSA FP8", False),
    ("qsa_nvfp4", "QSA NVFP4", False),
]

STAGE2_ISO_BF16 = [
    ("iso_fast_bf16", "IsoFast + BF16", False),
    ("iso_bal_bf16", "IsoBal + BF16", True),
    ("iso_acc_bf16", "IsoAcc + BF16", False),
]

STAGE2_ISO_NVFP4 = [
    ("iso_fast_nvfp4", "IsoFast + NVFP4", False),
    ("iso_bal_nvfp4", "IsoBal + NVFP4", True),
    ("iso_acc_nvfp4", "IsoAcc + NVFP4", False),
]

STAGE4_METHODS = [
    ("qsa_bf16", "QSA BF16", False),
    ("qsa_fp8", "QSA FP8", False),
    ("qsa_nvfp4", "QSA NVFP4", False),
    ("iso_fast_nvfp4", r"IsoFast + NVFP4 (2+2b, $z{=}1.0$)", True),
    ("iso_bal_nvfp4", r"IsoBal + NVFP4 (2+4b, $z{=}1.0$)", True),
    ("iso_acc_nvfp4", r"IsoAcc + NVFP4 (2+4b, $z{=}1.5$)", False),
]


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite metric {name}: {val!r}")
    return f


def _len_lbl(L: int) -> str:
    return LENGTH_LABELS.get(int(L), f"{int(L) // 1024}K")


def _sample_sd(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def load_isoindex_jsons(
    results_dir: Path,
    slug: str = DEFAULT_SLUG,
    primary_clock: str = "2200",
) -> dict[str, Any]:
    p1_tiled = results_dir / f"{slug}_stage1_ttft_tiled_{primary_clock}mhz.json"
    p1_fast = results_dir / f"{slug}_stage1_ttft_{primary_clock}mhz.json"
    p2_n5 = results_dir / f"{slug}_stage2_accuracy_n5.json"
    p2_base = results_dir / f"{slug}_stage2_accuracy.json"
    p3 = results_dir / f"{slug}_stage3_latency_mem_{primary_clock}mhz.json"
    p4 = results_dir / f"{slug}_stage4_niah_ruler.json"
    p5 = results_dir / f"{slug}_stage5_forensics_recall.json"
    p6 = results_dir / f"{slug}_stage6_ablations.json"
    p7 = results_dir / "isoindex_stage7_dsa_validation.json"

    p1 = p1_tiled if p1_tiled.exists() else p1_fast
    p2 = p2_n5 if p2_n5.exists() else p2_base

    for p in (p1, p2, p3, p4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required IsoIndex JSON artifact: {p}")

    return {
        "clock": f"{primary_clock} MHz",
        "s1": json.loads(p1.read_text(encoding="utf-8")),
        "s1_fast": json.loads(p1_fast.read_text(encoding="utf-8")) if (p1_tiled.exists() and p1_fast.exists()) else None,
        "s2": json.loads(p2.read_text(encoding="utf-8")),
        "s3": json.loads(p3.read_text(encoding="utf-8")),
        "s4": json.loads(p4.read_text(encoding="utf-8")),
        "s5": json.loads(p5.read_text(encoding="utf-8")) if p5.exists() else None,
        "s6": json.loads(p6.read_text(encoding="utf-8")) if p6.exists() else None,
        "s7": json.loads(p7.read_text(encoding="utf-8")) if p7.exists() else None,
    }


def _cfg_md_label(key: str) -> str:
    if key in ("ragged_b8", "Ragged_B8"):
        return "**Ragged $B=8$**"
    if key.startswith("Gov_"):
        rest = key[4:]
        L_part, B_part = rest.split("_")
        return f"Gov {L_part[1:]}, $B={B_part[1:]}$"
    if key.startswith("DSA64_"):
        rest = key[6:]
        L_part, B_part = rest.split("_")
        return f"DSA64 {L_part[1:]}, $B={B_part[1:]}$"
    L_part, B_part = key.split("_")
    return f"{L_part[1:]}, $B={B_part[1:]}$"


def _cfg_tex_label(key: str) -> str:
    if key in ("ragged_b8", "Ragged_B8"):
        return r"\textbf{Ragged $B{=}8$}"
    if key.startswith("Gov_"):
        rest = key[4:]
        L_part, B_part = rest.split("_")
        return rf"Gov {L_part[1:]}, $B{{=}}{B_part[1:]}$"
    if key.startswith("DSA64_"):
        rest = key[6:]
        L_part, B_part = rest.split("_")
        return rf"DSA64 {L_part[1:]}, $B{{=}}{B_part[1:]}$"
    L_part, B_part = key.split("_")
    return rf"{L_part[1:]}, $B{{=}}{B_part[1:]}$"


def _bw_gbps(tot_tokens: int, bytes_per_tok: float, us: float) -> float:
    return _check_finite((tot_tokens * bytes_per_tok) / (us * 1e3), "bw_gbps")


# ============================================================================
# Deterministic LaTeX Wrapper
# ============================================================================

def _tex_wrap(
    colspec: str,
    header: str,
    body_lines: list[str],
    fontsize: str = r"\footnotesize",
    tabcolsep: str = "3.0pt",
    super_header: str | None = None,
    super_cmidrule: str | None = None,
) -> str:
    hdr_block = []
    if super_header is not None:
        hdr_block.append(r"\rowcolor{cardbg}")
        hdr_block.append(super_header + r" \\")
        if super_cmidrule is not None:
            hdr_block.append(r"\arrayrulecolor{rulelight}" + super_cmidrule)
    hdr_block.append(r"\rowcolor{cardbg}")
    hdr_block.append(r"\rule{0pt}{10pt}" + header + r" \\[2pt]")
    lines = [
        "% Auto-generated by scripts/populate_paper_metrics.py -- do not edit by hand.",
        "{%",
        r"\sffamily",
        fontsize,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\setlength{\extrarowheight}{2pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}",
        r"\arrayrulecolor{ink}\toprule[0.9pt]",
        *hdr_block,
        r"\arrayrulecolor{rulelight}\midrule[0.5pt]",
        *body_lines,
        r"\arrayrulecolor{ink}\bottomrule[0.9pt]",
        r"\arrayrulecolor{black}",
        r"\end{tabularx}%",
        "}",
    ]
    return "\n".join(lines) + "\n"


# ============================================================================
# Stage 2: Live 40-Layer Accuracy (auto-loads n5 + pooled_all_spans)
# ============================================================================

def tex_table_live_accuracy(s2: dict[str, Any]) -> str:
    by_l = s2["by_length"]
    lengths = [int(k) for k in sorted(by_l.keys(), key=int)]
    has_pooled = "pooled_all_spans" in s2
    pooled = s2.get("pooled_all_spans", {})
    n_pool = int(pooled["qsa_bf16"]["n_spans"]) if has_pooled else 0

    hdr_cols = [rf"\textbf{{{_len_lbl(L)} ($n{{=}}{int(by_l[str(L)]['qsa_bf16']['n_spans'])}$)}}" for L in lengths]
    if has_pooled:
        hdr_cols.append(rf"\textbf{{Pooled ($n{{=}}{n_pool}$)}}")
    ncols = 1 + len(hdr_cols)
    header = r"\textbf{Method} & " + " & ".join(hdr_cols)

    rows = []
    ref_ppls = [f"{by_l[str(L)]['qsa_bf16']['ppl']:.2f}" for L in lengths]
    if has_pooled:
        ref_ppls.append(f"{pooled['qsa_bf16']['ppl']:.2f}")
    rows.append(r"\textit{\textcolor{muted}{Reference QSA BF16 PPL}} & " + " & ".join(ref_ppls) + r" \\")

    groups = [
        ("Native QSA baselines", STAGE2_BASELINES),
        ("IsoIndex + BF16 main KV", STAGE2_ISO_BF16),
        ("IsoIndex + NVFP4 main KV", STAGE2_ISO_NVFP4),
    ]
    blocks = [
        (r"\textbf{\textcolor{ink}{KL Divergence ($\times 10^{-3}$ nats/tok, mean $\pm$ SE, $\downarrow$)}}", "kl"),
        (r"\textbf{\textcolor{ink}{Top-1 Token Agreement (\%, mean $\pm$ SE, $\uparrow$)}}", "top1"),
        (r"\textbf{\textcolor{ink}{Perplexity Shift ($\Delta$PPL vs.\ QSA BF16, $\rightarrow 0$)}}", "dppl"),
    ]

    for blk_hdr, metric in blocks:
        rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        rows.append(rf"\rowcolor{{cardbg}}\multicolumn{{{ncols}}}{{l}}{{{blk_hdr}}} \\")
        for g_idx, (g_lbl, grp) in enumerate(groups):
            if g_idx > 0:
                rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.3pt]")
            rows.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{\textcolor{{muted}}{{{g_lbl}}}}}}} \\")
            for mk, mlbl, bold in grp:
                lbl = rf"\textbf{{{mlbl}}}" if bold else mlbl
                vals = []
                for L in lengths:
                    entry = by_l[str(L)][mk]
                    ref = by_l[str(L)]["qsa_bf16"]
                    n = len(entry["kl_per_span"])
                    if metric == "kl":
                        kl_m = float(entry["kl"]) * 1e3
                        kl_se = (_sample_sd(entry["kl_per_span"]) / math.sqrt(n)) * 1e3
                        vals.append(f"${kl_m:.2f} \\pm {kl_se:.2f}$")
                    elif metric == "top1":
                        t1_m = float(entry["top1"]) * 100.0
                        t1_se = (_sample_sd(entry["top1_per_span"]) / math.sqrt(n)) * 100.0
                        vals.append(f"${t1_m:.1f} \\pm {t1_se:.1f}$")
                    else:
                        dppl = float(entry["ppl"]) - float(ref["ppl"])
                        v_s = "0.00" if abs(round(dppl, 2)) == 0.0 else f"{dppl:+.2f}"
                        vals.append(f"${v_s}$")
                if has_pooled:
                    all_kl = [float(x) for L in lengths for x in by_l[str(L)][mk]["kl_per_span"]]
                    all_t1 = [float(x) for L in lengths for x in by_l[str(L)][mk]["top1_per_span"]]
                    pe = pooled[mk]
                    pref = pooled["qsa_bf16"]
                    if metric == "kl":
                        kl_m = float(np.mean(all_kl)) * 1e3
                        kl_se = (_sample_sd(all_kl) / math.sqrt(len(all_kl))) * 1e3
                        vals.append(rf"\textbf{{{kl_m:.2f}}} $\pm$ \textbf{{{kl_se:.2f}}}")
                    elif metric == "top1":
                        t1_m = float(np.mean(all_t1)) * 100.0
                        t1_se = (_sample_sd(all_t1) / math.sqrt(len(all_t1))) * 100.0
                        vals.append(rf"\textbf{{{t1_m:.1f}}} $\pm$ \textbf{{{t1_se:.1f}}}")
                    else:
                        dppl = float(pe["ppl"]) - float(pref["ppl"])
                        if abs(round(dppl, 2)) == 0.0:
                            vals.append(r"\textbf{0.00}")
                        else:
                            sign = "$+$" if dppl > 0 else "$-$"
                            vals.append(rf"\textbf{{{sign}{abs(dppl):.2f}}}")
                prefix = r"\rowcolor{rowwash}" if mk in ("iso_bal_bf16", "iso_bal_nvfp4") else ""
                rows.append(prefix + lbl + " & " + " & ".join(vals) + r" \\")

    rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
    rows.append(
        rf"\rowcolor{{cardbg}}\multicolumn{{{ncols}}}{{l}}{{\textbf{{\textcolor{{ink}}{{Paired $\Delta$KL vs.\ QSA NVFP4 ($\times 10^{{-3}}$ nats/tok, mean $\pm$ SE, $\rightarrow 0$)}}}}}} \\"
    )
    for mk, mlbl, bold in STAGE2_ISO_NVFP4:
        lbl = rf"\textbf{{{mlbl}}}" if bold else mlbl
        vals = []
        for L in lengths:
            entry = by_l[str(L)][mk]
            nv = by_l[str(L)]["qsa_nvfp4"]
            diffs = [float(a) - float(b) for a, b in zip(entry["kl_per_span"], nv["kl_per_span"])]
            dm = float(np.mean(diffs)) * 1e3
            dse = (_sample_sd(diffs) / math.sqrt(len(diffs))) * 1e3
            vals.append(f"${dm:+.2f} \\pm {dse:.2f}$")
        if has_pooled:
            all_diffs = [
                float(a) - float(b)
                for L in lengths
                for a, b in zip(by_l[str(L)][mk]["kl_per_span"], by_l[str(L)]["qsa_nvfp4"]["kl_per_span"])
            ]
            dm = float(np.mean(all_diffs)) * 1e3
            dse = (_sample_sd(all_diffs) / math.sqrt(len(all_diffs))) * 1e3
            sign = "$+$" if dm >= 0 else "$-$"
            vals.append(rf"\textbf{{{sign}{abs(dm):.2f}}} $\pm$ \textbf{{{dse:.2f}}}")
        prefix = r"\rowcolor{rowwash}" if mk == "iso_bal_nvfp4" else ""
        rows.append(prefix + lbl + " & " + " & ".join(vals) + r" \\")

    return _tex_wrap("l" + "Y" * len(hdr_cols), header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def tex_table_live_accuracy_compact(s2: dict[str, Any]) -> str:
    by_l = s2["by_length"]
    pooled = s2["pooled_all_spans"]
    lengths = [int(k) for k in sorted(by_l.keys(), key=int)]
    header = (
        r"\textbf{Method} & \textbf{\isohead{Pooled KL\\($\times 10^{-3}$, $\downarrow$)}} & "
        r"\textbf{\isohead{256K KL\\($\times 10^{-3}$, $\downarrow$)}} & "
        r"\textbf{\isohead{Pooled Top-1\\(\%, $\uparrow$)}} & "
        r"\textbf{\isohead{Pooled\\$\Delta$PPL}} & "
        r"\textbf{\isohead{Paired $\Delta$KL vs.\ NVFP4\\($\times 10^{-3}$, $\rightarrow 0$)}} & "
        r"\textbf{\isohead{Paired\\$t$-stat}}"
    )
    groups = [
        ("Native QSA baselines (BF16 Stage-1 indexer)", STAGE2_BASELINES, False),
        ("IsoIndex + BF16 main KV", STAGE2_ISO_BF16, False),
        ("IsoIndex + NVFP4 main KV", STAGE2_ISO_NVFP4, True),
    ]
    rows = []
    for g_idx, (g_lbl, grp, show_paired) in enumerate(groups):
        if g_idx > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{\textcolor{{muted}}{{{g_lbl}}}}}}} \\")
        for mk, mlbl, bold in grp:
            lbl = rf"\textbf{{{mlbl}}}" if bold else mlbl
            all_kl = [float(x) for L in lengths for x in by_l[str(L)][mk]["kl_per_span"]]
            all_t1 = [float(x) for L in lengths for x in by_l[str(L)][mk]["top1_per_span"]]
            kl_m = float(np.mean(all_kl)) * 1e3
            kl_se = (_sample_sd(all_kl) / math.sqrt(len(all_kl))) * 1e3
            e256 = by_l["262144"][mk]
            kl256_m = float(e256["kl"]) * 1e3
            kl256_se = (_sample_sd(e256["kl_per_span"]) / math.sqrt(len(e256["kl_per_span"]))) * 1e3
            t1_m = float(np.mean(all_t1)) * 100.0
            t1_se = (_sample_sd(all_t1) / math.sqrt(len(all_t1))) * 100.0
            dppl = float(pooled[mk]["ppl"]) - float(pooled["qsa_bf16"]["ppl"])
            dppl_s = "0.00" if abs(round(dppl, 2)) == 0.0 else f"${dppl:+.2f}$"
            if show_paired:
                diffs = [
                    float(a) - float(b)
                    for L in lengths
                    for a, b in zip(by_l[str(L)][mk]["kl_per_span"], by_l[str(L)]["qsa_nvfp4"]["kl_per_span"])
                ]
                dm = float(np.mean(diffs)) * 1e3
                dse = (_sample_sd(diffs) / math.sqrt(len(diffs))) * 1e3
                t_val = dm / dse if dse > 0 else 0.0
                p_s = f"${dm:+.2f} \\pm {dse:.2f}$"
                t_s = f"${t_val:+.2f}$"
            else:
                p_s = "---"
                t_s = "---"
            prefix = r"\rowcolor{rowwash}" if mk in ("iso_bal_bf16", "iso_bal_nvfp4") else ""
            rows.append(
                f"{prefix}{lbl} & ${kl_m:.2f} \\pm {kl_se:.2f}$ & ${kl256_m:.2f} \\pm {kl256_se:.2f}$ & "
                f"${t1_m:.1f} \\pm {t1_se:.1f}$ & {dppl_s} & {p_s} & {t_s} \\\\"
            )
    return _tex_wrap("lYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.4pt")


# ============================================================================
# Stage 3: Paged Decode, Cross-Domain, Fidelity, Bandwidth, VRAM, Append
# ============================================================================

def _decode_row_tex_compact(key: str, r: dict[str, Any], highlight: bool = False) -> str:
    sp_s1_st = _check_finite(r["b12x_nvfp4_s1"] / r["iso_bal_s1"], f"sp_s1_st:{key}")
    sp_s1_un = _check_finite(r["b12x_unsorted_s1"] / r["iso_bal_s1"], f"sp_s1_un:{key}")
    sp_e2e_st = _check_finite(r["b12x_nvfp4_full"] / r["iso_bal_full"], f"sp_e2e_st:{key}")
    sp_e2e_un = _check_finite(r["b12x_nvfp4_unsorted_full"] / r["iso_bal_full"], f"sp_e2e_un:{key}")
    prefix = r"\rowcolor{rowwash}" if highlight else ""
    s1_un_s = rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp_s1_un:.2f}}}}}" if round(sp_s1_un, 2) > 1.0 else f"{sp_s1_un:.2f}"
    e2e_un_s = rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp_e2e_un:.2f}}}}}" if round(sp_e2e_un, 2) > 1.0 else f"{sp_e2e_un:.2f}"
    return (
        f"{prefix}{_cfg_tex_label(key)} & {r['b12x_bf16_full']:.1f} & {r['b12x_nvfp4_full']:.1f} & "
        f"{r['b12x_nvfp4_unsorted_full']:.1f} & {r['b12x_nvfp4_s1']:.1f} & {r['b12x_unsorted_s1']:.1f} & "
        f"\\textbf{{{r['iso_bal_s1']:.1f}}} & \\textbf{{{r['iso_bal_full']:.1f}}} & "
        f"{sp_s1_st:.2f} / {s1_un_s} & {sp_e2e_st:.2f} / {e2e_un_s} & "
        f"{r['iso_bal_surv']:.1f} / {r['iso_acc_surv']:.1f} \\\\"
    )


def _decode_row_tex_full(key: str, r: dict[str, Any], highlight: bool = False) -> str:
    sp_s1_st = _check_finite(r["b12x_nvfp4_s1"] / r["iso_bal_s1"], f"sp_s1_st:{key}")
    sp_s1_un = _check_finite(r["b12x_unsorted_s1"] / r["iso_bal_s1"], f"sp_s1_un:{key}")
    sp_e2e_st = _check_finite(r["b12x_nvfp4_full"] / r["iso_bal_full"], f"sp_e2e_st:{key}")
    sp_e2e_un = _check_finite(r["b12x_nvfp4_unsorted_full"] / r["iso_bal_full"], f"sp_e2e_un:{key}")
    prefix = r"\rowcolor{rowwash}" if highlight else ""
    return (
        f"{prefix}{_cfg_tex_label(key)} & {r['b12x_bf16_full']:.1f} & {r['b12x_nvfp4_full']:.1f} & "
        f"{r['b12x_nvfp4_unsorted_full']:.1f} & {r['b12x_nvfp4_s1']:.1f} & {r['b12x_unsorted_s1']:.1f} & "
        f"{r['iso_fast_s1']:.1f} & \\textbf{{{r['iso_bal_s1']:.1f}}} & {r['iso_acc_s1']:.1f} & "
        f"{r['iso_fast_full']:.1f} & \\textbf{{{r['iso_bal_full']:.1f}}} & {r['iso_acc_full']:.1f} & "
        f"{r['iso_bal_surv']:.1f} / {r['iso_acc_surv']:.1f} \\\\"
    )


def _tex_decode_table_compact(items: list[tuple[str, dict[str, Any], bool]], sep_every_3: bool = True) -> str:
    super_header = (
        r"& \multicolumn{5}{c}{\textbf{\rule{0pt}{9.5pt}\texttt{b12x} QSA ($\mu$s/layer)}} & "
        r"\multicolumn{2}{c}{\textbf{IsoBal ($\mu$s/layer)}} & "
        r"\multicolumn{2}{c}{\textbf{IsoBal Speedup ($\times$)}} & "
    )
    super_cmidrule = r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}"
    header = (
        r"\textbf{Config} & \textbf{\isohead{BF16\\E2E}} & \textbf{\isohead{FP4 E2E\\(St)}} & \textbf{\isohead{FP4 E2E\\(Un)}} & "
        r"\textbf{\isohead{St.\\S1}} & \textbf{\isohead{Un.\\S1}} & "
        r"\textbf{S1} & \textbf{E2E} & "
        r"\textbf{\isohead{S1\\St / Un}} & \textbf{\isohead{vs.\ FP4 E2E\\St / Un}} & \textbf{\isohead{Surv\%\\$z{=}1.0 / 1.5$}}"
    )
    rows = []
    for idx, (key, r, hl) in enumerate(items):
        if key == "ragged_b8":
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif sep_every_3 and idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        rows.append(_decode_row_tex_compact(key, r, highlight=hl))
    return _tex_wrap(
        "lYYYYYYYccc",
        header,
        rows,
        fontsize=r"\scriptsize",
        tabcolsep="2.1pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def _tex_decode_table_full(items: list[tuple[str, dict[str, Any], bool]], sep_every_3: bool = True) -> str:
    super_header = (
        r"& \multicolumn{5}{c}{\textbf{\rule{0pt}{9.5pt}\texttt{b12x} QSA ($\mu$s/layer)}} & "
        r"\multicolumn{3}{c}{\textbf{IsoIndex S1 ($\mu$s/layer)}} & "
        r"\multicolumn{3}{c}{\textbf{IsoIndex E2E ($\mu$s/layer)}} & "
    )
    super_cmidrule = r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}"
    header = (
        r"\textbf{Config} & \textbf{\isohead{BF16\\E2E}} & \textbf{\isohead{FP4\\E2E (St)}} & \textbf{\isohead{FP4\\E2E (Un)}} & "
        r"\textbf{\isohead{St.\\S1}} & \textbf{\isohead{Un.\\S1}} & "
        r"\textbf{Fast} & \textbf{Bal} & \textbf{Acc} & "
        r"\textbf{Fast} & \textbf{Bal} & \textbf{Acc} & "
        r"\textbf{\isohead{Surv\%\\$z{=}1.0 / 1.5$}}"
    )
    rows = []
    for idx, (key, r, hl) in enumerate(items):
        if key == "ragged_b8":
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif sep_every_3 and idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        rows.append(_decode_row_tex_full(key, r, highlight=hl))
    return _tex_wrap(
        "l" + "Y" * 11 + "c",
        header,
        rows,
        fontsize=r"\scriptsize",
        tabcolsep="2.0pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def tex_table_paged_decode(s3: dict[str, Any]) -> str:
    main_keys = [
        "L8K_B1", "L8K_B8", "L8K_B16",
        "L64K_B1", "L64K_B8", "L64K_B16",
        "L128K_B1", "L128K_B8", "L128K_B16",
        "L256K_B1", "L256K_B8", "L256K_B16",
    ]
    items = [(k, s3["uniform"][k], k.startswith("L256K_")) for k in main_keys]
    items.append(("ragged_b8", s3["ragged_b8"], True))
    return _tex_decode_table_compact(items, sep_every_3=True)


def tex_table_paged_decode_full(s3: dict[str, Any]) -> str:
    items = [(k, r, k.startswith("L256K_")) for k, r in s3["uniform"].items()]
    items.append(("ragged_b8", s3["ragged_b8"], True))
    return _tex_decode_table_full(items, sep_every_3=True)


def tex_table_cross_domain_govreport(s3: dict[str, Any]) -> str:
    items = [(k, r, k == "Gov_L256K_B16") for k, r in s3["cross_domain_govreport"].items()]
    return _tex_decode_table_compact(items, sep_every_3=True)


def tex_table_indexer_fidelity(s3: dict[str, Any]) -> str:
    rows_spec = [
        ("L8K_B16", s3["uniform"]["L8K_B16"], False),
        ("L16K_B16", s3["uniform"]["L16K_B16"], False),
        ("L32K_B16", s3["uniform"]["L32K_B16"], False),
        ("L64K_B16", s3["uniform"]["L64K_B16"], False),
        ("L128K_B16", s3["uniform"]["L128K_B16"], False),
        ("L256K_B16", s3["uniform"]["L256K_B16"], True),
        ("ragged_b8", s3["ragged_b8"], False),
        ("Gov_L128K_B16", s3["cross_domain_govreport"]["Gov_L128K_B16"], False),
        ("Gov_L256K_B16", s3["cross_domain_govreport"]["Gov_L256K_B16"], True),
    ]
    header = (
        r"\textbf{Config} & \textbf{\isohead{Surv \%\\($z{=}1.0 / 1.5$)}} & "
        r"\textbf{\isohead{Exact Recall@512 (\%)\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{Score Capture (\%)\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{RL2 (BF16 Main KV)\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{RL2 (NVFP4 Main KV)\\(\texttt{b12x} FP4 / IsoBal)}}"
    )
    rows = []
    for key, r, hl in rows_spec:
        if key in ("ragged_b8", "Gov_L128K_B16"):
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(key)} & {r['iso_bal_surv']:.1f} / {r['iso_acc_surv']:.1f} & "
            f"{r['iso_fast_recall512_pct']:.1f} / \\textbf{{{r['iso_bal_recall512_pct']:.1f}}} / {r['iso_acc_recall512_pct']:.1f} & "
            f"{r['iso_fast_score_capture_pct']:.2f} / \\textbf{{{r['iso_bal_score_capture_pct']:.2f}}} / {r['iso_acc_score_capture_pct']:.2f} & "
            f"{r['iso_fast_pure_bf16_rl2']:.3f} / \\textbf{{{r['iso_bal_pure_bf16_rl2']:.3f}}} / {r['iso_acc_pure_bf16_rl2']:.3f} & "
            f"{r['b12x_nvfp4_rl2_vs_qsa']:.3f} / {r['iso_bal_rl2_vs_qsa']:.3f} \\\\"
        )
    return _tex_wrap("lYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.4pt")


def tex_table_effective_bw(s3: dict[str, Any]) -> str:
    shapes = [
        ("L128K_B8", s3["uniform"]["L128K_B8"], False),
        ("L128K_B16", s3["uniform"]["L128K_B16"], False),
        ("L256K_B8", s3["uniform"]["L256K_B8"], False),
        ("L256K_B16", s3["uniform"]["L256K_B16"], True),
        ("Gov_L256K_B16", s3["cross_domain_govreport"]["Gov_L256K_B16"], False),
    ]
    header = (
        r"\textbf{Config} & \textbf{\isohead{\texttt{b12x} St.\\S1 (GB/s)}} & "
        r"\textbf{\isohead{\texttt{b12x} Un.\\S1 (GB/s)}} & "
        r"\textbf{\isohead{\texttt{b12x} TriBF16$^*$\\(GB/s)}} & "
        r"\textbf{\isohead{IsoFast\\Actual (GB/s)}} & \textbf{\isohead{IsoBal\\Actual (GB/s)}} & "
        r"\textbf{\isohead{IsoFast\\BF16-Eq. (GB/s)}} & \textbf{\isohead{IsoBal\\BF16-Eq. (GB/s)}}"
    )
    rows = []
    for key, r, hl in shapes:
        if key.startswith("Gov_"):
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        tot_tok = int(r["vram"]["tot_tokens"])
        bw_s1 = _bw_gbps(tot_tok, 64.0, r["b12x_nvfp4_s1"])
        bw_uns = _bw_gbps(tot_tok, 64.0, r["b12x_unsorted_s1"])
        bw_tri = _bw_gbps(tot_tok, 64.0, r["b12x_score_triton_tiled_bf16_kernel_only"])
        b_f = 8.5 + (r["iso_fast_surv"] / 100.0) * 16.5
        b_b = 8.5 + (r["iso_bal_surv"] / 100.0) * 24.5
        bw_f_act = _bw_gbps(tot_tok, b_f, r["iso_fast_s1"])
        bw_b_act = _bw_gbps(tot_tok, b_b, r["iso_bal_s1"])
        bw_f_eq = _bw_gbps(tot_tok, 64.0, r["iso_fast_s1"])
        bw_b_eq = _bw_gbps(tot_tok, 64.0, r["iso_bal_s1"])
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(key)} & {bw_s1:,.1f} & {bw_uns:,.1f} & {bw_tri:,.1f} & "
            f"{bw_f_act:,.1f} & {bw_b_act:,.1f} & \\textbf{{{bw_f_eq:,.1f}}} & \\textbf{{{bw_b_eq:,.1f}}} \\\\"
        )
    return _tex_wrap("lYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def tex_table_vram_footprint(s3: dict[str, Any]) -> str:
    rows_spec = [
        ("L8K_B1", s3["uniform"]["L8K_B1"], False),
        ("L32K_B8", s3["uniform"]["L32K_B8"], False),
        ("L64K_B16", s3["uniform"]["L64K_B16"], False),
        ("ragged_b8", s3["ragged_b8"], False),
        ("L128K_B16", s3["uniform"]["L128K_B16"], False),
        ("L256K_B16", s3["uniform"]["L256K_B16"], True),
    ]
    super_header = (
        r"& & \multicolumn{5}{c}{\textbf{\rule{0pt}{9.5pt}Total 10-Layer QSA VRAM (GiB)}} & & "
        r"\multicolumn{2}{c}{\textbf{Indexer-Only 10L}}"
    )
    super_cmidrule = r"\cmidrule(lr){3-7}\cmidrule(lr){9-10}"
    header = (
        r"\textbf{Config} & \textbf{Tokens} & \textbf{BF16} & \textbf{FP8} & \textbf{FP4} & "
        r"\textbf{\isohead{IsoFast\\(+FP4)}} & \textbf{\isohead{IsoBal/Acc\\(+FP4)}} & \textbf{\isohead{Total vs.\ BF16\\(2+2b / 2+4b)}} & "
        r"\textbf{\isohead{\texttt{b12x} / 2+2b /\\2+4b (MiB)}} & \textbf{\isohead{Indexer Red.\\(2+2b / 2+4b)}}"
    )
    rows = []
    for key, r, hl in rows_spec:
        if key == "ragged_b8":
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        v = r["vram"]
        idx = v["indexer_only_10L_mib"]
        red_f = v["b12x_bf16_10L_mib"] / v["iso_fast_nvfp4_10L_mib"]
        red_b = v["b12x_bf16_10L_mib"] / v["iso_bal_acc_nvfp4_10L_mib"]
        ired_22 = idx["b12x_bf16"] / idx["iso_2p2"]
        ired_24 = idx["b12x_bf16"] / idx["iso_2p4"]
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(key)} & {v['tot_tokens']:,} & {v['b12x_bf16_10L_mib']/1024.0:.2f} & "
            f"{v['b12x_fp8_10L_mib']/1024.0:.2f} & {v['b12x_nvfp4_10L_mib']/1024.0:.2f} & "
            f"\\textbf{{{v['iso_fast_nvfp4_10L_mib']/1024.0:.2f}}} & \\textbf{{{v['iso_bal_acc_nvfp4_10L_mib']/1024.0:.2f}}} & "
            f"{red_f:.2f} / {red_b:.2f}$\\times$ & "
            f"{idx['b12x_bf16']:,.1f} / {idx['iso_2p2']:,.1f} / {idx['iso_2p4']:,.1f} & "
            f"\\textbf{{{ired_22:.2f} / {ired_24:.2f}$\\times$}} \\\\"
        )
    return _tex_wrap(
        "lcYYYYYYcc",
        header,
        rows,
        fontsize=r"\scriptsize",
        tabcolsep="1.6pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def tex_table_decode_append(s3: dict[str, Any]) -> str:
    t3 = s3["table3_append"]
    header = (
        r"\textbf{Batch} & \textbf{Append Mode} & \textbf{\isohead{\texttt{b12x} BF16\\Cold / Warm ($\mu$s)}} & "
        r"\textbf{\isohead{Iso 2+2b\\Cold / Warm ($\mu$s)}} & \textbf{\isohead{Iso 2+4b\\Cold / Warm ($\mu$s)}}"
    )
    rows = []
    for b_idx, b in enumerate(("1", "8", "16")):
        if b_idx > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        e = t3[b]
        st = e["staggered_per_step"]
        si = e["simultaneous_all_close"]
        mode_lbl = "Staggered (75/25)" if b == "1" else r"Staggered ($B/4$ close)"
        def _fmt_pair(c_v: float, w_v: float, c_win: bool, w_win: bool) -> str:
            cs = rf"\textbf{{{c_v:.2f}}}" if c_win else f"{c_v:.2f}"
            ws = rf"\textbf{{{w_v:.2f}}}" if w_win else f"{w_v:.2f}"
            return f"{cs} / {ws}"
        c_min = min(st["b12x_bf16_cold_us"], st["iso_2p2_cold_us"], st["iso_2p4_cold_us"])
        w_min = min(st["b12x_bf16_warm_us"], st["iso_2p2_warm_us"], st["iso_2p4_warm_us"])
        rows.append(
            f"\\rowcolor{{rowwash}}\\textbf{{$B{{=}}{b}$}} & {mode_lbl} & "
            f"{_fmt_pair(st['b12x_bf16_cold_us'], st['b12x_bf16_warm_us'], st['b12x_bf16_cold_us'] <= c_min + 1e-6, st['b12x_bf16_warm_us'] <= w_min + 1e-6)} & "
            f"{_fmt_pair(st['iso_2p2_cold_us'], st['iso_2p2_warm_us'], st['iso_2p2_cold_us'] <= c_min + 1e-6, st['iso_2p2_warm_us'] <= w_min + 1e-6)} & "
            f"{_fmt_pair(st['iso_2p4_cold_us'], st['iso_2p4_warm_us'], st['iso_2p4_cold_us'] <= c_min + 1e-6, st['iso_2p4_warm_us'] <= w_min + 1e-6)} \\\\"
        )
        if "non_close_step" in st:
            nc = st["non_close_step"]
            c_min_n = min(nc["b12x_bf16_cold_us"], nc["iso_2p2_cold_us"], nc["iso_2p4_cold_us"])
            w_min_n = min(nc["b12x_bf16_warm_us"], nc["iso_2p2_warm_us"], nc["iso_2p4_warm_us"])
            rows.append(
                f" & Non-closing (75\\%) & "
                f"{_fmt_pair(nc['b12x_bf16_cold_us'], nc['b12x_bf16_warm_us'], nc['b12x_bf16_cold_us'] <= c_min_n + 1e-6, nc['b12x_bf16_warm_us'] <= w_min_n + 1e-6)} & "
                f"{_fmt_pair(nc['iso_2p2_cold_us'], nc['iso_2p2_warm_us'], nc['iso_2p2_cold_us'] <= c_min_n + 1e-6, nc['iso_2p2_warm_us'] <= w_min_n + 1e-6)} & "
                f"{_fmt_pair(nc['iso_2p4_cold_us'], nc['iso_2p4_warm_us'], nc['iso_2p4_cold_us'] <= c_min_n + 1e-6, nc['iso_2p4_warm_us'] <= w_min_n + 1e-6)} \\\\"
            )
        sim_lbl = "Simultaneous close (25\\%)" if b == "1" else "Simultaneous all-close"
        rows.append(
            f" & {sim_lbl} & "
            f"{si['b12x_bf16_cold_us']:.2f} / {si['b12x_bf16_warm_us']:.2f} & "
            f"{si['iso_2p2_cold_us']:.2f} / {si['iso_2p2_warm_us']:.2f} & "
            f"{si['iso_2p4_cold_us']:.2f} / {si['iso_2p4_warm_us']:.2f} \\\\"
        )
    return _tex_wrap("clYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="3.0pt")


# ============================================================================
# Stage 1: Prefill TTFT (capped-scratch 8M primary + optional 25M Pareto)
# ============================================================================

def tex_table_prefill_ttft(s1: dict[str, Any]) -> str:
    header = (
        r"\textbf{Context} & \textbf{Method} & \textbf{\isohead{Mean TTFT\\(ms, $\downarrow$)}} & "
        r"\textbf{\isohead{$\Delta$ vs.\\QSA NVFP4 ($\downarrow$)}} & \textbf{\isohead{$\Delta$ vs.\\QSA BF16 ($\downarrow$)}} & "
        r"\textbf{\isohead{Pack+Write\\(ms, $\downarrow$)}} & \textbf{\isohead{Persistent Pool\\(MiB, $\downarrow$)}} & "
        r"\textbf{\isohead{Peak Alloc\\(GiB, $\downarrow$)}}"
    )
    rows = []
    for li, L in enumerate(s1["lengths"]):
        if li > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        row_l = s1["rows"][str(L)]
        t_fp4 = float(row_l["qsa_nvfp4"]["ttft_ms"])
        t_bf16 = float(row_l["qsa_bf16"]["ttft_ms"])
        for m_idx, (mk, mlbl, bold) in enumerate(STAGE1_METHODS):
            r = row_l[mk]
            ctx = rf"\textbf{{{_len_lbl(L)}}}" if m_idx == 0 else ""
            lbl = rf"\textbf{{{mlbl}}}" if bold else mlbl
            d_fp4 = 100.0 * (float(r["ttft_ms"]) / t_fp4 - 1.0)
            d_bf16 = 100.0 * (float(r["ttft_ms"]) / t_bf16 - 1.0)
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {lbl} & {r['ttft_ms']:,.2f} & ${d_fp4:+.2f}\\%$ & ${d_bf16:+.2f}\\%$ & "
                f"{r['pack_write_ms']:.2f} & {r['persistent_kv_idx_mib']:,.2f} & {r['peak_alloc_gib']:.3f} \\\\"
            )
    return _tex_wrap("clYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


# ============================================================================
# Stage 4: Free-Running NIAH & RULER (dynamic item counts)
# ============================================================================

def tex_table_niah_ruler(s4: dict[str, Any]) -> str:
    bt = s4["by_task"]
    bl = s4["by_length"]
    sm = s4["summary"]
    n_ns = int(bt["niah_s"]["qsa_bf16"]["items"])
    n_nmv = int(bt["niah_mv"]["qsa_bf16"]["items"])
    n_vt = int(bt["ruler_vt"]["qsa_bf16"]["items"])
    n_tot = int(sm["qsa_bf16"]["items"])
    len_hdrs = [
        rf"\textbf{{\isohead{{{int(L)//1024}K\\({int(bl[str(L)]['qsa_bf16']['items'])})}}}}"
        for L in s4["lengths"]
    ]
    header = (
        rf"\textbf{{Method}} & \textbf{{\isohead{{NIAH-S\\({n_ns})}}}} & "
        rf"\textbf{{\isohead{{NIAH-MV\\({n_nmv})}}}} & \textbf{{\isohead{{RULER-VT\\({n_vt})}}}} & "
        + " & ".join(len_hdrs)
        + rf" & \textbf{{\isohead{{Total\\({n_tot})}}}}"
    )
    rows = []
    for idx, (mk, mlbl, bold) in enumerate(STAGE4_METHODS):
        if idx == 3:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        lbl = rf"\textbf{{{mlbl}}}" if bold else mlbl
        def _fmt(d):
            return f"{d['hits']}/{d['items']} ({d['acc_pct']:.1f}\\%)"
        def _fmt_short(d):
            return f"{d['hits']}/{d['items']}"
        tot_s = f"{sm[mk]['hits']}/{sm[mk]['items']} ({sm[mk]['acc_pct']:.2f}\\%)"
        tot_s = rf"\textbf{{{tot_s}}}" if bold else tot_s
        prefix = r"\rowcolor{rowwash}" if bold else ""
        len_cells = " & ".join(_fmt_short(bl[str(L)][mk]) for L in s4["lengths"])
        rows.append(
            f"{prefix}{lbl} & {_fmt(bt['niah_s'][mk])} & {_fmt(bt['niah_mv'][mk])} & {_fmt(bt['ruler_vt'][mk])} & "
            f"{len_cells} & {tot_s} \\\\"
        )
    return _tex_wrap("lYYY" + "c" * len(s4["lengths"]) + "Y", header, rows, fontsize=r"\scriptsize", tabcolsep="1.8pt")


# ============================================================================
# Stage 5: Scorer-Only Timing & Direct Stage-1 Selection Fidelity
# ============================================================================

def _tex_scorer_only_rows(items: list[tuple[str, int, dict[str, Any], bool]], sep_every_3: bool = True) -> str:
    header = (
        r"\textbf{Config} & \textbf{Tokens} & \textbf{\isohead{\texttt{b12x}\\TriBF16}} & "
        r"\textbf{\isohead{\texttt{b12x}\\CuFP8}} & \textbf{\isohead{IsoFast\\Scorer}} & "
        r"\textbf{\isohead{IsoBal\\Scorer}} & \textbf{\isohead{IsoAcc\\Scorer}} & "
        r"\textbf{\isohead{Fast vs.\\CuFP8 ($\uparrow$)}} & \textbf{\isohead{Bal vs.\\CuFP8 ($\uparrow$)}} & "
        r"\textbf{\isohead{Bal vs.\\TriBF16 ($\uparrow$)}}"
    )
    rows = []
    for idx, (key, toks, d, hl) in enumerate(items):
        if key in ("ragged_b8", "Gov_L128K_B16", "Gov_L256K_B16") and (idx > 0 and not items[idx - 1][0].startswith("Gov_")):
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif sep_every_3 and idx > 0 and idx < 18 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        sp_f_fp8 = d["b12x_score_fp8"] / d["iso_fast_scorer_only"]
        sp_b_fp8 = d["b12x_score_fp8"] / d["iso_bal_scorer_only"]
        sp_b_bf = d["b12x_score_triton_bf16"] / d["iso_bal_scorer_only"]
        s_bfp8 = rf"\textbf{{\textcolor{{accentwarmdark}}{{{sp_b_fp8:.2f}$\times$}}}}" if round(sp_b_fp8, 2) > 1.0 else rf"{sp_b_fp8:.2f}$\times$"
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(key)} & {toks:,} & {d['b12x_score_triton_bf16']:.1f} & "
            f"{d['b12x_score_fp8']:.1f} & {d['iso_fast_scorer_only']:.1f} & "
            f"\\textbf{{{d['iso_bal_scorer_only']:.1f}}} & {d['iso_acc_scorer_only']:.1f} & "
            f"{sp_f_fp8:.2f}$\\times$ & {s_bfp8} & \\textbf{{{sp_b_bf:.2f}$\\times$}} \\\\"
        )
    return _tex_wrap("lcYYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="1.8pt")


def tex_table_scorer_only(s3: dict[str, Any], s5: dict[str, Any]) -> str:
    p13 = s5["part1_3_scorer_only_timing"]
    items = []
    for L in CONTEXT_LENGTHS:
        for B in (1, 8, 16):
            k = f"L{L // 1024}K_B{B}"
            items.append((k, L * B, p13["uniform"][k], L == 262144))
    items.append(("ragged_b8", int(s3["ragged_b8"]["vram"]["tot_tokens"]), p13["ragged_b8"], True))
    for k in ("Gov_L128K_B16", "Gov_L256K_B16"):
        if k in p13["cross_domain_govreport"]:
            toks = 16 * (131072 if "128K" in k else 262144)
            items.append((k, toks, p13["cross_domain_govreport"][k], k == "Gov_L256K_B16"))
    return _tex_scorer_only_rows(items, sep_every_3=True)


def tex_table_scorer_only_compact(s3: dict[str, Any], s5: dict[str, Any]) -> str:
    p13 = s5["part1_3_scorer_only_timing"]
    milestones = [
        ("L8K_B1", 8192, False),
        ("L32K_B1", 32768, False),
        ("L64K_B8", 524288, False),
        ("L64K_B16", 1048576, False),
        ("L128K_B16", 2097152, False),
        ("L256K_B8", 2097152, True),
        ("L256K_B16", 4194304, True),
    ]
    items = [(k, toks, p13["uniform"][k], hl) for k, toks, hl in milestones]
    items.append(("ragged_b8", int(s3["ragged_b8"]["vram"]["tot_tokens"]), p13["ragged_b8"], False))
    items.append(("Gov_L256K_B16", 4194304, p13["cross_domain_govreport"]["Gov_L256K_B16"], True))
    return _tex_scorer_only_rows(items, sep_every_3=False)


def tex_table_selection_fidelity(s5: dict[str, Any]) -> str:
    p12 = s5["part1_2_selection_fidelity"]
    header = (
        r"\textbf{Split / Context} & \textbf{Tier} & \textbf{\isohead{Recall@512\\(\%)}} & "
        r"\textbf{\isohead{ScoreCapture\\(\%)}} & "
        r"\textbf{\isohead{Certain\\Budget (\%)}} & \textbf{\isohead{Certain\\Prec. (\%)}} & "
        r"\textbf{\isohead{Surv\\(\%)}} & \textbf{\isohead{Max\\Cand $N$}} & \textbf{\isohead{$N{>}4096$\\(\%)}}"
    )
    tiers = [
        ("iso_fast", "IsoFast (2+2b, $z{=}1.0$)", False),
        ("iso_bal", "IsoBal (2+4b, $z{=}1.0$)", True),
        ("iso_acc", "IsoAcc (2+4b, $z{=}1.5$)", False),
    ]
    rows = []
    splits = [
        ("Eval", L, p12["stage0_eval"][str(L)]) for L in CONTEXT_LENGTHS
    ] + [
        ("Gov", L, p12["govreport_cross_domain"][str(L)]) for L in (131072, 262144)
    ]
    for s_idx, (sp_lbl, L, entry) in enumerate(splits):
        if s_idx > 0:
            rows.append(
                r"\arrayrulecolor{rulelight}\midrule[0.5pt]"
                if (sp_lbl == "Gov" and L == 131072)
                else r"\arrayrulecolor{rulefaint}\midrule[0.35pt]"
            )
        for t_idx, (tk, tlbl, bold) in enumerate(tiers):
            d = entry[tk]
            ctx = rf"\textbf{{{sp_lbl} {_len_lbl(L)}}}" if t_idx == 0 else ""
            tl = rf"\textbf{{{tlbl}}}" if bold else tlbl
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{ctx} & {tl} & {d['recall_at_512_pct']:.2f} & "
                f"{d['score_mass_at_512_pct']:.3f} & {d['credible_in_pct_of_budget']:.1f} & "
                f"{d['credible_in_precision_pct']:.2f} & {d['surv_pct']:.2f} & {int(d['max_cand_N']):,} & "
                f"{d['pct_queries_N_gt_4096']:.1f} \\\\"
            )
    return _tex_wrap("llYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


# ============================================================================
# Stage 6: Ablations (Gauge Waterfall, Bachelier-Stein, Offline vs Chunk-0)
# ============================================================================

def tex_table_ablation_gauge(s6: dict[str, Any]) -> str:
    ab_a = s6["ablation_a_gauge_waterfall"]
    header = (
        r"\textbf{Context} & \textbf{Balancing Stage} & \textbf{\isohead{Pass-1\\RMSE}} & "
        r"\textbf{\isohead{$e_2$\\Ratio}} & \textbf{\isohead{$\mathcal{P}_{\text{NoPE}}$}} & \textbf{\isohead{$\mathcal{P}_{\text{Full}}$}} & "
        r"\textbf{\isohead{Surv\\(\%)}} & \textbf{\isohead{Recall@512 (\%)\\(2+2b / 2+4b)}} & "
        r"\textbf{\isohead{RL2 (BF16 KV)\\(2+2b / 2+4b)}}"
    )
    stages = [
        ("A0_identity", "A0 Identity", False),
        ("A1_hadamard_only", "A1 +FWHT-128 (DeepSeek)", False),
        ("A2_plus_centering", "A2 +NoPE Center", False),
        ("A3_plus_diag_cs", "A3 +Diag. Scale", False),
        ("A4_full_bures", "A4 +Full Balance (IsoIndex)", True),
    ]
    rows = []
    for c_idx, (ck, clbl) in enumerate((("64K", "64K Eval"), ("256K_gov", "256K Gov"))):
        if c_idx > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        for s_idx, (sk, slbl, bold) in enumerate(stages):
            d2 = ab_a[ck]["2p2b"][sk]
            d4 = ab_a[ck]["2p4b"][sk]
            c_txt = rf"\textbf{{{clbl}}}" if s_idx == 0 else ""
            s_txt = rf"\textbf{{{slbl}}}" if bold else slbl
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{c_txt} & {s_txt} & {d4['rmse_p1']:.3f} & {d4['e2_ratio']:.3f} & "
                f"{d4['tr_nope']:,.1f} & {d4['tr_full']:,.1f} & {d4['surv_pct']:.2f} & "
                f"{d2['recall_512']:.2f} / \\textbf{{{d4['recall_512']:.2f}}} & "
                f"{d2['rl2_bf16']:.4f} / \\textbf{{{d4['rl2_bf16']:.4f}}} \\\\"
            )
    return _tex_wrap("llYYYYYcc", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def tex_table_ablation_bachelier_stein(s6: dict[str, Any]) -> str:
    ab_b = s6["ablation_b_bachelier_stein"]
    header = (
        r"\textbf{Context} & \textbf{Variant ($z{=}1.0$)} & \textbf{\isohead{Pass-1\\RMSE}} & "
        r"\textbf{\isohead{Mean\\Bias}} & \textbf{\isohead{$z$-Std\\All}} & \textbf{\isohead{$z$-Std\\Kink}} & "
        r"\textbf{\isohead{Surv\\(\%)}} & "
        r"\textbf{\isohead{Recall\\@512 (\%)}} & \textbf{\isohead{Sharp-10\\Rec. (\%)}} & \textbf{\isohead{Certain\\Prec. (\%)}}"
    )
    variants = [
        ("B0_naive_relu", "B0 Naive ReLU", False),
        ("B1_indep_var", "B1 Indep. Variance", False),
        ("B2_gram_nokink", "B2 Gram (No Kink)", False),
        ("B3_full_bs", "B3 Full Rect.-Gaussian", True),
    ]
    rows = []
    for c_idx, (ck, clbl) in enumerate((("64K", "64K Eval"), ("256K_gov", "256K Gov"))):
        if c_idx > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        for v_idx, (vk, vlbl, bold) in enumerate(variants):
            d = ab_b[ck][vk]
            z1 = d["per_z"]["1.0"]
            c_txt = rf"\textbf{{{clbl}}}" if v_idx == 0 else ""
            v_txt = rf"\textbf{{{vlbl}}}" if bold else vlbl
            prefix = r"\rowcolor{rowwash}" if bold else ""
            rows.append(
                f"{prefix}{c_txt} & {v_txt} & {d['rmse_p1']:.3f} & ${d['mean_bias']:+.4f}$ & "
                f"{d['z_std_all']:.3f} & {d['z_std_kink']:.3f} & "
                f"{z1['surv_pct']:.2f} & {z1['recall_512']:.2f} & {z1['sharp10_recall_512']:.2f} & "
                f"{z1['cert_precision_pct']:.2f} \\\\"
            )
    return _tex_wrap("llYYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def tex_table_ablation_z_pareto(s6: dict[str, Any]) -> str:
    ab_b = s6["ablation_b_bachelier_stein"]
    header = (
        r"\textbf{Context} & \textbf{$z$} & \textbf{\isohead{Surv\\(\%)}} & "
        r"\textbf{\isohead{Recall@512\\(\%)}} & \textbf{\isohead{Sharp-10\\Rec. (\%)}} & "
        r"\textbf{\isohead{Certain\\Budget (\%)}} & \textbf{\isohead{Certain\\Prec. (\%)}}"
    )
    z_order = ["0.5", "0.75", "1.0", "1.25", "1.5", "2.0"]
    rows = []
    for c_idx, (ck, clbl) in enumerate((("64K", "64K Eval"), ("256K_gov", "256K Gov"))):
        if c_idx > 0:
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        per_z = ab_b[ck]["B3_full_bs"]["per_z"]
        for z_idx, zk in enumerate(z_order):
            d = per_z[zk]
            c_txt = rf"\textbf{{{clbl}}}" if z_idx == 0 else ""
            hl = zk in ("1.0", "1.5")
            z_lbl = rf"\textbf{{{float(zk):.2f}}}" if hl else f"{float(zk):.2f}"
            prefix = r"\rowcolor{rowwash}" if hl else ""
            rows.append(
                f"{prefix}{c_txt} & {z_lbl} & {d['surv_pct']:.2f} & {d['recall_512']:.2f} & "
                f"{d['sharp10_recall_512']:.2f} & {d['cert_pct_of_budget']:.2f} & {d['cert_precision_pct']:.2f} \\\\"
            )
    return _tex_wrap("lcYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.4pt")


def tex_table_ablation_calibration(s6: dict[str, Any]) -> str:
    ab_c = s6["ablation_c_calibration_and_chunk0"]["modes"]
    header = (
        r"\textbf{Calibration Mode (Evaluated on 256K Cross-Domain GovReport)} & "
        r"\textbf{\isohead{Pass-1\\RMSE}} & \textbf{\isohead{Surv\\(\%)}} & "
        r"\textbf{\isohead{Recall@512\\(\%)}} & \textbf{\isohead{RL2\\(BF16 KV)}} & \textbf{\isohead{RL2\\(NVFP4 KV)}}"
    )
    modes = [
        ("offline_mhr_4k", "Offline MultiHopRAG 4K", False),
        ("offline_mhr_16k", "Offline MultiHopRAG 16K", False),
        ("offline_mhr_64k", "Offline MultiHopRAG 64K (Default)", True),
        ("online_gov_chunk0_4k", "Online Causal Chunk-0 4K (Zero-Cal)", True),
        ("online_gov_chunk0_8k", "Online Causal Chunk-0 8K (Zero-Cal)", False),
        ("online_gov_chunk0_4k_k_only", "Online Causal Chunk-0 4K (K-Only)", False),
    ]
    rows = []
    for idx, (mk, mlbl, bold) in enumerate(modes):
        if idx == 3:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        d = ab_c[mk]
        m_txt = rf"\textbf{{{mlbl}}}" if bold else mlbl
        prefix = r"\rowcolor{rowwash}" if bold else ""
        rows.append(
            f"{prefix}{m_txt} & {d['rmse_p1']:.3f} & {d['surv_pct']:.2f} & "
            f"{d['recall_512']:.2f} & {d['rl2_bf16']:.4f} & {d['rl2_nvfp4']:.4f} \\\\"
        )
    return _tex_wrap("lYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.5pt")


# ============================================================================
# Stage 7: Synthetic 64-Head DeepSeek-V3.2 DSA Validation
# ============================================================================

def tex_table_dsa_head_scaling(s7: dict[str, Any]) -> str:
    acc = s7["accuracy_and_scaling"]
    hs = acc["head_scaling_study"]
    header = (
        r"\textbf{Synthetic DSA Config} & \textbf{Weights} & \textbf{\isohead{Recall\\@2048 (\%)}} & "
        r"\textbf{\isohead{Surv\\(\%)}} & "
        r"\textbf{\isohead{Naive 2b\\Bias}} & \textbf{\isohead{Rect.-Gauss.\\Bias}} & "
        r"\textbf{\isohead{Indep.\\$z$-Std}} & \textbf{\isohead{Gram+Kink\\$z$-Std}}"
    )
    rows = []
    for k in ("H4_pos", "H4_signed", "H16_pos", "H16_signed", "H32_pos", "H32_signed", "H64_pos", "H64_signed"):
        d = hs[k]
        w_lbl = "Signed" if d["signed_weights"] else "Positive"
        hl = k == "H64_signed"
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{k.replace('_', ' ')} & {w_lbl} & {d['recall_at_2048_pct']:.2f} & {d['surv_pct']:.2f} & "
            f"${d['naive_2b_bias']:+.4f}$ & ${d['bachelier_bias']:+.4f}$ & "
            f"{d['z_std_indep_var']:.3f} & \\textbf{{{d['z_std_factored_stein_kink']:.3f}}} \\\\"
        )
    return _tex_wrap("lcYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def tex_table_dsa_gauge_64h(s7: dict[str, Any]) -> str:
    g = s7["accuracy_and_scaling"]["gauge_vs_hadamard_64h"]
    header = (
        r"\textbf{64-Head Signed DSA Rotation ($r{=}1, K{=}2048$)} & "
        r"\textbf{\isohead{Recall@2048\\(\%)}} & \textbf{\isohead{Survivors\\(\%)}} & "
        r"\textbf{\isohead{Unique Read\\(B/tok/layer)}}"
    )
    rows = []
    for gk, glbl, hl in [
        ("plain_hadamard_deepseek_v32", "Plain Hadamard (DeepSeek-V3.2)", False),
        ("centered_bures_isoindex", r"\textbf{Centered Balancing Transform (IsoIndex)}", True),
    ]:
        d = g[gk]
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rec_s = f"\\textbf{{{d['recall_at_2048_pct']:.2f}}}" if hl else f"{d['recall_at_2048_pct']:.2f}"
        rows.append(
            f"{prefix}{glbl} & {rec_s} & {d['surv_pct']:.2f} & {d['eff_b_tok_l']:.2f} \\\\"
        )
    return _tex_wrap("lYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.8pt")


def tex_table_dsa_latency(s7: dict[str, Any]) -> str:
    grid = s7["sm120_latency"]["grid"]
    keys = [
        "DSA64_L64K_B1", "DSA64_L64K_B8", "DSA64_L64K_B16",
        "DSA64_L128K_B1", "DSA64_L128K_B8", "DSA64_L128K_B16",
        "DSA64_L256K_B1", "DSA64_L256K_B8", "DSA64_L256K_B16",
    ]
    header = (
        r"\textbf{Config ($H_I{=}64, r{=}1, K{=}2048$)} & \textbf{\isohead{Surv\\(\%)}} & "
        r"\textbf{\isohead{FP8 DSA\\Scorer ($\mu$s)}} & \textbf{\isohead{FP8 BW\\(TB/s)}} & "
        r"\textbf{\isohead{Iso-DSA 2+2b\\Scorer ($\mu$s)}} & \textbf{\isohead{Scorer Ratio\\(FP8/Iso, $\uparrow$)}} & "
        r"\textbf{\isohead{Iso-DSA 2+2b\\Full S1 ($\mu$s)}} & \textbf{\isohead{Full S1 Ratio\\(FP8/Iso, $\uparrow$)}}"
    )
    rows = []
    for idx, k in enumerate(keys):
        if idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        d = grid[k]
        r_sc = _check_finite(d["fp8_dsa_scorer_only_us"] / d["iso_dsa_2p2_scorer_only_us"], f"dsa_r_sc:{k}")
        r_s1 = _check_finite(d["fp8_dsa_scorer_only_us"] / d["iso_dsa_2p2_full_s1_us"], f"dsa_r_s1:{k}")
        prefix = r"\rowcolor{rowwash}" if k == "DSA64_L256K_B16" else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(k)} & {d['surv_pct']:.2f} & {d['fp8_dsa_scorer_only_us']:.2f} & "
            f"{d['fp8_realized_bw_tbs']:.3f} & {d['iso_dsa_2p2_scorer_only_us']:.2f} & "
            f"{r_sc:.2f}$\\times$ & {d['iso_dsa_2p2_full_s1_us']:.2f} & "
            f"{r_s1:.2f}$\\times$ \\\\"
        )
    return _tex_wrap("lYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def build_all_tex_tables(data: dict[str, Any], include_extra: bool = False) -> dict[str, str]:
    tabs = {
        "live_accuracy": tex_table_live_accuracy_compact(data["s2"]),
        "live_accuracy_full": tex_table_live_accuracy(data["s2"]),
        "paged_decode": tex_table_paged_decode(data["s3"]),
        "paged_decode_full": tex_table_paged_decode_full(data["s3"]),
        "cross_domain_govreport": tex_table_cross_domain_govreport(data["s3"]),
        "indexer_fidelity": tex_table_indexer_fidelity(data["s3"]),
        "effective_bw": tex_table_effective_bw(data["s3"]),
        "vram_footprint": tex_table_vram_footprint(data["s3"]),
        "decode_append": tex_table_decode_append(data["s3"]),
        "prefill_ttft": tex_table_prefill_ttft(data["s1"]),
        "niah_ruler": tex_table_niah_ruler(data["s4"]),
    }
    if include_extra and data["s1_fast"] is not None:
        tabs["prefill_ttft_fast25m"] = tex_table_prefill_ttft(data["s1_fast"])
    if data["s5"] is not None:
        tabs["scorer_only"] = tex_table_scorer_only_compact(data["s3"], data["s5"])
        tabs["scorer_only_full"] = tex_table_scorer_only(data["s3"], data["s5"])
        tabs["selection_fidelity"] = tex_table_selection_fidelity(data["s5"])
    if data["s6"] is not None:
        tabs["ablation_gauge"] = tex_table_ablation_gauge(data["s6"])
        tabs["ablation_bachelier_stein"] = tex_table_ablation_bachelier_stein(data["s6"])
        tabs["ablation_z_pareto"] = tex_table_ablation_z_pareto(data["s6"])
        tabs["ablation_calibration"] = tex_table_ablation_calibration(data["s6"])
    if data["s7"] is not None:
        tabs["dsa_head_scaling"] = tex_table_dsa_head_scaling(data["s7"])
        tabs["dsa_gauge_64h"] = tex_table_dsa_gauge_64h(data["s7"])
        tabs["dsa_latency"] = tex_table_dsa_latency(data["s7"])
    return tabs


def write_tex_tables(tex_dir: Path, tex_tables: dict[str, str]) -> list[Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tid, content in tex_tables.items():
        out_path = tex_dir / f"table_{tid}.tex"
        out_path.write_text(content, encoding="utf-8")
        written.append(out_path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministically build IsoIndex paper LaTeX tables from raw JSONs.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--model-slug", default=DEFAULT_SLUG)
    ap.add_argument("--primary-clock", choices=("2200",), default="2200")
    ap.add_argument("--out-tex-dir", type=Path, default=None, help="Write standalone LaTeX table files (table_<id>.tex).")
    ap.add_argument("--all-tables", action="store_true", help="Also emit supplementary tables not embedded in paper/main.tex.")
    args = ap.parse_args()

    data = load_isoindex_jsons(args.results_dir, slug=args.model_slug, primary_clock=args.primary_clock)
    tex_tables = build_all_tex_tables(data, include_extra=args.all_tables)
    out_tex_dir = args.out_tex_dir if args.out_tex_dir is not None else (REPO_ROOT / "paper" / "tables")
    written = write_tex_tables(out_tex_dir, tex_tables)
    print(
        f"Loaded IsoIndex raw JSONs ({data['clock']}; S5={data['s5'] is not None}, "
        f"S6={data['s6'] is not None}, S7={data['s7'] is not None}); "
        f"wrote {len(written)} LaTeX tables to {out_tex_dir}: {list(tex_tables.keys())}"
    )


if __name__ == "__main__":
    main()
