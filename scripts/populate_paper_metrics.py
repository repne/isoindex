#!/usr/bin/env python3
"""
Deterministic paper table & metric generator directly from raw IsoIndex JSON results.

Zero hardcoded numbers — every table cell is derived deterministically from:
  - Stage 1: Full 40-layer prefill TTFT (4-query Pass1Quad + vec4 Filter), isolated pack+write, and VRAM (2200 MHz)
  - Stage 2: End-to-end 40-layer KL / PPL / Top-1 accuracy on unseen GovReport (ddof=1 SD)
  - Stage 3: Interleaved L2-flushed paged decode latency (stock + unsorted b12x baselines,
             ragged B=8, cross-domain GovReport), unmasked pure-BF16 RL2 / Recall@512 / ScoreCapture%,
             effective HBM / BF16-equivalent bandwidth, symmetric 10L VRAM, and online decode append
  - Stage 4: Free-running 40-layer NIAH-S, NIAH-MV, and RULER-VT exact recall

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
    ("iso_fast_bf16", "IsoIndex Fast + BF16 (2+2b, z=1.0)", False),
    ("iso_bal_bf16", "IsoIndex Bal + BF16 (2+4b, z=1.0)", True),
    ("iso_acc_bf16", "IsoIndex Acc + BF16 (2+4b, z=1.5)", False),
]

STAGE2_ISO_NVFP4 = [
    ("iso_fast_nvfp4", "IsoIndex Fast + NVFP4 (2+2b, z=1.0)", False),
    ("iso_bal_nvfp4", "IsoIndex Bal + NVFP4 (2+4b, z=1.0)", True),
    ("iso_acc_nvfp4", "IsoIndex Acc + NVFP4 (2+4b, z=1.5)", False),
]

STAGE4_METHODS = [
    ("qsa_bf16", "QSA BF16", False),
    ("qsa_fp8", "QSA FP8", False),
    ("qsa_nvfp4", "QSA NVFP4", False),
    ("iso_fast_nvfp4", "IsoIndex Fast (2+2b, z=1.0)", True),
    ("iso_bal_nvfp4", "IsoIndex Bal (2+4b, z=1.0)", True),
    ("iso_acc_nvfp4", "IsoIndex Acc (2+4b, z=1.5)", False),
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
    p1 = results_dir / f"{slug}_stage1_ttft_{primary_clock}mhz.json"
    p2 = results_dir / f"{slug}_stage2_accuracy.json"
    p3 = results_dir / f"{slug}_stage3_latency_mem_{primary_clock}mhz.json"
    p4 = results_dir / f"{slug}_stage4_niah_ruler.json"

    for p in (p1, p2, p3, p4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required IsoIndex JSON artifact: {p}")

    return {
        "clock": f"{primary_clock} MHz",
        "s1": json.loads(p1.read_text(encoding="utf-8")),
        "s2": json.loads(p2.read_text(encoding="utf-8")),
        "s3": json.loads(p3.read_text(encoding="utf-8")),
        "s4": json.loads(p4.read_text(encoding="utf-8")),
    }


def _cfg_md_label(key: str) -> str:
    if key == "ragged_b8":
        return "**Ragged $B=8$**"
    if key.startswith("Gov_"):
        rest = key[4:]
        L_part, B_part = rest.split("_")
        return f"Gov {L_part[1:]}, $B={B_part[1:]}$"
    L_part, B_part = key.split("_")
    return f"{L_part[1:]}, $B={B_part[1:]}$"


def _cfg_tex_label(key: str) -> str:
    if key == "ragged_b8":
        return r"\textbf{Ragged $B{=}8$}"
    if key.startswith("Gov_"):
        rest = key[4:]
        L_part, B_part = rest.split("_")
        return rf"Gov {L_part[1:]}, $B{{=}}{B_part[1:]}$"
    L_part, B_part = key.split("_")
    return rf"{L_part[1:]}, $B{{=}}{B_part[1:]}$"


def _bw_gbps(tot_tokens: int, bytes_per_tok: float, us: float) -> float:
    return _check_finite((tot_tokens * bytes_per_tok) / (us * 1e3), "bw_gbps")


# ============================================================================
# Deterministic Markdown Table Builders
# ============================================================================

def md_table_live_accuracy(s2: dict[str, Any]) -> str:
    by_l = s2["by_length"]
    lengths = [int(k) for k in sorted(by_l.keys(), key=int)]
    hdr_cols = [f"{_len_lbl(L)} ($n={int(by_l[str(L)]['qsa_bf16']['n_spans'])}$)" for L in lengths]
    lines = [
        "| Method | " + " | ".join(hdr_cols) + " |",
        "| :--- | " + " | ".join([":---:"] * len(lengths)) + " |",
    ]

    ref_ppls = [f"{by_l[str(L)]['qsa_bf16']['ppl']:.2f}" for L in lengths]
    lines.append("| *Reference `qsa_bf16` PPL* | " + " | ".join(ref_ppls) + " |")

    groups = [
        ("Native QSA Baselines", STAGE2_BASELINES),
        ("IsoIndex + BF16 Main KV", STAGE2_ISO_BF16),
        ("IsoIndex + NVFP4 Main KV", STAGE2_ISO_NVFP4),
    ]

    blocks = [
        ("**KL Divergence ($\\times 10^{-3}$ nats/tok, mean ± SD, $\\downarrow$)**", "kl"),
        ("**Top-1 Token Agreement (%, $\\uparrow$)**", "top1"),
        ("**Perplexity Shift ($\\Delta$PPL vs. `qsa_bf16`, $\\rightarrow 0$)**", "dppl"),
    ]

    for blk_hdr, metric in blocks:
        lines.append(f"| {blk_hdr} | " + " | ".join([""] * len(lengths)) + " |")
        for g_lbl, grp in groups:
            lines.append(f"| *{g_lbl}* | " + " | ".join([""] * len(lengths)) + " |")
            for mk, mlbl, bold in grp:
                lbl = f"**{mlbl}**" if bold else mlbl
                vals = []
                for L in lengths:
                    entry = by_l[str(L)][mk]
                    ref = by_l[str(L)]["qsa_bf16"]
                    if metric == "kl":
                        kl_m = float(entry["kl"]) * 1e3
                        kl_sd = _sample_sd(entry["kl_per_span"]) * 1e3
                        vals.append(f"{kl_m:.2f}±{kl_sd:.2f}")
                    elif metric == "top1":
                        t1_m = float(entry["top1"]) * 100.0
                        t1_sd = _sample_sd(entry["top1_per_span"]) * 100.0
                        vals.append(f"{t1_m:.1f}±{t1_sd:.1f}")
                    else:
                        dppl = float(entry["ppl"]) - float(ref["ppl"])
                        vals.append("0.00" if abs(round(dppl, 2)) == 0.0 else f"{dppl:+.2f}")
                lines.append(f"| {lbl} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _decode_row_md(key: str, r: dict[str, Any]) -> str:
    sp_s1_st = _check_finite(r["b12x_nvfp4_s1"] / r["iso_bal_s1"], f"sp_s1_st:{key}")
    sp_s1_un = _check_finite(r["b12x_unsorted_s1"] / r["iso_bal_s1"], f"sp_s1_un:{key}")
    sp_e2e_st = _check_finite(r["b12x_nvfp4_full"] / r["iso_bal_full"], f"sp_e2e_st:{key}")
    sp_e2e_un = _check_finite(r["b12x_nvfp4_unsorted_full"] / r["iso_bal_full"], f"sp_e2e_un:{key}")
    return (
        f"| {_cfg_md_label(key)} | {r['b12x_bf16_full']:.2f} | {r['b12x_nvfp4_full']:.2f} | "
        f"{r['b12x_nvfp4_unsorted_full']:.2f} | {r['b12x_nvfp4_s1']:.2f} | {r['b12x_unsorted_s1']:.2f} | "
        f"{r['b12x_score_fp8_kernel_only']:.2f} | "
        f"{r['iso_fast_s1']:.2f} | **{r['iso_bal_s1']:.2f}** | {r['iso_acc_s1']:.2f} | "
        f"{r['iso_fast_full']:.2f} | **{r['iso_bal_full']:.2f}** | {r['iso_acc_full']:.2f} | "
        f"**{sp_s1_st:.2f}× / {sp_s1_un:.2f}×** | **{sp_e2e_st:.2f}× / {sp_e2e_un:.2f}×** | "
        f"{r['iso_bal_surv']:.1f} / {r['iso_acc_surv']:.1f} |"
    )


def md_table_paged_decode(s3: dict[str, Any]) -> str:
    lines = [
        "| Config | `b12x` BF16 E2E | `b12x` FP4 E2E | `b12x` Uns. E2E | `b12x` FP4 S1 | `b12x` Uns. S1 | `b12x` CuFP8\\* | `IsoF` S1 | **`IsoB` S1** | `IsoA` S1 | `IsoF` E2E | **`IsoB` E2E** | `IsoA` E2E | S1× (St/Un) | E2E× (St/Un) | Surv % (B/A) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in s3["uniform"].items():
        lines.append(_decode_row_md(key, r))
    lines.append(_decode_row_md("ragged_b8", s3["ragged_b8"]))
    return "\n".join(lines)


def md_table_cross_domain_govreport(s3: dict[str, Any]) -> str:
    lines = [
        "| Config | `b12x` BF16 E2E | `b12x` FP4 E2E | `b12x` Uns. E2E | `b12x` FP4 S1 | `b12x` Uns. S1 | `b12x` CuFP8\\* | `IsoF` S1 | **`IsoB` S1** | `IsoA` S1 | `IsoF` E2E | **`IsoB` E2E** | `IsoA` E2E | S1× (St/Un) | E2E× (St/Un) | Surv % (B/A) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in s3["cross_domain_govreport"].items():
        lines.append(_decode_row_md(key, r))
    return "\n".join(lines)


def md_table_indexer_fidelity(s3: dict[str, Any]) -> str:
    rows_spec = [
        ("L8K_B16", s3["uniform"]["L8K_B16"]),
        ("L16K_B16", s3["uniform"]["L16K_B16"]),
        ("L32K_B16", s3["uniform"]["L32K_B16"]),
        ("L64K_B16", s3["uniform"]["L64K_B16"]),
        ("L128K_B16", s3["uniform"]["L128K_B16"]),
        ("L256K_B16", s3["uniform"]["L256K_B16"]),
        ("ragged_b8", s3["ragged_b8"]),
        ("Gov_L128K_B16", s3["cross_domain_govreport"]["Gov_L128K_B16"]),
        ("Gov_L256K_B16", s3["cross_domain_govreport"]["Gov_L256K_B16"]),
    ]
    lines = [
        "| Config | Surv % (F=B / A) | Recall@512 % (F / B / A) | Score Capture % (F / B / A) | Pure-BF16 RL2 (F / B / A) | NVFP4-Masked RL2 (`b12x` FP4 / IsoB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in rows_spec:
        lines.append(
            f"| {_cfg_md_label(key)} | {r['iso_bal_surv']:.1f} / {r['iso_acc_surv']:.1f} | "
            f"{r['iso_fast_recall512_pct']:.1f} / **{r['iso_bal_recall512_pct']:.1f}** / {r['iso_acc_recall512_pct']:.1f} | "
            f"{r['iso_fast_score_capture_pct']:.2f} / **{r['iso_bal_score_capture_pct']:.2f}** / {r['iso_acc_score_capture_pct']:.2f} | "
            f"{r['iso_fast_pure_bf16_rl2']:.3f} / **{r['iso_bal_pure_bf16_rl2']:.3f}** / {r['iso_acc_pure_bf16_rl2']:.3f} | "
            f"{r['b12x_nvfp4_rl2_vs_qsa']:.3f} / {r['iso_bal_rl2_vs_qsa']:.3f} |"
        )
    return "\n".join(lines)


def md_table_effective_bw(s3: dict[str, Any]) -> str:
    shapes = [
        ("L128K_B8", s3["uniform"]["L128K_B8"]),
        ("L128K_B16", s3["uniform"]["L128K_B16"]),
        ("L256K_B8", s3["uniform"]["L256K_B8"]),
        ("L256K_B16", s3["uniform"]["L256K_B16"]),
        ("Gov_L256K_B16", s3["cross_domain_govreport"]["Gov_L256K_B16"]),
    ]
    lines = [
        "| Config | `b12x` Stock S1 (GB/s) | `b12x` Uns. S1 (GB/s) | `b12x` TriBF16\\* (GB/s) | `b12x` CuFP8\\* (GB/s) | `IsoF` Actual BW (GB/s) | `IsoB` Actual BW (GB/s) | **`IsoF` BF16-Eq. (GB/s)** | **`IsoB` BF16-Eq. (GB/s)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in shapes:
        tot_tok = int(r["vram"]["tot_tokens"])
        bw_s1 = _bw_gbps(tot_tok, 64.0, r["b12x_nvfp4_s1"])
        bw_uns = _bw_gbps(tot_tok, 64.0, r["b12x_unsorted_s1"])
        bw_tri = _bw_gbps(tot_tok, 64.0, r["b12x_score_triton_tiled_bf16_kernel_only"])
        bw_fp8 = _bw_gbps(tot_tok, 32.0, r["b12x_score_fp8_kernel_only"])
        b_f = 8.5 + (r["iso_fast_surv"] / 100.0) * 16.5
        b_b = 8.5 + (r["iso_bal_surv"] / 100.0) * 24.5
        bw_f_act = _bw_gbps(tot_tok, b_f, r["iso_fast_s1"])
        bw_b_act = _bw_gbps(tot_tok, b_b, r["iso_bal_s1"])
        bw_f_eq = _bw_gbps(tot_tok, 64.0, r["iso_fast_s1"])
        bw_b_eq = _bw_gbps(tot_tok, 64.0, r["iso_bal_s1"])
        lines.append(
            f"| {_cfg_md_label(key)} | {bw_s1:,.1f} | {bw_uns:,.1f} | {bw_tri:,.1f} | {bw_fp8:,.1f} | "
            f"{bw_f_act:,.1f} | {bw_b_act:,.1f} | **{bw_f_eq:,.1f}** | **{bw_b_eq:,.1f}** |"
        )
    return "\n".join(lines)


def md_table_vram_footprint(s3: dict[str, Any]) -> str:
    rows_spec = [
        ("L8K_B1", s3["uniform"]["L8K_B1"]),
        ("L32K_B8", s3["uniform"]["L32K_B8"]),
        ("L64K_B16", s3["uniform"]["L64K_B16"]),
        ("ragged_b8", s3["ragged_b8"]),
        ("L128K_B16", s3["uniform"]["L128K_B16"]),
        ("L256K_B16", s3["uniform"]["L256K_B16"]),
    ]
    lines = [
        "| Config | Tokens | `b12x` BF16 10L (MiB) | `b12x` FP8 10L (MiB) | `b12x` FP4 10L (MiB) | `IsoF` 10L (MiB) | `IsoB/A` 10L (MiB) | Total Red. vs BF16 (F/B) | Indexer 10L: `b12x` / `2+2b` / `2+4b` (MiB) | Idx Red. (2+2b / 2+4b) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in rows_spec:
        v = r["vram"]
        idx = v["indexer_only_10L_mib"]
        red_f = v["b12x_bf16_10L_mib"] / v["iso_fast_nvfp4_10L_mib"]
        red_b = v["b12x_bf16_10L_mib"] / v["iso_bal_acc_nvfp4_10L_mib"]
        ired_22 = idx["b12x_bf16"] / idx["iso_2p2"]
        ired_24 = idx["b12x_bf16"] / idx["iso_2p4"]
        lines.append(
            f"| {_cfg_md_label(key)} | {v['tot_tokens']:,} | {v['b12x_bf16_10L_mib']:,.2f} | "
            f"{v['b12x_fp8_10L_mib']:,.2f} | {v['b12x_nvfp4_10L_mib']:,.2f} | "
            f"**{v['iso_fast_nvfp4_10L_mib']:,.2f}** | **{v['iso_bal_acc_nvfp4_10L_mib']:,.2f}** | "
            f"{red_f:.2f}× / {red_b:.2f}× | {idx['b12x_bf16']:,.2f} / {idx['iso_2p2']:,.2f} / {idx['iso_2p4']:,.2f} | "
            f"**{ired_22:.2f}× / {ired_24:.2f}×** |"
        )
    return "\n".join(lines)


def md_table_decode_append(s3: dict[str, Any]) -> str:
    t3 = s3["table3_append"]
    lines = [
        "| Batch | Main KV `write_kv` Cold/Warm (µs): BF16 / FP8 / NVFP4 | Mode | `b12x` BF16 Cold/Warm (µs) | `Iso 2+2b` Cold/Warm (µs) | `Iso 2+4b` Cold/Warm (µs) |",
        "| :---: | :--- | :--- | :---: | :---: | :---: |",
    ]
    for b in ("1", "8", "16"):
        e = t3[b]
        mkv = (
            f"{e['b12x_bf16_write_kv_cold_us']:.2f}/{e['b12x_bf16_write_kv_warm_us']:.2f} | "
            f"{e['b12x_fp8_write_kv_cold_us']:.2f}/{e['b12x_fp8_write_kv_warm_us']:.2f} | "
            f"{e['b12x_nvfp4_write_kv_cold_us']:.2f}/{e['b12x_nvfp4_write_kv_warm_us']:.2f}"
        )
        st = e["staggered_per_step"]
        si = e["simultaneous_all_close"]
        mode_lbl = "Staggered (75/25)" if b == "1" else "Staggered ($B/4$ close)"
        lines.append(
            f"| **$B={b}$** | {mkv} | {mode_lbl} | "
            f"{st['b12x_bf16_cold_us']:.2f} / {st['b12x_bf16_warm_us']:.2f} | "
            f"**{st['iso_2p2_cold_us']:.2f} / {st['iso_2p2_warm_us']:.2f}** | "
            f"**{st['iso_2p4_cold_us']:.2f} / {st['iso_2p4_warm_us']:.2f}** |"
        )
        if "non_close_step" in st:
            nc = st["non_close_step"]
            lines.append(
                f"| | | Non-closing (75%) | "
                f"{nc['b12x_bf16_cold_us']:.2f} / {nc['b12x_bf16_warm_us']:.2f} | "
                f"**{nc['iso_2p2_cold_us']:.2f} / {nc['iso_2p2_warm_us']:.2f}** | "
                f"**{nc['iso_2p4_cold_us']:.2f} / {nc['iso_2p4_warm_us']:.2f}** |"
            )
        sim_lbl = "Simultaneous close (25%)" if b == "1" else "Simultaneous all-close"
        lines.append(
            f"| | | {sim_lbl} | "
            f"{si['b12x_bf16_cold_us']:.2f} / {si['b12x_bf16_warm_us']:.2f} | "
            f"{si['iso_2p2_cold_us']:.2f} / {si['iso_2p2_warm_us']:.2f} | "
            f"{si['iso_2p4_cold_us']:.2f} / {si['iso_2p4_warm_us']:.2f} |"
        )
    return "\n".join(lines)


def md_table_prefill_ttft(s1: dict[str, Any]) -> str:
    lines = [
        "| Context | Method | Mean TTFT (ms) | Δ vs. QSA NVFP4 | Δ vs. QSA BF16 | Pack+Write (ms) | Persistent Pool (MiB) | Peak Alloc (GiB) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for L in s1["lengths"]:
        row_l = s1["rows"][str(L)]
        t_fp4 = float(row_l["qsa_nvfp4"]["ttft_ms"])
        t_bf16 = float(row_l["qsa_bf16"]["ttft_ms"])
        for m_idx, (mk, mlbl, bold) in enumerate(STAGE1_METHODS):
            r = row_l[mk]
            ctx = f"**{_len_lbl(L)}**" if m_idx == 0 else ""
            lbl = f"**{mlbl}**" if bold else mlbl
            d_fp4 = 100.0 * (float(r["ttft_ms"]) / t_fp4 - 1.0)
            d_bf16 = 100.0 * (float(r["ttft_ms"]) / t_bf16 - 1.0)
            lines.append(
                f"| {ctx} | {lbl} | {r['ttft_ms']:,.2f} | {d_fp4:+.2f}% | {d_bf16:+.2f}% | "
                f"{r['pack_write_ms']:.2f} | {r['persistent_kv_idx_mib']:,.2f} | {r['peak_alloc_gib']:.3f} |"
            )
    return "\n".join(lines)


def md_table_niah_ruler(s4: dict[str, Any]) -> str:
    lines = [
        "| Method | NIAH-S (12) | NIAH-MV (32) | RULER-VT (8) | 32K (13) | 64K (13) | 128K (13) | 256K (13) | **Total (52)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    bt = s4["by_task"]
    bl = s4["by_length"]
    sm = s4["summary"]
    for mk, mlbl, bold in STAGE4_METHODS:
        lbl = f"**{mlbl}**" if bold else mlbl
        def _fmt(d):
            return f"{d['hits']}/{d['items']} ({d['acc_pct']:.1f}%)"
        def _fmt_short(d):
            return f"{d['hits']}/{d['items']}"
        tot_s = f"{sm[mk]['hits']}/{sm[mk]['items']} ({sm[mk]['acc_pct']:.2f}%)"
        tot_s = f"**{tot_s}**" if bold else tot_s
        lines.append(
            f"| {lbl} | {_fmt(bt['niah_s'][mk])} | {_fmt(bt['niah_mv'][mk])} | {_fmt(bt['ruler_vt'][mk])} | "
            f"{_fmt_short(bl['32768'][mk])} | {_fmt_short(bl['65536'][mk])} | "
            f"{_fmt_short(bl['131072'][mk])} | {_fmt_short(bl['262144'][mk])} | {tot_s} |"
        )
    return "\n".join(lines)


def build_all_md_tables(data: dict[str, Any]) -> dict[str, str]:
    return {
        "live_accuracy": md_table_live_accuracy(data["s2"]),
        "paged_decode": md_table_paged_decode(data["s3"]),
        "cross_domain_govreport": md_table_cross_domain_govreport(data["s3"]),
        "indexer_fidelity": md_table_indexer_fidelity(data["s3"]),
        "effective_bw": md_table_effective_bw(data["s3"]),
        "vram_footprint": md_table_vram_footprint(data["s3"]),
        "decode_append": md_table_decode_append(data["s3"]),
        "prefill_ttft": md_table_prefill_ttft(data["s1"]),
        "niah_ruler": md_table_niah_ruler(data["s4"]),
    }


# ============================================================================
# Deterministic LaTeX Table Builders (exact data parity with Markdown tables)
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


def tex_table_live_accuracy(s2: dict[str, Any]) -> str:
    by_l = s2["by_length"]
    lengths = [int(k) for k in sorted(by_l.keys(), key=int)]
    ncols = 1 + len(lengths)
    hdr_cols = [rf"\textbf{{{_len_lbl(L)} ($n{{=}}{int(by_l[str(L)]['qsa_bf16']['n_spans'])}$)}}" for L in lengths]
    header = r"\textbf{Method} & " + " & ".join(hdr_cols)

    rows = []
    ref_ppls = [f"{by_l[str(L)]['qsa_bf16']['ppl']:.2f}" for L in lengths]
    rows.append(r"\textit{\textcolor{muted}{Reference QSA BF16 PPL}} & " + " & ".join(ref_ppls) + r" \\")

    groups = [
        ("Native QSA baselines", STAGE2_BASELINES),
        ("IsoIndex + BF16 main KV", STAGE2_ISO_BF16),
        ("IsoIndex + NVFP4 main KV", STAGE2_ISO_NVFP4),
    ]
    blocks = [
        (r"\textbf{\textcolor{ink}{KL Divergence ($\times 10^{-3}$ nats/tok, mean $\pm$ SD, $\downarrow$)}}", "kl"),
        (r"\textbf{\textcolor{ink}{Top-1 Token Agreement (\%, mean $\pm$ SD, $\uparrow$)}}", "top1"),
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
                    if metric == "kl":
                        kl_m = float(entry["kl"]) * 1e3
                        kl_sd = _sample_sd(entry["kl_per_span"]) * 1e3
                        vals.append(f"${kl_m:.2f} \\pm {kl_sd:.2f}$")
                    elif metric == "top1":
                        t1_m = float(entry["top1"]) * 100.0
                        t1_sd = _sample_sd(entry["top1_per_span"]) * 100.0
                        vals.append(f"${t1_m:.1f} \\pm {t1_sd:.1f}$")
                    else:
                        dppl = float(entry["ppl"]) - float(ref["ppl"])
                        v_s = "0.00" if abs(round(dppl, 2)) == 0.0 else f"{dppl:+.2f}"
                        vals.append(f"${v_s}$")
                prefix = r"\rowcolor{rowwash}" if mk in ("iso_bal_bf16", "iso_bal_nvfp4") else ""
                rows.append(prefix + lbl + " & " + " & ".join(vals) + r" \\")
    return _tex_wrap("l" + "Y" * len(lengths), header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def _decode_row_tex(key: str, r: dict[str, Any], highlight: bool = False) -> str:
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
        f"{r['b12x_score_fp8_kernel_only']:.1f} & "
        f"{r['iso_fast_s1']:.1f} & \\textbf{{{r['iso_bal_s1']:.1f}}} & {r['iso_acc_s1']:.1f} & "
        f"{r['iso_fast_full']:.1f} & \\textbf{{{r['iso_bal_full']:.1f}}} & {r['iso_acc_full']:.1f} & "
        f"{sp_s1_st:.2f}/{s1_un_s} & {sp_e2e_st:.2f}/{e2e_un_s} & "
        f"{r['iso_bal_surv']:.1f}/{r['iso_acc_surv']:.1f} \\\\"
    )


def _tex_decode_table_common(items: list[tuple[str, dict[str, Any], bool]], sep_every_3: bool = True) -> str:
    super_header = (
        r"& \multicolumn{6}{c}{\textbf{\rule{0pt}{9.5pt}\texttt{b12x} QSA ($\mu$s/L)}} & "
        r"\multicolumn{3}{c}{\textbf{IsoIndex S1 ($\mu$s/L)}} & "
        r"\multicolumn{3}{c}{\textbf{IsoIndex E2E ($\mu$s/L)}} & "
        r"\multicolumn{2}{c}{\textbf{Bal Speedup ($\times$)}} & "
    )
    super_cmidrule = r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(lr){14-15}"
    header = (
        r"\textbf{Config} & \textbf{BF16} & \textbf{FP4} & \textbf{\isohead{Uns.\\FP4}} & "
        r"\textbf{\isohead{FP4\\S1}} & \textbf{\isohead{Uns.\\S1}} & \textbf{\isohead{CuFP8$^*$}} & "
        r"\textbf{Fast} & \textbf{Bal} & \textbf{Acc} & "
        r"\textbf{Fast} & \textbf{Bal} & \textbf{Acc} & "
        r"\textbf{\isohead{S1\\St/Un}} & \textbf{\isohead{E2E\\St/Un}} & \textbf{\isohead{Surv\%\\B/A}}"
    )
    rows = []
    for idx, (key, r, hl) in enumerate(items):
        if key == "ragged_b8":
            rows.append(r"\arrayrulecolor{rulelight}\midrule[0.5pt]")
        elif sep_every_3 and idx > 0 and idx % 3 == 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        rows.append(_decode_row_tex(key, r, highlight=hl))
    return _tex_wrap(
        "l" + "Y" * 12 + "ccc",
        header,
        rows,
        fontsize=r"\fontsize{6.2}{7.6}\selectfont",
        tabcolsep="1.0pt",
        super_header=super_header,
        super_cmidrule=super_cmidrule,
    )


def tex_table_paged_decode(s3: dict[str, Any]) -> str:
    items = [(k, r, k.startswith("L256K_")) for k, r in s3["uniform"].items()]
    items.append(("ragged_b8", s3["ragged_b8"], True))
    return _tex_decode_table_common(items, sep_every_3=True)


def tex_table_cross_domain_govreport(s3: dict[str, Any]) -> str:
    items = [(k, r, k == "Gov_L256K_B16") for k, r in s3["cross_domain_govreport"].items()]
    return _tex_decode_table_common(items, sep_every_3=True)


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
        r"\textbf{Config} & \textbf{\isohead{Surv \%\\(F{=}B / A)}} & "
        r"\textbf{\isohead{Exact Recall@512 (\%)\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{Score Capture (\%)\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{Pure-BF16 RL2\\(Fast / Bal / Acc)}} & "
        r"\textbf{\isohead{NVFP4-Masked RL2\\(\texttt{b12x} FP4 / IsoB)}}"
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
        r"\textbf{\isohead{\texttt{b12x} Uns.\\S1 (GB/s)}} & "
        r"\textbf{\isohead{\texttt{b12x} TriBF16$^*$\\(GB/s)}} & "
        r"\textbf{\isohead{\texttt{b12x} CuFP8$^*$\\(GB/s)}} & "
        r"\textbf{\isohead{IsoF Act.\\BW (GB/s)}} & \textbf{\isohead{IsoB Act.\\BW (GB/s)}} & "
        r"\textbf{\isohead{IsoF BF16-Eq.\\(GB/s)}} & \textbf{\isohead{IsoB BF16-Eq.\\(GB/s)}}"
    )
    rows = []
    for key, r, hl in shapes:
        if key.startswith("Gov_"):
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        tot_tok = int(r["vram"]["tot_tokens"])
        bw_s1 = _bw_gbps(tot_tok, 64.0, r["b12x_nvfp4_s1"])
        bw_uns = _bw_gbps(tot_tok, 64.0, r["b12x_unsorted_s1"])
        bw_tri = _bw_gbps(tot_tok, 64.0, r["b12x_score_triton_tiled_bf16_kernel_only"])
        bw_fp8 = _bw_gbps(tot_tok, 32.0, r["b12x_score_fp8_kernel_only"])
        b_f = 8.5 + (r["iso_fast_surv"] / 100.0) * 16.5
        b_b = 8.5 + (r["iso_bal_surv"] / 100.0) * 24.5
        bw_f_act = _bw_gbps(tot_tok, b_f, r["iso_fast_s1"])
        bw_b_act = _bw_gbps(tot_tok, b_b, r["iso_bal_s1"])
        bw_f_eq = _bw_gbps(tot_tok, 64.0, r["iso_fast_s1"])
        bw_b_eq = _bw_gbps(tot_tok, 64.0, r["iso_bal_s1"])
        prefix = r"\rowcolor{rowwash}" if hl else ""
        rows.append(
            f"{prefix}{_cfg_tex_label(key)} & {bw_s1:,.1f} & {bw_uns:,.1f} & {bw_tri:,.1f} & {bw_fp8:,.1f} & "
            f"{bw_f_act:,.1f} & {bw_b_act:,.1f} & \\textbf{{{bw_f_eq:,.1f}}} & \\textbf{{{bw_b_eq:,.1f}}} \\\\"
        )
    return _tex_wrap("lYYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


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
        r"& & \multicolumn{5}{c}{\textbf{\rule{0pt}{9.5pt}Total 10-Layer QSA VRAM (MiB)}} & & "
        r"\multicolumn{2}{c}{\textbf{Indexer-Only 10L}}"
    )
    super_cmidrule = r"\cmidrule(lr){3-7}\cmidrule(lr){9-10}"
    header = (
        r"\textbf{Config} & \textbf{Tokens} & \textbf{BF16} & \textbf{FP8} & \textbf{FP4} & "
        r"\textbf{IsoF} & \textbf{IsoB/A} & \textbf{\isohead{Total Red.\\vs.\ BF16}} & "
        r"\textbf{\isohead{\texttt{b12x} / 2+2b /\\2+4b (MiB)}} & \textbf{\isohead{Idx Red.\\(2+2b/2+4b)}}"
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
            f"{prefix}{_cfg_tex_label(key)} & {v['tot_tokens']:,} & {v['b12x_bf16_10L_mib']:,.1f} & "
            f"{v['b12x_fp8_10L_mib']:,.1f} & {v['b12x_nvfp4_10L_mib']:,.1f} & "
            f"\\textbf{{{v['iso_fast_nvfp4_10L_mib']:,.1f}}} & \\textbf{{{v['iso_bal_acc_nvfp4_10L_mib']:,.1f}}} & "
            f"{red_f:.2f}$\\times$/{red_b:.2f}$\\times$ & "
            f"{idx['b12x_bf16']:,.1f}/{idx['iso_2p2']:,.1f}/{idx['iso_2p4']:,.1f} & "
            f"\\textbf{{{ired_22:.2f}$\\times$/{ired_24:.2f}$\\times$}} \\\\"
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
        r"\textbf{Batch} & \textbf{\isohead{Main KV \texttt{write\_kv} Cold/Warm ($\mu$s)\\BF16 $\mid$ FP8 $\mid$ NVFP4}} & "
        r"\textbf{Mode} & \textbf{\isohead{\texttt{b12x} BF16\\Cold/Warm ($\mu$s)}} & "
        r"\textbf{\isohead{Iso 2+2b\\Cold/Warm ($\mu$s)}} & \textbf{\isohead{Iso 2+4b\\Cold/Warm ($\mu$s)}}"
    )
    rows = []
    for b_idx, b in enumerate(("1", "8", "16")):
        if b_idx > 0:
            rows.append(r"\arrayrulecolor{rulefaint}\midrule[0.35pt]")
        e = t3[b]
        mkv = (
            f"{e['b12x_bf16_write_kv_cold_us']:.2f}/{e['b12x_bf16_write_kv_warm_us']:.2f} $\\mid$ "
            f"{e['b12x_fp8_write_kv_cold_us']:.2f}/{e['b12x_fp8_write_kv_warm_us']:.2f} $\\mid$ "
            f"{e['b12x_nvfp4_write_kv_cold_us']:.2f}/{e['b12x_nvfp4_write_kv_warm_us']:.2f}"
        )
        st = e["staggered_per_step"]
        si = e["simultaneous_all_close"]
        mode_lbl = "Staggered (75/25)" if b == "1" else r"Staggered ($B/4$ close)"
        rows.append(
            f"\\rowcolor{{rowwash}}\\textbf{{$B{{=}}{b}$}} & {mkv} & {mode_lbl} & "
            f"{st['b12x_bf16_cold_us']:.2f} / {st['b12x_bf16_warm_us']:.2f} & "
            f"\\textbf{{{st['iso_2p2_cold_us']:.2f} / {st['iso_2p2_warm_us']:.2f}}} & "
            f"\\textbf{{{st['iso_2p4_cold_us']:.2f} / {st['iso_2p4_warm_us']:.2f}}} \\\\"
        )
        if "non_close_step" in st:
            nc = st["non_close_step"]
            rows.append(
                f" & & Non-closing (75\\%) & "
                f"{nc['b12x_bf16_cold_us']:.2f} / {nc['b12x_bf16_warm_us']:.2f} & "
                f"\\textbf{{{nc['iso_2p2_cold_us']:.2f} / {nc['iso_2p2_warm_us']:.2f}}} & "
                f"\\textbf{{{nc['iso_2p4_cold_us']:.2f} / {nc['iso_2p4_warm_us']:.2f}}} \\\\"
            )
        sim_lbl = "Simultaneous close (25\\%)" if b == "1" else "Simultaneous all-close"
        rows.append(
            f" & & {sim_lbl} & "
            f"{si['b12x_bf16_cold_us']:.2f} / {si['b12x_bf16_warm_us']:.2f} & "
            f"{si['iso_2p2_cold_us']:.2f} / {si['iso_2p2_warm_us']:.2f} & "
            f"{si['iso_2p4_cold_us']:.2f} / {si['iso_2p4_warm_us']:.2f} \\\\"
        )
    return _tex_wrap("cllYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.4pt")


def tex_table_prefill_ttft(s1: dict[str, Any]) -> str:
    header = (
        r"\textbf{Context} & \textbf{Method} & \textbf{\isohead{Mean TTFT\\(ms)}} & "
        r"\textbf{\isohead{$\Delta$ vs.\\QSA NVFP4}} & \textbf{\isohead{$\Delta$ vs.\\QSA BF16}} & "
        r"\textbf{\isohead{Pack+Write\\(ms)}} & \textbf{\isohead{Persistent Pool\\(MiB)}} & "
        r"\textbf{\isohead{Peak Alloc\\(GiB)}}"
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
                f"{prefix}{ctx} & {lbl} & {r['ttft_ms']:,.2f} & {d_fp4:+.2f}\\% & {d_bf16:+.2f}\\% & "
                f"{r['pack_write_ms']:.2f} & {r['persistent_kv_idx_mib']:,.2f} & {r['peak_alloc_gib']:.3f} \\\\"
            )
    return _tex_wrap("clYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.2pt")


def tex_table_niah_ruler(s4: dict[str, Any]) -> str:
    header = (
        r"\textbf{Method} & \textbf{\isohead{NIAH-S\\(12)}} & \textbf{\isohead{NIAH-MV\\(32)}} & "
        r"\textbf{\isohead{RULER-VT\\(8)}} & \textbf{\isohead{32K\\(13)}} & \textbf{\isohead{64K\\(13)}} & "
        r"\textbf{\isohead{128K\\(13)}} & \textbf{\isohead{256K\\(13)}} & \textbf{\isohead{Total\\(52)}}"
    )
    bt = s4["by_task"]
    bl = s4["by_length"]
    sm = s4["summary"]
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
        rows.append(
            f"{prefix}{lbl} & {_fmt(bt['niah_s'][mk])} & {_fmt(bt['niah_mv'][mk])} & {_fmt(bt['ruler_vt'][mk])} & "
            f"{_fmt_short(bl['32768'][mk])} & {_fmt_short(bl['65536'][mk])} & "
            f"{_fmt_short(bl['131072'][mk])} & {_fmt_short(bl['262144'][mk])} & {tot_s} \\\\"
        )
    return _tex_wrap("lYYYYYYYY", header, rows, fontsize=r"\scriptsize", tabcolsep="2.0pt")


def build_all_tex_tables(data: dict[str, Any]) -> dict[str, str]:
    return {
        "live_accuracy": tex_table_live_accuracy(data["s2"]),
        "paged_decode": tex_table_paged_decode(data["s3"]),
        "cross_domain_govreport": tex_table_cross_domain_govreport(data["s3"]),
        "indexer_fidelity": tex_table_indexer_fidelity(data["s3"]),
        "effective_bw": tex_table_effective_bw(data["s3"]),
        "vram_footprint": tex_table_vram_footprint(data["s3"]),
        "decode_append": tex_table_decode_append(data["s3"]),
        "prefill_ttft": tex_table_prefill_ttft(data["s1"]),
        "niah_ruler": tex_table_niah_ruler(data["s4"]),
    }


def write_tex_tables(tex_dir: Path, tex_tables: dict[str, str]) -> list[Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tid, content in tex_tables.items():
        out_path = tex_dir / f"table_{tid}.tex"
        out_path.write_text(content, encoding="utf-8")
        written.append(out_path)
    return written


def inject_tables_into_markdown(md_path: Path, tables: dict[str, str]) -> list[str]:
    orig_text = md_path.read_text(encoding="utf-8")
    begin_ids = re.findall(r"<!-- BEGIN_AUTO_TABLE:([A-Za-z0-9_]+) -->", orig_text)
    end_ids = re.findall(r"<!-- END_AUTO_TABLE:([A-Za-z0-9_]+) -->", orig_text)
    if begin_ids != end_ids:
        raise ValueError(f"Mismatched AUTO_TABLE begin/end markers in {md_path}: begin={begin_ids}, end={end_ids}")
    if len(begin_ids) != len(set(begin_ids)):
        raise ValueError(f"Duplicate AUTO_TABLE markers in {md_path}: {begin_ids}")
    missing = [tid for tid in begin_ids if tid not in tables]
    if missing:
        raise KeyError(f"Markdown {md_path} references AUTO_TABLE ids not built from available JSONs: {missing}")

    text = orig_text
    replaced = []
    for tid in begin_ids:
        content = tables[tid]
        pat = re.compile(
            rf"(<!-- BEGIN_AUTO_TABLE:{re.escape(tid)} -->)[ \t]*\r?\n(?:.*?\r?\n)?[ \t]*(<!-- END_AUTO_TABLE:{re.escape(tid)} -->)",
            re.DOTALL,
        )
        matches = list(pat.finditer(text))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly 1 AUTO_TABLE block for '{tid}' in {md_path}, found {len(matches)}")
        text = pat.sub(lambda m, c=content: f"{m.group(1)}\n{c}\n{m.group(2)}", text, count=1)
        replaced.append(tid)
    if text != orig_text:
        md_path.write_text(text, encoding="utf-8")
    return replaced


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministically build/inject IsoIndex paper tables from raw JSONs.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--model-slug", default=DEFAULT_SLUG)
    ap.add_argument("--primary-clock", choices=("2200",), default="2200")
    ap.add_argument("--out-tex-dir", type=Path, default=None, help="Write standalone LaTeX table files (table_<id>.tex).")
    ap.add_argument("--inject-md", type=Path, default=None, help="Inject auto-generated tables into a Markdown file in place.")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional standalone Markdown preview of all generated tables.")
    args = ap.parse_args()

    data = load_isoindex_jsons(args.results_dir, slug=args.model_slug, primary_clock=args.primary_clock)
    md_tables = build_all_md_tables(data)
    print(f"Loaded IsoIndex raw JSONs ({data['clock']}); built {len(md_tables)} deterministic tables: {list(md_tables.keys())}")

    out_tex_dir = args.out_tex_dir
    if out_tex_dir is None and args.inject_md is None and args.out_md is None:
        out_tex_dir = REPO_ROOT / "paper" / "tables"

    if out_tex_dir is not None:
        tex_tables = build_all_tex_tables(data)
        written = write_tex_tables(out_tex_dir, tex_tables)
        print(f"Wrote {len(written)} LaTeX tables to {out_tex_dir}")

    if args.inject_md is not None:
        replaced = inject_tables_into_markdown(args.inject_md, md_tables)
        print(f"Injected {len(replaced)} tables into {args.inject_md}: {replaced}")

    if args.out_md is not None:
        parts = [f"# Auto-Generated IsoIndex Tables ({data['clock']})\n"]
        for k, v in md_tables.items():
            parts.append(f"## {k}\n\n{v}\n")
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(parts), encoding="utf-8")
        print(f"Wrote preview to {args.out_md}")


if __name__ == "__main__":
    main()
