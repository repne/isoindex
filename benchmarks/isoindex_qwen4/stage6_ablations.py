"""
Stage 6 (Prompt Stage 2): Theoretical Component Ablations & Zero-Calibration Causal Chunk-0 Gauge.

Runs purely on already-captured real Qwen4-35B-A3B 64K & 256K QSA snapshots across all 6 saved
layers [3, 11, 19, 27, 35, 39] (zero 40-layer model load):
  - Ablation A: Dual-Gauge & Isotropization Waterfall (A0..A4) on 2+4b and 2+2b at z=1.0 (64K & 256K)
  - Ablation B: Bachelier-Stein Posterior & Kink-Variance Waterfall (B0..B3) across z in {0.5..2.0}
  - Ablation C: Calibration Corpus Size (4K, 16K, 64K MultiHopRAG) vs Zero-Calibration Online
                Causal Chunk-0 (4K / 8K GovReport) + exact GPU wall-clock ms of fit_centered_bures_gauge

Saves results to `results/qwen4_35b_a3b_isoindex_stage6_ablations.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import isoindex_cutedsl as ii  # MUST import before b12x
from b12x.attention import paged_decode, qsa
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    ALL_QSA_LAYERS,
    BUDGET_GROUPS,
    COMP_PAGE_SIZE,
    GROUP_SIZE,
    PAGE_SIZE,
    SAMPLE_LAYERS,
    load_gauges,
)

DEV = torch.device("cuda:0")
DEFAULT_DATA_DIR = "/tmp/isoindex_qwen4_kv"
DEFAULT_GOV_DIR = "/tmp/isoindex_qwen4_kv_gov"
DEFAULT_CAL_CACHE = "/tmp/isoindex_qwen4_cal_ablation.pt"
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage6_ablations.json"

INV_SQRT128 = 1.0 / math.sqrt(128.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
COARSE_EDGE = ii.COARSE_EDGE
E2_CONST = ii.DERIVED_E2_RATIO


def fwht_128(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal FWHT-128 along last dim (float32)."""
    h = x.float().reshape(-1, 128)
    step = 1
    while step < 128:
        h = h.view(-1, 128 // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
        step *= 2
    return (h * INV_SQRT128).reshape(x.shape)


def _ndtr(x: torch.Tensor) -> torch.Tensor:
    return torch.special.ndtr(x)


def _npdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) * INV_SQRT2PI


@torch.no_grad()
def fit_diagonal_cs_gauge(
    Q_fit: torch.Tensor,
    K_fit: torch.Tensor,
    seed: int = 2026,
) -> ii.IsoIndexGauge:
    """(A3) Centered + Pair-Isotropic RoPE + Diagonal Cauchy-Schwarz NoPE gauge."""
    dev = K_fit.device
    qf = Q_fit.reshape(-1, 128).double()
    kf = K_fit.reshape(-1, 128).double()

    mu_k_nope = kf[:, 64:].mean(dim=0)
    kf_cen = kf.clone()
    kf_cen[:, 64:] = kf_cen[:, 64:] - mu_k_nope.unsqueeze(0)

    q_r2 = qf[:, :64].pow(2).mean(dim=0)
    k_r2 = kf_cen[:, :64].pow(2).mean(dim=0)
    q_pair = 0.5 * (q_r2[:32] + q_r2[32:]) + 1e-8
    k_pair = 0.5 * (k_r2[:32] + k_r2[32:]) + 1e-8
    gk_rope = (q_pair / k_pair).pow(0.25)
    gk_rope = torch.cat([gk_rope, gk_rope], dim=0)
    gq_rope = 1.0 / gk_rope

    qn2 = qf[:, 64:].pow(2).mean(dim=0) + 1e-8
    kn2 = kf_cen[:, 64:].pow(2).mean(dim=0) + 1e-8
    gk_diag = (qn2 / kn2).pow(0.25)
    gq_diag = 1.0 / gk_diag
    GK_nope = torch.diag(gk_diag).float().contiguous()
    GQ_nope = torch.diag(gq_diag).float().contiguous()

    return ii.IsoIndexGauge(
        mu_k_nope=mu_k_nope.float().contiguous(),
        gq_rope=gq_rope.float().contiguous(),
        gk_rope=gk_rope.float().contiguous(),
        GQ_nope=GQ_nope,
        GK_nope=GK_nope,
        rad128=ii.make_rademacher_128(dev, seed=seed),
    )


@torch.no_grad()
def make_identity_gauge(dev: torch.device, mu_k_nope: torch.Tensor | None = None, seed: int = 2026) -> ii.IsoIndexGauge:
    eye = torch.eye(64, device=dev, dtype=torch.float32).contiguous()
    ones = torch.ones(64, device=dev, dtype=torch.float32).contiguous()
    mu = mu_k_nope.to(dev).float().contiguous() if mu_k_nope is not None else torch.zeros(64, device=dev, dtype=torch.float32)
    return ii.IsoIndexGauge(
        mu_k_nope=mu,
        gq_rope=ones.clone(),
        gk_rope=ones.clone(),
        GQ_nope=eye.clone(),
        GK_nope=eye.clone(),
        rad128=ii.make_rademacher_128(dev, seed=seed),
    )


@torch.no_grad()
def transform_qk(
    q: torch.Tensor,         # [Q, 4, 128] f32
    k: torch.Tensor,         # [G, 128] f32
    gauge: ii.IsoIndexGauge,
    use_hadamard: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (q_tilde [Q,4,128], k_tilde [G,128], bias [Q,4])."""
    bias = (q[:, :, 64:] * gauge.mu_k_nope[None, None, :]).sum(dim=-1)  # [Q, 4]
    kc = k.clone()
    kc[:, 64:] = kc[:, 64:] - gauge.mu_k_nope[None, :]

    q_g = torch.empty_like(q)
    q_g[:, :, :64] = q[:, :, :64] * gauge.gq_rope[None, None, :]
    q_g[:, :, 64:] = torch.matmul(q[:, :, 64:], gauge.GQ_nope)

    k_g = torch.empty_like(kc)
    k_g[:, :64] = kc[:, :64] * gauge.gk_rope[None, :]
    k_g[:, 64:] = torch.matmul(kc[:, 64:], gauge.GK_nope)

    if use_hadamard:
        q_t = fwht_128(q_g * gauge.rad128[None, None, :])
        k_t = fwht_128(k_g * gauge.rad128[None, :])
    else:
        q_t = q_g
        k_t = k_g
    return q_t, k_t, bias


@torch.no_grad()
def compute_trace_distortion(
    q: torch.Tensor,         # [Q, 4, 128] f32
    k: torch.Tensor,         # [G, 128] f32
    gauge: ii.IsoIndexGauge,
) -> tuple[float, float]:
    """Compute trace product tr(G_Q Sig_Q G_Q^T) * tr(G_K Sig_K G_K^T) on (NoPE-64, Full-128)."""
    qf = q.reshape(-1, 128).double()
    kf = k.reshape(-1, 128).double()
    kc = kf.clone()
    kc[:, 64:] = kc[:, 64:] - gauge.mu_k_nope.double()[None, :]

    gq_r = gauge.gq_rope.double()
    gk_r = gauge.gk_rope.double()
    GQ = gauge.GQ_nope.double()
    GK = gauge.GK_nope.double()

    qn = qf[:, 64:] @ GQ
    kn = kc[:, 64:] @ GK
    tr_qn = qn.pow(2).sum(dim=-1).mean().item()
    tr_kn = kn.pow(2).sum(dim=-1).mean().item()

    qr = qf[:, :64] * gq_r[None, :]
    kr = kc[:, :64] * gk_r[None, :]
    tr_qf = (qr.pow(2).sum(dim=-1) + qn.pow(2).sum(dim=-1)).mean().item()
    tr_kf = (kr.pow(2).sum(dim=-1) + kn.pow(2).sum(dim=-1)).mean().item()
    return tr_qn * tr_kn, tr_qf * tr_kf


@torch.no_grad()
def nested_quantize_sim(
    k_t: torch.Tensor,       # [G, 128] f32
    lsb_bits: int,
    lut: torch.Tensor,       # [4 * 2^lsb_bits] f32
    sub_thresh: torch.Tensor,  # [4, 2^lsb_bits - 1] f32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact bit-plane simulation matching IsoIndexPackKernel:
    Returns (k_2b [G,128], k_full [G,128], s2 [G], empirical_e2_ratio).
    """
    s2 = k_t.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)  # [G]
    kn = k_t / s2[:, None]

    # 2-bit coarse bin
    c_bin = torch.zeros_like(kn, dtype=torch.int64)
    c_bin = torch.where(kn >= -COARSE_EDGE, torch.ones_like(c_bin), c_bin)
    c_bin = torch.where(kn >= 0.0, torch.full_like(c_bin, 2), c_bin)
    c_bin = torch.where(kn >= COARSE_EDGE, torch.full_like(c_bin, 3), c_bin)

    # Snapped FP8 2-bit centroids: [-2.5, -0.75, +0.75, +2.5] / alpha_2
    # Note alpha_2 = 1.6553 -> centroids = [-1.5103, -0.4531, +0.4531, +1.5103]
    c2_vals = torch.tensor([-2.5 / 1.6553, -0.75 / 1.6553, 0.75 / 1.6553, 2.5 / 1.6553], device=k_t.device)
    k_2b = c2_vals[c_bin] * s2[:, None]

    # Empirical residual scale ratio e2_emp / (0.3428 * s2)
    res = k_t - k_2b
    e2_emp = res.pow(2).mean(dim=-1).sqrt()
    e2_ratio = (e2_emp / (E2_CONST * s2)).mean().item()

    # Conditional LSB quantization inside each coarse bin
    K = 1 << lsb_bits
    thr = sub_thresh[c_bin]  # [G, 128, K-1]
    lsb_idx = (kn.unsqueeze(-1) >= thr).sum(dim=-1)  # [G, 128] in 0..K-1
    flat_idx = c_bin * K + lsb_idx
    k_full = lut[flat_idx] * s2[:, None]
    return k_2b, k_full, s2, e2_ratio


@torch.no_grad()
def eval_bachelier_variants_gpu(
    q_t: torch.Tensor,       # [Q, 4, 128] f32
    k_t: torch.Tensor,       # [G, 128] f32
    k_2b: torch.Tensor,      # [G, 128] f32
    k_full: torch.Tensor,    # [G, 128] f32
    s2: torch.Tensor,        # [G] f32
    bias: torch.Tensor,      # [Q, 4] f32
    q_pos: torch.Tensor,     # [Q] i64
    exact_scores: torch.Tensor,  # [Q, G] f32 (exact FP32 QSA scores)
    z_list: list[float],
    variant: str,            # "B0_naive_relu", "B1_indep_var", "B2_gram_nokink", "B3_full_bs"
) -> dict:
    """
    Evaluate Pass-1 posterior mean, std, bias, z-score calibration, survivor %, and Recall@512
    for exact two-sided order-statistic screening on real Qwen4 queries.
    """
    Q, H, D = q_t.shape
    G = k_t.shape[0]
    e2 = E2_CONST * s2  # [G]

    # Precompute per-query Gram G_mat [Q, 4, 4] and head norms ||q_h|| [Q, 4]
    G_mat = torch.bmm(q_t, q_t.transpose(1, 2))  # [Q, 4, 4]
    q_norm = torch.diagonal(G_mat, dim1=1, dim2=2).clamp(min=1e-12).sqrt()  # [Q, 4]

    # Pass-1 coarse dots: [Q, 4, G]
    mu_hat = torch.einsum("qhd,gd->qhg", q_t, k_2b) + bias[:, :, None]  # [Q, 4, G]
    sig_h = q_norm[:, :, None] * e2[None, None, :]  # [Q, 4, G]
    sig_safe = sig_h.clamp(min=1e-12)
    t_h = (mu_hat / sig_safe).clamp(-8.0, 8.0)
    phi_h = _npdf(t_h)
    Phi_h = _ndtr(t_h)

    # Exact per-head Bachelier mean m_h = mu*Phi + sig*phi
    m_h = mu_hat * Phi_h + sig_h * phi_h
    I_bach = m_h.sum(dim=1) * INV_SQRT128  # [Q, G]
    I_naive = torch.relu(mu_hat).sum(dim=1) * INV_SQRT128  # [Q, G]

    # Variance components (before 1/128 scaling)
    # Independent-head variance (exact ReLU variance per head):
    # v_h = (mu^2 + sig^2)*Phi + mu*sig*phi - m_h^2
    # Kink excess beta_h^2 = max(v_h - (sig_h * Phi_h)^2, 0)
    v_h = ((mu_hat * mu_hat + sig_h * sig_h) * Phi_h + mu_hat * sig_h * phi_h - m_h * m_h).clamp(min=0.0)
    lin_h = (sig_h * Phi_h).pow(2)
    beta_sq = (v_h - lin_h).clamp(min=0.0)

    # Correlated Gram-Stein term: e2^2 * Phi^T G Phi
    # Phi_h: [Q, 4, G], G_mat: [Q, 4, 4]
    GPhi = torch.einsum("qij,qjg->qig", G_mat, Phi_h)
    gram_term = (e2[None, :] ** 2) * (Phi_h * GPhi).sum(dim=1).clamp(min=0.0)  # [Q, G]

    var_indep = (lin_h.sum(dim=1)) / 128.0
    var_gram_nokink = gram_term / 128.0
    var_full = (gram_term + beta_sq.sum(dim=1)) / 128.0

    if variant == "B0_naive_relu":
        I_hat = I_naive
        sig_S = var_full.clamp(min=1e-12).sqrt()
    elif variant == "B1_indep_var":
        I_hat = I_bach
        sig_S = var_indep.clamp(min=1e-12).sqrt()
    elif variant == "B2_gram_nokink":
        I_hat = I_bach
        sig_S = var_gram_nokink.clamp(min=1e-12).sqrt()
    elif variant == "B3_full_bs":
        I_hat = I_bach
        sig_S = var_full.clamp(min=1e-12).sqrt()
    else:
        raise ValueError(variant)

    # Refined Pass-2 scores for survivors: [Q, G]
    mu_ref = torch.einsum("qhd,gd->qhg", q_t, k_full) + bias[:, :, None]
    S_ref = torch.relu(mu_ref).sum(dim=1) * INV_SQRT128

    # Causal mask per query
    g_ids = torch.arange(G, device=q_t.device)[None, :]
    G_q = ((q_pos + 1) // GROUP_SIZE)[:, None]  # [Q, 1]
    valid = g_ids < G_q  # [Q, G]

    # Calibration diagnostics on valid groups
    err = I_hat - exact_scores
    rmse_p1 = err[valid].pow(2).mean().sqrt().item()
    mean_bias = err[valid].mean().item()

    # Standardized residual (S - I_hat) / sig_S
    # Avoid near-zero denominator where all 4 heads are deeply negative (t_h < -6)
    active = valid & (sig_S > 1e-4)
    z_res = (exact_scores[active] - I_hat[active]) / sig_S[active]
    z_std_all = z_res.std(unbiased=True).item() if z_res.numel() > 1 else 0.0

    # Kink band: at least one head has |t_h| < 1.0 (and active)
    in_kink = active & ((t_h.abs() < 1.0).any(dim=1))
    z_res_kink = (exact_scores[in_kink] - I_hat[in_kink]) / sig_S[in_kink]
    z_std_kink = z_res_kink.std(unbiased=True).item() if z_res_kink.numel() > 1 else 0.0
    # Strict all-kink / active-kink head ratio
    kink_frac = in_kink.float().sum().item() / max(1.0, active.float().sum().item())

    # Identify top-10% sharpest queries (by top-512 mean / overall mean ratio)
    sharpness = []
    exact_top512_sets = []
    for qi in range(Q):
        gq = int(G_q[qi, 0].item())
        sc_q = exact_scores[qi, :gq]
        top_vals, top_idx = torch.topk(sc_q, min(BUDGET_GROUPS, gq))
        exact_top512_sets.append(set(top_idx.cpu().tolist()))
        sharpness.append(float(top_vals.mean().item() / max(1e-6, sc_q.mean().item())))
    n_sharp = max(1, math.ceil(0.10 * Q))
    sharp_order = sorted(range(Q), key=lambda i: sharpness[i], reverse=True)
    sharp_q_set = set(sharp_order[:n_sharp])

    per_z = {}
    for z in z_list:
        L_sc = (I_hat - z * sig_S).clamp(min=0.0)
        U_sc = (I_hat + z * sig_S).clamp(min=0.0)
        recalls = []
        sharp_recalls = []
        survs = []
        certs = []
        cert_precs = []
        sel_groups_list = []
        for qi in range(Q):
            gq = int(G_q[qi, 0].item())
            if gq <= BUDGET_GROUPS:
                sel_set = set(range(gq))
                recalls.append(1.0)
                if qi in sharp_q_set:
                    sharp_recalls.append(1.0)
                survs.append(0.0)
                certs.append(1.0)
                cert_precs.append(1.0)
                sel_groups_list.append(torch.arange(gq, device=q_t.device, dtype=torch.int32))
                continue
            Lq = L_sc[qi, :gq]
            Uq = U_sc[qi, :gq]
            # Exact order-statistic thresholds matching IsoIndexHistThreshKernel
            tau_L = torch.kthvalue(Lq, gq - BUDGET_GROUPS + 1).values
            tau_U = torch.kthvalue(Uq, gq - BUDGET_GROUPS + 1).values
            is_cert = Lq > tau_U
            is_surv = (~is_cert) & (Uq >= tau_L)
            n_cert = int(is_cert.sum().item())
            n_surv = int(is_surv.sum().item())
            survs.append(n_surv / gq)
            certs.append(n_cert / BUDGET_GROUPS)
            ex_set = exact_top512_sets[qi]
            if n_cert > 0:
                cert_ids = torch.nonzero(is_cert, as_tuple=False).squeeze(-1).cpu().tolist()
                cert_precs.append(sum(1 for g in cert_ids if g in ex_set) / len(cert_ids))

            # Build candidate pool: Credible-In gets 1e6 + L_g, Survivor gets S_ref
            cand_sc = torch.full((gq,), -1.0, device=q_t.device)
            cand_sc = torch.where(is_cert, 1e6 + Lq, cand_sc)
            cand_sc = torch.where(is_surv, S_ref[qi, :gq], cand_sc)
            _, sel_idx = torch.topk(cand_sc, BUDGET_GROUPS)
            sel_groups_list.append(sel_idx.to(torch.int32))
            sel_set = set(sel_idx.cpu().tolist())
            rec = len(sel_set & ex_set) / BUDGET_GROUPS
            recalls.append(rec)
            if qi in sharp_q_set:
                sharp_recalls.append(rec)

        per_z[str(z)] = {
            "z": z,
            "surv_pct": 100.0 * sum(survs) / len(survs),
            "cert_pct_of_budget": 100.0 * sum(certs) / len(certs),
            "cert_precision_pct": (100.0 * sum(cert_precs) / len(cert_precs)) if cert_precs else None,
            "recall_at_512_pct": 100.0 * sum(recalls) / len(recalls),
            "sharp10_recall_at_512_pct": 100.0 * sum(sharp_recalls) / len(sharp_recalls),
            "_sel_groups": sel_groups_list,
        }

    return {
        "rmse_p1": rmse_p1,
        "mean_bias": mean_bias,
        "z_std_all": z_std_all,
        "z_std_kink": z_std_kink,
        "kink_frac": kink_frac,
        "per_z": per_z,
    }


@torch.no_grad()
def compute_stage2_rl2(
    q_main: torch.Tensor,       # [Q, 16, 256] bf16
    K_bf16: torch.Tensor,       # [2, L, 256] bf16
    V_bf16: torch.Tensor,       # [2, L, 256] bf16
    out_ref: torch.Tensor,      # [Q, 16, 256] f32
    q_pos: torch.Tensor,        # [Q] i64
    sel_groups_list: list[torch.Tensor],
    k_fp4_cache, v_fp4_cache, ks_fp4_cache, vs_fp4_cache, bt_seq,
) -> tuple[float, float]:
    """Compute exact single-layer Stage-2 output Rel-L2 under BOTH pure BF16 and NVFP4 main KV."""
    Q = q_main.shape[0]
    L = K_bf16.shape[1]
    scale = 1.0 / math.sqrt(256.0)

    # Pure BF16 Stage-2
    rl2_bf16_list = []
    sel_pos_all = torch.full((Q, 2051), -1, device=DEV, dtype=torch.int32)
    for qi in range(Q):
        pos = int(q_pos[qi].item())
        g_ids = sel_groups_list[qi]  # [<=512] i32
        toks_g = (g_ids[:, None] * 4 + torch.arange(4, device=DEV, dtype=torch.int32)[None, :]).reshape(-1)
        g_raw = (pos + 1) // 4
        tail_n = (pos + 1) - g_raw * 4
        if tail_n > 0:
            tail_t = torch.arange(g_raw * 4, pos + 1, device=DEV, dtype=torch.int32)
            all_t = torch.cat([toks_g, tail_t], dim=0)
            sel_pos_all[qi, 2048 : 2048 + tail_n] = tail_t
        else:
            all_t = toks_g
        sel_pos_all[qi, : toks_g.numel()] = toks_g

        # Exact GQA (16 Q heads, 2 KV heads -> group 8)
        idx_l = all_t.long()
        k_sel = K_bf16[:, idx_l, :].float()  # [2, M, 256]
        v_sel = V_bf16[:, idx_l, :].float()  # [2, M, 256]
        q_i = q_main[qi].float().view(2, 8, 256)
        logits = torch.einsum("ghd,gmd->ghm", q_i, k_sel) * scale
        w = torch.softmax(logits, dim=-1)
        out_i = torch.einsum("ghm,gmd->ghd", w, v_sel).reshape(16, 256)
        ref_i = out_ref[qi].float()
        # Mean per-head Rel-L2 (exact match to stage3_latency_mem_isoindex.py!)
        rl2_bf16_list.append(((out_i - ref_i).norm(dim=-1) / (ref_i.norm(dim=-1) + 1e-8)).mean().item())

    # NVFP4 Stage-2 via real b12x launch_sparse_paged_gqa
    req_ids = torch.zeros((Q,), device=DEV, dtype=torch.int64)
    out_fp4 = torch.empty((Q, 16, 256), device=DEV, dtype=torch.bfloat16)
    po = torch.empty((Q, 8, 16, 256), device=DEV, dtype=torch.float32)
    pl = torch.empty((Q, 8, 16), device=DEV, dtype=torch.float32)
    qsa.launch_sparse_paged_gqa(
        query=q_main, key_cache=k_fp4_cache, value_cache=v_fp4_cache,
        key_scales=ks_fp4_cache, value_scales=vs_fp4_cache,
        block_table=bt_seq, request_ids=req_ids,
        selected_positions=sel_pos_all, query_positions=q_pos,
        output=out_fp4, output_lse=None,
        partial_output=po, partial_lse=pl,
        softmax_scale=scale, block_n=16, splits=8, direct=False,
    )
    rl2_fp4_list = []
    for qi in range(Q):
        ref_i = out_ref[qi].float()
        rl2_fp4_list.append(((out_fp4[qi].float() - ref_i).norm(dim=-1) / (ref_i.norm(dim=-1) + 1e-8)).mean().item())
    return sum(rl2_bf16_list) / len(rl2_bf16_list), sum(rl2_fp4_list) / len(rl2_fp4_list)


def load_captured_docs(data_dir: str, L: int, li: int):
    docs = []
    d_i = 0
    while True:
        p = os.path.join(data_dir, f"L{L}_d{d_i}_L{li}.pt")
        if not os.path.exists(p):
            break
        docs.append(torch.load(p, map_location="cpu", weights_only=False))
        d_i += 1
    return docs


def prepare_nvfp4_writer():
    pd_caps = paged_decode.Caps(
        device=DEV, num_q_heads=16, num_kv_heads=2, head_dim_qk=256, head_dim_vo=256,
        page_size=PAGE_SIZE, max_batch=1, max_q_per_req=1, kv_dtype="nvfp4_4o6kv",
        window_left=-1, causal=True, has_sinks=False,
    )
    pd_decl = paged_decode.plan(pd_caps)
    with torch.cuda.device(DEV), PreparationSession(device=DEV, autotune=False) as sess:
        sess.prepare((pd_decl.request(name="s6_pd_fp4", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
    return pd_decl


def pack_doc_nvfp4(pd_decl, K_bf16, V_bf16):
    L = K_bf16.shape[1]
    n_pages = L // PAGE_SIZE
    k_fp4 = torch.empty((n_pages, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8)
    v_fp4 = torch.empty((n_pages, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8)
    ks_fp4 = torch.empty((n_pages, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8)
    vs_fp4 = torch.empty((n_pages, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8)
    slots = torch.arange(L, device=DEV, dtype=torch.int64)
    kb = K_bf16.permute(1, 0, 2).contiguous()
    vb = V_bf16.permute(1, 0, 2).contiguous()
    paged_decode.write_kv(
        pd_decl, key=kb, value=vb, k_cache=k_fp4, v_cache=v_fp4,
        slot_mapping=slots, k_scales=ks_fp4, v_scales=vs_fp4,
    )
    bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).contiguous()
    return k_fp4, v_fp4, ks_fp4, vs_fp4, bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--gov-dir", default=DEFAULT_GOV_DIR)
    ap.add_argument("--cal-cache", default=DEFAULT_CAL_CACHE)
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    t_all = time.perf_counter()
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    gauges_prod = load_gauges(args.gauge_path, DEV)
    cal_data = torch.load(args.cal_cache, map_location="cpu", weights_only=False) if os.path.exists(args.cal_cache) else None
    pd_decl = prepare_nvfp4_writer()

    lut_2p4, st_2p4 = ii.compute_nested_tables(4, DEV)
    lut_2p2, st_2p2 = ii.compute_nested_tables(2, DEV)

    results = {
        "model": "Qwen/Qwen4-35B-A3B",
        "sample_layers": SAMPLE_LAYERS,
        "cal_cache_used": args.cal_cache if cal_data is not None else None,
        "ablation_a_gauge_waterfall": {},
        "ablation_b_bachelier_stein": {},
        "ablation_c_calibration_and_chunk0": {},
    }

    # Build (A0..A4) gauges per layer using the EXACT same 64K MultiHopRAG calibration split!
    gauges_A = {}
    for li in SAMPLE_LAYERS:
        g_prod = gauges_prod[li]
        if cal_data is not None and li in cal_data["mhr_64k"]:
            q_cal = cal_data["mhr_64k"][li]["Q"].to(DEV)
            k_cal = cal_data["mhr_64k"][li]["K"].to(DEV)
            g_a3 = fit_diagonal_cs_gauge(q_cal, k_cal, seed=2026)
            g_a4 = ii.fit_centered_bures_gauge(q_cal, k_cal, reg_frac=1e-4, seed=2026)
            mu_k = g_a4.mu_k_nope
        else:
            # Fallback if cal_cache missing: derive A3 diagonal from g_prod's diagonal
            mu_k = g_prod.mu_k_nope
            g_a4 = g_prod
            gk_d = torch.diagonal(g_prod.GK_nope).clamp(min=1e-4)
            g_a3 = ii.IsoIndexGauge(
                mu_k_nope=mu_k, gq_rope=g_prod.gq_rope, gk_rope=g_prod.gk_rope,
                GQ_nope=torch.diag(1.0 / gk_d).float().contiguous(),
                GK_nope=torch.diag(gk_d).float().contiguous(),
                rad128=g_prod.rad128,
            )
        gauges_A[li] = {
            "A0_identity": (make_identity_gauge(DEV, None), False),
            "A1_hadamard_only": (make_identity_gauge(DEV, None), True),
            "A2_plus_centering": (make_identity_gauge(DEV, mu_k), True),
            "A3_plus_diag_cs": (g_a3, True),
            "A4_full_bures": (g_a4, True),
        }

    # =========================================================================
    # ABLATION A: Dual-Gauge & Isotropization Waterfall (64K & 256K, 2+4b & 2+2b, z=1.0)
    # =========================================================================
    print("=== Ablation A: Dual-Gauge & Isotropization Waterfall (64K eval & 256K GovReport) ===", flush=True)
    eval_sets = [
        ("64K", args.data_dir, 65536),
        ("256K_gov", args.gov_dir, 262144),
    ]
    for tag, ddir, L in eval_sets:
        results["ablation_a_gauge_waterfall"][tag] = {}
        for lsb_bits, codec_name, lut, st, lsb_b_per_tok in [
            (4, "2p4b", lut_2p4, st_2p4, 16.0),
            (2, "2p2b", lut_2p2, st_2p2, 8.0),
        ]:
            results["ablation_a_gauge_waterfall"][tag][codec_name] = {}
            acc = {
                rn: {k: [] for k in [
                    "rmse_p1", "e2_ratio", "tr_nope", "tr_full", "surv_pct",
                    "recall_512", "eff_b_tok", "rl2_bf16", "rl2_nvfp4",
                ]}
                for rn in ["A0_identity", "A1_hadamard_only", "A2_plus_centering", "A3_plus_diag_cs", "A4_full_bures"]
            }
            for li in SAMPLE_LAYERS:
                docs = load_captured_docs(ddir, L, li)
                for doc in docs:
                    K_b = doc["K"].to(DEV)
                    V_b = doc["V"].to(DEV)
                    ck = doc["compressed_k"].to(DEV).float()
                    iq = doc["iq_post"].to(DEV).float()
                    q_main = doc["q_main"].to(DEV)
                    q_pos = doc["q_pos"].to(DEV)
                    out_ref = doc["out_qsa"].to(DEV)
                    k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq = pack_doc_nvfp4(pd_decl, K_b, V_b)

                    # Exact FP32 QSA scores [Q, G]
                    exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq, ck)).sum(dim=1) * INV_SQRT128

                    for rn, (g_obj, use_h) in gauges_A[li].items():
                        tr_n, tr_f = compute_trace_distortion(iq, ck, g_obj)
                        qt, kt, bi = transform_qk(iq, ck, g_obj, use_hadamard=use_h)
                        k2b, kfull, s2, e2_r = nested_quantize_sim(kt, lsb_bits, lut, st)
                        ev = eval_bachelier_variants_gpu(
                            qt, kt, k2b, kfull, s2, bi, q_pos, exact_sc, [1.0], "B3_full_bs"
                        )
                        z1 = ev["per_z"]["1.0"]
                        rl2_b, rl2_f = compute_stage2_rl2(
                            q_main, K_b, V_b, out_ref, q_pos, z1["_sel_groups"],
                            k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq,
                        )
                        eff_b = 8.50 + (z1["surv_pct"] / 100.0) * lsb_b_per_tok
                        a = acc[rn]
                        a["rmse_p1"].append(ev["rmse_p1"])
                        a["e2_ratio"].append(e2_r)
                        a["tr_nope"].append(tr_n)
                        a["tr_full"].append(tr_f)
                        a["surv_pct"].append(z1["surv_pct"])
                        a["recall_512"].append(z1["recall_at_512_pct"])
                        a["eff_b_tok"].append(eff_b)
                        a["rl2_bf16"].append(rl2_b)
                        a["rl2_nvfp4"].append(rl2_f)
                    del K_b, V_b, ck, iq, q_main, q_pos, out_ref, k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq, exact_sc
                torch.cuda.empty_cache()

            for rn, a in acc.items():
                row = {k: round(sum(v) / len(v), 6) for k, v in a.items()}
                results["ablation_a_gauge_waterfall"][tag][codec_name][rn] = row
                print(
                    f"  [AblA {tag} {codec_name}] {rn:18s}: RMSE={row['rmse_p1']:.4f} "
                    f"e2_rat={row['e2_ratio']:.4f} trN={row['tr_nope']:.1f} surv={row['surv_pct']:.2f}% "
                    f"Rec@512={row['recall_512']:.2f}% effB={row['eff_b_tok']:.2f} "
                    f"RL2_bf16={row['rl2_bf16']:.4f} RL2_fp4={row['rl2_nvfp4']:.4f}",
                    flush=True,
                )

    # =========================================================================
    # ABLATION B: Bachelier-Stein Posterior & Kink-Variance Waterfall (fixed A4, 2+4b)
    # =========================================================================
    print("\n=== Ablation B: Bachelier-Stein Posterior & Kink-Variance Waterfall (64K & 256K Gov, 2+4b) ===", flush=True)
    z_sweep = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    variants_B = ["B0_naive_relu", "B1_indep_var", "B2_gram_nokink", "B3_full_bs"]
    for tag, ddir, L in eval_sets:
        results["ablation_b_bachelier_stein"][tag] = {}
        acc_b = {
            vn: {
                "rmse_p1": [], "mean_bias": [], "z_std_all": [], "z_std_kink": [], "kink_frac": [],
                "per_z": {str(z): {"surv_pct": [], "recall_512": [], "sharp10_recall_512": [], "cert_pct": [], "cert_prec": []} for z in z_sweep},
            }
            for vn in variants_B
        }
        for li in SAMPLE_LAYERS:
            g_obj = gauges_A[li]["A4_full_bures"][0]
            docs = load_captured_docs(ddir, L, li)
            for doc in docs:
                ck = doc["compressed_k"].to(DEV).float()
                iq = doc["iq_post"].to(DEV).float()
                q_pos = doc["q_pos"].to(DEV)
                exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq, ck)).sum(dim=1) * INV_SQRT128
                qt, kt, bi = transform_qk(iq, ck, g_obj, use_hadamard=True)
                k2b, kfull, s2, _ = nested_quantize_sim(kt, 4, lut_2p4, st_2p4)
                for vn in variants_B:
                    ev = eval_bachelier_variants_gpu(qt, kt, k2b, kfull, s2, bi, q_pos, exact_sc, z_sweep, vn)
                    ab = acc_b[vn]
                    ab["rmse_p1"].append(ev["rmse_p1"])
                    ab["mean_bias"].append(ev["mean_bias"])
                    ab["z_std_all"].append(ev["z_std_all"])
                    ab["z_std_kink"].append(ev["z_std_kink"])
                    ab["kink_frac"].append(ev["kink_frac"])
                    for zs in [str(z) for z in z_sweep]:
                        pz = ev["per_z"][zs]
                        ab["per_z"][zs]["surv_pct"].append(pz["surv_pct"])
                        ab["per_z"][zs]["recall_512"].append(pz["recall_at_512_pct"])
                        ab["per_z"][zs]["sharp10_recall_512"].append(pz["sharp10_recall_at_512_pct"])
                        ab["per_z"][zs]["cert_pct"].append(pz["cert_pct_of_budget"])
                        if pz["cert_precision_pct"] is not None:
                            ab["per_z"][zs]["cert_prec"].append(pz["cert_precision_pct"])
                del ck, iq, q_pos, exact_sc, qt, kt, bi, k2b, kfull, s2
            torch.cuda.empty_cache()

        for vn in variants_B:
            ab = acc_b[vn]
            out_v = {
                "rmse_p1": round(sum(ab["rmse_p1"]) / len(ab["rmse_p1"]), 6),
                "mean_bias": round(sum(ab["mean_bias"]) / len(ab["mean_bias"]), 6),
                "z_std_all": round(sum(ab["z_std_all"]) / len(ab["z_std_all"]), 6),
                "z_std_kink": round(sum(ab["z_std_kink"]) / len(ab["z_std_kink"]), 6),
                "kink_frac": round(sum(ab["kink_frac"]) / len(ab["kink_frac"]), 6),
                "per_z": {},
            }
            for zs in [str(z) for z in z_sweep]:
                d_z = ab["per_z"][zs]
                out_v["per_z"][zs] = {
                    "surv_pct": round(sum(d_z["surv_pct"]) / len(d_z["surv_pct"]), 4),
                    "recall_512": round(sum(d_z["recall_512"]) / len(d_z["recall_512"]), 4),
                    "sharp10_recall_512": round(sum(d_z["sharp10_recall_512"]) / len(d_z["sharp10_recall_512"]), 4),
                    "cert_pct_of_budget": round(sum(d_z["cert_pct"]) / len(d_z["cert_pct"]), 4),
                    "cert_precision_pct": round(sum(d_z["cert_prec"]) / len(d_z["cert_prec"]), 4) if d_z["cert_prec"] else None,
                }
            results["ablation_b_bachelier_stein"][tag][vn] = out_v
            z1 = out_v["per_z"]["1.0"]
            print(
                f"  [AblB {tag}] {vn:16s}: bias={out_v['mean_bias']:+.5f} zStd={out_v['z_std_all']:.4f} "
                f"zStd_kink={out_v['z_std_kink']:.4f} | z=1.0: surv={z1['surv_pct']:.2f}% "
                f"Rec@512={z1['recall_512']:.2f}% Sharp10={z1['sharp10_recall_512']:.2f}%",
                flush=True,
            )

    # =========================================================================
    # ABLATION C: Calibration Size (4K/16K/64K MultiHopRAG) & Zero-Cal Online Causal Chunk-0 (256K Gov)
    # =========================================================================
    print("\n=== Ablation C: Calibration Size & Zero-Calibration Causal Chunk-0 Gauge (256K GovReport) ===", flush=True)
    # Benchmark exact GPU wall-clock latency of fit_centered_bures_gauge across 10 QSA layers (4K chunk = 1024 K groups, 256 Q rows)
    q_bench = torch.randn((256, 4, 128), device=DEV, dtype=torch.bfloat16)
    k_bench_4k = torch.randn((1024, 128), device=DEV, dtype=torch.bfloat16)
    k_bench_8k = torch.randn((2048, 128), device=DEV, dtype=torch.bfloat16)
    for _ in range(5):
        _ = ii.fit_centered_bures_gauge(q_bench, k_bench_4k)
    torch.cuda.synchronize(DEV)
    t_4k_list, t_8k_list = [], []
    for _ in range(20):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _l in range(10):
            _ = ii.fit_centered_bures_gauge(q_bench, k_bench_4k)
        ev1.record()
        ev1.synchronize()
        t_4k_list.append(ev0.elapsed_time(ev1))

        ev0.record()
        for _l in range(10):
            _ = ii.fit_centered_bures_gauge(torch.cat([q_bench, q_bench], dim=0), k_bench_8k)
        ev1.record()
        ev1.synchronize()
        t_8k_list.append(ev0.elapsed_time(ev1))
    t_4k_list.sort()
    t_8k_list.sort()
    fit_ms_10l_4k = t_4k_list[len(t_4k_list) // 2]
    fit_ms_10l_8k = t_8k_list[len(t_8k_list) // 2]
    print(f"  fit_centered_bures_gauge 10-layer GPU wall-clock: 4K Chunk-0 = {fit_ms_10l_4k:.3f} ms, 8K Chunk-0+1 = {fit_ms_10l_8k:.3f} ms", flush=True)

    cal_modes = ["offline_mhr_4k", "offline_mhr_16k", "offline_mhr_64k", "online_gov_chunk0_4k", "online_gov_chunk0_8k", "online_gov_chunk0_4k_k_only"]
    acc_c = {
        cm: {k: [] for k in ["rmse_p1", "surv_pct", "recall_512", "rl2_bf16", "rl2_nvfp4"]}
        for cm in cal_modes
    }

    for li in SAMPLE_LAYERS:
        docs = load_captured_docs(args.gov_dir, 262144, li)
        # Fit offline MultiHopRAG gauges at 4K, 16K, 64K
        g_mhr = {}
        if cal_data is not None and li in cal_data["mhr_64k"]:
            qm = cal_data["mhr_64k"][li]["Q"].to(DEV)   # [4096, 4, 128] (256 per 4K chunk)
            km = cal_data["mhr_64k"][li]["K"].to(DEV)   # [16384, 128] (1024 per 4K chunk)
            g_mhr["offline_mhr_4k"] = ii.fit_centered_bures_gauge(qm[:256], km[:1024], reg_frac=1e-4)
            g_mhr["offline_mhr_16k"] = ii.fit_centered_bures_gauge(qm[:1024], km[:4096], reg_frac=1e-4)
            g_mhr["offline_mhr_64k"] = ii.fit_centered_bures_gauge(qm, km, reg_frac=1e-4)
        else:
            g_mhr["offline_mhr_64k"] = gauges_prod[li]

        for d_i, doc in enumerate(docs):
            K_b = doc["K"].to(DEV)
            V_b = doc["V"].to(DEV)
            ck = doc["compressed_k"].to(DEV).float()
            iq = doc["iq_post"].to(DEV).float()
            q_main = doc["q_main"].to(DEV)
            q_pos = doc["q_pos"].to(DEV)
            out_ref = doc["out_qsa"].to(DEV)
            k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq = pack_doc_nvfp4(pd_decl, K_b, V_b)
            exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq, ck)).sum(dim=1) * INV_SQRT128

            mode_gauges = dict(g_mhr)
            # Online strictly causal Chunk-0 (4K) & Chunk-0+1 (8K) on THIS exact GovReport doc!
            if cal_data is not None and f"gov_d{d_i}" in cal_data and li in cal_data[f"gov_d{d_i}"]:
                qg = cal_data[f"gov_d{d_i}"][li]["Q"].to(DEV)  # [512, 4, 128] (256 per 4K chunk)
                kg = cal_data[f"gov_d{d_i}"][li]["K"].to(DEV)  # [2048, 128]
                cos_ck = torch.nn.functional.cosine_similarity(
                    kg[:1024].float().reshape(1, -1), ck[:1024].float().reshape(1, -1)
                ).item()
                assert cos_ck > 0.999, f"GovReport d{d_i} L{li} Chunk-0 offset mismatch: cos={cos_ck:.6f}"
                mode_gauges["online_gov_chunk0_4k"] = ii.fit_centered_bures_gauge(qg[:256], kg[:1024], reg_frac=1e-4)
                mode_gauges["online_gov_chunk0_8k"] = ii.fit_centered_bures_gauge(qg[:512], kg[:2048], reg_frac=1e-4)
            # Also strictly key-only causal Chunk-0 (Sigma_Q = I -> K whitening from chunk-0 keys alone!)
            q_eye = torch.eye(128, device=DEV, dtype=torch.float32)
            mode_gauges["online_gov_chunk0_4k_k_only"] = ii.fit_centered_bures_gauge(q_eye, ck[:1024], reg_frac=1e-4)

            for cm, g_obj in mode_gauges.items():
                qt, kt, bi = transform_qk(iq, ck, g_obj, use_hadamard=True)
                k2b, kfull, s2, _ = nested_quantize_sim(kt, 4, lut_2p4, st_2p4)
                ev = eval_bachelier_variants_gpu(qt, kt, k2b, kfull, s2, bi, q_pos, exact_sc, [1.0], "B3_full_bs")
                z1 = ev["per_z"]["1.0"]
                rl2_b, rl2_f = compute_stage2_rl2(
                    q_main, K_b, V_b, out_ref, q_pos, z1["_sel_groups"],
                    k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq,
                )
                ac = acc_c[cm]
                ac["rmse_p1"].append(ev["rmse_p1"])
                ac["surv_pct"].append(z1["surv_pct"])
                ac["recall_512"].append(z1["recall_at_512_pct"])
                ac["rl2_bf16"].append(rl2_b)
                ac["rl2_nvfp4"].append(rl2_f)
            del K_b, V_b, ck, iq, q_main, q_pos, out_ref, k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq, exact_sc
        torch.cuda.empty_cache()

    results["ablation_c_calibration_and_chunk0"] = {
        "fit_10l_gpu_ms_chunk0_4k": round(fit_ms_10l_4k, 4),
        "fit_10l_gpu_ms_chunk0_8k": round(fit_ms_10l_8k, 4),
        "pct_of_256k_ttft_4k": round(100.0 * fit_ms_10l_4k / 24196.5, 5),
        "modes": {},
    }
    for cm in cal_modes:
        ac = acc_c[cm]
        if not ac["rmse_p1"]:
            continue
        row = {k: round(sum(v) / len(v), 6) for k, v in ac.items()}
        results["ablation_c_calibration_and_chunk0"]["modes"][cm] = row
        print(
            f"  [AblC 256K Gov] {cm:28s}: RMSE={row['rmse_p1']:.4f} surv={row['surv_pct']:.2f}% "
            f"Rec@512={row['recall_512']:.2f}% RL2_bf16={row['rl2_bf16']:.4f} RL2_fp4={row['rl2_nvfp4']:.4f}",
            flush=True,
        )

    results["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSTAGE 6 ABLATIONS COMPLETE in {results['elapsed_s']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
