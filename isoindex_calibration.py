"""
Pure-PyTorch Offline Calibration, Streaming Moments, NoPE Blending, & Safetensors I/O for IsoIndex.

Zero CuTeDSL / b12x / SM120 dependency — runs cleanly on CPU or any CUDA GPU while keeping
all shipped SM120 kernel files (`isoindex_cutedsl.py`, `isoindex_dsa_cutedsl.py`) untouched.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch


def make_rademacher_128(device: torch.device, seed: int = 2026) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (128,), generator=g, dtype=torch.int8) * 2 - 1).float().to(device).contiguous()


def _resolve_gauge_class():
    """Return `isoindex_cutedsl.IsoIndexGauge` if CuTeDSL/b12x is importable, else a compatible fallback."""
    try:
        import isoindex_cutedsl as ii
        return ii.IsoIndexGauge
    except Exception:
        return StandaloneIsoIndexGauge


@dataclass(frozen=True)
class StandaloneIsoIndexGauge:
    """Pure-PyTorch fallback with identical fields to `isoindex_cutedsl.IsoIndexGauge` (used on non-SM120 hosts)."""
    mu_k_nope: torch.Tensor   # [64] f32
    gq_rope: torch.Tensor     # [64] f32
    gk_rope: torch.Tensor     # [64] f32
    GQ_nope: torch.Tensor     # [64, 64] f32 (strictly symmetric SPD)
    GK_nope: torch.Tensor     # [64, 64] f32 (strictly symmetric SPD)
    rad128: torch.Tensor      # [128] f32

    def to(self, device: torch.device) -> "StandaloneIsoIndexGauge":
        return StandaloneIsoIndexGauge(
            mu_k_nope=self.mu_k_nope.to(device).contiguous(),
            gq_rope=self.gq_rope.to(device).contiguous(),
            gk_rope=self.gk_rope.to(device).contiguous(),
            GQ_nope=self.GQ_nope.to(device).contiguous(),
            GK_nope=self.GK_nope.to(device).contiguous(),
            rad128=self.rad128.to(device).contiguous(),
        )


@dataclass(frozen=True)
class IsoIndexMoments:
    """
    Per-layer exact float64 sufficient statistics for streaming multi-document / multi-domain
    IsoIndex gauge calibration and offline NoPE-only mixture blending (NO online Chunk-0).
      - n_k:        compressed key count (effective weight sum)
      - mu_k_nope:  [64] f64 mean of NoPE keys
      - cov_k_nope: [64, 64] f64 centered NoPE key covariance E[(k - mu)(k - mu)^T]
      - k_pair:     [32] f64 RoPE pair mean energy 0.5 * (E[k[:32]^2] + E[k[32:64]^2])
      - n_q:        query vector count (or effective weight sum when q_weights is used)
      - cov_q_nope: [64, 64] f64 NoPE query second moment E[q q^T]
      - q_pair:     [32] f64 RoPE pair mean energy 0.5 * (E[q[:32]^2] + E[q[32:64]^2])
    """
    n_k: float
    mu_k_nope: torch.Tensor   # [64] f64
    cov_k_nope: torch.Tensor  # [64, 64] f64
    k_pair: torch.Tensor      # [32] f64
    n_q: float
    cov_q_nope: torch.Tensor  # [64, 64] f64
    q_pair: torch.Tensor      # [32] f64

    def to(self, device: torch.device) -> "IsoIndexMoments":
        return IsoIndexMoments(
            n_k=float(self.n_k),
            mu_k_nope=self.mu_k_nope.to(device=device, dtype=torch.float64).contiguous(),
            cov_k_nope=self.cov_k_nope.to(device=device, dtype=torch.float64).contiguous(),
            k_pair=self.k_pair.to(device=device, dtype=torch.float64).contiguous(),
            n_q=float(self.n_q),
            cov_q_nope=self.cov_q_nope.to(device=device, dtype=torch.float64).contiguous(),
            q_pair=self.q_pair.to(device=device, dtype=torch.float64).contiguous(),
        )


@torch.no_grad()
def compute_gauge_moments(
    Q_fit: torch.Tensor,
    K_fit: torch.Tensor,
    q_weights: torch.Tensor | None = None,
) -> IsoIndexMoments:
    """
    Compute exact float64 sufficient statistics from raw (Q_fit, K_fit) for one document or batch.
    Optional `q_weights` (shape broadcastable to Q_fit.shape[:-1], e.g. |w_h| for weighted DSA)
    scales query rows before accumulating second moments so high-|w_h| heads dominate Sig_Q.
    """
    qf = Q_fit.reshape(-1, 128).double()
    kf = K_fit.reshape(-1, 128).double()
    n_k = float(kf.shape[0])
    if n_k <= 0.0:
        raise ValueError("K_fit must contain at least one vector")

    mu_k_nope = kf[:, 64:].mean(dim=0)
    kn = kf[:, 64:] - mu_k_nope.unsqueeze(0)
    cov_k_nope = (kn.T @ kn) / n_k
    cov_k_nope = 0.5 * (cov_k_nope + cov_k_nope.T)
    k_r2 = kf[:, :64].pow(2).mean(dim=0)
    k_pair = 0.5 * (k_r2[:32] + k_r2[32:])

    if q_weights is not None:
        w = q_weights.reshape(-1).to(device=qf.device, dtype=torch.float64).abs()
        if w.shape[0] != qf.shape[0]:
            raise ValueError(f"q_weights length {w.shape[0]} != Q_fit rows {qf.shape[0]}")
        w2 = w * w
        n_q = float(w2.sum().item())
        if n_q <= 0.0:
            raise ValueError("q_weights must have positive squared norm")
        qw = qf * w.unsqueeze(-1)
        qn = qw[:, 64:]
        cov_q_nope = (qn.T @ qn) / n_q
        q_r2 = (qw[:, :64].pow(2).sum(dim=0)) / n_q
    else:
        n_q = float(qf.shape[0])
        if n_q <= 0.0:
            raise ValueError("Q_fit must contain at least one vector")
        qn = qf[:, 64:]
        cov_q_nope = (qn.T @ qn) / n_q
        q_r2 = qf[:, :64].pow(2).mean(dim=0)
    cov_q_nope = 0.5 * (cov_q_nope + cov_q_nope.T)
    q_pair = 0.5 * (q_r2[:32] + q_r2[32:])

    return IsoIndexMoments(
        n_k=n_k,
        mu_k_nope=mu_k_nope.contiguous(),
        cov_k_nope=cov_k_nope.contiguous(),
        k_pair=k_pair.contiguous(),
        n_q=n_q,
        cov_q_nope=cov_q_nope.contiguous(),
        q_pair=q_pair.contiguous(),
    )


@torch.no_grad()
def merge_gauge_moments(
    moments_list: list[IsoIndexMoments],
    weights: list[float] | None = None,
) -> IsoIndexMoments:
    """
    Merge multiple IsoIndexMoments via the exact parallel-axis mixture covariance identity:
      mu  = sum_m w_m * mu_m
      S_K = sum_m w_m * (S_{K,m} + (mu_m - mu)(mu_m - mu)^T)
      S_Q = sum_m w_m * S_{Q,m}
    When `weights` is None, merges by exact sample counts (bit-equivalent to concatenating raw Q/K).
    """
    if not moments_list:
        raise ValueError("moments_list must be non-empty")
    if len(moments_list) == 1:
        return moments_list[0]

    dev = moments_list[0].mu_k_nope.device
    ms = [m.to(dev) for m in moments_list]
    tot_k = sum(m.n_k for m in ms)
    tot_q = sum(m.n_q for m in ms)

    if weights is None:
        wk = [m.n_k / tot_k for m in ms]
        wq = [m.n_q / tot_q for m in ms]
    else:
        if len(weights) != len(ms):
            raise ValueError(f"weights length {len(weights)} != moments_list length {len(ms)}")
        if any(w < 0.0 for w in weights):
            raise ValueError("weights must be non-negative")
        sw = float(sum(weights))
        if sw <= 0.0:
            raise ValueError("sum(weights) must be > 0")
        wk = [float(w) / sw for w in weights]
        wq = wk

    mu_k = torch.zeros(64, device=dev, dtype=torch.float64)
    k_pair = torch.zeros(32, device=dev, dtype=torch.float64)
    for w, m in zip(wk, ms):
        if w > 0.0:
            mu_k = mu_k + w * m.mu_k_nope
            k_pair = k_pair + w * m.k_pair

    cov_k = torch.zeros((64, 64), device=dev, dtype=torch.float64)
    for w, m in zip(wk, ms):
        if w > 0.0:
            d = m.mu_k_nope - mu_k
            cov_k = cov_k + w * (m.cov_k_nope + torch.outer(d, d))
    cov_k = 0.5 * (cov_k + cov_k.T)

    cov_q = torch.zeros((64, 64), device=dev, dtype=torch.float64)
    q_pair = torch.zeros(32, device=dev, dtype=torch.float64)
    for w, m in zip(wq, ms):
        if w > 0.0:
            cov_q = cov_q + w * m.cov_q_nope
            q_pair = q_pair + w * m.q_pair
    cov_q = 0.5 * (cov_q + cov_q.T)

    return IsoIndexMoments(
        n_k=tot_k,
        mu_k_nope=mu_k.contiguous(),
        cov_k_nope=cov_k.contiguous(),
        k_pair=k_pair.contiguous(),
        n_q=tot_q,
        cov_q_nope=cov_q.contiguous(),
        q_pair=q_pair.contiguous(),
    )


@torch.no_grad()
def blend_nope_moments(
    base_moments: IsoIndexMoments,
    target_moments: IsoIndexMoments,
    w_nope: float = 0.5,
    w_rope: float = 0.0,
) -> IsoIndexMoments:
    """
    Offline NoPE-focused mixture blending between `base_moments` and `target_moments`.
    Defaults to `w_rope=0.0` (freezing RoPE pair energies from the high-sample `base_moments`
    while blending NoPE mean/covariances via the exact parallel-axis mixture identity), avoiding
    RoPE variance drift while also lowering RoPE quantization error through the shared H128 scale s2.
    """
    if not (0.0 <= w_nope <= 1.0) or not (0.0 <= w_rope <= 1.0):
        raise ValueError(f"Blend weights must lie in [0, 1], got w_nope={w_nope}, w_rope={w_rope}")
    dev = base_moments.mu_k_nope.device
    b = base_moments.to(dev)
    t = target_moments.to(dev)

    nope_m = merge_gauge_moments([b, t], weights=[1.0 - w_nope, w_nope])
    if w_rope == 0.0:
        k_pair, q_pair = b.k_pair, b.q_pair
    elif w_rope == 1.0:
        k_pair, q_pair = t.k_pair, t.q_pair
    else:
        rope_m = merge_gauge_moments([b, t], weights=[1.0 - w_rope, w_rope])
        k_pair, q_pair = rope_m.k_pair, rope_m.q_pair

    return IsoIndexMoments(
        n_k=b.n_k + t.n_k,
        mu_k_nope=nope_m.mu_k_nope,
        cov_k_nope=nope_m.cov_k_nope,
        k_pair=k_pair.contiguous(),
        n_q=b.n_q + t.n_q,
        cov_q_nope=nope_m.cov_q_nope,
        q_pair=q_pair.contiguous(),
    )


@torch.no_grad()
def blend_domain_moments(
    domain_moments: dict[str, IsoIndexMoments],
    nope_weights: dict[str, float] | None = None,
    rope_weights: dict[str, float] | None = None,
) -> IsoIndexMoments:
    """
    Combine per-domain IsoIndexMoments offline with decoupled NoPE and RoPE mixture weights:
      - NoPE (mu_k_nope, cov_k_nope, cov_q_nope): exact parallel-axis mixture using `nope_weights`.
      - RoPE (k_pair, q_pair): defaults to sample-weighted global pool across ALL calibration
        samples (`rope_weights=None`) for minimum RoPE estimation variance, or uses `rope_weights`
        when explicitly provided.
    """
    if not domain_moments:
        raise ValueError("domain_moments must be non-empty")
    doms = sorted(domain_moments.keys())
    ms = [domain_moments[d] for d in doms]

    if nope_weights is None:
        wn = None
    else:
        wn = [float(nope_weights.get(d, 0.0)) for d in doms]
        if sum(wn) <= 0.0:
            raise ValueError(f"nope_weights {nope_weights} has zero mass on available domains {doms}")
    nope_m = merge_gauge_moments(ms, weights=wn)

    if rope_weights is None:
        rope_m = merge_gauge_moments(ms, weights=None)
    else:
        wr = [float(rope_weights.get(d, 0.0)) for d in doms]
        if sum(wr) <= 0.0:
            raise ValueError(f"rope_weights {rope_weights} has zero mass on available domains {doms}")
        rope_m = merge_gauge_moments(ms, weights=wr)

    return IsoIndexMoments(
        n_k=nope_m.n_k,
        mu_k_nope=nope_m.mu_k_nope,
        cov_k_nope=nope_m.cov_k_nope,
        k_pair=rope_m.k_pair,
        n_q=nope_m.n_q,
        cov_q_nope=nope_m.cov_q_nope,
        q_pair=rope_m.q_pair,
    )


@torch.no_grad()
def fit_centered_bures_gauge_from_moments(
    moments: IsoIndexMoments,
    reg_frac: float = 1e-4,
    seed: int = 2026,
    device: torch.device | None = None,
    gauge_cls=None,
):
    """
    Fit Mean-Centered Block Bures-Wasserstein Dual Gauge directly from IsoIndexMoments.
    Bit-equivalent to `isoindex_cutedsl.fit_centered_bures_gauge(Q_fit, K_fit)`.
    """
    dev = device if device is not None else moments.mu_k_nope.device
    m = moments.to(dev)
    cls = gauge_cls if gauge_cls is not None else _resolve_gauge_class()

    q_pair = m.q_pair + 1e-8
    k_pair = m.k_pair + 1e-8
    gk_rope = (q_pair / k_pair).pow(0.25)
    gk_rope = torch.cat([gk_rope, gk_rope], dim=0)
    gq_rope = 1.0 / gk_rope

    eye = torch.eye(64, device=dev, dtype=torch.float64)
    Sig_Q = m.cov_q_nope + (reg_frac * torch.trace(m.cov_q_nope) / 64.0) * eye
    Sig_K = m.cov_k_nope + (reg_frac * torch.trace(m.cov_k_nope) / 64.0) * eye
    Sig_Q = 0.5 * (Sig_Q + Sig_Q.T)
    Sig_K = 0.5 * (Sig_K + Sig_K.T)

    ek, Uk = torch.linalg.eigh(Sig_K)
    ek = ek.clamp(min=1e-12)
    Sk_half = Uk @ torch.diag(ek.sqrt()) @ Uk.T
    Sk_invh = Uk @ torch.diag(ek.rsqrt()) @ Uk.T
    mid = Sk_half @ Sig_Q @ Sk_half
    mid = 0.5 * (mid + mid.T)
    em, Um = torch.linalg.eigh(mid)
    em = em.clamp(min=1e-12)
    mid_half = Um @ torch.diag(em.sqrt()) @ Um.T
    M_bw = Sk_invh @ mid_half @ Sk_invh
    M_bw = 0.5 * (M_bw + M_bw.T)

    eb, Ub = torch.linalg.eigh(M_bw)
    eb = eb.clamp(min=1e-12)
    GK_nope = Ub @ torch.diag(eb.sqrt()) @ Ub.T
    GQ_nope = Ub @ torch.diag(eb.rsqrt()) @ Ub.T
    GK_nope = (0.5 * (GK_nope + GK_nope.T)).float().contiguous()
    GQ_nope = (0.5 * (GQ_nope + GQ_nope.T)).float().contiguous()

    return cls(
        mu_k_nope=m.mu_k_nope.float().contiguous(),
        gq_rope=gq_rope.float().contiguous(),
        gk_rope=gk_rope.float().contiguous(),
        GQ_nope=GQ_nope,
        GK_nope=GK_nope,
        rad128=make_rademacher_128(dev, seed=seed),
    )
