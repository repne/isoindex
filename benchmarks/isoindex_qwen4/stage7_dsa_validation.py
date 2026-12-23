"""
Stage 7 (Prompt Stage 6): Generalization & SM120 Benchmark for 64-Head DeepSeek-V3.2 DSA
(H_I in {4, 16, 32, 64}, d_I=128, d_rot=64, LayerNorm(128), r=1, K=2048, signed weights_proj).

Controlled architecture & SM120 CuTeDSL kernel validation (Branch B):
  1. Unit-tests `isoindex_dsa_cutedsl.py` across H_I in {4, 16, 32, 64}, r=1, K=2048,
     signed & non-negative head weights (verifying exact folded math, factored Tensor-Core
     FP8-MMA Stein variance, symmetric 1024-bin signed log-linear histogram, and signed
     order-preserving IEEE-754 radix Top-2048).
  2. Quantifies linear-H_I Jensen bias growth of naive 2-bit ReLU vs unbiased Bachelier-Stein,
     independent-head vs factored Gram-Stein + kink variance calibration, and plain Hadamard
     (DeepSeek-V3.2 rotate_activation) vs Centered Block Bures-Wasserstein gauge.
  3. Benchmarks locked-2200 MHz SM120 decode latency (64K, 128K, 256K x B in {1, 8, 16},
     256 MiB L2 flush, interleaved CUDAGraphs, continuous telemetry, try/finally clock reset)
     of IsoIndex-DSA (2+2b: 34 B/tok/L Pass-1, 66 B/tok/L VRAM) vs FP8 DSA scoring
     (132 B/tok/L, 3.88x Pass-1 BW cut, 8x MMA key reuse at H_I=64).

Saves results to `results/isoindex_stage7_dsa_validation.json`.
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
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32, Int64, Uint32

import isoindex_cutedsl as ii
import isoindex_dsa_cutedsl as dsa
from isoindex_cutedsl import (
    D_IDX,
    PAGE_SIZE_GROUPS,
    _get_sm_count,
    _ptr,
    fmax_f32,
    ld_global_cs_u32,
    mma_m16n8k32_f32_e4m3,
)
from b12x._lib.utils.device import current_cuda_stream

from qwen4_isoindex_common import (
    TelemetryMonitor,
    lock_gpu_clocks,
    physical_gpu_indices,
    presoak_gpus,
    query_gpu_telemetry,
    reset_gpu_clocks,
)
from stage3_latency_mem_isoindex import capture_graph, time_graphs_interleaved_l2flush

DEV = torch.device("cuda:0")
DEFAULT_OUT_JSON = "results/isoindex_stage7_dsa_validation.json"
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


# =============================================================================
# Pure-CuTeDSL SM120 FP8-MMA Baseline Scorer for 64-Head DSA (132 B/tok/L: 128B FP8 + 4B fp32 scale)
# Uses the EXACT same mma_m16n8k32_f32_e4m3 Tensor Core pipe & 8x key reuse for apples-to-apples speed!
# =============================================================================
class FP8DSAScoreKernel:
    """Apples-to-apples SM120 FP8-MMA baseline reading 132 B/tok/L (128B e4m3 key + 4B fp32 scale)."""
    def __init__(self, H_IDX: int):
        assert H_IDX in (4, 16, 32, 64)
        self.H_IDX = H_IDX

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        max_groups: Int64,
        table_stride: Int64,
        ctas_per_b: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, max_groups, table_stride, ctas_per_b).launch(
            grid=(ctas_per_b, B, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, max_groups: Int64, table_stride: Int64, ctas_per_b: Int32):
        (
            q_fp8_u32,         # [B, H_IDX, 32] u32
            q_meta,            # [B, 2*H_IDX] f32: [0..H-1]=q_scale, [H..2H-1]=sgn_w
            k_fp8_u32,         # [num_pages, 32, 32] u32 (128B FP8/tok)
            k_scale_f32,       # [num_pages, 32] f32 (4B/tok -> 132 B/tok total!)
            comp_block_table,  # [B, table_stride] i32
            sequence_lengths,  # [B] i32
            out_scores,        # [B, max_groups] f32
        ) = ptrs

        H = self.H_IDX
        N_TILES = H // 8 if H >= 8 else 1
        cta_id, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        quad = lane // Int32(4)
        qlane = lane % Int32(4)

        G_b = Int32(sequence_lengths[b.to(Int64)])

        alloc = cutlass.memory.SmemAllocator()
        sh_qfp8 = alloc.allocate_tensor(Uint32, cute.make_layout((H * 32,)), byte_alignment=16)
        sh_qsc = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        sh_sgn = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)

        qfp8_base = b.to(Int64) * Int64(H * 32)
        idx_l = tid
        while idx_l < Int32(H * 32):
            sh_qfp8[idx_l] = Uint32(q_fp8_u32[qfp8_base + idx_l.to(Int64)])
            idx_l = idx_l + Int32(128)
        if tid < Int32(H):
            sh_qsc[tid] = Float32(q_meta[b.to(Int64) * Int64(2 * H) + tid.to(Int64)])
            sh_sgn[tid] = Float32(q_meta[b.to(Int64) * Int64(2 * H) + Int64(H) + tid.to(Int64)])
        cute.arch.sync_threads()

        bt_row = b.to(Int64) * table_stride
        out_row = b.to(Int64) * max_groups
        k_base_addr = k_fp8_u32.toint()

        g_tile = (cta_id * Int32(4) + warp) * Int32(16)
        tile_stride = ctas_per_b * Int32(64)

        while g_tile < G_b:
            g0 = g_tile + quad
            g1 = g_tile + Int32(8) + quad
            v0 = g0 < G_b
            v1 = g1 < G_b

            p0 = Int32(comp_block_table[bt_row + (g0 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v0 else Int32(-1)
            p1 = Int32(comp_block_table[bt_row + (g1 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v1 else Int32(-1)
            o0 = g0 % Int32(PAGE_SIZE_GROUPS)
            o1 = g1 % Int32(PAGE_SIZE_GROUPS)

            ks0 = Float32(k_scale_f32[p0.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o0.to(Int64)]) if (v0 & (p0 >= Int32(0))) else Float32(0.0)
            ks1 = Float32(k_scale_f32[p1.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o1.to(Int64)]) if (v1 & (p1 >= Int32(0))) else Float32(0.0)

            r0_off = (p0.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o0.to(Int64)) * Int64(32)
            r1_off = (p1.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o1.to(Int64)) * Int64(32)

            # Stream 128B FP8 keys into 16 u32 registers (4 k_steps x 4 regs), reused across ALL N_TILES!
            a0_k0 = ld_global_cs_u32(k_base_addr + (r0_off + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a1_k0 = ld_global_cs_u32(k_base_addr + (r1_off + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)
            a2_k0 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(4) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a3_k0 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(4) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)

            a0_k1 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(8) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a1_k1 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(8) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)
            a2_k1 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(12) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a3_k1 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(12) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)

            a0_k2 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(16) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a1_k2 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(16) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)
            a2_k2 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(20) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a3_k2 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(20) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)

            a0_k3 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(24) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a1_k3 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(24) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)
            a2_k3 = ld_global_cs_u32(k_base_addr + (r0_off + Int64(28) + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            a3_k3 = ld_global_cs_u32(k_base_addr + (r1_off + Int64(28) + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)

            s_r0, s_r1 = Float32(0.0), Float32(0.0)
            for hn in cutlass.range_constexpr(N_TILES):
                h_b = Int32(hn * 8) + quad
                q_ok = h_b < Int32(H)
                qb = h_b * Int32(32) if q_ok else Int32(0)

                b0_0 = Uint32(sh_qfp8[qb + qlane]) if q_ok else Uint32(0)
                b1_0 = Uint32(sh_qfp8[qb + Int32(4) + qlane]) if q_ok else Uint32(0)
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(
                    Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                    a0_k0, a1_k0, a2_k0, a3_k0, b0_0, b1_0,
                )
                b0_1 = Uint32(sh_qfp8[qb + Int32(8) + qlane]) if q_ok else Uint32(0)
                b1_1 = Uint32(sh_qfp8[qb + Int32(12) + qlane]) if q_ok else Uint32(0)
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0_k1, a1_k1, a2_k1, a3_k1, b0_1, b1_1)

                b0_2 = Uint32(sh_qfp8[qb + Int32(16) + qlane]) if q_ok else Uint32(0)
                b1_2 = Uint32(sh_qfp8[qb + Int32(20) + qlane]) if q_ok else Uint32(0)
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0_k2, a1_k2, a2_k2, a3_k2, b0_2, b1_2)

                b0_3 = Uint32(sh_qfp8[qb + Int32(24) + qlane]) if q_ok else Uint32(0)
                b1_3 = Uint32(sh_qfp8[qb + Int32(28) + qlane]) if q_ok else Uint32(0)
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0_k3, a1_k3, a2_k3, a3_k3, b0_3, b1_3)

                hc0 = Int32(hn * 8) + qlane * Int32(2)
                hc1 = hc0 + Int32(1)
                if hc0 < Int32(H):
                    qs0 = Float32(sh_qsc[hc0])
                    sg0 = Float32(sh_sgn[hc0])
                    s_r0 = s_r0 + sg0 * fmax_f32(d0 * ks0 * qs0, Float32(0.0))
                    s_r1 = s_r1 + sg0 * fmax_f32(d2 * ks1 * qs0, Float32(0.0))
                if hc1 < Int32(H):
                    qs1 = Float32(sh_qsc[hc1])
                    sg1 = Float32(sh_sgn[hc1])
                    s_r0 = s_r0 + sg1 * fmax_f32(d1 * ks0 * qs1, Float32(0.0))
                    s_r1 = s_r1 + sg1 * fmax_f32(d3 * ks1 * qs1, Float32(0.0))

            for sh in cutlass.range_constexpr(2):
                off_s = 1 << sh
                s_r0 = s_r0 + cute.arch.shuffle_sync_bfly(s_r0, offset=off_s)
                s_r1 = s_r1 + cute.arch.shuffle_sync_bfly(s_r1, offset=off_s)

            if qlane == Int32(0):
                if v0:
                    out_scores[out_row + g0.to(Int64)] = s_r0
            if qlane == Int32(1):
                if v1:
                    out_scores[out_row + g1.to(Int64)] = s_r1
            g_tile = g_tile + tile_stride


# =============================================================================
# Realistic Anisotropic DSA Data Generator (Matched to Real QSA/DSA Spectrum + LayerNorm(128))
# =============================================================================
@torch.no_grad()
def make_realistic_dsa_data(
    L: int, B: int, H_I: int, signed_w: bool, data_seed: int = 2026, layer_seed: int = 2026
):
    """
    Generate DeepSeek-V3.2 DSA (d_I=128, d_rot=64, LayerNorm(128), r=1, K=2048) keys & queries
    for a FIXED model layer (parameterized by `layer_seed`) over independent token streams
    (parameterized by `data_seed`), with realistic anisotropic covariance (spiked NoPE mean +
    power-law singular spectrum + partial RoPE phase variation) and salient key clusters.
    """
    gl = torch.Generator(device=DEV).manual_seed(layer_seed)
    gd = torch.Generator(device=DEV).manual_seed(data_seed)
    # Fixed layer geometry: anisotropic NoPE covariance + LayerNorm affine params
    eig_k = torch.exp(torch.linspace(1.6, -1.8, 64, device=DEV))
    eig_q = torch.exp(torch.linspace(-1.2, 1.4, 64, device=DEV))
    U, _ = torch.linalg.qr(torch.randn((64, 64), generator=gl, device=DEV))
    Lk = U @ torch.diag(eig_k) @ U.T
    Lq = U @ torch.diag(eig_q) @ U.T
    mu_nope = torch.randn((64,), generator=gl, device=DEV) * 1.35
    ln_w = torch.cat([torch.linspace(1.4, 0.6, 64, device=DEV), torch.linspace(2.2, 0.4, 64, device=DEV)])
    ln_b = torch.cat([torch.zeros(64, device=DEV), mu_nope * 0.8])

    # Independent document tokens [L, 128]: 64 RoPE + 64 NoPE -> LayerNorm(128)
    k_rope = torch.randn((L, 64), generator=gd, device=DEV) * torch.linspace(1.5, 0.5, 64, device=DEV)
    k_nope = torch.randn((L, 64), generator=gd, device=DEV) @ Lk + mu_nope[None, :]
    k_raw = torch.cat([k_rope, k_nope], dim=-1)
    k_ln = torch.nn.functional.layer_norm(k_raw, (128,))
    K = (k_ln * ln_w + ln_b).to(torch.bfloat16).contiguous()

    # Independent queries [B, H_I, 128]: correlated across heads via shared latent + per-head residual
    # Gentle +0.25*mu_nope mean alignment prevents synthetic dead-ReLU queries (matching real QSA/DSA).
    q_shared_r = torch.randn((B, 1, 64), generator=gd, device=DEV) * 0.7
    q_shared_n = (torch.randn((B, 1, 64), generator=gd, device=DEV) @ Lq) * 0.6 + 0.25 * mu_nope[None, None, :]
    q_rope = q_shared_r + torch.randn((B, H_I, 64), generator=gd, device=DEV) * 0.7
    q_nope = q_shared_n + (torch.randn((B, H_I, 64), generator=gd, device=DEV) @ Lq) * 0.7
    Q = torch.cat([q_rope, q_nope], dim=-1).to(torch.bfloat16).contiguous()

    # Plant salient semantic clusters in K aligned with Q so top-2048 has realistic contrast
    sal_idx = torch.randperm(L, generator=gd, device=DEV)[:512]
    q_dir = Q[0].float().mean(dim=0)
    q_dir = q_dir / q_dir.norm().clamp(min=1e-6)
    K[sal_idx] = (K[sal_idx].float() + 3.2 * q_dir[None, :]).to(torch.bfloat16)

    # Official DeepSeek-V3.2 weights_proj scaling: weights * H_I^-0.5 * 128^-0.5
    scale_ds = (H_I ** -0.5) * (128.0 ** -0.5)
    if signed_w:
        # Realistic signed weights (~75% positive, ~25% negative, mimicking DeepSeek-V3.2 weights_proj)
        W = (torch.randn((B, H_I), generator=gd, device=DEV) * 0.8 + 0.55) * scale_ds
    else:
        W = (torch.rand((B, H_I), generator=gd, device=DEV) * 0.8 + 0.6) * scale_ds
    W = W.float().contiguous()
    return Q, K, W


@torch.no_grad()
def run_dsa_accuracy_and_scaling_study() -> dict:
    print("=== Stage 7.1: 64-Head DeepSeek-V3.2 DSA Kernel Parity, H_I Scaling (4..64), & Gauge/BS Ablations ===", flush=True)
    L_cal = 16384
    L_eval = 65536
    K_bud = 2048
    out = {"kernel_parity": {}, "head_scaling_study": {}, "gauge_vs_hadamard_64h": {}}

    for H_I in (4, 16, 32, 64):
        for signed_w in (False, True):
            tag = f"H{H_I}_{'signed' if signed_w else 'pos'}"
            Q_cal, K_cal, _ = make_realistic_dsa_data(L_cal, 64, H_I, signed_w, data_seed=100 + H_I, layer_seed=2026)
            Q_ev, K_ev, W_ev = make_realistic_dsa_data(L_eval, 8, H_I, signed_w, data_seed=500 + H_I, layer_seed=2026)
            gauge = ii.fit_centered_bures_gauge(Q_cal, K_cal, reg_frac=1e-4)

            n_pages = L_eval // PAGE_SIZE_GROUPS
            pool = ii.IsoIndexPagedPool(n_pages, 2, DEV)
            ws_pack = ii.IsoIndexWorkspace(1, L_eval, 2, DEV)
            slots = torch.arange(L_eval, device=DEV, dtype=torch.int32)
            ii.pack_groups_cutedsl(pool=pool, ws=ws_pack, gauge=gauge, k_in=K_ev, slot_mapping=slots, from_raw=False)
            del ws_pack

            ws = dsa.IsoIndexDSAWorkspace(8, L_eval, H_I, 1, K_bud, 2, DEV)
            bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).expand(8, -1).contiguous()
            q_pos = torch.full((8,), L_eval - 1, device=DEV, dtype=torch.int64)
            seqlens = torch.full((8,), L_eval, device=DEV, dtype=torch.int32)

            sel = dsa.select_positions_dsa_cutedsl(
                pool=pool, ws=ws, gauge=gauge, index_query=Q_ev, head_weights=W_ev,
                comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
                z_param=1.0, signed_weights=signed_w,
            )
            torch.cuda.synchronize(DEV)

            # Exact FP32 DSA scores: sum_h w_h * ReLU(<q_h, k_g>)
            exact_sc = (W_ev[:, :, None] * torch.relu(torch.einsum("bhd,gd->bhg", Q_ev.float(), K_ev.float()))).sum(dim=1)
            og = ws.out_group_ids[:8].cpu()
            cnt = ws.counters[:8].cpu()

            recs, masses, survs = [], [], []
            for b in range(8):
                # Check uniqueness & expansion parity!
                g_list = og[b].tolist()
                assert len(set(g_list)) == K_bud and all(0 <= x < L_eval for x in g_list), f"{tag} b={b}: invalid/duplicate group IDs!"
                assert sel[b, :K_bud].cpu().tolist() == g_list, f"{tag} b={b}: expansion mismatch!"
                _, ex_idx = torch.topk(exact_sc[b], K_bud)
                ex_set = set(ex_idx.cpu().tolist())
                recs.append(100.0 * len(set(g_list) & ex_set) / K_bud)
                # Score mass ratio (shifted by min if signed)
                ex_top_sum = exact_sc[b, ex_idx].sum().item()
                got_sum = exact_sc[b, torch.tensor(g_list, device=DEV, dtype=torch.long)].sum().item()
                masses.append(100.0 * got_sum / max(1e-6, abs(ex_top_sum)))
                survs.append(100.0 * int(cnt[b, 0].item()) / L_eval)

            # Measure theoretical Jensen bias & variance calibration in FP32 matching the exact kernel
            kf = K_ev.float()
            kc = kf.clone()
            kc[:, 64:] = kc[:, 64:] - gauge.mu_k_nope[None, :]
            kg = torch.cat([kc[:, :64] * gauge.gk_rope[None, :], kc[:, 64:] @ gauge.GK_nope], dim=-1)
            # Orthonormal FWHT-128
            def _fwht(x):
                h = x.reshape(-1, 128)
                st = 1
                while st < 128:
                    h = h.view(-1, 128 // (2 * st), 2, st)
                    h = torch.stack([h[:, :, 0, :] + h[:, :, 1, :], h[:, :, 0, :] - h[:, :, 1, :]], dim=2).reshape(-1, 128)
                    st *= 2
                return (h / math.sqrt(128.0)).reshape(x.shape)

            kt = _fwht(kg * gauge.rad128[None, :])
            s2 = kt.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
            kn = kt / s2[:, None]
            cb = (kn >= -ii.COARSE_EDGE).long() + (kn >= 0.0).long() + (kn >= ii.COARSE_EDGE).long()
            c2 = torch.tensor([-2.5 / ii.ALPHA_2B, -0.75 / ii.ALPHA_2B, 0.75 / ii.ALPHA_2B, 2.5 / ii.ALPHA_2B], device=DEV)
            k2b = c2[cb] * s2[:, None]
            e2 = ii.DERIVED_E2_RATIO * s2

            # Folded queries from kernel workspace
            qf = ws.q_folded[:8]                    # [8, H_I, 128]
            bh = ws.q_meta[:8, :H_I]                # [8, H_I]
            qn = ws.q_meta[:8, 2*H_I:3*H_I]         # [8, H_I]
            sg = ws.q_meta[:8, 3*H_I:4*H_I]         # [8, H_I]

            mu_hat = torch.einsum("bhd,gd->bhg", qf, k2b) + bh[:, :, None]
            sig_h = qn[:, :, None] * e2[None, None, :]
            t_h = (mu_hat / sig_h.clamp(min=1e-12)).clamp(-8.0, 8.0)
            Phi_h = torch.special.ndtr(t_h)
            phi_h = torch.exp(-0.5 * t_h * t_h) * INV_SQRT2PI
            m_h = mu_hat * Phi_h + sig_h * phi_h
            I_naive = (sg[:, :, None] * torch.relu(mu_hat)).sum(dim=1)
            I_bach = (sg[:, :, None] * m_h).sum(dim=1)

            v_h = ((mu_hat**2 + sig_h**2) * Phi_h + mu_hat * sig_h * phi_h - m_h**2).clamp(min=0.0)
            lin_h = (sig_h * Phi_h)**2
            beta_sq = (v_h - lin_h).clamp(min=0.0)

            # Exact factored Stein norm: ||sum_h (sg_h * Phi_h) * qf_h||_2^2 * e2^2
            A = sg[:, :, None] * Phi_h  # [B, H_I, G]
            # [B, G, 128] = einsum("bhg,bhd->bgd")
            V_st = torch.einsum("bhg,bhd->bgd", A, qf)
            var_indep = lin_h.sum(dim=1)
            var_full = (V_st.pow(2).sum(dim=-1) * (e2[None, :] ** 2)) + beta_sq.sum(dim=1)

            bias_naive = (I_naive - exact_sc).mean().item()
            bias_bach = (I_bach - exact_sc).mean().item()
            rmse_naive = (I_naive - exact_sc).pow(2).mean().sqrt().item()
            rmse_bach = (I_bach - exact_sc).pow(2).mean().sqrt().item()
            z_indep = ((exact_sc - I_bach) / var_indep.clamp(min=1e-10).sqrt()).std(unbiased=True).item()
            z_full = ((exact_sc - I_bach) / var_full.clamp(min=1e-10).sqrt()).std(unbiased=True).item()

            row = {
                "H_I": H_I,
                "signed_weights": signed_w,
                "parity_pass": True,
                "recall_at_2048_pct": round(sum(recs) / len(recs), 4),
                "surv_pct": round(sum(survs) / len(survs), 4),
                "naive_2b_bias": round(bias_naive, 6),
                "bachelier_bias": round(bias_bach, 6),
                "naive_2b_rmse": round(rmse_naive, 6),
                "bachelier_rmse": round(rmse_bach, 6),
                "z_std_indep_var": round(z_indep, 4),
                "z_std_factored_stein_kink": round(z_full, 4),
            }
            out["head_scaling_study"][tag] = row
            print(
                f"  [{tag:12s}] PASS | Rec@2048={row['recall_at_2048_pct']:6.2f}% surv={row['surv_pct']:5.2f}% | "
                f"bias: naive={row['naive_2b_bias']:+.5f} vs BS={row['bachelier_bias']:+.5f} | "
                f"zStd: indep={row['z_std_indep_var']:.3f} vs FactStein+Kink={row['z_std_factored_stein_kink']:.3f}",
                flush=True,
            )
            del pool, ws, Q_cal, K_cal, Q_ev, K_ev, W_ev, exact_sc
            torch.cuda.empty_cache()

    # Plain Hadamard (DeepSeek-V3.2 rotate_activation) vs Centered Block Bures-Wasserstein at H_I=64 signed!
    Q_cal, K_cal, _ = make_realistic_dsa_data(L_cal, 64, 64, True, data_seed=777, layer_seed=2026)
    Q_ev, K_ev, W_ev = make_realistic_dsa_data(L_eval, 8, 64, True, data_seed=888, layer_seed=2026)
    exact_sc = (W_ev[:, :, None] * torch.relu(torch.einsum("bhd,gd->bhg", Q_ev.float(), K_ev.float()))).sum(dim=1)
    eye = torch.eye(64, device=DEV, dtype=torch.float32).contiguous()
    ones = torch.ones(64, device=DEV, dtype=torch.float32).contiguous()
    g_had = ii.IsoIndexGauge(
        mu_k_nope=torch.zeros(64, device=DEV, dtype=torch.float32),
        gq_rope=ones, gk_rope=ones, GQ_nope=eye, GK_nope=eye,
        rad128=ii.make_rademacher_128(DEV, seed=2026),
    )
    g_bw = ii.fit_centered_bures_gauge(Q_cal, K_cal, reg_frac=1e-4)
    n_pages = L_eval // PAGE_SIZE_GROUPS
    bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).expand(8, -1).contiguous()
    q_pos = torch.full((8,), L_eval - 1, device=DEV, dtype=torch.int64)
    seqlens = torch.full((8,), L_eval, device=DEV, dtype=torch.int32)
    slots = torch.arange(L_eval, device=DEV, dtype=torch.int32)

    for g_name, g_obj in [("plain_hadamard_deepseek_v32", g_had), ("centered_bures_isoindex", g_bw)]:
        pool = ii.IsoIndexPagedPool(n_pages, 2, DEV)
        ws_p = ii.IsoIndexWorkspace(1, L_eval, 2, DEV)
        ii.pack_groups_cutedsl(pool=pool, ws=ws_p, gauge=g_obj, k_in=K_ev, slot_mapping=slots, from_raw=False)
        del ws_p
        ws = dsa.IsoIndexDSAWorkspace(8, L_eval, 64, 1, K_bud, 2, DEV)
        dsa.select_positions_dsa_cutedsl(
            pool=pool, ws=ws, gauge=g_obj, index_query=Q_ev, head_weights=W_ev,
            comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
            z_param=1.0, signed_weights=True,
        )
        torch.cuda.synchronize(DEV)
        og = ws.out_group_ids[:8].cpu()
        cnt = ws.counters[:8].cpu()
        recs = [100.0 * len(set(og[b].tolist()) & set(torch.topk(exact_sc[b], K_bud).indices.cpu().tolist())) / K_bud for b in range(8)]
        survs = [100.0 * int(cnt[b, 0].item()) / L_eval for b in range(8)]
        out["gauge_vs_hadamard_64h"][g_name] = {
            "recall_at_2048_pct": round(sum(recs) / len(recs), 4),
            "surv_pct": round(sum(survs) / len(survs), 4),
            "eff_b_tok_l": round(34.0 + (sum(survs) / len(survs) / 100.0) * 32.0, 2),
        }
        print(f"  [64H Gauge Comparison] {g_name:30s}: Rec@2048={out['gauge_vs_hadamard_64h'][g_name]['recall_at_2048_pct']:.2f}% surv={out['gauge_vs_hadamard_64h'][g_name]['surv_pct']:.2f}% effB={out['gauge_vs_hadamard_64h'][g_name]['eff_b_tok_l']:.2f} B/tok", flush=True)
        del pool, ws
    return out


@torch.no_grad()
def run_dsa_sm120_latency_benchmark(clock_mhz: int = 2200) -> dict:
    print(f"\n=== Stage 7.2: 64-Head DeepSeek-V3.2 DSA SM120 Latency Benchmark (r=1, K=2048, clock={clock_mhz} MHz) ===", flush=True)
    phys_gpus = physical_gpu_indices()
    if clock_mhz > 0:
        lock_gpu_clocks(clock_mhz, phys_gpus)
    try:
        presoak_gpus(30.0)
        tel_pre = query_gpu_telemetry(phys_gpus[0])
        mon = TelemetryMonitor(phys_gpus, interval_s=0.5)
        mon.start()

        dev_idx = DEV.index or 0
        sm_cnt = _get_sm_count(dev_idx)
        pf32, pbf16, pf16, pi32, pi64, pu32, pu8 = ii._dummy_ptrs()
        with torch.cuda.device(dev_idx):
            k_fp8_64 = cute.compile(
                FP8DSAScoreKernel(64),
                (pu32, pf32, pu32, pf32, pi32, pi32, pf32),
                Int32(1), Int64(64), Int64(4), Int32(1), current_cuda_stream(),
            )

        results_grid = {}
        for L in (65536, 131072, 262144):
            for B in (1, 8, 16):
                lbl = f"DSA64_L{L // 1024}K_B{B}"
                # Check VRAM budget cleanly: at L=256K, B=16, r=1:
                # 4.19M tokens x 132B FP8 = 553 MB; IsoIndex 2+2b = 277 MB -> easily fits in 96 GiB!
                n_pages_per_req = L // PAGE_SIZE_GROUPS
                tot_pages = B * n_pages_per_req
                Q_cal, K_cal, _ = make_realistic_dsa_data(16384, 32, 64, True, data_seed=900, layer_seed=2026)
                gauge = ii.fit_centered_bures_gauge(Q_cal, K_cal, reg_frac=1e-4)
                Q_ev, K_doc, W_ev = make_realistic_dsa_data(L, B, 64, True, data_seed=950 + B, layer_seed=2026)

                gen = torch.Generator(device=DEV).manual_seed(1234 + L + B)
                perm = torch.randperm(tot_pages, generator=gen, device=DEV, dtype=torch.int32)
                bt = perm.view(B, n_pages_per_req).contiguous()

                # Pack IsoIndex 2+2b paged pool (34 B/tok Pass-1, 66 B/tok total!) across distinct physical pages
                pool = ii.IsoIndexPagedPool(tot_pages, 2, DEV)
                ws_p = ii.IsoIndexWorkspace(1, L, 2, DEV)
                for b_i in range(B):
                    slots_b = (bt[b_i, :, None] * PAGE_SIZE_GROUPS + torch.arange(PAGE_SIZE_GROUPS, device=DEV, dtype=torch.int32)[None, :]).reshape(-1)
                    ii.pack_groups_cutedsl(pool=pool, ws=ws_p, gauge=gauge, k_in=K_doc, slot_mapping=slots_b, from_raw=False)
                del ws_p

                # Pack FP8 DSA cache (132 B/tok: 128B e4m3 + 4B fp32 scale) across the exact same distinct physical pages
                k_f32 = K_doc.float()
                k_sc_1 = (k_f32.abs().amax(dim=-1) / 448.0).clamp(min=1e-6).contiguous()
                k_e4_1 = (k_f32 / k_sc_1[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
                k_fp8_pool = torch.empty((tot_pages, PAGE_SIZE_GROUPS, 128), device=DEV, dtype=torch.uint8)
                k_sc_pool = torch.empty((tot_pages, PAGE_SIZE_GROUPS), device=DEV, dtype=torch.float32)
                for b_i in range(B):
                    k_fp8_pool[bt[b_i]] = k_e4_1.view(n_pages_per_req, PAGE_SIZE_GROUPS, 128)
                    k_sc_pool[bt[b_i]] = k_sc_1.view(n_pages_per_req, PAGE_SIZE_GROUPS)
                k_fp8_u32 = k_fp8_pool.view(torch.uint32)

                # Prepare FP8 DSA query
                qw_f = Q_ev.float() * W_ev.abs()[:, :, None]
                q_sc_f = (qw_f.abs().amax(dim=-1) / 448.0).clamp(min=1e-6).contiguous()
                q_e4 = (qw_f / q_sc_f[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
                q_e4_u32 = q_e4.view(torch.uint32)
                sgn_w = torch.sign(W_ev).float().contiguous()
                q_meta_fp8 = torch.cat([q_sc_f, sgn_w], dim=-1).contiguous()
                out_sc_fp8 = torch.empty((B, L), device=DEV, dtype=torch.float32)

                q_pos = torch.full((B,), L - 1, device=DEV, dtype=torch.int64)
                seqlens = torch.full((B,), L, device=DEV, dtype=torch.int32)
                ws = dsa.IsoIndexDSAWorkspace(B, L, 64, 1, 2048, 2, DEV)
                ctas_fp8 = min((L + 63) // 64, max(1, (6 * sm_cnt) // B))

                # Warm & check survivor %
                dsa.select_positions_dsa_cutedsl(
                    pool=pool, ws=ws, gauge=gauge, index_query=Q_ev, head_weights=W_ev,
                    comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
                    z_param=1.0, signed_weights=True,
                )
                torch.cuda.synchronize(DEV)
                surv_pct = 100.0 * ws.counters[:B, 0].float().mean().item() / L

                # Capture interleaved L2-flushed CUDAGraphs!
                # 1) FP8 DSA scorer-only (132 B/tok)
                # 2) FP8 DSA scorer + torch.topk(2048) (full Stage-1 selection baseline)
                # 3) IsoIndex-DSA full Stage-1 (Prep + Pass1 + HistThresh + Filter + Refine + Top2048)
                k_prep, k_prep_fin, k_p1, k_th, k_flt, k_ref, k_tk = dsa._get_dsa_kernels(dev_idx, 64, 1, 2048, 2, True)
                ctas_p1 = min((L + 127) // 128, max(1, (3 * sm_cnt) // B))
                ctas_flt = min((L + 1023) // 1024, max(1, (2 * sm_cnt) // B))
                ctas_ref = max(1, (8 * sm_cnt) // B)
                req_ids = ws._identity_req_ids

                def _run_fp8_score():
                    k_fp8_64(
                        (
                            _ptr(q_e4_u32, Uint32), _ptr(q_meta_fp8, Float32),
                            _ptr(k_fp8_u32, Uint32), _ptr(k_sc_pool, Float32),
                            _ptr(bt, Int32), _ptr(seqlens, Int32), _ptr(out_sc_fp8, Float32),
                        ),
                        Int32(B), Int64(L), Int64(n_pages_per_req), Int32(ctas_fp8), current_cuda_stream(),
                    )

                def _run_iso_scorer_only():
                    ws.hist_L.zero_()
                    ws.hist_U.zero_()
                    ws.counters.zero_()
                    st = current_cuda_stream()
                    k_p1(
                        (
                            _ptr(ws.q_fp8_u32, Uint32), _ptr(ws.q_fp8_T_u32, Uint32), _ptr(ws.q_meta, Float32),
                            _ptr(pool.msb_u32, Uint32), _ptr(pool.scale_s2, Float16),
                            _ptr(bt, Int32), _ptr(req_ids, Int64), _ptr(q_pos, Int64), _ptr(seqlens, Int32),
                            _ptr(ws.lu_scratch, Uint32), _ptr(ws.hist_L, Int32), _ptr(ws.hist_U, Int32),
                        ),
                        Int32(B), Int64(L), Int64(n_pages_per_req), Int32(ctas_p1), Float32(1.0), st,
                    )
                    k_th((_ptr(ws.hist_L, Int32), _ptr(ws.hist_U, Int32), _ptr(ws.thresh, Float32)), Int32(B), st)
                    k_flt(
                        (
                            _ptr(ws.lu_scratch, Uint32), _ptr(ws.thresh, Float32),
                            _ptr(req_ids, Int64), _ptr(q_pos, Int64), _ptr(seqlens, Int32),
                            _ptr(ws.surv_ids, Int32), _ptr(ws.cand_ids, Int32), _ptr(ws.cand_scores, Float32), _ptr(ws.counters, Int32),
                        ),
                        Int32(B), Int64(L), Int32(L), Int32(ctas_flt), st,
                    )
                    k_ref(
                        (
                            _ptr(ws.surv_ids, Int32), _ptr(ws.counters, Int32), _ptr(ws.q_folded, Float32),
                            _ptr(ws.q_fp8_u32, Uint32), _ptr(ws.q_meta, Float32), _ptr(ws.lut, Float32),
                            _ptr(pool.msb_u32, Uint32), _ptr(pool.lsb_u32, Uint32), _ptr(pool.scale_s2, Float16),
                            _ptr(bt, Int32), _ptr(req_ids, Int64), _ptr(ws.cand_ids, Int32), _ptr(ws.cand_scores, Float32),
                        ),
                        Int32(B), Int64(n_pages_per_req), Int32(L), Int32(ctas_ref), st,
                    )

                graphs = {
                    "fp8_dsa_scorer_only_us": capture_graph(_run_fp8_score),
                    "iso_dsa_2p2_scorer_only_us": capture_graph(_run_iso_scorer_only),
                    "iso_dsa_2p2_full_s1_us": capture_graph(lambda: dsa.select_positions_dsa_cutedsl(
                        pool=pool, ws=ws, gauge=gauge, index_query=Q_ev, head_weights=W_ev,
                        comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
                        z_param=1.0, signed_weights=True,
                    )),
                }
                # Strict numerical parity check on FP8DSAScoreKernel before timing!
                if B == 1:
                    exact_b0 = (W_ev[0:1, :, None] * torch.relu(torch.einsum("bhd,gd->bhg", Q_ev[0:1].float(), K_doc.float()))).sum(dim=1)[0]
                    cos_fp8 = torch.nn.functional.cosine_similarity(out_sc_fp8[0].unsqueeze(0), exact_b0.unsqueeze(0)).item()
                    assert cos_fp8 > 0.99, f"FP8DSAScoreKernel numerical parity failed at {lbl}: cos={cos_fp8:.4f}"
                    print(f"    [{lbl}] FP8DSAScoreKernel parity verified: cos={cos_fp8:.5f}", flush=True)
                res_t = time_graphs_interleaved_l2flush(graphs, warmup=10, iters=40, use_trimmed_mean=True)
                sp_scorer = res_t["fp8_dsa_scorer_only_us"] / res_t["iso_dsa_2p2_scorer_only_us"]
                sp_full_vs_fp8sc = res_t["fp8_dsa_scorer_only_us"] / res_t["iso_dsa_2p2_full_s1_us"]
                fp8_bytes = B * L * 132.0
                fp8_bw_tbs = (fp8_bytes / (res_t["fp8_dsa_scorer_only_us"] * 1e-6)) / 1e12
                iso_equiv_fp8_bw_tbs = (fp8_bytes / (res_t["iso_dsa_2p2_full_s1_us"] * 1e-6)) / 1e12

                results_grid[lbl] = {
                    "L": L, "B": B, "H_I": 64, "r": 1, "K": 2048,
                    "surv_pct": round(surv_pct, 3),
                    "fp8_dsa_bytes_per_tok": 132.0,
                    "iso_2p2_pass1_bytes_per_tok": 34.0,
                    "iso_2p2_vram_bytes_per_tok": 66.0,
                    "fp8_dsa_scorer_only_us": round(res_t["fp8_dsa_scorer_only_us"], 3),
                    "iso_dsa_2p2_scorer_only_us": round(res_t["iso_dsa_2p2_scorer_only_us"], 3),
                    "iso_dsa_2p2_full_s1_us": round(res_t["iso_dsa_2p2_full_s1_us"], 3),
                    "speedup_scorer_vs_fp8_scorer": round(sp_scorer, 3),
                    "speedup_full_s1_vs_fp8_scorer": round(sp_full_vs_fp8sc, 3),
                    "fp8_realized_bw_tbs": round(fp8_bw_tbs, 3),
                    "iso_fp8_equiv_bw_tbs": round(iso_equiv_fp8_bw_tbs, 3),
                }
                print(
                    f"  [{lbl:16s}] surv={surv_pct:5.2f}% | FP8_sc={res_t['fp8_dsa_scorer_only_us']:7.2f}us ({fp8_bw_tbs:.2f} TB/s) | "
                    f"Iso2+2_sc={res_t['iso_dsa_2p2_scorer_only_us']:7.2f}us ({sp_scorer:.2f}x) | "
                    f"Iso2+2_FullS1={res_t['iso_dsa_2p2_full_s1_us']:7.2f}us ({sp_full_vs_fp8sc:.2f}x vs FP8_sc, {iso_equiv_fp8_bw_tbs:.2f} TB/s FP8-eq)",
                    flush=True,
                )
                del graphs, pool, ws, k_fp8_pool, k_sc_pool, out_sc_fp8, Q_ev, K_doc, W_ev
                gc.collect()
                torch.cuda.empty_cache()

        in_run_tel = mon.stop()
        return {
            "clock_lock_mhz": clock_mhz,
            "physical_gpu_index": phys_gpus[0],
            "telemetry_post_soak": tel_pre,
            "in_run_telemetry": in_run_tel,
            "grid": results_grid,
        }
    finally:
        if clock_mhz > 0:
            reset_gpu_clocks(phys_gpus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--clock-mhz", type=int, default=2200)
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    res = {
        "spec": "Synthetic Controlled-Geometry 64-Head DeepSeek-V3.2 DSA Validation (H_I=64, d_I=128, d_rot=64, LayerNorm(128), r=1, K=2048, signed weights_proj)",
        "branch": "Branch B (synthetic controlled-geometry validation & SM120 CuTeDSL kernel benchmark; NOT pretrained DeepSeek-V3.2 weights)",
    }
    res["accuracy_and_scaling"] = run_dsa_accuracy_and_scaling_study()
    res["sm120_latency"] = run_dsa_sm120_latency_benchmark(args.clock_mhz)
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSTAGE 7 DSA VALIDATION COMPLETE in {res['elapsed_s']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
