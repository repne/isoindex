"""
Stage 5 (Prompt Stage 1): Forensic Verification (N > 4096 & Outlier Forensics),
Direct Stage-1 Selection Fidelity (Recall@512 / Jaccard@512 / ScoreMass@512 / Credible-In Precision),
1000-Iter Converged LUT Diagnostic, & Apples-to-Apples Scorer-Kernels-Only Timing at 2200 MHz.

Also captures the 64K MultiHopRAG calibration (Q, K) prefixes and 8K GovReport Chunk-0/1 (Q, K)
prefixes to `/tmp/isoindex_qwen4_cal_ablation.pt` (~10 s while the 40L model is loaded for 1.1b)
so Stage 6 Ablations A & C use exact Qwen4 tensors.

Saves results to `results/qwen4_35b_a3b_isoindex_stage5_forensics_recall.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import isoindex_cutedsl as ii  # MUST import before b12x!
from b12x.attention import qsa
from b12x.attention.qsa import _kernels as qsa_kernels
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    ALL_QSA_LAYERS,
    BUDGET_GROUPS,
    COMP_PAGE_SIZE,
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    SAMPLE_LAYERS,
    NativeQSAMethodLayer,
    TelemetryMonitor,
    build_qsa_rope_tables,
    load_disjoint_tokens,
    load_gauges,
    load_qwen4_model,
    load_reverse_govreport_tokens,
    lock_gpu_clocks,
    make_hybrid_cache,
    method_spec,
    native_qsa_e2e_forward,
    physical_gpu_indices,
    presoak_gpus,
    query_gpu_telemetry,
    reset_gpu_clocks,
)
from stage0_capture_native_qsa import NativeQSACaptureLayer, _native_qsa_capture_forward, run_doc
from stage2_accuracy_isoindex import CHUNK_SIZE, DEC_STEPS, START_OFFSET, prepare_b12x_qsa_plans
from stage3_latency_mem_isoindex import (
    BATCHES,
    LENGTHS,
    RAGGED_B8,
    _load_batch_streams,
    capture_graph,
    time_graphs_interleaved_l2flush,
)
from stage4_niah_ruler_isoindex import build_task_prompt, score_output

DEV = torch.device("cuda:0")
DEFAULT_DATA_DIR = "/tmp/isoindex_qwen4_kv"
DEFAULT_GOV_DIR = "/tmp/isoindex_qwen4_kv_gov"
DEFAULT_CAL_CACHE = "/tmp/isoindex_qwen4_cal_ablation.pt"
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage5_forensics_recall.json"
INV_SQRT128 = 1.0 / math.sqrt(128.0)


# =============================================================================
# Part 1.1a: Exhaustive N > 4096 Boundary Audit Unit Test
# =============================================================================
@torch.no_grad()
def run_n_gt_4096_boundary_audit() -> dict:
    print("=== Part 1.1a: Exhaustive N > 4096 Boundary Audit on IsoIndexTopK512ExpandKernel ===", flush=True)
    dev_idx = DEV.index or 0
    _, _, _, k_tk = ii._get_select_common_kernels(dev_idx)

    test_Ns = [511, 512, 513, 2048, 4095, 4096, 4097, 5000, 8192, 16384, 65536]
    regimes = ["smooth_random", "heavy_ties", "credible_in_plus_survivors"]
    cases_out = []
    all_passed = True

    def _verify_batch(cand_ids, cand_scores, counters, req_ids, q_pos, seqlens, max_cands, label):
        nonlocal all_passed
        B = cand_ids.shape[0]
        out_gids = torch.full((B, BUDGET_GROUPS), -777, device=DEV, dtype=torch.int32)
        sel_pos = torch.full((B, ii.SELECTION_WIDTH), -777, device=DEV, dtype=torch.int32)
        with torch.cuda.device(dev_idx):
            st = ii.current_cuda_stream()
            k_tk(
                (
                    ii._ptr(cand_ids, ii.Int32),
                    ii._ptr(cand_scores, ii.Float32),
                    ii._ptr(counters, ii.Int32),
                    ii._ptr(req_ids, ii.Int64),
                    ii._ptr(q_pos, ii.Int64),
                    ii._ptr(seqlens, ii.Int32),
                    ii._ptr(out_gids, ii.Int32),
                    ii._ptr(sel_pos, ii.Int32),
                ),
                ii.Int32(B),
                ii.Int32(max_cands),
                st,
            )
        torch.cuda.synchronize(DEV)

        og_cpu = out_gids.cpu()
        sp_cpu = sel_pos.cpu()
        assert not (og_cpu == -777).any().item(), f"{label}: sentinel -777 left in out_group_ids"
        assert not (sp_cpu == -777).any().item(), f"{label}: sentinel -777 left in selected_positions"

        for b in range(B):
            rid = int(req_ids[b].item())
            eff = min(int(q_pos[b].item()) + 1, int(seqlens[rid].item()))
            G_raw = eff // GROUP_SIZE
            N = min(int(counters[b, 1].item()), max_cands)

            # Tail slots [2048..2050]
            for r in range(3):
                t_exp = G_raw * GROUP_SIZE + r if (G_raw * GROUP_SIZE + r) < eff else -1
                assert int(sp_cpu[b, 2048 + r].item()) == t_exp, f"{label} b={b}: tail slot {r} mismatch"

            got_g = og_cpu[b].tolist()
            # Exact expansion check on selected_positions[:, :2048]
            sp2048 = sp_cpu[b, :2048].view(512, 4).tolist()
            for idx_k, gid in enumerate(got_g):
                exp_4 = [gid * 4 + r for r in range(4)] if gid >= 0 else [-1, -1, -1, -1]
                assert sp2048[idx_k] == exp_4, f"{label} b={b} k={idx_k}: expand mismatch {sp2048[idx_k]} != {exp_4}"

            if G_raw <= BUDGET_GROUPS:
                exp_g = list(range(G_raw)) + [-1] * (BUDGET_GROUPS - G_raw)
                assert got_g == exp_g, f"{label} b={b}: G_raw<=512 fastpath mismatch"
            elif N <= BUDGET_GROUPS:
                exp_g = cand_ids[b, :N].cpu().tolist() + [-1] * (BUDGET_GROUPS - N)
                assert got_g == exp_g, f"{label} b={b}: N<=512 fallback mismatch"
            else:
                # Strict check vs exact FP32 torch.topk on clamped >= +0.0
                sc_raw = cand_scores[b, :N].float()
                sc_clamped = torch.where(sc_raw > 0.0, sc_raw, torch.zeros_like(sc_raw)).contiguous()
                ids_b = cand_ids[b, :N].cpu().tolist()
                bits_u32 = sc_clamped.view(torch.uint32).cpu().tolist()
                id2bits = {gid: bits_u32[i] for i, gid in enumerate(ids_b)}
                assert len(id2bits) == N, f"{label} b={b}: test setup duplicate ids"

                assert all(g >= 0 for g in got_g), f"{label} b={b}: unexpected -1 when N={N}>512"
                assert len(set(got_g)) == BUDGET_GROUPS, f"{label} b={b}: duplicate group IDs in Top-512!"

                # Compare against torch.topk(512)
                topk_vals, topk_pos = torch.topk(sc_clamped, BUDGET_GROUPS)
                ref_g = [ids_b[p] for p in topk_pos.cpu().tolist()]
                kth_bits = int(topk_vals[-1].view(torch.uint32).item())

                got_bits = [id2bits[g] for g in got_g]
                # Every strictly greater-than-kth element MUST be included, and every selected element >= kth_bits
                n_gt_ref = sum(1 for bv in bits_u32 if bv > kth_bits)
                n_gt_got = sum(1 for bv in got_bits if bv > kth_bits)
                assert min(got_bits) >= kth_bits, f"{label} b={b}: selected score below rank-512 threshold!"
                assert n_gt_got == n_gt_ref, f"{label} b={b}: missed strictly > kth elements ({n_gt_got} != {n_gt_ref})!"
                # Check exact set equivalence modulo rank-512 ties
                ref_set, got_set = set(ref_g), set(got_g)
                for diff_g in (ref_set ^ got_set):
                    assert id2bits[diff_g] == kth_bits, f"{label} b={b}: non-tie diff gid={diff_g} bits={id2bits[diff_g]:#x} != kth={kth_bits:#x}"

    gen = torch.Generator(device=DEV).manual_seed(424242)
    for N in test_Ns:
        max_cands = max(N, 65536)
        G_raw = max(65536, N + 16)
        for reg in regimes:
            cand_ids = torch.full((1, max_cands), -1, device=DEV, dtype=torch.int32)
            cand_scores = torch.full((1, max_cands), -99.0, device=DEV, dtype=torch.float32)
            perm_ids = torch.randperm(G_raw, generator=gen, device=DEV, dtype=torch.int32)[:N]
            cand_ids[0, :N] = perm_ids
            if reg == "smooth_random":
                sc = torch.randn((N,), generator=gen, device=DEV, dtype=torch.float32) * 10.0 + 5.0
            elif reg == "heavy_ties":
                # Quantize to 32 discrete levels to force massive rank-512 ties
                sc = torch.randint(-2, 30, (N,), generator=gen, device=DEV, dtype=torch.int32).float() * 0.5
            else:
                # 180 Credible-In (1e6 + L_g) + (N-180) Survivors
                n_cert = min(180, N // 2)
                sc = torch.rand((N,), generator=gen, device=DEV, dtype=torch.float32) * 40.0
                sc[:n_cert] = 1e6 + torch.rand((n_cert,), generator=gen, device=DEV, dtype=torch.float32) * 20.0
                # Shuffle cert & surv positions
                shuf = torch.randperm(N, generator=gen, device=DEV)
                sc = sc[shuf]
            cand_scores[0, :N] = sc
            counters = torch.tensor([[max(0, N - 180), N]], device=DEV, dtype=torch.int32)
            req_ids = torch.tensor([0], device=DEV, dtype=torch.int64)
            q_pos = torch.tensor([G_raw * 4 + 2], device=DEV, dtype=torch.int64)
            seqlens = torch.tensor([G_raw * 4 + 3], device=DEV, dtype=torch.int32)
            _verify_batch(cand_ids, cand_scores, counters, req_ids, q_pos, seqlens, max_cands, f"N={N}_{reg}")
            cases_out.append({"N": N, "regime": reg, "status": "PASS"})

    # Ragged B=8 mixing N <= 4096 and N > 4096 in a SINGLE kernel launch!
    rag_Ns = [511, 512, 513, 4095, 4096, 4097, 8192, 65536]
    B_rag = len(rag_Ns)
    max_cands = 65536
    cand_ids = torch.full((B_rag, max_cands), -1, device=DEV, dtype=torch.int32)
    cand_scores = torch.full((B_rag, max_cands), -99.0, device=DEV, dtype=torch.float32)
    counters = torch.zeros((B_rag, 2), device=DEV, dtype=torch.int32)
    req_ids = torch.tensor([7, 5, 3, 1, 6, 4, 2, 0], device=DEV, dtype=torch.int64)
    q_pos = torch.zeros((B_rag,), device=DEV, dtype=torch.int64)
    seqlens = torch.zeros((B_rag,), device=DEV, dtype=torch.int32)
    for b, N in enumerate(rag_Ns):
        rid = int(req_ids[b].item())
        G_raw = 65536
        q_pos[b] = G_raw * 4 + (b % 4)
        seqlens[rid] = G_raw * 4 + (b % 4) + 1
        cand_ids[b, :N] = torch.randperm(G_raw, generator=gen, device=DEV, dtype=torch.int32)[:N]
        sc = torch.rand((N,), generator=gen, device=DEV, dtype=torch.float32) * 30.0
        if b % 2 == 0 and N > 100:
            sc[:100] = 1e6 + torch.rand((100,), generator=gen, device=DEV, dtype=torch.float32) * 10.0
        else:
            sc = torch.randint(0, 20, (N,), generator=gen, device=DEV, dtype=torch.int32).float()
        cand_scores[b, :N] = sc
        counters[b, 0] = N
        counters[b, 1] = N
    _verify_batch(cand_ids, cand_scores, counters, req_ids, q_pos, seqlens, max_cands, "Ragged_B8_mixed_N")
    cases_out.append({"N": rag_Ns, "regime": "ragged_B8_mixed_smem_and_gmem", "status": "PASS"})
    print(f"  PASSED all {len(cases_out)} boundary tests (N=511..65536 + Ragged B=8 mixing SMEM/GMEM paths)!", flush=True)
    return {"all_passed": all_passed, "n_cases": len(cases_out), "cases": cases_out}


# =============================================================================
# Part 1.2: Direct Stage-1 Selection Fidelity + 1000-Iter Converged LUT Diagnostic
# =============================================================================
@torch.no_grad()
def compute_nested_tables_niter(lsb_bits: int, n_iter: int, device: torch.device):
    def _cdf(x): return torch.special.ndtr(x)
    def _ppf(p): return torch.special.ndtri(p)
    def _pdf(x): return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    edges = [-10.0, -ii.COARSE_EDGE, 0.0, ii.COARSE_EDGE, 10.0]
    K = 1 << lsb_bits
    all_c, all_t = [], []
    mse_total = 0.0
    for b in range(4):
        lo = torch.tensor(edges[b], dtype=torch.float64)
        hi = torch.tensor(edges[b + 1], dtype=torch.float64)
        qs = torch.linspace(_cdf(lo).item(), _cdf(hi).item(), K + 1, dtype=torch.float64)
        t = _ppf(qs[1:-1].clamp(1e-12, 1.0 - 1e-12))
        c = torch.zeros(K, dtype=torch.float64)
        for _ in range(n_iter):
            bounds = torch.cat([lo.unsqueeze(0), t, hi.unsqueeze(0)])
            a, bb = bounds[:-1], bounds[1:]
            mass = (_cdf(bb) - _cdf(a)).clamp(min=1e-15)
            c = (_pdf(a) - _pdf(bb)) / mass
            t = 0.5 * (c[:-1] + c[1:])
        # Exact analytical N(0,1) MSE on sub-intervals: E[x^2] - 2*c*E[x] + c^2*mass
        bounds = torch.cat([lo.unsqueeze(0), t, hi.unsqueeze(0)])
        a, bb = bounds[:-1], bounds[1:]
        mass = (_cdf(bb) - _cdf(a)).clamp(min=1e-15)
        e_x = _pdf(a) - _pdf(bb)
        e_x2 = (_cdf(bb) - _cdf(a)) + (a * _pdf(a) - bb * _pdf(bb))
        mse_total += (e_x2 - 2.0 * c * e_x + c * c * mass).sum().item()
        all_c.append(c)
        all_t.append(t)
    sqnr_db = -10.0 * math.log10(max(1e-15, mse_total))
    lut = torch.stack(all_c, dim=0).reshape(-1).to(device=device, dtype=torch.float32).contiguous()
    sub_t = torch.stack(all_t, dim=0).to(device=device, dtype=torch.float32).contiguous()
    return lut, sub_t, sqnr_db


@torch.no_grad()
def run_direct_selection_fidelity(data_dir: str, gov_dir: str, gauge_path: str) -> dict:
    print("\n=== Part 1.2: Direct Stage-1 Selection Fidelity (Recall@512, Jaccard@512, ScoreMass@512, Credible-In Precision) ===", flush=True)
    gauges = load_gauges(gauge_path, DEV)
    op_configs = [
        ("iso_fast", 2, 1.0),
        ("iso_bal",  4, 1.0),
        ("iso_acc",  4, 1.5),
    ]
    out = {"stage0_eval": {}, "govreport_cross_domain": {}, "monotonicity_check": {}, "lut_1000iter_diagnostic": {}}

    def _eval_dir(ddir: str, lengths: list[int], out_bucket: dict):
        for L in lengths:
            max_G = L // GROUP_SIZE
            acc = {
                name: {k: [] for k in [
                    "recall_512", "jaccard_512", "score_mass_512",
                    "cert_count", "cert_frac_budget", "cert_frac_total",
                    "cert_precision", "surv_pct", "cand_N",
                ]}
                for name, _, _ in op_configs
            }
            for li in SAMPLE_LAYERS:
                g_obj = gauges[li]
                d_i = 0
                while True:
                    p = os.path.join(ddir, f"L{L}_d{d_i}_L{li}.pt")
                    if not os.path.exists(p):
                        break
                    doc = torch.load(p, map_location="cpu", weights_only=False)
                    ck = doc["compressed_k"].to(DEV)
                    iq = doc["iq_post"].to(DEV)
                    q_pos = doc["q_pos"].to(DEV)
                    Q = iq.shape[0]
                    n_pages = L // PAGE_SIZE
                    bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).contiguous()
                    req_ids = torch.zeros((Q,), device=DEV, dtype=torch.int64)
                    seqlens = torch.tensor([L], device=DEV, dtype=torch.int32)
                    grp_slots = torch.arange(max_G, device=DEV, dtype=torch.int32)

                    # Exact FP32 QSA scores [Q, max_G]
                    exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq.float(), ck.float())).sum(dim=1) * INV_SQRT128

                    pools = {}
                    for lsb_b in (2, 4):
                        pl = ii.IsoIndexPagedPool(n_pages, lsb_b, DEV)
                        ws_tmp = ii.IsoIndexWorkspace(Q, max_G, lsb_b, DEV)
                        ii.pack_groups_cutedsl(pool=pl, ws=ws_tmp, gauge=g_obj, k_in=ck, slot_mapping=grp_slots, from_raw=False)
                        pools[lsb_b] = (pl, ws_tmp)

                    for name, lsb_b, zp in op_configs:
                        pl, ws = pools[lsb_b]
                        ii.select_positions_cutedsl(
                            pool=pl, ws=ws, gauge=g_obj, index_query=iq,
                            comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
                            request_ids=req_ids, z_param=zp, apply_norm_rope=False,
                        )
                        torch.cuda.synchronize(DEV)
                        og = ws.out_group_ids[:Q].cpu()
                        cnt = ws.counters[:Q].cpu()
                        c_ids = ws.cand_ids[:Q].cpu()
                        c_sc = ws.cand_scores[:Q].cpu()

                        for qi in range(Q):
                            gq = (int(q_pos[qi].item()) + 1) // GROUP_SIZE
                            ex_q = exact_sc[qi, :gq]
                            _, ex_idx = torch.topk(ex_q, BUDGET_GROUPS)
                            ex_set = set(ex_idx.cpu().tolist())
                            ex_mass = ex_q[ex_idx].sum().item()

                            got_list = og[qi].tolist()
                            got_set = set(got_list)
                            inter = len(got_set & ex_set)
                            union = len(got_set | ex_set)
                            got_mass = ex_q[torch.tensor(got_list, device=DEV, dtype=torch.long)].sum().item()

                            n_surv = int(cnt[qi, 0].item())
                            n_cand = int(cnt[qi, 1].item())
                            # Credible-In candidates are those in cand_scores[:n_cand] with score >= 1e6 - 1.0
                            # (Pass-1 Filter writes 1e6 + L_g directly to cand_scores for L_g > tau_U)
                            n_use = min(n_cand, max_G)
                            c_sc_q = c_sc[qi, :n_use]
                            c_id_q = c_ids[qi, :n_use]
                            cert_mask = c_sc_q >= 5e5
                            cert_ids = c_id_q[cert_mask].tolist()
                            n_cert = len(cert_ids)

                            a = acc[name]
                            a["recall_512"].append(100.0 * inter / BUDGET_GROUPS)
                            a["jaccard_512"].append(100.0 * inter / union)
                            a["score_mass_512"].append(100.0 * got_mass / max(1e-8, ex_mass))
                            a["cert_count"].append(n_cert)
                            a["cert_frac_budget"].append(100.0 * n_cert / BUDGET_GROUPS)
                            a["cert_frac_total"].append(100.0 * n_cert / gq)
                            if n_cert > 0:
                                a["cert_precision"].append(100.0 * sum(1 for g in cert_ids if g in ex_set) / n_cert)
                            a["surv_pct"].append(100.0 * n_surv / gq)
                            a["cand_N"].append(n_cand)

                    del pools, ck, iq, q_pos, exact_sc
                    d_i += 1
                torch.cuda.empty_cache()

            out_bucket[str(L)] = {}
            for name, _, _ in op_configs:
                a = acc[name]
                n_q = len(a["recall_512"])
                out_bucket[str(L)][name] = {
                    "n_queries": n_q,
                    "recall_at_512_pct": round(sum(a["recall_512"]) / n_q, 4),
                    "jaccard_at_512_pct": round(sum(a["jaccard_512"]) / n_q, 4),
                    "score_mass_at_512_pct": round(sum(a["score_mass_512"]) / n_q, 4),
                    "credible_in_mean_count": round(sum(a["cert_count"]) / n_q, 2),
                    "credible_in_pct_of_budget": round(sum(a["cert_frac_budget"]) / n_q, 3),
                    "credible_in_pct_of_groups": round(sum(a["cert_frac_total"]) / n_q, 4),
                    "credible_in_precision_pct": round(sum(a["cert_precision"]) / len(a["cert_precision"]), 4) if a["cert_precision"] else None,
                    "surv_pct": round(sum(a["surv_pct"]) / n_q, 4),
                    "mean_cand_N": round(sum(a["cand_N"]) / n_q, 1),
                    "max_cand_N": int(max(a["cand_N"])),
                    "pct_queries_N_gt_4096": round(100.0 * sum(1 for x in a["cand_N"] if x > 4096) / n_q, 2),
                }
            r_f = out_bucket[str(L)]["iso_fast"]["recall_at_512_pct"]
            r_b = out_bucket[str(L)]["iso_bal"]["recall_at_512_pct"]
            r_a = out_bucket[str(L)]["iso_acc"]["recall_at_512_pct"]
            mono = (r_a >= r_b >= r_f)
            print(
                f"  L={L:6d}: Fast={r_f:.2f}% (Jac={out_bucket[str(L)]['iso_fast']['jaccard_at_512_pct']:.2f}%, "
                f"Mass={out_bucket[str(L)]['iso_fast']['score_mass_at_512_pct']:.3f}%) | "
                f"Bal={r_b:.2f}% (CertPrec={out_bucket[str(L)]['iso_bal']['credible_in_precision_pct']}%, "
                f"maxN={out_bucket[str(L)]['iso_bal']['max_cand_N']}) | "
                f"Acc={r_a:.2f}% (maxN={out_bucket[str(L)]['iso_acc']['max_cand_N']}, "
                f"N>4096={out_bucket[str(L)]['iso_acc']['pct_queries_N_gt_4096']}%) | mono={mono}",
                flush=True,
            )

    _eval_dir(data_dir, LENGTHS, out["stage0_eval"])
    _eval_dir(gov_dir, [131072, 262144], out["govreport_cross_domain"])

    # Monotonicity check across all lengths
    for split_name, bucket in [("stage0_eval", out["stage0_eval"]), ("govreport_cross_domain", out["govreport_cross_domain"])]:
        ok_all = True
        for L_s, m in bucket.items():
            ok = m["iso_acc"]["recall_at_512_pct"] >= m["iso_bal"]["recall_at_512_pct"] >= m["iso_fast"]["recall_at_512_pct"]
            ok_all = ok_all and ok
        out["monotonicity_check"][split_name] = ok_all

    # Diagnostic: 1000-iter converged vs 60-iter production LUT (float32, do NOT modify production LUTs)
    _, _, sqnr_2p2_60 = compute_nested_tables_niter(2, 60, DEV)
    _, _, sqnr_2p2_1000 = compute_nested_tables_niter(2, 1000, DEV)
    lut60, st60, sqnr_2p4_60 = compute_nested_tables_niter(4, 60, DEV)
    lut1000, st1000, sqnr_2p4_1000 = compute_nested_tables_niter(4, 1000, DEV)

    deltas = {}
    for tag, ddir, L in [("64K", data_dir, 65536), ("256K_gov", gov_dir, 262144)]:
        r60_list, r1000_list = [], []
        max_G = L // GROUP_SIZE
        n_pages = L // PAGE_SIZE
        bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).contiguous()
        grp_slots = torch.arange(max_G, device=DEV, dtype=torch.int32)
        for li in SAMPLE_LAYERS:
            g_obj = gauges[li]
            doc = torch.load(os.path.join(ddir, f"L{L}_d0_L{li}.pt"), map_location="cpu", weights_only=False)
            ck = doc["compressed_k"].to(DEV)
            iq = doc["iq_post"].to(DEV)
            q_pos = doc["q_pos"].to(DEV)
            Q = iq.shape[0]
            req_ids = torch.zeros((Q,), device=DEV, dtype=torch.int64)
            seqlens = torch.tensor([L], device=DEV, dtype=torch.int32)
            exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq.float(), ck.float())).sum(dim=1) * INV_SQRT128

            for lut_cur, st_cur, rec_arr in [(lut60, st60, r60_list), (lut1000, st1000, r1000_list)]:
                pl = ii.IsoIndexPagedPool(n_pages, 4, DEV)
                ws = ii.IsoIndexWorkspace(Q, max_G, 4, DEV)
                ws.lut.copy_(lut_cur)
                ws.sub_thresh.copy_(st_cur)
                ii.pack_groups_cutedsl(pool=pl, ws=ws, gauge=g_obj, k_in=ck, slot_mapping=grp_slots, from_raw=False)
                ii.select_positions_cutedsl(
                    pool=pl, ws=ws, gauge=g_obj, index_query=iq,
                    comp_block_table=bt, query_positions=q_pos, sequence_lengths=seqlens,
                    request_ids=req_ids, z_param=1.0, apply_norm_rope=False,
                )
                torch.cuda.synchronize(DEV)
                og = ws.out_group_ids[:Q].cpu()
                for qi in range(Q):
                    gq = (int(q_pos[qi].item()) + 1) // GROUP_SIZE
                    _, ex_idx = torch.topk(exact_sc[qi, :gq], BUDGET_GROUPS)
                    rec_arr.append(100.0 * len(set(og[qi].tolist()) & set(ex_idx.cpu().tolist())) / BUDGET_GROUPS)
                del pl, ws
            del ck, iq, q_pos, exact_sc
        m60 = sum(r60_list) / len(r60_list)
        m1000 = sum(r1000_list) / len(r1000_list)
        deltas[tag] = {
            "recall_60iter_pct": round(m60, 4),
            "recall_1000iter_pct": round(m1000, 4),
            "delta_recall_pct": round(m1000 - m60, 4),
        }
    out["lut_1000iter_diagnostic"] = {
        "sqnr_2p2b_60iter_db": round(sqnr_2p2_60, 4),
        "sqnr_2p2b_1000iter_db": round(sqnr_2p2_1000, 4),
        "sqnr_2p4b_60iter_db": round(sqnr_2p4_60, 4),
        "sqnr_2p4b_1000iter_db": round(sqnr_2p4_1000, 4),
        "recall_comparison_2p4b_z1": deltas,
    }
    print(f"  1000-iter LUT diagnostic: 2+4b SQNR {sqnr_2p4_60:.2f} -> {sqnr_2p4_1000:.2f} dB, ΔRecall = {deltas}", flush=True)
    return out


# =============================================================================
# Part 1.1b: Targeted Single-Item 40L Outlier Forensics + Cal Cache Capture
# =============================================================================
@torch.no_grad()
def run_targeted_40l_forensics_and_cal_capture(gauge_path: str, cal_cache_path: str) -> dict:
    print("\n=== Part 1.1b: Targeted 40-Layer Outlier Forensics & Calibration Prefix Capture ===", flush=True)
    # Inspect current Stage 4 and Stage 2 JSONs to find actual misses/outliers
    s4_path = "results/qwen4_35b_a3b_isoindex_stage4_niah_ruler.json"
    s2_path = "results/qwen4_35b_a3b_isoindex_stage2_accuracy.json"
    s4 = json.load(open(s4_path)) if os.path.exists(s4_path) else {}
    s2 = json.load(open(s2_path)) if os.path.exists(s2_path) else {}

    s4_misses = []
    for t in s4.get("trials", []):
        for m, v in t.get("results", {}).items():
            if m.startswith("iso_") and v.get("hits", 0) < v.get("total", 1):
                s4_misses.append({"L": t["L"], "task": t["task"], "seed": t["seed"], "method": m, "text": v.get("text", "")[:200], "check_spec": t["check_spec"]})

    # Find worst Stage 2 iso_acc_nvfp4 delta vs qsa_nvfp4
    s2_worst_16k = None
    s2_worst_128k = None
    if "by_length" in s2:
        for L_str, target_slot in [("16384", "16k"), ("131072", "128k")]:
            if L_str in s2["by_length"]:
                qn = s2["by_length"][L_str]["qsa_nvfp4"]["kl_per_span"]
                ia = s2["by_length"][L_str]["iso_acc_nvfp4"]["kl_per_span"]
                ib = s2["by_length"][L_str]["iso_bal_nvfp4"]["kl_per_span"]
                best_i = max(range(len(ia)), key=lambda i: ia[i] - qn[i])
                rec = {"L": int(L_str), "span_idx": best_i, "qsa_nvfp4_kl": qn[best_i], "iso_bal_nvfp4_kl": ib[best_i], "iso_acc_nvfp4_kl": ia[best_i]}
                if target_slot == "16k":
                    s2_worst_16k = rec
                else:
                    s2_worst_128k = rec

    print(f"  Detected Stage 4 misses: {[(m['L'], m['task'], m['seed'], m['method']) for m in s4_misses]}", flush=True)
    print(f"  Detected Stage 2 worst IsoAcc spans: 16K={s2_worst_16k}, 128K={s2_worst_128k}", flush=True)

    tok, model, full_layers = load_qwen4_model(DEFAULT_MODEL)
    in_dev = model.model.embed_tokens.weight.device
    layer_devs = {li: model.model.layers[li].self_attn.q_proj.weight.device for li in full_layers}
    gauges = load_gauges(gauge_path, layer_devs)
    inv_freq = model.model.rotary_emb.inv_freq.detach().cpu()
    attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
    rms_eps = float(model.config.rms_norm_eps)

    # ---- Bonus 10s: Capture exact MultiHopRAG 64K + GovReport Chunk-0/1 (Q, K) for Ablation A/C ----
    if not os.path.exists(cal_cache_path):
        t_cap = time.perf_counter()
        print("  Capturing MultiHopRAG 64K & GovReport Chunk-0/1 (Q, K) for Stage 6 Ablations...", flush=True)
        for li in full_layers:
            attn = model.model.layers[li].self_attn
            attn.forward = types.MethodType(_native_qsa_capture_forward, attn)
        cal_payload = {"mhr_64k": {}, "gov_d0": {}, "gov_d1": {}}

        # 64K MultiHopRAG (offset 0)
        cal_toks = load_disjoint_tokens(tok, 65536, 0)
        c_mhr = run_doc(model, full_layers, cal_toks, SAMPLE_LAYERS, target_pos=[], save_cal=True)
        for li in SAMPLE_LAYERS:
            lc = c_mhr.layers[li]
            cal_payload["mhr_64k"][li] = {
                "Q": torch.cat(lc.cal_q_idx, dim=0).cpu(),   # [4096, 4, 128]
                "K": lc.comp_k.detach().cpu(),               # [16384, 128]
            }
        del c_mhr
        gc.collect()
        torch.cuda.empty_cache()

        # GovReport 256K d0 (offset 1,862,144) & d1 (offset 2,124,288) Chunk-0+1 (8K each!)
        for d_tag, off in [("gov_d0", 1_600_000 + 2 * 131_072), ("gov_d1", 1_600_000 + 2 * 131_072 + 262_144)]:
            g_toks = load_disjoint_tokens(tok, 8192, off)
            c_gov = run_doc(model, full_layers, g_toks, SAMPLE_LAYERS, target_pos=[], save_cal=True)
            for li in SAMPLE_LAYERS:
                lc = c_gov.layers[li]
                cal_payload[d_tag][li] = {
                    "Q": torch.cat(lc.cal_q_idx, dim=0).cpu(),  # [512, 4, 128]
                    "K": lc.comp_k.detach().cpu(),              # [2048, 128]
                }
            del c_gov
            gc.collect()
            torch.cuda.empty_cache()

        torch.save(cal_payload, cal_cache_path)
        print(f"  Saved {cal_cache_path} in {time.perf_counter() - t_cap:.1f}s!", flush=True)

    # ---- Targeted Forensics on Stage 4 32K ruler_vt seed=5 & Stage 2 16K worst IsoAcc span ----
    for li in full_layers:
        model.model.layers[li].self_attn.forward = types.MethodType(
            native_qsa_e2e_forward, model.model.layers[li].self_attn
        )

    devs_used = sorted({d.index for d in layer_devs.values()})
    max_seq = ((32768 + 512 + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    rope_tables = {di: build_qsa_rope_tables(inv_freq, max_seq, torch.device(f"cuda:{di}"), attn_scaling) for di in devs_used}
    plans, pd_decls = prepare_b12x_qsa_plans(devs_used, max_seq, rope_tables, rms_eps)
    qw_map = {li: model.model.layers[li].self_attn.indexer.q_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    kw_map = {li: model.model.layers[li].self_attn.indexer.k_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}

    forensics_out = {"stage4_misses_detected": s4_misses, "stage2_worst_iso_acc": {"16k": s2_worst_16k, "128k": s2_worst_128k}}

    # Helper: run 1 prompt/span under a method, tracking per-step top1/top2 logit margins!
    # Mirrors stage4_niah_ruler_isoindex.py verbatim (L_pre multiple of 4, model.model prefill, tail decode).
    def _run_instrumented_gen(prompt_ids: torch.Tensor, mname: str, max_new: int):
        kv_fmt, is_iso, lsb, _ = method_spec(mname)
        L_pre = ((len(prompt_ids) - 1) // GROUP_SIZE) * GROUP_SIZE
        tail_prompt = prompt_ids[L_pre:]
        max_trial_len = ((len(prompt_ids) + max_new + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        max_G_tr = max_trial_len // GROUP_SIZE
        max_bg_tr = min(CHUNK_SIZE * max_G_tr, max(max_G_tr, 25 * 1024 * 1024))
        ws_pref = {
            di: ii.IsoIndexWorkspace(
                CHUNK_SIZE, max_G_tr, lsb, torch.device(f"cuda:{di}"),
                max_batch_groups=max_bg_tr, allocate_selected_positions=False,
            )
            for di in devs_used
        } if is_iso else {}
        ws_dec = {
            di: ii.IsoIndexWorkspace(1, max_G_tr, lsb, torch.device(f"cuda:{di}"))
            for di in devs_used
        } if is_iso else {}

        cache = make_hybrid_cache(
            model, full_layers,
            lambda li: NativeQSAMethodLayer(
                li, mname, max_trial_len, layer_devs[li], pd_decls[layer_devs[li].index],
                None if is_iso else plans[(layer_devs[li].index, kv_fmt)],
                gauges[li] if is_iso else None,
                ws_pref.get(layer_devs[li].index), ws_dec.get(layer_devs[li].index),
                qw_map[li], kw_map[li],
                rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                rms_eps, record_pack_events=False,
            ),
        )

        # 1. Chunked prefill (model.model avoids allocating [1, 4096, vocab] logits!)
        for s in range(0, L_pre, CHUNK_SIZE):
            e = min(s + CHUNK_SIZE, L_pre)
            inp = prompt_ids[s:e].unsqueeze(0).to(in_dev)
            cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
            _ = model.model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)

        # 2. Decode last 1..4 prompt tokens
        pos_cur = L_pre
        logits = None
        for t_id in tail_prompt.tolist():
            inp = torch.tensor([[t_id]], device=in_dev, dtype=torch.long)
            cpos = torch.tensor([pos_cur], device=in_dev, dtype=torch.long)
            out = model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)
            logits = out.logits[:, 0, :]
            pos_cur += 1

        eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

        step_info = []
        gen_ids = []
        for step in range(max_new):
            top2_v, top2_i = torch.topk(logits[0].float(), 2)
            tok_id = int(top2_i[0].item())
            margin = float((top2_v[0] - top2_v[1]).item())
            step_info.append({
                "step": step,
                "top1_id": tok_id,
                "top2_id": int(top2_i[1].item()),
                "top1_tok": tok.decode([tok_id]),
                "top2_tok": tok.decode([int(top2_i[1].item())]),
                "margin": round(margin, 4),
            })
            gen_ids.append(tok_id)
            if tok_id in eos_ids or step == max_new - 1:
                break
            out = model(
                input_ids=torch.tensor([[tok_id]], device=in_dev, dtype=torch.long),
                attention_mask=DENSE_ATTN_MASK, cache=cache,
                cache_position=torch.tensor([pos_cur], device=in_dev, dtype=torch.long),
                use_cache=True,
            )
            logits = out.logits[:, 0, :]
            pos_cur += 1

        txt = tok.decode(gen_ids, skip_special_tokens=True)
        del cache, ws_pref, ws_dec
        gc.collect()
        torch.cuda.empty_cache()
        return txt, gen_ids, step_info

    # Trace 32K ruler_vt seed=5 (exact 6th trial haystack slice [5*32768 : 6*32768 + 2048] from Stage 4!)
    print("  Tracing 32K ruler_vt seed=5 divergence & logit margin across methods...", flush=True)
    haystack = load_reverse_govreport_tokens(tok, 6 * 32768 + 4096, start_doc_from_end=0)
    trial_hay_s5 = haystack[5 * 32768 : 6 * 32768 + 2048]
    prompt_s5, spec_s5, max_new_s5 = build_task_prompt(tok, trial_hay_s5, "ruler_vt", 32768, seed=5)
    traces = {}
    for mn in ["qsa_nvfp4", "iso_fast_nvfp4", "iso_bal_nvfp4", "iso_acc_nvfp4"]:
        txt, gids, sinfo = _run_instrumented_gen(prompt_s5, mn, max_new_s5)
        hits = score_output(txt, spec_s5)
        traces[mn] = {"hits": hits, "total": len(spec_s5), "n_tokens": len(gids), "gen_preview": txt[:300], "steps": sinfo}
        print(f"    32K ruler_vt s=5 {mn:16s}: hits={hits}/{len(spec_s5)} len={len(gids)}", flush=True)

    # Find exact first divergence step vs qsa_nvfp4 for each IsoIndex method
    div_summary = {}
    ref_steps = traces["qsa_nvfp4"]["steps"]
    for mn in ["iso_fast_nvfp4", "iso_bal_nvfp4", "iso_acc_nvfp4"]:
        cur_steps = traces[mn]["steps"]
        first_div = None
        for idx_s in range(min(len(ref_steps), len(cur_steps))):
            if ref_steps[idx_s]["top1_id"] != cur_steps[idx_s]["top1_id"]:
                first_div = {
                    "step": idx_s,
                    "qsa_nvfp4_top1": ref_steps[idx_s]["top1_tok"],
                    "qsa_nvfp4_top2": ref_steps[idx_s]["top2_tok"],
                    "qsa_nvfp4_margin": ref_steps[idx_s]["margin"],
                    f"{mn}_top1": cur_steps[idx_s]["top1_tok"],
                    f"{mn}_top2": cur_steps[idx_s]["top2_tok"],
                    f"{mn}_margin": cur_steps[idx_s]["margin"],
                }
                break
        div_summary[mn] = {
            "hits": traces[mn]["hits"],
            "total": traces[mn]["total"],
            "first_divergence_vs_qsa_nvfp4": first_div,
        }
    forensics_out["ruler_vt_32k_seed5_trace"] = {
        "check_spec": spec_s5,
        "qsa_nvfp4_hits": traces["qsa_nvfp4"]["hits"],
        "divergences": div_summary,
    }

    # Measure exact per-layer max_N & Stage-1 Recall@512 across ALL 10 QSA layers on 32K ruler_vt seed=5
    # AND on 16K worst Stage 2 span (using NativeQSACaptureLayer on all 10 layers!)
    for li in full_layers:
        attn = model.model.layers[li].self_attn
        attn.forward = types.MethodType(_native_qsa_capture_forward, attn)

    def _measure_all10_layers_recall_and_maxN(toks_1d: torch.Tensor, tag: str) -> dict:
        L_aligned = (int(toks_1d.shape[0]) // GROUP_SIZE) * GROUP_SIZE
        toks_a = toks_1d[:L_aligned]
        # Sample 16 decode positions near the end
        q_pos_list = sorted([L_aligned - 1 - i * 4 for i in range(16)])
        c_all = run_doc(model, full_layers, toks_a, ALL_QSA_LAYERS, target_pos=q_pos_list, save_cal=False)
        max_G = L_aligned // GROUP_SIZE
        n_pages = (L_aligned + PAGE_SIZE - 1) // PAGE_SIZE
        bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).contiguous()
        grp_slots = torch.arange(max_G, device=DEV, dtype=torch.int32)
        seqlens = torch.tensor([L_aligned], device=DEV, dtype=torch.int32)

        per_m = {m: {"max_N_across_10L": 0, "n_gt_4096_layers": [], "mean_recall_512": [], "per_layer": {}} for m in ["iso_fast", "iso_bal", "iso_acc"]}
        for li in ALL_QSA_LAYERS:
            lc = c_all.layers[li]
            ck = lc.comp_k.to(DEV)
            iq = torch.stack(lc.saved_iq_post, dim=0).to(DEV)
            qp = torch.tensor(lc.saved_pos, device=DEV, dtype=torch.int64)
            Q = iq.shape[0]
            req_ids = torch.zeros((Q,), device=DEV, dtype=torch.int64)
            exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq.float(), ck.float())).sum(dim=1) * INV_SQRT128
            g_obj = gauges[li]
            for mn, lsb_b, zp in [("iso_fast", 2, 1.0), ("iso_bal", 4, 1.0), ("iso_acc", 4, 1.5)]:
                pl = ii.IsoIndexPagedPool(n_pages, lsb_b, DEV)
                ws = ii.IsoIndexWorkspace(Q, max_G, lsb_b, DEV)
                ii.pack_groups_cutedsl(pool=pl, ws=ws, gauge=g_obj, k_in=ck, slot_mapping=grp_slots, from_raw=False)
                ii.select_positions_cutedsl(
                    pool=pl, ws=ws, gauge=g_obj, index_query=iq,
                    comp_block_table=bt, query_positions=qp, sequence_lengths=seqlens,
                    request_ids=req_ids, z_param=zp, apply_norm_rope=False,
                )
                torch.cuda.synchronize(DEV)
                og = ws.out_group_ids[:Q].cpu()
                cnt = ws.counters[:Q].cpu()
                max_n_l = int(cnt[:, 1].max().item())
                recs = []
                for qi in range(Q):
                    gq = (int(qp[qi].item()) + 1) // GROUP_SIZE
                    _, ex_idx = torch.topk(exact_sc[qi, :gq], BUDGET_GROUPS)
                    recs.append(100.0 * len(set(og[qi].tolist()) & set(ex_idx.cpu().tolist())) / BUDGET_GROUPS)
                mean_r = sum(recs) / len(recs)
                per_m[mn]["max_N_across_10L"] = max(per_m[mn]["max_N_across_10L"], max_n_l)
                if max_n_l > 4096:
                    per_m[mn]["n_gt_4096_layers"].append(li)
                per_m[mn]["mean_recall_512"].append(mean_r)
                per_m[mn]["per_layer"][str(li)] = {"max_N": max_n_l, "recall_512_pct": round(mean_r, 4)}
                del pl, ws
            del ck, iq, qp, exact_sc
        del c_all
        gc.collect()
        torch.cuda.empty_cache()
        for mn in per_m:
            per_m[mn]["mean_recall_512_pct"] = round(sum(per_m[mn]["mean_recall_512"]) / len(per_m[mn]["mean_recall_512"]), 4)
            del per_m[mn]["mean_recall_512"]
        print(
            f"  [10L Forensics {tag}] "
            + " | ".join(f"{mn}: maxN={per_m[mn]['max_N_across_10L']} (N>4096 L={per_m[mn]['n_gt_4096_layers']}), Rec@512={per_m[mn]['mean_recall_512_pct']:.2f}%" for mn in ["iso_fast", "iso_bal", "iso_acc"]),
            flush=True,
        )
        return per_m

    forensics_out["all10_layers_32k_ruler_vt_seed5"] = _measure_all10_layers_recall_and_maxN(prompt_s5, "32K_ruler_vt_s5")

    # Also instrument Stage 2's 16K worst IsoAcc span (span 3 in fresh Stage 2)
    # Offset in Stage 2: 8K has 6 spans (6 * (8192+64)), then 16K span i is at + i * (16384+64)
    off_16k_s3 = START_OFFSET + 6 * (8192 + DEC_STEPS) + (s2_worst_16k["span_idx"] if s2_worst_16k else 0) * (16384 + DEC_STEPS)
    toks_16k = load_disjoint_tokens(tok, 16384, off_16k_s3)
    forensics_out["all10_layers_16k_worst_isoacc_span"] = _measure_all10_layers_recall_and_maxN(toks_16k, f"16K_span_off{off_16k_s3}")

    del model, plans, pd_decls, rope_tables, gauges
    gc.collect()
    torch.cuda.empty_cache()
    return forensics_out


# =============================================================================
# Part 1.3: Apples-to-Apples Scorer-Kernels-Only Timing at Locked 2200 MHz
# =============================================================================
@torch.no_grad()
def run_scorer_only_timing(data_dir: str, gov_dir: str, gauge_path: str, clock_mhz: int = 2200) -> dict:
    print(f"\n=== Part 1.3: Apples-to-Apples Scorer-Kernels-Only Timing (clock={clock_mhz} MHz, 256 MiB L2 flush) ===", flush=True)
    phys_gpus = physical_gpu_indices()
    if clock_mhz > 0:
        lock_gpu_clocks(clock_mhz, phys_gpus)
    try:
        presoak_gpus(30.0)
        tel_pre = query_gpu_telemetry(phys_gpus[0])
        mon = TelemetryMonitor(phys_gpus, interval_s=0.5)
        mon.start()

        meta = torch.load(os.path.join(data_dir, "layer_meta.pt"), map_location="cpu", weights_only=False)
        gauges = load_gauges(gauge_path, DEV)
        inv_freq = meta["inv_freq"]
        attn_scaling = float(meta["attention_scaling"])
        eps = float(meta["rms_norm_eps"])
        rope_cos, rope_sin = build_qsa_rope_tables(inv_freq, 262144 + 64, DEV, attn_scaling)

        dev_idx = DEV.index or 0
        k_p1, k_th, k_flt, _ = ii._get_select_common_kernels(dev_idx)
        k_ref_2 = ii._get_refine_kernel(dev_idx, 2)
        k_ref_4 = ii._get_refine_kernel(dev_idx, 4)
        sm_cnt = ii._get_sm_count(dev_idx)

        def _bench_cfg(ddir: str, cfg_lengths: list[int], label: str) -> dict:
            B = len(cfg_lengths)
            max_seq = max(cfg_lengths)
            max_G = max_seq // GROUP_SIZE
            tot_pages = sum(L // PAGE_SIZE for L in cfg_lengths)
            table_stride = max_seq // PAGE_SIZE
            ctas_p1 = min((max_G + 63) // 64, max(1, (6 * sm_cnt) // B))
            ctas_flt = min((max_G + 255) // 256, max(1, (6 * sm_cnt) // B))
            ctas_ref = max(1, (8 * sm_cnt) // B)

            keys_collect = [
                "b12x_score_triton_bf16", "b12x_score_bf16_cute", "b12x_score_fp8",
                "iso_fast_scorer_only", "iso_bal_scorer_only", "iso_acc_scorer_only",
                "iso_fast_full_s1", "iso_bal_full_s1", "iso_acc_full_s1",
            ]
            per_layer = {k: [] for k in keys_collect}

            for li in SAMPLE_LAYERS:
                items = _load_batch_streams(ddir, cfg_lengths, li)
                g_obj = gauges[li]
                qw = meta[li]["q_layernorm_weight"].to(DEV).float().contiguous()
                kw = meta[li]["k_layernorm_weight"].to(DEV).float().contiguous()

                gen = torch.Generator(device=DEV).manual_seed(7777 + li * 31 + B)
                perm = torch.randperm(tot_pages, generator=gen, device=DEV, dtype=torch.int32)
                bt = torch.zeros((B, table_stride), device=DEV, dtype=torch.int32)
                ck_bf16 = torch.empty((tot_pages, COMP_PAGE_SIZE, 128), device=DEV, dtype=torch.bfloat16)
                iq_raw = torch.empty((B, 4, 128), device=DEV, dtype=torch.bfloat16)
                iq_post = torch.empty((B, 4, 128), device=DEV, dtype=torch.bfloat16)
                q_pos_l, seq_l = [], []

                pool_2 = ii.IsoIndexPagedPool(tot_pages, 2, DEV)
                pool_4 = ii.IsoIndexPagedPool(tot_pages, 4, DEV)
                ws_2 = ii.IsoIndexWorkspace(B, max_G, 2, DEV)
                ws_4 = ii.IsoIndexWorkspace(B, max_G, 4, DEV)

                p_cur = 0
                for b, (L, d, qi) in enumerate(items):
                    np_b = L // PAGE_SIZE
                    pages_b = perm[p_cur : p_cur + np_b]
                    bt[b, :np_b] = pages_b
                    p_cur += np_b
                    ckb = d["compressed_k"].to(DEV)
                    ck_bf16[pages_b] = ckb.view(np_b, COMP_PAGE_SIZE, 128)
                    grp_slots = (pages_b[:, None] * COMP_PAGE_SIZE + torch.arange(COMP_PAGE_SIZE, device=DEV, dtype=torch.int32)[None, :]).reshape(-1)
                    ii.pack_groups_cutedsl(pool=pool_2, ws=ws_2, gauge=g_obj, k_in=ckb, slot_mapping=grp_slots, from_raw=False)
                    ii.pack_groups_cutedsl(pool=pool_4, ws=ws_4, gauge=g_obj, k_in=ckb, slot_mapping=grp_slots, from_raw=False)
                    pos = int(d["q_pos"][qi].item())
                    q_pos_l.append(pos)
                    seq_l.append(pos + 1)
                    iq_raw[b].copy_(d["iq_raw"][qi])
                    iq_post[b].copy_(d["iq_post"][qi])
                    del ckb

                req_ids = torch.arange(B, device=DEV, dtype=torch.int64)
                q_pos_t = torch.tensor(q_pos_l, device=DEV, dtype=torch.int64)
                seqlens_t = torch.tensor(seq_l, device=DEV, dtype=torch.int32)
                elig_tmp = (seqlens_t // GROUP_SIZE).to(torch.int32).contiguous()
                merge_tmp = elig_tmp.clone()

                caps_ref = qsa.Caps(
                    device=DEV, max_batch=B, max_raw_state_slots=B, max_q_rows=B,
                    max_seq_len=max_seq, num_main_cache_pages=tot_pages, num_compressed_cache_pages=tot_pages,
                    main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
                    q_heads=16, kv_heads=2, head_dim=256,
                    index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
                    compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=eps,
                    kv_format="nvfp4_4o6kv", attention_splits=16,
                )

                # b12x scorer-only probes (default bounded=False!)
                sc_tri = torch.empty((B, max_G), device=DEV, dtype=torch.float32)
                sc_bf16 = torch.empty((B, max_G), device=DEV, dtype=torch.float32)
                sc_fp8 = torch.empty((B, max_G), device=DEV, dtype=torch.float32)
                iq_sc = (iq_post.abs().amax() / 448.0).float().clamp(min=1e-6)
                ck_sc = (ck_bf16.abs().amax() / 448.0).float().clamp(min=1e-6)
                iq_fp8 = (iq_post.float() / iq_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                ck_fp8 = (ck_bf16.float() / ck_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

                comp_bf16 = qsa.compile_score_representatives(
                    prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                    compressed_cache=ck_bf16, compressed_block_table=bt, scores=sc_bf16,
                    eligible_counts=elig_tmp, merge_lengths=merge_tmp, caps=caps_ref, bounded=False,
                )
                comp_fp8 = qsa.compile_score_representatives(
                    prepared_query=iq_fp8, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                    compressed_cache=ck_fp8, compressed_block_table=bt, scores=sc_fp8,
                    eligible_counts=elig_tmp, merge_lengths=merge_tmp, caps=caps_ref, bounded=False,
                )

                # Pre-run IsoIndex Prep ONCE outside timed scorer-only graph so q_tilde/q_fp8/q_meta are ready!
                ws_2_sc = ii.IsoIndexWorkspace(B, max_G, 2, DEV)
                ws_4b_sc = ii.IsoIndexWorkspace(B, max_G, 4, DEV)
                ws_4a_sc = ii.IsoIndexWorkspace(B, max_G, 4, DEV)
                for pl_c, ws_c, zp_c in [(pool_2, ws_2_sc, 1.0), (pool_4, ws_4b_sc, 1.0), (pool_4, ws_4a_sc, 1.5)]:
                    ii.select_positions_cutedsl(
                        pool=pl_c, ws=ws_c, gauge=g_obj, index_query=iq_post,
                        comp_block_table=bt, query_positions=q_pos_t, sequence_lengths=seqlens_t,
                        request_ids=req_ids, z_param=zp_c, apply_norm_rope=False,
                    )
                torch.cuda.synchronize(DEV)

                def _make_iso_scorer_only(pl_c, ws_c, k_ref_c, zp_c):
                    def _fn():
                        ws_c.hist_L.zero_()
                        ws_c.hist_U.zero_()
                        ws_c.counters.zero_()
                        st = ii.current_cuda_stream()
                        k_p1(
                            (
                                ii._ptr(ws_c.q_fp8_u32, ii.Uint32),
                                ii._ptr(ws_c.q_meta, ii.Float32),
                                ii._ptr(pl_c.msb_u32, ii.Uint32),
                                ii._ptr(pl_c.scale_s2, ii.Float16),
                                ii._ptr(bt, ii.Int32),
                                ii._ptr(req_ids, ii.Int64),
                                ii._ptr(q_pos_t, ii.Int64),
                                ii._ptr(seqlens_t, ii.Int32),
                                ii._ptr(ws_c.lu_scratch, ii.Uint32),
                                ii._ptr(ws_c.hist_L, ii.Int32),
                                ii._ptr(ws_c.hist_U, ii.Int32),
                            ),
                            ii.Int32(B), ii.Int64(max_G), ii.Int64(table_stride),
                            ii.Int32(ctas_p1), ii.Float32(zp_c), st,
                        )
                        k_th(
                            (ii._ptr(ws_c.hist_L, ii.Int32), ii._ptr(ws_c.hist_U, ii.Int32), ii._ptr(ws_c.thresh, ii.Float32)),
                            ii.Int32(B), st,
                        )
                        k_flt(
                            (
                                ii._ptr(ws_c.lu_scratch, ii.Uint32),
                                ii._ptr(ws_c.thresh, ii.Float32),
                                ii._ptr(req_ids, ii.Int64),
                                ii._ptr(q_pos_t, ii.Int64),
                                ii._ptr(seqlens_t, ii.Int32),
                                ii._ptr(ws_c.surv_ids, ii.Int32),
                                ii._ptr(ws_c.cand_ids, ii.Int32),
                                ii._ptr(ws_c.cand_scores, ii.Float32),
                                ii._ptr(ws_c.counters, ii.Int32),
                            ),
                            ii.Int32(B), ii.Int64(max_G), ii.Int32(max_G), ii.Int32(ctas_flt), st,
                        )
                        k_ref_c(
                            (
                                ii._ptr(ws_c.surv_ids, ii.Int32),
                                ii._ptr(ws_c.counters, ii.Int32),
                                ii._ptr(ws_c.q_tilde, ii.Float32),
                                ii._ptr(ws_c.q_meta, ii.Float32),
                                ii._ptr(ws_c.lut, ii.Float32),
                                ii._ptr(pl_c.msb_u32, ii.Uint32),
                                ii._ptr(pl_c.lsb_u32, ii.Uint32),
                                ii._ptr(pl_c.scale_s2, ii.Float16),
                                ii._ptr(bt, ii.Int32),
                                ii._ptr(req_ids, ii.Int64),
                                ii._ptr(ws_c.cand_ids, ii.Int32),
                                ii._ptr(ws_c.cand_scores, ii.Float32),
                            ),
                            ii.Int32(B), ii.Int64(table_stride), ii.Int32(max_G), ii.Int32(ctas_ref), st,
                        )
                    return _fn

                graphs = {
                    "b12x_score_triton_bf16": capture_graph(lambda: qsa_kernels.launch_score_representatives_tiled(
                        prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                        compressed_cache=ck_bf16, compressed_block_table=bt, scores=sc_tri,
                        eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_G, caps=caps_ref,
                    )),
                    "b12x_score_bf16_cute": capture_graph(lambda: qsa.launch_score_representatives(
                        prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                        compressed_cache=ck_bf16, compressed_block_table=bt, scores=sc_bf16,
                        eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_G,
                        caps=caps_ref, bounded=False, _prepared=comp_bf16,
                    )),
                    "b12x_score_fp8": capture_graph(lambda: qsa.launch_score_representatives(
                        prepared_query=iq_fp8, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                        compressed_cache=ck_fp8, compressed_block_table=bt, scores=sc_fp8,
                        eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_G,
                        caps=caps_ref, bounded=False, _prepared=comp_fp8,
                    )),
                    "iso_fast_scorer_only": capture_graph(_make_iso_scorer_only(pool_2, ws_2_sc, k_ref_2, 1.0)),
                    "iso_bal_scorer_only":  capture_graph(_make_iso_scorer_only(pool_4, ws_4b_sc, k_ref_4, 1.0)),
                    "iso_acc_scorer_only":  capture_graph(_make_iso_scorer_only(pool_4, ws_4a_sc, k_ref_4, 1.5)),
                    "iso_fast_full_s1": capture_graph(lambda: ii.select_positions_cutedsl(
                        pool=pool_2, ws=ws_2, gauge=g_obj, index_query=iq_post,
                        comp_block_table=bt, query_positions=q_pos_t, sequence_lengths=seqlens_t,
                        request_ids=req_ids, z_param=1.0, apply_norm_rope=False,
                    )),
                    "iso_bal_full_s1": capture_graph(lambda: ii.select_positions_cutedsl(
                        pool=pool_4, ws=ws_4, gauge=g_obj, index_query=iq_post,
                        comp_block_table=bt, query_positions=q_pos_t, sequence_lengths=seqlens_t,
                        request_ids=req_ids, z_param=1.0, apply_norm_rope=False,
                    )),
                    "iso_acc_full_s1": capture_graph(lambda: ii.select_positions_cutedsl(
                        pool=pool_4, ws=ws_4, gauge=g_obj, index_query=iq_post,
                        comp_block_table=bt, query_positions=q_pos_t, sequence_lengths=seqlens_t,
                        request_ids=req_ids, z_param=1.5, apply_norm_rope=False,
                    )),
                }
                res_l = time_graphs_interleaved_l2flush(graphs, warmup=10, iters=40, use_trimmed_mean=True)
                for k in keys_collect:
                    per_layer[k].append(res_l[k])

                del graphs, pool_2, pool_4, ws_2, ws_4, ws_2_sc, ws_4b_sc, ws_4a_sc
                del ck_bf16, ck_fp8, iq_fp8, sc_tri, sc_bf16, sc_fp8, comp_bf16, comp_fp8
                torch.cuda.empty_cache()

            out_c = {k: round(sum(v) / len(v), 3) for k, v in per_layer.items()}
            out_c["speedup_iso_bal_scorer_vs_fp8_scorer"] = round(out_c["b12x_score_fp8"] / out_c["iso_bal_scorer_only"], 3)
            out_c["speedup_iso_fast_scorer_vs_fp8_scorer"] = round(out_c["b12x_score_fp8"] / out_c["iso_fast_scorer_only"], 3)
            out_c["speedup_iso_bal_scorer_vs_bf16_triton"] = round(out_c["b12x_score_triton_bf16"] / out_c["iso_bal_scorer_only"], 3)
            print(
                f"  [{label:14s}] b12x_BF16={out_c['b12x_score_triton_bf16']:6.2f}us | b12x_FP8={out_c['b12x_score_fp8']:6.2f}us | "
                f"IsoFast_sc={out_c['iso_fast_scorer_only']:6.2f}us | IsoBal_sc={out_c['iso_bal_scorer_only']:6.2f}us "
                f"({out_c['speedup_iso_bal_scorer_vs_fp8_scorer']:.2f}x vs FP8, {out_c['speedup_iso_bal_scorer_vs_bf16_triton']:.2f}x vs BF16)",
                flush=True,
            )
            return out_c

        uniform = {}
        for L in LENGTHS:
            for B in BATCHES:
                lbl = f"L{L // 1024}K_B{B}"
                uniform[lbl] = _bench_cfg(data_dir, [L] * B, lbl)

        ragged = _bench_cfg(data_dir, RAGGED_B8, "Ragged_B8")
        gov = {}
        for L in (131072, 262144):
            lbl = f"Gov_L{L // 1024}K_B16"
            gov[lbl] = _bench_cfg(gov_dir, [L] * 16, lbl)

        in_run_tel = mon.stop()
        return {
            "clock_lock_mhz": clock_mhz,
            "physical_gpu_index": phys_gpus[0],
            "telemetry_post_soak": tel_pre,
            "in_run_telemetry": in_run_tel,
            "scope_note": (
                "IsoIndex scorer-only = zero(hist_L, hist_U, counters) + Pass1 + HistThresh + Filter + BalancedRefine "
                "(excluding CommitAndPrep and TopK512Expand), interleaved with b12x scorer-only probes (bounded=False)."
            ),
            "uniform": uniform,
            "ragged_b8": ragged,
            "cross_domain_govreport": gov,
        }
    finally:
        if clock_mhz > 0:
            reset_gpu_clocks(phys_gpus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--gov-dir", default=DEFAULT_GOV_DIR)
    ap.add_argument("--cal-cache", default=DEFAULT_CAL_CACHE)
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--clock-mhz", type=int, default=2200)
    ap.add_argument("--skip-40l", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    res = {"model": DEFAULT_MODEL}

    res["part1_1a_n_gt_4096_audit"] = run_n_gt_4096_boundary_audit()
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)

    res["part1_2_selection_fidelity"] = run_direct_selection_fidelity(args.data_dir, args.gov_dir, args.gauge_path)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)

    if not args.skip_40l:
        res["part1_1b_outlier_forensics"] = run_targeted_40l_forensics_and_cal_capture(args.gauge_path, args.cal_cache)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)

    res["part1_3_scorer_only_timing"] = run_scorer_only_timing(args.data_dir, args.gov_dir, args.gauge_path, args.clock_mhz)
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSTAGE 5 FORENSICS + RECALL + SCORER-ONLY TIMING COMPLETE in {res['elapsed_s']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
