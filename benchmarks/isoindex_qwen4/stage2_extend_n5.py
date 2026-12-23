"""
Stage 4 (Incremental Expansion of Stage-2 Live 40L Accuracy to n >= 5 Across ALL Lengths 8K..256K).

Existing `results/qwen4_35b_a3b_isoindex_stage2_accuracy.json` already has n = [6, 6, 6, 5, 5, 4]
(32 unseen GovReport spans over [2,500,000, 4,877,728)).
This script runs ONLY the +1 additional unseen pure-GovReport span at L = 262,144 starting at
strictly non-overlapping offset 4,877,728 ([4,877,728, 5,139,936)) across all 9 methods,
merges all n = [6, 6, 6, 5, 5, 5] (33 spans = 2,079 transitions) with exact ddof=1 SD, SE,
paired ΔKL ± SE vs qsa_nvfp4, ΔPPL ± SE, and Top-1 % ± SE, and saves to:
  `results/qwen4_35b_a3b_isoindex_stage2_accuracy_n5.json`
without modifying the original `stage2_accuracy.json`.
"""
from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F
import isoindex_cutedsl as ii  # MUST import before b12x!

from qwen4_isoindex_common import (
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    NativeQSAMethodLayer,
    build_qsa_rope_tables,
    load_disjoint_tokens_with_provenance,
    load_gauges,
    load_qwen4_model,
    make_hybrid_cache,
    method_spec,
    native_qsa_e2e_forward,
)
from stage2_accuracy_isoindex import (
    CHUNK_SIZE,
    DEC_STEPS,
    DEFAULT_GAUGE_PATH,
    METHODS,
    prepare_b12x_qsa_plans,
)

BASE_JSON = "results/qwen4_35b_a3b_isoindex_stage2_accuracy.json"
OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage2_accuracy_n5.json"


def _stats(vals: list[float]) -> tuple[float, float, float]:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / max(1, n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return m, sd, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-json", default=BASE_JSON)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--target-n", type=int, default=5)
    args = ap.parse_args()

    base = json.load(open(args.base_json))
    merged = copy.deepcopy(base)
    start_off = int(base["corpus_provenance"]["end_offset"])

    # Determine how many additional spans are needed per length to reach target_n
    add_plan = []
    for L_str in ["8192", "16384", "32768", "65536", "131072", "262144"]:
        cur_n = int(base["by_length"][L_str]["qsa_nvfp4"]["n_spans"])
        if cur_n < args.target_n:
            add_plan.append((int(L_str), args.target_n - cur_n))
    print(f"Incremental Stage-2 expansion plan (start_offset={start_off}): {add_plan}", flush=True)

    if add_plan:
        tok, model, full_layers = load_qwen4_model(DEFAULT_MODEL)
        for li in full_layers:
            model.model.layers[li].self_attn.forward = types.MethodType(
                native_qsa_e2e_forward, model.model.layers[li].self_attn
            )
        layer_devs = {li: model.model.layers[li].self_attn.q_proj.weight.device for li in full_layers}
        gauges = load_gauges(args.gauge_path, layer_devs)
        inv_freq = model.model.rotary_emb.inv_freq.detach().cpu()
        attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
        rms_eps = float(model.config.rms_norm_eps)
        devs_used = sorted({d.index for d in layer_devs.values()})
        max_seq = ((262144 + DEC_STEPS + 128 + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        rope_tables = {di: build_qsa_rope_tables(inv_freq, max_seq, torch.device(f"cuda:{di}"), attn_scaling) for di in devs_used}
        plans, pd_decls = prepare_b12x_qsa_plans(devs_used, max_seq, rope_tables, rms_eps)
        qw_map = {li: model.model.layers[li].self_attn.indexer.q_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
        kw_map = {li: model.model.layers[li].self_attn.indexer.k_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
        in_dev = model.model.embed_tokens.weight.device

        total_needed = sum((L + DEC_STEPS) * n for L, n in add_plan)
        add_toks, add_prov = load_disjoint_tokens_with_provenance(tok, total_needed, start_off)
        assert add_prov["multihoprag_tokens"] == 0, f"Expected 100% GovReport, got {add_prov}"
        cursor = 0

        for L_pre, n_add in add_plan:
            L_str = str(L_pre)
            for sp_i in range(n_add):
                t0 = time.perf_counter()
                span_toks = add_toks[cursor : cursor + L_pre + DEC_STEPS]
                cursor += L_pre + DEC_STEPS
                pre_toks = span_toks[:L_pre]
                dec_toks = span_toks[L_pre:]
                targets = dec_toks[1:DEC_STEPS]
                ref_logits = None

                for method in METHODS:
                    kv_fmt, is_iso, lsb, _ = method_spec(method)
                    max_span_len = ((L_pre + DEC_STEPS + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
                    max_G_sp = max_span_len // GROUP_SIZE
                    max_bg_sp = min(CHUNK_SIZE * max_G_sp, max(max_G_sp, 25 * 1024 * 1024))
                    ws_pref = {
                        di: ii.IsoIndexWorkspace(
                            CHUNK_SIZE, max_G_sp, lsb, torch.device(f"cuda:{di}"),
                            max_batch_groups=max_bg_sp, allocate_selected_positions=False,
                        )
                        for di in devs_used
                    } if is_iso else {}
                    ws_dec = {
                        di: ii.IsoIndexWorkspace(1, max_G_sp, lsb, torch.device(f"cuda:{di}"))
                        for di in devs_used
                    } if is_iso else {}

                    cache = make_hybrid_cache(
                        model, full_layers,
                        lambda li: NativeQSAMethodLayer(
                            li, method, max_span_len, layer_devs[li], pd_decls[layer_devs[li].index],
                            None if is_iso else plans[(layer_devs[li].index, kv_fmt)],
                            gauges[li] if is_iso else None,
                            ws_pref.get(layer_devs[li].index), ws_dec.get(layer_devs[li].index),
                            qw_map[li], kw_map[li],
                            rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                            rms_eps, record_pack_events=False,
                        ),
                    )
                    for s in range(0, L_pre, CHUNK_SIZE):
                        e = s + CHUNK_SIZE
                        inp = pre_toks[s:e].unsqueeze(0).to(in_dev)
                        cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
                        with torch.no_grad():
                            _ = model.model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)

                    logits_list = []
                    for step in range(DEC_STEPS - 1):
                        tok_in = dec_toks[step].view(1, 1).to(in_dev)
                        cpos = torch.tensor([L_pre + step], device=in_dev, dtype=torch.long)
                        with torch.no_grad():
                            out = model(input_ids=tok_in, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)
                        logits_list.append(out.logits[0, 0].float().cpu())

                    cur_logits = torch.stack(logits_list, dim=0)
                    nll = F.cross_entropy(cur_logits, targets, reduction="mean").item()
                    if method == "qsa_bf16":
                        ref_logits = cur_logits
                        kl = 0.0
                        top1 = 1.0
                    else:
                        p_ref = F.softmax(ref_logits, dim=-1)
                        log_p_ref = F.log_softmax(ref_logits, dim=-1)
                        log_p_cur = F.log_softmax(cur_logits, dim=-1)
                        kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean().item()
                        top1 = (cur_logits.argmax(dim=-1) == ref_logits.argmax(dim=-1)).float().mean().item()

                    entry = merged["by_length"][L_str][method]
                    entry["kl_per_span"].append(round(kl, 6))
                    entry["nll_per_span"].append(round(nll, 5))
                    entry["top1_per_span"].append(round(top1, 4))

                    del cache, ws_pref, ws_dec
                    gc.collect()
                    torch.cuda.empty_cache()

                print(f"  Added L={L_pre//1024}K span +{sp_i+1}/{n_add} in {time.perf_counter() - t0:.1f}s", flush=True)

        merged["corpus_provenance"] = {
            "start_offset": base["corpus_provenance"]["start_offset"],
            "end_offset": add_prov["end_offset"],
            "total_tokens": base["corpus_provenance"]["total_tokens"] + add_prov["total_tokens"],
            "multihoprag_tokens": 0,
            "govreport_tokens": base["corpus_provenance"]["govreport_tokens"] + add_prov["govreport_tokens"],
        }

    # Recompute exact ddof=1 SD, SE, paired ΔKL ± SE vs qsa_nvfp4, ΔPPL ± SE, and pooled 33-span stats
    pooled_kl = {m: [] for m in METHODS}
    pooled_nll = {m: [] for m in METHODS}
    pooled_t1 = {m: [] for m in METHODS}
    for L_str in ["8192", "16384", "32768", "65536", "131072", "262144"]:
        qn_kls = merged["by_length"][L_str]["qsa_nvfp4"]["kl_per_span"]
        bf_nlls = merged["by_length"][L_str]["qsa_bf16"]["nll_per_span"]
        for m in METHODS:
            e = merged["by_length"][L_str][m]
            kls, nlls, t1s = e["kl_per_span"], e["nll_per_span"], e["top1_per_span"]
            pooled_kl[m].extend(kls)
            pooled_nll[m].extend(nlls)
            pooled_t1[m].extend(t1s)
            m_kl, sd_kl, se_kl = _stats(kls)
            m_nll, sd_nll, se_nll = _stats(nlls)
            m_t1, sd_t1, se_t1 = _stats(t1s)
            dkl_vs_nvfp4 = [a - b for a, b in zip(kls, qn_kls)]
            m_dkl, sd_dkl, se_dkl = _stats(dkl_vs_nvfp4)
            dppl_per_span = [math.exp(a) - math.exp(b) for a, b in zip(nlls, bf_nlls)]
            m_dppl, sd_dppl, se_dppl = _stats(dppl_per_span)
            e.update({
                "kl": round(m_kl, 6), "kl_std": round(sd_kl, 6), "kl_se": round(se_kl, 6),
                "paired_dkl_vs_qsa_nvfp4": round(m_dkl, 6), "paired_dkl_se": round(se_dkl, 6),
                "ppl": round(math.exp(m_nll), 4),
                "nll": round(m_nll, 5), "nll_std": round(sd_nll, 5), "nll_se": round(se_nll, 5),
                "dppl_mean_per_span": round(m_dppl, 4), "dppl_se": round(se_dppl, 4),
                "top1": round(m_t1, 4), "top1_std": round(sd_t1, 4), "top1_se": round(se_t1, 4),
                "n_spans": len(kls),
            })

    merged["pooled_all_spans"] = {}
    qn_all = pooled_kl["qsa_nvfp4"]
    for m in METHODS:
        m_kl, sd_kl, se_kl = _stats(pooled_kl[m])
        m_nll, sd_nll, se_nll = _stats(pooled_nll[m])
        m_t1, sd_t1, se_t1 = _stats(pooled_t1[m])
        diffs = [a - b for a, b in zip(pooled_kl[m], qn_all)]
        md, sdd, sed = _stats(diffs)
        t_stat = (md / sed) if sed > 1e-12 else 0.0
        merged["pooled_all_spans"][m] = {
            "n_spans": len(pooled_kl[m]),
            "n_transitions": len(pooled_kl[m]) * (DEC_STEPS - 1),
            "kl": round(m_kl, 6), "kl_std": round(sd_kl, 6), "kl_se": round(se_kl, 6),
            "paired_dkl_vs_qsa_nvfp4": round(md, 6), "paired_dkl_se": round(sed, 6), "paired_t_vs_qsa_nvfp4": round(t_stat, 3),
            "ppl": round(math.exp(m_nll), 4), "nll": round(m_nll, 5),
            "top1": round(m_t1, 4), "top1_se": round(se_t1, 4),
        }

    with open(args.out_json, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nSTAGE 2 n>=5 MERGED COMPLETE -> {args.out_json}", flush=True)
    for m in METHODS:
        p = merged["pooled_all_spans"][m]
        print(f"  POOLED (n={p['n_spans']}) {m:15s}: KL={p['kl']:.5f}±{p['kl_se']:.5f} (Δnvfp4={p['paired_dkl_vs_qsa_nvfp4']:+.5f}±{p['paired_dkl_se']:.5f}, t={p['paired_t_vs_qsa_nvfp4']:+.2f}) | PPL={p['ppl']:.4f} | Top1={p['top1']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
