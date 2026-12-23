"""
Stage 2 (Qwen4-35B-A3B Native-QSA — Table 1: 100% Per-Method End-to-End 40-Layer Accuracy).

ZERO SHARED BF16 PREFILL CRUTCH!
Every single method runs COMPLETELY INDEPENDENTLY from token 0 through ALL 40 layers
(30 GDN+PLE recurrent layers + 10 full-attention QSA layers):
  1. Per-method chunked prefill (4096-tok chunks) writing directly into THAT method's quantized
     main KV cache + indexer cache and executing real Blackwell CuTeDSL `b12x` sparse paged GQA
     (`direct=True`) + target indexer from token 0 to L_pre!
  2. Live 64-token teacher-forced decode (scoring 63 transitions) including real online
     ring-commit + closing-group compress/pack every 4th token!
  3. Evaluated on strictly unseen 100% pure GovReport spans (offset >= 2,500,000, cross-domain
     from MultiHopRAG calibration gauges at offset 0..64K!).

Saves results to `results/qwen4_35b_a3b_isoindex_stage2_accuracy.json`.
"""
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
import torch.nn.functional as F
import isoindex_cutedsl as ii  # MUST import before b12x so /home/repne/flashinfer is prepended to sys.path!
from b12x.attention import paged_decode, qsa
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    COMP_PAGE_SIZE,
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    PREFILL_Q_BLK,
    NativeQSAMethodLayer,
    build_qsa_rope_tables,
    load_disjoint_tokens_with_provenance,
    load_gauges,
    load_qwen4_model,
    make_hybrid_cache,
    method_spec,
    native_qsa_e2e_forward,
)

CHUNK_SIZE = 4096
DEC_STEPS = 64
START_OFFSET = 2_500_000
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage2_accuracy.json"

# 100% per-method end-to-end prefill + 64-tok decode spans across 8K..256K (bumped for tighter MoE error bars!)
EVAL_PLAN = [
    (8192,   6),
    (16384,  6),
    (32768,  6),
    (65536,  5),
    (131072, 5),
    (262144, 4),
]

METHODS = [
    "qsa_bf16",
    "qsa_fp8",
    "qsa_nvfp4",
    "iso_fast_bf16",
    "iso_bal_bf16",
    "iso_acc_bf16",
    "iso_fast_nvfp4",
    "iso_bal_nvfp4",
    "iso_acc_nvfp4",
]


def prepare_b12x_qsa_plans(devs_used, max_seq, rope_tables, rms_eps):
    plans = {}
    pd_decls = {}
    max_pages = (max_seq + PAGE_SIZE - 1) // PAGE_SIZE
    for di in devs_used:
        dev = torch.device(f"cuda:{di}")
        rc, rs = rope_tables[di]
        pd_decls[di] = {}
        with torch.cuda.device(dev), PreparationSession(device=dev, autotune=False) as sess:
            for kv_fmt in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"):
                pd_caps = paged_decode.Caps(
                    device=dev, num_q_heads=16, num_kv_heads=2, head_dim_qk=256, head_dim_vo=256,
                    page_size=PAGE_SIZE, max_batch=1, max_q_per_req=1, kv_dtype=kv_fmt,
                    window_left=-1, causal=True, has_sinks=False,
                )
                pd_decl = paged_decode.plan(pd_caps)
                sess.prepare((pd_decl.request(name=f"s2_pd_{kv_fmt}_d{di}", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
                pd_decls[di][kv_fmt] = pd_decl

            for kv_fmt in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"):
                caps = qsa.Caps(
                    device=dev, max_batch=1, max_raw_state_slots=1, max_q_rows=1,
                    max_seq_len=max_seq,
                    num_main_cache_pages=max_pages, num_compressed_cache_pages=max_pages,
                    main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
                    q_heads=16, kv_heads=2, head_dim=256,
                    index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
                    compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=rms_eps,
                    kv_format=kv_fmt, attention_splits=16,
                )
                decl = qsa.plan(caps)
                req = caps.cache_requirements
                is_fp4 = kv_fmt == "nvfp4_4o6kv"
                is_fp8 = kv_fmt == "float8_e4m3fn"

                def _make_prep(caps=caps, req=req, is_fp4=is_fp4, is_fp8=is_fp8, dev=dev, rc=rc, rs=rs):
                    def _prep(state):
                        spec = state.scratch_specs()[0]
                        sc = torch.empty(spec.shape, dtype=spec.dtype, device=dev)
                        mk = torch.zeros((1, *req.main_k_page_shape), dtype=caps.kv_dtype, device=dev)
                        mv = torch.zeros((1, *req.main_v_page_shape), dtype=caps.kv_dtype, device=dev)
                        mks = torch.zeros((1, *req.main_k_scale_page_shape), dtype=torch.uint8, device=dev) if is_fp4 else None
                        mvs = torch.zeros((1, *req.main_v_scale_page_shape), dtype=torch.uint8, device=dev) if is_fp4 else None
                        kd = torch.ones((1,), dtype=torch.float32, device=dev) if is_fp8 else None
                        vd = torch.ones((1,), dtype=torch.float32, device=dev) if is_fp8 else None
                        mbt = torch.full((1, caps.main_table_width), -1, dtype=torch.int32, device=dev)
                        ck = torch.zeros((1, *req.compressed_page_shape), dtype=torch.bfloat16, device=dev)
                        cbt = torch.full((1, caps.compressed_table_width), -1, dtype=torch.int32, device=dev)
                        rkr = torch.zeros((1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=dev)
                        rlp = torch.full((1, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=dev)
                        rrp = torch.zeros((1, *req.raw_rope_positions_shape), dtype=torch.int64, device=dev)
                        ris = torch.full((1,), -1, dtype=torch.int64, device=dev)
                        rsids = torch.zeros((1,), dtype=torch.int64, device=dev)
                        qw = torch.zeros((128,), dtype=torch.float32, device=dev)
                        kw = torch.zeros((128,), dtype=torch.float32, device=dev)
                        out = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=dev)
                        sel = torch.full((1, caps.selection_width), -1, dtype=torch.int32, device=dev)
                        b = state.bind_for_preparation(
                            scratch=sc, main_k_cache=mk, main_v_cache=mv, k_descale=kd, v_descale=vd,
                            main_k_scales=mks, main_v_scales=mvs, main_block_table=mbt,
                            compressed_k_cache=ck, compressed_block_table=cbt,
                            raw_k_ring=rkr, raw_logical_positions=rlp, raw_rope_positions=rrp,
                            raw_interval_start_positions=ris, raw_state_slot_ids=rsids,
                            index_q_norm_weight=qw, index_k_norm_weight=kw,
                            rope_cos=rc[:max_seq].contiguous(), rope_sin=rs[:max_seq].contiguous(),
                            output=out, selected_positions=sel,
                        )
                        dyn = dict(
                            query=torch.zeros((1, 16, 256), dtype=torch.bfloat16, device=dev),
                            index_query=torch.zeros((1, 4, 128), dtype=torch.bfloat16, device=dev),
                            raw_index_key=torch.zeros((1, 128), dtype=torch.bfloat16, device=dev),
                            request_ids=torch.full((1,), -1, dtype=torch.int64, device=dev),
                            query_positions=torch.full((1,), -1, dtype=torch.int64, device=dev),
                            rope_positions=torch.full((1, 1), -1, dtype=torch.int64, device=dev),
                            sequence_lengths=torch.zeros((1,), dtype=torch.int32, device=dev),
                            query_start_loc=torch.zeros((2,), dtype=torch.int32, device=dev),
                            num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=dev),
                            is_prefilling=torch.ones((1,), dtype=torch.bool, device=dev),
                        )
                        return PreparedCall(
                            run=lambda: state.run_for_preparation(b, **dyn),
                            owners=(sc, b, mk, mv, mks, mvs, kd, vd, mbt, ck, cbt, rkr, rlp, rrp, ris, rsids, qw, kw, out, sel, dyn),
                        )
                    return _prep

                sess.prepare((decl.request(name=f"s2_qsa_{kv_fmt}_d{di}", prepare_call=_make_prep()),))
                plans[(di, kv_fmt)] = (caps, decl)
    return plans, pd_decls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--lengths", type=int, nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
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

    plan = [p for p in EVAL_PLAN if args.lengths is None or p[0] in args.lengths]
    total_needed = sum((L + DEC_STEPS) * n for L, n in plan)
    all_toks, provenance = load_disjoint_tokens_with_provenance(tok, total_needed, START_OFFSET)
    in_dev = model.model.embed_tokens.weight.device

    results = {
        "model": DEFAULT_MODEL,
        "eval_mode": "100pct_per_method_e2e_chunked_prefill_plus_63tok_live_decode",
        "dec_steps": DEC_STEPS,
        "start_offset": START_OFFSET,
        "corpus_provenance": provenance,
        "by_length": {},
    }
    cursor = 0

    for L_pre, n_spans in plan:
        agg = {m: {"kl": [], "nll": [], "top1": []} for m in args.methods}
        for sp_i in range(n_spans):
            t0 = time.perf_counter()
            span_toks = all_toks[cursor : cursor + L_pre + DEC_STEPS]
            cursor += L_pre + DEC_STEPS
            pre_toks = span_toks[:L_pre]
            dec_toks = span_toks[L_pre:]
            targets = dec_toks[1:DEC_STEPS]
            ref_logits = None

            # Run EVERY method 100% independently from token 0 (ZERO shared BF16 prefill!)
            for method in args.methods:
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
                        qw_map[li], kw_map[li], rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                        rms_eps, record_pack_events=False,
                    ),
                )

                # 1. Per-method chunked prefill (4096-tok chunks)
                for s in range(0, L_pre, CHUNK_SIZE):
                    e = s + CHUNK_SIZE
                    inp = pre_toks[s:e].unsqueeze(0).to(in_dev)
                    cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
                    with torch.no_grad():
                        _ = model.model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)

                # 2. Live 64-token teacher-forced decode (score 63 transitions)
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

                agg[method]["kl"].append(kl)
                agg[method]["nll"].append(nll)
                agg[method]["top1"].append(top1)

                del cache, ws_pref, ws_dec
                gc.collect()
                for di in devs_used:
                    torch.cuda.empty_cache()

            print(f"  L={L_pre//1024:3d}K span {sp_i+1}/{n_spans} (all {len(args.methods)} methods E2E) done in {time.perf_counter() - t0:.1f}s", flush=True)

        row_summary = {}
        print(f"\n=== [L={L_pre//1024:3d}K, {n_spans} unseen spans x {DEC_STEPS-1} transitions, 100% Per-Method E2E] vs Native QSA-BF16 ===", flush=True)
        for m in args.methods:
            kls, nlls, t1s = agg[m]["kl"], agg[m]["nll"], agg[m]["top1"]
            n_s = len(kls)
            m_kl = sum(kls) / n_s
            m_nll = sum(nlls) / n_s
            m_ppl = math.exp(m_nll)
            m_t1 = sum(t1s) / n_s
            kl_std = math.sqrt(sum((x - m_kl) ** 2 for x in kls) / max(1, n_s - 1)) if n_s > 1 else 0.0
            nll_std = math.sqrt(sum((x - m_nll) ** 2 for x in nlls) / max(1, n_s - 1)) if n_s > 1 else 0.0
            row_summary[m] = {
                "kl": round(m_kl, 6), "kl_std": round(kl_std, 6), "kl_per_span": [round(x, 6) for x in kls],
                "ppl": round(m_ppl, 4), "nll": round(m_nll, 5), "nll_std": round(nll_std, 5),
                "nll_per_span": [round(x, 5) for x in nlls],
                "top1": round(m_t1, 4), "top1_per_span": [round(x, 4) for x in t1s],
                "n_spans": n_s,
            }
            print(f"  {m:16s} | KL={m_kl:.5f} (+/-{kl_std:.5f}) | PPL={m_ppl:7.4f} | Top1={m_t1*100:6.2f}%", flush=True)

        results["by_length"][str(L_pre)] = row_summary
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSTAGE 2 COMPLETE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
