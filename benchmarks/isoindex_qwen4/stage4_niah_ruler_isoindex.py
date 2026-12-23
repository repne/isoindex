"""
Stage 4 (Qwen4-35B-A3B Native-QSA — 100% Per-Method End-to-End Free-Running NIAH & RULER).

ZERO SHARED BF16 PREFILL ANYWHERE!
Every single method runs COMPLETELY INDEPENDENTLY from token 0 through ALL 40 layers
(haystack + needles + question + free-running greedy generation ALL executed under each
method's OWN quantized main KV cache + OWN indexer!).
Strictly NON-OVERLAPPING reverse-GovReport haystacks (100% cross-domain from MultiHopRAG gauges!).

Tasks at 32K, 64K, 128K, and 256K:
  - NIAH-S   (3 trials/length: single 6-digit passkey at 15%, 50%, 85% depths)
  - NIAH-MV  (2 trials/length: 4-needle vault codes with strict key-value binding regex check)
  - RULER-VT (2 trials/length: 4-hop variable tracking with random 4-letter variable names
              AND 2 interleaved 3-hop distractor chains!)

Compares ALL 6 live 40-layer methods:
  - qsa_bf16         (Native QSA-BF16 oracle)
  - qsa_fp8          (b12x QSA-FP8)
  - qsa_nvfp4        (b12x QSA-NVFP4-4o6kv)
  - iso_fast_nvfp4   (IsoIndex 2+2b z=1.0 [16.5B] + b12x NVFP4)
  - iso_bal_nvfp4    (IsoIndex 2+4b z=1.0 [24.5B] + b12x NVFP4)
  - iso_acc_nvfp4    (IsoIndex 2+4b z=1.5 [24.5B] + b12x NVFP4)

Saves results to `results/qwen4_35b_a3b_isoindex_stage4_niah_ruler.json`.
"""
import argparse
import gc
import json
import os
import random
import re
import string
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import isoindex_cutedsl as ii  # MUST import before b12x so /home/repne/flashinfer is prepended to sys.path!

from qwen4_isoindex_common import (
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    PREFILL_Q_BLK,
    NativeQSAMethodLayer,
    build_qsa_rope_tables,
    load_gauges,
    load_qwen4_model,
    load_reverse_govreport_tokens,
    make_hybrid_cache,
    method_spec,
    native_qsa_e2e_forward,
)
from stage2_accuracy_isoindex import CHUNK_SIZE, prepare_b12x_qsa_plans

DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage4_niah_ruler.json"
METHODS = ["qsa_bf16", "qsa_fp8", "qsa_nvfp4", "iso_fast_nvfp4", "iso_bal_nvfp4", "iso_acc_nvfp4"]


def _rand_var(rng: random.Random, used: set[str]) -> str:
    while True:
        v = "".join(rng.choices(string.ascii_uppercase, k=4))
        if v not in used:
            used.add(v)
            return v


def build_task_prompt(tok, haystack_ids: torch.Tensor, task_type: str, target_len: int, seed: int):
    rng = random.Random(10000 + seed)
    if task_type == "niah_s":
        depth = [0.15, 0.50, 0.85][seed % 3]
        code = str(rng.randint(100000, 999999))
        needle = f"\n\nThe special secret passkey is: {code}. Remember this exact passkey.\n\n"
        question = "\n\nQuestion: What is the special secret passkey mentioned in the text above? Answer with ONLY the 6-digit number.\nAnswer:"
        n_ids = tok.encode(needle, add_special_tokens=False)
        q_ids = tok.encode(question, add_special_tokens=False)
        ctx_len = ((target_len - len(q_ids)) // 4) * 4
        body_len = ctx_len - len(n_ids)
        ins = int(body_len * depth)
        prompt = torch.cat([haystack_ids[:ins], torch.tensor(n_ids), haystack_ids[ins:body_len], torch.tensor(q_ids)])
        return prompt, [("exact", code)], 24

    elif task_type == "niah_mv":
        depths = [0.12, 0.37, 0.63, 0.88]
        keys = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]
        vals = [str(rng.randint(10000, 99999)) for _ in keys]
        needles = [tok.encode(f"\n\nVault code {k} is {v}.\n\n", add_special_tokens=False) for k, v in zip(keys, vals)]
        question = (
            "\n\nQuestion: List all four vault codes in exact format "
            "ALPHA=<val>, BRAVO=<val>, CHARLIE=<val>, DELTA=<val>.\nAnswer:"
        )
        q_ids = tok.encode(question, add_special_tokens=False)
        ctx_len = ((target_len - len(q_ids)) // 4) * 4
        body_len = ctx_len - sum(len(n) for n in needles)
        parts, prev = [], 0
        for d, n_ids in zip(depths, needles):
            pos = int(body_len * d)
            parts.append(haystack_ids[prev:pos])
            parts.append(torch.tensor(n_ids))
            prev = pos
        parts.append(haystack_ids[prev:body_len])
        parts.append(torch.tensor(q_ids))
        return torch.cat(parts), [("kv", k, v) for k, v in zip(keys, vals)], 64

    elif task_type == "ruler_vt":
        used = set()
        t_vars = [_rand_var(rng, used) for _ in range(4)]
        d1_vars = [_rand_var(rng, used) for _ in range(3)]
        d2_vars = [_rand_var(rng, used) for _ in range(3)]
        t_val = str(rng.randint(10000, 99999))
        d1_val = str(rng.randint(10000, 99999))
        d2_val = str(rng.randint(10000, 99999))

        events = [
            (0.08, f"\n\nASSIGN {d1_vars[0]} = {d1_val}.\n\n"),
            (0.16, f"\n\nASSIGN {t_vars[0]} = {t_val}.\n\n"),
            (0.26, f"\n\nASSIGN {d2_vars[0]} = {d2_val}.\n\n"),
            (0.36, f"\n\nASSIGN {d1_vars[1]} = {d1_vars[0]}.\n\n"),
            (0.45, f"\n\nASSIGN {t_vars[1]} = {t_vars[0]}.\n\n"),
            (0.55, f"\n\nASSIGN {d2_vars[1]} = {d2_vars[0]}.\n\n"),
            (0.65, f"\n\nASSIGN {t_vars[2]} = {t_vars[1]}.\n\n"),
            (0.74, f"\n\nASSIGN {d1_vars[2]} = {d1_vars[1]}.\n\n"),
            (0.83, f"\n\nASSIGN {d2_vars[2]} = {d2_vars[1]}.\n\n"),
            (0.90, f"\n\nASSIGN {t_vars[3]} = {t_vars[2]}.\n\n"),
        ]
        n_toks = [(d, tok.encode(s, add_special_tokens=False)) for d, s in events]
        prefix = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
        question = (
            f"\n\nQuestion: Following the ASSIGN statements in the text above, trace the assignment chain "
            f"for variable {t_vars[3]} step-by-step in 4 short lines, and end on the last line with "
            f"FINAL=<5-digit number>.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        p_ids = tok.encode(prefix, add_special_tokens=False)
        q_ids = tok.encode(question, add_special_tokens=False)
        ctx_len = ((target_len - len(p_ids) - len(q_ids)) // 4) * 4
        body_len = ctx_len - sum(len(nt) for _, nt in n_toks)
        parts, prev = [torch.tensor(p_ids)], 0
        for d, nt in n_toks:
            pos = int(body_len * d)
            parts.append(haystack_ids[prev:pos])
            parts.append(torch.tensor(nt))
            prev = pos
        parts.append(haystack_ids[prev:body_len])
        parts.append(torch.tensor(q_ids))
        return torch.cat(parts), [("vt", t_val, d1_val, d2_val)], 256
    else:
        raise ValueError(task_type)


def score_output(text: str, check_spec: list[tuple]) -> int:
    hits = 0
    for item in check_spec:
        if item[0] == "exact":
            if item[1] in text:
                hits += 1
        elif item[0] == "kv":
            _, key, val = item
            if re.search(rf"\b{re.escape(key)}\b[^\d]{{0,16}}{re.escape(val)}\b", text, re.IGNORECASE):
                hits += 1
        elif item[0] == "vt":
            _, t_val, d1_val, d2_val = item
            if re.search(rf"FINAL\s*[:=]\s*{re.escape(t_val)}\b", text, re.IGNORECASE):
                hits += 1
            else:
                lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
                last_ln = lines[-1] if lines else ""
                if t_val in last_ln and d1_val not in last_ln and d2_val not in last_ln:
                    hits += 1
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--resume-niah-from", default=None, help="Reuse already-completed niah_s/niah_mv trials from a prior JSON")
    ap.add_argument("--tasks", nargs="*", default=["niah_s", "niah_mv", "ruler_vt"])
    ap.add_argument("--ruler-vt-trials", type=int, default=6, help="Number of RULER-VT trials per length (default 6 -> 24 total)")
    ap.add_argument("--lengths", type=int, nargs="*", default=[32768, 65536, 131072, 262144])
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
    max_seq = ((max(args.lengths) + 512 + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    rope_tables = {di: build_qsa_rope_tables(inv_freq, max_seq, torch.device(f"cuda:{di}"), attn_scaling) for di in devs_used}
    plans, pd_decls = prepare_b12x_qsa_plans(devs_used, max_seq, rope_tables, rms_eps)

    qw_map = {li: model.model.layers[li].self_attn.indexer.q_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    kw_map = {li: model.model.layers[li].self_attn.indexer.k_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    in_dev = model.model.embed_tokens.weight.device

    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    cfg_eos = getattr(model.config, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        eos_ids.update(int(x) for x in cfg_eos)

    # 3 NIAH-S (15/50/85%) + 2 NIAH-MV (8 kv-bound needles) + N RULER-VT (default 6 -> 24 total!) per length
    trial_specs = []
    seed_i = 0
    for L in args.lengths:
        for _ in range(3):
            trial_specs.append((L, "niah_s", seed_i)); seed_i += 1
        for _ in range(2):
            trial_specs.append((L, "niah_mv", seed_i)); seed_i += 1
        for _ in range(args.ruler_vt_trials):
            trial_specs.append((L, "ruler_vt", seed_i)); seed_i += 1

    total_hay_needed = sum(L for L, _, _ in trial_specs) + 16384
    haystack = load_reverse_govreport_tokens(tok, total_hay_needed)
    hay_cursor = 0

    results = {
        "model": DEFAULT_MODEL,
        "protocol": (
            "100% per-method end-to-end (ZERO shared BF16 prefill anywhere!): every method runs "
            "chunked prefill (haystack+needles+question) AND free-running greedy generation through "
            "its OWN quantized main KV cache + OWN indexer across all 40 layers. Strictly "
            "non-overlapping reverse-GovReport haystacks (cross-domain from MultiHopRAG gauges)."
        ),
        "methods": args.methods,
        "lengths": args.lengths,
        "trials": [],
        "summary": {},
        "by_task": {},
        "by_length": {},
    }
    totals = {m: {"hits": 0, "items": 0} for m in args.methods}
    by_task = {t: {m: {"hits": 0, "items": 0} for m in args.methods} for t in ("niah_s", "niah_mv", "ruler_vt")}
    by_len = {str(L): {m: {"hits": 0, "items": 0} for m in args.methods} for L in args.lengths}

    # Load reusable completed NIAH trials if --resume-niah-from is provided
    reusable_trials = {}
    if args.resume_niah_from and os.path.exists(args.resume_niah_from):
        prior = json.load(open(args.resume_niah_from))
        for tr in prior.get("trials", []):
            if tr["task"] in ("niah_s", "niah_mv") and all(m in tr["results"] for m in args.methods):
                reusable_trials[(tr["L"], tr["task"], tr["seed"])] = tr
        print(f"Loaded {len(reusable_trials)} reusable NIAH trials from {args.resume_niah_from}", flush=True)

    for L, task_type, seed in trial_specs:
        t0 = time.perf_counter()
        trial_hay = haystack[hay_cursor : hay_cursor + L + 2048]
        hay_cursor += L
        if task_type not in args.tasks:
            continue
        if (L, task_type, seed) in reusable_trials:
            trial_rec = reusable_trials[(L, task_type, seed)]
            for method in args.methods:
                hits = trial_rec["results"][method]["hits"]
                n_items = trial_rec["results"][method]["total"]
                totals[method]["hits"] += hits
                totals[method]["items"] += n_items
                by_task[task_type][method]["hits"] += hits
                by_task[task_type][method]["items"] += n_items
                by_len[str(L)][method]["hits"] += hits
                by_len[str(L)][method]["items"] += n_items
            results["trials"].append(trial_rec)
            print(f"  L={L//1024:3d}K {task_type:8s} (s={seed:2d}, REUSED) | " + " | ".join(f"{m}={trial_rec['results'][m]['hits']}/{trial_rec['results'][m]['total']}" for m in args.methods), flush=True)
            continue
        prompt_ids, check_spec, max_new = build_task_prompt(tok, trial_hay, task_type, L, seed)
        # Prefill up to (len-1)//4*4 (exact multiple of 4); decode remaining 1..4 prompt tokens + max_new!
        L_pre = ((len(prompt_ids) - 1) // GROUP_SIZE) * GROUP_SIZE
        tail_prompt = prompt_ids[L_pre:]
        max_trial_len = ((len(prompt_ids) + max_new + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        trial_rec = {"L": L, "task": task_type, "seed": seed, "check_spec": check_spec, "results": {}}

        for method in args.methods:
            kv_fmt, is_iso, lsb, _ = method_spec(method)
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
                    li, method, max_trial_len, layer_devs[li], pd_decls[layer_devs[li].index],
                    None if is_iso else plans[(layer_devs[li].index, kv_fmt)],
                    gauges[li] if is_iso else None,
                    ws_pref.get(layer_devs[li].index), ws_dec.get(layer_devs[li].index),
                    qw_map[li], kw_map[li], rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                    rms_eps, record_pack_events=False,
                ),
            )

            # 1. 100% per-method chunked prefill (haystack + needles + question!)
            for s in range(0, L_pre, CHUNK_SIZE):
                e = min(s + CHUNK_SIZE, L_pre)
                inp = prompt_ids[s:e].unsqueeze(0).to(in_dev)
                cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
                with torch.no_grad():
                    _ = model.model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)

            # 2. Decode last 1..4 prompt tokens + free-running greedy generation
            pos_cur = L_pre
            next_tok = None
            for t_id in tail_prompt.tolist():
                inp = torch.tensor([[t_id]], device=in_dev, dtype=torch.long)
                cpos = torch.tensor([pos_cur], device=in_dev, dtype=torch.long)
                with torch.no_grad():
                    out = model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)
                next_tok = int(out.logits[0, 0].argmax().item())
                pos_cur += 1

            gen_ids = [next_tok]
            for _ in range(max_new - 1):
                if next_tok in eos_ids:
                    break
                inp = torch.tensor([[next_tok]], device=in_dev, dtype=torch.long)
                cpos = torch.tensor([pos_cur], device=in_dev, dtype=torch.long)
                with torch.no_grad():
                    out = model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)
                next_tok = int(out.logits[0, 0].argmax().item())
                gen_ids.append(next_tok)
                pos_cur += 1

            text = tok.decode(gen_ids, skip_special_tokens=True)
            hits = score_output(text, check_spec)
            n_items = len(check_spec)
            totals[method]["hits"] += hits
            totals[method]["items"] += n_items
            by_task[task_type][method]["hits"] += hits
            by_task[task_type][method]["items"] += n_items
            by_len[str(L)][method]["hits"] += hits
            by_len[str(L)][method]["items"] += n_items
            trial_rec["results"][method] = {"hits": hits, "total": n_items, "text": text}

            del cache, ws_pref, ws_dec
            gc.collect()
            for di in devs_used:
                torch.cuda.empty_cache()

        results["trials"].append(trial_rec)
        print(
            f"  L={L//1024:3d}K {task_type:8s} (s={seed:2d}, 100% E2E, {time.perf_counter()-t0:.1f}s) | "
            + " | ".join(f"{m}={trial_rec['results'][m]['hits']}/{len(check_spec)}" for m in args.methods),
            flush=True,
        )

        results["summary"] = {
            m: {"hits": totals[m]["hits"], "items": totals[m]["items"], "acc_pct": round(totals[m]["hits"] / max(1, totals[m]["items"]) * 100.0, 2)}
            for m in args.methods
        }
        results["by_task"] = {
            t: {m: {"hits": by_task[t][m]["hits"], "items": by_task[t][m]["items"], "acc_pct": round(by_task[t][m]["hits"] / max(1, by_task[t][m]["items"]) * 100.0, 2)} for m in args.methods}
            for t in ("niah_s", "niah_mv", "ruler_vt")
        }
        results["by_length"] = {
            str(Lk): {m: {"hits": by_len[str(Lk)][m]["hits"], "items": by_len[str(Lk)][m]["items"], "acc_pct": round(by_len[str(Lk)][m]["hits"] / max(1, by_len[str(Lk)][m]["items"]) * 100.0, 2)} for m in args.methods}
            for Lk in args.lengths
        }
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== STAGE 4 SUMMARY (100% PER-METHOD END-TO-END, ZERO SHARED PREFILL) ===", flush=True)
    for m in args.methods:
        s = results["summary"][m]
        print(f"  {m:16s}: {s['hits']}/{s['items']} ({s['acc_pct']:.2f}%)", flush=True)
    print(f"STAGE 4 COMPLETE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
