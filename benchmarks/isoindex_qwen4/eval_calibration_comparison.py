"""
Head-to-Head Calibration Evaluation: Legacy 64K MultiHopRAG vs Bundled Permissive Multi-Domain Mix
with Offline NoPE Blending on Real Qwen4-35B-A3B Native QSA (ZERO QSA Bypass).

Evaluates gauges across 6 strictly disjoint held-out long-context suites (576 queries total):
  1. prose_eval_64k         (/tmp/isoindex_qwen4_kv, 6L x 4 docs x 4q = 96q)
  2. prose_govreport_256k   (/tmp/isoindex_qwen4_kv_gov, 6L x 2 docs x 8q = 96q)
  3. code_32k               (held-out github-top-code TEST split repos: Python, TS/JS, Rust, C/C++; 6L x 4 docs x 4q = 96q)
  4. chat_tools_32k         (held-out Hermes singleturn func-calling & JSON mode; 6L x 2 docs x 8q = 96q)
  5. math_32k               (held-out NuminaMath-CoT test + train-00004; 6L x 2 docs x 8q = 96q)
  6. multilingual_32k       (held-out oasst1 validation + aya_dataset test; 6L x 2 docs x 8q = 96q)

Also runs 100% independent per-method 40-layer end-to-end live LM accuracy (chunked prefill +
63-token live decode vs exact Native QSA-BF16, ZERO shared prefill) on held-out Code, Multilingual,
and GovReport Prose spans, isolating Stage-1 indexer calibration quality via BF16 Stage-2 KV.

Saves raw results to `results/qwen4_35b_a3b_calibration_comparison.json`.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import sys
import time
import types
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

import isoindex_cutedsl as ii  # MUST import before b12x!
from b12x.attention import paged_decode, qsa
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    ALL_QSA_LAYERS,
    BUDGET_GROUPS,
    DEFAULT_CAL_MIX_PATH,
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    SAMPLE_LAYERS,
    NativeQSAMethodLayer,
    build_qsa_rope_tables,
    load_disjoint_tokens_with_provenance,
    load_gauges,
    load_qwen4_model,
    make_hybrid_cache,
    native_qsa_e2e_forward,
)
from stage0_capture_native_qsa import (
    CHUNK_SIZE,
    NativeQSACaptureLayer,
    _native_qsa_capture_forward,
    run_doc,
)
from stage2_accuracy_isoindex import DEC_STEPS, START_OFFSET, prepare_b12x_qsa_plans
from stage6_ablations import (
    INV_SQRT128,
    compute_stage2_rl2,
    eval_bachelier_variants_gpu,
    make_identity_gauge,
    nested_quantize_sim,
    pack_doc_nvfp4,
    prepare_nvfp4_writer,
    transform_qk,
)

DEV = torch.device("cuda:0")
DEFAULT_PROSE_64K_DIR = "/tmp/isoindex_qwen4_kv"
DEFAULT_PROSE_256K_DIR = "/tmp/isoindex_qwen4_kv_gov"
DEFAULT_HELDOUT_DIR = "/tmp/isoindex_qwen4_kv_multidomain"
DEFAULT_LEGACY_GAUGE = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_NEW_GAUGE = "results/qwen4_35b_a3b_isoindex_gauges_multidomain.safetensors"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_calibration_comparison.json"


def _is_clean_code(path: str, content: str) -> bool:
    if not content or len(content) < 250 or len(content) > 45_000:
        return False
    low = path.lower()
    if any(b in low for b in (".min.", "lock", "generated", "vendor/", "node_modules/", ".pb.")):
        return False
    lines = content.splitlines()
    if len(lines) < 10 or max(len(ln) for ln in lines[:200]) > 400:
        return False
    return True


def _load_cal_repos(cal_mix_path: str) -> set[str]:
    repos = set()
    if os.path.exists(cal_mix_path):
        with gzip.open(cal_mix_path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                for r in d.get("repos", []):
                    repos.add(r)
    return repos


def build_heldout_multidomain_docs(tok, cal_mix_path: str = DEFAULT_CAL_MIX_PATH, L_doc: int = 32768) -> dict[str, list[tuple[str, torch.Tensor]]]:
    """
    Build strictly disjoint 32K held-out evaluation token streams across 4 non-prose domains:
      - code_32k:         4 docs (Python, TS/JS, Rust, C/C++) from github-top-code TEST split
      - chat_tools_32k:   2 docs from hermes-function-calling-v1 singleturn files
      - math_32k:         2 docs from NuminaMath-CoT test + train-00004
      - multilingual_32k: 2 docs from oasst1 validation + aya_dataset test
    Each doc has L_doc + DEC_STEPS tokens so the exact same unseen docs can serve both
    Stage-0 snapshot capture (first L_doc) and live 40L E2E decode (L_doc + 64)!
    """
    need = L_doc + DEC_STEPS
    rng = random.Random(9001)
    cal_repos = _load_cal_repos(cal_mix_path)
    out: dict[str, list[tuple[str, torch.Tensor]]] = {}

    # 1. Held-out Code (github-top-code TEST split — 0 repo overlap with train!)
    p_code = hf_hub_download("ronantakizawa/github-top-code", "data/test/test-00000-of-00003.parquet", repo_type="dataset")
    tbl = pq.read_table(p_code, columns=["repo_name", "file_path", "file_language", "repo_primary_language", "content"])
    buckets = {
        "python": {"Python"},
        "typescript_js": {"TypeScript", "TypeScript (TSX)", "JavaScript", "JavaScript (JSX)"},
        "rust": {"Rust"},
        "cpp_c": {"C++", "C", "C/C++ Header"},
    }
    l2b = {l: b for b, ls in buckets.items() for l in ls}
    by_b: dict[str, dict[str, list[tuple[str, str, str, str]]]] = defaultdict(lambda: defaultdict(list))
    for rn, fp, fl, pl, ct in zip(
        tbl["repo_name"].to_pylist(),
        tbl["file_path"].to_pylist(),
        tbl["file_language"].to_pylist(),
        tbl["repo_primary_language"].to_pylist(),
        tbl["content"].to_pylist(),
    ):
        if not rn or rn in cal_repos or not _is_clean_code(fp or "", ct or ""):
            continue
        b = l2b.get(fl)
        if b:
            by_b[b][rn].append((fp, fl, pl or "", ct.strip()))

    code_docs = []
    for b in ("python", "typescript_js", "rust", "cpp_c"):
        cands = []
        for rn, flist in by_b[b].items():
            flist.sort(key=lambda x: x[0])
            pm = any(x[2] in buckets[b] for x in flist[:1])
            tot_c = sum(len(x[3]) for x in flist)
            if len(flist) >= 3 and tot_c >= 15_000:
                cands.append((rn, flist, pm, tot_c))
        rng.shuffle(cands)
        cands.sort(key=lambda x: (x[2], x[3] >= 120_000), reverse=True)
        ids: list[int] = []
        used = []
        for rn, flist, _, _ in cands:
            assert rn not in cal_repos, f"Repo leakage detected: {rn}"
            used.append(rn)
            ids.extend(tok.encode(f"\n\n# Repository: {rn} ({b})\n", add_special_tokens=(len(ids) == 0)))
            for fp, fl, _, ct in flist:
                ids.extend(tok.encode(f"\n# File: {fp} ({fl})\n{ct}\n", add_special_tokens=False))
                if len(ids) >= need:
                    break
            if len(ids) >= need:
                break
        assert len(ids) >= need, f"Held-out {b} code too short: {len(ids)} < {need}"
        code_docs.append((f"code_{b}", torch.tensor(ids[:need], dtype=torch.long)))
    out["code_32k"] = code_docs

    # 2. Held-out Chat / Tool-Calling / JSON (singleturn files strictly disjoint from calibration)
    p_fcs = hf_hub_download("NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json", repo_type="dataset")
    p_jms = hf_hub_download("NousResearch/hermes-function-calling-v1", "json-mode-singleturn.json", repo_type="dataset")
    chat_items = []
    for p_j, tag in ((p_fcs, "fc_st"), (p_jms, "json_st")):
        for it in json.load(open(p_j, "r", encoding="utf-8")):
            turns = []
            for m in it.get("conversations", []):
                v = (m.get("value") or "").strip()
                if v:
                    turns.append(f"<|role:{m.get('from', 'user')}|>\n{v}")
            if turns:
                chat_items.append(f"### Held-out Session ({tag})\n\n" + "\n\n".join(turns))
    rng.shuffle(chat_items)
    chat_ids: list[int] = []
    for s in chat_items:
        chat_ids.extend(tok.encode("\n\n===\n\n" + s, add_special_tokens=(len(chat_ids) == 0)))
        if len(chat_ids) >= 2 * need:
            break
    assert len(chat_ids) >= 2 * need
    out["chat_tools_32k"] = [
        ("chat_tools_0", torch.tensor(chat_ids[:need], dtype=torch.long)),
        ("chat_tools_1", torch.tensor(chat_ids[need : 2 * need], dtype=torch.long)),
    ]

    # 3. Held-out Math CoT (test + train-00004, strictly disjoint from train-00000)
    p_mt = hf_hub_download("AI-MO/NuminaMath-CoT", "data/test-00000-of-00001.parquet", repo_type="dataset")
    p_m4 = hf_hub_download("AI-MO/NuminaMath-CoT", "data/train-00004-of-00005.parquet", repo_type="dataset")
    math_items = []
    for p_m in (p_mt, p_m4):
        tm = pq.read_table(p_m, columns=["source", "problem", "solution"])
        for src, pr, sol in zip(tm["source"].to_pylist(), tm["problem"].to_pylist(), tm["solution"].to_pylist()):
            pr, sol = (pr or "").strip(), (sol or "").strip()
            if len(pr) >= 60 and len(sol) >= 400:
                math_items.append(f"### Problem ({src})\n{pr}\n\n### Solution\n{sol}")
            if len(math_items) >= 4000:
                break
    rng.shuffle(math_items)
    math_ids: list[int] = []
    for s in math_items:
        math_ids.extend(tok.encode("\n\n---\n\n" + s, add_special_tokens=(len(math_ids) == 0)))
        if len(math_ids) >= 2 * need:
            break
    assert len(math_ids) >= 2 * need
    out["math_32k"] = [
        ("math_0", torch.tensor(math_ids[:need], dtype=torch.long)),
        ("math_1", torch.tensor(math_ids[need : 2 * need], dtype=torch.long)),
    ]

    # 4. Held-out Multilingual (oasst1 VALIDATION + aya_dataset TEST — strictly disjoint from train!)
    p_oav = hf_hub_download("OpenAssistant/oasst1", "data/validation-00000-of-00001-134b8fd0c89408b6.parquet", repo_type="dataset")
    p_ayat = hf_hub_download("CohereLabs/aya_dataset", "data/test-00000-of-00001.parquet", repo_type="dataset")
    toav = pq.read_table(p_oav, columns=["text", "role", "lang", "deleted"])
    ml_oasst = [
        f"[{role}/{lang}]\n{txt.strip()}"
        for txt, role, lang, deleted in zip(
            toav["text"].to_pylist(), toav["role"].to_pylist(), toav["lang"].to_pylist(), toav["deleted"].to_pylist()
        )
        if not deleted and txt and lang in {"zh", "es", "fr", "de", "ru", "ja", "pt-BR", "uk-UA"} and len(txt) >= 120
    ]
    tayat = pq.read_table(p_ayat, columns=["language", "inputs", "targets"])
    ml_aya = [
        f"[{lang}]\nQ: {inp.strip()}\nA: {tgt.strip()}"
        for lang, inp, tgt in zip(
            tayat["language"].to_pylist(), tayat["inputs"].to_pylist(), tayat["targets"].to_pylist()
        )
        if inp and tgt and len(tgt) >= 100
    ]
    rng.shuffle(ml_oasst)
    rng.shuffle(ml_aya)
    ml_items = []
    for i in range(max(len(ml_oasst), len(ml_aya))):
        if i < len(ml_oasst):
            ml_items.append(ml_oasst[i])
        if i < len(ml_aya):
            ml_items.append(ml_aya[i])
    ml_ids: list[int] = []
    for s in ml_items:
        ml_ids.extend(tok.encode("\n\n---\n\n" + s, add_special_tokens=(len(ml_ids) == 0)))
        if len(ml_ids) >= 2 * need:
            break
    assert len(ml_ids) >= 2 * need
    out["multilingual_32k"] = [
        ("multilingual_0", torch.tensor(ml_ids[:need], dtype=torch.long)),
        ("multilingual_1", torch.tensor(ml_ids[need : 2 * need], dtype=torch.long)),
    ]
    return out


@torch.no_grad()
def capture_heldout_snapshots(model, full_layers, heldout_docs: dict[str, list[tuple[str, torch.Tensor]]], out_dir: str, L_doc: int = 32768):
    os.makedirs(out_dir, exist_ok=True)
    for li in full_layers:
        attn = model.model.layers[li].self_attn
        attn.forward = types.MethodType(_native_qsa_capture_forward, attn)

    for suite, docs in heldout_docs.items():
        q_per_doc = 16 // len(docs)
        for d_i, (d_tag, toks_full) in enumerate(docs):
            # Skip if all 6 layers already exist
            if all(os.path.exists(os.path.join(out_dir, f"{suite}_d{d_i}_L{li}.pt")) for li in SAMPLE_LAYERS):
                print(f"  [cached] {suite} d{d_i} ({d_tag})", flush=True)
                continue
            t0 = time.perf_counter()
            toks = toks_full[:L_doc]
            q_pos_list = sorted([L_doc - 1 - (d_i % GROUP_SIZE) - i * 257 for i in range(q_per_doc)])
            cache = run_doc(model, full_layers, toks, SAMPLE_LAYERS, target_pos=q_pos_list, save_cal=False)
            for li in SAMPLE_LAYERS:
                lc: NativeQSACaptureLayer = cache.layers[li]
                assert len(lc.saved_pos) == q_per_doc
                payload = {
                    "L_doc": L_doc,
                    "suite": suite,
                    "doc_tag": d_tag,
                    "doc_idx": d_i,
                    "layer_idx": li,
                    "K": lc.k_buf.detach().cpu(),
                    "V": lc.v_buf.detach().cpu(),
                    "compressed_k": lc.comp_k.detach().cpu(),
                    "q_pos": torch.tensor(lc.saved_pos, dtype=torch.long),
                    "q_main": torch.stack(lc.saved_q_main, dim=0),
                    "iq_raw": torch.stack(lc.saved_iq_raw, dim=0),
                    "iq_post": torch.stack(lc.saved_iq_post, dim=0),
                    "rk_tail": torch.stack(lc.saved_rk_tail, dim=0),
                    "out_qsa": torch.stack(lc.saved_out_qsa, dim=0),
                }
                torch.save(payload, os.path.join(out_dir, f"{suite}_d{d_i}_L{li}.pt"))
            del cache
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  Captured {suite} d{d_i} ({d_tag}, L={L_doc}, {q_per_doc}q) in {time.perf_counter() - t0:.1f}s", flush=True)


@torch.no_grad()
def compute_trace_decomp(q: torch.Tensor, k: torch.Tensor, g: ii.IsoIndexGauge) -> tuple[float, float, float]:
    qf = q.reshape(-1, 128).double()
    kf = k.reshape(-1, 128).double()
    kc = kf.clone()
    kc[:, 64:] = kc[:, 64:] - g.mu_k_nope.double()[None, :]
    qr = qf[:, :64] * g.gq_rope.double()[None, :]
    kr = kc[:, :64] * g.gk_rope.double()[None, :]
    qn = qf[:, 64:] @ g.GQ_nope.double()
    kn = kc[:, 64:] @ g.GK_nope.double()
    eq_r = qr.pow(2).sum(-1).mean().item()
    ek_r = kr.pow(2).sum(-1).mean().item()
    eq_n = qn.pow(2).sum(-1).mean().item()
    ek_n = kn.pow(2).sum(-1).mean().item()
    return eq_r * ek_r, eq_n * ek_n, (eq_r + eq_n) * (ek_r + ek_n)


@torch.no_grad()
def eval_all_suites_offline(
    gauges_by_name: dict[str, dict[int, ii.IsoIndexGauge]],
    prose_64k_dir: str,
    prose_256k_dir: str,
    heldout_dir: str,
) -> dict:
    pd_decl = prepare_nvfp4_writer()
    lut_2p4, st_2p4 = ii.compute_nested_tables(4, DEV)
    lut_2p2, st_2p2 = ii.compute_nested_tables(2, DEV)

    suites = [
        ("prose_eval_64k", prose_64k_dir, "L65536"),
        ("prose_govreport_256k", prose_256k_dir, "L262144"),
        ("code_32k", heldout_dir, "code_32k"),
        ("chat_tools_32k", heldout_dir, "chat_tools_32k"),
        ("math_32k", heldout_dir, "math_32k"),
        ("multilingual_32k", heldout_dir, "multilingual_32k"),
    ]

    gauge_names = list(gauges_by_name.keys())
    out: dict = {"by_suite": {}, "macro_avg_6_suites": {}, "macro_avg_4_nonprose": {}}

    for suite_name, ddir, prefix in suites:
        out["by_suite"][suite_name] = {}
        for lsb_bits, codec_name, lut, st, lsb_b_per_tok in [
            (4, "2p4b", lut_2p4, st_2p4, 16.0),
            (2, "2p2b", lut_2p2, st_2p2, 8.0),
        ]:
            acc = {
                gn: {
                    k: []
                    for k in (
                        "tr_rope", "tr_nope", "tr_total",
                        "rmse_p1", "surv_pct", "eff_b_tok",
                        "recall_512", "score_capture_512",
                        "rl2_bf16", "rl2_nvfp4",
                    )
                }
                for gn in gauge_names
            }
            n_q_total = 0
            for li in SAMPLE_LAYERS:
                d_i = 0
                while True:
                    p = os.path.join(ddir, f"{prefix}_d{d_i}_L{li}.pt")
                    if not os.path.exists(p):
                        break
                    doc = torch.load(p, map_location="cpu", weights_only=False)
                    K_b = doc["K"].to(DEV)
                    V_b = doc["V"].to(DEV)
                    ck = doc["compressed_k"].to(DEV).float()
                    iq = doc["iq_post"].to(DEV).float()
                    q_main = doc["q_main"].to(DEV)
                    q_pos = doc["q_pos"].to(DEV)
                    out_ref = doc["out_qsa"].to(DEV)
                    n_q_total += int(q_pos.shape[0])
                    k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq = pack_doc_nvfp4(pd_decl, K_b, V_b)
                    exact_sc = torch.relu(torch.einsum("qhd,gd->qhg", iq, ck)).sum(dim=1) * INV_SQRT128

                    for gn in gauge_names:
                        g_obj = gauges_by_name[gn][li]
                        tr_r, tr_n, tr_t = compute_trace_decomp(iq, ck, g_obj)
                        qt, kt, bi = transform_qk(iq, ck, g_obj, use_hadamard=True)
                        k2b, kfull, s2, _ = nested_quantize_sim(kt, lsb_bits, lut, st)
                        ev = eval_bachelier_variants_gpu(
                            qt, kt, k2b, kfull, s2, bi, q_pos, exact_sc, [1.0], "B3_full_bs"
                        )
                        z1 = ev["per_z"]["1.0"]
                        # Compute exact ScoreCapture@512
                        sc_caps = []
                        for qi in range(iq.shape[0]):
                            gq = int(((q_pos[qi].item() + 1) // GROUP_SIZE))
                            ex_top = torch.topk(exact_sc[qi, :gq], min(BUDGET_GROUPS, gq)).values.sum().item()
                            got_s = exact_sc[qi, z1["_sel_groups"][qi].long()].sum().item()
                            sc_caps.append(100.0 * got_s / max(1e-8, ex_top))
                        rl2_b, rl2_f = compute_stage2_rl2(
                            q_main, K_b, V_b, out_ref, q_pos, z1["_sel_groups"],
                            k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq,
                        )
                        eff_b = 8.50 + (z1["surv_pct"] / 100.0) * lsb_b_per_tok
                        a = acc[gn]
                        a["tr_rope"].append(tr_r)
                        a["tr_nope"].append(tr_n)
                        a["tr_total"].append(tr_t)
                        a["rmse_p1"].append(ev["rmse_p1"])
                        a["surv_pct"].append(z1["surv_pct"])
                        a["eff_b_tok"].append(eff_b)
                        a["recall_512"].append(z1["recall_at_512_pct"])
                        a["score_capture_512"].append(sum(sc_caps) / len(sc_caps))
                        a["rl2_bf16"].append(rl2_b)
                        a["rl2_nvfp4"].append(rl2_f)
                    del K_b, V_b, ck, iq, q_main, q_pos, out_ref, k_fp4, v_fp4, ks_fp4, vs_fp4, bt_seq, exact_sc
                    d_i += 1
                torch.cuda.empty_cache()

            out["by_suite"][suite_name][codec_name] = {"n_queries": n_q_total}
            print(f"\n=== [{suite_name} | {codec_name} | n={n_q_total}q] ===", flush=True)
            for gn in gauge_names:
                row = {k: round(sum(v) / len(v), 6) for k, v in acc[gn].items()}
                out["by_suite"][suite_name][codec_name][gn] = row
                print(
                    f"  {gn:20s} | trN={row['tr_nope']:7.1f} trTot={row['tr_total']:8.1f} | "
                    f"RMSE={row['rmse_p1']:.4f} | surv={row['surv_pct']:5.2f}% ({row['eff_b_tok']:5.2f}B) | "
                    f"Rec512={row['recall_512']:6.2f}% Cap={row['score_capture_512']:6.2f}% | "
                    f"RL2_bf16={row['rl2_bf16']:.4f} RL2_fp4={row['rl2_nvfp4']:.4f}",
                    flush=True,
                )

    # Compute macro-averages across all 6 suites and across the 4 non-prose suites
    for agg_key, suite_list in [
        ("macro_avg_6_suites", [s[0] for s in suites]),
        ("macro_avg_4_nonprose", ["code_32k", "chat_tools_32k", "math_32k", "multilingual_32k"]),
    ]:
        out[agg_key] = {}
        for codec_name in ("2p4b", "2p2b"):
            out[agg_key][codec_name] = {}
            for gn in gauge_names:
                keys = list(out["by_suite"][suite_list[0]][codec_name][gn].keys())
                out[agg_key][codec_name][gn] = {
                    k: round(sum(out["by_suite"][sn][codec_name][gn][k] for sn in suite_list) / len(suite_list), 6)
                    for k in keys
                }
    return out


@torch.no_grad()
def eval_live_40l_accuracy(
    model,
    tok,
    full_layers: list[int],
    gauges_by_name: dict[str, dict[int, ii.IsoIndexGauge]],
    heldout_docs: dict[str, list[tuple[str, torch.Tensor]]],
    L_pre: int = 32768,
) -> dict:
    """
    100% independent per-method 40-layer end-to-end chunked prefill + 63-token live decode
    comparing Exact QSA-BF16 vs IsoBal-BF16 and IsoFast-BF16 under legacy vs new multi-domain gauges.
    """
    for li in full_layers:
        model.model.layers[li].self_attn.forward = types.MethodType(
            native_qsa_e2e_forward, model.model.layers[li].self_attn
        )

    layer_devs = {li: model.model.layers[li].self_attn.q_proj.weight.device for li in full_layers}
    inv_freq = model.model.rotary_emb.inv_freq.detach().cpu()
    attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
    rms_eps = float(model.config.rms_norm_eps)
    devs_used = sorted({d.index for d in layer_devs.values()})
    max_seq = ((L_pre + DEC_STEPS + 128 + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    rope_tables = {di: build_qsa_rope_tables(inv_freq, max_seq, torch.device(f"cuda:{di}"), attn_scaling) for di in devs_used}
    plans, pd_decls = prepare_b12x_qsa_plans(devs_used, max_seq, rope_tables, rms_eps)
    qw_map = {li: model.model.layers[li].self_attn.indexer.q_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    kw_map = {li: model.model.layers[li].self_attn.indexer.k_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    in_dev = model.model.embed_tokens.weight.device

    # Build unseen 32K GovReport spans (exact same provenance start offset >= 2,500,000 as Stage 2)
    gov_toks, _ = load_disjoint_tokens_with_provenance(tok, 4 * (L_pre + DEC_STEPS), START_OFFSET)
    gov_spans = [
        (f"gov_32k_{i}", gov_toks[i * (L_pre + DEC_STEPS) : (i + 1) * (L_pre + DEC_STEPS)])
        for i in range(4)
    ]

    domain_spans = {
        "govreport_prose_32k": gov_spans,
        "heldout_code_32k": heldout_docs["code_32k"],
        "heldout_multilingual_32k": heldout_docs["multilingual_32k"],
    }

    run_specs = [
        ("qsa_bf16", "qsa_bf16", None),
        ("iso_bal_legacy_mhr64k", "iso_bal_bf16", "legacy_mhr64k"),
        ("iso_bal_new_multidomain", "iso_bal_bf16", "new_multidomain"),
        ("iso_fast_legacy_mhr64k", "iso_fast_bf16", "legacy_mhr64k"),
        ("iso_fast_new_multidomain", "iso_fast_bf16", "new_multidomain"),
    ]

    results = {}
    for dom_name, spans in domain_spans.items():
        agg = {r[0]: {"kl": [], "nll": [], "top1": []} for r in run_specs}
        print(f"\n=== 40L Live E2E LM Accuracy: {dom_name} ({len(spans)} spans x {DEC_STEPS - 1} transitions) ===", flush=True)
        for sp_i, (sp_tag, sp_toks) in enumerate(spans):
            t0 = time.perf_counter()
            pre_toks = sp_toks[:L_pre]
            dec_toks = sp_toks[L_pre : L_pre + DEC_STEPS]
            targets = dec_toks[1:DEC_STEPS]
            ref_logits = None

            for label, method, g_name in run_specs:
                is_iso = g_name is not None
                lsb = 4 if "bal" in method else (2 if "fast" in method else 0)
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

                g_map = {li: gauges_by_name[g_name][li].to(layer_devs[li]) for li in full_layers} if is_iso else None
                cache = make_hybrid_cache(
                    model, full_layers,
                    lambda li: NativeQSAMethodLayer(
                        li, method, max_span_len, layer_devs[li], pd_decls[layer_devs[li].index]["bfloat16"],
                        None if is_iso else plans[(layer_devs[li].index, "bfloat16")],
                        g_map[li] if is_iso else None,
                        ws_pref.get(layer_devs[li].index), ws_dec.get(layer_devs[li].index),
                        qw_map[li], kw_map[li], rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                        rms_eps, record_pack_events=False,
                    ),
                )

                for s in range(0, L_pre, CHUNK_SIZE):
                    e = min(s + CHUNK_SIZE, L_pre)
                    inp = pre_toks[s:e].unsqueeze(0).to(in_dev)
                    cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
                    _ = model.model(input_ids=inp, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)

                logits_list = []
                for step in range(DEC_STEPS - 1):
                    tok_in = dec_toks[step].view(1, 1).to(in_dev)
                    cpos = torch.tensor([L_pre + step], device=in_dev, dtype=torch.long)
                    out = model(input_ids=tok_in, attention_mask=DENSE_ATTN_MASK, cache=cache, cache_position=cpos, use_cache=True)
                    logits_list.append(out.logits[0, 0].float().cpu())

                cur_logits = torch.stack(logits_list, dim=0)
                nll = F.cross_entropy(cur_logits, targets, reduction="mean").item()
                if label == "qsa_bf16":
                    ref_logits = cur_logits
                    kl, top1 = 0.0, 1.0
                else:
                    p_ref = F.softmax(ref_logits, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref_logits, dim=-1) - F.log_softmax(cur_logits, dim=-1))).sum(-1).mean().item()
                    top1 = (cur_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
                agg[label]["kl"].append(kl)
                agg[label]["nll"].append(nll)
                agg[label]["top1"].append(top1)

                del cache, ws_pref, ws_dec, g_map
                gc.collect()
                for di in devs_used:
                    torch.cuda.empty_cache()

            print(f"  {dom_name} span {sp_i + 1}/{len(spans)} ({sp_tag}) done in {time.perf_counter() - t0:.1f}s", flush=True)

        dom_out = {"n_spans": len(spans)}
        for label, _, _ in run_specs:
            kls, nlls, t1s = agg[label]["kl"], agg[label]["nll"], agg[label]["top1"]
            mean_nll = sum(nlls) / len(nlls)
            dom_out[label] = {
                "kl": round(sum(kls) / len(kls), 6),
                "kl_per_span": [round(x, 6) for x in kls],
                "nll": round(mean_nll, 6),
                "ppl": round(math.exp(mean_nll), 4),
                "top1": round(sum(t1s) / len(t1s), 4),
            }
            print(
                f"  [{dom_name:24s}] {label:25s}: KL={dom_out[label]['kl']*1e3:6.3f}e-3 | "
                f"PPL={dom_out[label]['ppl']:6.3f} | Top1={100*dom_out[label]['top1']:5.2f}%",
                flush=True,
            )
        results[dom_name] = dom_out
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-gauge", default=DEFAULT_LEGACY_GAUGE)
    ap.add_argument("--new-gauge", default=DEFAULT_NEW_GAUGE)
    ap.add_argument("--code-gauge", default=None, help="Optional offline NoPE-blended code-specialized gauge")
    ap.add_argument("--prose-64k-dir", default=DEFAULT_PROSE_64K_DIR)
    ap.add_argument("--prose-256k-dir", default=DEFAULT_PROSE_256K_DIR)
    ap.add_argument("--heldout-dir", default=DEFAULT_HELDOUT_DIR)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--skip-live-40l", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)

    # Load all candidate gauges
    gauges_by_name: dict[str, dict[int, ii.IsoIndexGauge]] = {
        "A1_hadamard_only": {li: make_identity_gauge(DEV, None) for li in ALL_QSA_LAYERS},
        "legacy_mhr64k": load_gauges(args.legacy_gauge, DEV),
        "new_multidomain": load_gauges(args.new_gauge, DEV),
    }
    if args.code_gauge and os.path.exists(args.code_gauge):
        gauges_by_name["new_code_nope_blend"] = load_gauges(args.code_gauge, DEV)

    # Load Qwen4-35B-A3B once for held-out capture + live 40L evaluation
    tok, model, full_layers = load_qwen4_model(DEFAULT_MODEL)
    assert full_layers == ALL_QSA_LAYERS
    heldout_docs = build_heldout_multidomain_docs(tok, DEFAULT_CAL_MIX_PATH, L_doc=32768)

    print("\n=== Step 1: Capturing strictly disjoint 32K held-out multi-domain Native-QSA snapshots ===", flush=True)
    capture_heldout_snapshots(model, full_layers, heldout_docs, args.heldout_dir, L_doc=32768)

    live_40l = None
    if not args.skip_live_40l:
        print("\n=== Step 2: Running 40L Live End-to-End LM Accuracy (Zero Shared Prefill) ===", flush=True)
        live_40l = eval_live_40l_accuracy(model, tok, full_layers, gauges_by_name, heldout_docs, L_pre=32768)

    # Free 40L model before offline snapshot evaluation to keep VRAM clean
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Step 3: Head-to-Head Offline Evaluation across ALL 6 Held-Out Suites (576 queries) ===", flush=True)
    offline_eval = eval_all_suites_offline(
        gauges_by_name, args.prose_64k_dir, args.prose_256k_dir, args.heldout_dir
    )

    payload = {
        "model": DEFAULT_MODEL,
        "legacy_gauge": args.legacy_gauge,
        "new_gauge": args.new_gauge,
        "code_gauge": args.code_gauge,
        "offline_6_suite_eval": offline_eval,
        "live_40l_e2e_accuracy": live_40l,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete calibration comparison -> {args.out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
