"""
Stage 0 (Qwen4-35B-A3B Native-QSA — Disjoint Calibration + Independent Eval Streams, ZERO QSA Bypass).

1. Calibration Split (two modes, both offline — NO online Chunk-0 runtime path):
   a) Bundled Multi-Domain Permissive Mix (`--cal-mix data/isoindex_calibration_mix.jsonl.gz` or `auto`):
      Runs exact native QSA independently per document across all 10 full-attention layers,
      accumulates per-domain exact float64 `IsoIndexMoments` (skipping `< --cal-q-min-pos` warmup
      queries so Sigma_Q captures the sparse-indexing regime), and applies offline NoPE mixture
      blending across domains (`ii.blend_domain_moments`) with RoPE pooled across all samples
      (or pinned via `--rope-mode`). Supports optional offline NoPE-only blending against a
      saved prior moments file (`--prior-moments` + `--nope-blend-weight`, freezing RoPE from
      the prior) and saves gauges to `.safetensors` (zero-pickle) or `.pt`.
   b) Legacy Paper Split (default when `--cal-mix` is omitted; corpus offset 0, L=65,536 MultiHopRAG):
      Reproduces the exact 10-layer paper gauges (`results/qwen4_35b_a3b_isoindex_gauges.pt`).

2. Eval Streams Split (corpus offset >= 100,000, L in {8K, 16K, 32K, 64K, 128K, 256K}):
   Captures 6 full-attention layers [3, 11, 19, 27, 35, 39] to `/tmp/isoindex_qwen4_kv/`
   with exact independent docs, stratified query positions hitting all 4 residues mod 4,
   and BOTH raw pre-norm/RoPE `index_q_raw` AND post-norm/RoPE `index_q`, `compressed_k`,
   `raw_index_k_tail`, `K`, `V`, `q_main`, and exact `out_qsa_bf16`.
"""
import argparse
import gc
import json
import os
import sys
import time
import types
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers.cache_utils import CacheLayerMixin
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

import isoindex_calibration as ic
import isoindex_cutedsl as ii
from qwen4_isoindex_common import (
    ALL_QSA_LAYERS,
    BUDGET_GROUPS,
    DEFAULT_CAL_MIX_PATH,
    DEFAULT_DOMAIN_WEIGHTS,
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    SAMPLE_LAYERS,
    load_calibration_mix,
    load_disjoint_tokens,
    load_moments,
    load_qwen4_model,
    make_hybrid_cache,
    native_qsa_exact_chunk_attn,
    save_gauges,
    save_moments,
)

CHUNK_SIZE = 4096
CAL_OFFSET = 0
CAL_LEN = 65536
EVAL_START_OFFSET = 100_000
DEFAULT_OUT_DIR = "/tmp/isoindex_qwen4_kv"
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"

# (L_doc, n_docs, q_per_doc, spacing) -> 16 queries per length across independent docs!
CAPTURE_PLAN = [
    (8192,   8, 2, 257),
    (16384,  8, 2, 257),
    (32768,  4, 4, 257),
    (65536,  4, 4, 257),
    (131072, 2, 8, 257),
    (262144, 2, 8, 257),
]


class NativeQSACaptureLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(
        self,
        layer_idx: int,
        total_len: int,
        device: torch.device,
        target_pos: list[int],
        save_cal: bool,
        cal_q_min_pos: int = 0,
        cal_q_stride: int = 16,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.total_len = total_len
        self.device = device
        self.target_pos = set(target_pos)
        self.save_cal = save_cal
        self.cal_q_min_pos = int(cal_q_min_pos)
        self.cal_q_stride = int(cal_q_stride)
        self.seq_len = 0
        self.k_buf = torch.empty((2, total_len, 256), device=device, dtype=torch.bfloat16)
        self.v_buf = torch.empty((2, total_len, 256), device=device, dtype=torch.bfloat16)
        self.comp_k = torch.empty((total_len // GROUP_SIZE, 128), device=device, dtype=torch.bfloat16)
        self.cal_q_idx = []
        self.saved_pos = []
        self.saved_q_main = []
        self.saved_iq_raw = []
        self.saved_iq_post = []
        self.saved_rk_tail = []
        self.saved_out_qsa = []

    def update(self, key_states, value_states, cache_kwargs=None):
        n = key_states.shape[2]
        s = self.seq_len
        self.k_buf[:, s : s + n, :].copy_(key_states[0])
        self.v_buf[:, s : s + n, :].copy_(value_states[0])
        self.seq_len = s + n
        return key_states, value_states

    def get_seq_length(self, cache_position=None):
        return self.seq_len

    def get_max_cache_shape(self):
        return self.total_len

    def get_max_length(self):
        return self.total_len

    def get_mask_sizes(self, cache_position):
        return self.seq_len + cache_position.shape[0], 0

    def lazy_initialization(self, key_states):
        pass


@torch.no_grad()
def _native_qsa_capture_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask=None,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    B, T_q = input_shape
    assert B == 1 and T_q % GROUP_SIZE == 0
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    lyr_c: NativeQSACaptureLayer = cache.layers[self.layer_idx]
    s0 = lyr_c.seq_len
    e0 = s0 + T_q
    lyr_c.update(key_states, value_states)

    idx = self.indexer
    qk = idx.index_qk_proj(hidden_states)
    iq_raw, rk_raw = torch.split(
        qk, [idx.index_n_heads * idx.index_head_dim, idx.index_kv_heads * idx.index_head_dim], dim=-1
    )
    iq_raw_3d = iq_raw.view(T_q, idx.index_n_heads, idx.index_head_dim)
    iq_post = idx.q_layernorm(iq_raw.view(1, T_q, idx.index_n_heads, idx.index_head_dim))
    iq_post = apply_rotary_pos_emb(iq_post, cos=cos, sin=sin, unsqueeze_dim=2)[0]  # [T_q, 4, 128]

    rk_grp = rk_raw.view(1, T_q // GROUP_SIZE, GROUP_SIZE, idx.index_head_dim)
    k_norm = idx.k_layernorm(rk_grp.float().mean(dim=2).to(rk_raw.dtype))
    k_comp = apply_rotary_pos_emb(
        k_norm.unsqueeze(2), cos=cos[:, ::GROUP_SIZE, :], sin=sin[:, ::GROUP_SIZE, :], unsqueeze_dim=2
    ).squeeze(2)[0]
    lyr_c.comp_k[s0 // GROUP_SIZE : e0 // GROUP_SIZE].copy_(k_comp)

    if lyr_c.save_cal:
        # Subsample query positions on global stride grid at/after cal_q_min_pos
        stride = lyr_c.cal_q_stride
        q_start = max(0, lyr_c.cal_q_min_pos - s0)
        if q_start < T_q:
            rem = (s0 + q_start) % stride
            if rem != 0:
                q_start += stride - rem
            if q_start < T_q:
                lyr_c.cal_q_idx.append(iq_post[q_start::stride].detach().cpu().clone())

    q_main_all = query_states[0].transpose(0, 1).contiguous()
    rk_2d = rk_raw[0]  # [T_q, 128]

    # Callback to save exact target query positions inside this chunk
    save_cb = None
    if lyr_c.target_pos and any(s0 <= p < e0 for p in lyr_c.target_pos):
        def _cb(blk_start: int, nb: int, o_fp32: torch.Tensor):
            for j in range(nb):
                p_abs = blk_start + j
                if p_abs in lyr_c.target_pos:
                    loc = p_abs - s0
                    g_start_loc = ((p_abs // GROUP_SIZE) * GROUP_SIZE) - s0
                    rk_tail = rk_2d[g_start_loc : g_start_loc + GROUP_SIZE].detach().cpu().clone()
                    lyr_c.saved_pos.append(p_abs)
                    lyr_c.saved_q_main.append(q_main_all[loc].detach().cpu().clone())
                    lyr_c.saved_iq_raw.append(iq_raw_3d[loc].detach().cpu().clone())
                    lyr_c.saved_iq_post.append(iq_post[loc].detach().cpu().clone())
                    lyr_c.saved_rk_tail.append(rk_tail)
                    lyr_c.saved_out_qsa.append(o_fp32[j].detach().cpu().clone())
        save_cb = _cb

    out_chunk = native_qsa_exact_chunk_attn(
        q_main_all, iq_post, lyr_c.k_buf, lyr_c.v_buf, lyr_c.comp_k,
        s0=s0, scaling=self.scaling, q_blk=64, save_cb=save_cb,
    )
    attn_output = out_chunk.unsqueeze(0).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def run_doc(
    model,
    full_layers,
    toks,
    target_layers,
    target_pos,
    save_cal: bool = False,
    cal_q_min_pos: int = 0,
    cal_q_stride: int = 16,
):
    L_doc = (int(toks.shape[0]) // GROUP_SIZE) * GROUP_SIZE
    toks = toks[:L_doc]
    target_set = set(target_layers)
    cache = make_hybrid_cache(
        model,
        full_layers,
        lambda li: NativeQSACaptureLayer(
            li,
            L_doc,
            model.model.layers[li].self_attn.q_proj.weight.device,
            target_pos=(target_pos if li in target_set else []),
            save_cal=(save_cal and li in target_set),
            cal_q_min_pos=cal_q_min_pos,
            cal_q_stride=cal_q_stride,
        ),
    )
    in_dev = model.model.embed_tokens.weight.device
    for s in range(0, L_doc, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, L_doc)
        inp = toks[s:e].unsqueeze(0).to(in_dev)
        cache_pos = torch.arange(s, e, device=in_dev, dtype=torch.long)
        with torch.no_grad():
            _ = model.model(
                input_ids=inp,
                attention_mask=DENSE_ATTN_MASK,
                cache=cache,
                cache_position=cache_pos,
                use_cache=True,
            )
    return cache


def _parse_domain_weights(spec: str | None) -> dict[str, float]:
    if not spec:
        return dict(DEFAULT_DOMAIN_WEIGHTS)
    s = spec.strip()
    if s.startswith("{"):
        return {str(k): float(v) for k, v in json.loads(s).items()}
    out = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def calibrate_from_mix(
    model,
    tok,
    full_layers: list[int],
    mix_path: str,
    domain_weights: dict[str, float],
    rope_mode: str = "pool",
    q_min_pos: int = 2048,
    q_stride: int = 16,
    max_doc_tokens: int = 16384,
    reg_frac: float = 1e-4,
    prior_moments_path: str | None = None,
    nope_blend_weight: float = 0.5,
) -> tuple[dict[int, ii.IsoIndexGauge], dict[int, ic.IsoIndexMoments], dict[str, str]]:
    """
    Streaming offline multi-domain calibration with decoupled NoPE mixture blending
    (strictly offline — NO online Chunk-0 path).
    """
    docs = load_calibration_mix(mix_path)
    # Skip 0-weight domains when RoPE does not need the full pool (e.g. prior NoPE-only specialization)
    if prior_moments_path is not None or rope_mode == "match_nope":
        active_doms = {k for k, v in domain_weights.items() if float(v) > 0.0}
        if active_doms:
            docs = [r for r in docs if str(r.get("domain", "default")) in active_doms]
    per_layer_dom_docs: dict[int, dict[str, list[ic.IsoIndexMoments]]] = {
        li: defaultdict(list) for li in full_layers
    }
    dom_tok_counts: dict[str, int] = defaultdict(int)
    dom_doc_counts: dict[str, int] = defaultdict(int)

    print(
        f"\n=== Multi-Domain Calibration Split: {len(docs)} docs from {mix_path} "
        f"(rope_mode={rope_mode}, q_min_pos={q_min_pos}, q_stride={q_stride}) ===",
        flush=True,
    )
    for d_i, rec in enumerate(docs):
        dom = str(rec.get("domain", "default"))
        doc_id = str(rec.get("doc_id", f"doc_{d_i:02d}"))
        ids = tok.encode(rec["text"], add_special_tokens=True)
        if max_doc_tokens > 0 and len(ids) > max_doc_tokens:
            ids = ids[:max_doc_tokens]
        L_doc = (len(ids) // GROUP_SIZE) * GROUP_SIZE
        if L_doc < GROUP_SIZE * 4:
            continue
        doc_q_min = q_min_pos if L_doc > q_min_pos + q_stride else 0
        toks = torch.tensor(ids[:L_doc], dtype=torch.long)
        cache = run_doc(
            model,
            full_layers,
            toks,
            full_layers,
            target_pos=[],
            save_cal=True,
            cal_q_min_pos=doc_q_min,
            cal_q_stride=q_stride,
        )
        for li in full_layers:
            lc: NativeQSACaptureLayer = cache.layers[li]
            q_cal = torch.cat(lc.cal_q_idx, dim=0).to(lc.device)
            m_doc = ic.compute_gauge_moments(q_cal, lc.comp_k).to(torch.device("cpu"))
            per_layer_dom_docs[li][dom].append(m_doc)
        dom_tok_counts[dom] += L_doc
        dom_doc_counts[dom] += 1
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [{d_i + 1:2d}/{len(docs)}] {doc_id:30s} domain={dom:12s} L={L_doc:6,d}", flush=True)

    prior_moments = load_moments(prior_moments_path, device="cpu") if prior_moments_path else None
    gauges: dict[int, ii.IsoIndexGauge] = {}
    final_moments: dict[int, ic.IsoIndexMoments] = {}
    for li in full_layers:
        dom_merged = {
            dom: ic.merge_gauge_moments(mlist, weights=None)
            for dom, mlist in per_layer_dom_docs[li].items()
        }
        if rope_mode == "pool":
            rope_w = None
        elif rope_mode == "prose":
            rope_w = {"prose": 1.0} if "prose" in dom_merged else None
        elif rope_mode == "match_nope":
            rope_w = domain_weights
        else:
            raise ValueError(f"Unknown rope_mode: {rope_mode}")

        m_blended = ic.blend_domain_moments(
            dom_merged,
            nope_weights=domain_weights,
            rope_weights=rope_w,
        )
        if prior_moments is not None and li in prior_moments:
            # Offline NoPE-only blending against prior moments (RoPE frozen from prior: w_rope=0.0!)
            m_blended = ic.blend_nope_moments(
                prior_moments[li],
                m_blended,
                w_nope=nope_blend_weight,
                w_rope=0.0,
            )
        final_moments[li] = m_blended
        dev_li = model.model.layers[li].self_attn.q_proj.weight.device
        gauges[li] = ic.fit_centered_bures_gauge_from_moments(m_blended, reg_frac=reg_frac, device=dev_li, gauge_cls=ii.IsoIndexGauge)

    meta = {
        "calibration_source": mix_path,
        "rope_mode": rope_mode,
        "domain_weights": json.dumps(domain_weights, sort_keys=True),
        "domain_tokens": json.dumps(dict(dom_tok_counts), sort_keys=True),
        "domain_docs": json.dumps(dict(dom_doc_counts), sort_keys=True),
        "q_min_pos": str(q_min_pos),
        "q_stride": str(q_stride),
        "reg_frac": str(reg_frac),
        "prior_moments": str(prior_moments_path or ""),
        "nope_blend_weight": str(nope_blend_weight if prior_moments is not None else 1.0),
    }
    return gauges, final_moments, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH, help="Output gauge path (.safetensors or .pt)")
    ap.add_argument("--cal-mix", default=None, help="Multi-domain calibration .jsonl/.jsonl.gz path, or 'auto' for bundled permissive mix")
    ap.add_argument("--domain-weights", default=None, help="NoPE domain blend weights (JSON or k=v,...; default prose=0.35,code=0.30,chat_tools=0.15,math=0.10,multilingual=0.10)")
    ap.add_argument("--rope-mode", choices=("pool", "prose", "match_nope"), default="pool", help="How to aggregate RoPE pair energies across domains (default: pool all samples)")
    ap.add_argument("--cal-q-min-pos", type=int, default=2048, help="Skip query positions below this index during multi-domain calibration")
    ap.add_argument("--cal-q-stride", type=int, default=16, help="Query subsampling stride during calibration")
    ap.add_argument("--cal-max-doc-tokens", type=int, default=16384, help="Max tokens per calibration doc (0 = unlimited)")
    ap.add_argument("--prior-moments", default=None, help="Optional saved IsoIndexMoments (.safetensors/.pt) for offline NoPE-only blending (RoPE frozen from prior)")
    ap.add_argument("--nope-blend-weight", type=float, default=0.5, help="Weight on current corpus NoPE moments when --prior-moments is supplied")
    ap.add_argument("--save-moments", default=None, help="Optional path (.safetensors or .pt) to save per-layer IsoIndexMoments for future offline NoPE blending")
    ap.add_argument("--cal-only", action="store_true")
    ap.add_argument("--skip-cal", action="store_true")
    ap.add_argument("--eval-start-offset", type=int, default=EVAL_START_OFFSET)
    ap.add_argument("--lengths", type=int, nargs="*", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.gauge_path) or ".", exist_ok=True)
    t_all = time.perf_counter()

    print(f"Loading {DEFAULT_MODEL} (100% Native QSA capture, ZERO bypass)...", flush=True)
    tok, model, full_layers = load_qwen4_model(DEFAULT_MODEL)
    assert full_layers == ALL_QSA_LAYERS, f"Unexpected full_layers: {full_layers}"
    for li in full_layers:
        attn = model.model.layers[li].self_attn
        attn.forward = types.MethodType(_native_qsa_capture_forward, attn)

    # Save exact layer metadata (all 10 QSA layers)
    inv_freq = model.model.rotary_emb.inv_freq.detach().cpu().clone()
    attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
    layer_meta = {
        "inv_freq": inv_freq,
        "attention_scaling": attn_scaling,
        "rms_norm_eps": float(model.config.rms_norm_eps),
    }
    for li in full_layers:
        attn = model.model.layers[li].self_attn
        idx = attn.indexer
        layer_meta[li] = {
            "scaling": float(attn.scaling),
            "q_layernorm_weight": idx.q_layernorm.weight.detach().float().cpu().clone(),
            "k_layernorm_weight": idx.k_layernorm.weight.detach().float().cpu().clone(),
        }
    torch.save(layer_meta, os.path.join(args.out_dir, "layer_meta.pt"))

    # ---- Step 1: Fit 10-layer IsoIndex gauges ----
    if not args.skip_cal:
        t0 = time.perf_counter()
        if args.cal_mix is not None:
            mix_path = DEFAULT_CAL_MIX_PATH if args.cal_mix == "auto" else args.cal_mix
            dom_w = _parse_domain_weights(args.domain_weights)
            gauges, moments, meta = calibrate_from_mix(
                model=model,
                tok=tok,
                full_layers=ALL_QSA_LAYERS,
                mix_path=mix_path,
                domain_weights=dom_w,
                rope_mode=args.rope_mode,
                q_min_pos=args.cal_q_min_pos,
                q_stride=args.cal_q_stride,
                max_doc_tokens=args.cal_max_doc_tokens,
                reg_frac=1e-4,
                prior_moments_path=args.prior_moments,
                nope_blend_weight=args.nope_blend_weight,
            )
            save_gauges(gauges, args.gauge_path, metadata=meta)
            if args.save_moments:
                save_moments(moments, args.save_moments, metadata=meta)
                print(f"Saved 10-layer moments -> {args.save_moments}", flush=True)
        else:
            print(f"\n=== Calibration Split: L={CAL_LEN}, offset={CAL_OFFSET} (all 10 QSA layers, legacy MultiHopRAG) ===", flush=True)
            cal_toks = load_disjoint_tokens(tok, CAL_LEN, CAL_OFFSET)
            cache = run_doc(model, full_layers, cal_toks, ALL_QSA_LAYERS, target_pos=[], save_cal=True)
            prior_moments = load_moments(args.prior_moments, device="cpu") if args.prior_moments else None
            gauges = {}
            moments = {}
            for li in ALL_QSA_LAYERS:
                lc: NativeQSACaptureLayer = cache.layers[li]
                q_cal = torch.cat(lc.cal_q_idx, dim=0).to(lc.device)
                m_cur = ic.compute_gauge_moments(q_cal, lc.comp_k).to(torch.device("cpu"))
                if prior_moments is not None and li in prior_moments:
                    m_cur = ic.blend_nope_moments(prior_moments[li], m_cur, w_nope=args.nope_blend_weight, w_rope=0.0)
                moments[li] = m_cur
                gauges[li] = ic.fit_centered_bures_gauge_from_moments(m_cur, reg_frac=1e-4, device=lc.device, gauge_cls=ii.IsoIndexGauge)
            save_gauges(gauges, args.gauge_path, metadata={"calibration_source": f"MultiHopRAG[{CAL_OFFSET}:{CAL_OFFSET+CAL_LEN}]"})
            if args.save_moments:
                save_moments(moments, args.save_moments, metadata={"calibration_source": f"MultiHopRAG[{CAL_OFFSET}:{CAL_OFFSET+CAL_LEN}]"})
            del cache
            gc.collect()
            torch.cuda.empty_cache()
        print(f"Saved 10-layer gauges -> {args.gauge_path} in {time.perf_counter() - t0:.1f}s", flush=True)
        if args.cal_only:
            return

    # ---- Step 2: Capture independent native-QSA eval streams ----
    cursor = args.eval_start_offset
    plan = [p for p in CAPTURE_PLAN if args.lengths is None or p[0] in args.lengths]
    for L_doc, n_docs, q_per_doc, spacing in plan:
        t0 = time.perf_counter()
        print(f"\n=== Capturing L={L_doc} ({n_docs} independent docs x {q_per_doc}q, start_offset={cursor}) ===", flush=True)
        for d_i in range(n_docs):
            # Vary base offset by d_i % 4 so all 4 residues mod 4 are covered even when q_per_doc=2!
            q_pos_list = sorted([L_doc - 1 - (d_i % GROUP_SIZE) - i * spacing for i in range(q_per_doc)])
            toks = load_disjoint_tokens(tok, L_doc, cursor)
            cursor += L_doc
            cache = run_doc(model, full_layers, toks, SAMPLE_LAYERS, target_pos=q_pos_list, save_cal=False)
            for li in SAMPLE_LAYERS:
                lc: NativeQSACaptureLayer = cache.layers[li]
                assert len(lc.saved_pos) == q_per_doc, f"L{li} d{d_i}: {len(lc.saved_pos)} != {q_per_doc}"
                payload = {
                    "L_doc": L_doc,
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
                torch.save(payload, os.path.join(args.out_dir, f"L{L_doc}_d{d_i}_L{li}.pt"))
            del cache
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  L={L_doc} doc {d_i+1}/{n_docs} saved ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"\nSTAGE 0 COMPLETE in {time.perf_counter() - t_all:.1f}s -> {args.out_dir} (end_offset={cursor})", flush=True)


if __name__ == "__main__":
    main()
