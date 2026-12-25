"""
Shared helpers for Qwen4-35B-A3B Native-QSA + IsoIndex CuTeDSL Benchmark Suite.
ZERO QSA bypass anywhere: all prefill, capture, and decode trajectories run true native QSA.
"""
from __future__ import annotations

import gc
import glob
import gzip
import json
import math
import os
import subprocess
import threading
import time
import types
from typing import Callable

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
from transformers.cache_utils import CacheLayerMixin, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    apply_rotary_pos_emb,
)

import isoindex_calibration as ic
import isoindex_cutedsl as ii

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
SAMPLE_LAYERS = [3, 11, 19, 27, 35, 39]
ALL_QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
DENSE_ATTN_MASK = {"indexed_attention": None, "linear_attention": None}

GROUP_SIZE = 4
BUDGET_GROUPS = 512
PAGE_SIZE = 128
COMP_PAGE_SIZE = PAGE_SIZE // GROUP_SIZE  # 32

_GPU_UUIDS_CACHE: list[str] | None = None


def _query_gpu_uuids() -> list[str]:
    """Dynamically query physical GPU UUIDs from nvidia-smi (portable across hosts)."""
    global _GPU_UUIDS_CACHE
    if _GPU_UUIDS_CACHE is not None:
        return _GPU_UUIDS_CACHE
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                rows.append((int(parts[0]), parts[1]))
        rows.sort(key=lambda x: x[0])
        _GPU_UUIDS_CACHE = [u for _, u in rows]
    except Exception:
        _GPU_UUIDS_CACHE = []
    return _GPU_UUIDS_CACHE


def _hf_offline() -> bool:
    return os.environ.get("ISOINDEX_OFFLINE", "0").strip().lower() in ("1", "true", "yes")


def _hf_hub_dir() -> str:
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return os.path.join(env_home, "hub")
    if os.path.isdir("/cache/huggingface/hub"):
        return "/cache/huggingface/hub"
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def find_corpus_paths() -> tuple[str, str]:
    """Resolve MultiHopRAG & GovReport eval corpora (auto-downloading via HF Hub unless ISOINDEX_OFFLINE=1)."""
    hub = _hf_hub_dir()
    mhr = sorted(glob.glob(os.path.join(hub, "datasets--yixuantt--MultiHopRAG", "snapshots", "*", "corpus.json")))
    gov = sorted(glob.glob(os.path.join(hub, "datasets--ccdv--govreport-summarization", "snapshots", "*", "document", "test-*.parquet")))
    offline = _hf_offline()
    if not mhr:
        if offline:
            raise FileNotFoundError(
                f"MultiHopRAG corpus.json not found under {hub}. "
                "Run `python scripts/build_calibration_corpus.py --download-paper-eval`."
            )
        mhr_path = hf_hub_download("yixuantt/MultiHopRAG", "corpus.json", repo_type="dataset")
    else:
        mhr_path = mhr[-1]
    if not gov:
        if offline:
            raise FileNotFoundError(
                f"GovReport test parquet not found under {hub}. "
                "Run `python scripts/build_calibration_corpus.py --download-paper-eval`."
            )
        gov_path = hf_hub_download("ccdv/govreport-summarization", "document/test-00000-of-00001.parquet", repo_type="dataset")
    else:
        gov_path = gov[-1]
    return mhr_path, gov_path


def load_qwen4_tokenizer(model_name: str = DEFAULT_MODEL):
    offline = _hf_offline()
    try:
        snap_dir = snapshot_download(model_name, local_files_only=True)
        local_ok = True
    except Exception:
        if offline:
            raise
        snap_dir = snapshot_download(model_name, local_files_only=False)
        local_ok = False
    compat_dir = os.path.join(snap_dir, "tokenizer-compat")
    if os.path.isdir(compat_dir):
        return AutoTokenizer.from_pretrained(compat_dir, local_files_only=local_ok or offline)
    return AutoTokenizer.from_pretrained(snap_dir, local_files_only=local_ok or offline)


def load_disjoint_tokens(tok, needed_total: int, start_offset: int = 0) -> torch.Tensor:
    toks, _ = load_disjoint_tokens_with_provenance(tok, needed_total, start_offset)
    return toks


def load_disjoint_tokens_with_provenance(tok, needed_total: int, start_offset: int = 0) -> tuple[torch.Tensor, dict]:
    mhr_path, gov_path = find_corpus_paths()
    corpus = json.load(open(mhr_path))
    ids: list[int] = []
    for art in corpus:
        txt = f"\n\n### {art.get('title', '')}\n{art.get('body', '')}"
        ids.extend(tok.encode(txt, add_special_tokens=(len(ids) == 0)))
        if len(ids) >= start_offset + needed_total:
            break
    mhr_end = len(ids)
    if len(ids) < start_offset + needed_total:
        import pyarrow.parquet as pq
        reps = pq.read_table(gov_path, columns=["report"])["report"].to_pylist()
        for r in reps:
            ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
            if len(ids) >= start_offset + needed_total:
                break
    assert len(ids) >= start_offset + needed_total, f"Corpus too short: {len(ids)} < {start_offset + needed_total}"
    end_offset = start_offset + needed_total
    mhr_in_slice = max(0, min(end_offset, mhr_end) - start_offset)
    gov_in_slice = needed_total - mhr_in_slice
    prov = {
        "start_offset": start_offset,
        "end_offset": end_offset,
        "total_tokens": needed_total,
        "multihoprag_tokens": mhr_in_slice,
        "govreport_tokens": gov_in_slice,
    }
    return torch.tensor(ids[start_offset:end_offset], dtype=torch.long), prov


def load_reverse_govreport_tokens(tok, needed_total: int, start_doc_from_end: int = 0) -> torch.Tensor:
    """Strictly disjoint reverse-ordered GovReport haystack pool for NIAH / RULER."""
    _, gov_path = find_corpus_paths()
    import pyarrow.parquet as pq
    reps = pq.read_table(gov_path, columns=["report"])["report"].to_pylist()
    reps = list(reversed(reps))[start_doc_from_end:]
    ids: list[int] = []
    for r in reps:
        ids.extend(tok.encode("\n\n" + r, add_special_tokens=False))
        if len(ids) >= needed_total:
            break
    assert len(ids) >= needed_total
    return torch.tensor(ids[:needed_total], dtype=torch.long)


def load_qwen4_model(model_name: str = DEFAULT_MODEL, max_gpu_gib: str = "55GiB"):
    tok = load_qwen4_tokenizer(model_name)
    local_only = _hf_offline()
    if torch.cuda.device_count() == 1:
        # Single 96 GiB GPU (e.g. CUDA_VISIBLE_DEVICES=0): keep ALL 40 compute layers (65.2 GiB)
        # on GPU and place ONLY the 38.2 GiB layer-1 n-gram PLE lookup table on CPU RAM!
        dev_map = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.hyper_connection_mixer": 0,
            "lm_head": 0,
            "model.layers.1.linear_attn": 0,
            "model.layers.1.mlp": 0,
            "model.layers.1.attn_hyper_connection": 0,
            "model.layers.1.mlp_hyper_connection": 0,
            "model.layers.1.ple.ple_embedding": "cpu",
            "model.layers.1.ple.key_proj": 0,
            "model.layers.1.ple.value_proj": 0,
            "model.layers.1.ple.norm_key": 0,
            "model.layers.1.ple.norm_query": 0,
            "model.layers.1.ple.norm_conv": 0,
            "model.layers.1.ple.conv1d": 0,
        }
        for i in range(40):
            if i != 1:
                dev_map[f"model.layers.{i}"] = 0
        model = Qwen4MoeForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map=dev_map,
            local_files_only=local_only,
        ).eval()
        # Keep the 38.2 GiB n-gram embedding table permanently on CPU RAM (never onloaded to GPU!);
        # Qwen4MoeTextNGramEmbedding.forward natively handles `ngram_ids.to(cpu) -> .to(cuda:0)`!
        from accelerate.hooks import remove_hook_from_module
        ple_emb = model.model.layers[1].ple.ple_embedding
        remove_hook_from_module(ple_emb, recurse=True)
        for name, buf in ple_emb.named_buffers():
            if not name.startswith("ngram_embedding."):
                buf.data = buf.data.to("cuda:0")
        if hasattr(ple_emb, "layer_multipliers"):
            ple_emb.layer_multipliers.data = ple_emb.layer_multipliers.data.to("cuda:0")
    else:
        n_devs = torch.cuda.device_count()
        max_mem = {d: max_gpu_gib for d in range(n_devs)}
        max_mem["cpu"] = "120GiB"
        model = Qwen4MoeForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="balanced",
            max_memory=max_mem,
            local_files_only=local_only,
        ).eval()
    full_layers = [i for i, lt in enumerate(model.config.layer_types) if lt in ("full_attention", "indexed_attention")]
    return tok, model, full_layers


def make_hybrid_cache(model, full_layers: list[int], layer_factory: Callable[[int], CacheLayerMixin]) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    for li in full_layers:
        cache.layers[li] = layer_factory(li)
    return cache


@torch.no_grad()
def snapshot_linear_states(cache: DynamicCache, full_layers: list[int]) -> dict:
    full_set = set(full_layers)
    snap = {}
    for li, lyr in enumerate(cache.layers):
        if li in full_set:
            continue
        snap[li] = {
            "number_of_states": lyr.number_of_states,
            "device": lyr.device,
            "dtype": lyr.dtype,
            "conv_states": {si: (t.clone() if t is not None else None) for si, t in lyr.conv_states.items()},
            "recurrent_states": {si: (t.clone() if t is not None else None) for si, t in lyr.recurrent_states.items()},
            "has_previous_state": dict(lyr.has_previous_state),
            "is_conv_states_initialized": dict(lyr.is_conv_states_initialized),
            "is_recurrent_states_initialized": dict(lyr.is_recurrent_states_initialized),
            "conv_kernel_size": dict(lyr.conv_kernel_size),
            "cumulative_length_linear": lyr.cumulative_length_linear.clone(),
        }
    return snap


@torch.no_grad()
def restore_linear_states(cache: DynamicCache, snap: dict):
    for li, st in snap.items():
        lyr = cache.layers[li]
        lyr.device = st["device"]
        lyr.dtype = st["dtype"]
        for si, saved in st["conv_states"].items():
            if saved is not None:
                cur = lyr.conv_states.get(si)
                if cur is None or cur.shape != saved.shape or cur.dtype != saved.dtype or cur.device != saved.device:
                    lyr.conv_states[si] = saved.clone()
                else:
                    cur.copy_(saved)
            else:
                lyr.conv_states[si] = None
        for si, saved in st["recurrent_states"].items():
            if saved is not None:
                cur = lyr.recurrent_states.get(si)
                if cur is None or cur.shape != saved.shape or cur.dtype != saved.dtype or cur.device != saved.device:
                    lyr.recurrent_states[si] = saved.clone()
                else:
                    cur.copy_(saved)
            else:
                lyr.recurrent_states[si] = None
        lyr.has_previous_state = dict(st["has_previous_state"])
        lyr.is_conv_states_initialized = dict(st["is_conv_states_initialized"])
        lyr.is_recurrent_states_initialized = dict(st["is_recurrent_states_initialized"])
        lyr.conv_kernel_size = dict(st["conv_kernel_size"])
        if lyr.cumulative_length_linear.device != st["cumulative_length_linear"].device:
            lyr.cumulative_length_linear = st["cumulative_length_linear"].clone()
        else:
            lyr.cumulative_length_linear.copy_(st["cumulative_length_linear"])


def measure_linear_state_bytes(cache: DynamicCache, full_layers: list[int]) -> int:
    full_set = set(full_layers)
    total = 0
    for li, lyr in enumerate(cache.layers):
        if li in full_set:
            continue
        for t in lyr.conv_states.values():
            if t is not None:
                total += t.numel() * t.element_size()
        for t in lyr.recurrent_states.values():
            if t is not None:
                total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def build_qsa_rope_tables(
    inv_freq: torch.Tensor, max_seq_len: int, device: torch.device, attention_scaling: float = 1.0
):
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq.to(device=device, dtype=torch.float32)[None, :]
    scale = float(attention_scaling)
    return (freqs.cos() * scale).contiguous(), (freqs.sin() * scale).contiguous()


@torch.no_grad()
def compress_qsa_groups_gpu(
    raw_k: torch.Tensor,
    start_pos: int,
    k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eps: float = 1e-6,
    compress_ratio: int = 4,
) -> torch.Tensor:
    T, D_idx = raw_k.shape
    assert T % compress_ratio == 0 and start_pos % compress_ratio == 0
    n_groups = T // compress_ratio
    if n_groups == 0:
        return torch.empty((0, D_idx), device=raw_k.device, dtype=torch.bfloat16)
    pooled = raw_k.view(n_groups, compress_ratio, D_idx).float().mean(dim=1).to(torch.bfloat16)
    pf = pooled.float()
    inv_rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = (pf * inv_rms * (1.0 + k_norm_weight.float())).to(torch.bfloat16)
    half_rot = rope_cos.shape[1]
    rot_dim = half_rot * 2
    g_pos = start_pos + torch.arange(n_groups, device=raw_k.device, dtype=torch.long) * compress_ratio
    c = rope_cos[g_pos]
    s = rope_sin[g_pos]
    x1 = normed[:, :half_rot].float()
    x2 = normed[:, half_rot:rot_dim].float()
    r1 = (x1 * c - x2 * s).to(torch.bfloat16)
    r2 = (x2 * c + x1 * s).to(torch.bfloat16)
    return torch.cat([r1, r2, normed[:, rot_dim:]], dim=-1).contiguous()


@torch.no_grad()
def native_qsa_exact_chunk_attn(
    q_main_all: torch.Tensor,  # [T_q, 16, 256] BF16
    iq_post: torch.Tensor,     # [T_q, 4, 128] BF16 (post norm + RoPE)
    k_buf: torch.Tensor,       # [2, total_len, 256] BF16
    v_buf: torch.Tensor,       # [2, total_len, 256] BF16
    comp_k: torch.Tensor,      # [total_len // 4, 128] BF16
    s0: int,
    scaling: float,
    q_blk: int = 64,
    save_cb: Callable | None = None,
) -> torch.Tensor:
    """Exact native QSA sparse causal attention over chunk [s0, s0 + T_q) without O(T^2) mask OOM."""
    T_q = q_main_all.shape[0]
    dev = q_main_all.device
    out_chunk = torch.empty((T_q, 16, 256), device=dev, dtype=torch.bfloat16)
    inv_sqrt_d = 1.0 / math.sqrt(128.0)
    g_offsets = torch.arange(GROUP_SIZE, device=dev, dtype=torch.long)
    tail_offsets = torch.arange(GROUP_SIZE - 1, device=dev, dtype=torch.long)

    for qs in range(0, T_q, q_blk):
        qe = min(qs + q_blk, T_q)
        nb = qe - qs
        pos_abs = torch.arange(s0 + qs, s0 + qe, device=dev, dtype=torch.long)
        q_counts = pos_abs + 1
        comp_groups = q_counts // GROUP_SIZE

        if int(comp_groups[-1].item()) <= BUDGET_GROUPS:
            kv_end = s0 + qe
            q_b = q_main_all[qs:qe].view(nb, 2, 8, 256).float()
            k_b = k_buf[:, :kv_end, :].float()
            v_b = v_buf[:, :kv_end, :].float()
            sc = torch.einsum("qhgd,hkd->qhgk", q_b, k_b) * scaling
            kv_pos = torch.arange(kv_end, device=dev, dtype=torch.long)
            sc = sc.masked_fill((kv_pos[None, :] > pos_abs[:, None])[:, None, None, :], -float("inf"))
            probs = torch.softmax(sc, dim=-1)
            o_fp32 = torch.einsum("qhgk,hkd->qhgd", probs, v_b).reshape(nb, 16, 256)
            out_chunk[qs:qe] = o_fp32.to(torch.bfloat16)
            if save_cb is not None:
                save_cb(s0 + qs, nb, o_fp32)
            continue

        G_max = int(comp_groups[-1].item())
        iq_b = iq_post[qs:qe]
        sc_idx = torch.matmul(iq_b.reshape(nb * 4, 128).float(), comp_k[:G_max].float().T).view(nb, 4, G_max)
        scores = sc_idx.relu().sum(dim=1) * inv_sqrt_d
        cand = torch.arange(G_max, device=dev, dtype=torch.long)
        scores = scores.masked_fill(cand[None, :] >= comp_groups[:, None], -float("inf"))
        top_g = torch.topk(scores, k=BUDGET_GROUPS, dim=-1, largest=True, sorted=False).indices

        tok_main = (top_g[:, :, None] * GROUP_SIZE + g_offsets[None, None, :]).reshape(nb, BUDGET_GROUPS * GROUP_SIZE)
        tail_idx = comp_groups[:, None] * GROUP_SIZE + tail_offsets[None, :]
        tail_invalid = tail_idx >= q_counts[:, None]
        sel_idx = torch.cat([tok_main, tail_idx.masked_fill(tail_invalid, 0)], dim=-1)
        sel_invalid = torch.cat(
            [torch.zeros((nb, BUDGET_GROUPS * GROUP_SIZE), device=dev, dtype=torch.bool), tail_invalid], dim=-1
        )

        k_sel = k_buf[:, sel_idx, :].permute(1, 0, 2, 3)
        v_sel = v_buf[:, sel_idx, :].permute(1, 0, 2, 3)
        q_b = q_main_all[qs:qe].view(nb, 2, 8, 256).float()
        logits = torch.einsum("qhgd,qhkd->qhgk", q_b, k_sel.float()) * scaling
        logits = logits.masked_fill(sel_invalid[:, None, None, :], -float("inf"))
        probs = torch.softmax(logits, dim=-1)
        o_fp32 = torch.einsum("qhgk,qhkd->qhgd", probs, v_sel.float()).reshape(nb, 16, 256)
        out_chunk[qs:qe] = o_fp32.to(torch.bfloat16)
        if save_cb is not None:
            save_cb(s0 + qs, nb, o_fp32)

    return out_chunk


DEFAULT_CAL_MIX_PATH = "data/isoindex_calibration_mix.jsonl.gz"
DEFAULT_DOMAIN_WEIGHTS = {
    "prose": 0.35,
    "code": 0.30,
    "chat_tools": 0.15,
    "math": 0.10,
    "multilingual": 0.10,
}

_GAUGE_FIELDS = ("mu_k_nope", "gq_rope", "gk_rope", "GQ_nope", "GK_nope", "rad128")
_MOMENT_TENSOR_FIELDS = ("mu_k_nope", "cov_k_nope", "k_pair", "cov_q_nope", "q_pair")


def load_calibration_mix(path: str = DEFAULT_CAL_MIX_PATH) -> list[dict]:
    """Load bundled or custom IsoIndex calibration corpus (.jsonl.gz or .jsonl)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Calibration corpus not found at {path}. Run `python scripts/build_calibration_corpus.py` "
            f"or pass `--cal-mix <path>`."
        )
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if path.endswith(".gz") else (lambda p: open(p, "r", encoding="utf-8"))
    docs = []
    with opener(path) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    if not docs:
        raise ValueError(f"Calibration corpus {path} is empty")
    return docs


def save_gauges(gauges: dict[int, ii.IsoIndexGauge], path: str, metadata: dict[str, str] | None = None):
    """Save per-layer IsoIndexGauge dict to `.safetensors` (zero-pickle) or `.pt`."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith(".safetensors"):
        from safetensors.torch import save_file

        flat: dict[str, torch.Tensor] = {}
        for li in sorted(gauges.keys()):
            g = gauges[li]
            for fld in _GAUGE_FIELDS:
                flat[f"layer_{int(li)}.{fld}"] = getattr(g, fld).detach().cpu().contiguous()
        meta = {"format": "isoindex_gauge_v1", "layers": ",".join(str(int(li)) for li in sorted(gauges.keys()))}
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        save_file(flat, path, metadata=meta)
        return

    payload = {
        int(li): {fld: getattr(g, fld).detach().cpu() for fld in _GAUGE_FIELDS}
        for li, g in gauges.items()
    }
    torch.save(payload, path)


def load_gauges(path: str, device_map: dict[int, torch.device] | torch.device) -> dict[int, ii.IsoIndexGauge]:
    """Load per-layer IsoIndexGauge dict from `.safetensors` or `.pt`."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        flat = load_file(path, device="cpu")
        grouped: dict[int, dict[str, torch.Tensor]] = {}
        for k, t in flat.items():
            prefix, fld = k.split(".", 1)
            li = int(prefix.replace("layer_", ""))
            grouped.setdefault(li, {})[fld] = t
        raw = grouped
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)

    out = {}
    for li, d in raw.items():
        li_int = int(li)
        dev = device_map[li_int] if isinstance(device_map, dict) else device_map
        out[li_int] = ii.IsoIndexGauge(
            mu_k_nope=d["mu_k_nope"].to(dev).contiguous(),
            gq_rope=d["gq_rope"].to(dev).contiguous(),
            gk_rope=d["gk_rope"].to(dev).contiguous(),
            GQ_nope=d["GQ_nope"].to(dev).contiguous(),
            GK_nope=d["GK_nope"].to(dev).contiguous(),
            rad128=d["rad128"].to(dev).contiguous(),
        )
    return out


def save_moments(moments: dict[int, ic.IsoIndexMoments], path: str, metadata: dict[str, str] | None = None):
    """Save per-layer float64 IsoIndexMoments (for offline NoPE-only blending) to `.safetensors` or `.pt`."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith(".safetensors"):
        from safetensors.torch import save_file

        flat: dict[str, torch.Tensor] = {}
        for li in sorted(moments.keys()):
            m = moments[li]
            for fld in _MOMENT_TENSOR_FIELDS:
                flat[f"layer_{int(li)}.{fld}"] = getattr(m, fld).detach().to(device="cpu", dtype=torch.float64).contiguous()
            flat[f"layer_{int(li)}.counts"] = torch.tensor([float(m.n_k), float(m.n_q)], dtype=torch.float64)
        meta = {"format": "isoindex_moments_v1", "layers": ",".join(str(int(li)) for li in sorted(moments.keys()))}
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        save_file(flat, path, metadata=meta)
        return

    payload = {
        int(li): {
            "n_k": float(m.n_k),
            "n_q": float(m.n_q),
            **{fld: getattr(m, fld).detach().to(device="cpu", dtype=torch.float64).contiguous() for fld in _MOMENT_TENSOR_FIELDS},
        }
        for li, m in moments.items()
    }
    torch.save(payload, path)


def load_moments(path: str, device: torch.device | str = "cpu") -> dict[int, ic.IsoIndexMoments]:
    """Load per-layer float64 IsoIndexMoments from `.safetensors` or `.pt`."""
    dev = torch.device(device)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        flat = load_file(path, device="cpu")
        grouped: dict[int, dict[str, torch.Tensor]] = {}
        for k, t in flat.items():
            prefix, fld = k.split(".", 1)
            li = int(prefix.replace("layer_", ""))
            grouped.setdefault(li, {})[fld] = t
        out = {}
        for li, d in grouped.items():
            counts = d["counts"].tolist()
            out[int(li)] = ic.IsoIndexMoments(
                n_k=float(counts[0]),
                mu_k_nope=d["mu_k_nope"].to(device=dev, dtype=torch.float64).contiguous(),
                cov_k_nope=d["cov_k_nope"].to(device=dev, dtype=torch.float64).contiguous(),
                k_pair=d["k_pair"].to(device=dev, dtype=torch.float64).contiguous(),
                n_q=float(counts[1]),
                cov_q_nope=d["cov_q_nope"].to(device=dev, dtype=torch.float64).contiguous(),
                q_pair=d["q_pair"].to(device=dev, dtype=torch.float64).contiguous(),
            )
        return out

    raw = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for li, d in raw.items():
        out[int(li)] = ic.IsoIndexMoments(
            n_k=float(d["n_k"]),
            mu_k_nope=d["mu_k_nope"].to(device=dev, dtype=torch.float64).contiguous(),
            cov_k_nope=d["cov_k_nope"].to(device=dev, dtype=torch.float64).contiguous(),
            k_pair=d["k_pair"].to(device=dev, dtype=torch.float64).contiguous(),
            n_q=float(d["n_q"]),
            cov_q_nope=d["cov_q_nope"].to(device=dev, dtype=torch.float64).contiguous(),
            q_pair=d["q_pair"].to(device=dev, dtype=torch.float64).contiguous(),
        )
    return out


def query_gpu_telemetry(dev_idx: int | None = None) -> list[str]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,clocks.gr,clocks.mem,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader",
    ]
    if dev_idx is not None:
        cmd[1:1] = ["-i", str(dev_idx)]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5)
        return [line.strip() for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def physical_gpu_indices() -> list[int]:
    """Return physical nvidia-smi GPU indices corresponding to CUDA_VISIBLE_DEVICES."""
    uuids = _query_gpu_uuids()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        out = []
        for tok in cvd.split(","):
            tok = tok.strip()
            if tok.isdigit():
                out.append(int(tok))
            elif tok in uuids:
                out.append(uuids.index(tok))
        if out:
            return out
    return list(range(torch.cuda.device_count()))


def _clock_lock_disabled(mhz: int | None = None) -> bool:
    if mhz is not None and int(mhz) <= 0:
        return True
    return os.environ.get("ISOINDEX_LOCK_CLOCKS", "1").strip().lower() in ("0", "false", "no")


def lock_gpu_clocks(mhz: int = 2200, phys_indices: list[int] | None = None):
    if _clock_lock_disabled(mhz):
        print("Clock locking disabled (ISOINDEX_LOCK_CLOCKS=0 or mhz<=0); running unlocked.", flush=True)
        return
    idxs = phys_indices if phys_indices is not None else physical_gpu_indices()
    uuids = _query_gpu_uuids()
    for idx in idxs:
        gpu_id = uuids[idx] if idx < len(uuids) else str(idx)
        try:
            subprocess.run(
                ["sudo", "-n", "/usr/bin/nvidia-smi", "--id", gpu_id, f"--lock-gpu-clocks={mhz},{mhz}"],
                check=True,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception:
            try:
                subprocess.run(
                    ["nvidia-smi", "--id", gpu_id, f"--lock-gpu-clocks={mhz},{mhz}"],
                    check=True,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except Exception as e:
                print(
                    f"WARNING: Could not lock GPU {idx} clocks to {mhz} MHz ({e}); continuing unlocked.",
                    flush=True,
                )
                return
    print(f"Locked GPU(s) {idxs} clocks to {mhz} MHz: {[query_gpu_telemetry(i) for i in idxs]}", flush=True)


def reset_gpu_clocks(phys_indices: list[int] | None = None):
    if _clock_lock_disabled(None):
        return
    idxs = phys_indices if phys_indices is not None else physical_gpu_indices()
    uuids = _query_gpu_uuids()
    for idx in idxs:
        gpu_id = uuids[idx] if idx < len(uuids) else str(idx)
        for cmd in (
            ["sudo", "-n", "/usr/bin/nvidia-smi", "--id", gpu_id, "--reset-gpu-clocks"],
            ["nvidia-smi", "--id", gpu_id, "--reset-gpu-clocks"],
        ):
            try:
                subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True)
                break
            except Exception:
                continue
    print(f"Reset GPU(s) {idxs} clocks: {[query_gpu_telemetry(i) for i in idxs]}", flush=True)


class TelemetryMonitor:
    """Lightweight background sampler recording actual in-run GPU clock, power, and temperature."""

    def __init__(self, dev_indices: list[int] | None = None, interval_s: float = 0.5):
        self.dev_indices = dev_indices if dev_indices is not None else physical_gpu_indices()
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: dict[int, list[tuple[float, float, float]]] = {di: [] for di in self.dev_indices}

    def _poll_once(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,clocks.gr,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=3)
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 4:
                    idx = int(parts[0])
                    if idx in self._samples:
                        self._samples[idx].append((float(parts[1]), float(parts[2]), float(parts[3])))
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def start(self):
        self._samples = {di: [] for di in self.dev_indices}
        self._stop.clear()
        self._poll_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._poll_once()
        summary = {}
        for di, rows in self._samples.items():
            if not rows:
                continue
            clks = sorted(r[0] for r in rows)
            pwrs = sorted(r[1] for r in rows)
            tmps = sorted(r[2] for r in rows)
            n = len(rows)
            summary[f"gpu_{di}"] = {
                "n_samples": n,
                "clock_min_mhz": round(clks[0], 1),
                "clock_med_mhz": round(clks[n // 2], 1),
                "clock_max_mhz": round(clks[-1], 1),
                "power_med_w": round(pwrs[n // 2], 1),
                "power_max_w": round(pwrs[-1], 1),
                "temp_max_c": round(tmps[-1], 1),
            }
        return summary


@torch.no_grad()
def presoak_gpus(seconds: float = 30.0, dev_indices: list[int] | None = None):
    if seconds <= 0:
        return
    if dev_indices is None:
        dev_indices = list(range(torch.cuda.device_count()))
    devs = [torch.device(f"cuda:{d}") for d in dev_indices]
    mats = [
        (
            torch.randn((4096, 4096), device=d, dtype=torch.bfloat16),
            torch.randn((4096, 4096), device=d, dtype=torch.bfloat16),
        )
        for d in devs
    ]
    t0 = time.perf_counter()
    print(f"Pre-soaking GPU(s) {dev_indices} for {seconds:.0f}s...", flush=True)
    while time.perf_counter() - t0 < seconds:
        for (a, b), d in zip(mats, devs):
            with torch.cuda.device(d):
                _ = a @ b
        for d in devs:
            torch.cuda.synchronize(d)
    del mats
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Post-soak telemetry: {query_gpu_telemetry()}", flush=True)


def sync_all():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


# =============================================================================
# Unified Production-Kernel E2E Chunked Prefill + Live Decode Layer
# (ZERO shadow BF16 KV buffers, ZERO shared BF16 prefill crutch!)
# Used identically across Stage 1 (TTFT), Stage 2 (Accuracy), and Stage 4 (NIAH/RULER).
# =============================================================================

PREFILL_Q_BLK = 512


def method_spec(method: str) -> tuple[str, bool, int, float]:
    """Return (kv_fmt, is_iso, lsb_bits, z_param) for any benchmark method name."""
    if method == "qsa_bf16":
        return "bfloat16", False, 0, 0.0
    if method in ("qsa_fp8", "qsa_fp8_tc"):
        return "float8_e4m3fn", False, 0, 0.0
    if method == "qsa_nvfp4":
        return "nvfp4_4o6kv", False, 0, 0.0
    if method in ("iso_fast_bf16",):
        return "bfloat16", True, 2, 1.0
    if method in ("iso_bal_bf16",):
        return "bfloat16", True, 4, 1.0
    if method in ("iso_acc_bf16",):
        return "bfloat16", True, 4, 1.5
    if method in ("iso_fast_nvfp4", "isoindex_2p2_nvfp4"):
        return "nvfp4_4o6kv", True, 2, 1.0
    if method in ("iso_bal_nvfp4", "isoindex_2p4_nvfp4"):
        return "nvfp4_4o6kv", True, 4, 1.0
    if method in ("iso_acc_nvfp4",):
        return "nvfp4_4o6kv", True, 4, 1.5
    raise ValueError(f"Unknown method: {method}")


class NativeQSAMethodLayer(CacheLayerMixin):
    """
    Single-request native QSA layer holding ONLY the target method's quantized main KV cache
    and target indexer cache (zero shadow BF16 buffers!). Supports both chunked prefill
    (`qsa.launch_sparse_paged_gqa(..., direct=True)`) and live 1-token decode.
    """
    is_sliding = False

    def __init__(
        self,
        layer_idx: int,
        method: str,
        max_len: int,
        dev: torch.device,
        pd_decl,
        b12x_plan,  # (caps, decl) or None for iso_*
        gauge: ii.IsoIndexGauge | None,
        shared_iso_ws_pref: ii.IsoIndexWorkspace | None,
        shared_iso_ws_dec: ii.IsoIndexWorkspace | None,
        qw: torch.Tensor,
        kw: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rms_eps: float,
        record_pack_events: bool = False,
        b12x_prefill_plan=None,       # Optional (caps_p, decl_p) for 100% native b12x prefill!
        shared_b12x_pref_scratch=None,
        shared_b12x_pref_sel=None,
        shared_b12x_pref_out=None,
    ):
        super().__init__()
        from b12x.attention import qsa

        self.layer_idx = layer_idx
        self.method = method
        self.kv_fmt, self.is_iso, self.lsb_bits, self.z_param = method_spec(method)
        self.max_len = ((max_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        self.n_pages = self.max_len // PAGE_SIZE
        self.dev = dev
        self.pd_decl = pd_decl
        self.gauge = gauge
        self.iso_ws_pref = shared_iso_ws_pref
        self.iso_ws_dec = shared_iso_ws_dec
        self.qw = qw
        self.kw = kw
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self.rms_eps = rms_eps
        self.record_pack_events = record_pack_events
        self.pack_events: list[tuple] = []
        self.seq_len = 0
        self.b12x_prefill_binding = None
        self.b12x_pref_out = shared_b12x_pref_out
        self.b12x_pref_max_q = 0

        # Allocate ONLY target main KV cache (no shadow BF16 copy!)
        self.main_ks = None
        self.main_vs = None
        self.k_descale = None
        self.v_descale = None
        if self.kv_fmt == "bfloat16":
            self.main_k = torch.zeros((self.n_pages, PAGE_SIZE, 2, 256), device=dev, dtype=torch.bfloat16)
            self.main_v = torch.zeros((self.n_pages, PAGE_SIZE, 2, 256), device=dev, dtype=torch.bfloat16)
        elif self.kv_fmt == "float8_e4m3fn":
            self.main_k = torch.zeros((self.n_pages, PAGE_SIZE, 2, 256), device=dev, dtype=torch.float8_e4m3fn)
            self.main_v = torch.zeros((self.n_pages, PAGE_SIZE, 2, 256), device=dev, dtype=torch.float8_e4m3fn)
            self.k_descale = torch.ones((1,), device=dev, dtype=torch.float32)
            self.v_descale = torch.ones((1,), device=dev, dtype=torch.float32)
        else:
            self.main_k = torch.zeros((self.n_pages, PAGE_SIZE, 2, 128), device=dev, dtype=torch.uint8)
            self.main_v = torch.zeros((self.n_pages, PAGE_SIZE, 2, 128), device=dev, dtype=torch.uint8)
            self.main_ks = torch.zeros((self.n_pages, PAGE_SIZE, 2, 16), device=dev, dtype=torch.uint8)
            self.main_vs = torch.zeros((self.n_pages, PAGE_SIZE, 2, 16), device=dev, dtype=torch.uint8)

        self.bt = torch.arange(self.n_pages, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
        self.req_id_1 = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.q_pos_1 = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.rope_pos_1 = torch.zeros((1, 1), device=dev, dtype=torch.int64)
        self.seqlen_1 = torch.zeros((1,), device=dev, dtype=torch.int32)
        self.q_start_1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
        self.n_acc_1 = torch.ones((1,), device=dev, dtype=torch.int32)
        self.is_pref_1 = torch.zeros((1,), device=dev, dtype=torch.bool)
        self.is_pref_true_1 = torch.ones((1,), device=dev, dtype=torch.bool)
        self.slot_1 = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.out_1 = torch.empty((1, 16, 256), device=dev, dtype=torch.bfloat16)
        self._pref_req = None
        self._pref_qsl = None
        self._pref_seqlens = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._pref_sel_buf = shared_b12x_pref_sel
        self._pref_out_buf = shared_b12x_pref_out

        if not self.is_iso:
            self.ck_pool = torch.zeros((self.n_pages, COMP_PAGE_SIZE, 128), device=dev, dtype=torch.bfloat16)
            self.iso_pool = None
            if b12x_plan is not None:
                caps, decl = b12x_plan
                req = caps.cache_requirements
                self.sc = torch.empty(decl.scratch_specs()[0].shape, dtype=decl.scratch_specs()[0].dtype, device=dev)
                self.bt_b12x = torch.full((1, caps.main_table_width), -1, device=dev, dtype=torch.int32)
                self.bt_b12x[0, : self.n_pages] = torch.arange(self.n_pages, device=dev, dtype=torch.int32)
                self.raw_k_ring = torch.zeros((1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=dev)
                self.raw_lpos = torch.full((1, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=dev)
                self.raw_rpos = torch.zeros((1, *req.raw_rope_positions_shape), dtype=torch.int64, device=dev)
                self.raw_is = torch.full((1,), -1, dtype=torch.int64, device=dev)
                self.sel_1 = torch.full((1, caps.selection_width), -1, dtype=torch.int32, device=dev)
                self.b12x_binding = qsa.bind(
                    decl, scratch=self.sc, main_k_cache=self.main_k, main_v_cache=self.main_v,
                    k_descale=self.k_descale, v_descale=self.v_descale,
                    main_k_scales=self.main_ks, main_v_scales=self.main_vs,
                    main_block_table=self.bt_b12x, compressed_k_cache=self.ck_pool, compressed_block_table=self.bt_b12x,
                    raw_k_ring=self.raw_k_ring, raw_logical_positions=self.raw_lpos, raw_rope_positions=self.raw_rpos,
                    raw_interval_start_positions=self.raw_is, raw_state_slot_ids=self.req_id_1,
                    index_q_norm_weight=self.qw, index_k_norm_weight=self.kw,
                    rope_cos=self.rope_cos[: caps.max_seq_len].contiguous(),
                    rope_sin=self.rope_sin[: caps.max_seq_len].contiguous(),
                    output=self.out_1, selected_positions=self.sel_1,
                )
            else:
                self.b12x_binding = None
                self.sc = None
                if b12x_prefill_plan is not None:
                    caps_p, decl_p = b12x_prefill_plan
                    req_p = caps_p.cache_requirements
                    self.b12x_pref_max_q = int(caps_p.max_q_rows)
                    self.bt_b12x_p = torch.full((1, caps_p.main_table_width), -1, device=dev, dtype=torch.int32)
                    self.bt_b12x_p[0, : self.n_pages] = torch.arange(self.n_pages, device=dev, dtype=torch.int32)
                    self.raw_k_ring = torch.zeros((1, *req_p.raw_k_ring_shape), dtype=torch.bfloat16, device=dev)
                    self.raw_lpos = torch.full((1, *req_p.raw_logical_positions_shape), -1, dtype=torch.int64, device=dev)
                    self.raw_rpos = torch.zeros((1, *req_p.raw_rope_positions_shape), dtype=torch.int64, device=dev)
                    self.raw_is = torch.full((1,), -1, dtype=torch.int64, device=dev)
                    self.b12x_prefill_binding = qsa.bind(
                        decl_p, scratch=shared_b12x_pref_scratch,
                        main_k_cache=self.main_k, main_v_cache=self.main_v,
                        k_descale=self.k_descale, v_descale=self.v_descale,
                        main_k_scales=self.main_ks, main_v_scales=self.main_vs,
                        main_block_table=self.bt_b12x_p, compressed_k_cache=self.ck_pool, compressed_block_table=self.bt_b12x_p,
                        raw_k_ring=self.raw_k_ring, raw_logical_positions=self.raw_lpos, raw_rope_positions=self.raw_rpos,
                        raw_interval_start_positions=self.raw_is, raw_state_slot_ids=self.req_id_1,
                        index_q_norm_weight=self.qw, index_k_norm_weight=self.kw,
                        rope_cos=self.rope_cos[: caps_p.max_seq_len].contiguous(),
                        rope_sin=self.rope_sin[: caps_p.max_seq_len].contiguous(),
                        output=shared_b12x_pref_out, selected_positions=shared_b12x_pref_sel,
                    )
                else:
                    self.raw_k_ring = torch.zeros((1, GROUP_SIZE, 128), dtype=torch.bfloat16, device=dev)
                    self.raw_lpos = torch.full((1, GROUP_SIZE), -1, dtype=torch.int64, device=dev)
                    self.raw_rpos = torch.zeros((1, GROUP_SIZE, 1), dtype=torch.int64, device=dev)
        else:
            self.ck_pool = None
            self.b12x_binding = None
            self.sc = None
            self.iso_pool = ii.IsoIndexPagedPool(self.n_pages, self.lsb_bits, dev)
            self.raw_k_ring = torch.zeros((1, GROUP_SIZE, 128), dtype=torch.bfloat16, device=dev)
            self.raw_lpos = torch.full((1, GROUP_SIZE), -1, dtype=torch.int64, device=dev)
            self.raw_rpos = torch.zeros((1, GROUP_SIZE, 1), dtype=torch.int64, device=dev)
            self.part_o = torch.empty((1, 16, 16, 256), device=dev, dtype=torch.float32)
            self.part_l = torch.empty((1, 16, 16), device=dev, dtype=torch.float32)

    def update(self, key_states, value_states, cache_kwargs=None):
        self.seq_len += key_states.shape[2]
        return key_states, value_states

    def get_seq_length(self, cache_position=None):
        return self.seq_len

    def get_max_cache_shape(self):
        return self.max_len

    def get_max_length(self):
        return self.max_len

    def get_mask_sizes(self, cache_position):
        return self.seq_len + cache_position.shape[0], 0

    def lazy_initialization(self, key_states):
        pass

    def persistent_pool_bytes(self) -> int:
        tot = self.main_k.numel() * self.main_k.element_size() + self.main_v.numel() * self.main_v.element_size()
        if self.main_ks is not None:
            tot += self.main_ks.numel() * self.main_ks.element_size() + self.main_vs.numel() * self.main_vs.element_size()
        if self.k_descale is not None:
            tot += 8
        if self.ck_pool is not None:
            tot += self.ck_pool.numel() * self.ck_pool.element_size()
        if self.iso_pool is not None:
            tot += self.iso_pool.nbytes
            tot += sum(
                t.numel() * t.element_size()
                for t in (
                    self.gauge.mu_k_nope, self.gauge.gq_rope, self.gauge.gk_rope,
                    self.gauge.GQ_nope, self.gauge.GK_nope, self.gauge.rad128,
                )
            )
        # Symmetric raw ring + block tables
        tot += (
            self.raw_k_ring.numel() * self.raw_k_ring.element_size()
            + self.raw_lpos.numel() * self.raw_lpos.element_size()
            + self.raw_rpos.numel() * self.raw_rpos.element_size()
            + 2 * self.bt.numel() * self.bt.element_size()
        )
        return tot


@torch.no_grad()
def native_qsa_e2e_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    """
    Unified 100% production-kernel Native-QSA forward (chunked prefill + live 1-token decode).
    ZERO shadow BF16 KV buffers, ZERO shared BF16 prefill crutch!
    """
    from b12x.attention import paged_decode, qsa

    input_shape = hidden_states.shape[:-1]
    B, T_q = input_shape
    assert B == 1
    hidden_shape = (*input_shape, -1, self.head_dim)
    dev = hidden_states.device
    lc: NativeQSAMethodLayer = cache.layers[self.layer_idx]

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    s0 = lc.seq_len
    e0 = s0 + T_q
    lc.update(key_states, value_states)

    idx = self.indexer
    qk = idx.index_qk_proj(hidden_states)
    iq_raw, rk_raw = torch.split(
        qk, [idx.index_n_heads * idx.index_head_dim, idx.index_kv_heads * idx.index_head_dim], dim=-1
    )

    def _get_pd_decl():
        if isinstance(lc.pd_decl, dict):
            return lc.pd_decl.get(lc.kv_fmt)
        return lc.pd_decl if lc.kv_fmt == "nvfp4_4o6kv" else None

    if T_q == 1:
        # ---- Live 1-token decode ----
        pos = s0
        pid = pos // PAGE_SIZE
        poff = pos - pid * PAGE_SIZE
        k1 = key_states[0, :, 0, :]
        v1 = value_states[0, :, 0, :]
        with torch.cuda.device(dev):
            pdd = _get_pd_decl()
            if pdd is not None:
                lc.slot_1.fill_(pos)
                paged_decode.write_kv(
                    pdd, key=k1.unsqueeze(0).contiguous(), value=v1.unsqueeze(0).contiguous(),
                    k_cache=lc.main_k, v_cache=lc.main_v, slot_mapping=lc.slot_1,
                    k_scale=lc.k_descale, v_scale=lc.v_descale,
                    k_scales=lc.main_ks, v_scales=lc.main_vs,
                )
            elif lc.kv_fmt == "bfloat16":
                lc.main_k[pid, poff].copy_(k1)
                lc.main_v[pid, poff].copy_(v1)
            else:
                lc.main_k[pid, poff].copy_((k1.float() / lc.k_descale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                lc.main_v[pid, poff].copy_((v1.float() / lc.v_descale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))

            iq_1 = iq_raw.view(1, 4, 128).contiguous()
            rk_1 = rk_raw.view(1, 128).contiguous()
            q_1 = query_states[:, :, 0, :].contiguous()
            lc.q_pos_1.fill_(pos)
            lc.rope_pos_1.fill_(pos)
            lc.seqlen_1.fill_(pos + 1)

            if not lc.is_iso:
                qsa.run(
                    lc.b12x_binding,
                    query=q_1, index_query=iq_1, raw_index_key=rk_1,
                    request_ids=lc.req_id_1, query_positions=lc.q_pos_1, rope_positions=lc.rope_pos_1,
                    sequence_lengths=lc.seqlen_1, query_start_loc=lc.q_start_1,
                    num_accepted_tokens=lc.n_acc_1, is_prefilling=lc.is_pref_1,
                )
                attn_output = lc.out_1.reshape(*input_shape, -1)
            else:
                ii.run_isoindex_qsa_e2e(
                    pool=lc.iso_pool, ws=lc.iso_ws_dec, gauge=lc.gauge,
                    query=q_1, index_query=iq_1,
                    main_k_cache=lc.main_k, main_v_cache=lc.main_v,
                    main_k_scales=lc.main_ks, main_v_scales=lc.main_vs,
                    main_block_table=lc.bt, comp_block_table=lc.bt,
                    request_ids=lc.req_id_1, query_positions=lc.q_pos_1, sequence_lengths=lc.seqlen_1,
                    raw_index_key=rk_1, raw_state_slot_ids=lc.req_id_1,
                    raw_k_ring=lc.raw_k_ring, raw_logical_positions=lc.raw_lpos,
                    raw_rope_positions=lc.raw_rpos, k_norm_w=lc.kw,
                    output=lc.out_1, partial_output=lc.part_o, partial_lse=lc.part_l,
                    attention_splits=16, z_param=lc.z_param, apply_norm_rope=True,
                    q_norm_w=lc.qw, rope_cos=lc.rope_cos, rope_sin=lc.rope_sin, rms_eps=lc.rms_eps,
                )
                attn_output = lc.out_1.reshape(*input_shape, -1)
    else:
        # ---- 100% Per-Method Chunked Prefill (Zero Shadow Buffers, Real b12x + IsoIndex Kernels!) ----
        assert s0 % GROUP_SIZE == 0, f"Prefill chunk start {s0} must be multiple of {GROUP_SIZE}"
        k_nhd = key_states[0].transpose(0, 1).contiguous()  # [T_q, 2, 256]
        v_nhd = value_states[0].transpose(0, 1).contiguous()
        rk_2d = rk_raw[0].contiguous()  # [T_q, 128]
        n_full = (e0 // GROUP_SIZE) - (s0 // GROUP_SIZE)
        g_start = s0 // GROUP_SIZE
        q_main_all = query_states[0].transpose(0, 1).contiguous()  # [T_q, 16, 256]
        iq_raw_3d = iq_raw.view(T_q, idx.index_n_heads, idx.index_head_dim).contiguous()

        with torch.cuda.device(dev):
            pdd = _get_pd_decl()
            if lc.kv_fmt == "float8_e4m3fn" and s0 == 0:
                lc.k_descale.copy_((k_nhd.abs().amax() / 448.0).float().clamp(min=1e-6).view(1))
                lc.v_descale.copy_((v_nhd.abs().amax() / 448.0).float().clamp(min=1e-6).view(1))

            # Fast 100% native b12x prefill path (b12x paged_decode.write_kv + b12x qsa.run!)
            if (not lc.is_iso) and (lc.b12x_prefill_binding is not None) and (T_q == lc.b12x_pref_max_q):
                slots = torch.arange(s0, e0, device=dev, dtype=torch.int64)
                paged_decode.write_kv(
                    pdd, key=k_nhd, value=v_nhd,
                    k_cache=lc.main_k, v_cache=lc.main_v, slot_mapping=slots,
                    k_scale=lc.k_descale, v_scale=lc.v_descale,
                    k_scales=lc.main_ks, v_scales=lc.main_vs,
                )
                if lc._pref_req is None or lc._pref_req.shape[0] != T_q:
                    lc._pref_req = torch.zeros((T_q,), device=dev, dtype=torch.int64)
                    lc._pref_qsl = torch.tensor([0, T_q], device=dev, dtype=torch.int32)
                lc._pref_seqlens.fill_(e0)
                qsa.run(
                    lc.b12x_prefill_binding,
                    query=q_main_all,
                    index_query=iq_raw_3d,
                    raw_index_key=rk_2d,
                    request_ids=lc._pref_req,
                    query_positions=slots,
                    rope_positions=slots.unsqueeze(-1).contiguous(),
                    sequence_lengths=lc._pref_seqlens,
                    query_start_loc=lc._pref_qsl,
                    num_accepted_tokens=lc.n_acc_1,
                    is_prefilling=lc.is_pref_true_1,
                )
                attn_output = lc.b12x_pref_out.unsqueeze(0).reshape(*input_shape, -1).contiguous()
            else:
                if lc.record_pack_events:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()

                # 1. Write main KV directly into target paged cache
                if pdd is not None:
                    slots = torch.arange(s0, e0, device=dev, dtype=torch.int64)
                    paged_decode.write_kv(
                        pdd, key=k_nhd, value=v_nhd,
                        k_cache=lc.main_k, v_cache=lc.main_v, slot_mapping=slots,
                        k_scale=lc.k_descale, v_scale=lc.v_descale,
                        k_scales=lc.main_ks, v_scales=lc.main_vs,
                    )
                elif lc.kv_fmt == "bfloat16":
                    lc.main_k.view(-1, 2, 256)[s0:e0].copy_(k_nhd)
                    lc.main_v.view(-1, 2, 256)[s0:e0].copy_(v_nhd)
                else:
                    lc.main_k.view(-1, 2, 256)[s0:e0].copy_((k_nhd.float() / lc.k_descale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                    lc.main_v.view(-1, 2, 256)[s0:e0].copy_((v_nhd.float() / lc.v_descale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))

                # 2. Compress & pack complete groups into target indexer cache
                if n_full > 0:
                    if not lc.is_iso:
                        ck = compress_qsa_groups_gpu(
                            rk_2d[: n_full * GROUP_SIZE], s0, lc.kw, lc.rope_cos, lc.rope_sin, eps=lc.rms_eps
                        )
                        lc.ck_pool.view(-1, 128)[g_start : g_start + n_full].copy_(ck)
                    else:
                        g_slots = torch.arange(g_start, g_start + n_full, device=dev, dtype=torch.int32)
                        g_pos = torch.arange(g_start, g_start + n_full, device=dev, dtype=torch.int64) * GROUP_SIZE
                        ii.pack_groups_cutedsl(
                            pool=lc.iso_pool, ws=lc.iso_ws_pref, gauge=lc.gauge,
                            k_in=rk_2d[: n_full * GROUP_SIZE].contiguous().view(n_full, GROUP_SIZE, 128),
                            slot_mapping=g_slots, from_raw=True, group_pos=g_pos,
                            k_norm_w=lc.kw, rope_cos=lc.rope_cos, rope_sin=lc.rope_sin, rms_eps=lc.rms_eps,
                        )

                # Save any partial trailing group (<4 tokens) into raw_k_ring
                rem = e0 % GROUP_SIZE
                if rem > 0:
                    ring_cap = int(lc.raw_k_ring.shape[1])
                    g_first = (e0 // GROUP_SIZE) * GROUP_SIZE
                    for r in range(rem):
                        src_p = g_first + r
                        sl = src_p % ring_cap
                        lc.raw_k_ring[0, sl].copy_(rk_2d[T_q - rem + r])
                        lc.raw_lpos[0, sl] = src_p
                        lc.raw_rpos[0, sl, 0] = src_p

                if lc.record_pack_events:
                    ev1.record()
                    lc.pack_events.append((ev0, ev1))

                # 3. Sparse Paged GQA prefill over chunk [s0..e0)
                if lc._pref_out_buf is not None and lc._pref_out_buf.shape[0] == T_q:
                    out_chunk = lc._pref_out_buf
                else:
                    out_chunk = torch.empty((T_q, 16, 256), device=dev, dtype=torch.bfloat16)
                if not lc.is_iso:
                    iq_post = idx.q_layernorm(iq_raw.view(1, T_q, idx.index_n_heads, idx.index_head_dim))
                    iq_post = apply_rotary_pos_emb(iq_post, cos=cos, sin=sin, unsqueeze_dim=2)[0]
                    ck_flat = lc.ck_pool.view(-1, 128)
                    g_offs = torch.arange(GROUP_SIZE, device=dev, dtype=torch.int32)
                    t_offs = torch.arange(GROUP_SIZE - 1, device=dev, dtype=torch.int32)
                    inv_sqrt_d = 1.0 / math.sqrt(128.0)

                direct_kv_warps = 4 if lc.kv_fmt in ("bfloat16", "float8_e4m3fn") else 2
                lc._pref_seqlens.fill_(e0)
                if lc._pref_req is None or lc._pref_req.shape[0] != T_q:
                    lc._pref_req = torch.zeros((T_q,), device=dev, dtype=torch.int64)
                if lc._pref_sel_buf is None or lc._pref_sel_buf.shape[0] != T_q:
                    lc._pref_sel_buf = torch.empty((T_q, ii.SELECTION_WIDTH), device=dev, dtype=torch.int32)
                pos_all = torch.arange(s0, e0, device=dev, dtype=torch.int64)
                if lc.is_iso:
                    ii.select_positions_prefill_cutedsl(
                        pool=lc.iso_pool, ws=lc.iso_ws_pref, gauge=lc.gauge,
                        index_query=iq_raw_3d, comp_block_table=lc.bt,
                        query_positions=pos_all, sequence_lengths=lc._pref_seqlens,
                        request_ids=lc._pref_req, selected_positions_out=lc._pref_sel_buf,
                        z_param=lc.z_param, apply_norm_rope=True,
                        q_norm_w=lc.qw, rope_cos=lc.rope_cos, rope_sin=lc.rope_sin,
                        rms_eps=lc.rms_eps, cur_max_groups=max(1, e0 // GROUP_SIZE),
                    )
                else:
                    for qs in range(0, T_q, PREFILL_Q_BLK):
                        qe = min(qs + PREFILL_Q_BLK, T_q)
                        nb = qe - qs
                        pos_blk = pos_all[qs:qe]
                        q_counts = pos_blk + 1
                        comp_groups = q_counts // GROUP_SIZE
                        G_max = int(comp_groups[-1].item())
                        if G_max <= BUDGET_GROUPS:
                            sel_pos = torch.arange(ii.SELECTION_WIDTH, device=dev, dtype=torch.int32).unsqueeze(0).expand(nb, -1).clone()
                            sel_pos.masked_fill_(sel_pos > pos_blk[:, None], -1)
                        else:
                            sc_idx = torch.matmul(
                                iq_post[qs:qe].reshape(nb * 4, 128).float(),
                                ck_flat[:G_max].float().T,
                            ).view(nb, 4, G_max)
                            scores = sc_idx.relu().sum(dim=1) * inv_sqrt_d
                            cand = torch.arange(G_max, device=dev, dtype=torch.long)
                            scores.masked_fill_(cand[None, :] >= comp_groups[:, None], -float("inf"))
                            top_g = torch.topk(scores, k=BUDGET_GROUPS, dim=-1, largest=True, sorted=False).indices.to(torch.int32)
                            tok_main = (top_g[:, :, None] * GROUP_SIZE + g_offs[None, None, :]).reshape(nb, BUDGET_GROUPS * GROUP_SIZE)
                            tail_idx = (comp_groups[:, None].to(torch.int32) * GROUP_SIZE + t_offs[None, :])
                            tail_idx = tail_idx.masked_fill(tail_idx >= q_counts[:, None], -1)
                            sel_pos = torch.cat([tok_main, tail_idx], dim=-1).contiguous()
                            if int(comp_groups[0].item()) <= BUDGET_GROUPS:
                                short_mask = comp_groups <= BUDGET_GROUPS
                                dense_sel = torch.arange(ii.SELECTION_WIDTH, device=dev, dtype=torch.int32).unsqueeze(0).expand(nb, -1)
                                dense_sel = dense_sel.masked_fill(dense_sel > pos_blk[:, None], -1)
                                sel_pos = torch.where(short_mask[:, None], dense_sel, sel_pos).contiguous()
                        lc._pref_sel_buf[qs:qe].copy_(sel_pos)

                # Launch Stage-2 sparse paged GQA ONCE per full chunk (zero per-128-row Python dispatch overhead!)
                qsa.launch_sparse_paged_gqa(
                    query=q_main_all,
                    key_cache=lc.main_k, value_cache=lc.main_v,
                    k_descale=lc.k_descale, v_descale=lc.v_descale,
                    key_scales=lc.main_ks, value_scales=lc.main_vs,
                    block_table=lc.bt, request_ids=lc._pref_req,
                    selected_positions=lc._pref_sel_buf, query_positions=pos_all,
                    output=out_chunk, output_lse=None,
                    partial_output=None, partial_lse=None,
                    softmax_scale=float(self.scaling),
                    block_n=16, splits=1, direct=True,
                    direct_kv_warps=direct_kv_warps,
                )

                attn_output = out_chunk.unsqueeze(0).reshape(*input_shape, -1).contiguous()

    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, None

