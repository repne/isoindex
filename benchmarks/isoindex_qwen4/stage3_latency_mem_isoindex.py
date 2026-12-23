"""
Stage 3 (Qwen4-35B-A3B Native-QSA — Tables 2 & 3: TRUE Interleaved L2-Flushed CUDAGraph
Decode Latency, Continuous-Batching Online Append & Symmetric VRAM at 2200 MHz Locked + 30s Pre-Soak).

Fairness & Apples-to-Apples Guarantees:
  1. IDENTICAL E2E DECODE SCOPE IN TABLE 2: Both `b12x.attention.qsa.run` AND `IsoIndex`
     execute the EXACT same online decode step on the exact same `q_pos` batch:
     (raw-ring commit + closing-group compress/pack + raw BF16 query RMSNorm/RoPE + Stage-1
     selection + Stage-2 sparse paged GQA), using distinct shuffled physical pages per request.
  2. INDEPENDENT PER-FORMAT `b12x` TUNING: Each KV format (`bfloat16`, `float8_e4m3fn`, `nvfp4_4o6kv`)
     is tuned independently on layer 0 over all legal `attention_splits in (1, 2, 4, 8, 16, 32, 64)`.
     `IsoIndex` uses the exact same `nvfp4_4o6kv` Stage-2 split config as `b12x_nvfp4`.
  3. TRUE INTERLEAVED REPLAY: All method CUDAGraphs for a layer are captured up front and replayed
     in a single outer iteration loop with rotated method order + 256 MiB L2 flush before every replay.
  4. FULL SYMMETRIC VRAM & REALISTIC TABLE 3: Both sides bill main KV + indexer + gauges + raw ring
     + block tables + decode workspace. Table 3 benchmarks online ring-read + block-table-lookup
     compression/pack under BOTH staggered continuous batching (`B/4` closing) and simultaneous (`B`).
"""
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
import isoindex_cutedsl as ii  # MUST import before b12x so /home/repne/flashinfer is prepended to sys.path!
from b12x.attention import paged_decode, qsa
from b12x.attention.qsa import _kernels as qsa_kernels
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    COMP_PAGE_SIZE,
    GROUP_SIZE,
    PAGE_SIZE,
    SAMPLE_LAYERS,
    TelemetryMonitor,
    build_qsa_rope_tables,
    load_gauges,
    lock_gpu_clocks,
    physical_gpu_indices,
    presoak_gpus,
    query_gpu_telemetry,
)

DEV = torch.device("cuda:0")
DEFAULT_DATA_DIR = "/tmp/isoindex_qwen4_kv"
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage3_latency_mem_2200mhz.json"

LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
BATCHES = [1, 8, 16]
RAGGED_B8 = [8192, 16384, 32768, 32768, 65536, 131072, 131072, 262144]
SPLIT_CANDIDATES = (1, 2, 4, 8, 16, 32, 64)
FLUSH_BUF = torch.empty(256 * 1024 * 1024 // 4, device=DEV, dtype=torch.int32)


def capture_graph(fn) -> torch.cuda.CUDAGraph:
    fn()
    torch.cuda.synchronize(DEV)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(DEV)
    return g


def time_graph_l2flush(fn, warmup=10, iters=30) -> float:
    g = capture_graph(fn)
    for _ in range(warmup):
        FLUSH_BUF.add_(1)
        g.replay()
    torch.cuda.synchronize(DEV)
    times = []
    for _ in range(iters):
        FLUSH_BUF.add_(1)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def time_graphs_interleaved_l2flush(
    graphs: dict[str, torch.cuda.CUDAGraph],
    warmup=10,
    iters=40,
    divisor: float = 1.0,
    return_mean: bool = False,
    use_trimmed_mean: bool = False,
) -> dict[str, float]:
    """True interleaved timing: single outer loop rotating method order with L2 flush before every replay.
    When `use_trimmed_mean=True`, computes a 10% trimmed mean across `iters` (averaging middle 80% of samples),
    eliminating Blackwell's 2.048 us single-replay timer quantization (0.064 us resolution at iters=40)
    while rejecting outlier jitter spikes.
    """
    names = list(graphs.keys())
    n = len(names)
    for _ in range(warmup):
        for name in names:
            FLUSH_BUF.add_(1)
            graphs[name].replay()
    torch.cuda.synchronize(DEV)

    samples = {name: [] for name in names}
    for it in range(iters):
        for k in range(n):
            name = names[(it + k) % n]
            FLUSH_BUF.add_(1)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graphs[name].replay()
            e.record()
            e.synchronize()
            samples[name].append(s.elapsed_time(e) * 1000.0 / divisor)
    if return_mean:
        return {name: (sorted(vals)[len(vals) // 2], sum(vals) / len(vals)) for name, vals in samples.items()}
    if use_trimmed_mean:
        trim = max(1, iters // 10)
        return {
            name: sum(sorted(vals)[trim : len(vals) - trim]) / max(1, len(vals) - 2 * trim)
            for name, vals in samples.items()
        }
    return {name: sorted(vals)[len(vals) // 2] for name, vals in samples.items()}


def time_graphs_interleaved_warm(graphs: dict[str, torch.cuda.CUDAGraph], warmup=20, inner=60, outer=15, divisor: float = 1.0) -> dict[str, float]:
    """True interleaved warm timing: rotated outer loop with batched inner replays (0.034 us resolution)."""
    names = list(graphs.keys())
    n = len(names)
    for _ in range(warmup):
        for name in names:
            graphs[name].replay()
    torch.cuda.synchronize(DEV)

    samples = {name: [] for name in names}
    for it in range(outer):
        for k in range(n):
            name = names[(it + k) % n]
            g = graphs[name]
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(inner):
                g.replay()
            e.record()
            e.synchronize()
            samples[name].append(s.elapsed_time(e) * 1000.0 / (inner * divisor))
    return {name: sorted(vals)[len(vals) // 2] for name, vals in samples.items()}


def time_graph_warm(fn, warmup=20, iters=60) -> float:
    g = capture_graph(fn)
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize(DEV)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


@torch.no_grad()
def prepare_qsa_plan_cached(sess, plan_cache, B, max_seq, tot_pages, kv_fmt, attn_splits, rope_cos, rope_sin, eps):
    key = (B, max_seq, tot_pages, kv_fmt, attn_splits)
    if key in plan_cache:
        return plan_cache[key]
    caps = qsa.Caps(
        device=DEV, max_batch=B, max_raw_state_slots=B, max_q_rows=B,
        max_seq_len=max_seq,
        num_main_cache_pages=tot_pages, num_compressed_cache_pages=tot_pages,
        main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
        q_heads=16, kv_heads=2, head_dim=256,
        index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
        compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=eps,
        kv_format=kv_fmt, attention_splits=attn_splits,
    )
    req = caps.cache_requirements
    decl = qsa.plan(caps)
    is_fp4 = kv_fmt in ("nvfp4_4o6k", "nvfp4_4o6kv")
    is_fp8 = kv_fmt == "float8_e4m3fn"

    def _prep(state):
        spec = state.scratch_specs()[0]
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=DEV)
        mk = torch.zeros((1, *req.main_k_page_shape), dtype=caps.kv_dtype, device=DEV)
        mv = torch.zeros((1, *req.main_v_page_shape), dtype=caps.kv_dtype, device=DEV)
        mks = torch.zeros((1, *req.main_k_scale_page_shape), dtype=torch.uint8, device=DEV) if is_fp4 else None
        mvs = torch.zeros((1, *req.main_v_scale_page_shape), dtype=torch.uint8, device=DEV) if is_fp4 else None
        kd = torch.ones((1,), dtype=torch.float32, device=DEV) if is_fp8 else None
        vd = torch.ones((1,), dtype=torch.float32, device=DEV) if is_fp8 else None
        mbt = torch.full((B, caps.main_table_width), -1, dtype=torch.int32, device=DEV)
        ck = torch.zeros((1, *req.compressed_page_shape), dtype=torch.bfloat16, device=DEV)
        cbt = torch.full((B, caps.compressed_table_width), -1, dtype=torch.int32, device=DEV)
        rkr = torch.zeros((B, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=DEV)
        rlp = torch.full((B, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=DEV)
        rrp = torch.zeros((B, *req.raw_rope_positions_shape), dtype=torch.int64, device=DEV)
        ris = torch.full((B,), -1, dtype=torch.int64, device=DEV)
        rsids = torch.arange(B, dtype=torch.int64, device=DEV)
        qw = torch.zeros((128,), dtype=torch.float32, device=DEV)
        kw = torch.zeros((128,), dtype=torch.float32, device=DEV)
        out = torch.empty((B, 16, 256), dtype=torch.bfloat16, device=DEV)
        sel = torch.full((B, caps.selection_width), -1, dtype=torch.int32, device=DEV)
        b = state.bind_for_preparation(
            scratch=sc, main_k_cache=mk, main_v_cache=mv, k_descale=kd, v_descale=vd,
            main_k_scales=mks, main_v_scales=mvs, main_block_table=mbt,
            compressed_k_cache=ck, compressed_block_table=cbt,
            raw_k_ring=rkr, raw_logical_positions=rlp, raw_rope_positions=rrp,
            raw_interval_start_positions=ris, raw_state_slot_ids=rsids,
            index_q_norm_weight=qw, index_k_norm_weight=kw,
            rope_cos=rope_cos[:max_seq].contiguous(), rope_sin=rope_sin[:max_seq].contiguous(),
            output=out, selected_positions=sel,
        )
        dyn = dict(
            query=torch.zeros((B, 16, 256), dtype=torch.bfloat16, device=DEV),
            index_query=torch.zeros((B, 4, 128), dtype=torch.bfloat16, device=DEV),
            raw_index_key=torch.zeros((B, 128), dtype=torch.bfloat16, device=DEV),
            request_ids=torch.full((B,), -1, dtype=torch.int64, device=DEV),
            query_positions=torch.full((B,), -1, dtype=torch.int64, device=DEV),
            rope_positions=torch.full((B, 1), -1, dtype=torch.int64, device=DEV),
            sequence_lengths=torch.zeros((B,), dtype=torch.int32, device=DEV),
            query_start_loc=torch.zeros((B + 1,), dtype=torch.int32, device=DEV),
            num_accepted_tokens=torch.ones((B,), dtype=torch.int32, device=DEV),
            is_prefilling=torch.ones((B,), dtype=torch.bool, device=DEV),
        )
        return PreparedCall(
            run=lambda: state.run_for_preparation(b, **dyn),
            owners=(sc, b, mk, mv, mks, mvs, kd, vd, mbt, ck, cbt, rkr, rlp, rrp, ris, rsids, qw, kw, out, sel, dyn),
        )

    sess.prepare((decl.request(name=f"qsa_B{B}_L{max_seq}_{kv_fmt}_sp{attn_splits}", prepare_call=_prep),))
    plan_cache[key] = (caps, decl)
    return caps, decl


def _load_batch_streams(data_dir: str, req_lens: list[int], li: int, q_rank_offset: int = 0):
    """Load real distinct documents/queries newest-first; `q_rank_offset` shifts within doc (e.g., 0=closing L-1, 1=non-closing L-258)."""
    docs_cache = {}
    items = []
    for b, L in enumerate(req_lens):
        if L not in docs_cache:
            d_list = []
            di = 0
            while True:
                p = os.path.join(data_dir, f"L{L}_d{di}_L{li}.pt")
                if not os.path.exists(p):
                    break
                d_list.append(torch.load(p, map_location="cpu", weights_only=True))
                di += 1
            assert d_list, f"Missing Stage 0 capture for L={L} L{li}"
            docs_cache[L] = d_list
        d_list = docs_cache[L]
        d = d_list[b % len(d_list)]
        n_q = int(d["q_pos"].shape[0])
        qi = (n_q - 1 - q_rank_offset - (b // len(d_list))) % n_q
        items.append((L, d, qi))
    return items


@torch.no_grad()
def bench_config(
    label: str, req_lens: list[int], data_dir: str, layer_meta: dict,
    gauges: dict, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
    sess: PreparationSession, plan_cache: dict, pd_decl,
    q_rank_offset: int = 0, quiet: bool = False, fixed_splits: dict | None = None,
):
    B = len(req_lens)
    max_seq = max(req_lens)
    max_pages_per_req = max_seq // PAGE_SIZE
    tot_pages = sum(L // PAGE_SIZE for L in req_lens)
    eps = layer_meta["rms_norm_eps"]

    locked_splits = dict(fixed_splits) if fixed_splits is not None else {}
    metric_keys = (
        "b12x_bf16_full", "b12x_bf16_s1",
        "b12x_fp8_full", "b12x_fp8_s1",
        "b12x_nvfp4_full", "b12x_nvfp4_s1",
        "b12x_unsorted_s1", "b12x_nvfp4_unsorted_full",
        "b12x_score_triton_tiled_bf16_kernel_only",
        "b12x_score_bf16_cute_kernel_only",
        "b12x_score_fp8_kernel_only",
        "iso_fast_s1", "iso_fast_full", "iso_fast_surv",
        "iso_bal_s1", "iso_bal_full", "iso_bal_surv",
        "iso_acc_s1", "iso_acc_full", "iso_acc_surv",
        "iso_fast_rl2_vs_qsa", "iso_bal_rl2_vs_qsa", "iso_acc_rl2_vs_qsa",
        "iso_fast_pure_bf16_rl2", "iso_bal_pure_bf16_rl2", "iso_acc_pure_bf16_rl2",
        "iso_fast_recall512_pct", "iso_bal_recall512_pct", "iso_acc_recall512_pct",
        "iso_fast_score_capture_pct", "iso_bal_score_capture_pct", "iso_acc_score_capture_pct",
        "b12x_bf16_rl2_vs_qsa", "b12x_fp8_rl2_vs_qsa", "b12x_nvfp4_rl2_vs_qsa",
    )
    per_layer_metrics = {m: [] for m in metric_keys}
    vram_report = {}

    for li_idx, li in enumerate(SAMPLE_LAYERS):
        items = _load_batch_streams(data_dir, req_lens, li, q_rank_offset=q_rank_offset)
        gauge = gauges[li]
        qw = layer_meta[li]["q_layernorm_weight"].to(DEV).contiguous()
        kw = layer_meta[li]["k_layernorm_weight"].to(DEV).contiguous()

        torch.manual_seed(1000 + li)
        perm = torch.randperm(tot_pages, device=DEV, dtype=torch.int32)
        bt = torch.full((B, max_pages_per_req), -1, device=DEV, dtype=torch.int32)
        q_main = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
        iq_raw = torch.empty((B, 4, 128), device=DEV, dtype=torch.bfloat16)
        iq_post = torch.empty((B, 4, 128), device=DEV, dtype=torch.bfloat16)
        rk_cur = torch.empty((B, 128), device=DEV, dtype=torch.bfloat16)
        rk_tails = []
        out_ref_list = []
        q_pos_l, seq_l = [], []

        k_bf16 = torch.empty((tot_pages, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.bfloat16)
        v_bf16 = torch.empty((tot_pages, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.bfloat16)
        k_fp4 = torch.empty((tot_pages, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8)
        v_fp4 = torch.empty((tot_pages, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8)
        ks_fp4 = torch.empty((tot_pages, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8)
        vs_fp4 = torch.empty((tot_pages, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8)
        ck_bf16 = torch.empty((tot_pages, COMP_PAGE_SIZE, 128), device=DEV, dtype=torch.bfloat16)

        pool_2p2 = ii.IsoIndexPagedPool(tot_pages, 2, DEV)
        pool_2p4 = ii.IsoIndexPagedPool(tot_pages, 4, DEV)
        ws_2p2 = ii.IsoIndexWorkspace(B, max_seq // GROUP_SIZE, 2, DEV)
        ws_2p4 = ii.IsoIndexWorkspace(B, max_seq // GROUP_SIZE, 4, DEV)

        p_cur = 0
        for b, (L, d, qi) in enumerate(items):
            np_b = L // PAGE_SIZE
            pages_b = perm[p_cur : p_cur + np_b]
            bt[b, :np_b] = pages_b
            p_cur += np_b

            kb = d["K"].to(DEV).permute(1, 0, 2).contiguous()
            vb = d["V"].to(DEV).permute(1, 0, 2).contiguous()
            ckb = d["compressed_k"].to(DEV)

            k_bf16[pages_b] = kb.view(np_b, PAGE_SIZE, 2, 256)
            v_bf16[pages_b] = vb.view(np_b, PAGE_SIZE, 2, 256)
            ck_bf16[pages_b] = ckb.view(np_b, COMP_PAGE_SIZE, 128)

            tok_slots = (pages_b[:, None] * PAGE_SIZE + torch.arange(PAGE_SIZE, device=DEV, dtype=torch.int32)[None, :]).reshape(-1).to(torch.int64)
            paged_decode.write_kv(
                pd_decl, key=kb, value=vb,
                k_cache=k_fp4, v_cache=v_fp4, slot_mapping=tok_slots,
                k_scales=ks_fp4, v_scales=vs_fp4,
            )

            grp_slots = (pages_b[:, None] * COMP_PAGE_SIZE + torch.arange(COMP_PAGE_SIZE, device=DEV, dtype=torch.int32)[None, :]).reshape(-1)
            ii.pack_groups_cutedsl(pool=pool_2p2, ws=ws_2p2, gauge=gauge, k_in=ckb, slot_mapping=grp_slots, from_raw=False)
            ii.pack_groups_cutedsl(pool=pool_2p4, ws=ws_2p4, gauge=gauge, k_in=ckb, slot_mapping=grp_slots, from_raw=False)

            pos = int(d["q_pos"][qi].item())
            q_pos_l.append(pos)
            seq_l.append(pos + 1)
            q_main[b].copy_(d["q_main"][qi])
            iq_raw[b].copy_(d["iq_raw"][qi])
            iq_post[b].copy_(d["iq_post"][qi])
            rk_cur[b].copy_(d["rk_tail"][qi, pos % GROUP_SIZE])
            rk_tails.append(d["rk_tail"][qi].to(DEV))
            out_ref_list.append(d["out_qsa"][qi].to(DEV))
            del kb, vb, ckb

        # Chunked FP8 main KV cast (no 24 GiB transient spike!)
        k_sc_fp8 = (k_bf16.abs().amax() / 448.0).float().clamp(min=1e-6).view(1).contiguous()
        v_sc_fp8 = (v_bf16.abs().amax() / 448.0).float().clamp(min=1e-6).view(1).contiguous()
        k_fp8 = torch.empty_like(k_bf16, dtype=torch.float8_e4m3fn)
        v_fp8 = torch.empty_like(v_bf16, dtype=torch.float8_e4m3fn)
        for p0 in range(0, tot_pages, 2048):
            p1 = min(p0 + 2048, tot_pages)
            k_fp8[p0:p1].copy_((k_bf16[p0:p1].float() / k_sc_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            v_fp8[p0:p1].copy_((v_bf16[p0:p1].float() / v_sc_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))

        def _make_populated_raw_ring(ring_cap: int):
            rkr = torch.zeros((B, ring_cap, 128), dtype=torch.bfloat16, device=DEV)
            rlp = torch.full((B, ring_cap), -1, dtype=torch.int64, device=DEV)
            rrp = torch.zeros((B, ring_cap, 1), dtype=torch.int64, device=DEV)
            ris = torch.full((B,), -1, dtype=torch.int64, device=DEV)
            for b_i, pos_i in enumerate(q_pos_l):
                g_first = (pos_i // GROUP_SIZE) * GROUP_SIZE
                rem = pos_i - g_first
                for r in range(rem):
                    src_p = g_first + r
                    sl = src_p % ring_cap
                    rkr[b_i, sl].copy_(rk_tails[b_i][r])
                    rlp[b_i, sl] = src_p
                    rrp[b_i, sl, 0] = src_p
            return rkr, rlp, rrp, ris

        out_ref = torch.stack(out_ref_list, dim=0)
        req_ids = torch.arange(B, device=DEV, dtype=torch.int64)
        q_pos_t = torch.tensor(q_pos_l, device=DEV, dtype=torch.int64)
        rope_pos_t = q_pos_t.unsqueeze(-1).contiguous()
        seqlens_t = torch.tensor(seq_l, device=DEV, dtype=torch.int32)
        q_start = torch.arange(B + 1, device=DEV, dtype=torch.int32)
        n_acc = torch.ones((B,), device=DEV, dtype=torch.int32)
        is_pref = torch.zeros((B,), device=DEV, dtype=torch.bool)
        rc_s = rope_cos[:max_seq].contiguous()
        rs_s = rope_sin[:max_seq].contiguous()
        dyn_common = dict(
            query=q_main, index_query=iq_raw, raw_index_key=rk_cur,
            request_ids=req_ids, query_positions=q_pos_t, rope_positions=rope_pos_t,
            sequence_lengths=seqlens_t, query_start_loc=q_start,
            num_accepted_tokens=n_acc, is_prefilling=is_pref,
        )

        # ---- Layer 0: Independently tune attention_splits on STAGE-2 ONLY (eliminates Stage-1 jitter!) ----
        fmt_caches = {
            "bfloat16": (k_bf16, v_bf16, None, None, None, None),
            "float8_e4m3fn": (k_fp8, v_fp8, None, None, k_sc_fp8, v_sc_fp8),
            "nvfp4_4o6kv": (k_fp4, v_fp4, ks_fp4, vs_fp4, None, None),
        }
        if li_idx == 0 and fixed_splits is None:
            # Run Stage-1 selection ONCE to populate valid selected_positions for Stage-2 split sweep
            caps_sel, decl_sel = prepare_qsa_plan_cached(
                sess, plan_cache, B, max_seq, tot_pages, "bfloat16", 16, rope_cos, rope_sin, eps
            )
            sc_sel = torch.empty(decl_sel.scratch_specs()[0].shape, dtype=decl_sel.scratch_specs()[0].dtype, device=DEV)
            rkr_s, rlp_s, rrp_s, ris_s = _make_populated_raw_ring(int(caps_sel.cache_requirements.raw_k_ring_shape[0]))
            sel_ref = torch.full((B, caps_sel.selection_width), -1, dtype=torch.int32, device=DEV)
            out_tmp = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
            b_sel = qsa.bind(
                decl_sel, scratch=sc_sel, main_k_cache=k_bf16, main_v_cache=v_bf16,
                main_block_table=bt, compressed_k_cache=ck_bf16, compressed_block_table=bt,
                raw_k_ring=rkr_s, raw_logical_positions=rlp_s, raw_rope_positions=rrp_s,
                raw_interval_start_positions=ris_s, raw_state_slot_ids=req_ids,
                index_q_norm_weight=qw, index_k_norm_weight=kw,
                rope_cos=rc_s, rope_sin=rs_s, output=out_tmp, selected_positions=sel_ref,
            )
            qsa.run(b_sel, **dyn_common, selection_only=True)
            torch.cuda.synchronize(DEV)
            del b_sel, sc_sel, rkr_s, rlp_s, rrp_s, ris_s

            for kv_fmt, (mk, mv, mks, mvs, kd, vd) in fmt_caches.items():
                sp_graphs = {}
                sp_owners = []
                for sp in SPLIT_CANDIDATES:
                    try:
                        # Validate Caps/plan legality without compiling unused QSA bindings
                        qsa.plan(qsa.Caps(
                            device=DEV, max_batch=B, max_raw_state_slots=B, max_q_rows=B,
                            max_seq_len=max_seq,
                            num_main_cache_pages=tot_pages, num_compressed_cache_pages=tot_pages,
                            main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
                            q_heads=16, kv_heads=2, head_dim=256,
                            index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
                            compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=eps,
                            kv_format=kv_fmt, attention_splits=sp,
                        ))
                        po_t = torch.empty((B, sp, 16, 256), device=DEV, dtype=torch.float32)
                        pl_t = torch.empty((B, sp, 16), device=DEV, dtype=torch.float32)
                        sp_owners.extend([po_t, pl_t])
                        sp_graphs[sp] = capture_graph(
                            lambda sp=sp, po_t=po_t, pl_t=pl_t: qsa.launch_sparse_paged_gqa(
                                query=q_main, key_cache=mk, value_cache=mv,
                                k_descale=kd, v_descale=vd, key_scales=mks, value_scales=mvs,
                                block_table=bt, request_ids=req_ids,
                                selected_positions=sel_ref, query_positions=q_pos_t,
                                output=out_tmp, output_lse=None,
                                partial_output=po_t, partial_lse=pl_t,
                                softmax_scale=1.0 / 16.0, block_n=16, splits=sp, direct=False,
                            )
                        )
                    except (ValueError, RuntimeError):
                        pass
                assert sp_graphs, f"No legal attention_splits for {kv_fmt} B={B}"
                # Tie-break quantized 2.048us medians by sample mean across 40 interleaved L2-flushed iters!
                sp_stats = time_graphs_interleaved_l2flush(sp_graphs, warmup=8, iters=40, return_mean=True)
                locked_splits[kv_fmt] = min(sp_stats, key=lambda sp_k: sp_stats[sp_k])
                del sp_graphs, sp_owners
            del out_tmp, sel_ref

        # ---- Build ALL method CUDAGraphs up front for TRUE INTERLEAVED timing! ----
        graphs = {}
        owners = []
        ws_bytes_map = {}
        ring_bytes_b12x = 0
        out_bufs = {}

        caps_fp4 = None
        decl_fp4 = None
        for tag, kv_fmt in [("b12x_bf16", "bfloat16"), ("b12x_fp8", "float8_e4m3fn"), ("b12x_nvfp4", "nvfp4_4o6kv")]:
            mk, mv, mks, mvs, kd, vd = fmt_caches[kv_fmt]
            sp_f = locked_splits[kv_fmt]
            caps_c, decl_c = prepare_qsa_plan_cached(sess, plan_cache, B, max_seq, tot_pages, kv_fmt, sp_f, rope_cos, rope_sin, eps)
            if kv_fmt == "nvfp4_4o6kv":
                caps_fp4 = caps_c
                decl_fp4 = decl_c
            sc_c = torch.empty(decl_c.scratch_specs()[0].shape, dtype=decl_c.scratch_specs()[0].dtype, device=DEV)
            rcap = int(caps_c.cache_requirements.raw_k_ring_shape[0])
            rkr, rlp, rrp, ris = _make_populated_raw_ring(rcap)
            sel_c = torch.full((B, caps_c.selection_width), -1, dtype=torch.int32, device=DEV)
            ob = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
            b_c = qsa.bind(
                decl_c, scratch=sc_c, main_k_cache=mk, main_v_cache=mv,
                k_descale=kd, v_descale=vd, main_k_scales=mks, main_v_scales=mvs,
                main_block_table=bt, compressed_k_cache=ck_bf16, compressed_block_table=bt,
                raw_k_ring=rkr, raw_logical_positions=rlp, raw_rope_positions=rrp,
                raw_interval_start_positions=ris, raw_state_slot_ids=req_ids,
                index_q_norm_weight=qw, index_k_norm_weight=kw,
                rope_cos=rc_s, rope_sin=rs_s, output=ob, selected_positions=sel_c,
            )
            graphs[f"{tag}_full"] = capture_graph(lambda b_c=b_c: qsa.run(b_c, **dyn_common, selection_only=False))
            graphs[f"{tag}_s1"] = capture_graph(lambda b_c=b_c: qsa.run(b_c, **dyn_common, selection_only=True))
            out_bufs[tag] = ob
            ws_bytes_map[tag] = sc_c.numel() * sc_c.element_size() + sel_c.numel() * sel_c.element_size()
            ring_bytes_b12x = (
                rkr.numel() * rkr.element_size() + rlp.numel() * rlp.element_size()
                + rrp.numel() * rrp.element_size() + ris.numel() * ris.element_size()
            )
            owners.extend([sc_c, rkr, rlp, rrp, ris, sel_c, ob, b_c])

        # Isolated b12x score kernel-only probes (ALL using optimal default bounded=False + prod Triton tiled BF16!)
        scores_bf16_tmp = torch.empty((B, max_seq // GROUP_SIZE), device=DEV, dtype=torch.float32)
        scores_triton_tmp = torch.empty((B, max_seq // GROUP_SIZE), device=DEV, dtype=torch.float32)
        elig_tmp = (seqlens_t // GROUP_SIZE).to(torch.int32).contiguous()
        merge_tmp = elig_tmp.clone()

        graphs["b12x_score_triton_tiled_bf16_kernel_only"] = capture_graph(
            lambda: qsa_kernels.launch_score_representatives_tiled(
                prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
                compressed_cache=ck_bf16, compressed_block_table=bt, scores=scores_triton_tmp,
                eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_seq // GROUP_SIZE,
                caps=caps_fp4,
            )
        )

        comp_bf16_score = qsa.compile_score_representatives(
            prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
            compressed_cache=ck_bf16, compressed_block_table=bt, scores=scores_bf16_tmp,
            eligible_counts=elig_tmp, merge_lengths=merge_tmp, caps=caps_fp4, bounded=False,
        )
        graphs["b12x_score_bf16_cute_kernel_only"] = capture_graph(lambda: qsa.launch_score_representatives(
            prepared_query=iq_post, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
            compressed_cache=ck_bf16, compressed_block_table=bt, scores=scores_bf16_tmp,
            eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_seq // GROUP_SIZE,
            caps=caps_fp4, bounded=False, _prepared=comp_bf16_score,
        ))

        # True FP8 CuTeDSL probe (default bounded=False, BOTH query & cache float8_e4m3fn so self.fp8=True!)
        iq_sc_fp8 = (iq_post.abs().amax() / 448.0).float().clamp(min=1e-6)
        ck_sc_fp8 = (ck_bf16.abs().amax() / 448.0).float().clamp(min=1e-6)
        iq_fp8 = (iq_post.float() / iq_sc_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        ck_fp8 = (ck_bf16.float() / ck_sc_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        scores_fp8_tmp = torch.empty((B, max_seq // GROUP_SIZE), device=DEV, dtype=torch.float32)
        comp_fp8_score = qsa.compile_score_representatives(
            prepared_query=iq_fp8, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
            compressed_cache=ck_fp8, compressed_block_table=bt, scores=scores_fp8_tmp,
            eligible_counts=elig_tmp, merge_lengths=merge_tmp, caps=caps_fp4, bounded=False,
        )
        graphs["b12x_score_fp8_kernel_only"] = capture_graph(lambda: qsa.launch_score_representatives(
            prepared_query=iq_fp8, query_positions=q_pos_t, request_ids=req_ids, sequence_lengths=seqlens_t,
            compressed_cache=ck_fp8, compressed_block_table=bt, scores=scores_fp8_tmp,
            eligible_counts=elig_tmp, merge_lengths=merge_tmp, group_offset=0, group_count=max_seq // GROUP_SIZE,
            caps=caps_fp4, bounded=False, _prepared=comp_fp8_score,
        ))
        if li_idx == 0:
            # Numerical sanity check proving ALL THREE scorer probes compute true scores!
            g0_cnt = int(elig_tmp[0].item())
            s_ref = scores_bf16_tmp[0, :g0_cnt]
            s_tri = scores_triton_tmp[0, :g0_cnt]
            s_fp8 = scores_fp8_tmp[0, :g0_cnt] * (iq_sc_fp8 * ck_sc_fp8)
            cos_fp8 = torch.nn.functional.cosine_similarity(s_ref.unsqueeze(0), s_fp8.unsqueeze(0)).item()
            cos_tri = torch.nn.functional.cosine_similarity(s_ref.unsqueeze(0), s_tri.unsqueeze(0)).item()
            assert cos_fp8 > 0.99, f"FP8 score probe correlation check failed: cos={cos_fp8:.4f}"
            assert cos_tri > 0.999, f"Triton BF16 score probe correlation check failed: cos={cos_tri:.4f}"
        owners.extend([scores_bf16_tmp, scores_triton_tmp, iq_fp8, ck_fp8, scores_fp8_tmp, elig_tmp, merge_tmp, comp_bf16_score, comp_fp8_score])

        # ---- Unsorted b12x baseline (EXACT same online scope as IsoIndex, WITHOUT b12x's +104us stabilize_topk!) ----
        sp_fp4 = locked_splits["nvfp4_4o6kv"]
        sc_u = torch.empty(decl_fp4.scratch_specs()[0].shape, dtype=decl_fp4.scratch_specs()[0].dtype, device=DEV)
        rcap_u = int(caps_fp4.cache_requirements.raw_k_ring_shape[0])
        rkr_u, rlp_u, rrp_u, ris_u = _make_populated_raw_ring(rcap_u)
        sel_u = torch.full((B, caps_fp4.selection_width), -1, dtype=torch.int32, device=DEV)
        out_u = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
        b_u = qsa.bind(
            decl_fp4, scratch=sc_u, main_k_cache=k_fp4, main_v_cache=v_fp4,
            main_k_scales=ks_fp4, main_v_scales=vs_fp4,
            main_block_table=bt, compressed_k_cache=ck_bf16, compressed_block_table=bt,
            raw_k_ring=rkr_u, raw_logical_positions=rlp_u, raw_rope_positions=rrp_u,
            raw_interval_start_positions=ris_u, raw_state_slot_ids=req_ids,
            index_q_norm_weight=qw, index_k_norm_weight=kw,
            rope_cos=rc_s, rope_sin=rs_s, output=out_u, selected_positions=sel_u,
        )
        iq_prep_u = torch.empty((B, 4, 128), device=DEV, dtype=torch.bfloat16)
        scores_u = torch.empty((B, max_seq // GROUP_SIZE), device=DEV, dtype=torch.float32)
        elig_u = torch.empty((B,), device=DEV, dtype=torch.int32)
        merge_u = torch.empty((B,), device=DEV, dtype=torch.int32)
        topk_val_u = torch.empty((B, 512), device=DEV, dtype=torch.float32)
        topk_id_u = torch.empty((B, 512), device=DEV, dtype=torch.int32)
        po_u = torch.empty((B, sp_fp4, 16, 256), device=DEV, dtype=torch.float32)
        pl_u = torch.empty((B, sp_fp4, 16), device=DEV, dtype=torch.float32)

        def _run_b12x_unsorted_s1():
            qsa.run(b_u, **dyn_common, cache_only=True)
            qsa_kernels.launch_prepare_index_query(
                index_query=iq_raw, request_ids=req_ids, norm_weight=qw,
                rope_positions=rope_pos_t, rope_cos=rc_s, rope_sin=rs_s,
                prepared_query=iq_prep_u, caps=caps_fp4,
            )
            qsa_kernels.launch_score_representatives_tiled(
                prepared_query=iq_prep_u, query_positions=q_pos_t, request_ids=req_ids,
                sequence_lengths=seqlens_t, compressed_cache=ck_bf16, compressed_block_table=bt,
                scores=scores_u, eligible_counts=elig_u, merge_lengths=merge_u,
                group_offset=0, group_count=max_seq // GROUP_SIZE, caps=caps_fp4,
            )
            qsa_kernels.launch_topk_groups(
                scores=scores_u, eligible_counts=merge_u,
                topk_values=topk_val_u, topk_group_ids=topk_id_u,
                group_budget=512, skip_negative_lengths=False, stable_ties=False,
            )
            qsa_kernels.launch_expand_selected_groups(
                topk_group_ids=topk_id_u, eligible_counts=elig_u,
                query_positions=q_pos_t, selected_positions=sel_u, caps=caps_fp4,
            )

        def _run_b12x_nvfp4_unsorted_full():
            _run_b12x_unsorted_s1()
            qsa.launch_sparse_paged_gqa(
                query=q_main, key_cache=k_fp4, value_cache=v_fp4,
                key_scales=ks_fp4, value_scales=vs_fp4,
                block_table=bt, request_ids=req_ids,
                selected_positions=sel_u, query_positions=q_pos_t,
                output=out_u, output_lse=None,
                partial_output=po_u, partial_lse=pl_u,
                softmax_scale=1.0 / 16.0, block_n=16, splits=sp_fp4, direct=False,
            )

        graphs["b12x_unsorted_s1"] = capture_graph(_run_b12x_unsorted_s1)
        graphs["b12x_nvfp4_unsorted_full"] = capture_graph(_run_b12x_nvfp4_unsorted_full)
        if li_idx == 0:
            u_rl2 = ((out_u.float() - out_bufs["b12x_nvfp4"].float()).norm(dim=-1) / (out_bufs["b12x_nvfp4"].float().norm(dim=-1) + 1e-8)).mean().item()
            assert u_rl2 < 5e-3, f"b12x_nvfp4_unsorted_full parity check failed: rl2={u_rl2:.5f}"
        owners.extend([sc_u, rkr_u, rlp_u, rrp_u, ris_u, sel_u, out_u, b_u, iq_prep_u, scores_u, elig_u, merge_u, topk_val_u, topk_id_u, po_u, pl_u])

        # Exact QSA reference scores & top-512 groups for pure Recall@512 / ScoreCapture% evaluation!
        exact_top512_sets = []
        exact_top512_sums = []
        scores_exact_cpu = scores_triton_tmp.detach().cpu()
        for bi in range(B):
            g_cnt = int(elig_tmp[bi].item())
            sc_row = scores_exact_cpu[bi, :g_cnt]
            tk_v, tk_i = torch.topk(sc_row, k=min(512, g_cnt), largest=True, sorted=False)
            exact_top512_sets.append(set(tk_i.tolist()))
            exact_top512_sums.append(float(tk_v.sum().item()))

        # IsoIndex (EXACT SAME online scope as b12x: CommitAndPack + Prep + Stage-1 + Stage-2!)
        sp_bf16 = locked_splits["bfloat16"]
        direct_fp4 = False  # Always match b12x fixed attention_splits split+merge path!
        part_o = torch.empty((B, sp_fp4, 16, 256), device=DEV, dtype=torch.float32)
        part_l = torch.empty((B, sp_fp4, 16), device=DEV, dtype=torch.float32)
        part_o_bf = torch.empty((B, sp_bf16, 16, 256), device=DEV, dtype=torch.float32)
        part_l_bf = torch.empty((B, sp_bf16, 16), device=DEV, dtype=torch.float32)
        out_bf_eval = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
        rcap_iso = int(caps_fp4.cache_requirements.raw_k_ring_shape[0])
        rkr_iso, rlp_iso, rrp_iso, _ = _make_populated_raw_ring(rcap_iso)
        ring_bytes_iso = (
            rkr_iso.numel() * rkr_iso.element_size() + rlp_iso.numel() * rlp_iso.element_size()
            + rrp_iso.numel() * rrp_iso.element_size()
        )
        owners.extend([part_o, part_l, part_o_bf, part_l_bf, out_bf_eval, rkr_iso, rlp_iso, rrp_iso])

        iso_surv_map = {}
        iso_pure_bf16_rl2_map = {}
        iso_rec512_map = {}
        iso_sc_cap_map = {}
        for mtag, pool, ws, zv in [
            ("iso_fast", pool_2p2, ws_2p2, 1.0),
            ("iso_bal", pool_2p4, ws_2p4, 1.0),
            ("iso_acc", pool_2p4, ws_2p4, 1.5),
        ]:
            ob = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
            out_bufs[mtag] = ob
            owners.append(ob)
            graphs[f"{mtag}_s1"] = capture_graph(lambda pool=pool, ws=ws, zv=zv: ii.select_positions_cutedsl(
                pool=pool, ws=ws, gauge=gauge, index_query=iq_raw, comp_block_table=bt,
                query_positions=q_pos_t, sequence_lengths=seqlens_t, request_ids=req_ids,
                raw_index_key=rk_cur, raw_state_slot_ids=req_ids,
                raw_k_ring=rkr_iso, raw_logical_positions=rlp_iso, raw_rope_positions=rrp_iso, k_norm_w=kw,
                z_param=zv, apply_norm_rope=True, q_norm_w=qw, rope_cos=rc_s, rope_sin=rs_s, rms_eps=eps,
            ))
            iso_surv_map[mtag] = (ws.counters[:, 0].float() / (seqlens_t.float() / GROUP_SIZE)).mean().item() * 100.0

            # Measure pure-BF16 Stage-2 RL2 + Recall@512 + ScoreCapture% (unmasked by NVFP4 main KV!)
            qsa.launch_sparse_paged_gqa(
                query=q_main, key_cache=k_bf16, value_cache=v_bf16,
                block_table=bt, request_ids=req_ids,
                selected_positions=ws.selected_positions[:B], query_positions=q_pos_t,
                output=out_bf_eval, output_lse=None,
                partial_output=part_o_bf, partial_lse=part_l_bf,
                softmax_scale=1.0 / 16.0, block_n=16, splits=sp_bf16, direct=False,
            )
            torch.cuda.synchronize(DEV)
            iso_pure_bf16_rl2_map[mtag] = (
                ((out_bf_eval.float() - out_ref).norm(dim=-1) / (out_ref.norm(dim=-1) + 1e-8)).mean().item()
            )
            iso_gids_cpu = ws.out_group_ids[:B].detach().cpu().tolist()
            rec_l, scap_l = [], []
            for bi in range(B):
                g_cnt = int(elig_tmp[bi].item())
                valid_g = [g for g in iso_gids_cpu[bi] if 0 <= g < g_cnt]
                rec_l.append(len(set(valid_g) & exact_top512_sets[bi]) / max(1, len(exact_top512_sets[bi])) * 100.0)
                iso_sum = float(scores_exact_cpu[bi, valid_g].sum().item()) if valid_g else 0.0
                scap_l.append(iso_sum / max(1e-8, exact_top512_sums[bi]) * 100.0)
            iso_rec512_map[mtag] = sum(rec_l) / len(rec_l)
            iso_sc_cap_map[mtag] = sum(scap_l) / len(scap_l)

            graphs[f"{mtag}_full"] = capture_graph(lambda pool=pool, ws=ws, zv=zv, ob=ob: ii.run_isoindex_qsa_e2e(
                pool=pool, ws=ws, gauge=gauge, query=q_main, index_query=iq_raw,
                main_k_cache=k_fp4, main_v_cache=v_fp4, main_k_scales=ks_fp4, main_v_scales=vs_fp4,
                main_block_table=bt, comp_block_table=bt, request_ids=req_ids,
                query_positions=q_pos_t, sequence_lengths=seqlens_t,
                raw_index_key=rk_cur, raw_state_slot_ids=req_ids,
                raw_k_ring=rkr_iso, raw_logical_positions=rlp_iso, raw_rope_positions=rrp_iso, k_norm_w=kw,
                output=ob, partial_output=part_o, partial_lse=part_l,
                attention_splits=sp_fp4, direct=direct_fp4, z_param=zv,
                apply_norm_rope=True, q_norm_w=qw, rope_cos=rc_s, rope_sin=rs_s, rms_eps=eps,
            ))

        # ---- TRUE INTERLEAVED L2-FLUSHED REPLAY ACROSS ALL 17 GRAPHS (10% trimmed mean = 0.064us res!) ----
        med_us = time_graphs_interleaved_l2flush(graphs, warmup=10, iters=40, use_trimmed_mean=True)

        for k, v in med_us.items():
            per_layer_metrics[k].append(v)
        for mtag in ("iso_fast", "iso_bal", "iso_acc"):
            per_layer_metrics[f"{mtag}_surv"].append(iso_surv_map[mtag])
            per_layer_metrics[f"{mtag}_pure_bf16_rl2"].append(iso_pure_bf16_rl2_map[mtag])
            per_layer_metrics[f"{mtag}_recall512_pct"].append(iso_rec512_map[mtag])
            per_layer_metrics[f"{mtag}_score_capture_pct"].append(iso_sc_cap_map[mtag])
            ob = out_bufs[mtag]
            per_layer_metrics[f"{mtag}_rl2_vs_qsa"].append(
                ((ob.float() - out_ref).norm(dim=-1) / (out_ref.norm(dim=-1) + 1e-8)).mean().item()
            )
        for btag in ("b12x_bf16", "b12x_fp8", "b12x_nvfp4"):
            per_layer_metrics[f"{btag}_rl2_vs_qsa"].append(
                ((out_bufs[btag].float() - out_ref).norm(dim=-1) / (out_ref.norm(dim=-1) + 1e-8)).mean().item()
            )

        if li_idx == 0 and fixed_splits is None:
            # Full symmetric VRAM accounting (main KV + indexer + gauges + raw ring + block tables + decode ws)
            tot_toks = sum(req_lens)
            main_bf16_b = k_bf16.numel() * 2 + v_bf16.numel() * 2
            main_fp8_b = k_fp8.numel() * 1 + v_fp8.numel() * 1 + 8
            main_fp4_b = k_fp4.numel() + v_fp4.numel() + ks_fp4.numel() + vs_fp4.numel()
            idx_bf16_b = ck_bf16.numel() * 2
            bt_bytes_1L = 2 * bt.numel() * bt.element_size()
            gauge_b = sum(
                t.numel() * t.element_size()
                for t in (gauge.mu_k_nope, gauge.gq_rope, gauge.gk_rope, gauge.GQ_nope, gauge.GK_nope, gauge.rad128)
            )
            s2_part_b = part_o.numel() * 4 + part_l.numel() * 4
            mib = 1024 ** 2
            vram_report = {
                "tot_tokens": tot_toks,
                "accounting": "10L * (main_kv + indexer + gauge + raw_ring + block_tables) + shared_1L_decode_workspace",
                "b12x_bf16_10L_mib": round((10 * (main_bf16_b + idx_bf16_b + ring_bytes_b12x + bt_bytes_1L) + ws_bytes_map["b12x_bf16"]) / mib, 2),
                "b12x_fp8_10L_mib": round((10 * (main_fp8_b + idx_bf16_b + ring_bytes_b12x + bt_bytes_1L) + ws_bytes_map["b12x_fp8"]) / mib, 2),
                "b12x_nvfp4_10L_mib": round((10 * (main_fp4_b + idx_bf16_b + ring_bytes_b12x + bt_bytes_1L) + ws_bytes_map["b12x_nvfp4"]) / mib, 2),
                "iso_fast_nvfp4_10L_mib": round((10 * (main_fp4_b + pool_2p2.nbytes + gauge_b + ring_bytes_iso + bt_bytes_1L) + ws_2p2.nbytes + s2_part_b) / mib, 2),
                "iso_bal_acc_nvfp4_10L_mib": round((10 * (main_fp4_b + pool_2p4.nbytes + gauge_b + ring_bytes_iso + bt_bytes_1L) + ws_2p4.nbytes + s2_part_b) / mib, 2),
                "indexer_only_10L_mib": {
                    "b12x_bf16": round(10 * (idx_bf16_b + ring_bytes_b12x) / mib, 2),
                    "iso_2p2": round(10 * (pool_2p2.nbytes + gauge_b + ring_bytes_iso) / mib, 2),
                    "iso_2p4": round(10 * (pool_2p4.nbytes + gauge_b + ring_bytes_iso) / mib, 2),
                },
            }

        del graphs, owners, out_bufs, k_bf16, v_bf16, k_fp8, v_fp8, k_fp4, v_fp4, ks_fp4, vs_fp4, ck_bf16
        del pool_2p2, pool_2p4, ws_2p2, ws_2p4
        gc.collect()
        torch.cuda.empty_cache()

    summary = {}
    per_layer_stats = {}
    for k, vals in per_layer_metrics.items():
        n_v = len(vals)
        mu = sum(vals) / n_v
        sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, n_v - 1)) if n_v > 1 else 0.0
        summary[k] = round(mu, 3)
        per_layer_stats[k] = {
            "mean": round(mu, 3), "std": round(sd, 3),
            "min": round(min(vals), 3), "max": round(max(vals), 3),
            "layers": [round(x, 3) for x in vals],
        }
    summary["locked_splits"] = dict(locked_splits)
    summary["vram"] = vram_report
    summary["per_layer_stats"] = per_layer_stats

    if not quiet:
        print(
            f"{label:12s} (sp={locked_splits['bfloat16']}/{locked_splits['float8_e4m3fn']}/{locked_splits['nvfp4_4o6kv']}) | "
            f"S1: b12x={summary['b12x_nvfp4_s1']:5.1f} (unsort={summary['b12x_unsorted_s1']:5.1f}, FP8c*={summary['b12x_score_fp8_kernel_only']:5.1f}) vs "
            f"IsoB={summary['iso_bal_s1']:5.1f} ({summary['b12x_nvfp4_s1']/summary['iso_bal_s1']:4.2f}x / {summary['b12x_unsorted_s1']/summary['iso_bal_s1']:4.2f}x unsort) | "
            f"QSA-E2E: FP4={summary['b12x_nvfp4_full']:5.1f} (unsort={summary['b12x_nvfp4_unsorted_full']:5.1f}) vs "
            f"IsoB={summary['iso_bal_full']:5.1f} ({summary['b12x_nvfp4_full']/summary['iso_bal_full']:4.2f}x / {summary['b12x_nvfp4_unsorted_full']/summary['iso_bal_full']:4.2f}x) | "
            f"Rec512={summary['iso_bal_recall512_pct']:.1f}% BF16-RL2={summary['iso_bal_pure_bf16_rl2']:.4f}",
            flush=True,
        )
    return summary


@torch.no_grad()
def bench_table3_append(
    layer_meta: dict, gauges: dict, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
    pd_decls: dict, sess: PreparationSession, plan_cache: dict,
):
    """
    Table 3: Realistic online continuous-batching append overhead (reading directly from raw_k_ring
    + shuffled block-table lookup on BOTH sides, compiled b12x support programs via `qsa.run(..., cache_only=True)`).
    Uses K_COLD=8 distinct buffer instances per L2-flushed graph (0.256 us resolution, eliminating Blackwell's
    2.048 us single-replay event quantization!) and true interleaved warm timing (60 replays/bracket).
    """
    print("\n=== TABLE 3: ONLINE CONTINUOUS-BATCHING DECODE APPEND (K=8 Cold 0.256us res + Interleaved Warm) ===", flush=True)
    li = SAMPLE_LAYERS[0]
    gauge = gauges[li]
    kw = layer_meta[li]["k_layernorm_weight"].to(DEV).contiguous()
    qw = layer_meta[li]["q_layernorm_weight"].to(DEV).contiguous()
    eps = layer_meta["rms_norm_eps"]
    rc_8k = rope_cos[:8192].contiguous()
    rs_8k = rope_sin[:8192].contiguous()
    K_COLD = 8
    out = {}

    for B in (1, 8, 16):
        # 1. Main KV write_kv across ALL 3 formats (BF16, FP8, NVFP4) with K_COLD=8 distinct caches
        n_pg = B * 64
        torch.manual_seed(777 + B)
        kv_sets = []
        for _ in range(K_COLD):
            perm_p = torch.randperm(n_pg, device=DEV, dtype=torch.int64)[:B]
            slots_i = perm_p * PAGE_SIZE + (torch.arange(B, device=DEV, dtype=torch.int64) % PAGE_SIZE)
            kv_sets.append((
                torch.randn((B, 2, 256), device=DEV, dtype=torch.bfloat16),
                torch.randn((B, 2, 256), device=DEV, dtype=torch.bfloat16),
                slots_i,
                torch.empty((n_pg, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.bfloat16),
                torch.empty((n_pg, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.bfloat16),
                torch.empty((n_pg, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.float8_e4m3fn),
                torch.empty((n_pg, PAGE_SIZE, 2, 256), device=DEV, dtype=torch.float8_e4m3fn),
                torch.ones((1,), device=DEV, dtype=torch.float32),
                torch.ones((1,), device=DEV, dtype=torch.float32),
                torch.empty((n_pg, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8),
                torch.empty((n_pg, PAGE_SIZE, 2, 128), device=DEV, dtype=torch.uint8),
                torch.empty((n_pg, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8),
                torch.empty((n_pg, PAGE_SIZE, 2, 16), device=DEV, dtype=torch.uint8),
            ))

        def _wk_bf16():
            for kt, vt, sl, k16, v16, *_ in kv_sets:
                paged_decode.write_kv(pd_decls["bfloat16"], key=kt, value=vt, k_cache=k16, v_cache=v16, slot_mapping=sl)

        def _wk_fp8():
            for kt, vt, sl, _k16, _v16, k8, v8, kd, vd, *_ in kv_sets:
                paged_decode.write_kv(pd_decls["float8_e4m3fn"], key=kt, value=vt, k_cache=k8, v_cache=v8, slot_mapping=sl, k_scale=kd, v_scale=vd)

        def _wk_fp4():
            for kt, vt, sl, _k16, _v16, _k8, _v8, _kd, _vd, k4, v4, ks4, vs4 in kv_sets:
                paged_decode.write_kv(pd_decls["nvfp4_4o6kv"], key=kt, value=vt, k_cache=k4, v_cache=v4, slot_mapping=sl, k_scales=ks4, v_scales=vs4)

        wk_graphs = {
            "bf16": capture_graph(_wk_bf16),
            "fp8": capture_graph(_wk_fp8),
            "nvfp4": capture_graph(_wk_fp4),
        }
        wk_cold = time_graphs_interleaved_l2flush(wk_graphs, warmup=10, iters=40, divisor=K_COLD)
        wk_warm = time_graphs_interleaved_warm(wk_graphs, warmup=10, inner=15, outer=15, divisor=K_COLD)
        del wk_graphs, kv_sets
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Indexer ring-commit + group compress/pack (compiled b12x cache_only vs IsoIndex CommitAndPack, K_COLD=8, shuffled pages!)
        caps_b12, decl_b12 = prepare_qsa_plan_cached(sess, plan_cache, B, 8192, n_pg, "nvfp4_4o6kv", 4, rope_cos, rope_sin, eps)
        req_b12 = caps_b12.cache_requirements
        ring_cap = int(req_b12.raw_k_ring_shape[0])
        rid = torch.arange(B, device=DEV, dtype=torch.int64)
        qsl = torch.arange(B + 1, device=DEV, dtype=torch.int32)
        n_acc = torch.ones((B,), device=DEV, dtype=torch.int32)
        is_pref = torch.zeros((B,), dtype=torch.bool, device=DEV)
        q_dummy = torch.zeros((B, 16, 256), dtype=torch.bfloat16, device=DEV)
        iq_dummy = torch.zeros((B, 4, 128), dtype=torch.bfloat16, device=DEV)

        # Shared tiny dummy main KV for binding (never touched by cache_only=True)
        mk_d = torch.zeros((n_pg, *req_b12.main_k_page_shape), dtype=torch.uint8, device=DEV)
        mv_d = torch.zeros((n_pg, *req_b12.main_v_page_shape), dtype=torch.uint8, device=DEV)
        mks_d = torch.zeros((n_pg, *req_b12.main_k_scale_page_shape), dtype=torch.uint8, device=DEV)
        mvs_d = torch.zeros((n_pg, *req_b12.main_v_scale_page_shape), dtype=torch.uint8, device=DEV)
        sc_d = torch.empty(decl_b12.scratch_specs()[0].shape, dtype=decl_b12.scratch_specs()[0].dtype, device=DEV)
        out_d = torch.empty((B, 16, 256), dtype=torch.bfloat16, device=DEV)
        sel_d = torch.full((B, caps_b12.selection_width), -1, dtype=torch.int32, device=DEV)
        ws_2 = ii.IsoIndexWorkspace(B, 2048, 2, DEV)
        ws_4 = ii.IsoIndexWorkspace(B, 2048, 4, DEV)

        idx_sets = []
        for k_i in range(K_COLD):
            torch.manual_seed(9000 + B * 100 + k_i)
            cbt_i = torch.randperm(n_pg, device=DEV, dtype=torch.int32).view(B, 64).contiguous()
            rkr_i = torch.randn((B, ring_cap, 128), dtype=torch.bfloat16, device=DEV)
            rlp_i = torch.full((B, ring_cap), 4096, dtype=torch.int64, device=DEV)
            rrp_i = torch.full((B, ring_cap, 1), 4096, dtype=torch.int64, device=DEV)
            ris_i = torch.full((B,), -1, dtype=torch.int64, device=DEV)
            rk_i = torch.randn((B, 128), dtype=torch.bfloat16, device=DEV)
            ck_i = torch.empty((n_pg, COMP_PAGE_SIZE, 128), device=DEV, dtype=torch.bfloat16)
            b_i = qsa.bind(
                decl_b12, scratch=sc_d, main_k_cache=mk_d, main_v_cache=mv_d,
                main_k_scales=mks_d, main_v_scales=mvs_d, main_block_table=cbt_i,
                compressed_k_cache=ck_i, compressed_block_table=cbt_i,
                raw_k_ring=rkr_i, raw_logical_positions=rlp_i, raw_rope_positions=rrp_i,
                raw_interval_start_positions=ris_i, raw_state_slot_ids=rid,
                index_q_norm_weight=qw, index_k_norm_weight=kw,
                rope_cos=rc_8k, rope_sin=rs_8k, output=out_d, selected_positions=sel_d,
            )
            p2_i = ii.IsoIndexPagedPool(n_pg, 2, DEV)
            p4_i = ii.IsoIndexPagedPool(n_pg, 4, DEV)
            rkr_iso2, rlp_iso2, rrp_iso2 = rkr_i.clone(), rlp_i.clone(), rrp_i.clone()
            rkr_iso4, rlp_iso4, rrp_iso4 = rkr_i.clone(), rlp_i.clone(), rrp_i.clone()
            g_i = ii.IsoIndexGauge(
                mu_k_nope=gauge.mu_k_nope.clone(), gq_rope=gauge.gq_rope.clone(),
                gk_rope=gauge.gk_rope.clone(), GQ_nope=gauge.GQ_nope.clone(),
                GK_nope=gauge.GK_nope.clone(), rad128=gauge.rad128.clone(),
            )
            idx_sets.append((cbt_i, rkr_iso2, rlp_iso2, rrp_iso2, rkr_iso4, rlp_iso4, rrp_iso4, rk_i, b_i, p2_i, p4_i, g_i, ck_i, ris_i, rkr_i, rlp_i, rrp_i))

        def _time_pattern(qpos_list):
            qp = torch.tensor(qpos_list, device=DEV, dtype=torch.int64)
            rp = qp.unsqueeze(-1).contiguous()
            sl = (qp + 1).to(torch.int32).contiguous()

            def _b12_step():
                for _cbt, _r2, _l2, _p2, _r4, _l4, _p4, rk_i, b_i, *_ in idx_sets:
                    qsa.run(
                        b_i, query=q_dummy, index_query=iq_dummy, raw_index_key=rk_i,
                        request_ids=rid, query_positions=qp, rope_positions=rp,
                        sequence_lengths=sl, query_start_loc=qsl,
                        num_accepted_tokens=n_acc, is_prefilling=is_pref, cache_only=True,
                    )

            def _iso_step(use_4b: bool):
                ws = ws_4 if use_4b else ws_2
                for cbt_i, r2, l2, p2, r4, l4, p4, rk_i, _b, p2_i, p4_i, g_i, *_ in idx_sets:
                    ii.commit_and_pack_cutedsl(
                        pool=(p4_i if use_4b else p2_i), ws=ws, gauge=g_i,
                        raw_index_key=rk_i, request_ids=rid, query_positions=qp,
                        raw_state_slot_ids=rid,
                        raw_k_ring=(r4 if use_4b else r2),
                        raw_logical_positions=(l4 if use_4b else l2),
                        raw_rope_positions=(p4 if use_4b else p2),
                        comp_block_table=cbt_i, k_norm_w=kw, rope_cos=rc_8k, rope_sin=rs_8k, rms_eps=eps,
                    )

            t3_graphs = {
                "b12x_bf16": capture_graph(_b12_step),
                "iso_2p2": capture_graph(lambda: _iso_step(False)),
                "iso_2p4": capture_graph(lambda: _iso_step(True)),
            }
            cold_med = time_graphs_interleaved_l2flush(t3_graphs, warmup=10, iters=40, divisor=K_COLD)
            warm_med = time_graphs_interleaved_warm(t3_graphs, warmup=10, inner=15, outer=15, divisor=K_COLD)
            return {
                "b12x_bf16_cold_us": round(cold_med["b12x_bf16"], 2),
                "b12x_bf16_warm_us": round(warm_med["b12x_bf16"], 2),
                "iso_2p2_cold_us": round(cold_med["iso_2p2"], 2),
                "iso_2p2_warm_us": round(warm_med["iso_2p2"], 2),
                "iso_2p4_cold_us": round(cold_med["iso_2p4"], 2),
                "iso_2p4_warm_us": round(warm_med["iso_2p4"], 2),
            }

        simul_res = _time_pattern([4099] * B)
        if B == 1:
            non_close = _time_pattern([4097])
            stagger_res = {k: round(0.75 * non_close[k] + 0.25 * simul_res[k], 2) for k in simul_res}
            stagger_res["non_close_step"] = non_close
        else:
            stagger_pos = [4096 + (i % 4) for i in range(B)]
            stagger_res = _time_pattern(stagger_pos)

        row = {
            "b12x_bf16_write_kv_cold_us": round(wk_cold["bf16"], 2),
            "b12x_bf16_write_kv_warm_us": round(wk_warm["bf16"], 2),
            "b12x_fp8_write_kv_cold_us": round(wk_cold["fp8"], 2),
            "b12x_fp8_write_kv_warm_us": round(wk_warm["fp8"], 2),
            "b12x_nvfp4_write_kv_cold_us": round(wk_cold["nvfp4"], 2),
            "b12x_nvfp4_write_kv_warm_us": round(wk_warm["nvfp4"], 2),
            "staggered_per_step": stagger_res,
            "simultaneous_all_close": simul_res,
        }
        out[str(B)] = row
        print(
            f"  B={B:2d} | write_kv (cold/warm): BF16={wk_cold['bf16']:.2f}/{wk_warm['bf16']:.2f} "
            f"FP8={wk_cold['fp8']:.2f}/{wk_warm['fp8']:.2f} NVFP4={wk_cold['nvfp4']:.2f}/{wk_warm['nvfp4']:.2f}us | "
            f"Staggered ring+pack (cold/warm): b12x={stagger_res['b12x_bf16_cold_us']:.2f}/{stagger_res['b12x_bf16_warm_us']:.2f} "
            f"Iso2+2={stagger_res['iso_2p2_cold_us']:.2f}/{stagger_res['iso_2p2_warm_us']:.2f} "
            f"Iso2+4={stagger_res['iso_2p4_cold_us']:.2f}/{stagger_res['iso_2p4_warm_us']:.2f}us",
            flush=True,
        )
        del idx_sets, mk_d, mv_d, mks_d, mvs_d, sc_d, out_d, sel_d, ws_2, ws_4
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--gov-data-dir", default=None, help="Optional cross-domain GovReport capture dir for 128K/256K verification")
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--presoak", type=float, default=30.0)
    ap.add_argument("--clock-mhz", type=int, default=2200)
    ap.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    ap.add_argument("--batches", type=int, nargs="*", default=BATCHES)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    if args.clock_mhz > 0:
        lock_gpu_clocks(args.clock_mhz)

    layer_meta = torch.load(os.path.join(args.data_dir, "layer_meta.pt"), map_location="cpu", weights_only=True)
    gauges = load_gauges(args.gauge_path, DEV)
    rope_cos, rope_sin = build_qsa_rope_tables(
        layer_meta["inv_freq"], 262144 + 128, DEV, float(layer_meta.get("attention_scaling", 1.0))
    )

    if args.presoak > 0:
        presoak_gpus(args.presoak, [0])

    phys_devs = physical_gpu_indices()
    phys_dev0 = phys_devs[0]
    results = {
        "model": "Qwen/Qwen4-35B-A3B",
        "physical_gpu_index": phys_dev0,
        "clock_lock_mhz": args.clock_mhz,
        "telemetry_post_soak": query_gpu_telemetry(phys_dev0),
        "in_run_telemetry": {},
        "sample_layers": SAMPLE_LAYERS,
        "notes": {
            "table2_scope": "QSA-layer E2E decode step (1 of 10 QSA layers in 40-layer Qwen4-35B-A3B). Both stock b12x.attention.qsa.run and IsoIndex include online raw-ring commit + closing-group compress/pack + query RMSNorm/RoPE + Stage-1 selection + Stage-2 GQA inside timed CUDAGraphs. Stock b12x.attention.qsa.run additionally provides deterministic lower-group-ID tie-breaking & canonical descending sort (stabilize_topk, ~104us), 3-axis M-RoPE, speculative multi-token verification, and DCP; IsoIndexCommitAndPackKernel is 1D scalar RoPE, 1-tok/req decode, unsorted/non-deterministic ties, no DCP. To isolate compression bandwidth from stabilize_topk, Table 2 ALSO reports b12x_unsorted_s1 and b12x_nvfp4_unsorted_full (exact b12x online ring/prep + Triton tiled score + topk_groups(stable_ties=False) + expand, omitting stabilize_topk).",
            "interleaving": "True per-iteration interleaved replay across all 17 graphs per layer (Table 2) with rotated order, 256 MiB L2 flush before every replay, and 10% trimmed mean across 40 iters (0.064 us resolution, eliminating Blackwell's 2.048 us single-replay event quantization). Table 3 uses K_COLD=8 interleaved cold + warm replay.",
            "b12x_score_probes": "All three isolated b12x scorer kernel-only probes exclude prep, topk, stabilize, and expand: (1) b12x_score_triton_tiled_bf16_kernel_only (prod qsa.run Triton BF16 scorer, 64 B/tok/L), (2) b12x_score_bf16_cute_kernel_only (CuTeDSL BF16, default bounded=False), and (3) b12x_score_fp8_kernel_only (CuTeDSL FP8, default bounded=False, true float8_e4m3fn query & cache with verified cosine similarity > 0.99).",
            "accuracy_metrics": "Reports BOTH NVFP4-masked Stage-2 RL2 (iso_*_rl2_vs_qsa) AND unmasked Pure-BF16 Stage-2 RL2 (iso_*_pure_bf16_rl2), exact Recall@512 (iso_*_recall512_pct), and exact ScoreCapture% (iso_*_score_capture_pct).",
            "std_formula": "Sample standard deviation (ddof=1) across the 6 sampled QSA layers.",
        },
        "uniform": {},
        "ragged_b8": None,
        "cross_domain_govreport": {},
        "table3_append": None,
    }

    plan_cache = {}
    with PreparationSession(device=DEV, autotune=False) as sess:
        pd_decls = {}
        for kv_fmt in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"):
            pd_caps = paged_decode.Caps(
                device=DEV, num_q_heads=16, num_kv_heads=2, head_dim_qk=256, head_dim_vo=256,
                page_size=PAGE_SIZE, max_batch=16, max_q_per_req=1, kv_dtype=kv_fmt,
                window_left=-1, causal=True, has_sinks=False,
            )
            decl = paged_decode.plan(pd_caps)
            sess.prepare((decl.request(name=f"pd_s3_{kv_fmt}", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
            pd_decls[kv_fmt] = decl
        pd_decl = pd_decls["nvfp4_4o6kv"]

        mon_t2 = TelemetryMonitor([phys_dev0], interval_s=0.5).start()
        print("\n=== TABLE 2: TRUE INTERLEAVED UNIFORM DECODE LATENCY & SYMMETRIC VRAM (2200 MHz, 6-layer avg) ===", flush=True)
        for L in args.lengths:
            for B in args.batches:
                lbl = f"L{L//1024}K_B{B}"
                if B == 1:
                    r_cl = bench_config(lbl, [L], args.data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl, q_rank_offset=0, quiet=True)
                    r_nc = bench_config(lbl, [L], args.data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl, q_rank_offset=1, quiet=True, fixed_splits=r_cl["locked_splits"])
                    merged = {}
                    for k, v in r_cl.items():
                        if isinstance(v, (int, float)):
                            merged[k] = round(0.25 * v + 0.75 * r_nc[k], 3)
                    merged["locked_splits"] = r_cl["locked_splits"]
                    merged["vram"] = r_cl["vram"]
                    merged["closing_step"] = {k: v for k, v in r_cl.items() if isinstance(v, (int, float))}
                    merged["non_closing_step"] = {k: v for k, v in r_nc.items() if isinstance(v, (int, float))}
                    merged["per_layer_stats_closing"] = r_cl["per_layer_stats"]
                    merged["per_layer_stats_non_closing"] = r_nc["per_layer_stats"]
                    results["uniform"][lbl] = merged
                    ls = merged["locked_splits"]
                    print(
                        f"{lbl:12s} (sp={ls['bfloat16']}/{ls['float8_e4m3fn']}/{ls['nvfp4_4o6kv']}, 75/25) | "
                        f"S1: b12x={merged['b12x_nvfp4_s1']:5.1f} (unsort={merged['b12x_unsorted_s1']:5.1f}, FP8c*={merged['b12x_score_fp8_kernel_only']:5.1f}) vs "
                        f"IsoB={merged['iso_bal_s1']:5.1f} ({merged['b12x_nvfp4_s1']/merged['iso_bal_s1']:4.2f}x / {merged['b12x_unsorted_s1']/merged['iso_bal_s1']:4.2f}x unsort) | "
                        f"QSA-E2E: FP4={merged['b12x_nvfp4_full']:5.1f} (unsort={merged['b12x_nvfp4_unsorted_full']:5.1f}) vs "
                        f"IsoB={merged['iso_bal_full']:5.1f} ({merged['b12x_nvfp4_full']/merged['iso_bal_full']:4.2f}x / {merged['b12x_nvfp4_unsorted_full']/merged['iso_bal_full']:4.2f}x) | "
                        f"Rec512={merged['iso_bal_recall512_pct']:.1f}% BF16-RL2={merged['iso_bal_pure_bf16_rl2']:.4f}",
                        flush=True,
                    )
                else:
                    results["uniform"][lbl] = bench_config(
                        lbl, [L] * B, args.data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl
                    )
                with open(args.out_json, "w") as f:
                    json.dump(results, f, indent=2)

        if 262144 in args.lengths and 8 in args.batches:
            print("\n=== TABLE 2B: RAGGED B=8 ([8K,16K,32K,32K,64K,128K,128K,256K]) ===", flush=True)
            results["ragged_b8"] = bench_config(
                "Ragged_B8", RAGGED_B8, args.data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl
            )
        results["in_run_telemetry"]["table2"] = mon_t2.stop()
        print(f"Table 2 in-run telemetry: {results['in_run_telemetry']['table2']}", flush=True)

        if args.gov_data_dir and os.path.isdir(args.gov_data_dir):
            print(f"\n=== CROSS-DOMAIN GOVREPORT VERIFICATION ({args.gov_data_dir}, 128K & 256K) ===", flush=True)
            mon_gov = TelemetryMonitor([phys_dev0], interval_s=0.5).start()
            for L in (131072, 262144):
                for B in (1, 8, 16):
                    lbl = f"Gov_L{L//1024}K_B{B}"
                    if B == 1:
                        r_cl = bench_config(lbl, [L], args.gov_data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl, q_rank_offset=0, quiet=True)
                        r_nc = bench_config(lbl, [L], args.gov_data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl, q_rank_offset=1, quiet=True, fixed_splits=r_cl["locked_splits"])
                        merged = {k: round(0.25 * v + 0.75 * r_nc[k], 3) for k, v in r_cl.items() if isinstance(v, (int, float))}
                        merged["locked_splits"] = r_cl["locked_splits"]
                        merged["per_layer_stats_closing"] = r_cl["per_layer_stats"]
                        merged["per_layer_stats_non_closing"] = r_nc["per_layer_stats"]
                        results["cross_domain_govreport"][lbl] = merged
                        print(
                            f"{lbl:14s} (75/25) | surv: F={merged['iso_fast_surv']:.2f}% B={merged['iso_bal_surv']:.2f}% A={merged['iso_acc_surv']:.2f}% | "
                            f"S1: b12x={merged['b12x_nvfp4_s1']:.1f} vs IsoB={merged['iso_bal_s1']:.1f} ({merged['b12x_nvfp4_s1']/merged['iso_bal_s1']:.2f}x) | "
                            f"E2E: FP4={merged['b12x_nvfp4_full']:.1f} vs IsoB={merged['iso_bal_full']:.1f} ({merged['b12x_nvfp4_full']/merged['iso_bal_full']:.2f}x)",
                            flush=True,
                        )
                    else:
                        r_g = bench_config(lbl, [L] * B, args.gov_data_dir, layer_meta, gauges, rope_cos, rope_sin, sess, plan_cache, pd_decl)
                        results["cross_domain_govreport"][lbl] = r_g
            results["in_run_telemetry"]["cross_domain_govreport"] = mon_gov.stop()

        mon_t3 = TelemetryMonitor([phys_dev0], interval_s=0.5).start()
        results["table3_append"] = bench_table3_append(layer_meta, gauges, rope_cos, rope_sin, pd_decls, sess, plan_cache)
        results["in_run_telemetry"]["table3"] = mon_t3.stop()
        print(f"Table 3 in-run telemetry: {results['in_run_telemetry']['table3']}", flush=True)

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSTAGE 3 COMPLETE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
