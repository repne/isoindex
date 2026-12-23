"""
Stage 1 (Qwen4-35B-A3B Native-QSA — Table 4: Apples-to-Apples Production-Kernel TTFT,
Prefill Pack/Write Overhead & Peak VRAM at 2200 MHz Locked + 30s Pre-Soak).

100% PRODUCTION KERNELS ON BOTH SIDES (ZERO eager PyTorch prefill crutches, ZERO shadow BF16 buffers!):
  - qsa_bf16:            b12x paged_decode.write_kv(bf16) + b12x qsa.run(max_q_rows=4096, direct_kv_warps=4)
  - qsa_fp8:             b12x paged_decode.write_kv(fp8)  + b12x qsa.run(max_q_rows=4096, direct_kv_warps=4)
  - qsa_fp8_tc:          b12x paged_decode.write_kv(fp8)  + b12x qsa.run(max_q_rows=4096, selected_forward_fp8=True)
  - qsa_nvfp4:           b12x paged_decode.write_kv(fp4)  + b12x qsa.run(max_q_rows=4096, direct_kv_warps=2)
  - isoindex_2p2_nvfp4:  b12x paged_decode.write_kv(fp4)  + CuTeDSL IsoIndexPackKernel(2+2b) + select + direct GQA
  - isoindex_2p4_nvfp4:  b12x paged_decode.write_kv(fp4)  + CuTeDSL IsoIndexPackKernel(2+4b) + select + direct GQA

Also measures isolated production-kernel `pack_write_ms` (b12x `write_kv` + `qsa.run(..., cache_only=True)` vs
b12x `write_kv` + `ii.pack_groups_cutedsl`), runs 2 alternating-order passes (forward + reverse) to cancel
thermal/power drift, enforces `lock_gpu_clocks(2200)`, and records in-run GPU clock/power/temperature telemetry.

Saves results to `results/qwen4_35b_a3b_isoindex_stage1_ttft_2200mhz.json`.
"""
import argparse
import gc
import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import isoindex_cutedsl as ii  # MUST import before b12x so /home/repne/flashinfer is prepended to sys.path!
from b12x.attention import paged_decode, qsa
from b12x.preparation import PreparationSession, PreparedCall

from qwen4_isoindex_common import (
    COMP_PAGE_SIZE,
    DEFAULT_MODEL,
    DENSE_ATTN_MASK,
    GROUP_SIZE,
    PAGE_SIZE,
    NativeQSAMethodLayer,
    TelemetryMonitor,
    build_qsa_rope_tables,
    load_disjoint_tokens_with_provenance,
    load_gauges,
    load_qwen4_model,
    lock_gpu_clocks,
    make_hybrid_cache,
    measure_linear_state_bytes,
    method_spec,
    native_qsa_e2e_forward,
    physical_gpu_indices,
    presoak_gpus,
    query_gpu_telemetry,
    reset_gpu_clocks,
    sync_all,
)

CHUNK_SIZE = 4096
START_OFFSET = 1_600_000
DEFAULT_GAUGE_PATH = "results/qwen4_35b_a3b_isoindex_gauges.pt"
DEFAULT_OUT_JSON = "results/qwen4_35b_a3b_isoindex_stage1_ttft_2200mhz.json"
LENGTHS = [8192, 16384, 32768, 65536, 131072, 262144]
METHODS = ["qsa_bf16", "qsa_fp8", "qsa_fp8_tc", "qsa_nvfp4", "isoindex_2p2_nvfp4", "isoindex_2p4_nvfp4"]


def analytical_iso_dec_ws_bytes(max_groups: int, lsb_bits: int, attention_splits: int = 16) -> int:
    """Exact byte count of 1L B=1 IsoIndexWorkspace + Stage-2 split-K partials without GPU allocation."""
    B = 1
    lut_n = 4 * (1 << lsb_bits)
    thresh_n = 4 * ((1 << lsb_bits) - 1)
    ws_b = (
        B * 4 * 128 * 4          # q_tilde f32
        + B * 4 * 128 * 1        # q_fp8 u8
        + B * 28 * 4             # q_meta f32
        + 2 * B * 1024 * 4       # hist_L, hist_U i32
        + B * max_groups * 4     # lu_scratch u32
        + B * 2 * 4              # thresh f32
        + 3 * B * max_groups * 4 # surv_ids, cand_ids, cand_scores
        + B * 2 * 4              # counters i32
        + B * 512 * 4            # out_group_ids i32
        + B * 2051 * 4           # selected_positions i32
        + (lut_n + thresh_n) * 4 # lut + sub_thresh f32
    )
    s2_b = B * attention_splits * 16 * 256 * 4 + B * attention_splits * 16 * 4
    return ws_b + s2_b


def exact_b12x_dec_ws_bytes(dev: torch.device, L: int, kv_fmt: str, rms_eps: float) -> int:
    """Exact byte count of 1L B=1 b12x QSA decode scratch + selected_positions via qsa.plan()."""
    n_pages = ((L + PAGE_SIZE - 1) // PAGE_SIZE)
    caps = qsa.Caps(
        device=dev, max_batch=1, max_raw_state_slots=1, max_q_rows=1, max_seq_len=L,
        num_main_cache_pages=n_pages, num_compressed_cache_pages=n_pages,
        main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
        q_heads=16, kv_heads=2, head_dim=256,
        index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
        compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=rms_eps,
        kv_format=kv_fmt, attention_splits=16,
    )
    decl = qsa.plan(caps)
    spec = decl.scratch_specs()[0]
    n_elems = 1
    for s in spec.shape:
        n_elems *= int(s)
    elem_sz = torch.empty((), dtype=spec.dtype).element_size()
    return n_elems * elem_sz + caps.selection_width * 4


def prepare_pd_decls(devs_used):
    pd_decls = {di: {} for di in devs_used}
    for di in devs_used:
        dev = torch.device(f"cuda:{di}")
        with torch.cuda.device(dev), PreparationSession(device=dev, autotune=False) as sess:
            for kv_fmt in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"):
                pd_caps = paged_decode.Caps(
                    device=dev, num_q_heads=16, num_kv_heads=2, head_dim_qk=256, head_dim_vo=256,
                    page_size=PAGE_SIZE, max_batch=1, max_q_per_req=1, kv_dtype=kv_fmt,
                    window_left=-1, causal=True, has_sinks=False,
                )
                pd_decl = paged_decode.plan(pd_caps)
                sess.prepare((pd_decl.request(name=f"s1_pd_{kv_fmt}_d{di}", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
                pd_decls[di][kv_fmt] = pd_decl
        for lsb in (2, 4):
            ii._get_pack_kernel(di, lsb, True)
            ii._get_prep_kernel(di, True)
            ii._get_select_common_kernels(di)
            ii._get_pass1_quad_kernel(di)
            ii._get_filter_vec4_kernel(di)
            ii._get_refine_kernel(di, lsb, cache_nc=True)
    return pd_decls


def prepare_qsa_pref_plans_for_length(devs_used, L_cur: int, rope_tables, rms_eps):
    """Plan b12x QSA prefill sized to L_cur so score_chunks & scratch match L_cur (no 256K penalty at 8K..64K!)."""
    qsa_pref_plans = {}
    n_pages = (L_cur + PAGE_SIZE - 1) // PAGE_SIZE
    for di in devs_used:
        dev = torch.device(f"cuda:{di}")
        rc, rs = rope_tables[di]
        with torch.cuda.device(dev), PreparationSession(device=dev, autotune=False) as sess:
            for key_tag, kv_fmt, fp8_tc in [
                ("qsa_bf16", "bfloat16", False),
                ("qsa_fp8", "float8_e4m3fn", False),
                ("qsa_fp8_tc", "float8_e4m3fn", True),
                ("qsa_nvfp4", "nvfp4_4o6kv", False),
            ]:
                # Use b12x's default score_workspace_bytes (128 MiB) — empirically faster (L2-resident) & -385 MiB peak VRAM vs 512 MiB!
                caps = qsa.Caps(
                    device=dev, max_batch=1, max_raw_state_slots=1, max_q_rows=CHUNK_SIZE,
                    max_seq_len=L_cur,
                    num_main_cache_pages=n_pages, num_compressed_cache_pages=n_pages,
                    main_page_size=PAGE_SIZE, compressed_page_size=COMP_PAGE_SIZE,
                    q_heads=16, kv_heads=2, head_dim=256,
                    index_heads=4, index_kv_heads=1, index_head_dim=128, index_rotary_dim=64,
                    compress_ratio=GROUP_SIZE, budget=2048, rms_norm_eps=rms_eps,
                    kv_format=kv_fmt, attention_splits=0,
                    selected_forward_fp8=fp8_tc,
                )
                decl = qsa.plan(caps)
                req = caps.cache_requirements
                is_fp4 = kv_fmt == "nvfp4_4o6kv"
                is_fp8 = kv_fmt == "float8_e4m3fn"

                def _make_prep(caps=caps, req=req, is_fp4=is_fp4, is_fp8=is_fp8, dev=dev, rc=rc, rs=rs, L_cur=L_cur):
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
                        out = torch.empty((CHUNK_SIZE, 16, 256), dtype=torch.bfloat16, device=dev)
                        sel = torch.full((CHUNK_SIZE, caps.selection_width), -1, dtype=torch.int32, device=dev)
                        b = state.bind_for_preparation(
                            scratch=sc, main_k_cache=mk, main_v_cache=mv, k_descale=kd, v_descale=vd,
                            main_k_scales=mks, main_v_scales=mvs, main_block_table=mbt,
                            compressed_k_cache=ck, compressed_block_table=cbt,
                            raw_k_ring=rkr, raw_logical_positions=rlp, raw_rope_positions=rrp,
                            raw_interval_start_positions=ris, raw_state_slot_ids=rsids,
                            index_q_norm_weight=qw, index_k_norm_weight=kw,
                            rope_cos=rc[:L_cur].contiguous(), rope_sin=rs[:L_cur].contiguous(),
                            output=out, selected_positions=sel,
                        )
                        dyn = dict(
                            query=torch.zeros((CHUNK_SIZE, 16, 256), dtype=torch.bfloat16, device=dev),
                            index_query=torch.zeros((CHUNK_SIZE, 4, 128), dtype=torch.bfloat16, device=dev),
                            raw_index_key=torch.zeros((CHUNK_SIZE, 128), dtype=torch.bfloat16, device=dev),
                            request_ids=torch.full((CHUNK_SIZE,), -1, dtype=torch.int64, device=dev),
                            query_positions=torch.full((CHUNK_SIZE,), -1, dtype=torch.int64, device=dev),
                            rope_positions=torch.full((CHUNK_SIZE, 1), -1, dtype=torch.int64, device=dev),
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

                sess.prepare((decl.request(name=f"s1_{key_tag}_L{L_cur}_d{di}", prepare_call=_make_prep()),))
                qsa_pref_plans[(di, key_tag)] = (caps, decl)
    return qsa_pref_plans


@torch.no_grad()
def measure_pack_write_ms_isolated(cache, full_layers, L: int, pd_decls: dict) -> float:
    """
    Isolated 100% production-kernel Pack+Write timing across all 10 QSA layers and L/CHUNK_SIZE chunks:
      - qsa_*:      b12x paged_decode.write_kv + b12x qsa.run(..., cache_only=True)
      - isoindex_*: b12x paged_decode.write_kv + CuTeDSL ii.pack_groups_cutedsl(..., from_raw=True)
    Runs after TTFT on the already-allocated layer pools so TTFT incurs ZERO double compression!
    """
    n_chunks = L // CHUNK_SIZE
    dev_inputs = {}
    for li in full_layers:
        lc: NativeQSAMethodLayer = cache.layers[li]
        di = lc.dev.index
        if di not in dev_inputs:
            dev = lc.dev
            dev_inputs[di] = (
                torch.randn((CHUNK_SIZE, 2, 256), device=dev, dtype=torch.bfloat16),
                torch.randn((CHUNK_SIZE, 2, 256), device=dev, dtype=torch.bfloat16),
                torch.randn((CHUNK_SIZE, 128), device=dev, dtype=torch.bfloat16),
                torch.zeros((CHUNK_SIZE, 16, 256), device=dev, dtype=torch.bfloat16),
                torch.zeros((CHUNK_SIZE, 4, 128), device=dev, dtype=torch.bfloat16),
                torch.zeros((CHUNK_SIZE,), device=dev, dtype=torch.int64),
                torch.tensor([0, CHUNK_SIZE], device=dev, dtype=torch.int32),
                torch.ones((1,), device=dev, dtype=torch.bool),
            )

    # Pre-build per-chunk metadata tensors OUTSIDE timed CUDA event brackets (zero H2D/alloc noise!)
    n_g = CHUNK_SIZE // GROUP_SIZE
    chunk_meta = {di: [] for di in dev_inputs}
    for di in dev_inputs:
        dev = torch.device(f"cuda:{di}")
        for c_i in range(n_chunks):
            s0 = c_i * CHUNK_SIZE
            e0 = s0 + CHUNK_SIZE
            g0 = s0 // GROUP_SIZE
            slots = torch.arange(s0, e0, device=dev, dtype=torch.int64)
            chunk_meta[di].append((
                slots,
                slots.unsqueeze(-1).contiguous(),
                torch.tensor([e0], device=dev, dtype=torch.int32),
                torch.arange(g0, g0 + n_g, device=dev, dtype=torch.int32),
                torch.arange(g0, g0 + n_g, device=dev, dtype=torch.int64) * GROUP_SIZE,
            ))

    # Capture per-GPU CUDAGraph over all chunks x local layers (eliminates 100% of Python/custom-op dispatch bubbles!)
    by_dev: dict[int, list] = {}
    for li in full_layers:
        lc = cache.layers[li]
        by_dev.setdefault(lc.dev.index, []).append(lc)

    tot_ms = 0.0
    for di, layers_di in by_dev.items():
        dev = torch.device(f"cuda:{di}")
        k_c, v_c, rk_c, q_d, iq_d, req_c, qsl_c, pref_c = dev_inputs[di]
        cm_di = chunk_meta[di]

        def _run_dev():
            for c_i in range(n_chunks):
                slots, rpos, sl_t, g_slots, g_pos = cm_di[c_i]
                for lc in layers_di:
                    pdd = pd_decls[di][lc.kv_fmt]
                    paged_decode.write_kv(
                        pdd, key=k_c, value=v_c, k_cache=lc.main_k, v_cache=lc.main_v, slot_mapping=slots,
                        k_scale=lc.k_descale, v_scale=lc.v_descale, k_scales=lc.main_ks, v_scales=lc.main_vs,
                    )
                    if not lc.is_iso:
                        qsa.run(
                            lc.b12x_prefill_binding, query=q_d, index_query=iq_d, raw_index_key=rk_c,
                            request_ids=req_c, query_positions=slots, rope_positions=rpos,
                            sequence_lengths=sl_t, query_start_loc=qsl_c,
                            num_accepted_tokens=lc.n_acc_1, is_prefilling=pref_c, cache_only=True,
                        )
                    else:
                        ii.pack_groups_cutedsl(
                            pool=lc.iso_pool, ws=lc.iso_ws_pref, gauge=lc.gauge,
                            k_in=rk_c.view(n_g, GROUP_SIZE, 128), slot_mapping=g_slots,
                            from_raw=True, group_pos=g_pos,
                            k_norm_w=lc.kw, rope_cos=lc.rope_cos, rope_sin=lc.rope_sin, rms_eps=lc.rms_eps,
                        )

        with torch.cuda.device(dev):
            flush_buf = torch.empty(256 * 1024 * 1024 // 4, device=dev, dtype=torch.int32)
            _run_dev()
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _run_dev()
            torch.cuda.synchronize(dev)
            for _ in range(2):
                flush_buf.add_(1)
                g.replay()
            torch.cuda.synchronize(dev)
            samples = []
            for _ in range(5):
                flush_buf.add_(1)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                g.replay()
                ev1.record()
                ev1.synchronize()
                samples.append(ev0.elapsed_time(ev1))
            samples.sort()
            tot_ms += samples[len(samples) // 2]
            del g, flush_buf
    del dev_inputs, chunk_meta
    return tot_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge-path", default=DEFAULT_GAUGE_PATH)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--presoak", type=float, default=30.0)
    ap.add_argument("--clock-mhz", type=int, default=2200)
    ap.add_argument("--passes", type=int, default=2, help="Alternating forward/reverse passes per length")
    ap.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--iso-max-bg", type=int, default=25 * 1024 * 1024, help="Max batch*groups prefill scratch cap for IsoIndex")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    if args.clock_mhz > 0:
        lock_gpu_clocks(args.clock_mhz)
    try:
        _run_stage1(args)
    finally:
        if args.clock_mhz > 0:
            reset_gpu_clocks()


def _run_stage1(args):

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
    max_L = max(args.lengths)

    rope_tables = {
        di: build_qsa_rope_tables(inv_freq, max_L + 128, torch.device(f"cuda:{di}"), attn_scaling)
        for di in devs_used
    }
    qw_map = {li: model.model.layers[li].self_attn.indexer.q_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}
    kw_map = {li: model.model.layers[li].self_attn.indexer.k_layernorm.weight.detach().float().to(layer_devs[li]).contiguous() for li in full_layers}

    pd_decls = prepare_pd_decls(devs_used)
    all_toks, provenance = load_disjoint_tokens_with_provenance(tok, max_L, START_OFFSET)
    in_dev = model.model.embed_tokens.weight.device

    def _build_cache(mode: str, L_cur: int, qsa_pref_plans: dict):
        kv_fmt, is_iso, lsb, _ = method_spec(mode)
        shared_ws = {}
        shared_b12x = {}
        if is_iso:
            max_G_cur = L_cur // GROUP_SIZE
            for di in devs_used:
                dev = torch.device(f"cuda:{di}")
                max_bg = min(CHUNK_SIZE * max_G_cur, max(max_G_cur, args.iso_max_bg))
                shared_ws[di] = ii.IsoIndexWorkspace(
                    CHUNK_SIZE, max_G_cur, lsb, dev,
                    max_batch_groups=max_bg, allocate_selected_positions=False,
                )
                shared_b12x[di] = (
                    None,
                    torch.empty((CHUNK_SIZE, ii.SELECTION_WIDTH), device=dev, dtype=torch.int32),
                    torch.empty((CHUNK_SIZE, 16, 256), device=dev, dtype=torch.bfloat16),
                )
        else:
            for di in devs_used:
                dev = torch.device(f"cuda:{di}")
                caps_p, decl_p = qsa_pref_plans[(di, mode)]
                spec = decl_p.scratch_specs()[0]
                sc = torch.empty(spec.shape, dtype=spec.dtype, device=dev)
                sel = torch.full((CHUNK_SIZE, caps_p.selection_width), -1, dtype=torch.int32, device=dev)
                out_p = torch.empty((CHUNK_SIZE, 16, 256), dtype=torch.bfloat16, device=dev)
                shared_b12x[di] = (sc, sel, out_p)

        cache = make_hybrid_cache(
            model, full_layers,
            lambda li: NativeQSAMethodLayer(
                li, mode, L_cur, layer_devs[li], pd_decls[layer_devs[li].index], None,
                gauges[li] if is_iso else None,
                shared_ws.get(layer_devs[li].index), None,
                qw_map[li], kw_map[li], rope_tables[layer_devs[li].index][0], rope_tables[layer_devs[li].index][1],
                rms_eps, record_pack_events=False,
                b12x_prefill_plan=(None if is_iso else qsa_pref_plans[(layer_devs[li].index, mode)]),
                shared_b12x_pref_scratch=(None if is_iso else shared_b12x[layer_devs[li].index][0]),
                shared_b12x_pref_sel=shared_b12x[layer_devs[li].index][1],
                shared_b12x_pref_out=shared_b12x[layer_devs[li].index][2],
            ),
        )
        return cache, shared_ws, shared_b12x

    # Pre-plan all lengths up front & warm up every method before pre-soak so zero compile time enters TTFT!
    qsa_plans_by_L = {L: prepare_qsa_pref_plans_for_length(devs_used, L, rope_tables, rms_eps) for L in args.lengths}
    print(f"Warming up all {len(args.methods)} methods (1-chunk 40L pass each) before pre-soak...", flush=True)
    L_warm = args.lengths[0]
    for mode in args.methods:
        wc, sws, sb = _build_cache(mode, L_warm, qsa_plans_by_L[L_warm])
        with torch.no_grad():
            _ = model.model(
                input_ids=all_toks[:CHUNK_SIZE].unsqueeze(0).to(in_dev),
                attention_mask=DENSE_ATTN_MASK, cache=wc,
                cache_position=torch.arange(0, CHUNK_SIZE, device=in_dev, dtype=torch.long), use_cache=True,
            )
        sync_all()
        del wc, sws, sb
        gc.collect()
        for di in devs_used:
            torch.cuda.empty_cache()

    if args.presoak > 0:
        presoak_gpus(args.presoak, devs_used)

    phys_devs = physical_gpu_indices()
    results = {
        "model": DEFAULT_MODEL,
        "physical_gpu_indices": phys_devs,
        "clock_lock_mhz": args.clock_mhz,
        "passes": args.passes,
        "telemetry_post_soak": [query_gpu_telemetry(i) for i in phys_devs],
        "corpus_provenance": provenance,
        "note": (
            "100% production-kernel apples-to-apples E2E prefill (zero shadow BF16 KV buffers, zero eager PyTorch "
            "prefill indexing/compression): qsa_* uses b12x paged_decode.write_kv + b12x qsa.run(max_q_rows=4096, "
            "attention_splits=0 -> SM120-optimal direct_kv_warps=4 for BF16/FP8, 2 for NVFP4; qsa_fp8_tc enables "
            "selected_forward_fp8=True) with b12x's optimal default score_workspace_bytes (128 MiB, L2-resident). "
            "isoindex_* uses b12x paged_decode.write_kv(nvfp4_4o6kv) + CuTeDSL IsoIndexPackKernel + "
            "select_positions_prefill_cutedsl (4-query Pass1Quad + 128-bit vec4 Filter + L1/L2-cached BalancedRefine + "
            "adaptive wave-aligned L2-resident q_blk <= 100 MiB) + direct sparse GQA (1 call/chunk). pack_write_ms is timed "
            "via L2-flushed per-GPU CUDAGraphs (note b12x cache_only=True also runs commit_raw_ring + block-table "
            "lookup, whereas IsoIndexPackKernel uses flat prefill slots when CHUNK_SIZE%4==0). TTFT runs alternating "
            "forward/reverse passes to eliminate thermal/power-order bias."
        ),
        "lengths": args.lengths,
        "methods": args.methods,
        "rows": {},
        "in_run_telemetry": {},
    }

    for L in args.lengths:
        results["rows"][str(L)] = {}
        toks = all_toks[:L]
        ttft_passes = {m: [] for m in args.methods}
        meta_saved = {}

        mon = TelemetryMonitor(physical_gpu_indices(), interval_s=0.5).start()
        for p_i in range(args.passes):
            order = list(args.methods) if (p_i % 2 == 0) else list(reversed(args.methods))
            for mode in order:
                kv_fmt, is_iso, lsb, _ = method_spec(mode)
                gc.collect()
                for di in devs_used:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(di)

                cache, sws, sb = _build_cache(mode, L, qsa_plans_by_L[L])
                sync_all()
                t0 = time.perf_counter()
                for s in range(0, L, CHUNK_SIZE):
                    e = s + CHUNK_SIZE
                    inp = toks[s:e].unsqueeze(0).to(in_dev)
                    cpos = torch.arange(s, e, device=in_dev, dtype=torch.long)
                    with torch.no_grad():
                        _ = model.model(
                            input_ids=inp, attention_mask=DENSE_ATTN_MASK,
                            cache=cache, cache_position=cpos, use_cache=True,
                        )
                sync_all()
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                ttft_passes[mode].append(round(ttft_ms, 2))

                if p_i == 0:
                    peak_gib = sum(torch.cuda.max_memory_allocated(di) for di in devs_used) / (1024 ** 3)
                    pack_ms = measure_pack_write_ms_isolated(cache, full_layers, L, pd_decls)
                    dec_ws_b = (
                        analytical_iso_dec_ws_bytes(L // GROUP_SIZE, lsb, attention_splits=16)
                        if is_iso
                        else exact_b12x_dec_ws_bytes(torch.device(f"cuda:{devs_used[0]}"), L, kv_fmt, rms_eps)
                    )
                    pool_mib = (sum(cache.layers[li].persistent_pool_bytes() for li in full_layers) + len(devs_used) * dec_ws_b) / (1024 ** 2)
                    lin_mib = measure_linear_state_bytes(cache, full_layers) / (1024 ** 2)
                    meta_saved[mode] = (pack_ms, pool_mib, lin_mib, peak_gib)

                del cache, sws, sb
                gc.collect()
                for di in devs_used:
                    torch.cuda.empty_cache()

        telem_L = mon.stop()
        results["in_run_telemetry"][str(L)] = telem_L

        print(f"\n--- L={L//1024:3d}K | In-run telemetry: {telem_L} ---", flush=True)
        for mode in args.methods:
            ps = ttft_passes[mode]
            mean_ttft = sum(ps) / len(ps)
            pack_ms, pool_mib, lin_mib, peak_gib = meta_saved[mode]
            row = {
                "ttft_ms": round(mean_ttft, 2),
                "ttft_passes_ms": ps,
                "pack_write_ms": round(pack_ms, 2),
                "persistent_kv_idx_mib": round(pool_mib, 2),
                "linear_state_mib": round(lin_mib, 2),
                "peak_alloc_gib": round(peak_gib, 3),
            }
            results["rows"][str(L)][mode] = row
            print(
                f"L={L//1024:3d}K | {mode:20s} | TTFT={mean_ttft:8.1f}ms {ps} | Pack+Wr={pack_ms:6.2f}ms | "
                f"Pool={pool_mib:7.1f}MiB | Peak={peak_gib:5.2f}GiB",
                flush=True,
            )

        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSTAGE 1 COMPLETE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
