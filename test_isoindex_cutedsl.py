"""
Comprehensive Unit, Parity, Edge-Case, and Real E2E `b12x` Stage-2 Handoff Tests
for `isoindex_cutedsl.py` (100% pure CuTeDSL).
"""
import math
import os
import sys

import torch

import isoindex_cutedsl as ii

DEV = torch.device("cuda:0")


def _make_hadamard_128():
    H = torch.tensor([[1.0]], device=DEV, dtype=torch.float32)
    while H.shape[0] < 128:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(128.0)


H128 = _make_hadamard_128()


def _ref_apply_gauge_h128(x: torch.Tensor, gauge: ii.IsoIndexGauge, is_query: bool) -> torch.Tensor:
    xf = x.float()
    if is_query:
        yr = xf[..., :64] * gauge.gq_rope
        yn = xf[..., 64:] @ gauge.GQ_nope
    else:
        yr = xf[..., :64] * gauge.gk_rope
        yn = (xf[..., 64:] - gauge.mu_k_nope) @ gauge.GK_nope
    y = torch.cat([yr, yn], dim=-1)
    return (y * gauge.rad128) @ H128


def _ref_rmsnorm_rope(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = xf * inv_rms * (1.0 + w.float())
    x1, x2 = xn[..., :32], xn[..., 32:64]
    r1 = x1 * cos - x2 * sin
    r2 = x2 * cos + x1 * sin
    return torch.cat([r1, r2, xn[..., 64:]], dim=-1)


@torch.no_grad()
def test_prep_and_pack_parity():
    print("[1/6] Testing IsoIndexPrepKernel (raw BF16 + Gemma RMSNorm + RoPE) & IsoIndexPackKernel (2+4b & 2+2b)...", flush=True)
    torch.manual_seed(123)
    B = 4
    n_groups = 137  # non-multiple of 32!
    max_seq = 2048

    # Synthetic realistic gauge
    Q_fit = torch.randn((512, 128), device=DEV)
    K_fit = torch.randn((512, 128), device=DEV) + 0.5
    gauge = ii.fit_centered_bures_gauge(Q_fit, K_fit)
    assert (gauge.GQ_nope - gauge.GQ_nope.T).abs().max().item() < 1e-6
    assert (gauge.GK_nope - gauge.GK_nope.T).abs().max().item() < 1e-6
    assert (gauge.GQ_nope @ gauge.GK_nope - torch.eye(64, device=DEV)).abs().max().item() < 1e-4

    # RoPE tables & Gemma RMSNorm weights
    pos_all = torch.arange(max_seq, device=DEV, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=DEV, dtype=torch.float32) / 64.0))
    freqs = pos_all[:, None] * inv_freq[None, :]
    rope_cos = freqs.cos().contiguous()
    rope_sin = freqs.sin().contiguous()
    q_norm_w = torch.randn((128,), device=DEV, dtype=torch.float32) * 0.2
    k_norm_w = torch.randn((128,), device=DEV, dtype=torch.float32) * 0.2

    # --- Test IsoIndexPrepKernel with apply_norm_rope=True ---
    iq_raw = torch.randn((B, 4, 128), device=DEV, dtype=torch.bfloat16)
    q_pos = torch.tensor([17, 513, 1024, 1999], device=DEV, dtype=torch.int64)
    ws = ii.IsoIndexWorkspace(B, 256, 4, DEV)
    pool = ii.IsoIndexPagedPool(8, 4, DEV)
    comp_bt = torch.arange(8, device=DEV, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
    seqlens = (q_pos + 1).to(torch.int32)

    ii.select_positions_cutedsl(
        pool=pool, ws=ws, gauge=gauge,
        index_query=iq_raw, comp_block_table=comp_bt,
        query_positions=q_pos, sequence_lengths=seqlens,
        apply_norm_rope=True, q_norm_w=q_norm_w, rope_cos=rope_cos, rope_sin=rope_sin,
    )
    torch.cuda.synchronize(DEV)

    # PyTorch reference
    cos_q = rope_cos[q_pos].unsqueeze(1)  # [B, 1, 32]
    sin_q = rope_sin[q_pos].unsqueeze(1)
    iq_nr = _ref_rmsnorm_rope(iq_raw, q_norm_w, cos_q, sin_q)
    q_tilde_ref = _ref_apply_gauge_h128(iq_nr, gauge, is_query=True)
    bias_ref = iq_nr[..., 64:] @ gauge.mu_k_nope
    qn_ref = q_tilde_ref.norm(dim=-1)
    gram_ref = torch.bmm(q_tilde_ref, q_tilde_ref.transpose(1, 2)).reshape(B, 16)

    err_qt = (ws.q_tilde - q_tilde_ref).abs().max().item()
    err_bi = (ws.q_meta[:, 4:8] - bias_ref).abs().max().item()
    err_qn = (ws.q_meta[:, 8:12] - qn_ref).abs().max().item()
    err_gr = (ws.q_meta[:, 12:28] - gram_ref).abs().max().item()
    assert err_qt < 2e-4, f"q_tilde err={err_qt}"
    assert err_bi < 2e-4, f"bias err={err_bi}"
    assert err_qn < 2e-4, f"q_norm err={err_qn}"
    assert err_gr < 1e-3, f"gram err={err_gr}"
    print(f"  PrepKernel (raw BF16+RMSNorm+RoPE) PASS: q_tilde={err_qt:.2e}, bias={err_bi:.2e}, norm={err_qn:.2e}, gram={err_gr:.2e}")

    # --- Test IsoIndexPackKernel (from_raw=True & False, lsb_bits=4 & 2) ---
    raw_k = torch.randn((n_groups, 4, 128), device=DEV, dtype=torch.bfloat16)
    g_pos = (torch.arange(n_groups, device=DEV, dtype=torch.int64) * 4)
    # Shuffled slots across 5 pages
    slot_map = torch.randperm(5 * 32, device=DEV, dtype=torch.int32)[:n_groups].contiguous()

    # Exact PyTorch reference compressed_k
    k_mean = raw_k.float().mean(dim=1)
    k_comp_ref = _ref_rmsnorm_rope(k_mean, k_norm_w, rope_cos[g_pos], rope_sin[g_pos])
    kt_ref = _ref_apply_gauge_h128(k_comp_ref, gauge, is_query=False)

    # Exact MMA-byte coordinate permutation
    perm_dims = []
    for half in range(2):
        for t_col in range(4):
            for tile in range(4):
                d0 = tile * 32 + half * 16 + t_col * 4
                perm_dims.extend([d0, d0 + 1, d0 + 2, d0 + 3])
    perm_t = torch.tensor(perm_dims, device=DEV, dtype=torch.long)

    for lsb_bits in (4, 2):
        for from_raw in (True, False):
            pool_t = ii.IsoIndexPagedPool(5, lsb_bits, DEV)
            ws_t = ii.IsoIndexWorkspace(1, 256, lsb_bits, DEV)
            k_arg = raw_k if from_raw else k_comp_ref.to(torch.bfloat16).contiguous()
            ii.pack_groups_cutedsl(
                pool=pool_t, ws=ws_t, gauge=gauge, k_in=k_arg, slot_mapping=slot_map,
                from_raw=from_raw, group_pos=g_pos, k_norm_w=k_norm_w,
                rope_cos=rope_cos, rope_sin=rope_sin,
            )
            torch.cuda.synchronize(DEV)

            # Reconstruct packed keys from pool_t at slot_map and verify vs kt_ref!
            pages = (slot_map // 32).long()
            offs = (slot_map % 32).long()
            s2_got = pool_t.scale_s2[pages, offs].float()
            s2_ref = kt_ref.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6).to(torch.float16).float()
            err_s2 = (s2_got - s2_ref).abs().max().item()
            assert err_s2 < 2e-2, f"lsb={lsb_bits} raw={from_raw} s2 err={err_s2}"

            # Unpack MSB + LSB and look up in ws_t.lut
            mb = pool_t.msb_u8[pages, offs]  # [n_groups, 32]
            c_unp = torch.stack([(mb >> 0) & 3, (mb >> 2) & 3, (mb >> 4) & 3, (mb >> 6) & 3], dim=-1).reshape(n_groups, 128).long()
            lb = pool_t.lsb_u8[pages, offs]
            if lsb_bits == 4:
                f_unp = torch.stack([lb & 0xF, (lb >> 4) & 0xF], dim=-1).reshape(n_groups, 128).long()
            else:
                f_unp = torch.stack([(lb >> 0) & 3, (lb >> 2) & 3, (lb >> 4) & 3, (lb >> 6) & 3], dim=-1).reshape(n_groups, 128).long()
            idx_lut = (c_unp << lsb_bits) | f_unp
            kt_rec_perm = ws_t.lut[idx_lut] * s2_got.unsqueeze(-1)
            kt_ref_perm = kt_ref[:, perm_t]
            rel_err = (kt_rec_perm - kt_ref_perm).norm() / kt_ref_perm.norm()
            # Theoretical 4-bit Gaussian RMSE ~ 0.10, 6-bit ~ 0.028
            max_allow = 0.04 if lsb_bits == 4 else 0.14
            assert rel_err.item() < max_allow, f"lsb={lsb_bits} raw={from_raw} rel_err={rel_err.item()}"
            print(f"  PackKernel (lsb={lsb_bits}b, from_raw={str(from_raw):5s}) PASS: s2_err={err_s2:.2e}, recon_rel_rmse={rel_err.item():.4f}")

    # --- Test IsoIndexCommitAndPackKernel (online raw-ring commit + closing-group pack, lsb=4 & 2) ---
    for lsb_bits in (4, 2):
        B_cp = 6
        ring_cap = 8
        pool_cp = ii.IsoIndexPagedPool(8, lsb_bits, DEV)
        pool_ref = ii.IsoIndexPagedPool(8, lsb_bits, DEV)
        ws_cp = ii.IsoIndexWorkspace(B_cp, 256, lsb_bits, DEV)
        pool_cp.msb_u8.zero_(); pool_cp.lsb_u8.zero_(); pool_cp.scale_s2.zero_()
        pool_ref.msb_u8.zero_(); pool_ref.lsb_u8.zero_(); pool_ref.scale_s2.zero_()

        rkr = torch.zeros((B_cp, ring_cap, 128), device=DEV, dtype=torch.bfloat16)
        rlp = torch.full((B_cp, ring_cap), -1, device=DEV, dtype=torch.int64)
        rrp = torch.zeros((B_cp, ring_cap, 1), device=DEV, dtype=torch.int64)
        # Non-identity request_ids & shuffled block table!
        req_ids_cp = torch.tensor([3, 0, 5, 1, 4, 2], device=DEV, dtype=torch.int64)
        slot_ids_cp = torch.arange(B_cp, device=DEV, dtype=torch.int64)
        # Mix of closing (pos % 4 == 3) and non-closing requests
        q_pos_cp = torch.tensor([11, 14, 15, 23, 25, 31], device=DEV, dtype=torch.int64)
        bt_cp = torch.tensor(
            [[0, 7], [1, 6], [2, 5], [3, 4], [4, 3], [5, 2]], device=DEV, dtype=torch.int32
        )
        rk_4 = torch.randn((B_cp, 4, 128), device=DEV, dtype=torch.bfloat16)
        # Pre-populate first 3 tokens of each closing group into raw_k_ring
        for b_i in range(B_cp):
            rid = int(req_ids_cp[b_i].item())
            pos = int(q_pos_cp[b_i].item())
            g_first = (pos // 4) * 4
            for r in range(pos - g_first):
                sl = (g_first + r) % ring_cap
                rkr[rid, sl].copy_(rk_4[b_i, r])
                rlp[rid, sl] = g_first + r
                rrp[rid, sl, 0] = g_first + r
        rk_cur = torch.stack([rk_4[b_i, int(q_pos_cp[b_i].item()) % 4] for b_i in range(B_cp)], dim=0).contiguous()

        ii.commit_and_pack_cutedsl(
            pool=pool_cp, ws=ws_cp, gauge=gauge,
            raw_index_key=rk_cur, request_ids=req_ids_cp, query_positions=q_pos_cp,
            raw_state_slot_ids=slot_ids_cp, raw_k_ring=rkr,
            raw_logical_positions=rlp, raw_rope_positions=rrp,
            comp_block_table=bt_cp, k_norm_w=k_norm_w,
            rope_cos=rope_cos, rope_sin=rope_sin,
        )
        torch.cuda.synchronize(DEV)

        # Verify ring commit for ALL rows AND bit-exact pack match vs PackKernel for closing rows!
        closing_k, closing_pos, closing_slots = [], [], []
        for b_i in range(B_cp):
            rid = int(req_ids_cp[b_i].item())
            pos = int(q_pos_cp[b_i].item())
            sl = pos % ring_cap
            assert torch.equal(rkr[rid, sl], rk_cur[b_i]), f"Ring commit mismatch b={b_i}"
            assert int(rlp[rid, sl].item()) == pos and int(rrp[rid, sl, 0].item()) == pos
            if (pos + 1) % 4 == 0:
                gid = pos // 4
                pg = int(bt_cp[rid, gid // 32].item())
                closing_k.append(rk_4[b_i])
                closing_pos.append(pos - 3)
                closing_slots.append(pg * 32 + (gid % 32))
        ii.pack_groups_cutedsl(
            pool=pool_ref, ws=ws_cp, gauge=gauge,
            k_in=torch.stack(closing_k, dim=0).contiguous(),
            slot_mapping=torch.tensor(closing_slots, device=DEV, dtype=torch.int32),
            from_raw=True,
            group_pos=torch.tensor(closing_pos, device=DEV, dtype=torch.int64),
            k_norm_w=k_norm_w, rope_cos=rope_cos, rope_sin=rope_sin,
        )
        torch.cuda.synchronize(DEV)
        assert torch.equal(pool_cp.msb_u8, pool_ref.msb_u8), f"CommitAndPack MSB mismatch (lsb={lsb_bits})"
        assert torch.equal(pool_cp.lsb_u8, pool_ref.lsb_u8), f"CommitAndPack LSB mismatch (lsb={lsb_bits})"
        assert torch.equal(pool_cp.scale_s2, pool_ref.scale_s2), f"CommitAndPack s2 mismatch (lsb={lsb_bits})"
    print("  CommitAndPackKernel (lsb=4b & 2b, non-identity req_ids, mixed close/non-close) PASS (bit-exact)!")


@torch.no_grad()
def test_short_unaligned_and_ragged():
    print("[2/6] Testing short sequences (G<=512), unaligned G=1005, and ragged B=8...", flush=True)
    torch.manual_seed(7)
    gauge = ii.fit_centered_bures_gauge(torch.randn((256, 128), device=DEV), torch.randn((256, 128), device=DEV))

    # A. Short sequences <= 2051 hitting G_b == 0 (L=1,2,3) and all 4 residues mod 4
    short_lens = [1, 2, 3, 4, 128, 129, 130, 131, 2048, 2049, 2050, 2051]
    B = len(short_lens)
    max_G = 1024
    pool = ii.IsoIndexPagedPool(32, 4, torch.device("cuda"))  # also verifies unindexed device("cuda")!
    ws = ii.IsoIndexWorkspace(B, max_G, 4, torch.device("cuda"))
    ws.selected_positions.fill_(-777)
    iq = torch.randn((B, 4, 128), device=DEV, dtype=torch.bfloat16)
    bt = torch.arange(32, device=DEV, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
    seqlens = torch.tensor(short_lens, device=DEV, dtype=torch.int32)
    q_pos = (seqlens - 1).to(torch.int64)

    sel = ii.select_positions_cutedsl(
        pool=pool, ws=ws, gauge=gauge, index_query=iq, comp_block_table=bt,
        query_positions=q_pos, sequence_lengths=seqlens, apply_norm_rope=False,
    )
    torch.cuda.synchronize(DEV)
    for b, L in enumerate(short_lens):
        row = sel[b].cpu()
        valid = row[row >= 0].sort().values
        expected = torch.arange(L, dtype=torch.int32)
        assert torch.equal(valid, expected), f"Short L={L}: got {valid[:10]}.. len={len(valid)}"
        assert (row == -777).sum().item() == 0, f"Short L={L}: uninitialized sentinel left!"
    print("  Short sequences (1..2051 including G_b=0 and all mod-4 residues) PASS!")

    # B. Ragged B=8 for BOTH lsb_bits=4 and lsb_bits=2, PLUS non-identity/duplicate request_ids & causal q_pos < seqlen-1!
    rag_lens = [513, 2047, 2051, 4021, 8195, 16386, 32769, 65536]
    B = len(rag_lens)
    max_G = max(rag_lens) // 4
    n_pages_per_req = (max_G + 31) // 32
    tot_pages = sum(((L // 4) + 31) // 32 for L in rag_lens)
    for lsb_bits in (4, 2):
        pool_r = ii.IsoIndexPagedPool(tot_pages, lsb_bits, DEV)
        ws_r = ii.IsoIndexWorkspace(B, max_G, lsb_bits, DEV)
        ws_r.selected_positions.fill_(-777)

        k_all = torch.randn((tot_pages * 32, 128), device=DEV, dtype=torch.bfloat16)
        # Also verify slot = -1 is safely ignored
        smap = torch.arange(tot_pages * 32, device=DEV, dtype=torch.int32)
        ii.pack_groups_cutedsl(pool=pool_r, ws=ws_r, gauge=gauge, k_in=k_all, slot_mapping=smap, from_raw=False)
        ii.pack_groups_cutedsl(
            pool=pool_r, ws=ws_r, gauge=gauge,
            k_in=torch.zeros((1, 128), device=DEV, dtype=torch.bfloat16),
            slot_mapping=torch.tensor([-1], device=DEV, dtype=torch.int32),
            from_raw=False,
        )

        perm = torch.randperm(tot_pages, device=DEV, dtype=torch.int32)
        bt_r = torch.full((B, n_pages_per_req), -1, device=DEV, dtype=torch.int32)
        cursor = 0
        for b, L in enumerate(rag_lens):
            np_b = ((L // 4) + 31) // 32
            bt_r[b, :np_b] = perm[cursor : cursor + np_b]
            cursor += np_b

        iq_r = torch.randn((B, 4, 128), device=DEV, dtype=torch.bfloat16)
        seqlens_r = torch.tensor(rag_lens, device=DEV, dtype=torch.int32)
        # Non-identity & duplicate request_ids + causal q_pos < seqlen - 1!
        req_ids_r = torch.tensor([7, 0, 7, 3, 5, 3, 2, 6], device=DEV, dtype=torch.int64)
        eff_lens_r = [
            rag_lens[7] - 10000,  # causal truncation below seqlen[7]
            rag_lens[0],
            rag_lens[7],          # duplicate req_id 7 at full length
            rag_lens[3] - 500,    # causal truncation below seqlen[3]
            rag_lens[5],
            rag_lens[3],          # duplicate req_id 3 at full length
            rag_lens[2],
            rag_lens[6] - 7,      # causal truncation with non-zero mod-4 residue
        ]
        q_pos_r = torch.tensor([e - 1 for e in eff_lens_r], device=DEV, dtype=torch.int64)

        sel_r = ii.select_positions_cutedsl(
            pool=pool_r, ws=ws_r, gauge=gauge, index_query=iq_r, comp_block_table=bt_r,
            request_ids=req_ids_r, query_positions=q_pos_r, sequence_lengths=seqlens_r,
            z_param=1.0, apply_norm_rope=False,
        )
        torch.cuda.synchronize(DEV)
        for b, eff_L in enumerate(eff_lens_r):
            row = sel_r[b].cpu()
            assert (row == -777).sum().item() == 0, f"lsb={lsb_bits} b={b}: sentinel left!"
            valid = row[row >= 0]
            assert valid.min().item() >= 0 and valid.max().item() < eff_L, f"lsb={lsb_bits} b={b} eff_L={eff_L}: OOB token!"
            assert valid.unique().numel() == valid.numel(), f"lsb={lsb_bits} b={b}: duplicate tokens!"
            G_b = eff_L // 4
            tail_n = eff_L - G_b * 4
            expected_n = eff_L if G_b <= 512 else (2048 + tail_n)
            assert valid.numel() == expected_n, f"lsb={lsb_bits} b={b} eff_L={eff_L}: got {valid.numel()} != {expected_n}"
            for ti in range(3):
                want = (G_b * 4 + ti) if ti < tail_n else -1
                assert row[2048 + ti].item() == want, f"lsb={lsb_bits} b={b} tail[{ti}]: {row[2048+ti].item()} != {want}"

        # Verify host validation fails closed
        try:
            ii.select_positions_cutedsl(
                pool=pool_r, ws=ws_r, gauge=gauge, index_query=iq_r, comp_block_table=bt_r,
                query_positions=q_pos_r, sequence_lengths=seqlens_r, apply_norm_rope=True,
            )
            raise AssertionError("Expected ValueError for missing q_norm_w")
        except ValueError:
            pass
    print(f"  Ragged B=8 (lsb=4 & lsb=2, non-identity/dup request_ids, causal q_pos<seqlen-1, host validation) PASS!")


@torch.no_grad()
def test_real_qwen4_e2e_b12x_stage2_handoff():
    print("[3/6] Testing REAL E2E IsoIndex Stage-1 -> b12x Stage-2 (BF16 & NVFP4) on Qwen4 Doc 1 256K...", flush=True)
    data_dir = "/tmp/qwen4_native_qsa_kv"
    if not os.path.exists(os.path.join(data_dir, "doc1_L19.pt")):
        print("  (Skipping real Qwen4 E2E check — /tmp/qwen4_native_qsa_kv not present)")
        return

    from b12x.attention import paged_decode, qsa
    from b12x.preparation import PreparationSession, PreparedCall

    doc0 = torch.load(os.path.join(data_dir, "doc0_L19.pt"), map_location="cpu", weights_only=True)
    doc1 = torch.load(os.path.join(data_dir, "doc1_L19.pt"), map_location="cpu", weights_only=True)
    CK0, CK1 = doc0["compressed_k"].to(DEV), doc1["compressed_k"].to(DEV)
    K1, V1 = doc1["K"].to(DEV), doc1["V"].to(DEV)  # [2, 262144, 256] BF16
    q0_idx = torch.cat([doc0["q_sb0_idx"].reshape(-1, 128), doc0["q64_idx"].reshape(-1, 128), doc0["q256_idx"].reshape(-1, 128)], dim=0).to(DEV)
    gauge = ii.fit_centered_bures_gauge(q0_idx, CK0)

    L = 262144
    n_pages = L // 128  # 2048 pages of 128 tokens (= 32 groups)
    perm = torch.randperm(n_pages, device=DEV, dtype=torch.int32)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n_pages, device=DEV, dtype=torch.int32)

    # Build BF16 main KV paged cache: [n_pages, 128, 2, 256]
    k_main_bf16 = K1.permute(1, 0, 2).reshape(n_pages, 128, 2, 256)[inv].contiguous()
    v_main_bf16 = V1.permute(1, 0, 2).reshape(n_pages, 128, 2, 256)[inv].contiguous()
    bt_1 = perm.unsqueeze(0).contiguous()

    # Also build NVFP4-4o6kv main KV paged cache via real b12x paged_decode.write_kv!
    with PreparationSession(device=DEV, autotune=False) as sess:
        pd_caps = paged_decode.Caps(
            device=DEV, num_q_heads=16, num_kv_heads=2, head_dim_qk=256, head_dim_vo=256,
            page_size=128, max_batch=1, max_q_per_req=1, kv_dtype="nvfp4_4o6kv",
            window_left=-1, causal=True, has_sinks=False,
        )
        pd_decl = paged_decode.plan(pd_caps)
        sess.prepare((pd_decl.request(name="nvfp4_w", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
        k_fp4 = torch.empty((n_pages, 128, 2, 128), device=DEV, dtype=torch.uint8)
        v_fp4 = torch.empty((n_pages, 128, 2, 128), device=DEV, dtype=torch.uint8)
        ks_fp4 = torch.empty((n_pages, 128, 2, 16), device=DEV, dtype=torch.uint8)
        vs_fp4 = torch.empty((n_pages, 128, 2, 16), device=DEV, dtype=torch.uint8)
        # Write tokens in logical order mapped through `perm`
        slots = (perm[:, None] * 128 + torch.arange(128, device=DEV, dtype=torch.int32)[None, :]).reshape(-1).to(torch.int64)
        paged_decode.write_kv(
            pd_decl,
            key=K1.permute(1, 0, 2).contiguous(),
            value=V1.permute(1, 0, 2).contiguous(),
            k_cache=k_fp4, v_cache=v_fp4, slot_mapping=slots,
            k_scales=ks_fp4, v_scales=vs_fp4,
        )

    q_pos_list = doc1["q256_pos"].tolist()
    q_main_all = doc1["q256_main"].to(DEV)
    q_idx_all = doc1["q256_idx"].to(DEV)
    out_qsa_all = doc1["q256_out_qsa"].to(DEV)

    req_ids = torch.zeros((1,), device=DEV, dtype=torch.int64)
    out_buf = torch.empty((1, 16, 256), device=DEV, dtype=torch.bfloat16)
    part_o = torch.empty((1, 16, 16, 256), device=DEV, dtype=torch.float32)
    part_l = torch.empty((1, 16, 16), device=DEV, dtype=torch.float32)

    for lsb_bits, z_val, tag in [(4, 1.0, "2+4b bal z=1.0"), (4, 1.5, "2+4b acc z=1.5"), (2, 1.0, "2+2b fast z=1.0")]:
        pool = ii.IsoIndexPagedPool(n_pages, lsb_bits, DEV)
        ws = ii.IsoIndexWorkspace(1, L // 4, lsb_bits, DEV)
        g_slots = (perm[:, None] * 32 + torch.arange(32, device=DEV, dtype=torch.int32)[None, :]).reshape(-1)
        ii.pack_groups_cutedsl(pool=pool, ws=ws, gauge=gauge, k_in=CK1, slot_mapping=g_slots, from_raw=False)

        rl2_bf16, rl2_fp4 = [], []
        for qi, pos in enumerate(q_pos_list):
            qp = torch.tensor([pos], device=DEV, dtype=torch.int64)
            sl = torch.tensor([pos + 1], device=DEV, dtype=torch.int32)
            # BF16 Stage-2
            o_b = ii.run_isoindex_qsa_e2e(
                pool=pool, ws=ws, gauge=gauge,
                query=q_main_all[qi : qi + 1].contiguous(),
                index_query=q_idx_all[qi : qi + 1].contiguous(),
                main_k_cache=k_main_bf16, main_v_cache=v_main_bf16,
                main_block_table=bt_1, comp_block_table=bt_1,
                request_ids=req_ids, query_positions=qp, sequence_lengths=sl,
                output=out_buf, partial_output=part_o, partial_lse=part_l,
                attention_splits=16, z_param=z_val, apply_norm_rope=False,
            )
            rv_b = ((o_b[0].float() - out_qsa_all[qi]).norm(dim=-1) / (out_qsa_all[qi].norm(dim=-1) + 1e-8)).mean().item()
            rl2_bf16.append(rv_b)

            # NVFP4 Stage-2
            o_f = ii.run_isoindex_qsa_e2e(
                pool=pool, ws=ws, gauge=gauge,
                query=q_main_all[qi : qi + 1].contiguous(),
                index_query=q_idx_all[qi : qi + 1].contiguous(),
                main_k_cache=k_fp4, main_v_cache=v_fp4,
                main_k_scales=ks_fp4, main_v_scales=vs_fp4,
                main_block_table=bt_1, comp_block_table=bt_1,
                request_ids=req_ids, query_positions=qp, sequence_lengths=sl,
                output=out_buf, partial_output=part_o, partial_lse=part_l,
                attention_splits=16, z_param=z_val, apply_norm_rope=False,
            )
            rv_f = ((o_f[0].float() - out_qsa_all[qi]).norm(dim=-1) / (out_qsa_all[qi].norm(dim=-1) + 1e-8)).mean().item()
            rl2_fp4.append(rv_f)

        mb, mf = sum(rl2_bf16) / len(rl2_bf16), sum(rl2_fp4) / len(rl2_fp4)
        print(f"  REAL E2E [{tag:15s}] (VRAM={pool.bytes_per_token:4.1f}B) | +b12x_BF16 RL2={mb:.5f} | +b12x_NVFP4 RL2={mf:.5f}")
        if lsb_bits == 4:
            assert mb < 0.015 and mf < 0.08, f"Unexpectedly high 2+4b E2E RL2: {mb}, {mf}"
        else:
            assert mb < 0.030 and mf < 0.09, f"Unexpectedly high 2+2b E2E RL2: {mb}, {mf}"


@torch.no_grad()
def test_e2e_cudagraph_replay():
    print("[4/6] Testing real E2E CUDAGraph capture & replay (IsoIndex Stage-1 + b12x NVFP4 Stage-2)...", flush=True)
    B, L = 8, 65536
    n_p = L // 128
    tot_p = B * n_p
    gauge = ii.fit_centered_bures_gauge(torch.randn((256, 128), device=DEV), torch.randn((256, 128), device=DEV))
    pool = ii.IsoIndexPagedPool(tot_p, 4, DEV)
    ws = ii.IsoIndexWorkspace(B, L // 4, 4, DEV)
    ii.pack_groups_cutedsl(
        pool=pool, ws=ws, gauge=gauge,
        k_in=torch.randn((tot_p * 32, 128), device=DEV, dtype=torch.bfloat16),
        slot_mapping=torch.arange(tot_p * 32, device=DEV, dtype=torch.int32),
        from_raw=False,
    )
    k_fp4 = torch.randint(0, 255, (tot_p, 128, 2, 128), device=DEV, dtype=torch.uint8)
    v_fp4 = torch.randint(0, 255, (tot_p, 128, 2, 128), device=DEV, dtype=torch.uint8)
    ks_fp4 = torch.full((tot_p, 128, 2, 16), 0x38, device=DEV, dtype=torch.uint8)
    vs_fp4 = torch.full((tot_p, 128, 2, 16), 0x38, device=DEV, dtype=torch.uint8)
    bt = torch.randperm(tot_p, device=DEV, dtype=torch.int32).view(B, n_p).contiguous()
    q = torch.randn((B, 16, 256), device=DEV, dtype=torch.bfloat16)
    iq = torch.randn((B, 4, 128), device=DEV, dtype=torch.bfloat16)
    req_ids = torch.arange(B, device=DEV, dtype=torch.int64)
    q_pos = torch.full((B,), L - 1, device=DEV, dtype=torch.int64)
    seqlens = torch.full((B,), L, device=DEV, dtype=torch.int32)
    out = torch.empty((B, 16, 256), device=DEV, dtype=torch.bfloat16)
    po = torch.empty((B, 4, 16, 256), device=DEV, dtype=torch.float32)
    pl = torch.empty((B, 4, 16), device=DEV, dtype=torch.float32)
    qw = torch.zeros((128,), device=DEV, dtype=torch.float32)
    rc = torch.ones((L, 32), device=DEV, dtype=torch.float32)
    rs = torch.zeros((L, 32), device=DEV, dtype=torch.float32)

    def _step():
        ii.run_isoindex_qsa_e2e(
            pool=pool, ws=ws, gauge=gauge, query=q, index_query=iq,
            main_k_cache=k_fp4, main_v_cache=v_fp4, main_k_scales=ks_fp4, main_v_scales=vs_fp4,
            main_block_table=bt, comp_block_table=bt, request_ids=req_ids,
            query_positions=q_pos, sequence_lengths=seqlens, output=out,
            partial_output=po, partial_lse=pl, attention_splits=4, z_param=1.0,
            apply_norm_rope=True, q_norm_w=qw, rope_cos=rc, rope_sin=rs,
        )

    _step()
    torch.cuda.synchronize(DEV)
    ref_out = out.clone()
    ref_sel = ws.selected_positions[:B].sort(dim=-1).values.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    out.zero_()
    ws.selected_positions.fill_(-999)
    g.replay()
    torch.cuda.synchronize(DEV)
    got_sel = ws.selected_positions[:B].sort(dim=-1).values
    assert torch.equal(got_sel, ref_sel), "CUDAGraph replay selected token set mismatch!"
    max_diff = (out.float() - ref_out.float()).abs().max().item()
    rel_l2 = ((out.float() - ref_out.float()).norm() / (ref_out.float().norm() + 1e-8)).item()
    assert rel_l2 < 5e-3 and max_diff <= 0.0625, f"CUDAGraph replay diff too large: rel_l2={rel_l2}, max={max_diff}"
    print(f"  E2E CUDAGraph capture & replay PASS (100% identical token set, rel_l2={rel_l2:.2e}, max_abs_diff={max_diff:.2e})!")


@torch.no_grad()
def test_prefill_select_parity():
    print("[5/6] Testing select_positions_prefill_cutedsl (Pass1Quad + vec4 Filter + cache_nc Refine + adaptive flat ws)...", flush=True)
    torch.manual_seed(2026)
    gauge = ii.fit_centered_bures_gauge(torch.randn((256, 128), device=DEV), torch.randn((256, 128), device=DEV))
    n_pages = 160
    bt = torch.randperm(n_pages, device=DEV, dtype=torch.int32)[: 4 * 34].view(4, 34).contiguous()
    seql = torch.tensor([2400, 4124, 2048, 3600], device=DEV, dtype=torch.int32)
    T_q = 19  # non-multiple of 4, exercises same_all==0, same_all==1, and G<=512 -> G>512 mid-quad
    rq = torch.tensor([0, 1, 2, 3, 3, 3, 3, 3, 1, 1, 1, 1, 0, 3, 1, 2, 1, 1, 0], device=DEV, dtype=torch.int64)
    qp = torch.tensor([2047, 2051, 2047, 2900, 2900, 3599, 2600, 3200, 3, 4123, 2055, 2059, 0, 2060, 2053, 2047, 3000, 4000, 2399], device=DEV, dtype=torch.int64)
    iq = torch.randn((T_q, 4, 128), device=DEV, dtype=torch.bfloat16)
    qw = torch.zeros((128,), device=DEV, dtype=torch.float32)
    rc = torch.ones((4200, 32), device=DEV, dtype=torch.float32)
    rs = torch.zeros((4200, 32), device=DEV, dtype=torch.float32)

    for lsb in (4, 2):
        pool = ii.IsoIndexPagedPool(n_pages, lsb, DEV)
        ws_ref = ii.IsoIndexWorkspace(T_q, 1031, lsb, DEV)
        ii.pack_groups_cutedsl(
            pool=pool, ws=ws_ref, gauge=gauge,
            k_in=torch.randn((n_pages * 32, 128), device=DEV, dtype=torch.bfloat16),
            slot_mapping=torch.arange(n_pages * 32, device=DEV, dtype=torch.int32),
            from_raw=False,
        )
        sel_ref = ii.select_positions_cutedsl(
            pool=pool, ws=ws_ref, gauge=gauge, index_query=iq, comp_block_table=bt,
            query_positions=qp, sequence_lengths=seql, request_ids=rq,
            z_param=1.0, apply_norm_rope=True, q_norm_w=qw, rope_cos=rc, rope_sin=rs,
        ).clone()

        for max_G_pref, cmg in [(1031, 1031), (1032, 1032)]:
            ws_pref = ii.IsoIndexWorkspace(
                T_q, max_G_pref, lsb, DEV,
                max_batch_groups=8 * max_G_pref, allocate_selected_positions=False,
            )
            sel_out = torch.full((T_q, ii.SELECTION_WIDTH), -777, device=DEV, dtype=torch.int32)
            ii.select_positions_prefill_cutedsl(
                pool=pool, ws=ws_pref, gauge=gauge, index_query=iq, comp_block_table=bt,
                query_positions=qp, sequence_lengths=seql, request_ids=rq,
                selected_positions_out=sel_out, z_param=1.0, apply_norm_rope=True,
                q_norm_w=qw, rope_cos=rc, rope_sin=rs, cur_max_groups=cmg,
            )
            assert torch.equal(sel_out[:, 2048:], sel_ref[:, 2048:]), f"Tail mismatch lsb={lsb} G={max_G_pref}"
            # Exact token set match (allowing only exact rank-512 uint32 clamped-score ties from atomic order)
            for bi in range(T_q):
                if torch.equal(sel_out[bi, :2048].sort().values, sel_ref[bi, :2048].sort().values):
                    continue
                n_c = min(int(ws_ref.counters[bi, 1].item()), ws_ref.max_groups)
                c_ids = ws_ref.cand_ids[bi, :n_c].cpu().tolist()
                c_sc = ws_ref.cand_scores[bi, :n_c]
                bits = torch.where(c_sc > 0.0, c_sc, torch.zeros_like(c_sc)).contiguous().view(torch.uint32).cpu().tolist()
                id2b = {gid: bits[i] for i, gid in enumerate(c_ids)}
                kth = sorted(bits, reverse=True)[511]
                go_set = set(sel_out[bi, :2048].cpu().view(512, 4)[:, 0].tolist())
                gr_set = set(sel_ref[bi, :2048].cpu().view(512, 4)[:, 0].tolist())
                for tok_v in (go_set ^ gr_set):
                    assert tok_v >= 0 and tok_v % 4 == 0 and id2b.get(tok_v // 4) == kth, (
                        f"Non-tie prefill mismatch lsb={lsb} G={max_G_pref} b={bi} tok={tok_v}"
                    )
    print("  Prefill Pass1Quad + vec4 Filter + cache_nc Refine + flat ws parity PASS (2+4b & 2+2b)!")


@torch.no_grad()
def test_dsa_prep_and_signed_gram_regressions():
    """Regression tests for isoindex_dsa_cutedsl.py:
    1) DSAPrepKernel SMEM WAR-race elimination (dedicated sh_amax) determinism + FP32 parity.
    2) DSAPrepFinalizeKernel H<=16 unsigned Gram matrix (no double-sign cancellation with sh_phi_f32).
    """
    print("[6/6] Testing IsoIndex DSA regressions (DSAPrepKernel SMEM determinism + H<=16 signed Gram Stein variance)...", flush=True)
    import isoindex_dsa_cutedsl as dsa
    from cutlass import BFloat16, Float32, Int32, Uint8

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    # 6a. DSAPrepKernel determinism & FP32 parity across H in (4, 16, 32, 64)
    for H_I in (4, 16, 32, 64):
        B_t = 4096 // H_I
        g = torch.Generator(device=DEV).manual_seed(1000 + H_I)
        Q = torch.randn((B_t, H_I, 128), generator=g, device=DEV, dtype=torch.bfloat16)
        W = torch.randn((B_t, H_I), generator=g, device=DEV, dtype=torch.float32)
        U, _ = torch.linalg.qr(torch.randn((64, 64), generator=g, device=DEV))
        ev = torch.linspace(0.5, 2.0, 64, device=DEV)
        G_sym = (0.5 * (U @ torch.diag(ev) @ U.T + (U @ torch.diag(ev) @ U.T).T)).contiguous()
        G_inv = (0.5 * (U @ torch.diag(1.0 / ev) @ U.T + (U @ torch.diag(1.0 / ev) @ U.T).T)).contiguous()
        gauge = ii.IsoIndexGauge(
            mu_k_nope=torch.randn((64,), generator=g, device=DEV),
            gq_rope=torch.rand((64,), generator=g, device=DEV) + 0.5,
            gk_rope=torch.ones((64,), device=DEV),
            GQ_nope=G_sym, GK_nope=G_inv,
            rad128=ii.make_rademacher_128(DEV, seed=42),
        )
        ws = dsa.IsoIndexDSAWorkspace(B_t, 512, H_I, 1, 512, 2, DEV)
        k_prep, *_ = dsa._get_dsa_kernels(DEV.index or 0, H_I, 1, 512, 2, True)
        ptrs = (
            ii._ptr(Q, BFloat16), ii._ptr(W, Float32),
            ii._ptr(gauge.mu_k_nope, Float32), ii._ptr(gauge.gq_rope, Float32),
            ii._ptr(gauge.GQ_nope, Float32), ii._ptr(gauge.rad128, Float32),
            ii._ptr(ws.q_folded, Float32), ii._ptr(ws.q_fp8, Uint8), ii._ptr(ws.q_meta, Float32),
            ii._ptr(ws.hist_L, Int32), ii._ptr(ws.hist_U, Int32), ii._ptr(ws.counters, Int32),
        )
        st = dsa.current_cuda_stream()
        k_prep(ptrs, Int32(B_t), st)
        torch.cuda.synchronize(DEV)
        meta0 = ws.q_meta[:, :4 * H_I].clone()
        qf0 = ws.q_folded.clone()
        fp8_0 = ws.q_fp8.clone()
        for _ in range(5):
            ws.q_meta.fill_(float("nan"))
            ws.q_folded.fill_(float("nan"))
            ws.q_fp8.fill_(0xAA)
            k_prep(ptrs, Int32(B_t), st)
            torch.cuda.synchronize(DEV)
            assert torch.equal(ws.q_meta[:, :4 * H_I].contiguous().view(torch.uint32), meta0.contiguous().view(torch.uint32))
            assert torch.equal(ws.q_folded.view(torch.uint32), qf0.view(torch.uint32))
            assert torch.equal(ws.q_fp8, fp8_0)

        assert torch.isfinite(meta0).all() and torch.isfinite(qf0).all()
        qf_ref = W[:, :, None].abs() * _ref_apply_gauge_h128(Q, gauge, is_query=True)
        bias_ref = W.abs() * (Q.float()[..., 64:] @ gauge.mu_k_nope)
        qsc_ref = (qf_ref.abs().amax(dim=-1) / 64.0).clamp(min=1e-8)
        qnorm_ref = qf_ref.norm(dim=-1)
        sgn_ref = torch.sign(W)
        assert (qf0 - qf_ref).abs().max().item() < 1e-4
        assert (meta0[:, :H_I] - bias_ref).abs().max().item() < 1e-3
        assert (meta0[:, H_I:2 * H_I] - qsc_ref).abs().max().item() < 1e-5
        assert (meta0[:, 2 * H_I:3 * H_I] - qnorm_ref).abs().max().item() < 1e-3
        assert torch.equal(meta0[:, 3 * H_I:4 * H_I], sgn_ref)

    # 6b. Signed Gram H<=16 (plus H>=32 consistency): additive (q1=-q0) vs cancelling (q1=+q0) vs all-pos control
    for H_I in (4, 16, 32, 64):
        L, K_bud = 1024, 512
        n_pages = L // ii.PAGE_SIZE_GROUPS
        g = torch.Generator(device=DEV).manual_seed(2026 + H_I)
        gauge = ii.IsoIndexGauge(
            mu_k_nope=torch.zeros((64,), device=DEV),
            gq_rope=torch.ones((64,), device=DEV), gk_rope=torch.ones((64,), device=DEV),
            GQ_nope=torch.eye(64, device=DEV).contiguous(), GK_nope=torch.eye(64, device=DEV).contiguous(),
            rad128=ii.make_rademacher_128(DEV, seed=2026),
        )
        q0 = torch.randn((128,), generator=g, device=DEV)
        q0 = q0 / q0.norm() * 8.0
        K_raw = torch.randn((L, 128), generator=g, device=DEV)
        K_raw = K_raw - (K_raw @ q0)[:, None] * q0[None, :] / (q0 @ q0)
        K_bf16 = K_raw.to(torch.bfloat16).contiguous()

        pool = ii.IsoIndexPagedPool(n_pages, 2, DEV)
        ws_p = ii.IsoIndexWorkspace(1, L, 2, DEV)
        ii.pack_groups_cutedsl(
            pool=pool, ws=ws_p, gauge=gauge, k_in=K_bf16,
            slot_mapping=torch.arange(L, device=DEV, dtype=torch.int32), from_raw=False,
        )

        Q_3 = torch.zeros((3, H_I, 128), device=DEV, dtype=torch.bfloat16)
        W_3 = torch.zeros((3, H_I), device=DEV, dtype=torch.float32)
        Q_3[0, 0] = q0.to(torch.bfloat16); Q_3[0, 1] = (-q0).to(torch.bfloat16); W_3[0, 0] = 1.0; W_3[0, 1] = -1.0
        Q_3[1, 0] = q0.to(torch.bfloat16); Q_3[1, 1] = (+q0).to(torch.bfloat16); W_3[1, 0] = 1.0; W_3[1, 1] = -1.0
        Q_3[2, 0] = q0.to(torch.bfloat16); Q_3[2, 1] = (+q0).to(torch.bfloat16); W_3[2, 0] = 1.0; W_3[2, 1] = +1.0

        ws = dsa.IsoIndexDSAWorkspace(3, L, H_I, 1, K_bud, 2, DEV)
        bt = torch.arange(n_pages, device=DEV, dtype=torch.int32).unsqueeze(0).expand(3, -1).contiguous()
        dsa.select_positions_dsa_cutedsl(
            pool=pool, ws=ws, gauge=gauge, index_query=Q_3, head_weights=W_3,
            comp_block_table=bt,
            query_positions=torch.full((3,), L - 1, device=DEV, dtype=torch.int64),
            sequence_lengths=torch.full((3,), L, device=DEV, dtype=torch.int32),
            z_param=1.0, signed_weights=True,
        )
        torch.cuda.synchronize(DEV)
        lu = ws.lu_scratch[:3, :L].view(torch.float16).reshape(3, L, 2).float()
        msig = (0.5 * (lu[:, :, 1] - lu[:, :, 0])).mean(dim=-1).tolist()
        if H_I <= 16:
            g_off = 4 * H_I + 4
            g01 = ws.q_meta[:3, g_off:g_off + H_I * H_I].reshape(3, H_I, H_I)[:, 0, 1].tolist()
            assert g01[0] < -60.0 and g01[1] > 60.0 and g01[2] > 60.0, f"H={H_I} Gram sign error: {g01}"
        assert abs(msig[0] - msig[2]) / msig[2] < 0.05, f"H={H_I}: additive {msig[0]} != allpos {msig[2]}"
        assert msig[0] > 1.7 * msig[1], f"H={H_I}: additive {msig[0]} not >> cancelling {msig[1]}"

        # Exact Stein variance parity on random signed weights
        Q_r = torch.randn((2, H_I, 128), generator=g, device=DEV, dtype=torch.bfloat16)
        W_r = torch.randn((2, H_I), generator=g, device=DEV, dtype=torch.float32)
        ws_r = dsa.IsoIndexDSAWorkspace(2, L, H_I, 1, K_bud, 2, DEV)
        dsa.select_positions_dsa_cutedsl(
            pool=pool, ws=ws_r, gauge=gauge, index_query=Q_r, head_weights=W_r,
            comp_block_table=bt[:2],
            query_positions=torch.full((2,), L - 1, device=DEV, dtype=torch.int64),
            sequence_lengths=torch.full((2,), L, device=DEV, dtype=torch.int32),
            z_param=1.0, signed_weights=True,
        )
        torch.cuda.synchronize(DEV)
        lu_r = ws_r.lu_scratch[:2, :L].view(torch.float16).reshape(2, L, 2).float()
        sig_r = 0.5 * (lu_r[:, :, 1] - lu_r[:, :, 0])
        kt = (K_bf16.float() * gauge.rad128[None, :]) @ H128
        s2 = kt.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
        kn = kt / s2[:, None]
        cb = (kn >= -ii.COARSE_EDGE).long() + (kn >= 0.0).long() + (kn >= ii.COARSE_EDGE).long()
        c2 = torch.tensor([-2.5 / ii.ALPHA_2B, -0.75 / ii.ALPHA_2B, 0.75 / ii.ALPHA_2B, 2.5 / ii.ALPHA_2B], device=DEV)
        k2b = c2[cb] * s2[:, None]
        e2 = ii.DERIVED_E2_RATIO * s2
        qf, bh = ws_r.q_folded[:2], ws_r.q_meta[:2, :H_I]
        qn, sg = ws_r.q_meta[:2, 2 * H_I:3 * H_I], ws_r.q_meta[:2, 3 * H_I:4 * H_I]
        mu_hat = torch.einsum("bhd,gd->bhg", qf, k2b) + bh[:, :, None]
        sig_h = qn[:, :, None] * e2[None, None, :]
        t_h = (mu_hat / sig_h.clamp(min=1e-12)).clamp(-8.0, 8.0)
        Phi_h = torch.special.ndtr(t_h)
        phi_h = torch.exp(-0.5 * t_h * t_h) * inv_sqrt2pi
        m_h = mu_hat * Phi_h + sig_h * phi_h
        v_h = ((mu_hat**2 + sig_h**2) * Phi_h + mu_hat * sig_h * phi_h - m_h**2).clamp(min=0.0)
        beta_sq = (v_h - (sig_h * Phi_h)**2).clamp(min=0.0)
        V_st = torch.einsum("bhg,bhd->bgd", sg[:, :, None] * Phi_h, qf)
        gram_ref = (V_st[:, :, :32].pow(2).sum(dim=-1) * 4.0 if H_I >= 32 else V_st.pow(2).sum(dim=-1)) * (e2[None, :] ** 2)
        sig_ref = (gram_ref + beta_sq.sum(dim=1)).clamp(min=0.0).sqrt()
        rel_l2 = (sig_r - sig_ref).norm().item() / sig_ref.norm().item()
        assert rel_l2 < (0.04 if H_I >= 32 else 0.025), f"H={H_I} signed Stein rel_l2={rel_l2}"

        # Also verify signed_weights=False path for H<=16 against exact FP32 Stein variance
        if H_I <= 16:
            W_pos = W_r.abs() + 0.1
            dsa.select_positions_dsa_cutedsl(
                pool=pool, ws=ws_r, gauge=gauge, index_query=Q_r, head_weights=W_pos,
                comp_block_table=bt[:2],
                query_positions=torch.full((2,), L - 1, device=DEV, dtype=torch.int64),
                sequence_lengths=torch.full((2,), L, device=DEV, dtype=torch.int32),
                z_param=1.0, signed_weights=False,
            )
            torch.cuda.synchronize(DEV)
            lu_p = ws_r.lu_scratch[:2, :L].view(torch.float16).reshape(2, L, 2).float()
            qf_p, bh_p = ws_r.q_folded[:2], ws_r.q_meta[:2, :H_I]
            qn_p = ws_r.q_meta[:2, 2 * H_I:3 * H_I]
            mu_p = torch.einsum("bhd,gd->bhg", qf_p, k2b) + bh_p[:, :, None]
            sh_p = qn_p[:, :, None] * e2[None, None, :]
            t_p = (mu_p / sh_p.clamp(min=1e-12)).clamp(-8.0, 8.0)
            P_p = torch.special.ndtr(t_p)
            p_p = torch.exp(-0.5 * t_p * t_p) * inv_sqrt2pi
            m_p = mu_p * P_p + sh_p * p_p
            I_p_ref = m_p.sum(dim=1)
            v_p = ((mu_p**2 + sh_p**2) * P_p + mu_p * sh_p * p_p - m_p**2).clamp(min=0.0)
            b_p = (v_p - (sh_p * P_p)**2).clamp(min=0.0)
            V_p = torch.einsum("bhg,bhd->bgd", P_p, qf_p)
            sig_p_ref = (V_p.pow(2).sum(dim=-1) * (e2[None, :] ** 2) + b_p.sum(dim=1)).clamp(min=0.0).sqrt()
            L_p_ref = (I_p_ref - sig_p_ref).clamp(min=0.0)
            U_p_ref = (I_p_ref + sig_p_ref).clamp(min=0.0)
            rel_L = (lu_p[:, :, 0] - L_p_ref).norm().item() / L_p_ref.norm().clamp(min=1e-6).item()
            rel_U = (lu_p[:, :, 1] - U_p_ref).norm().item() / U_p_ref.norm().clamp(min=1e-6).item()
            assert rel_L < 0.025 and rel_U < 0.025, f"H={H_I} unsigned L/U rel_l2=({rel_L}, {rel_U})"
    print("  IsoIndex DSA DSAPrepKernel determinism & H<=16 signed Gram Stein parity PASS!")


@torch.no_grad()
def test_moments_nope_blending_and_safetensors():
    """Verify streaming moments exactness, offline NoPE-only blending (RoPE frozen), DSA q_weights,
    .safetensors round-trip, and bundled permissive calibration corpus."""
    import tempfile
    import isoindex_calibration as ic
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "isoindex_qwen4"))
    from qwen4_isoindex_common import (
        DEFAULT_CAL_MIX_PATH,
        DEFAULT_DOMAIN_WEIGHTS,
        load_calibration_mix,
        load_gauges,
        load_moments,
        save_gauges,
        save_moments,
    )

    print("[7/7] Testing streaming IsoIndexMoments, offline NoPE blending, DSA q_weights, & .safetensors...", flush=True)
    torch.manual_seed(777)
    Q1 = torch.randn((120, 4, 128), device=DEV) * 1.1 + 0.2
    K1 = torch.randn((300, 128), device=DEV) * 0.9 + 0.6
    Q2 = torch.randn((80, 4, 128), device=DEV) * 1.4 - 0.3
    K2 = torch.randn((200, 128), device=DEV) * 1.2 - 0.9

    # 1. Exact streaming parallel-axis equivalence vs raw concatenation
    g_cat = ii.fit_centered_bures_gauge(torch.cat([Q1, Q2], dim=0), torch.cat([K1, K2], dim=0))
    m1 = ic.compute_gauge_moments(Q1, K1)
    m2 = ic.compute_gauge_moments(Q2, K2)
    m_merged = ic.merge_gauge_moments([m1, m2], weights=None)
    g_stream = ic.fit_centered_bures_gauge_from_moments(m_merged, device=DEV, gauge_cls=ii.IsoIndexGauge)
    for fld in ("mu_k_nope", "gq_rope", "gk_rope", "GQ_nope", "GK_nope", "rad128"):
        diff = (getattr(g_cat, fld) - getattr(g_stream, fld)).abs().max().item()
        assert diff < 1e-5, f"Streaming merge mismatch on {fld}: {diff}"

    # 2. Offline NoPE-only blending freezes RoPE exactly while mixing NoPE parallel-axis covariance
    g_base = ic.fit_centered_bures_gauge_from_moments(m1, device=DEV, gauge_cls=ii.IsoIndexGauge)
    m_blend = ic.blend_nope_moments(m1, m2, w_nope=0.35, w_rope=0.0)
    g_blend = ic.fit_centered_bures_gauge_from_moments(m_blend, device=DEV, gauge_cls=ii.IsoIndexGauge)
    assert torch.equal(g_blend.gq_rope, g_base.gq_rope), "NoPE-only blend mutated gq_rope!"
    assert torch.equal(g_blend.gk_rope, g_base.gk_rope), "NoPE-only blend mutated gk_rope!"
    exp_mu = (0.65 * m1.mu_k_nope + 0.35 * m2.mu_k_nope).float()
    assert (g_blend.mu_k_nope - exp_mu).abs().max().item() < 1e-5
    assert (g_blend.GQ_nope @ g_blend.GK_nope - torch.eye(64, device=DEV)).abs().max().item() < 1e-4

    # 3. Multi-domain blending: pooled RoPE matches global pool; NoPE follows explicit weights
    m_dom = ic.blend_domain_moments({"prose": m1, "code": m2}, nope_weights={"prose": 0.7, "code": 0.3}, rope_weights=None)
    assert (m_dom.k_pair - m_merged.k_pair).abs().max().item() < 1e-12
    assert (m_dom.q_pair - m_merged.q_pair).abs().max().item() < 1e-12
    exp_mu_dom = 0.7 * m1.mu_k_nope + 0.3 * m2.mu_k_nope
    assert (m_dom.mu_k_nope - exp_mu_dom).abs().max().item() < 1e-12

    # 4. Weighted DSA query-head moments match manual |w_h|-weighted second moments
    W = torch.randn((120, 4), device=DEV)
    m_w = ic.compute_gauge_moments(Q1, K1, q_weights=W)
    qw = Q1.reshape(-1, 128).double() * W.reshape(-1, 1).double().abs()
    denom = (W.reshape(-1).double() ** 2).sum()
    exp_sq = (qw[:, 64:].T @ qw[:, 64:]) / denom
    assert (m_w.cov_q_nope - exp_sq).abs().max().item() < 1e-12

    # 5. .safetensors + .pt round-trip bit-exact parity for gauges and moments
    with tempfile.TemporaryDirectory() as td:
        for ext in (".safetensors", ".pt"):
            gp = os.path.join(td, f"gauges{ext}")
            mp = os.path.join(td, f"moments{ext}")
            save_gauges({3: g_blend, 19: g_cat}, gp, metadata={"test": "ok"})
            g_loaded = load_gauges(gp, DEV)
            assert set(g_loaded.keys()) == {3, 19}
            for li, ref_g in ((3, g_blend), (19, g_cat)):
                for fld in ("mu_k_nope", "gq_rope", "gk_rope", "GQ_nope", "GK_nope", "rad128"):
                    assert torch.equal(getattr(g_loaded[li], fld), getattr(ref_g, fld)), f"{ext} mismatch on L{li}.{fld}"
            save_moments({3: m_blend, 19: m_merged}, mp, metadata={"test": "ok"})
            m_loaded = load_moments(mp, device=DEV)
            assert set(m_loaded.keys()) == {3, 19}
            for li, ref_m in ((3, m_blend), (19, m_merged)):
                assert abs(m_loaded[li].n_k - ref_m.n_k) < 1e-6 and abs(m_loaded[li].n_q - ref_m.n_q) < 1e-6
                for fld in ("mu_k_nope", "cov_k_nope", "k_pair", "cov_q_nope", "q_pair"):
                    assert torch.equal(getattr(m_loaded[li], fld), getattr(ref_m, fld)), f"{ext} moments mismatch on L{li}.{fld}"

    # 6. Bundled permissive multi-domain calibration corpus check (if present)
    cal_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_CAL_MIX_PATH)
    if os.path.exists(cal_path):
        docs = load_calibration_mix(cal_path)
        assert len(docs) >= 32
        doms = {d["domain"] for d in docs}
        assert doms == set(DEFAULT_DOMAIN_WEIGHTS.keys()), f"Missing domains: {doms}"
        lics = {d["license"] for d in docs}
        assert lics <= {"Apache-2.0", "MIT"}, f"Non-permissive license in bundled mix: {lics}"

    print("  IsoIndexMoments, offline NoPE blending, DSA q_weights, .safetensors & bundled mix PASS!")


if __name__ == "__main__":
    test_prep_and_pack_parity()
    test_short_unaligned_and_ragged()
    test_real_qwen4_e2e_b12x_stage2_handoff()
    test_e2e_cudagraph_replay()
    test_prefill_select_parity()
    test_dsa_prep_and_signed_gram_regressions()
    test_moments_nope_blending_and_safetensors()
    print("\nALL ISOINDEX CUTEDSL TESTS PASSED!")
