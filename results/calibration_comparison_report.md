# IsoIndex Calibration Dataset Comparison (Qwen4-35B-A3B, Native QSA)

## 1. Experimental Setup & Provenance

All calibration runs and evaluations were executed from `~/papers/isoindex` on a single NVIDIA RTX PRO 6000 Blackwell (SM120, 95.6 GiB VRAM) using real `Qwen/Qwen4-35B-A3B` weights with 100% Native QSA (zero QSA bypass). Raw benchmark output is stored in `results/qwen4_35b_a3b_calibration_comparison.json` (`elapsed_s = 498.4`).

### Gauges Compared
1. **`A1_hadamard_only`**: Zero-calibration baseline (identity NoPE/RoPE + Rademacher+FWHT `H128`).
2. **`legacy_mhr64k`**: Original paper gauge (`results/qwen4_35b_a3b_isoindex_gauges.pt`), fit on a single 65,536-token MultiHopRAG prose stream (`[0, 65536)`).
3. **`new_multidomain`**: Bundled 100% Apache-2.0 / MIT multi-domain corpus (`data/isoindex_calibration_mix.jsonl.gz`, 32 documents totaling 341,120 Qwen4 tokens, `419.0 KiB` gzipped). During `stage0_capture_native_qsa.py` calibration (`--cal-max-doc-tokens 16384`, floored to multiples of `GROUP_SIZE = 4`), **`339,068` tokens** were ingested (`prose`: `106,916`; `code`: `120,348`; `chat_tools`: `47,724`; `math`: `26,840`; `multilingual`: `37,240`, recorded in `.safetensors` metadata), using streaming per-domain `IsoIndexMoments` with offline NoPE mixture blending (`prose=0.35, code=0.30, chat_tools=0.15, math=0.10, multilingual=0.10`, `q_min_pos=2048`, `q_stride=16`) and globally pooled RoPE (`rope_mode=pool`, no online Chunk-0). Saved to `results/qwen4_35b_a3b_isoindex_gauges_multidomain.safetensors`.
4. **`new_code_nope_blend`**: Offline NoPE-only domain specialization (`prior_moments=multidomain`, `domain_weights={code: 1.0}`, `w_nope=0.5`, `w_rope=0.0` freezing RoPE from the multi-domain prior). Saved to `results/qwen4_35b_a3b_isoindex_gauges_code_nopeblend.safetensors`.

### Held-Out Evaluation Suites (576 Queries Total)
Every suite evaluates `6` sampled QSA layers `[3, 11, 19, 27, 35, 39]` × `16` queries/layer = **`96` queries/suite** (covering all 4 mod-4 residues):
- **`prose_eval_64k`**: Existing paper 64K MultiHopRAG + GovReport eval snapshots (`/tmp/isoindex_qwen4_kv`, 4 docs × 4q).
- **`prose_govreport_256k`**: Existing paper 256K cross-domain GovReport snapshots (`/tmp/isoindex_qwen4_kv_gov`, 2 docs × 8q).
- **`code_32k`**: 4 independent 32K repo-level docs (Python, TypeScript/JS, Rust, C/C++) from `ronantakizawa/github-top-code` **`test` split** (separate upstream split from `train`; asserted 0 overlap against the `"repos"` metadata field of the 8 multi-file repo calibration docs; note `code_sql_shell_00` and `code_git_diffs_00` do not carry a `"repos"` metadata key).
- **`chat_tools_32k`**, **`math_32k`**, and **`multilingual_32k`** each slice 2 disjoint 32K windows (8q each) from a single concatenated held-out token stream (slice 1 continues from the stream without a fresh BOS token):
  - **`chat_tools_32k`**: shuffled items from `NousResearch/hermes-function-calling-v1` **`func-calling-singleturn.json` + `json-mode-singleturn.json`** (disjoint files from the multi-turn calibration files).
  - **`math_32k`**: shuffled items from `AI-MO/NuminaMath-CoT` **`test` + `train-00004`** (disjoint shards from calibration `train-00000`).
  - **`multilingual_32k`**: 1:1 interleaved shuffled items from `OpenAssistant/oasst1` **`validation` split** (8 languages: `zh, es, fr, de, ru, ja, pt-BR, uk-UA`) and `CohereLabs/aya_dataset` **`test` split** (disjoint splits from `train`).

---

## 2. Offline 6-Suite Head-to-Head Evaluation (`results/qwen4_35b_a3b_calibration_comparison.json`)

### 2.1 IsoBal (`2+4b`, `z = 1.0`; strict unrounded winner bolded among displayed gauges per suite)

| Held-Out Suite (`n=96q`) | Gauge | `tr_nope` ↓ | `tr_total` ↓ | Pass-1 RMSE ↓ | Surv % ↓ | Eff. BW (B/tok) ↓ | `Rec@512` ↑ | `Cap@512` ↑ | `RL2` (BF16) ↓ | `RL2` (NVFP4) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose_eval_64k` | `A1_hadamard_only` | 7089.4 | 28324.2 | 0.7150 | 17.56 | 11.31 | 96.04% | 99.92% | 0.0051 | 0.0512 |
| `prose_eval_64k` | `legacy_mhr64k` | **2041.1** | **10632.5** | **0.4191** | **9.38** | **10.00** | 97.61% | 99.97% | 0.0039 | 0.0511 |
| `prose_eval_64k` | `new_multidomain` | 2145.5 | 10952.3 | 0.4293 | 9.65 | 10.04 | **97.66%** | **99.97%** | **0.0036** | **0.0510** |
| `prose_govreport_256k` | `A1_hadamard_only` | 7978.0 | 28295.1 | 0.6918 | 4.97 | 9.30 | 95.99% | 99.93% | 0.0087 | 0.0458 |
| `prose_govreport_256k` | `legacy_mhr64k` | **2674.8** | **11181.8** | **0.4349** | **2.78** | **8.94** | **97.40%** | **99.97%** | 0.0065 | 0.0450 |
| `prose_govreport_256k` | `new_multidomain` | 2694.1 | 11302.8 | 0.4408 | 2.85 | 8.96 | 97.35% | 99.97% | **0.0062** | **0.0447** |
| `code_32k` | `A1_hadamard_only` | 8434.6 | 27781.9 | 0.7545 | 21.07 | 11.87 | 97.09% | 99.95% | 0.0039 | 0.0462 |
| `code_32k` | `legacy_mhr64k` | 3561.6 | 12236.2 | 0.4678 | 14.22 | 10.78 | 98.12% | 99.98% | **0.0032** | 0.0461 |
| `code_32k` | `new_multidomain` | 3031.1 | 11061.1 | 0.4571 | **13.69** | **10.69** | 98.14% | **99.98%** | 0.0032 | **0.0461** |
| `code_32k` | `new_code_nope_blend` | **2931.1** | **10870.7** | **0.4554** | 13.70 | 10.69 | **98.15%** | 99.98% | 0.0034 | 0.0461 |
| `chat_tools_32k` | `A1_hadamard_only` | 7848.0 | 27450.3 | 0.7016 | 21.23 | 11.90 | 97.24% | 99.95% | 0.0035 | 0.0498 |
| `chat_tools_32k` | `legacy_mhr64k` | 3066.6 | 11461.3 | 0.4444 | 13.48 | 10.66 | 98.22% | **99.98%** | **0.0027** | **0.0497** |
| `chat_tools_32k` | `new_multidomain` | **2777.7** | **10761.7** | **0.4371** | **13.19** | **10.61** | **98.24%** | 99.98% | 0.0028 | 0.0497 |
| `math_32k` | `A1_hadamard_only` | 6479.6 | 27700.1 | 0.7283 | 26.48 | 12.74 | 96.67% | 99.93% | 0.0026 | 0.0522 |
| `math_32k` | `legacy_mhr64k` | 2418.7 | 11718.4 | 0.4469 | 16.02 | 11.06 | 97.90% | 99.97% | **0.0018** | **0.0521** |
| `math_32k` | `new_multidomain` | **2146.0** | **11040.9** | **0.4410** | **15.82** | **11.03** | **98.00%** | **99.97%** | 0.0020 | 0.0522 |
| `multilingual_32k` | `A1_hadamard_only` | 7541.3 | 28045.3 | 0.7437 | 27.59 | 12.91 | 96.26% | 99.92% | 0.0057 | 0.0480 |
| `multilingual_32k` | `legacy_mhr64k` | 2649.7 | 11005.6 | **0.4296** | 16.65 | 11.16 | 97.80% | **99.97%** | **0.0042** | **0.0477** |
| `multilingual_32k` | `new_multidomain` | **2573.4** | **10693.8** | 0.4321 | **16.63** | **11.16** | **97.81%** | 99.97% | 0.0045 | 0.0479 |

### 2.2 Macro Averages (`2+4b` and `2+2b`, `z = 1.0`)

| Aggregate | Codec | Gauge | `tr_nope` ↓ | `tr_total` ↓ | Pass-1 RMSE ↓ | Surv % ↓ | Eff. BW ↓ | `Rec@512` ↑ | `RL2` (BF16) ↓ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4 Non-Prose Suites** | `2+4b` | `A1_hadamard_only` | 7575.9 | 27744.4 | 0.7320 | 24.09 | 12.35 | 96.81% | 0.0039 |
| **4 Non-Prose Suites** | `2+4b` | `legacy_mhr64k` | 2924.2 | 11605.4 | 0.4472 | 15.09 | 10.91 | 98.01% | **0.0030** |
| **4 Non-Prose Suites** | `2+4b` | `new_multidomain` | **2632.1** (`-10.0%`) | **10889.4** (`-6.2%`) | **0.4418** | **14.83** | **10.87** | **98.05%** | 0.0031 |
| **4 Non-Prose Suites** | `2+2b` | `A1_hadamard_only` | 7575.9 | 27744.4 | 0.7320 | 24.09 | 10.43 | 90.85% | 0.0076 |
| **4 Non-Prose Suites** | `2+2b` | `legacy_mhr64k` | 2924.2 | 11605.4 | 0.4472 | 15.09 | 9.71 | 94.13% | **0.0056** |
| **4 Non-Prose Suites** | `2+2b` | `new_multidomain` | **2632.1** (`-10.0%`) | **10889.4** (`-6.2%`) | **0.4418** | **14.83** | **9.69** | **94.18%** | 0.0057 |
| **All 6 Suites** | `2+4b` | `A1_hadamard_only` | 7561.8 | 27932.8 | 0.7225 | 19.82 | 11.67 | 96.55% | 0.0049 |
| **All 6 Suites** | `2+4b` | `legacy_mhr64k` | 2735.4 | 11372.6 | 0.4405 | 12.09 | 10.43 | 97.84% | **0.0037** |
| **All 6 Suites** | `2+4b` | `new_multidomain` | **2561.3** (`-6.4%`) | **10968.8** (`-3.6%`) | **0.4396** | **11.97** | **10.42** | **97.87%** | 0.0037 |
| **All 6 Suites** | `2+2b` | `A1_hadamard_only` | 7561.8 | 27932.8 | 0.7225 | 19.82 | 10.09 | 90.20% | 0.0091 |
| **All 6 Suites** | `2+2b` | `legacy_mhr64k` | 2735.4 | 11372.6 | 0.4405 | 12.09 | 9.47 | **93.70%** | **0.0069** |
| **All 6 Suites** | `2+2b` | `new_multidomain` | **2561.3** (`-6.4%`) | **10968.8** (`-3.6%`) | **0.4396** | **11.97** | **9.46** | 93.70% | 0.0071 |

*(Unrounded ties in Table 2.2: all-6 `2+2b` `Rec@512` is `93.7035%` for `legacy_mhr64k` vs `93.7022%` for `new_multidomain`; all-6 `2+4b` `RL2_bf16` is `0.003708` vs `0.003712`.)*

---

## 3. Full 40-Layer End-to-End Live LM Accuracy (32K Prefill + 63-Tok Live Decode, Zero Shared Prefill)

Stage-2 main KV is kept in BF16 to isolate Stage-1 IsoIndex calibration error against exact `qsa_bf16` (all `new_multidomain` KL rows show relative change vs `legacy_mhr64k`; closer-to-oracle PPL bolded):

| Domain (`L=32K`) | Config | KL vs `qsa_bf16` (`×1e-3`) ↓ | PPL (Oracle Ref) | Top-1 Agreement ↑ |
| :--- | :--- | ---: | ---: | ---: |
| `heldout_code_32k` (`n=4` spans) | `qsa_bf16` (oracle) | `0.000` | `1.4772` | `100.00%` |
| `heldout_code_32k` (`n=4`) | `iso_bal_bf16` (`legacy_mhr64k`) | `4.601` | `1.4618` | `99.21%` |
| `heldout_code_32k` (`n=4`) | `iso_bal_bf16` (`new_multidomain`) | **`4.465`** (`-3.0%`, wins 3/4 spans) | **`1.4764`** | `99.21%` |
| `heldout_code_32k` (`n=4`) | `iso_fast_bf16` (`legacy_mhr64k`) | `6.352` | **`1.4820`** | `98.02%` |
| `heldout_code_32k` (`n=4`) | `iso_fast_bf16` (`new_multidomain`) | **`5.034`** (`-20.7%`, wins 4/4 spans) | `1.4832` | **`99.21%`** (`+1.19 pp`) |
| `govreport_prose_32k` (`n=4` spans) | `qsa_bf16` (oracle) | `0.000` | `5.9845` | `100.00%` |
| `govreport_prose_32k` (`n=4`) | `iso_bal_bf16` (`legacy_mhr64k`) | **`6.543`** | `6.0702` | **`98.81%`** |
| `govreport_prose_32k` (`n=4`) | `iso_bal_bf16` (`new_multidomain`) | `7.692` (`+17.6%`, wins 1/4 spans) | **`6.0152`** | `98.02%` (`-0.79 pp`) |
| `govreport_prose_32k` (`n=4`) | `iso_fast_bf16` (`legacy_mhr64k`) | `6.942` | **`6.0315`** | **`98.41%`** |
| `govreport_prose_32k` (`n=4`) | `iso_fast_bf16` (`new_multidomain`) | **`6.806`** (`-2.0%`, wins 2/4 spans) | `6.0757` | `96.83%` (`-1.58 pp`) |
| `heldout_multilingual_32k` (`n=2` spans) | `qsa_bf16` (oracle) | `0.000` | `4.3883` | `100.00%` |
| `heldout_multilingual_32k` (`n=2`) | `iso_bal_bf16` (`legacy_mhr64k`) | `17.124` | `4.6143` | **`94.44%`** |
| `heldout_multilingual_32k` (`n=2`) | `iso_bal_bf16` (`new_multidomain`) | **`16.312`** (`-4.7%`, wins 1/2 spans) | **`4.4721`** | `92.86%` (`-1.58 pp`) |
| `heldout_multilingual_32k` (`n=2`) | `iso_fast_bf16` (`legacy_mhr64k`) | `16.193` | `4.5201` | **`96.03%`** |
| `heldout_multilingual_32k` (`n=2`) | `iso_fast_bf16` (`new_multidomain`) | **`13.183`** (`-18.6%`, wins 2/2 spans) | **`4.3338`** | `92.06%` (`-3.97 pp`) |

---

## 4. Honest Summary & Conclusions

1. **Where `new_multidomain` wins cleanly (Stage-1 geometry, bandwidth, & live Code KL):** Relative to `legacy_mhr64k`, `new_multidomain` cuts NoPE trace distortion by **`-14.9%`** on held-out code (`-10.0%` across the 4 non-prose suites; `-6.4%` across all 6 suites), cuts total trace distortion by **`-6.2%`** on non-prose (`-3.6%` across all 6), lowers Pass-1 RMSE and survivor rate on Code, Chat/Tools, and Math (and on both 4-suite and 6-suite macro averages), improves `2+4b` `Rec@512` on 5 of 6 suites, and cuts live 40-layer `iso_fast` (`2+2b`) KL on held-out 32K repo-level code by **`-20.7%`** (`6.352 → 5.034e-3`, winning **4/4 spans**, Top-1 `98.02% → 99.21%`).
2. **Offline NoPE-only specialization verified:** `new_code_nope_blend` (`w_nope=0.5`, `w_rope=0.0`) further cuts `code_32k` NoPE trace distortion to `2931.1` (`-17.7%` vs legacy), `tr_total` to `10870.7` (`-11.2%`), and `RMSE_P1` to `0.4554` while keeping `tr_rope` bit-identical (`2544.432`) to `new_multidomain`. On `2+2b` code, however, balanced `new_multidomain` slightly outperforms it on `Rec@512` (`94.46%` vs `94.32%`) and `RL2_bf16` (`0.00595` vs `0.00626`), so the general-purpose `new_multidomain` gauge is already near-optimal.
3. **Honest regressions & tradeoffs (prose, offline `RL2_bf16`, and live Top-1):**
   - **Prose:** On `prose_eval_64k` and `prose_govreport_256k`, `legacy_mhr64k` keeps lower Pass-1 RMSE (by `0.0059–0.0102`) and lower survivor % (by `0.07–0.27 pp`), and edges `2+2b` `prose_eval_64k` (`Rec@512` `93.27% vs 93.08%`, `RL2_bf16` `0.0073 vs 0.0076`), while `new_multidomain` achieves lower `2+4b` `RL2_bf16` and `RL2_nvfp4` on both 64K and 256K prose. On live 40L `govreport_prose_32k` (`n=4` spans), `new_multidomain` regressed `iso_bal` KL by **`+17.6%`** (`6.543 → 7.692e-3`, losing 3/4 spans) and Top-1 on both configs (`-0.79 pp` on `iso_bal`, `-1.58 pp` on `iso_fast`), while edging `iso_fast` KL (`-2.0%`, 2/4 spans) and `iso_bal` PPL (`6.0152` vs `6.0702`, oracle `5.9845`).
   - **Offline Stage-2 `RL2_bf16` across non-prose suites:** Although `new_multidomain` wins Pass-1 distortion, RMSE, survivors, and `Rec@512` on the 4-suite non-prose macro average, its `2+4b` offline `RL2_bf16` was slightly higher than `legacy_mhr64k` on all 4 non-prose suites (`code_32k`: `0.00318 → 0.00321`; `chat_tools_32k`: `0.00275 → 0.00281`; `math_32k`: `0.00179 → 0.00198`; `multilingual_32k`: `0.00415 → 0.00450`), giving `legacy_mhr64k` a narrow edge on `RL2_bf16` across all 4 macro-average rows in Table 2.2 (e.g., `0.003708` vs `0.003712` on all-6 `2+4b`; `0.006925` vs `0.007051` on all-6 `2+2b`).
   - **Multilingual (`n=96q` offline / `n=2` live spans):** Offline `multilingual_32k` Pass-1 RMSE ticked up slightly (`0.4296 → 0.4321`) alongside `RL2_bf16` (`0.00415 → 0.00450`), and live `n=2` spans saw lower KL (`-4.7%` bal, `-18.6%` fast) paired with lower Top-1 (`-1.58 pp` bal, `-3.97 pp` fast).
4. **Takeaway:** Most of IsoIndex's `2.55×` distortion reduction (`27,933 → 10,969`) already comes from fitting *any* well-conditioned Bures–Wasserstein gauge over the model's trained indexer geometry. Between the two calibrated gauges, the differences in Stage-2 attention `RL2` and `Cap@512` are tiny (`≤ 0.00035` per-suite / `< 0.0002` macro-average `RL2`, `< 0.01 pp` score capture), while the bundled 100% Apache-2.0/MIT multi-domain mix delivers measurably tighter Stage-1 NoPE geometry on non-prose domains (`-10.0%` NoPE distortion, `-6.2%` total distortion), a consistent 4/4-span `-20.7%` live `2+2b` KL win on held-out code, and zero-network permissive `.safetensors` reproducibility inside the repository.
