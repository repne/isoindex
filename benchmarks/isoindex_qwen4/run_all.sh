#!/usr/bin/env bash
# End-to-end reproduction script for the IsoIndex Qwen4-35B-A3B & DSA benchmark suite.
#
# Environment knobs:
#   PYTHON          Python interpreter (default: python3)
#   CUDA_DEVICE     Single GPU index for 96 GiB runs (default: 0)
#   LOCK_CLOCK_MHZ  GPU clock lock in MHz (default: 2200; set 0 or ISOINDEX_LOCK_CLOCKS=0 for unlocked)
#   PRESOAK_SEC     Thermal pre-soak duration in seconds (default: 30)
#   CAL_MODE        "paper_mhr64k" (exact paper Table 1/corpus provenance) or "permissive_mix" (bundled 32-doc mix)
#   GAUGE_PATH      Output/input gauge path (.pt or .safetensors)
#   KV_DIR          Stage-0 main eval snapshot directory (default: /tmp/isoindex_qwen4_kv)
#   GOV_DIR         Stage-0 pure GovReport 128K/256K snapshot dir (default: /tmp/isoindex_qwen4_kv_gov)
#   SKIP_CAPTURE    Set 1 to reuse existing KV_DIR & GOV_DIR snapshots
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
LOCK_CLOCK_MHZ="${LOCK_CLOCK_MHZ:-2200}"
PRESOAK_SEC="${PRESOAK_SEC:-30}"
CAL_MODE="${CAL_MODE:-paper_mhr64k}"
KV_DIR="${KV_DIR:-/tmp/isoindex_qwen4_kv}"
GOV_DIR="${GOV_DIR:-/tmp/isoindex_qwen4_kv_gov}"
SKIP_CAPTURE="${SKIP_CAPTURE:-0}"

if [[ "$CAL_MODE" == "permissive_mix" ]]; then
  GAUGE_PATH="${GAUGE_PATH:-results/qwen4_35b_a3b_isoindex_gauges_multidomain.safetensors}"
  CAL_FLAGS=(--cal-mix auto --save-moments results/qwen4_35b_a3b_isoindex_moments_multidomain.safetensors)
else
  GAUGE_PATH="${GAUGE_PATH:-results/qwen4_35b_a3b_isoindex_gauges.pt}"
  CAL_FLAGS=()
fi

echo "=== [0/9] Ensuring paper evaluation corpora (MultiHopRAG + GovReport) are cached ==="
"$PYTHON" scripts/build_calibration_corpus.py --paper-eval-only

if [[ "$SKIP_CAPTURE" != "1" ]]; then
  echo "=== [1/9] Stage 0a: Calibration ($CAL_MODE) + Eval Streams (8K..256K -> $KV_DIR) ==="
  "$PYTHON" benchmarks/isoindex_qwen4/stage0_capture_native_qsa.py \
    --out-dir "$KV_DIR" \
    --gauge-path "$GAUGE_PATH" \
    "${CAL_FLAGS[@]}"

  echo "=== [2/9] Stage 0b: Pure Cross-Domain GovReport Snapshots (128K, 256K -> $GOV_DIR) ==="
  "$PYTHON" benchmarks/isoindex_qwen4/stage0_capture_native_qsa.py \
    --skip-cal \
    --out-dir "$GOV_DIR" \
    --eval-start-offset 1600000 \
    --lengths 131072 262144
fi

echo "=== [3/9] Stage 1: Full 40L Prefill TTFT & Peak VRAM ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage1_ttft_isoindex.py \
  --gauge-path "$GAUGE_PATH" --clock-mhz "$LOCK_CLOCK_MHZ" --presoak "$PRESOAK_SEC"

echo "=== [4/9] Stage 2 + n>=5 Extension: Full 40L Live LM Accuracy ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage2_accuracy_isoindex.py --gauge-path "$GAUGE_PATH"
"$PYTHON" benchmarks/isoindex_qwen4/stage2_extend_n5.py --gauge-path "$GAUGE_PATH"

echo "=== [5/9] Stage 3: Locked-Clock Interleaved Paged Decode Latency & VRAM ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage3_latency_mem_isoindex.py \
  --data-dir "$KV_DIR" --gov-data-dir "$GOV_DIR" \
  --gauge-path "$GAUGE_PATH" --clock-mhz "$LOCK_CLOCK_MHZ" --presoak "$PRESOAK_SEC"

echo "=== [6/9] Stage 4: Full 40L Free-Running NIAH & RULER ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage4_niah_ruler_isoindex.py --gauge-path "$GAUGE_PATH"

echo "=== [7/9] Stage 5: Forensics, Selection Fidelity & Scorer-Only Timing ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage5_forensics_recall.py \
  --data-dir "$KV_DIR" --gov-dir "$GOV_DIR" \
  --gauge-path "$GAUGE_PATH" --clock-mhz "$LOCK_CLOCK_MHZ"

echo "=== [8/9] Stage 6 & 7: Ablations + Synthetic 64-Head DSA Validation ==="
"$PYTHON" benchmarks/isoindex_qwen4/stage6_ablations.py \
  --data-dir "$KV_DIR" --gov-dir "$GOV_DIR" --gauge-path "$GAUGE_PATH"
"$PYTHON" benchmarks/isoindex_qwen4/stage7_dsa_validation.py --clock-mhz "$LOCK_CLOCK_MHZ"

echo "=== [9/9] Regenerating Paper Tables & Figures ==="
"$PYTHON" scripts/populate_paper_metrics.py
"$PYTHON" scripts/plot_latest_results.py
echo "ALL STAGES COMPLETE."
