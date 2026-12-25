# IsoIndex: Two-Pass 2-Bit Indexing for Sparse Attention

[Paper (PDF, Latest Release)](../../releases/download/v1.0.0/isoindex-v1.0.0.pdf) · [Paper (LaTeX)](paper/main.tex)

![IsoIndex Qwen4-35B-A3B online decode latency at B=1 across 8K–256K](paper/figures/batch_1_latency.png)

## Overview

Training-free two-pass 2-bit indexing and pure-CuTeDSL SM120 Blackwell kernels for native ReLU-indexed sparse attention (Qwen4 QSA and DeepSeek-V3.2 DSA).

## Installation & Reproducing the Benchmarks

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

For Blackwell SM120 `b12x` Stage-2 baselines, install `flashinfer` (or point `FLASHINFER_PATH=/path/to/flashinfer` at a local checkout containing `flashinfer/experimental/b12x`). Model weights (`Qwen/Qwen4-35B-A3B`) and evaluation corpora (`yixuantt/MultiHopRAG`, `ccdv/govreport-summarization`) download automatically via `huggingface_hub` unless `ISOINDEX_OFFLINE=1` is set.

```bash
# Quick SM120 kernel, offline NoPE-blending, and .safetensors verification
python test_isoindex_cutedsl.py

# Full paper benchmark reproduction (Stages 0..7 -> paper tables & figures)
# Set LOCK_CLOCK_MHZ=0 (or ISOINDEX_LOCK_CLOCKS=0) on machines without passwordless sudo nvidia-smi
bash benchmarks/isoindex_qwen4/run_all.sh

# Reproduce with the bundled permissive multi-domain calibration corpus instead of legacy MultiHopRAG
CAL_MODE=permissive_mix bash benchmarks/isoindex_qwen4/run_all.sh
```

## Calibration & Data Reproduction

The repository bundles a self-contained, 100% Apache-2.0 / MIT multi-domain calibration corpus ([`data/isoindex_calibration_mix.jsonl.gz`](data/isoindex_calibration_mix.jsonl.gz), 32 independent 8K–16K documents, ~341K Qwen4 tokens, `419 KiB` gzipped; see [`data/CALIBRATION_LICENSES.md`](data/CALIBRATION_LICENSES.md) for full SPDX provenance) so offline IsoIndex gauge fitting runs with zero network access:

```bash
# Fit 10-layer Qwen4-35B-A3B gauges with multi-domain offline NoPE blending -> .safetensors
python benchmarks/isoindex_qwen4/stage0_capture_native_qsa.py \
  --cal-only \
  --cal-mix auto \
  --gauge-path results/qwen4_35b_a3b_isoindex_gauges_multidomain.safetensors \
  --save-moments results/qwen4_35b_a3b_isoindex_moments_multidomain.safetensors

# Optional: offline NoPE-only domain specialization against saved prior moments (RoPE frozen)
python benchmarks/isoindex_qwen4/stage0_capture_native_qsa.py \
  --cal-only \
  --cal-mix auto \
  --domain-weights code=1.0 \
  --prior-moments results/qwen4_35b_a3b_isoindex_moments_multidomain.safetensors \
  --nope-blend-weight 0.5 \
  --gauge-path results/qwen4_35b_a3b_isoindex_gauges_code.safetensors

# Regenerate/scale the permissive calibration mix or download paper eval corpora (MultiHopRAG + GovReport)
python scripts/build_calibration_corpus.py --download-paper-eval
```

## Building the Paper

```bash
cd paper
make pdf
```

To build a deterministic release PDF and `SHA256SUMS.txt` under `release/`:

```bash
cd paper
make release-assets VERSION=v0.1.0-preprint
```

Compiled PDFs are not tracked in Git; CI builds and uploads `paper/main.pdf` as a workflow artifact on pushes/PRs, and publishes deterministic release PDFs with SHA-256 checksums and SLSA build provenance on version tags (`v*`).

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`isoindex_cutedsl.py`](isoindex_cutedsl.py) | Pure-CuTeDSL SM120 QSA indexer kernels (write-time balancing/packing, 6-kernel decode, tiled prefill) |
| [`isoindex_dsa_cutedsl.py`](isoindex_dsa_cutedsl.py) | Pure-CuTeDSL SM120 64-head signed-weight DSA indexer kernels |
| [`isoindex_calibration.py`](isoindex_calibration.py) | Pure-PyTorch streaming moments and offline NoPE-blended gauge calibration (zero CuTeDSL dependency) |
| [`test_isoindex_cutedsl.py`](test_isoindex_cutedsl.py) | Kernel correctness, FP8 codebook, histogram, CUDA-graph, and calibration verification suite |
| [`benchmarks/`](benchmarks/) | End-to-end evaluation scripts (`run_all.sh`, Stages 0–7: capture, TTFT, 40L live accuracy, decode, NIAH/RULER, forensics, ablations, DSA) |
| [`data/`](data/) | Bundled 100% Apache-2.0 / MIT multi-domain calibration corpus (`isoindex_calibration_mix.jsonl.gz`) and SPDX data card |
| [`results/`](results/) | Raw JSON benchmark outputs (`2200 MHz` locked) and fitted Qwen4 balancing transforms (`.pt` and `.safetensors`) |
| [`scripts/`](scripts/) | Calibration corpus builder/downloader (`build_calibration_corpus.py`) and deterministic LaTeX table/figure generators |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, and generated `figures/` and `tables/` |
| [`.github/workflows/`](.github/workflows/) | LaTeX CI verification (`ci-latex.yml`) and deterministic draft release PDF pipeline (`build-release-pdf.yml`) |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |
| [`LICENSE`](LICENSE) | Apache License 2.0 |

## Citation and License

```bibtex
@misc{fiumano2026isoindex,
  title        = {IsoIndex: Two-Pass 2-Bit Indexing for Sparse Attention},
  author       = {Fiumano, Antonio},
  year         = {2026},
  howpublished = {Preprint}
}
```

Released under the [Apache License 2.0](LICENSE).
