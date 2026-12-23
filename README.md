# IsoIndex: Two-Pass 2-Bit Indexing for Sparse Attention

[Paper (PDF, Latest Release)](../../releases/download/v1.0.0/isoindex-v1.0.0.pdf) · [Paper (LaTeX)](paper/main.tex)

![IsoIndex Qwen4-35B-A3B online decode latency at B=1 across 8K–256K](paper/figures/batch_1_latency.png)

## Overview

Training-free two-pass 2-bit indexing and pure-CuTeDSL SM120 Blackwell kernels for native ReLU-indexed sparse attention (Qwen4 QSA and DeepSeek-V3.2 DSA).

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
| [`test_isoindex_cutedsl.py`](test_isoindex_cutedsl.py) | Kernel correctness, FP8 codebook, histogram, and CUDA-graph verification suite |
| [`benchmarks/`](benchmarks/) | Evaluation scripts (prefill TTFT, 40L live LM accuracy, paged decode, NIAH/RULER, forensics, ablations, synthetic DSA) |
| [`results/`](results/) | Raw JSON benchmark outputs (`2200 MHz` locked) and fitted Qwen4 balancing transforms |
| [`scripts/`](scripts/) | Deterministic LaTeX table (`populate_paper_metrics.py`) and figure (`plot_latest_results.py`) generators |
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
