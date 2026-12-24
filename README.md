# Paddy Vision

A comparative study of two IEEE Access rice-leaf classifiers: **ResNet50** and **DBLA-MobileNetV2**. Both models are fine-tuned on the same four-class dataset, with a Three.js laboratory for comparing predictions, class probabilities and Grad-CAM explanations.

![Paddy Vision home page](docs/assets/home.jpg)

## Results

The same 5,508 usable images are split into 3,856 training, 826 validation and 826 held-out test specimens (brown spot, healthy, leaf blast and tungro).

| Held-out metric | ResNet50 | DBLA-MobileNetV2 |
|---|---:|---:|
| Accuracy | **96.37%** | 90.56% |
| Macro F1 | **96.05%** | 89.48% |
| Parameters | 49.28 M | **3.47 M** |
| Inference-only model size | 197.76 MB | **14.52 MB** |
| Median CPU forward latency | 71.87 ms | **17.87 ms** |

ResNet50 is more accurate on this split; DBLA is smaller and approximately four times faster in the controlled CPU forward-pass benchmark. The [full results](results/benchmark-v2/README.md) and [discussion](docs/final-results.md) explain uncertainty, errors and differences from the papers. These are measured project results, not paper claims or live request timing.

## Explore the application

| Research & methods | Interactive 3D laboratory |
|---|---|
| [Paper comparison](docs/papers.md), [mathematical formulation](docs/mathematics.md), interactive results and architecture | Upload a leaf, compare both live models, inspect confidence and class attribution, rotate, zoom and toggle overlays |
| ![Benchmark page](docs/assets/benchmark.jpg) | ![Three.js architecture view](docs/assets/architecture.jpg) |

## Run locally

Python 3.12, Node.js 22+, and the verified inference export are needed for live predictions. Download the final archive from the project owner's Google Drive (PaddyVision → benchmark-v2-seed42 → evaluations → 20261223T205001Z), into your own Downloads folder. The archive is 201,154,458 bytes; its receipt is committed here for verification. No original laptop or training environment is needed. Create and activate a Python virtual environment, then from the repository root:

```sh
pip install -r deployment/requirements.txt httpx
cd frontend
npm ci
npm run build
cd ..
python -m deployment.release stage /path/to/paddy-vision-inference-and-evidence.zip release-local --receipt deployment/export.receipt.json
```

Set `PADDY_RELEASE` to the absolute path of `release-local/release.json` (PowerShell: `$env:PADDY_RELEASE=(Resolve-Path release-local/release.json).Path`), then run:

```sh
python -m uvicorn deployment.api:app --host 127.0.0.1 --port 7860
```

Open http://127.0.0.1:7860/ for the site or http://127.0.0.1:7860/docs for the API. Without the verified weights, the site shows archived benchmark data but disables prediction; it never fabricates results.

- [Eight test images](examples/images/) — four baseline and four challenge specimens, ready to upload in the live lab. [Expected predictions](docs/final-validation.md#demonstration-specimens).
- [Deployment and API guide](docs/deployment.md) — stage weights, test the API and prepare a Hugging Face Docker Space.
- [Training notebook](notebooks/benchmark.ipynb) and [reproduction guide](docs/reproduce.md) — no retraining needed for the audited release.

## Repository layout

| Folder | Contents |
|---|---|
| `paddy/` | Architectures, preprocessing, inference and Grad-CAM |
| `training/`, `configs/`, `notebooks/` | Offline experiments and frozen protocol |
| `frontend/` | All web pages, Three.js scenes, styles and JS tests |
| `deployment/` | API, release verification and Space packaging |
| `tests/`, `deployment_tests/` | ML, API and browser validation |
| `examples/`, `results/` | Demo photographs and measured evidence |
| `docs/` | Research, math, reports and setup |

## Research and submission

- Mahmud et al., *Exploring Deep Learning and Explainable AI for Precise Rice Leaf Disease Detection and Classification*, IEEE Access (2025), [paper](https://ieeexplore.ieee.org/document/11162500/).
- Taşcı, *DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on Edge Devices with Dual-Branch Lightweight Attention*, IEEE Access (2026), [paper](https://doi.org/10.1109/ACCESS.2026.3662799).

[Protocol](docs/protocol.md) · [Validation](docs/final-validation.md) · [Assignment checklist](docs/requirements-checklist.md) · [Report draft](docs/report.md) · [Sources and credits](docs/credits.md)

**Release status:** trained models and local app validated; public Hugging Face model repositories and Space, final PDF, presentation and demo recording are pending. This is a four-class research prototype, not a field-validated diagnostic tool. The eight demo photographs are included with project-owner-confirmed permission; the full dataset, private model archives and tokens are excluded from Git.
