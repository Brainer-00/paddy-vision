# Paddy Vision

A comparative study of two IEEE Access rice-leaf classifiers: **ResNet50** and **DBLA-MobileNetV2**. Both models are fine-tuned on the same four-class dataset, with a Three.js laboratory for comparing predictions, class probabilities and Grad-CAM explanations.

<p>
  <a href="https://brainer-00-paddy-vision.hf.space/"><img src="frontend/public/paddy-mark.svg" alt="Paddy Vision logo" width="44"></a>
  &nbsp;<strong><a href="https://brainer-00-paddy-vision.hf.space/">Open Paddy Vision ↗</a></strong>
  &nbsp;·&nbsp; <a href="https://brainer-00-paddy-vision.hf.space/lab/">Live lab</a>
  &nbsp;·&nbsp; <a href="https://brainer-00-paddy-vision.hf.space/docs">API docs</a>
</p>

[![Paddy Vision home page — open the live site](docs/assets/home.jpg)](https://brainer-00-paddy-vision.hf.space/)

**Hugging Face:** [Space](https://huggingface.co/spaces/brainer-00/paddy-vision) · [ResNet50 model](https://huggingface.co/brainer-00/paddy-vision-resnet50) · [DBLA-MobileNetV2 model](https://huggingface.co/brainer-00/paddy-vision-dbla) · [Health status](https://brainer-00-paddy-vision.hf.space/api/v1/health)

The public Docker Space serves the website and real dual-model inference API on CPU Basic. It may take a moment to wake after inactivity.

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
| [Papers](https://brainer-00-paddy-vision.hf.space/research/), [models & math](https://brainer-00-paddy-vision.hf.space/methods/), and [results](https://brainer-00-paddy-vision.hf.space/results/) | [Open the live lab](https://brainer-00-paddy-vision.hf.space/lab/) to upload a leaf, compare both models, inspect confidence and Grad-CAM, rotate and zoom |
| ![Benchmark page](docs/assets/benchmark.jpg) | ![Three.js architecture view](docs/assets/architecture.jpg) |

## Run locally

Use Python 3.12 and Node.js 22+. The published inference weights are now available directly from Hugging Face, so there is no need for the private Drive archive or retraining. Create and activate a Python virtual environment, then from the repository root:

```sh
pip install -r deployment/requirements.txt httpx
cd frontend
npm ci
npm run build
cd ..
hf download brainer-00/paddy-vision release.json --repo-type space --revision 0ae8b14c74b7eb3bc6cb145486753cfc135c6257 --local-dir release-local
```

The pinned release descriptor specifies both model revisions and their SHA-256 checksums. Set `PADDY_RELEASE` to the absolute path of `release-local/release.json` (PowerShell: `$env:PADDY_RELEASE=(Resolve-Path release-local/release.json).Path`), then run:

```sh
python -m uvicorn deployment.api:app --host 127.0.0.1 --port 7860
```

Open http://127.0.0.1:7860/ for the site or http://127.0.0.1:7860/docs for the API. On first launch, both weights are downloaded and integrity-checked automatically. Without the verified weights, prediction remains disabled. For offline staging from the verified archive, see the deployment guide.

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

[Protocol](docs/protocol.md) · [Validation](docs/final-validation.md) · [Original assignment checklist](docs/requirements-checklist.md) · [Report draft](docs/report.md) · [Sources and credits](docs/credits.md)

**Release status (24 December 2026):** both models and the public Docker Space are live; all eight audited specimens, Grad-CAM, API error handling, and desktop/mobile interaction have passed deployment checks. The final 6–10 page PDF report, 10-minute presentation and 2–3 minute demo recording remain submission deliverables. This is a four-class research prototype, not a field-validated diagnostic tool. The eight demo photographs are included with project-owner-confirmed permission; the full dataset, private model archives and tokens are excluded from Git.
