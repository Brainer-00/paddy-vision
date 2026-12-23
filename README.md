# Paddy Vision

A reproducible comparative study of ResNet50 and DBLA-MobileNetV2 for rice leaf disease classification, focusing on predictive accuracy, computational efficiency and explainability.

**Status:** both models trained and evaluated on the frozen four-class dataset; final results and post-training audit are recorded in [results/benchmark-v2](results/benchmark-v2/README.md). The Three.js frontend and API are implemented and tested locally. Public Hugging Face publication and final live-demo deliverables remain pending.

## Present the project locally

After [building and staging the release](docs/deployment.md), open the
FastAPI server at http://127.0.0.1:7860/. Keep the server running while
presenting. Each route below can be opened directly or refreshed.

| Page | Demonstration |
|---|---|
| `/` | Rotate the rice illustration or pause motion. Switch themes in the header. |
| `/research/` | Compare the two IEEE articles, original numbers, gaps and sources. |
| `/methods/` | Jump to a model, inspect its equations, then open Architecture in 3D. |
| `/results/` | Switch comparison metrics and select cells in the confusion matrices. |
| `/lab/` | Check for “Models ready”, upload a leaf, analyze and inspect both predictions and attribution maps. |
| `/docs` | Call the FastAPI endpoints directly. |

The methods page compiles the equations from `docs/mathematics.md`.
The results page imports audited aggregate data from `results/benchmark-v2`.
Keep these files available when building the frontend. Live predictions always
come from the API. The public Space and Hub links are pending.

## Final held-out results

| Metric (826 identical test images) | ResNet50 | DBLA-MobileNetV2 |
|---|---:|---:|
| Accuracy | **96.37%** | 90.56% |
| Macro F1 | **96.05%** | 89.48% |
| Parameters | 49.28 M | **3.47 M** |
| Inference-only model | 197.76 MB | **14.52 MB** |
| Median CPU forward pass | 71.87 ms | **17.87 ms** |

ResNet50 is 5.81 percentage points more accurate on this split; DBLA uses
13.62× less serialized storage and approximately 4.02× lower median CPU forward
latency. These are project measurements, not the original papers' results or live API timing.
See [critical discussion](docs/final-results.md) for uncertainty, per-class metrics
and comparison with the papers.

## Repository map

| Folder | Responsibility |
|---|---|
| `paddy/` | Model architectures, class mapping, preprocessing, inference and Grad-CAM |
| `training/` | Offline data preparation, training, evaluation, comparisons and export |
| `configs/` | Frozen primary protocol, quarantined samples, optional ablation |
| `notebooks/` | Colab training and experiment export |
| `results/` | Data/architecture evidence and final benchmark (no raw images or weights) |
| `deployment/` | API, release audit/staging, Hugging Face Space tooling |
| `frontend/` | All Three.js UI code, assets, styles, build and JS tests |
| `tests/` | ML validation and training integration tests |
| `deployment_tests/` | API, real-model and browser integration tests |
| `docs/` | Research, formulas, evaluation, setup and submission documentation |

## Run the app locally

Follow [deployment setup](docs/deployment.md) to install the inference stack,
build the frontend and serve it. The default release descriptor does not contain
weights or a public Hub revision; use the staged audited release to enable real
predictions. It never falls back to synthetic results.

## Reproduce training (optional — no retraining needed for the final audited release)

1. For exact reproduction or resume of the audited run, use the immutable training commit [8e34a6e](https://github.com/Brainer-00/paddy-vision/tree/8e34a6ea756197d773797dd819b48ff260478742) using [the current notebook](notebooks/benchmark.ipynb), which checks out the immutable training revision in a separate directory. Do not resume an original run under a different Git revision. For a fresh experiment choose a new RUN_ID.
2. Connect the remote T4 (or equivalent) GPU, not your local kernel. The notebook preserves the existing TensorFlow 2.19–2.21 installation, including Colab's 2.21.0, and executes a GPU operation as preflight.
3. Run setup, Drive authorization and preflight first. Drive persistence is recommended; confirm the mount and keep at least ~4 GB free. Explicitly set USE_DRIVE=False only if accepting temporary runtime storage.
4. Run dataset acquisition and frozen manifest verification. The selected 5,555 source images yield 5,508 usable images: 3,856 train / 826 validation / 826 test.
5. Run both training jobs and the evaluation/export cells. At most 10 head and 15 fine-tune epochs per model; common validation cross-entropy early stopping. Model architecture budgets and held-out data are unchanged.
6. Keep the final private ZIP in Drive. If disconnected, rerun setup with the **same RUN_ID, code, and package versions** and explicit resume. Do not train concurrently into the same run directory.

The notebook saves checkpoints and optimizer state after each committed epoch, and skips completed models. A resumed run is not guaranteed bit-for-bit identical. No Hugging Face token is required until deployment.

## Research documentation
- [Paper comparison and citations](docs/papers.md)
- [Complete mathematical formulation](docs/mathematics.md)
- [Experimental protocol and assignment traceability](docs/protocol.md)
- [Pre-training audit and limitations](docs/audit.md)
- [Observed dataset and structure evidence](results/README.md)

## CLI / local development (optional)

Use Python 3.11 or 3.12. For a fresh local CPU environment, install requirements.txt (TF 2.19 default); do **not** reinstall TensorFlow in an already-working Colab GPU environment.

    python -m venv .venv
    # Activate the environment, then:
    pip install -r requirements.txt
    python -m unittest discover -s tests -v

Download the pinned Paddy Doctor dataset (~820 MB, verified archives), and restore exact original audit membership. The portable byte-hash manifest avoids JPEG decoder drift; the historical duplicate audit remains unchanged.

    python -m training.acquire --cache data/downloads --root data/raw
    python -m training.portable --root data/raw --output data/portable-split.csv

Primary controlled shared RGB experiment:

    python -m training.train --model resnet50 --root data/raw --manifest data/portable-split.csv --config configs/benchmark.json --output runs/resnet50 --resume
    python -m training.train --model dbla --root data/raw --manifest data/portable-split.csv --config configs/benchmark.json --output runs/dbla --resume

Evaluate **both** on the same CPU/runtime and thread configuration after both are trained:

    python -m training.evaluate --root data/raw --manifest data/portable-split.csv --run runs/resnet50 --output runs/evaluation/eval-resnet50 --resume
    python -m training.evaluate --root data/raw --manifest data/portable-split.csv --run runs/dbla --output runs/evaluation/eval-dbla --resume
    python -m training.compare --a runs/evaluation/eval-resnet50 --b runs/evaluation/eval-dbla --output runs/evaluation/comparison
    python -m training.plots --a runs/evaluation/eval-resnet50 --b runs/evaluation/eval-dbla --output runs/evaluation/figures --train-a runs/resnet50 --train-b runs/dbla
    python -m training.error_analysis --root data/raw --run-dir runs --evaluation runs/evaluation --output runs/evaluation/gradcam
    python -m training.export --run-dir runs --evaluation runs/evaluation --manifest data/portable-split.csv --output runs/evaluation/paddy-vision-inference-and-evidence.zip

Optional preregistered secondary experiment: use configs/edge-ablation.json for both architectures in separate training/evaluation directories. This was specified before the primary test and was not run. It is optional, doubles training work, and is not an exact reproduction of either paper. Do not tune the primary result on the test set.

Single image inference:

    python -m paddy.inference --run runs/dbla --image path/to/image.jpg --heatmap runs/heatmap.npy

The Colab notebook checks out the original audited revision. Its historical `paddy.*` training commands belong to that revision. The current branch uses `training.*` for offline work.

## Validation and limitations

    python -m tests.smoke_pipeline

The synthetic integration test exercises training, interruption/resume, inference, evaluation, statistical comparisons, plots, Grad-CAM, and bundle export. Synthetic scores are never scientific evidence. [Architecture measurements](results/architecture.json) are measured structural properties; trained metrics are recorded separately in results/benchmark-v2/. Review original dataset terms before publishing models or image-bearing evidence. Do not commit raw data, optimizer checkpoints, tokens or passwords.

## Milestones
- [x] Approved papers, research comparison, formulas
- [x] Dataset verification, original duplicate audit, frozen portable manifest
- [x] Both architectures, resumable training, evaluation and export pipeline
- [x] Full GPU training and measured paired benchmark
- [ ] Hugging Face Hub and public Space API
- [x] Interactive Three.js frontend implementation and local integration tests
- [ ] Final report, video and presentation

## Deployment and submission

- [Deployment instructions, API and setup](docs/deployment.md)
- [Assignment checklist](docs/requirements-checklist.md)
- [Report draft](docs/report.md) and [presentation/demo plan](docs/report-outline.md)
- [Source and asset credits](docs/credits.md)

Public model repositories and a live Space have not yet been created. Do not
publish raw images or access tokens; follow the release and licensing checks
before publishing. The private archive remains the authoritative evidence.
