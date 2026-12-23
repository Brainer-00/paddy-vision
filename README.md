# Paddy Vision

A reproducible comparative study of ResNet50 and DBLA-MobileNetV2 for rice leaf disease classification, focusing on predictive accuracy, computational efficiency and explainability.

**Status:** research foundations and pre-training audit complete; full GPU training, held-out evaluation, deployment and frontend are pending. No benchmark accuracy has been fabricated.

## Start training (Google Colab GPU, including VS Code)

1. Pull the latest repository and reopen [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb), or [open directly in Colab](https://colab.research.google.com/github/Brainer-00/paddy-vision/blob/main/notebooks/benchmark.ipynb).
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

    python -m paddy.acquire --cache data/downloads --root data/raw
    python -m paddy.portable --root data/raw --output data/portable-split.csv

Primary controlled shared RGB experiment:

    python -m paddy.train --model resnet50 --root data/raw --manifest data/portable-split.csv --config configs/benchmark.json --output runs/resnet50 --resume
    python -m paddy.train --model dbla --root data/raw --manifest data/portable-split.csv --config configs/benchmark.json --output runs/dbla --resume

Evaluate **both** on the same CPU/runtime and thread configuration after both are trained:

    python -m paddy.evaluate --root data/raw --manifest data/portable-split.csv --run runs/resnet50 --output runs/evaluation/eval-resnet50 --resume
    python -m paddy.evaluate --root data/raw --manifest data/portable-split.csv --run runs/dbla --output runs/evaluation/eval-dbla --resume
    python -m paddy.compare --a runs/evaluation/eval-resnet50 --b runs/evaluation/eval-dbla --output runs/evaluation/comparison
    python -m paddy.plots --a runs/evaluation/eval-resnet50 --b runs/evaluation/eval-dbla --output runs/evaluation/figures --train-a runs/resnet50 --train-b runs/dbla
    python -m paddy.error_analysis --root data/raw --run-dir runs --evaluation runs/evaluation --output runs/evaluation/gradcam
    python -m paddy.export --run-dir runs --evaluation runs/evaluation --manifest data/portable-split.csv --output runs/evaluation/paddy-vision-inference-and-evidence.zip

Optional preregistered secondary experiment: use configs/edge-ablation.json for both architectures in separate training/evaluation directories. Decide before examining test results; it doubles the training work and is not an exact reproduction of both papers.

Single image inference:

    python -m paddy.inference --run runs/dbla --image path/to/image.jpg --heatmap runs/heatmap.npy

## Validation and limitations

    python -m tests.smoke_pipeline

The synthetic integration test exercises training, interruption/resume, inference, evaluation, statistical comparisons, plots, Grad-CAM, and bundle export. Synthetic scores are never scientific evidence. [Architecture measurements](results/architecture.json) are measured structural properties; trained metrics will be produced by the full experiment. Review original dataset terms before publishing models or image-bearing evidence. Do not commit raw data, optimizer checkpoints, tokens or passwords.

## Milestones
- [x] Approved papers, research comparison, formulas
- [x] Dataset verification, original duplicate audit, frozen portable manifest
- [x] Both architectures, resumable training, evaluation and export pipeline
- [ ] Full GPU training and measured paired benchmark
- [ ] Hugging Face Hub and public Space API
- [ ] Interactive Three.js frontend
- [ ] Final report, video and presentation

## Deployment branch

This branch adds a Docker-ready Hugging Face Space backend and Three.js frontend without changing the frozen training implementation. Keep the in-progress Colab run on its recorded revision; do not switch it to this branch.

- [Deployment, API and local setup](docs/deployment.md)
- [Assignment checklist](docs/requirements-checklist.md)
- [Final report and presentation plan](docs/report-outline.md)

A verified final Colab export is required to enable predictions. No preliminary results or random test weights are served as research outcomes. The Space and live model links are pending final artifact audit and publication.
