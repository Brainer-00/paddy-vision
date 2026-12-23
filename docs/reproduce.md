# Reproduce the experiment

Run shell commands from the repository root.

## Reproduce training (optional — no retraining needed for the final audited release)

1. For exact reproduction or resume of the audited run, use the immutable training commit [8e34a6e](https://github.com/Brainer-00/paddy-vision/tree/8e34a6ea756197d773797dd819b48ff260478742) using [the current notebook](../notebooks/benchmark.ipynb), which checks out the immutable training revision in a separate directory. Do not resume an original run under a different Git revision. For a fresh experiment choose a new RUN_ID.
2. Connect the remote T4 (or equivalent) GPU, not your local kernel. The notebook preserves the existing TensorFlow 2.19–2.21 installation, including Colab's 2.21.0, and executes a GPU operation as preflight.
3. Run setup, Drive authorization and preflight first. Drive persistence is recommended; confirm the mount and keep at least ~4 GB free. Explicitly set USE_DRIVE=False only if accepting temporary runtime storage.
4. Run dataset acquisition and frozen manifest verification. The selected 5,555 source images yield 5,508 usable images: 3,856 train / 826 validation / 826 test.
5. Run both training jobs and the evaluation/export cells. At most 10 head and 15 fine-tune epochs per model; common validation cross-entropy early stopping. Model architecture budgets and held-out data are unchanged.
6. Keep the final private ZIP in Drive. If disconnected, rerun setup with the **same RUN_ID, code, and package versions** and explicit resume. Do not train concurrently into the same run directory.

The notebook saves checkpoints and optimizer state after each committed epoch, and skips completed models. A resumed run is not guaranteed bit-for-bit identical. No Hugging Face token is required until deployment.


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

The synthetic integration test exercises training, interruption/resume, inference, evaluation, statistical comparisons, plots, Grad-CAM, and bundle export. Synthetic scores are never scientific evidence. [Architecture measurements](../results/architecture.json) are measured structural properties; trained metrics are recorded separately in results/benchmark-v2/. Review original dataset terms before publishing models or image-bearing evidence. Do not commit raw data, optimizer checkpoints, tokens or passwords.

