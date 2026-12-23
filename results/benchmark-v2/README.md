# Final primary benchmark (seed 42)

Measured on 826 shared held-out test images on 23 December 2026 (UTC). Both
models were trained on Colab Tesla T4; timings use the same Colab CPU, not GPU
or live API latency. The selected checkpoint is inference-only.

- [Measured comparison](comparison.md) / [full structured results](comparison.json)
- Each model directory includes its exact run metadata, epoch histories, selected
  checkpoint reference and full held-out metrics.
- [GPU preflight](preflight.json) and [training source commit](source-revision.txt)
- [Audit summary](audit.json) (receipt, inventory, split, metrics and independent replay)

The original private evidence ZIP contains the immutable inference weights,
full manifest, row-level predictions, original plots and Grad-CAM examples.
This repository intentionally stores only aggregate benchmark evidence, training
logs and hashes, not dataset imagery, optimizer checkpoints or individual
prediction records. The archive and receipt stay in the project owner's Drive.
Do not replace these results with the preliminary run or author-reported data.

The audit is reproducible using `python -m deployment.audit`; see
[deployment instructions](../../docs/deployment.md).

## Aggregate figures

These four image-free charts are the original measured plots exported by
Colab. No raw leaf images are published.

![Held-out F1, inference file size and median CPU latency](figures/benchmark.png)

![Confusion matrices for both models](figures/confusion_matrices.png)

[ResNet50 training curves](figures/resnet50_training.png) ·
[DBLA-MobileNetV2 training curves](figures/dbla_training.png)

[Local trained-model integration test](integration.json): five real API cases
(including both-model agreement/disagreement and explanations off), malformed
input rejection, and live browser uploads at 1440px and 390px with the actual
trained-model service, not a mocked API.
