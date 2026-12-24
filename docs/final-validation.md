# Local release validation — 24 December 2026

This review concerns the final v2 trained-model export, not the superseded
first run. No retraining, weight modifications or test-set tuning occurred.
The authoritative experiment remains the [archived audit](../results/benchmark-v2/audit.json).

| Check | Result |
|---|---|
| Archived full held-out inference replay | All 1,652 predictions match; 826 per model |
| ML unit checks | 4 existing tests passed; 1 new sample extraction test passed |
| API/release unit tests | 11 passed |
| JavaScript contract tests | 6 passed |
| Vite production build | Passed |
| npm audit | 0 reported vulnerabilities on review date |
| Actual trained-model API | 5 original cases plus 8 selected specimens passed; invalid file rejected |
| Actual browser/API integration | Desktop 1440px and mobile 390px passed; no mocked responses |
| Local specimen extraction | All 8 images matched frozen test membership and SHA-256 |
| README screenshots | Captured from the built UI; no dataset photographs |

The latest real-weight browser and API check is recorded in
[integration.json](../results/benchmark-v2/integration.json). It validates
both classes and full probability vectors against the private archived
predictions (absolute probability tolerance 0.002), Grad-CAM shape/range,
model readiness, no-explanation mode, invalid image handling, and scene
controls with the actual FastAPI service.

The eight independent manual screenshots supplied by the project owner
also match the archived expected classes and rounded probabilities (small
display/runtime rounding differences are normal). Both classifiers correctly
predict all four baseline examples; on the four purpose-selected disagreement
examples, each predicts two correctly. These are useful examples of real
model errors, not bugs in inference or a representative accuracy estimate.
See the [eight original specimens](../examples/images/), with expected outcomes below.

## Deliberate scope decisions

- Core model/inference, offline training, deployable service, UI, tests, and
  evidence remain separate. No merged training history, model changes, or
  removal of referenced evidence; the README is shortened with full
  reproduction instructions moved into [reproduce.md](reproduce.md).
- Malformed response confidence, missing models and explanation timing are
  rejected before rendering. The eight demo images are committed to Git and excluded from the Docker image.
- The project owner subsequently confirmed permission for the eight original
  images, which are included for the course demonstration. Documentation screenshots use
  only the original UI and schematic assets.
- No software test establishes perfect accuracy, absence of all bugs, or
  performance on novel field conditions. Public Hugging Face model artifacts,
  Space build and live API, plus final report, slides and video, remain
  separate release/submission gates.

## Demonstration specimens

These are intentionally selected test images, not a representative eight-image accuracy benchmark.

| Specimen | True class | ResNet50 | DBLA-MobileNetV2 |
|---|---|---|---|
| [01_brown_spot_baseline.jpg](../examples/images/01_brown_spot_baseline.jpg) | brown_spot | brown_spot (100.00%) | brown_spot (98.54%) |
| [02_healthy_baseline.jpg](../examples/images/02_healthy_baseline.jpg) | healthy | healthy (100.00%) | healthy (98.50%) |
| [03_leaf_blast_baseline.jpg](../examples/images/03_leaf_blast_baseline.jpg) | leaf_blast | leaf_blast (99.67%) | leaf_blast (98.52%) |
| [04_tungro_baseline.jpg](../examples/images/04_tungro_baseline.jpg) | tungro | tungro (99.96%) | tungro (98.57%) |
| [05_brown_spot_challenge.jpg](../examples/images/05_brown_spot_challenge.jpg) | brown_spot | healthy (90.70%) | brown_spot (87.30%) |
| [06_healthy_challenge.jpg](../examples/images/06_healthy_challenge.jpg) | healthy | healthy (87.46%) | leaf_blast (77.60%) |
| [07_leaf_blast_challenge.jpg](../examples/images/07_leaf_blast_challenge.jpg) | leaf_blast | brown_spot (82.48%) | leaf_blast (79.43%) |
| [08_tungro_challenge.jpg](../examples/images/08_tungro_challenge.jpg) | tungro | tungro (98.68%) | brown_spot (83.49%) |
