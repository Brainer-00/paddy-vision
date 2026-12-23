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
See [specimen manifest and expected outcomes](../examples/README.md).

## Deliberate scope decisions

- Core model/inference, offline training, deployable service, UI, tests, and
  evidence remain separate. No merged training history, model changes, or
  removal of referenced evidence; the README is shortened with full
  reproduction instructions moved into [reproduce.md](reproduce.md).
- Malformed response confidence, missing models and explanation timing are
  rejected before rendering. Generated demo images are ignored by Git/Docker.
- The exact original images are re-created locally rather than redistributed
  until the original data terms are verified. Documentation screenshots use
  only the original UI and schematic assets.
- No software test establishes perfect accuracy, absence of all bugs, or
  performance on novel field conditions. Public Hugging Face model artifacts,
  Space build and live API, plus final report, slides and video, remain
  separate release/submission gates.
