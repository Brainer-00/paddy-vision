> Historical pre-training review. For the completed experiment, see [final-results.md](final-results.md) and [the independent audit results](../results/benchmark-v2/audit.json).

# Pre-training repository audit (v2)

The project owner requested a detailed preflight audit before first full GPU training. No test predictions or final benchmark results were available during these protocol decisions.

| Risk | Change | Validation |
|---|---|---|
| Colab 2.21 vs locally tested 2.19 | Preserve the existing GPU stack; verify actual GPU op and record versions in preflight.json | CPU-side compatibility tested separately; remote GPU test is the first notebook gate |
| JPEG decoder drift | Retain original duplicate audit, export exact audited split membership and group IDs, reconstruct byte-hash CSV | Local restore reproduced portable manifest exactly and matches original row/split order |
| Accidental data changes | Verify pinned Parquet hashes, retry failed downloads, stage extraction and validate counts, validate every retained compressed image hash | Dataset source and original split audits are committed |
| Colab loss or restart | Optional Drive-backed run directory, atomic checkpoint/state updates and explicit resume; completed runs skip | Synthetic interruption/resume test |
| Different regularization | Use common validation cross-entropy for early stopping and selection; retain architecture-specific training loss | Logs include both values |
| Optimizer state inflates model size | Export uncompiled inference model separately from recovery checkpoint | Evaluation reports actual serialized inference file bytes |
| Metric overconfidence | Matched predictions, group-aware paired bootstrap CIs, calibration and balanced metrics, explicit limitations | Synthetic integration test |
| Timing mismatch | Same CPU host/thread settings, traced 1-image forward, 10 warmups and 50 timings | Benchmark identity checked before comparison |
| Missing evidence | Bundle model, classes, preprocessing metadata, training logs, test predictions, metrics, plots, Grad-CAM, checksums | Synthetic export smoke test |

## Remaining limitations
- No final model accuracy, inference performance, or report conclusions are claimed before full Colab training and held-out evaluation.
- Primary comparison uses shared RGB preprocessing as an architecture-controlled test. The optional preregistered shared Gaussian/Canny ablation is available via configs/edge-ablation.json; decide whether to run it before evaluating the primary models. It requires training both models again and is not needed for the primary architecture benchmark. Neither experiment is an exact reproduction of both original papers.
- Detected near-duplicate groups are only a proxy for capture-level independence. Absence of plant/session metadata prevents a guaranteed group-by-plant split; results cannot establish field generalization.
- A single seed is the primary experiment. Multiple seeds and independent field validation would strengthen evidence if the assignment schedule permits.
- Colab runtimes and Drive mounts may still disconnect, quota may be exceeded, and persistent storage requires owner consent. Save checkpoints before relying on the runtime.
- Resume enforces matching code, configuration, package versions and dataset digest. GPU/platform may change; floating-point results are not guaranteed bitwise identical after interruption. Never resume two sessions into the same run directory.
- Original dataset terms must be checked before public distribution. The bundle contains image-based explanation figures for private research use; do not publish raw images or the entire bundle indiscriminately.
- Hugging Face API deployment, Three.js UI, report, recording and presentation remain later milestones.
