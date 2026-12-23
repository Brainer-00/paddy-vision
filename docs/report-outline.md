# Final report plan (6–10 pages)

The complete technical report source is [report.md](report.md). This is the final formatting and presentation plan; insert the verified public URLs before creating the submission PDF. The original assignment requires a 6–10 page PDF, 2–3 minute demo video and 10-minute presentation. Never replace missing measured results with author-reported numbers or synthetic test metrics.

| Section | Target pages | Content and evidence |
|---|---:|---|
| Introduction | 0.75 | Problem, rice leaf classes, motivation, research question |
| Literature comparison | 1.5 | Full IEEE citations, architecture comparison, dataset, paper metrics, cost and limitations from docs/papers.md |
| Mathematical formulation | 1.5 | Resize/preprocessing, convolution, residual block, MobileNetV2 inverted residual, SE channel attention, softmax, common cross-entropy, Adam, metric and Grad-CAM formulas from docs/mathematics.md |
| Experimental setup | 1.0 | Source dataset, near-duplicate grouping, fixed 3856/826/826 split, classes, RGB, model-specific ImageNet normalization, seed, frozen training commit, GPU, configuration, early stopping, selection protocol |
| Results | 1.5 | Actual final test metrics, per-class confusion matrices, paired CIs, training histories, inference model sizes, FLOP estimate, same-host CPU latency |
| Discussion | 1.0 | Accuracy/efficiency tradeoff, differences from paper numbers, statistical assumptions, field generalization, error examples and Grad-CAM limits |
| Deployment and interface | 0.75 | Two model cards, Docker Space/API, Three.js live prediction demonstration, privacy/error handling |
| Conclusion and references | 1.0 | Result-supported conclusions, future work, citations for both research papers, pretrained architectures, dataset and all reused libraries |

## Evidence rules

- Compare each paper's reported accuracy to **our final measured** held-out result, while explaining changes to datasets, classes, preprocessing, and hardware.
- Use inference-only serialized size from the audited experiment, not optimizer-inclusive old checkpoints.
- Use held-out median and P95 CPU timings under the same protocol; separate live request latency from those benchmark numbers.
- Report single-seed limitations and near-duplicate group proxy assumptions. Grad-CAM is attribution, not ground-truth localization.
- Include the split and checkpoint hashes; include all dependencies and sources. Different source images and class sets make exact paper reproduction inappropriate to claim.
- Optional ablation is not the primary experiment; do not select settings retrospectively from test accuracy.

## Presentation (10 minutes)

1. Motivation and research question (1 min)
2. Paper comparison and architecture diagrams (2 min)
3. Shared dataset, math and fair protocol (2 min)
4. Real comparative results and error interpretation (2 min)
5. Live API / Three.js demo (2 min)
6. Limitations and conclusion (1 min)

## Demo recording (2–3 minutes)

Show the live Space URL, upload a rice-leaf test example, wait for real results, rotate/zoom the 3D scene, show model probabilities and Grad-CAM, compare held-out metrics, and briefly explain the limitations. Record only after the deployed models and endpoint are tested.


## Slide-ready result narrative

1. Research question: accuracy vs computational cost, one rice-leaf classification task.
2. Approved IEEE journal papers (2025, 2026), distinct architectures and paper results.
3. ResNet residual bottleneck + Flatten/Dense, DBLA depthwise/inverted residual + two SE branches.
4. 5,508 grouped images, 3,856/826/826, one shared RGB protocol, ImageNet normalization.
5. Validation-based selection and the complete independent replay (1,652/1,652 labels match).
6. Accuracy / macro F1: 96.37% / 96.05% vs 90.56% / 89.48%; paired gap +5.81 pp.
7. Storage / median CPU latency: 197.76 MB / 71.87 ms vs 14.52 MB / 17.87 ms.
8. Confusion matrices: brown spot weakest for both; show Grad-CAM with attribution caveat.
9. Live deployment/API demonstration; correct and disagreement examples, error handling.
10. Conclusion and limitations: single seed/dataset, no independent field validation; cite both papers.

For recording: use a 150-second plan (20 s motivation, 30 s UI/upload, 45 s live
predictions/3D, 30 s held-out metrics, 25 s limitations/conclusion). Do not show
personal access tokens, Drive files or private raw images in the recording
unless the selected example is cleared for that use.
