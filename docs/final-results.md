# Final experimental results and critical comparison

## What was measured

The official experiment is the primary RGB, seed-42 benchmark at source revision
`8e34a6ea756197d773797dd819b48ff260478742`. The user ran both models on a
Colab Tesla T4, using TensorFlow 2.21.0 / Keras 3.13.2 / Python 3.13.16.
The completed archive was saved on 23 December 2026 at 20:52 UTC.
The initial run on an older revision is not part of these results.

The split contains 5,508 distinct retained images after deduplication and
quarantine: 3,856 training, 826 validation, 826 held-out test. Both models
used the exact same ordered manifest, common 224×224 RGB preprocessing,
training-only flip/rotation augmentation, seed, optimizer schedule and
selection metric. ImageNet-specific numerical normalizations differ, as
required by the respective backbones. This is a controlled adaptation of the
two papers, not an exact reproduction of their full experimental settings.

## Aggregate metrics

| Held-out metric | ResNet50 | DBLA-MobileNetV2 |
|---|---:|---:|
| Correct/test | 796/826 | 748/826 |
| Accuracy | 96.37% | 90.56% |
| Macro precision | 96.43% | 89.97% |
| Macro recall (balanced accuracy) | 95.74% | 89.16% |
| Macro F1 | 96.05% | 89.48% |
| Macro one-vs-rest ROC AUC | 0.9959 | 0.9865 |
| Log loss | 0.1502 | 0.2738 |
| Multiclass Brier | 0.0596 | 0.1374 |
| Expected calibration error (15 bins) | 0.0277 | 0.0304 |
| Parameters | 49,279,108 | 3,473,928 |
| Conv/Dense FLOPs (estimate) | 7.763 B | 0.601 B |
| Inference-only Keras file | 197.76 MB | 14.52 MB |
| Median CPU forward latency | 71.87 ms | 17.87 ms |
| P95 CPU forward latency | 80.62 ms | 22.93 ms |
| Measured training time, excluding checkpoint I/O | 37.02 min | 25.16 min |
| Selected validation checkpoint | fine-tune epoch 10 | fine-tune epoch 13 |
| Minimum validation cross-entropy | 0.1008 | 0.1787 |

Timing is a traced FP32 batch-one forward pass, with 10 warmups and 50
measured calls (Intel Xeon 2.00 GHz, configured 2 intra/inter-op threads).
Do not compare these values to GPU, TensorRT or end-to-end network latency.
Storage is decimal MB (1 MB = 1,000,000 bytes), not optimizer-inclusive
checkpoint size. FLOPs count convolution and dense multiplications/additions,
excluding other operations.

## Class-specific performance

| Class | Test support | A precision | A recall | A F1 | B precision | B recall | B F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brown spot | 143 | 0.977 | 0.909 | 0.942 | 0.872 | 0.811 | 0.841 |
| Healthy | 262 | 0.956 | 0.985 | 0.970 | 0.980 | 0.927 | 0.953 |
| Leaf blast | 259 | 0.973 | 0.973 | 0.973 | 0.876 | 0.958 | 0.915 |
| Tungro | 162 | 0.951 | 0.963 | 0.957 | 0.870 | 0.870 | 0.870 |

Brown spot has the lowest recall for both models. DBLA misclassifies 14 of
143 brown-spot images as tungro, and 12 as leaf blast. DBLA has higher healthy
precision but lower healthy recall, illustrating why accuracy alone obscures
different error behavior. These observed confusions do not establish causal
reasons: overlapping symptoms, leaf background, lighting and class imbalance
are plausible contributors, not proven causes.

Confusion matrices (rows true, columns predicted; class order brown spot,
healthy, leaf blast, tungro):

| A actual \\ predicted | Brown spot | Healthy | Leaf blast | Tungro |
|---|---:|---:|---:|---:|
| Brown spot | 130 | 4 | 3 | 6 |
| Healthy | 1 | 258 | 3 | 0 |
| Leaf blast | 2 | 3 | 252 | 2 |
| Tungro | 0 | 5 | 1 | 156 |

| B actual \\ predicted | Brown spot | Healthy | Leaf blast | Tungro |
|---|---:|---:|---:|---:|
| Brown spot | 116 | 1 | 12 | 14 |
| Healthy | 4 | 243 | 11 | 4 |
| Leaf blast | 6 | 2 | 248 | 3 |
| Tungro | 7 | 2 | 12 | 141 |

## Paired comparison and uncertainty

ResNet50 is 5.81 percentage points more accurate. On the same images A alone
was correct on 58 and B alone on 10; both were correct on 738, both wrong on 20.
Using 2,000 paired class-stratified group bootstrap replicates over 747
detected groups, the percentile 95% interval for A–B accuracy is +3.87 to
+7.89 percentage points, and for macro F1 +4.34 to +9.02 points. Individual
accuracy intervals: A 95.16–97.58%, B 88.34–92.62%. The exact image-level
McNemar p-value is 2.36×10⁻⁹ (exploratory, assumes independent pairs).
These intervals are conditional on the single training run, observed groups
and dataset; they do not quantify retraining or site-to-site variability.

DBLA has 14.19× fewer parameters, approximately 12.91× less estimated
conv/dense computation, 13.62× smaller serialized file, and 4.02× lower median
CPU forward latency. It is an efficient alternative when resource footprint
matters, not unconditionally a better classifier. Physical edge-device
testing has not been conducted.

## Relation to the approved papers

| | Paper result | Our shared benchmark | Difference |
|---|---:|---:|---:|
| Mahmud et al., ResNet50 | ~99% (rounded) | 96.37% | ~−2.63 pp |
| Taşcı, DBLA-MobileNetV2 | 98.30% | 90.56% | −7.74 pp |

Paper A used five classes and investigated multiple preprocessing settings,
including Gaussian/Canny. Our controlled primary RGB experiment retains its
author-notebook Flatten/Dense head with four outputs. Paper B used a different
five-class balanced dataset, its own longer training schedule, and tested
a Jetson Nano with FP16 TensorRT. We use the author notebook's independent
shallow/deep SE attention topology and a shared RGB protocol, not its trained
weights. Our 3.47M parameters differ from the article's 3.28M; the public
notebook topology/measurement conventions are not identical, and changing the
five-way head to four outputs alone cannot explain that discrepancy.

Because datasets, class distributions, preprocessing, split procedures,
training schedules and hardware differ, these accuracy differences do **not**
measure regression from an exact replication or demonstrate that the papers'
claims are incorrect. The paper's reported precision/FPS for edge inference
is a different measurement from its held-out accuracy. The project measures
a shared fair comparison on one independent dataset subset.

## Explainability and limitations

Grad-CAM uses raw class logits at conv5_block3_out or out_relu. The exported
private evidence includes four correctness-pattern examples (both correct,
each model alone correct, both wrong). These are qualitative illustrations;
the deep DBLA map does not isolate the shallow branch, and neither map is
a validated disease mask. Do not infer pathogenic causes from a heatmap.

Single dataset, one random seed, four closed-set classes, potential
same-plant/session dependence beyond perceptual groups, class imbalance,
and limited field validation constrain generalization. Confidence is not
validated certainty; unrelated images still receive a known class.
No test-driven architecture tuning, repeat-seed claims or edge-ablation
results are added after looking at these scores. No additional training is
required by the assignment's core comparison. Further experiments would be
valuable only as separately designed studies.

## Audit trail

See [benchmark artifacts](../results/benchmark-v2/README.md) and the
[post-training verifier](../deployment/audit.py). The original archive and
receipt remain private. The published repository contains no original images,
model weights, or optimizer checkpoints. Audit checks include the outer hash,
all inner hashes, exact portable data bytes, split disjointness, correct
training revision/config/history/selection, metric recalculation from all
predictions, paired statistics and independent CPU model replay.
