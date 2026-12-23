# Held-out benchmark

| Metric | resnet50 | dbla |
|---|---:|---:|
| Accuracy | 0.96368 | 0.905569 |
| Macro F1 | 0.960495 | 0.894755 |
| Macro precision | 0.964298 | 0.899679 |
| Macro recall | 0.95744 | 0.891642 |
| Balanced accuracy | 0.95744 | 0.891642 |
| Macro OvR ROC AUC | 0.995935 | 0.986489 |
| Log loss | 0.150168 | 0.273773 |
| Brier score | 0.0596168 | 0.137378 |
| Expected calibration error | 0.0276539 | 0.0304367 |
| Parameters | 4.92791e+07 | 3.47393e+06 |
| Estimated Conv/Dense FLOPs | 7.76323e+09 | 6.01416e+08 |
| Checkpoint bytes | 1.97763e+08 | 1.45166e+07 |
| Training time (seconds, excludes checkpoint I/O) | 2221.17 | 1509.6 |
| median CPU forward latency (ms) | 71.873 | 17.866 |
| p95 CPU forward latency (ms) | 80.618 | 22.929 |

Paired group-bootstrap 95% interval for accuracy difference A−B: 0.0387 to 0.0789.
Paired group-bootstrap 95% interval for macro F1 difference: 0.0434 to 0.0902.
Exploratory image-level exact McNemar p-value: 2.36163e-09; within-group dependence limits inference.
These are measured results from the supplied run files, not paper claims.
