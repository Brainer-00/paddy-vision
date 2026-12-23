# Paddy Vision
## A controlled comparison of ResNet50 and DBLA-MobileNetV2 for rice leaf disease classification

**Technical report source — final experimental results; public deployment links
still pending.** Before submission insert team/course details, verified Hub and
Space URLs, and final live demonstration evidence; render a 6–10-page PDF.
The full reproducible mathematical derivation is in [mathematics.md](mathematics.md);
the authoritative measured data are in [results/benchmark-v2](../results/benchmark-v2/).

### Abstract

Rice leaf diseases may be visually similar, and accurate image classification
must be balanced against resource constraints. This study adapts two
instructor-approved IEEE Access journal papers: a deep residual classifier
with a flattened dense head and a lightweight MobileNetV2 classifier with
dual-branch channel attention. The two models were fine-tuned using one
common four-class subset of Paddy Doctor (5,508 retained images) with a
frozen grouped 70/15/15 train/validation/test split. On 826 held-out images,
ResNet50 achieved 96.37% accuracy and 96.05% macro F1, while DBLA-MobileNetV2
achieved 90.56% accuracy and 89.48% macro F1. The latter offered a 13.62×
smaller inference file and a 4.02× lower median CPU forward latency.
The final models, split, metrics and predictions were checked with archive
hash verification and complete independent CPU replay. A FastAPI and Three.js
application displays the two classifiers' outputs, confidences and Grad-CAM
attribution. Results demonstrate an accuracy/efficiency trade-off within the
shared benchmark, not general field performance.

## 1. Introduction

Rice disease identification is important to crop management, but similar
discoloration or lesions may be difficult to distinguish from images alone.
Image classifiers can offer decision support; they do not replace expert
diagnosis. The research question is whether a high-capacity residual model
or a lightweight attention-enhanced network offers the better balance of
predictive performance and deployment cost on identical data.

The classes are brown spot, healthy, leaf blast and tungro. This is a
single-image, closed-set, four-class classification problem, not lesion
detection, segmentation, or plant-level diagnosis. Both papers were approved
by the instructor before implementation. Their IEEE Access journal dates
(2025 and 2026), open-access availability, and public code satisfy the
selection constraints.

## 2. Literature and architecture comparison

Mahmud et al. [1] evaluated CNN architectures and image preprocessing including
contrast enhancement, Gaussian filtering and edge operators. They also
investigated explainability methods such as Grad-CAM, Grad-CAM++ and LIME.
The ResNet50 Gaussian/Canny setting in their Table 5 reports rounded
accuracy, precision, recall and F1 of 0.99. The authors used a five-class
dataset of 7,420 images, assembled from two sources. We selected the
author-notebook architecture with ImageNet weights, Flatten and a Dense(256)
head. Its depth and residual connections allow high-capacity feature
learning, but flattening 7×7×2048 features creates a particularly large
classifier. The original paper recognizes limitations in sample availability.

Taşcı [2] designed DBLA-MobileNetV2 for accurate low-cost inference. Two
separate squeeze-and-excitation blocks recalibrate shallow block_5_add
features and deep final features. Their pooled outputs are concatenated
before dense classification. The paper used 6,000 images in five balanced
classes and reported 98.30% test accuracy (macro F1 0.9829); it reported
3.28M parameters, 0.64 GFLOPs and 13.3 MB, plus a Jetson Nano FP16 TensorRT
prototype at 12.4 FPS. These original hardware measurements are distinct
from our CPU benchmark. The reported field setting also has different
conditions and class membership than our own study.

| Aspect | Mahmud et al. [1] | Taşcı [2] |
|---|---|---|
| Core model selected | ResNet50 residual network | MobileNetV2 + shallow/deep SE |
| Original number of images | 7,420 | 6,000 |
| Original classes | Healthy + four diseases | Healthy + four diseases (one different) |
| Reported accuracy | ~99% | 98.30% |
| Strength | High-capacity residual features, preprocessing and XAI study | Lightweight multi-scale channel recalibration, edge prototype |
| Limitation | Large dense head; sample and generalization constraints | Hardware and dataset specificity; possible loss of fine-grained detail |
| Project adaptation | Four-output Flatten/Dense head | Four-output author-notebook dual-branch topology |

Our benchmark uses a third, shared dataset and common RGB processing to
isolate architecture differences more fairly. We used no paper-trained
disease weights. This is an adaptation and controlled comparison, not a
claim to reproduce all experiments in either article.

## 3. Mathematical formulation

Let the input image be $I$, target $y\in\{0,1,2,3\}$ and output logits
$\ell\in\mathbb R^4$. Both models produce the softmax distribution
$p_c=e^{\ell_c}/\sum_j e^{\ell_j}$ and prediction
$\hat y=\arg\max_c p_c$. Keras uses a stable version of softmax.

A spatial convolution is a sum of input pixels weighted by a learned
kernel, plus bias; ReLU applies $\max(0,x)$. Batch normalization standardizes
a channel with training or stored statistics and learns affine scale/shift.
The ResNet bottleneck computes
$Y=\mathrm{ReLU}(F(X)+S(X))$ with $F$ consisting of 1×1 reduction,
3×3 spatial convolution and 1×1 expansion, equipped with batch
normalization and ReLU. $S$ is the identity or a projection if sizes differ.
The last feature tensor at 224×224 has size 7×7×2048.
Flatten gives 100,352 values; its dense 256-unit layer alone has
$100352\cdot256+256=25,690,368$ parameters.

MobileNetV2 separates spatial depthwise convolution and pointwise mixing.
A standard $k\times k$ convolution has $k^2C_iC_o$ kernel weights, versus
$k^2C_i+C_iC_o$ for depthwise separable convolution (unit depth multiplier,
excluding bias). An inverted-residual block expands input channels,
applies depthwise convolution with ReLU6, and linearly projects channels;
a residual connection is used when stride and dimensions match.

In each DBLA branch $b$ the feature tensor $U^b$ is globally averaged:
$z_c^b=(H_bW_b)^{-1}\sum_{i,j}U^b_{ijc}$. Attention gates are
$a^b=\sigma(W_2^b\mathrm{ReLU}(W_1^bz^b+d_1^b)+d_2^b)$,
with reduction ratio 8. The recalibrated tensor is
$\tilde U^b_{ijc}=a_c^bU^b_{ijc}$.
We pool both shallow and deep tensors and concatenate their 32 and 1280
channels to obtain 1312 features. Dense layers of 512 and 256 units,
with dropout 0.5, lead to the four outputs.

Training minimizes sparse categorical cross-entropy
$L_{CE}=-B^{-1}\sum_i\log p_{i,y_i}$. DBLA adds L2 regularization
$0.001\sum_{j\in\mathcal R}\|W_j\|_F^2$ on the specified SE and dense
kernels. Adam tracks first and second moments of gradients; the shared
head and fine-tuning learning rates are $10^{-4}$ and $10^{-5}$.
Both models are selected by the minimum *unregularized* validation
cross-entropy, not their training objectives or test scores.

Grad-CAM for class $c$ averages gradients of the class logit with respect
to feature maps to obtain weights
$\alpha_k^c=(HW)^{-1}\sum_{i,j}\partial\ell_c/\partial A^k_{ij}$.
The map is $\mathrm{ReLU}(\sum_k\alpha_k^c A^k)$, subsequently normalized
to [0,1]. The heatmap highlights class-sensitive regions; it is not a
ground-truth segmentation. The full equations, tensor dimensions,
preprocessing, optimization, metrics and statistical formulas are in
[mathematics.md](mathematics.md).

## 4. Experimental setup

The actual dataset was the Project-AgML mirror of the Paddy Doctor [3]
Kaggle subset, pinned to revision
e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33. We selected the four shared
classes (5,555 source images), removed 45 identical images and quarantined
two cross-label near-duplicate images. Perceptually similar images were
grouped together; the frozen partition contains 3,856 training, 826
validation and 826 test examples. Split groups do not cross partitions.
A compressed-image SHA-256 manifest ensures exact original bytes and
membership across decoder/platform versions.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Brown spot | 667 | 143 | 143 |
| Healthy | 1,224 | 262 | 262 |
| Leaf blast | 1,210 | 259 | 259 |
| Tungro | 755 | 162 | 162 |
| Total | 3,856 | 826 | 826 |

Common preprocessing corrects EXIF orientation, converts to RGB and
resizes bilinearly to 224×224. Training-only augmentation flips
horizontally and rotates by up to 0.06 turns. ResNet uses BGR ImageNet
mean subtraction and DBLA scales RGB to [-1,1], as required by the published
pretrained backbone conventions. The separately documented Gaussian/Canny
ablation was not run and is not claimed as evidence.

Both models were trained with batch size 16, seed 42, 10 head epochs and
15 fine-tune epochs (up to patience 5 early stopping), unfreezing the last
30 backbone layers while keeping batch normalization frozen. Both completed
all 25 epochs on Tesla T4 with TensorFlow 2.21.0 and Keras 3.13.2.
The checkpoint selected at fine-tune epoch 10 for A and epoch 13 for B
minimized validation cross-entropy.

Accuracy is the fraction of correct classifications. Precision is
$TP/(TP+FP)$, recall $TP/(TP+FN)$, and F1 the harmonic mean
$2PR/(P+R)$; macro statistics average the four class-wise scores.
We additionally calculate class-wise confusion matrices, ROC AUC,
calibration, log loss, and paired statistical comparisons. Latency uses
50 synchronized traced batch-one CPU forward passes after 10 warmups on
the same host. Model size refers to the actual optimizer-free Keras file.

## 5. Results

| Metric | ResNet50 | DBLA-MobileNetV2 |
|---|---:|---:|
| Accuracy | 96.37% | 90.56% |
| Macro F1 | 96.05% | 89.48% |
| Macro precision | 96.43% | 89.97% |
| Macro recall | 95.74% | 89.16% |
| Inference-only size | 197.76 MB | 14.52 MB |
| Total parameters | 49.28 M | 3.47 M |
| Estimated conv/dense FLOPs | 7.763 B | 0.601 B |
| Median CPU forward pass | 71.87 ms | 17.87 ms |
| P95 CPU forward pass | 80.62 ms | 22.93 ms |
| Log loss | 0.1502 | 0.2738 |

ResNet50 correctly classified 796 cases; DBLA classified 748.
The paired accuracy gap is 5.81 percentage points (class-stratified
group-bootstrap 95% interval +3.87 to +7.89 points).
The corresponding macro-F1 gap interval is +4.34 to +9.02 points.
The exact image-level McNemar test gives an exploratory p-value
of 2.36×10⁻⁹; this test does not account for dependence within groups.

| Test class | Support | ResNet F1 | DBLA F1 |
|---|---:|---:|---:|
| Brown spot | 143 | 0.942 | 0.841 |
| Healthy | 262 | 0.970 | 0.953 |
| Leaf blast | 259 | 0.973 | 0.915 |
| Tungro | 162 | 0.957 | 0.870 |

The complete class metrics, confusion matrices, training curves and
uncertainty are recorded in [final-results.md](final-results.md). The original aggregate [benchmark and confusion-matrix plots](../results/benchmark-v2/README.md)
are available for the final PDF; they contain no source images.

The independent verifier matched the ZIP receipt, all 36 inner artifact
hashes, the 5,508 original data hashes and non-overlapping groups. It
reconstructed the recorded measures from all probabilities, verified
both checkpoint selections, and loaded the actual exported weights.
All 826 predicted class labels per model matched the original Colab outputs
on a complete independent CPU replay. Maximum probability differences were
less than 0.000011, consistent with cross-platform numerical roundoff.

## 6. Discussion

On this split ResNet50 performed better, particularly for brown spot
and tungro, while DBLA delivered a smaller footprint: 14.19× fewer
parameters, 13.62× smaller Keras file and 4.02× lower median CPU forward
latency. These measures represent different deployment priorities; no
hardware-independent superiority is claimed. Brown spot recall was the
weakest for both, especially DBLA (81.12%). Grad-CAM can support qualitative
investigation of what influences the model's chosen class, but does not
validate disease localization or a causal explanation.

Our accuracies differ from the papers' approximate 99% and 98.30%.
The respective gaps are about −2.63 and −7.74 percentage points.
Different classes, source images, split policy, preprocessing,
training schedule and hardware mean these are not direct replication
errors. The author notebook's DBLA topology yields 3.47M parameters in our
implementation rather than the paper table's 3.28M. This discrepancy
is disclosed instead of forcing an artificial match.

The single-seed, single-dataset evaluation does not quantify variation
across training runs, plant varieties, farms, camera conditions or
diseases outside the four labels. Grouped perceptual screening reduces
leakage but cannot establish perfect plant/session independence.
Confidence scores are not calibrated agronomic certainty. Future work
could predesign independent field evaluation and multiple training seeds,
but should not tune models against this held-out test set.

## 7. Application implementation and deployment

A same-origin FastAPI service loads both checksum-verified inference
models once, accepts static JPEG/PNG/WebP input, and returns class scores,
top prediction, inference time and optional Grad-CAM maps. It validates
the image size, MIME/format and dimensions, handles unavailable models
and concurrent requests, and does not retain images permanently.

The Vite/Three.js frontend uses two interactive specimen platforms,
actual uploaded image textures, probability columns, Grad-CAM maps,
a model-architecture schematic, orbit/zoom/focus controls, loading and
error feedback, and a measured benchmark table. It never substitutes
placeholder predictions. A text result remains usable if WebGL is
unavailable.

Public links (insert only after confirmed publication): model A, model B,
Docker Space and live application URL. At report-source preparation,
the local models/API and browser are testable; the public deployment
requires Hugging Face authentication and the documented release-terms
review. Do not present a local test as a published Space.

## 8. Conclusion

Two approved IEEE Access approaches were implemented, trained and
compared under an identical held-out protocol. ResNet50 achieved the
best predictive score; DBLA-MobileNetV2 provided a substantially
more compact and faster CPU forward pass. The complete independent
replay confirms the measured results. The interactive application
is designed to communicate this real trade-off rather than present a
single unqualified winner.

## References

1. T. Mahmud, M. S. Akter, T. Akter, M. S. Hossain and K. Andersson,
   “Exploring Deep Learning and Explainable AI for Precise Rice Leaf Disease
   Detection and Classification,” IEEE Access, vol. 13, pp. 162821–162844,
   2025. https://doi.org/10.1109/ACCESS.2025.3609671.
2. M. Taşcı, “DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on
   Edge Devices With Dual-Branch Lightweight Attention,” IEEE Access,
   vol. 14, pp. 22356–22371, 2026. https://doi.org/10.1109/ACCESS.2026.3662799.
3. Petchiammal A., Briskline Kiruba S., D. Murugan and Pandarasamy A.,
   “Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease
   Classification and Benchmarking,” CODS-COMAD 2023.
   https://doi.org/10.1145/3570991.3570994.
4. K. He et al., “Deep Residual Learning for Image Recognition,” CVPR,
   2016. https://doi.org/10.1109/CVPR.2016.90.
5. M. Sandler et al., “MobileNetV2: Inverted Residuals and Linear
   Bottlenecks,” CVPR, 2018. https://doi.org/10.1109/CVPR.2018.00474.
6. J. Hu et al., “Squeeze-and-Excitation Networks,” CVPR, 2018.
   https://doi.org/10.1109/CVPR.2018.00745.
7. R. R. Selvaraju et al., “Grad-CAM,” ICCV, 2017.
   https://doi.org/10.1109/ICCV.2017.74.
8. D. P. Kingma and J. Ba, “Adam: A Method for Stochastic
   Optimization,” ICLR, 2015. https://arxiv.org/abs/1412.6980.
9. Keras Applications and TensorFlow, the author reference notebooks,
   dataset mirror, supporting libraries and UI assets:
   complete links and version attribution in [credits.md](credits.md).

Reproducibility: source commit 8e34a6ea756197d773797dd819b48ff260478742;
manifest SHA-256 4e99b4d22157e887611f75075823fcfdd07312dfec33ea277beaef61355e7d97.
Authoritative run hashes, checkpoint identities and verification output are
stored in the experiment results directory.
