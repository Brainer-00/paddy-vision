# Research comparison

**Research question:** For a common rice-leaf classification problem, how do a deeper residual model and a lightweight dual-branch attention model trade accuracy, computation, and explainability?

## Paper A
T. Mahmud, M. S. Akter, T. Akter, M. S. Hossain and K. Andersson, “Exploring Deep Learning and Explainable AI for Precise Rice Leaf Disease Detection and Classification,” IEEE Access, vol. 13, pp. 162821–162844, 2025. DOI: [10.1109/ACCESS.2025.3609671](https://doi.org/10.1109/ACCESS.2025.3609671).
[IEEE record](https://ieeexplore.ieee.org/document/11162500/) · [Full text](https://www.diva-portal.org/smash/get/diva2:2002694/FULLTEXT01.pdf) · [Author notebooks](https://github.com/sharmin133/Rice-Leaf).

Motivation: distinguish visually similar disease symptoms while making predictions interpretable. The authors evaluate several CNN architectures, contrast enhancement, smoothing and edge extraction, plus Grad-CAM, Grad-CAM++ and LIME. This project selects the ResNet50 + Gaussian/Canny configuration (Table 5). Its rounded reported accuracy, precision, recall and F1 are each 0.99. The linked ResNet50 notebook uses ImageNet weights, no original classification top, Flatten, Dense(256, ReLU), and a five-way softmax. We retain that topology except for four output classes. The large flattened dense head is compute/memory intensive. Other paper configurations are not being fully reproduced. Paper limitations include limited disease samples and uncertain generalization to new growing conditions.

Dataset: 7,420 images: bacterial blight 1,584; blast 1,440; brown spot 1,600; tungro 1,308; healthy 1,488. Sources: [Rice Leaf Disease Image Samples V1](https://data.mendeley.com/datasets/fwcj7stb8r/1), [rice-leaf-images](https://www.kaggle.com/datasets/nizorogbezuode/rice-leaf-images). No explicit license file found in its code repository; our implementation is independently written and cites the authors' methodology, not copied notebooks.

## Paper B
M. Taşcı, “DBLA-MobileNetV2: Real-Time Rice Leaf Disease Detection on Edge Devices With Dual-Branch Lightweight Attention,” IEEE Access, vol. 14, pp. 22356–22371, 2026. DOI: [10.1109/ACCESS.2026.3662799](https://doi.org/10.1109/ACCESS.2026.3662799).
[IEEE record](https://ieeexplore.ieee.org/document/11386911/) · [Official MIT repository](https://github.com/mtasci42/DBLA-MobileNetV2).

Motivation: accurate rice disease diagnosis under latency and resource constraints. The architecture uses MobileNetV2, separate channel attention over shallow block_5_add and final deep features, global average pooling, concatenation and a dense classification head. The official training notebook's full model uses SE ratio 8, dense layers 512 and 256, dropout 0.5, L2 coefficient 0.001 and a five-class output. We use this topology with four classes. Reported test accuracy 98.30%, macro precision 0.9832, recall 0.9830, F1 0.9829. Table 6 reports 3.28M parameters, 0.64 GFLOPs and 13.3 MB; these are reported values, not measured here. The reported edge benchmark involves FP16 TensorRT on a Jetson Nano (12.4 FPS); our CPU FP32 benchmark is not directly comparable.

Dataset: 6,000 images, 1,200 per class (brown spot, healthy, blast, leaf scald, tungro), compiled from two Kaggle sources specified in the paper references: [rice-leaf-diseases-detection](https://www.kaggle.com/datasets/loki4514/rice-leaf-diseases-detection) and [rice leafs disease dataset](https://www.kaggle.com/dsv/6730347). Note: the repository README gives different source links; use the paper references and record the actual downloaded version. Limitations include lighting, blur, camera distance and field distribution shifts; embedded hardware is outside project scope.

## Comparison

| Aspect | ResNet50 | DBLA-MobileNetV2 |
|---|---|---|
| Core design | Bottleneck residual CNN | Inverted residual CNN + two SE branches |
| Selected paper preprocessing | Gaussian/Canny | RGB resize and MobileNet normalization |
| Original classes | Five | Five (one different) |
| Reported accuracy | 99% (rounded) | 98.30% |
| Explainability | Grad-CAM / Grad-CAM++ / LIME | Grad-CAM |
| Expected model cost | Large dense head | Lightweight backbone, pooled features |
| Our test | Four shared classes, same manifest | Four shared classes, same manifest |

No paper accuracy is an outcome of this project. Different class sets, source images, split policies and hardware prevent a direct ranking. The benchmark must report deviations from the original experiments, measured model size/latency, and limitations. Instructor approval was confirmed by the project owner on 2026-12-23.

## Additional architecture references
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016, DOI 10.1109/CVPR.2016.90.
- Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR 2018, DOI 10.1109/CVPR.2018.00474.
- Hu et al., Squeeze-and-Excitation Networks, CVPR 2018, DOI 10.1109/CVPR.2018.00745.
- Selvaraju et al., Grad-CAM, ICCV 2017, DOI 10.1109/ICCV.2017.74.
- Canny, A Computational Approach to Edge Detection, IEEE TPAMI 1986, DOI 10.1109/TPAMI.1986.4767851.
- Kingma and Ba, Adam: A Method for Stochastic Optimization, ICLR 2015, arXiv:1412.6980.


## Selection verification and project results

Both articles are research articles in IEEE Access, not conference proceedings
or preprints. Paper A was published 12 September 2025 and has a Creative Commons
license on IEEE Xplore. Paper B was published 9 February 2026; the available
paper identifies CC BY 4.0. The IEEE record for B presents a browser verification
challenge in some automated clients, so DOI, publication metadata and openly
available full text were cross-checked. Both papers meet the 2024–2026,
open-access journal constraint, with public reference implementations.

The final primary benchmark has been measured and audited. See
[final-results.md](final-results.md) for the actual results and reasons they differ
from the papers. No edge-processing ablation or author checkpoint is used as
primary evidence.
