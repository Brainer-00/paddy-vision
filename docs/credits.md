# Sources, credits and publication considerations

## Research and data

- The two approved IEEE Access papers are identified by title, author, DOI,
  official IEEE Xplore link and public implementation in [papers.md](papers.md).
  Independent project code follows the selected published/topology descriptions;
  the authors' pretrained rice-disease weights were not used.
- Backbone references: He et al. (ResNet), Sandler et al. (MobileNetV2), Hu et
  al. (SE), Selvaraju et al. (Grad-CAM), Kingma & Ba (Adam), Canny (edge
  detection); full references in [papers.md](papers.md).
- ImageNet-pretrained Keras Applications [ResNet50](https://keras.io/api/applications/resnet/)
  and [MobileNetV2](https://keras.io/api/applications/mobilenet/) backbones.
- Dataset: Petchiammal A., Briskline Kiruba S., D. Murugan, Pandarasamy A.,
  *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease
  Classification and Benchmarking*, CODS-COMAD 2023,
  [DOI 10.1145/3570991.3570994](https://doi.org/10.1145/3570991.3570994);
  [arXiv](https://arxiv.org/abs/2205.11108), [IEEE DataPort record](https://doi.org/10.21227/hz4v-af08).
  Actual source: [Project-AgML/paddy_disease_classification pinned mirror](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification/tree/e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33).
  The source subset is 10,407 labeled Kaggle competition images, not the entire
  16,225-image dataset described in the final dataset paper.

## Publication review — explicit open item

The dataset paper describes an open-source dataset release. However the
actual [Kaggle competition data page](https://www.kaggle.com/competitions/paddy-disease-classification/data)
lists its license as subject to competition rules; those terms could not be
retrieved in the review (rules page rechecked 24 December 2026). The [standardized dataset repository](https://github.com/ai-agriculture-circuits-and-systems/paddy_disease_classification)
states CC BY 4.0 but also directs users to check original terms. The pinned
Hugging Face mirror has no explicit license field. These facts do **not** establish
a blanket license for all original image files or trained artifacts.

The project owner reports permission to use the eight demonstration
photographs for this academic project. The exact original photographs are
[committed here](../examples/images/); their expected outputs are recorded in
[the validation report](final-validation.md#demonstration-specimens). The README screenshots
show only the original interface and schematic assets.

Except for the eight demonstration specimens, the project keeps raw images, private prediction records, image-bearing
Grad-CAM panels and training checkpoints out of Git and the staged release.
The Hub upload contains independently fine-tuned inference weights and
attributed metadata only. Confirm that the original terms permit public model
weights and the intended educational inference service before publication;
do not claim a specific unrestricted license unless established. This is
a publication prerequisite, not evidence of a flawed experiment.

## Software and assets
- [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) (training,
  pretrained architectures, Grad-CAM), [NumPy](https://numpy.org/) (arrays),
  [Pillow](https://python-pillow.org/) (image loading/resize),
  [OpenCV](https://opencv.org/) (optional edge preprocessing),
  [scikit-learn](https://scikit-learn.org/) / [SciPy](https://scipy.org/)
  (metrics, statistics), [Matplotlib](https://matplotlib.org/) (plots),
  [PyArrow](https://arrow.apache.org/docs/python/) (parquet dataset).
- [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/),
  [Starlette](https://www.starlette.io/), python-multipart, [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/),
  [Docker](https://www.docker.com/), [Google Colab](https://colab.research.google.com/).
- [Three.js](https://threejs.org/), [Vite](https://vite.dev/), [Lucide](https://lucide.dev/),
  [KaTeX](https://katex.org/), [Simple Icons](https://simpleicons.org/), Fontsource Manrope and Instrument
  Serif; asset details in [frontend-design.md](frontend-design.md).
  Brand icons identify third-party tools and do not imply endorsement.
- Versions are recorded in requirements files, frontend/package-lock.json and
  the final experiment preflight/metadata. All project-specific assets and
  comparison code are original; no license is asserted over dependencies.
