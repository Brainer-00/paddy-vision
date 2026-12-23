# Eight held-out specimens

Four baseline examples (both models correct) and four challenge examples (models disagree), one of each per class. They were deliberately selected from the frozen test predictions for a demonstration; **not** a random evaluation sample.

| Specimen | Dataset label | ResNet50 | DBLA-MobileNetV2 |
|---|---|---|---|
| 01 | Brown spot | Brown spot (100.00%) | Brown spot (98.54%) |
| 02 | Healthy | Healthy (100.00%) | Healthy (98.50%) |
| 03 | Leaf blast | Leaf blast (99.67%) | Leaf blast (98.52%) |
| 04 | Tungro | Tungro (99.96%) | Tungro (98.57%) |
| 05 | Brown spot | Healthy (90.70%) | Brown spot (87.30%) |
| 06 | Healthy | Healthy (87.46%) | Leaf blast (77.60%) |
| 07 | Leaf blast | Brown spot (82.48%) | Leaf blast (79.43%) |
| 08 | Tungro | Tungro (98.68%) | Brown spot (83.49%) |

These are archived model probabilities rounded to two decimals; a live CPU
request may differ slightly. Both models got 6/8 on this intentionally
balanced selection; see the full 826-image [benchmark](../results/benchmark-v2/README.md)
for scientific results. Confidence is not a guarantee of correctness.

## Recreate the images locally

Original photos are not redistributed because the original competition terms
remain unverified ([source and credits](../docs/credits.md)). The manifest
contains exact filenames, byte hashes, labels and archived predictions. If you
already have the private sample ZIP, use those images directly. Otherwise, with
the training dependencies installed, run from the repository root:

```sh
python -m training.acquire --cache data/downloads --root data/raw
python -m training.portable --root data/raw --output data/portable-split.csv
python -m training.sample_images --root data/raw --manifest data/portable-split.csv --output examples/images
```

Review the original dataset terms before acquisition/use. The extractor only
copies hash-verified held-out images and refuses mismatched bytes or membership.
The output directory is ignored by Git. Upload one image at a time in the live
lab with Grad-CAM enabled, then compare against the table. Do not tune the
models on these examples.
