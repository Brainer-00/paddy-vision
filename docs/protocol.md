# Preregistered implementation and evaluation protocol

## Data and approval
- Instructor approval: both papers approved, as confirmed by the project owner on 2026-12-23.
- Acquire the actual versioned sources cited in docs/papers.md; save download date, original source, license, archive SHA-256 and mapping of source file to new canonical path.
- Use only **brown_spot, healthy, leaf_blast, tungro**, in that exact output order. Exclude bacterial blight and leaf scald. Do not infer a label from appearance.
- Proposed primary benchmark: [Paddy Doctor / Project-AgML](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification), pinned revision e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33. The source card reports 10,407 labeled images across ten classes; our four-class subset has **5,555** images before deduplication: brown spot 965, normal/healthy 1,764, blast 1,738, tungro 1,088. One shared source reduces source-vs-label confounding compared with merging separate disease and healthy collections. This is a distinct benchmark, not either paper’s original dataset. Cite A. Petchiammal, S. Briskline Kiruba, D. Murugan and P. Arjunan, Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking, IEEE DataPort (2022), DOI 10.21227/hz4v-af08. The mirror has no license field in its dataset card; [the standardized collection description](https://github.com/ai-agriculture-circuits-and-systems/paddy_disease_classification) describes CC BY 4.0 and recommends checking original terms. Confirm original terms before redistribution; image files are not committed. The importer downloads ~820 MB and records source revision, file hashes, class and original row index. If using another source, record per-class source distributions and the risk that background/source correlates with label. Do not include artificially augmented images where originals are available.
- Organize original images into data/raw/<class>/; preserve source provenance separately (template below). Do not publish image bytes or redistribution-restricted files.
- Generate a frozen manifest once, with approximate 70/15/15 train/validation/test partitions. Pixel-identical duplicates are removed; perceptually similar images (64-bit difference hash, Hamming distance <=3) are kept in a single split, and cross-label matches halt generation for review. The initial actual audit found one near-identical scene assigned healthy and tungro; visual inspection confirmed the two images depict essentially the same view. Both are quarantined before split via configs/exclusions.json; no diagnosis or relabeling is inferred. This is a heuristic, not proof of independence. Before using the benchmark, visually review near-duplicates and group by plant/site/capture session when metadata exists. Group sizes may make actual percentages differ.
- Use local manifest SHA-256 and decoded-pixel hashes; never regenerate after seeing test results.
- Actual local audit: 45 exact duplicates removed, two ambiguous source images quarantined, 5,508 retained with 3,856 train / 826 validation / 826 test. 278 groups contain multiple similar images, largest group 13. See results/split-summary.json and results/frozen-membership.json. Reproduce on the same pinned archive hashes and compare the manifest SHA before training. Report actual counts and preprocessing examples. Flag label noise, imbalance, source shortcuts, synthetic or duplicate images.
- Provenance template: source_url, version, license, download_date, archive_sha256, original_path, canonical_path, label, plant_or_session_id_if_known.

## Benchmark design
Primary: both architectures use raw RGB images, EXIF correction, bilinear resizing to 224 x 224, identical split, same augmentation (horizontal flip and small rotations, training only), seed, batch size and epoch budgets. The ImageNet backbones require different internal numerical transforms (ResNet BGR mean subtraction; MobileNet scaling to [-1,1]). These are not data selection or augmentation differences. Document this distinction, and confirm it is acceptable under the instructor's common-preprocessing requirement.

Secondary controlled experiment: set preprocessing to gaussian_canny for **both** models, with the same manifest and budgets, to estimate the effect of edge preprocessing on each architecture. Gaussian sigma 1.5, kernel 11 x 11, Canny thresholds 50/150, grayscale edges replicated to 3 channels are explicit benchmark choices; not an exact reproduction of paper-specific feature extraction.

Train from ImageNet weights, not the authors' rice-disease checkpoints: overlap between original training images and our test set cannot be ruled out. First train only classification/attention heads; then unfreeze the last 30 backbone layers, keeping batch normalization frozen. Adam learning rates 1e-4 and 1e-5; early stopping by validation loss. Select the best validation checkpoint across both phases, not test performance. Run both with the same configuration. Do not tune on test examples. If resources permit repeat each model with seeds 42, 43, 44 on the **same frozen manifest**; report mean and standard deviation as additional evidence.

## Measurements
- Accuracy, macro precision, macro recall, macro F1, log loss, per-class precision/recall/F1/support, and confusion matrix.
- Saved checkpoint bytes, total parameters, approximate convolution and dense arithmetic (MACs and FLOPs; ignores pooling, attention multiplies, normalization and other operations).
- One-image CPU forward-pass latency (10 warmups, 50 timed calls, median and p95); excludes disk I/O, resize, API transport and model load. Same host/runtime, batch size, precision and device for both. Report environment and do not equate with the paper's Jetson FP16 timings.
- Compare ordered predictions with exact paired McNemar test; p-value is exploratory and limited by test-set independence.
- Grad-CAM from raw class logits and selected last feature layer; not a disease segmentation mask or proof of causal reasoning. Show both correct and incorrect examples from the same test set.
- After measurement, compare results with published claims and explicitly explain four-class setting, dataset, preprocessing, head and hardware differences.

## Assignment traceability
| Requirement | Evidence | Status |
|---|---|---|
| Two approved papers, same problem, different approaches | papers.md | Approved (owner confirmed) |
| Critical comparison including architecture, data, metrics, costs, limitations | papers.md, mathematics.md | Documented initial research comparison |
| Two runnable implementations | paddy/models.py, train.py | Synthetic end-to-end smoke tests passed; full training pending |
| Fair evaluation, inference time, model size | data.py, evaluate.py, compare.py | Implemented; measurements pending |
| Hugging Face models + public Space API | future deployment work | Pending |
| Three.js live inference, loading/error/interaction, comparisons | future frontend work | Pending |
| PDF report (6–10 pages), demo (2–3 min), presentation (10 min) | future deliverables | Pending |
