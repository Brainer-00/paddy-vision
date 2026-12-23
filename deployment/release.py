"""Verify the audited export, stage publishable files and construct a release manifest.

No uploads are performed. A release descriptor pins both checkpoint hashes and,
when supplied, immutable Hugging Face model repository revisions.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from paddy import CLASSES

ARCHS = ("resnet50", "dbla")
SCHEMA = 1
SHA = re.compile(r"[0-9a-f]{64}")
REV = re.compile(r"[0-9a-f]{40}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
MODEL_FILES = ("model.keras", "metadata.json", "classes.json", "README.md")

def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def verify_receipt(bundle, receipt):
    bundle = Path(bundle)
    data = read_json(receipt)
    if (data["file"] != bundle.name or data["bytes"] != bundle.stat().st_size
            or data["sha256"] != file_sha(bundle)):
        raise ValueError("Export receipt does not match archive bytes")
    return data


def validate_release(release):
    if release.get("schema") != SCHEMA or release.get("classes") != list(CLASSES):
        raise ValueError("Unsupported release schema or class order")
    if not SHA.fullmatch(release.get("manifest_sha256", "")) or not REV.fullmatch(release.get("source_revision", "")):
        raise ValueError("Missing manifest or training revision")
    if release.get("image_size") != 224 or release.get("preprocessing") != "rgb":
        raise ValueError("Only the primary 224px RGB benchmark is deployable")
    models = release.get("models", {})
    if set(models) != set(ARCHS):
        raise ValueError("Both architectures must be present")
    for arch, spec in models.items():
        files = spec["files"]
        if set(files) != set(MODEL_FILES[:3]) or any(not SHA.fullmatch(v) for v in files.values()):
            raise ValueError(f"Invalid file identities: {arch}")
        hub = spec.get("hub")
        if hub and (not REPO.fullmatch(hub.get("repo_id", "")) or not REV.fullmatch(hub.get("revision", ""))):
            raise ValueError("Hub repos must use full immutable commit hashes")
        m = spec["benchmark"]
        for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
            if not 0 <= m[key] <= 1:
                raise ValueError("Invalid benchmark metric")
        for key in ("parameters", "model_file_bytes", "estimated_conv_dense_flops", "n_test", "median_cpu_ms", "p95_cpu_ms"):
            if not isinstance(m[key], (int, float)) or not math.isfinite(m[key]) or m[key] <= 0:
                raise ValueError("Invalid benchmark cost metric")
        if m["n_test"] != 826:
            raise ValueError("Expected the frozen 826-image held-out test set")
    return release

def verify_model_dir(directory, arch, release):
    directory = Path(directory)
    spec = release["models"][arch]
    for name, sha in spec["files"].items():
        if file_sha(directory / name) != sha:
            raise ValueError(f"File integrity check failed for {arch}/{name}")
    meta = read_json(directory / "metadata.json")
    if (meta["architecture"] != arch or meta["classes"] != list(CLASSES)
        or meta["manifest_sha256"] != release["manifest_sha256"]
        or meta["source_revision"] != release["source_revision"]
        or meta["config"]["image_size"] != release["image_size"]
        or meta["config"]["preprocessing"] != release["preprocessing"]
        or read_json(directory / "classes.json") != list(CLASSES)
        or (directory / "model.keras").stat().st_size != spec["benchmark"]["model_file_bytes"]):
        raise ValueError(f"Metadata does not match release: {arch}")
    # Predictor prefers best.keras; do not allow an unverified alternative.
    if (directory / "best.keras").exists():
        raise ValueError(f"Unexpected best.keras in deployment directory: {arch}")
    return directory

def stage_bundle(bundle, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch, zipfile.ZipFile(bundle) as z:
        stage = Path(scratch)
        names = z.namelist()
        if len(names) != len(set(names)) or len(names) > 200 or sum(x.file_size for x in z.infolist()) > 2_000_000_000:
            raise ValueError("Unexpected archive size or duplicate members")
        hashes = json.loads(z.read("SHA256SUMS.json"))
        if set(hashes) != set(names) - {"SHA256SUMS.json"}:
            raise ValueError("Archive checksum inventory differs from contents")
        for name, expected in hashes.items():
            if not SHA.fullmatch(expected):
                raise ValueError("Invalid checksum")
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Bundle checksum mismatch: {name}")
        comparison = json.loads(z.read("evidence/comparison/comparison.json"))
        manifest_sha = hashes["evidence/manifest.csv"]
        reference = read_json(Path(__file__).resolve().parents[1] / "results/portable-split.json")
        if manifest_sha != reference["manifest_sha256"]:
            raise ValueError("Not the audited frozen manifest")
        revision = z.read("evidence/source-revision.txt").decode().strip()
        release = {"schema": SCHEMA, "classes": list(CLASSES), "manifest_sha256": manifest_sha,
                   "source_revision": revision, "image_size": 224, "preprocessing": "rgb", "models": {}}
        for arch in ARCHS:
            dest = stage / "models" / arch
            dest.mkdir(parents=True)
            for name in MODEL_FILES:
                with z.open(f"models/{arch}/{name}") as f, (dest / name).open("wb") as out:
                    shutil.copyfileobj(f, out)
            m = json.loads(z.read(f"evidence/{arch}/metrics.json"))
            state = json.loads(z.read(f"evidence/{arch}/training-state.json"))
            expected = hashes[f"models/{arch}/model.keras"]
            if (m != comparison["a" if arch == "resnet50" else "b"] or m["architecture"] != arch
                or m["manifest_sha256"] != manifest_sha or m["checkpoint_sha256"] != expected
                or m["predictions_sha256"] != hashes[f"evidence/{arch}/predictions.csv"]
                or not state["complete"] or state["export_sha256"] != expected):
                raise ValueError(f"Training and evaluation provenance mismatch: {arch}")
            stats = {k: m[k] for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "parameters",
                                           "model_file_bytes", "estimated_conv_dense_flops", "n_test")}
            stats.update(median_cpu_ms=m["latency_ms"]["median"], p95_cpu_ms=m["latency_ms"]["p95"],
                         benchmark_device=m["benchmark"]["device"], benchmark_scope=m["benchmark"]["scope"])
            release["models"][arch] = {"files": {n: file_sha(dest/n) for n in MODEL_FILES[:3]}, "benchmark": stats}
        validate_release(release)
        for arch in ARCHS:
            verify_model_dir(stage/"models"/arch, arch, release)
        write_json(stage/"release.json", release)
        # A complete model card is generated from verified measurements, without
        # assigning a license that has not been established by the project owner.
        for arch in ARCHS:
            model_card(stage/"models"/arch, arch, release)
        # Publish only generated model directories and descriptor, no sample images or private evidence.
        shutil.move(str(stage), str(output))
    return release

def model_card(directory, arch, release):
    spec = release["models"][arch]
    m = spec["benchmark"]
    if arch == "resnet50":
        name = "ResNet50"
        paper = "Mahmud et al. (2025), IEEE Access, https://doi.org/10.1109/ACCESS.2025.3609671"
        implementation = "ImageNet ResNet50, Flatten, Dense(256, ReLU), four-class softmax."
        transform = "RGB to BGR and subtract [103.939, 116.779, 123.68]."
        code = "https://github.com/sharmin133/Rice-Leaf"
    else:
        name = "DBLA-MobileNetV2"
        paper = "Taşcı (2026), IEEE Access, https://doi.org/10.1109/ACCESS.2026.3662799"
        implementation = "ImageNet MobileNetV2 with shallow/deep SE (ratio 8), GAP, fusion, dense 512/256 and dropout."
        transform = "Scale RGB pixel intensities by x / 127.5 - 1."
        code = "https://github.com/mtasci42/DBLA-MobileNetV2"
    card = f"""---
library_name: keras
pipeline_tag: image-classification
tags:
- agriculture
- rice
- transfer-learning
- tensorflow
datasets:
- Project-AgML/paddy_disease_classification
---
# Paddy Vision — {name}

Educational four-class rice leaf image classifier, fine-tuned independently
from ImageNet on a four-class subset of Paddy Doctor. Architecture derived
from {paper}. Reference implementation: {code}.
Project code and methodology: https://github.com/Brainer-00/paddy-vision

## Model & input
{implementation}
Fixed output order: {', '.join(CLASSES)}.
EXIF-correct, convert to RGB, resize bilinearly to 224×224. {transform}
The graph expects already normalized float32 input; the output is a softmax
probability vector. Use the project's shared Predictor and API for uploads.

## Data and measured performance
Dataset: [pinned Project-AgML mirror](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification/tree/e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33).
Petchiammal et al., Paddy Doctor, https://doi.org/10.1145/3570991.3570994
(dataset record https://doi.org/10.21227/hz4v-af08). Shared grouped
split: 3,856 train, 826 validation, 826 test; 45 exact duplicates removed
and two ambiguous images quarantined. One seed (42), no test tuning.

| Metric | Value |
|---|---:|
| Accuracy | {m['accuracy']:.4%} |
| Macro F1 | {m['macro_f1']:.4%} |
| Macro precision | {m['macro_precision']:.4%} |
| Macro recall | {m['macro_recall']:.4%} |
| Test images | {m['n_test']} |
| Parameters | {m['parameters']:,} |
| Inference file bytes | {m['model_file_bytes']:,} |
| Median CPU forward pass | {m['median_cpu_ms']:.3f} ms |
| P95 CPU forward pass | {m['p95_cpu_ms']:.3f} ms |

These are independent benchmark results, not the original paper's claims or
end-to-end API latency. CPU times are measured on the same Colab host.
Training commit: `{release['source_revision']}`.
Manifest SHA-256: `{release['manifest_sha256']}`.
Model SHA-256: `{spec['files']['model.keras']}`.

## Scope and limitations
Research prototype only. Only the four listed labels can be returned, including
for unrelated images. Confidence is not verified disease certainty.
No independent field/site validation; possible undetected same-plant images,
label noise and domain shift. Grad-CAM (when using the accompanying API) is
class attribution, not disease segmentation. No original data images included.

## Rights
The dataset mirror does not declare a license; original competition terms
must be checked by the owner before public weight publication. No new license
is asserted here. See project docs/credits.md for source and asset attribution.
"""
    (Path(directory)/"README.md").write_text(card, encoding="utf-8")


def pin_hub(source, destination, resnet_repo, resnet_rev, dbla_repo, dbla_rev):
    release = validate_release(read_json(source))
    for arch, repo, revision in (("resnet50", resnet_repo, resnet_rev), ("dbla", dbla_repo, dbla_rev)):
        release["models"][arch]["hub"] = {"repo_id": repo, "revision": revision}
    validate_release(release)
    if Path(destination).exists():
        raise FileExistsError(destination)
    write_json(destination, release)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage"); s.add_argument("bundle"); s.add_argument("output"); s.add_argument("--receipt", help="Defaults to the ZIP-adjacent .receipt.json")
    h = sub.add_parser("pin-hub"); h.add_argument("source"); h.add_argument("destination")
    for a in ("resnet", "dbla"):
        h.add_argument(f"--{a}-repo", required=True); h.add_argument(f"--{a}-rev", required=True)
    a = p.parse_args()
    if a.command == "stage":
        receipt = verify_receipt(a.bundle, a.receipt or Path(a.bundle).with_suffix(".receipt.json"))
        audit_path = Path(__file__).resolve().parents[1]/"results/benchmark-v2/audit.json"
        audit = read_json(audit_path)
        if (audit.get("status") != "passed" or audit.get("archive_sha256") != receipt["sha256"]
            or any(audit.get("models", {}).get(arch, {}).get("replay_prediction_matches") != 826 for arch in ARCHS)):
            raise ValueError("This archive is not the independently audited final benchmark")
        stage_bundle(a.bundle, a.output)
        print(f"Verified release staged at {a.output}; no public upload performed.")
    else:
        pin_hub(a.source, a.destination, a.resnet_repo, a.resnet_rev, a.dbla_repo, a.dbla_rev)
