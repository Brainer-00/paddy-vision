"""Stage a minimal Docker Space repository using a verified Hub-pinned descriptor."""
import argparse
import shutil
from pathlib import Path
from .release import ARCHS, read_json, validate_release

def prepare_space(descriptor, output):
    release = validate_release(read_json(descriptor))
    if any("hub" not in release["models"][arch] for arch in ARCHS):
        raise ValueError("Both Hub model repository revisions must be pinned before staging.")
    root = Path(__file__).resolve().parents[1]
    reference = validate_release(read_json(root/"results/benchmark-v2/benchmark.json"))
    comparable = {**release, "models": {a:{k:v for k,v in release["models"][a].items() if k!="hub"} for a in ARCHS}}
    if comparable != reference:
        raise ValueError("Hub-pinned descriptor differs from audited benchmark")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    for name in ("Dockerfile", ".dockerignore"):
        shutil.copyfile(root/name, output/name)
    shutil.copyfile(descriptor, output/"release.json")
    shutil.copyfile(root/"deployment/space-readme.md", output/"README.md")
    for folder, files in {
        "paddy": ("__init__.py", "models.py", "inference.py", "preprocessing.py"),
        "deployment": ("__init__.py", "api.py", "service.py", "release.py", "requirements.txt"),
    }.items():
        (output/folder).mkdir()
        for name in files:
            shutil.copyfile(root/folder/name, output/folder/name)
    shutil.copytree(root/"frontend", output/"frontend", ignore=shutil.ignore_patterns(
        "__pycache__", "node_modules", "dist", "*.pyc", ".env*", "*.keras", "*.zip", ".git", "*.test.js"))
    (output/"docs").mkdir()
    shutil.copyfile(root/"docs/mathematics.md", output/"docs/mathematics.md")
    (output/"results").mkdir()
    shutil.copyfile(root/"results/portable-split.json", output/"results/portable-split.json")
    (output/"results/benchmark-v2").mkdir()
    shutil.copyfile(root/"results/benchmark-v2/benchmark.json", output/"results/benchmark-v2/benchmark.json")
    for arch in ARCHS:
        folder = Path("results/benchmark-v2") / arch
        (output/folder).mkdir()
        for name in ("metrics.json", "head.csv", "finetune.csv"):
            shutil.copyfile(root/folder/name, output/folder/name)
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor")
    parser.add_argument("output")
    args = parser.parse_args()
    print(prepare_space(args.descriptor,args.output))
