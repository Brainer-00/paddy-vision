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
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    for name in ("Dockerfile", ".dockerignore"):
        shutil.copyfile(root/name, output/name)
    shutil.copyfile(descriptor, output/"release.json")
    shutil.copyfile(root/"deployment/space-readme.md", output/"README.md")
    for name in ("paddy", "deployment", "frontend"):
        shutil.copytree(root/name, output/name, ignore=shutil.ignore_patterns(
            "__pycache__", "node_modules", "dist", "*.pyc", ".env*", "*.keras", "*.zip", ".git"))
    (output/"results").mkdir()
    shutil.copyfile(root/"results/portable-split.json", output/"results/portable-split.json")
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor")
    parser.add_argument("output")
    args = parser.parse_args()
    print(prepare_space(args.descriptor,args.output))
