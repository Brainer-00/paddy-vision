"""Recreate the eight demonstration specimens from the pinned local dataset."""
import argparse
import csv
import hashlib
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "examples" / "expected-predictions.csv"


def extract(root, manifest, output, samples=SAMPLES):
    root, output = Path(root).resolve(), Path(output)
    with Path(manifest).open(newline="", encoding="utf-8") as f:
        membership = {r["path"]: r for r in csv.DictReader(f)}
    with Path(samples).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 8 or len({r["filename"] for r in rows}) != 8:
        raise ValueError("Expected eight distinct demonstration specimens")
    verified = []
    for row in rows:
        name, relative = row["filename"], row["original_path"]
        source = (root / relative).resolve()
        if not source.is_relative_to(root) or Path(name).name != name or not name.endswith(".jpg"):
            raise ValueError("Invalid specimen path")
        member = membership.get(relative, {})
        if (member.get("split"), member.get("label"), member.get("sha256_bytes"), member.get("group")) != (
            "test", row["true_label"], row["sha256"], row["group"]
        ):
            raise ValueError(f"Specimen not in frozen test membership: {relative}")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {relative}")
        destination = output / name
        if destination.exists() and destination.read_bytes() != data:
            raise FileExistsError(destination)
        verified.append((destination, data))
    output.mkdir(parents=True, exist_ok=True)
    for destination, data in verified:
        if not destination.exists():
            with destination.open("xb") as f:
                f.write(data)
    return len(verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="examples/images")
    args = parser.parse_args()
    print(f"Verified and copied {extract(args.root, args.manifest, args.output)} held-out specimens.")
