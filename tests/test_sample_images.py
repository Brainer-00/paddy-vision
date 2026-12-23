import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from training.sample_images import extract


class SampleImageTests(unittest.TestCase):
    def test_verified_extraction_and_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "raw"
            root.mkdir()
            samples = base / "samples.csv"
            manifest = base / "membership.csv"
            rows, members = [], []
            for i in range(8):
                name = f"{i}.jpg"
                data = f"sample {i}".encode()
                (root / name).write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                rows.append(dict(filename=name, original_path=name, true_label="healthy",
                                 sha256=digest, group=str(i)))
                members.append(dict(path=name, label="healthy", split="test",
                                    sha256_bytes=digest, group=str(i)))
            for path, table in ((samples, rows), (manifest, members)):
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=table[0])
                    writer.writeheader()
                    writer.writerows(table)
            output = base / "output"
            self.assertEqual(extract(root, manifest, output, samples), 8)
            self.assertEqual(extract(root, manifest, output, samples), 8)
            (root / "7.jpg").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                extract(root, manifest, base / "bad", samples)
            self.assertFalse((base / "bad").exists())
