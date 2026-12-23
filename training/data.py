"""Create an immutable, auditable split from canonical class directories."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from paddy import CLASSES

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def fingerprint(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        exact = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        small = image.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
        dhash = 0
        for y in range(8):
            for x in range(8):
                dhash = (dhash << 1) | (pixels[y*9+x] > pixels[y*9+x+1])
        return exact, dhash


def make_manifest(root, output, seed=42, distance=3, exclusions=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite frozen manifest: {output}')
    records, seen, duplicates = [], {}, []
    excluded = exclusions or {}
    missing = set(excluded)
    for label in CLASSES:
        folder = root / label
        if not folder.is_dir():
            raise ValueError(f'Missing class directory: {folder}')
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in excluded:
                missing.discard(rel)
                continue
            exact, dhash = fingerprint(path)
            if exact in seen:
                previous = seen[exact]
                if previous['label'] != label:
                    raise ValueError(f'Identical image has conflicting labels: {rel}, {previous["path"]}')
                duplicates.append({'removed': rel, 'kept': previous['path']})
                continue
            record = {'path': rel, 'label': label, 'sha256_pixels': exact, 'dhash': dhash}
            seen[exact] = record
            records.append(record)
    if missing:
        raise ValueError(f'Exclusion paths not found: {sorted(missing)}')
    # Conservative transitive grouping prevents similar images spanning splits.
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    conflicts = []
    for i, a in enumerate(records):
        for j in range(i):
            b = records[j]
            if (a['dhash'] ^ b['dhash']).bit_count() <= distance:
                if a['label'] != b['label']:
                    conflicts.append([a['path'], b['path']])
                else:
                    parent[find(i)] = find(j)
    if conflicts:
        review = output.with_suffix('.conflicts.json')
        review.parent.mkdir(parents=True, exist_ok=True)
        review.write_text(json.dumps(conflicts, indent=2))
        raise ValueError(f'Review cross-label near-duplicates in {review} before splitting.')
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[find(i)].append(record)
    rng = random.Random(seed)
    for label in CLASSES:
        items = [g for g in groups.values() if g[0]['label'] == label]
        if len(items) < 3:
            raise ValueError(f'Need at least 3 independent image groups for {label}')
        rng.shuffle(items)
        # Assign whole groups to approximately 70/15/15 by image count.
        total = sum(map(len, items))
        targets = [0.7*total, 0.15*total, 0.15*total]
        counts = [0, 0, 0]
        for k, group in enumerate(items):
            empty = [i for i, count in enumerate(counts) if count == 0]
            i = empty[0] if len(items)-k == len(empty) else max(range(3), key=lambda i: targets[i]-counts[i])
            for row in group:
                row['split'] = ('train', 'val', 'test')[i]
                row['group'] = group[0]['sha256_pixels']
            counts[i] += len(group)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['path', 'label', 'split', 'sha256_pixels', 'dhash', 'group']
    with output.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    audit = {'seed': seed, 'dhash_distance': distance, 'duplicates_removed': duplicates, 'excluded': excluded,
             'counts': {split: dict(Counter(r['label'] for r in records if r['split']==split)) for split in ('train','val','test')}}
    output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2))
    return audit


def read_manifest(root, manifest, verify=False):
    root = Path(root).resolve()
    with Path(manifest).open(newline='') as f:
        rows = list(csv.DictReader(f))
    groups, hashes, paths = {}, set(), set()
    from .acquire import filehash
    for r in rows:
        p = (root / r['path']).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise ValueError(f'Invalid image path: {p}')
        if r['label'] not in CLASSES or r['split'] not in ('train','val','test'):
            raise ValueError('Invalid label or split')
        identity = r.get('sha256_bytes') or r.get('sha256_pixels')
        if not identity or r['path'] in paths or identity in hashes:
            raise ValueError('Duplicate manifest row or image')
        paths.add(r['path']); hashes.add(identity)
        if groups.setdefault(r['group'], r['split']) != r['split']:
            raise ValueError('Duplicate group crosses splits')
        if verify and (filehash(p) if r.get('sha256_bytes') else fingerprint(p)[0]) != identity:
            raise ValueError(f'Image changed after split: {p}')
    for split in ('train','val','test'):
        if {r['label'] for r in rows if r['split']==split} != set(CLASSES):
            raise ValueError(f'{split} lacks a class')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--distance', type=int, default=3, choices=range(0,9))
    p.add_argument('--exclusions', help='JSON mapping of image paths to documented reasons')
    a = p.parse_args()
    exclusions=json.loads(Path(a.exclusions).read_text()) if a.exclusions else None
    print(json.dumps(make_manifest(a.root, a.output, a.seed, a.distance, exclusions), indent=2))
