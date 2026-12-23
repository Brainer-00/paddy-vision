"""Import the four shared classes from a pinned public Paddy Doctor mirror."""
import argparse
import csv
import hashlib
import io
import json
import time
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
from paddy import CLASSES

REPO = 'Project-AgML/paddy_disease_classification'
REVISION = 'e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33'
SHARDS = tuple(f'data/train-{i:05d}-of-00002.parquet' for i in range(2))
EXPECTED_HASHES = ('7ff6eae00a1981b6ba78c429b015af77bdcc3e3334a65fab9f5b506253cb89cd', '7dee37a3fe7def24ff48b9bc5c9b71cd285e2bffc8998b083921c397a61f100f')
LABELS = {3:'leaf_blast',4:'brown_spot',8:'healthy',9:'tungro'}
EXPECTED = {'leaf_blast':1738,'brown_spot':965,'healthy':1764,'tungro':1088}


def filehash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def download(cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    files=[]
    for shard,expected in zip(SHARDS,EXPECTED_HASHES):
        path=cache/Path(shard).name
        if path.exists() and filehash(path)!=expected:
            raise ValueError(f'Cached shard has wrong checksum: {path}. Remove that invalid file and retry.')
        if not path.exists():
            url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{shard}'
            temp=path.with_suffix('.part')
            for attempt in range(3):
                try:
                    print(f'Downloading {shard} (attempt {attempt+1}/3)',flush=True)
                    with urlopen(url,timeout=60) as response,temp.open('wb') as out:
                        for block in iter(lambda:response.read(1<<20),b''):out.write(block)
                    if filehash(temp)!=expected:raise ValueError('Downloaded shard SHA-256 mismatch')
                    temp.replace(path);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2**attempt)
        files.append(path)
    return files


def extract(files, root, expected=EXPECTED):
    import pyarrow.parquet as pq
    root=Path(root)
    if root.exists():
        raise FileExistsError(f'Output exists: {root}; do not overwrite data')
    final_root=root
    root=final_root.with_name(final_root.name+'.partial')
    if root.exists():shutil.rmtree(root)
    root.mkdir(parents=True)
    for label in CLASSES:
        (root/label).mkdir()
    counts=Counter()
    provenance=[]
    for shard in files:
        shard=Path(shard)
        digest=filehash(shard)
        row=0
        for batch in pq.ParquetFile(shard).iter_batches(columns=['image','label'],batch_size=64):
            for item in batch.to_pylist():
                label=LABELS.get(item['label'])
                if label:
                    payload=item['image']['bytes']
                    with Image.open(io.BytesIO(payload)) as img:
                        ext={'JPEG':'.jpg','PNG':'.png','WEBP':'.webp'}.get(img.format)
                        if not ext: raise ValueError(f'Unexpected image format {img.format}')
                        img.verify()
                    name=f'{shard.stem}-{row:05d}{ext}'
                    path=root/label/name
                    path.write_bytes(payload)
                    counts[label]+=1
                    provenance.append({'path':path.relative_to(root).as_posix(),'source_name':item['image'].get('path'),'label':label,'source_label_id':item['label'],'shard':shard.name,'row':row,'shard_sha256':digest})
                row+=1
    if dict(counts)!=expected:
        raise ValueError(f'Unexpected stock class counts: {dict(counts)} vs {expected}. Review partial export before use.')
    with (root.parent/'provenance.csv.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(provenance[0]));w.writeheader();w.writerows(provenance)
    (root.parent/'dataset-source.json.tmp').write_text(json.dumps({'repo':REPO,'revision':REVISION,'counts':dict(counts),'shards':[{ 'name':Path(f).name,'sha256':filehash(f)} for f in files]},indent=2))
    (root.parent/'provenance.csv.tmp').replace(root.parent/'provenance.csv')
    (root.parent/'dataset-source.json.tmp').replace(root.parent/'dataset-source.json')
    root.replace(final_root)
    return dict(counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',default='data/downloads');p.add_argument('--root',default='data/raw')
    p.add_argument('--local-shards',nargs=2,help='Two already downloaded parquet files in order')
    a=p.parse_args()
    files=a.local_shards or download(a.cache)
    for file, expected_hash in zip(files, EXPECTED_HASHES):
        if filehash(file)!=expected_hash:
            raise ValueError(f'Shard SHA-256 mismatch: {file}. Check revision or remove corrupt cached file.')
    print(json.dumps(extract(files,a.root),indent=2))
