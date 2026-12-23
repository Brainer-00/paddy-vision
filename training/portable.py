"""Restore the exact audited split using pinned source bytes, not decoder-dependent pixels."""
import argparse
import base64
import csv
import json
import re
import struct
from pathlib import Path
from paddy import CLASSES
from .acquire import filehash

FIELDS = ['path', 'label', 'split', 'sha256_bytes', 'group']
FILENAME = re.compile(r'(train-\d+-of-\d+)-(\d+)\.(?:jpg|png|webp)')


def restore(root, reference, output):
    root, reference, output = map(Path, (root, reference, output))
    ref = json.loads(reference.read_text())
    if output.exists():
        if filehash(output) == ref['manifest_sha256']:
            return output
        raise ValueError(f'Existing manifest differs from the pinned byte-level reference: {output}')
    membership = json.loads((reference.parent/ref['membership_file']).read_text())['shard_row_index_membership']
    ids = base64.b64decode(ref['group_ids_u16le_base64'], validate=True)
    group_ids = struct.unpack('<'+'H'*ref['n_rows'], ids)
    rows=[]
    for label in CLASSES:
        for path in sorted((root/label).glob('*')):
            m=FILENAME.fullmatch(path.name)
            if not m: continue
            shard, index=m[1],int(m[2])
            codes=membership.get(shard,'')
            code=codes[index] if index<len(codes) else '-'
            if code=='-': continue
            rows.append({'path':f'{label}/{path.name}','label':label,
                         'split':{'T':'train','V':'val','E':'test'}[code],
                         'sha256_bytes':filehash(path),'group':group_ids[len(rows)]})
    if len(rows)!=ref['n_rows']:
        raise ValueError(f'Expected {ref["n_rows"]} retained images, got {len(rows)}')
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    if filehash(temp)!=ref['manifest_sha256']:
        temp.unlink()
        raise ValueError('Pinned source bytes, class mapping or manifest order changed; do not train on this dataset.')
    temp.replace(output)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--reference',default='results/portable-split.json')
    p.add_argument('--output',required=True)
    a=p.parse_args();print(restore(a.root,a.reference,a.output))
