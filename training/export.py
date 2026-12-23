"""Create a compact verified deployment/evidence bundle from completed runs."""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from paddy import CLASSES
from .acquire import filehash


def export(run_dir,evaluation,manifest,output):
    run_dir,evaluation,manifest,output=map(Path,(run_dir,evaluation,manifest,output))
    comparison=json.loads((evaluation/'comparison'/'comparison.json').read_text())
    digest=filehash(manifest)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        stage=Path(scratch); models=stage/'models';models.mkdir()
        evidence=stage/'evidence';evidence.mkdir()
        shutil.copyfile(manifest,evidence/'manifest.csv')
        for arch in ('resnet50','dbla'):
            source=run_dir/arch; state=json.loads((source/'state.json').read_text());meta=json.loads((source/'metadata.json').read_text())
            measurement=next(m for m in (comparison['a'],comparison['b']) if m['architecture']==arch)
            digest_model=filehash(source/'best.keras')
            if not state['complete'] or state['export_sha256']!=digest_model or measurement['checkpoint_sha256']!=digest_model or meta['manifest_sha256']!=digest or measurement['manifest_sha256']!=digest:
                raise ValueError(f'Unverified model/metric identity for {arch}.')
            measured_dir=evaluation/f'eval-{arch}'
            if json.loads((measured_dir/'metrics.json').read_text())!=measurement or filehash(measured_dir/'predictions.csv')!=measurement['predictions_sha256']:
                raise ValueError(f'Changed evaluation artifacts for {arch}')
            dst=models/arch;dst.mkdir()
            shutil.copyfile(source/'best.keras',dst/'model.keras')
            shutil.copyfile(source/'metadata.json',dst/'metadata.json')
            card=f"""# Paddy Vision — {arch}

Four-class rice leaf classification (research prototype).

The architecture was derived from an IEEE Access paper; see the repository's docs/papers.md for citations. The checkpoint was trained on the pinned Paddy Doctor subset with a common held-out test manifest. It predicts only the four trained classes, not a confirmed diagnosis or unknown diseases.

Class order: {', '.join(CLASSES)}.

Input: RGB, EXIF orientation corrected, resized to {meta['config']['image_size']} × {meta['config']['image_size']}. Preprocessing: {meta['config']['preprocessing']}; apply the architecture-specific normalization implemented in paddy/models.py before inference.

Measured held-out accuracy: {measurement['accuracy']:.4f}; macro F1: {measurement['macro_f1']:.4f}; test images: {measurement['n_test']}. Test split SHA-256: {digest}. Checkpoint SHA-256: {digest_model}.

Limitations: this is a four-class research benchmark using one dataset; field conditions, other diseases and geographic distribution shifts are not validated. Do not infer clinical or agronomic certainty from confidence scores. Review original dataset terms before distributing derived artifacts.
"""
            (dst/'README.md').write_text(card,encoding='utf-8')
            (dst/'classes.json').write_text(json.dumps(list(CLASSES),indent=2))
            run_evidence=evidence/arch;run_evidence.mkdir()
            for p in source.glob('*.csv'):shutil.copyfile(p,run_evidence/p.name)
            for p in source.glob('*summary.txt'):shutil.copyfile(p,run_evidence/p.name)
            shutil.copyfile(source/'state.json',run_evidence/'training-state.json')
            for fname in ('metrics.json','predictions.csv'):
                shutil.copyfile(evaluation/f'eval-{arch}'/fname,run_evidence/fname)
        for name in ('comparison','figures','gradcam'):
            if (evaluation/name).is_dir():shutil.copytree(evaluation/name,evidence/name)
        for path in (run_dir/'preflight.json',run_dir/'source-revision.txt'):
            if path.exists():shutil.copyfile(path,evidence/path.name)
        checksums={str(p.relative_to(stage)):filehash(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        (stage/'SHA256SUMS.json').write_text(json.dumps(checksums,indent=2))
        # Use an independent temp file rather than putting archive inside archived tree.
        with tempfile.NamedTemporaryFile(suffix='.zip') as f:
            with zipfile.ZipFile(f.name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
                for p in sorted(stage.rglob('*')):
                    if p.is_file():archive.write(p,p.relative_to(stage))
            with zipfile.ZipFile(f.name) as archive:
                if archive.testzip() is not None:raise ValueError('Export zip CRC check failed.')
            temp=output.with_name(output.name+'.part');shutil.copyfile(f.name,temp);temp.replace(output)
    receipt={'file':output.name,'sha256':filehash(output),'bytes':output.stat().st_size}
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir','evaluation','manifest','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(export(a.run_dir,a.evaluation,a.manifest,a.output),indent=2))
