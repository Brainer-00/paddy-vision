"""Synthetic integration check; never use its metrics as research results."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from PIL import Image
from paddy import CLASSES
from training.data import make_manifest
import training.train as training
from training.evaluate import evaluate
from training.compare import compare
from paddy.inference import predict
from training.plots import plots
from training.export import export
from training.error_analysis import explain

with tempfile.TemporaryDirectory() as d:
    p=Path(d);root=p/'data';rng=np.random.default_rng(123)
    for label in CLASSES:
        folder=root/label;folder.mkdir(parents=True)
        for i in range(6):
            Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)).save(folder/f'{i}.png')
    manifest=p/'split.csv';make_manifest(root,manifest)
    cfg={'seed':42,'image_size':64,'batch_size':4,'head_epochs':1,'fine_tune_epochs':1,'head_lr':0.0001,'fine_tune_lr':0.00001,'unfreeze_layers':5,'patience':1,'preprocessing':'rgb','weights':None}
    run_root=p/'runs';evaluation=p/'evaluation'
    for arch in ('resnet50','dbla'):
        outdir=run_root/arch
        if arch=='dbla':
            original=training.save_checkpoint
            def fail_once(model,destination,inference_only=False):
                if Path(destination).name.startswith('checkpoint-finetune'):
                    raise RuntimeError('intentional interrupted checkpoint')
                return original(model,destination,inference_only)
            try:
                with patch.object(training,'save_checkpoint',fail_once):
                    training.train(arch,root,manifest,cfg,outdir)
            except RuntimeError as error:
                assert 'intentional interrupted checkpoint' in str(error)
            assert len(json.loads((outdir/'state.json').read_text())['history'])==1
            training.train(arch,root,manifest,cfg,outdir,resume=True)
        else:training.train(arch,root,manifest,cfg,outdir)
        training.train(arch,root,manifest,cfg,outdir,resume=True)
        result=evaluate(root,manifest,outdir,evaluation/f'eval-{arch}',repeats=2)
        assert result['n_test']>0
        assert evaluate(root,manifest,outdir,evaluation/f'eval-{arch}',repeats=2,resume=True)==result
        out=predict(outdir,root/CLASSES[0]/'0.png',p/f'{arch}_cam.npy')
        assert set(out['probabilities'])==set(CLASSES)
        print('PASS',arch,flush=True)
    compare(evaluation/'eval-resnet50',evaluation/'eval-dbla',evaluation/'comparison',draws=50)
    plots(evaluation/'eval-resnet50',evaluation/'eval-dbla',evaluation/'figures',run_root/'resnet50',run_root/'dbla')
    explain(root,run_root,evaluation,evaluation/'gradcam')
    receipt=export(run_root,evaluation,manifest,evaluation/'bundle.zip')
    assert receipt['bytes']>0
    print('PASS end-to-end training, interrupted resume, evaluation, plots, explanations, export (synthetic data only)',flush=True)
