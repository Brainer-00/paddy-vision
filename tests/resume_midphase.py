"""Focused interruption test: reload optimizer checkpoint in the same training phase."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from paddy import CLASSES
from training.data import make_manifest
import training.train as training

with tempfile.TemporaryDirectory() as directory:
    p=Path(directory);root=p/'data';rng=np.random.default_rng(7)
    for label in CLASSES:
        folder=root/label;folder.mkdir(parents=True)
        for i in range(3):
            Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(folder/f'{i}.png')
    manifest=p/'split.csv';make_manifest(root,manifest)
    cfg={'seed':42,'image_size':32,'batch_size':4,'head_epochs':2,'fine_tune_epochs':0,'head_lr':0.0001,'fine_tune_lr':0.00001,'unfreeze_layers':5,'patience':3,'preprocessing':'rgb','weights':None}
    run=p/'run';original=training.save_checkpoint
    def interrupt(model,destination,inference_only=False):
        if Path(destination).name=='checkpoint-head-002.keras':
            raise RuntimeError('simulated interrupted second epoch')
        original(model,destination,inference_only)
    try:
        with patch.object(training,'save_checkpoint',interrupt):
            training.train('dbla',root,manifest,cfg,run)
    except RuntimeError as e:
        assert 'simulated interrupted' in str(e)
    state=json.loads((run/'state.json').read_text())
    assert len(state['history'])==1 and state['latest']['epoch']==1
    training.train('dbla',root,manifest,cfg,run,resume=True)
    state=json.loads((run/'state.json').read_text())
    assert state['complete'] and len(state['history'])==2
    print('PASS same-phase optimizer checkpoint recovery',flush=True)
