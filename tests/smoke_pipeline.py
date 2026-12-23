import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from paddy import CLASSES
from paddy.data import make_manifest
from paddy.train import train
from paddy.evaluate import evaluate
from paddy.compare import compare
from paddy.inference import predict
with tempfile.TemporaryDirectory() as d:
    p=Path(d);root=p/'data';rng=np.random.default_rng(123)
    for label in CLASSES:
        folder=root/label;folder.mkdir(parents=True)
        for i in range(6):
            Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)).save(folder/f'{i}.png')
    manifest=p/'split.csv';make_manifest(root,manifest)
    cfg={'seed':42,'image_size':64,'batch_size':4,'head_epochs':1,'fine_tune_epochs':1,'head_lr':0.0001,'fine_tune_lr':0.00001,'unfreeze_layers':5,'patience':1,'preprocessing':'rgb','weights':None}
    for arch in ('resnet50','dbla'):
        train(arch,root,manifest,cfg,p/arch)
        result=evaluate(root,manifest,p/arch,p/f'eval-{arch}',repeats=2)
        assert result['n_test']>0
        out=predict(p/arch,root/CLASSES[0]/'0.png',p/f'{arch}_cam.npy')
        assert set(out['probabilities'])==set(CLASSES)
        print('PASS',arch,flush=True)
    compare(p/'eval-resnet50',p/'eval-dbla',p/'comparison')
    print('PASS end-to-end train, evaluate, inference, comparison (synthetic data only)',flush=True)
