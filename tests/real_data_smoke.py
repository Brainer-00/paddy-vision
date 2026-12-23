import json, csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from paddy import CLASSES
from paddy.models import build,normalize
from paddy.preprocessing import load_image
tf.keras.utils.set_random_seed(42)
root=Path('data/raw')
rows=list(csv.DictReader(open('data/split.csv')))
samples=[next(r for r in rows if r['label']==label and r['split']=='train') for label in CLASSES]
rgb=np.stack([load_image(root/r['path'],224) for r in samples]).astype('float32')
labels=tf.range(4)
report={}
for arch in ['resnet50','dbla']:
    tf.keras.backend.clear_session()
    model=build(arch,'imagenet',224)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy')
    x=normalize(tf.constant(rgb),arch)
    y=model(x,training=False).numpy()
    assert y.shape==(4,4) and np.isfinite(y).all()
    result=model.train_on_batch(x,labels)
    assert np.isfinite(result)
    report[arch]={'input_size':224,'source':'four real training images, one per class','pretrained_backbone':'imagenet','one_optimizer_step':'passed','checkpoint_retained':False}
    print('PASS real training step:',arch,flush=True)
Path('results/real-data-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
