"""Paired, deterministic Grad-CAM examples from final held-out predictions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from paddy import CLASSES
from .acquire import filehash
from paddy.models import normalize,CAM_LAYERS
from paddy.preprocessing import load_image
from paddy.inference import gradcam


def explain(root,run_dir,evaluation,output):
    root,run_dir,evaluation,output=map(Path,(root,run_dir,evaluation,output))
    pred=[];models=[];metadata=[]
    for arch in ('resnet50','dbla'):
        directory=evaluation/f'eval-{arch}';run=run_dir/arch
        metric=json.loads((directory/'metrics.json').read_text())
        if filehash(run/'best.keras')!=metric['checkpoint_sha256'] or filehash(directory/'predictions.csv')!=metric['predictions_sha256']:
            raise ValueError('Checkpoint or prediction artifact changed.')
        with (directory/'predictions.csv').open() as f:pred.append(list(csv.DictReader(f)))
        models.append(tf.keras.models.load_model(run/'best.keras',compile=False))
        metadata.append(json.loads((run/'metadata.json').read_text()))
    if [(r['path'],r['true']) for r in pred[0]]!=[(r['path'],r['true']) for r in pred[1]]:
        raise ValueError('Prediction order mismatch')
    categories={}
    for a,b in zip(*pred):
        flags=(a['predicted']==a['true'],b['predicted']==b['true'])
        categories.setdefault(flags,(a,b))
    output.mkdir(parents=True,exist_ok=True);records=[]
    for flags,(a,b) in categories.items():
        fig,axes=plt.subplots(1,3,figsize=(10,4),layout='constrained')
        cfg=metadata[0]['config'];rgb=load_image(root/a['path'],cfg['image_size'],'rgb')
        axes[0].imshow(rgb);axes[0].set_title('Input / true: '+a['true'])
        for ax,model,meta,r in zip(axes[1:],models,metadata,(a,b)):
            arch=meta['architecture'];cfg=meta['config']
            pixels=load_image(root/r['path'],cfg['image_size'],cfg['preprocessing'])
            x=normalize(tf.convert_to_tensor(pixels[None],tf.float32),arch)
            heat=gradcam(model,x,CAM_LAYERS[arch],CLASSES.index(r['predicted']))
            heat=np.array(Image.fromarray(heat.astype(np.float32)).resize((rgb.shape[1],rgb.shape[0]),Image.Resampling.BILINEAR))
            ax.imshow(rgb);ax.imshow(heat,cmap='jet',alpha=.38,vmin=0,vmax=1)
            ax.set_title(f'{arch}\n{r["predicted"]} ({float(r[r["predicted"]]):.1%})')
        for ax in axes:ax.axis('off')
        tag=f'resnet-{int(flags[0])}_dbla-{int(flags[1])}'
        fig.savefig(output/f'{tag}.png',dpi=150);plt.close(fig)
        records.append({'category':tag,'path':a['path'],'true':a['true'],'resnet50':a['predicted'],'dbla':b['predicted'],'selection':'first ordered held-out example in category'})
    (output/'examples.json').write_text(json.dumps(records,indent=2)+'\n')
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','run-dir','evaluation','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();explain(a.root,a.run_dir,a.evaluation,a.output)
