"""Evaluate frozen checkpoints on an identical ordered test manifest."""
import argparse
import hashlib
import json
import platform
import time
import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from . import CLASSES
from .data import read_manifest
from .pipeline import dataset


def estimate_macs(model):
    """Conv/Dense arithmetic only; excludes activations, pooling, BN and memory traffic."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            h,w,c = map(int,layer.output.shape[1:])
            kh,kw = layer.kernel_size
            total += h*w*c*kh*kw
        elif isinstance(layer, tf.keras.layers.Conv2D):
            h,w,c = map(int,layer.output.shape[1:])
            kh,kw = layer.kernel_size
            total += h*w*c*kh*kw*int(layer.input.shape[-1])//layer.groups
        elif isinstance(layer, tf.keras.layers.Dense):
            total += int(layer.input.shape[-1])*layer.units
    return total


def evaluate(root, manifest, run, output, repeats=50):
    run, output = Path(run), Path(output)
    meta = json.loads((run/'metadata.json').read_text())
    digest = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    if meta['manifest_sha256'] != digest:
        raise ValueError('Manifest differs from training run')
    if meta['classes'] != list(CLASSES):
        raise ValueError('Class mapping differs')
    rows = read_manifest(root, manifest, verify=True)
    config, arch = meta['config'], meta['architecture']
    # CPU is the default deployment-oriented benchmark target.
    with tf.device('/CPU:0'):
        model = tf.keras.models.load_model(run/'best.keras', compile=False)
        ds = dataset(rows, root, 'test', config, arch)
        probs, labels = [], []
        for x,y in ds:
            probs.extend(model(x, training=False).numpy())
            labels.extend(y.numpy())
        probs, labels = np.asarray(probs), np.asarray(labels)
        pred = probs.argmax(axis=1)
        x = next(iter(ds))[0][:1]
        for _ in range(10):
            model(x, training=False).numpy()
        times = []
        for _ in range(repeats):
            begin = time.perf_counter()
            model(x, training=False).numpy()
            times.append((time.perf_counter()-begin)*1000)
    report = classification_report(labels,pred,labels=list(range(len(CLASSES))),target_names=CLASSES,output_dict=True,zero_division=0)
    result = {'architecture':arch,'manifest_sha256':digest,'config':config,'n_test':len(labels),
              'accuracy':float(accuracy_score(labels,pred)), 'macro_f1':report['macro avg']['f1-score'],
              'macro_precision':report['macro avg']['precision'],'macro_recall':report['macro avg']['recall'],
              'log_loss':float(log_loss(labels,probs,labels=list(range(len(CLASSES))))),
              'class_report':report,'confusion_matrix':confusion_matrix(labels,pred,labels=list(range(len(CLASSES)))).tolist(),
              'parameters':model.count_params(),'estimated_conv_dense_macs':estimate_macs(model),'estimated_conv_dense_flops':2*estimate_macs(model),'model_file_bytes':(run/'best.keras').stat().st_size,
              'latency_ms':{'median':float(np.median(times)),'p95':float(np.percentile(times,95)), 'repeats':repeats},
              'benchmark':{'device':'CPU:0','batch_size':1,'warmups':10,'scope':'forward pass only','platform':platform.platform(),'processor':platform.processor(),'tensorflow':tf.__version__}}
    output.mkdir(parents=True,exist_ok=False)
    (output/'metrics.json').write_text(json.dumps(result,indent=2))
    test_rows = [r for r in rows if r['split']=='test']
    with (output/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','true','predicted',*CLASSES])
        for r,y,p,pr in zip(test_rows,labels,pred,probs):
            w.writerow([r['path'],CLASSES[y],CLASSES[p],*map(float,pr)])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','manifest','run','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args()
    print(json.dumps(evaluate(a.root,a.manifest,a.run,a.output),indent=2))
