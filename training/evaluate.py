"""Evaluate frozen checkpoints on an identical ordered test manifest."""
import argparse
import hashlib
import json
import platform
import time
import csv
import os
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss, balanced_accuracy_score, roc_auc_score
from paddy import CLASSES
from .data import read_manifest
from .acquire import filehash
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


def calibration(labels, probs, bins=15):
    confidence=probs.max(axis=1); correct=probs.argmax(axis=1)==labels
    entries=[]; ece=0.
    for i in range(bins):
        low,high=i/bins,(i+1)/bins
        selected=(confidence>=low)&((confidence<high) if i+1<bins else (confidence<=high))
        n=int(selected.sum())
        if n:
            acc=float(correct[selected].mean());conf=float(confidence[selected].mean())
            ece+=n/len(labels)*abs(acc-conf)
        else:acc=conf=None
        entries.append({'lower':low,'upper':high,'count':n,'accuracy':acc,'confidence':conf})
    return float(ece),entries


def evaluate(root,manifest,run,output,repeats=50,resume=False):
    run,output=Path(run),Path(output)
    meta=json.loads((run/'metadata.json').read_text())
    digest=filehash(manifest); checkpoint_hash=filehash(run/'best.keras')
    state=json.loads((run/'state.json').read_text())
    if not state['complete'] or checkpoint_hash!=state['export_sha256']:
        raise ValueError('Training must complete with an intact checkpoint before evaluation.')
    if meta['manifest_sha256']!=digest or meta['classes']!=list(CLASSES):
        raise ValueError('Manifest or class mapping differs from training.')
    if output.exists():
        old=json.loads((output/'metrics.json').read_text())
        if resume and old['manifest_sha256']==digest and old['checkpoint_sha256']==checkpoint_hash and filehash(output/'predictions.csv')==old['predictions_sha256']:
            print(f'Already evaluated: {output}',flush=True);return old
        raise FileExistsError(output)
    rows=read_manifest(root,manifest,verify=True)
    config,arch=meta['config'],meta['architecture']
    # CPU for all final predictions and timing; hardware and normalization are recorded.
    with tf.device('/CPU:0'):
        model=tf.keras.models.load_model(run/'best.keras',compile=False)
        ds=dataset(rows,root,'test',config,arch)
        probs,labels,samples=[],[],[]
        for x,y in ds:
            probs.extend(model(x,training=False).numpy()); labels.extend(y.numpy())
            if len(samples)<repeats:
                samples.extend(list(x.numpy()[:repeats-len(samples)]))
        probs,labels=np.asarray(probs),np.asarray(labels)
        if probs.shape!=(len(labels),len(CLASSES)) or not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1,atol=1e-5):
            raise ValueError('Invalid model output')
        pred=probs.argmax(axis=1)
        @tf.function(reduce_retracing=True)
        def forward(x):return model(x,training=False)
        inputs=[tf.convert_to_tensor(x[None]) for x in samples]
        for i in range(10):forward(inputs[i%len(inputs)]).numpy()
        times=[]
        for i in range(repeats):
            x=inputs[i%len(inputs)]
            begin=time.perf_counter_ns();forward(x).numpy();times.append((time.perf_counter_ns()-begin)/1e6)
    report=classification_report(labels,pred,labels=list(range(len(CLASSES))),target_names=CLASSES,output_dict=True,zero_division=0)
    ece,bins=calibration(labels,probs)
    onehot=np.eye(len(CLASSES))[labels]
    processor=platform.processor()
    if Path('/proc/cpuinfo').exists():
        processor=next((line.split(':',1)[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),processor)
    macs=estimate_macs(model)
    result={'architecture':arch,'manifest_sha256':digest,'checkpoint_sha256':checkpoint_hash,'config':config,'n_test':len(labels),
            'accuracy':float(accuracy_score(labels,pred)),'balanced_accuracy':float(balanced_accuracy_score(labels,pred)),
            'macro_f1':report['macro avg']['f1-score'],'macro_precision':report['macro avg']['precision'],'macro_recall':report['macro avg']['recall'],
            'log_loss':float(log_loss(labels,probs,labels=list(range(len(CLASSES))))),
            'macro_ovr_auc':float(roc_auc_score(labels,probs,multi_class='ovr',average='macro')),
            'multiclass_brier':float(np.mean(np.sum((probs-onehot)**2,axis=1))),'ece_15_bins':ece,'calibration_bins':bins,
            'class_report':report,'confusion_matrix':confusion_matrix(labels,pred,labels=list(range(len(CLASSES)))).tolist(),
            'parameters':model.count_params(),'estimated_conv_dense_macs':macs,'estimated_conv_dense_flops':2*macs,
            'model_file_bytes':(run/'best.keras').stat().st_size,
            'best_validation':state['best'],'training_seconds':sum(r['seconds'] for r in state['history']),
            'latency_ms':{'median':float(np.median(times)),'p95':float(np.percentile(times,95)),'repeats':repeats,'samples':times},
            'benchmark':{'device':'CPU:0','batch_size':1,'warmups':10,'repeats':repeats,'scope':'traced forward pass; excludes decoding and preprocessing','platform':platform.platform(),'processor':processor,'tensorflow':tf.__version__,
                         'intra_op_threads':tf.config.threading.get_intra_op_parallelism_threads(),'inter_op_threads':tf.config.threading.get_inter_op_parallelism_threads(),'configured_intra_threads':os.environ.get('TF_NUM_INTRAOP_THREADS'),'configured_inter_threads':os.environ.get('TF_NUM_INTEROP_THREADS')}}
    tmp=output.with_name(output.name+'.partial')
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    test_rows=[r for r in rows if r['split']=='test']
    if len(test_rows)!=len(labels):raise ValueError('Test row/prediction mismatch')
    with (tmp/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','group','true','predicted',*CLASSES])
        for r,y,p,pr in zip(test_rows,labels,pred,probs):
            if r['label']!=CLASSES[y]:raise ValueError('Prediction order changed')
            w.writerow([r['path'],r['group'],CLASSES[y],CLASSES[p],*map(float,pr)])
    result['predictions_sha256']=filehash(tmp/'predictions.csv')
    (tmp/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,output)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','manifest','run','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--repeats',type=int,default=50)
    a=p.parse_args()
    if a.repeats<1:p.error('--repeats must be positive')
    result=evaluate(a.root,a.manifest,a.run,a.output,a.repeats,a.resume)
    print(json.dumps({k:result[k] for k in ('architecture','accuracy','macro_f1','latency_ms','model_file_bytes')},indent=2))
