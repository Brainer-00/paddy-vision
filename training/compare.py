"""Compare paired predictions; use cluster bootstrap to respect detected image groups."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from paddy import CLASSES
from .acquire import filehash


def metric_from_cm(cm):
    tp=np.diag(cm); denom=cm.sum(axis=0)+cm.sum(axis=1)
    f1=np.divide(2*tp,denom,out=np.zeros(len(tp),dtype=float),where=denom!=0).mean()
    return np.array([tp.sum()/cm.sum(),f1])


def cluster_bootstrap(pa,pb,draws=2000,seed=2026):
    """Stratified, paired resampling of all images in each detected same-class group."""
    groups={}
    for a,b in zip(pa,pb):
        key=(a['true'],a['group'])
        matrices=groups.setdefault(key,np.zeros((2,len(CLASSES),len(CLASSES)),dtype=np.int64))
        i=CLASSES.index(a['true'])
        matrices[0,i,CLASSES.index(a['predicted'])]+=1
        matrices[1,i,CLASSES.index(b['predicted'])]+=1
    strata=[np.stack([v for (label,_),v in groups.items() if label==c]) for c in CLASSES]
    rng=np.random.default_rng(seed); values=[]
    for _ in range(draws):
        matrices=sum(s[rng.integers(0,len(s),size=len(s))].sum(axis=0) for s in strata)
        ma,mb=map(metric_from_cm,matrices)
        values.append(np.stack([ma,mb,ma-mb]))
    values=np.asarray(values)
    limits=np.percentile(values,[2.5,97.5],axis=0)
    return {'draws':draws,'seed':seed,'n_groups':len(groups),
            'method':'paired class-stratified detected-image-group percentile bootstrap (95%)',
            **{model:{metric:[float(limits[0,i,j]),float(limits[1,i,j])] for j,metric in enumerate(('accuracy','macro_f1'))}
               for i,model in enumerate(('a','b','a_minus_b'))}}


def compare(a,b,output,draws=2000):
    a,b,output=map(Path,(a,b,output))
    ma,mb=[json.loads((p/'metrics.json').read_text()) for p in (a,b)]
    for field in ('manifest_sha256','config','n_test','benchmark'):
        if ma[field]!=mb[field]:raise ValueError(f'Mismatched comparison field: {field}. Evaluate both on the same runtime and CPU settings.')
    if {ma['architecture'],mb['architecture']}!={'resnet50','dbla'}:raise ValueError('Expected one result per architecture.')
    predictions=[]
    for p,m in ((a,ma),(b,mb)):
        file=p/'predictions.csv'
        if filehash(file)!=m['predictions_sha256']:raise ValueError('Prediction artifact changed.')
        with file.open() as f: predictions.append(list(csv.DictReader(f)))
    pa,pb=predictions
    if len(pa)!=ma['n_test'] or [(r['path'],r['group'],r['true']) for r in pa]!=[(r['path'],r['group'],r['true']) for r in pb]:
        raise ValueError('Prediction order, groups or labels differ.')
    ca=np.array([r['true']==r['predicted'] for r in pa]);cb=np.array([r['true']==r['predicted'] for r in pb])
    a_only=int(np.sum(ca&~cb));b_only=int(np.sum(cb&~ca))
    p=float(binomtest(a_only,a_only+b_only,0.5).pvalue) if a_only+b_only else 1.0
    result={'a':ma,'b':mb,'paired':{'a_only_correct':a_only,'b_only_correct':b_only,
            'mcnemar_exact_p_exploratory':p,'accuracy_difference_a_minus_b':float(ca.mean()-cb.mean()),
            'cluster_bootstrap':cluster_bootstrap(pa,pb,draws)}}
    output.mkdir(parents=True,exist_ok=True)
    (output/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Held-out benchmark','',f"| Metric | {ma['architecture']} | {mb['architecture']} |",'|---|---:|---:|']
    for label,key in [('Accuracy','accuracy'),('Macro F1','macro_f1'),('Macro precision','macro_precision'),('Macro recall','macro_recall'),('Balanced accuracy','balanced_accuracy'),('Macro OvR ROC AUC','macro_ovr_auc'),('Log loss','log_loss'),('Brier score','multiclass_brier'),('Expected calibration error','ece_15_bins'),('Parameters','parameters'),('Estimated Conv/Dense FLOPs','estimated_conv_dense_flops'),('Checkpoint bytes','model_file_bytes'),('Training time (seconds, excludes checkpoint I/O)','training_seconds')]:
        lines.append(f'| {label} | {ma[key]:.6g} | {mb[key]:.6g} |')
    for stat in ('median','p95'):
        lines.append(f"| {stat} CPU forward latency (ms) | {ma['latency_ms'][stat]:.3f} | {mb['latency_ms'][stat]:.3f} |")
    ci=result['paired']['cluster_bootstrap']['a_minus_b']
    lines.extend(['',f"Paired group-bootstrap 95% interval for accuracy difference A−B: {ci['accuracy'][0]:.4f} to {ci['accuracy'][1]:.4f}.",
                  f"Paired group-bootstrap 95% interval for macro F1 difference: {ci['macro_f1'][0]:.4f} to {ci['macro_f1'][1]:.4f}.",
                  f'Exploratory image-level exact McNemar p-value: {p:.6g}; within-group dependence limits inference.',
                  'These are measured results from the supplied run files, not paper claims.'])
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('a','b','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();compare(a.a,a.b,a.output)
