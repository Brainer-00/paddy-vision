"""Compare two measured result files, refusing mismatched benchmark protocols."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import csv


def compare(a, b, output):
    a,b,output=Path(a),Path(b),Path(output)
    ma,mb=[json.loads((p/'metrics.json').read_text()) for p in (a,b)]
    for field in ('manifest_sha256','config','n_test','benchmark'):
        if ma[field]!=mb[field]:
            raise ValueError(f'Mismatched comparison field: {field}')
    if {ma['architecture'],mb['architecture']}!={'resnet50','dbla'}:
        raise ValueError('Expected one result per architecture')
    predictions=[]
    for p in (a,b):
        with (p/'predictions.csv').open() as f:
            predictions.append(list(csv.DictReader(f)))
    pa,pb=predictions
    if [(r['path'],r['true']) for r in pa]!=[(r['path'],r['true']) for r in pb]:
        raise ValueError('Prediction order or labels differ')
    ca=np.array([r['true']==r['predicted'] for r in pa]);cb=np.array([r['true']==r['predicted'] for r in pb])
    a_only=int(np.sum(ca & ~cb));b_only=int(np.sum(cb & ~ca))
    p=float(binomtest(a_only,a_only+b_only,0.5).pvalue) if a_only+b_only else 1.0
    result={'a':ma,'b':mb,'paired':{'a_only_correct':a_only,'b_only_correct':b_only,'mcnemar_exact_p':p,'accuracy_difference_a_minus_b':float(ca.mean()-cb.mean())}}
    output.mkdir(parents=True,exist_ok=False)
    (output/'comparison.json').write_text(json.dumps(result,indent=2))
    lines=['# Held-out benchmark','', '| Metric | '+ma['architecture']+' | '+mb['architecture']+' |','|---|---:|---:|']
    for label,key in [('Accuracy','accuracy'),('Macro F1','macro_f1'),('Macro precision','macro_precision'),('Macro recall','macro_recall'),('Parameters','parameters'),('Estimated Conv/Dense FLOPs','estimated_conv_dense_flops'),('Checkpoint bytes','model_file_bytes')]:
        lines.append(f'| {label} | {ma[key]:.6g} | {mb[key]:.6g} |')
    lines.append(f"| Median CPU forward latency (ms) | {ma['latency_ms']['median']:.3f} | {mb['latency_ms']['median']:.3f} |")
    lines.append(f"| P95 CPU forward latency (ms) | {ma['latency_ms']['p95']:.3f} | {mb['latency_ms']['p95']:.3f} |")
    lines.extend(['',f'Exact paired McNemar p-value: {p:.6g}.', 'These are measured results from the supplied run files, not paper claims.'])
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--a',required=True);p.add_argument('--b',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();compare(a.a,a.b,a.output)
