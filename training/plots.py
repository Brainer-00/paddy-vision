"""Generate evidence figures only from measured evaluation outputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paddy import CLASSES


def plots(a,b,output,train_a=None,train_b=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    metrics=[json.loads((Path(p)/'metrics.json').read_text()) for p in (a,b)]
    if metrics[0]['manifest_sha256']!=metrics[1]['manifest_sha256'] or metrics[0]['config']!=metrics[1]['config']:
        raise ValueError('Do not plot mismatched protocols as a benchmark')
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    vmax=max(np.max(m['confusion_matrix']) for m in metrics)
    for ax,m in zip(axes,metrics):
        cm=np.asarray(m['confusion_matrix'])
        im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>vmax/2 else 'black')
        ax.set_xticks(range(4),CLASSES,rotation=35,ha='right')
        ax.set_yticks(range(4),CLASSES)
        ax.set(xlabel='Predicted',ylabel='Actual',title=m['architecture'])
    fig.colorbar(im,ax=axes,label='Images')
    fig.savefig(out/'confusion_matrices.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    names=[m['architecture'] for m in metrics]
    for ax,key,title,factor in [(axes[0],'macro_f1','Macro F1 (%)',100),(axes[1],'model_file_bytes','Checkpoint size (MB)',1e-6),(axes[2],None,'Median CPU latency (ms)',1)]:
        values=[m[key]*factor if key else m['latency_ms']['median'] for m in metrics]
        bars=ax.bar(names,values,color=['#356a98','#3c8874'])
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set_title(title);ax.set_ylim(0,100 if key=='macro_f1' else max(values)*1.18)
    fig.savefig(out/'benchmark.png',dpi=180);plt.close(fig)
    for directory, m in zip((train_a,train_b),metrics):
        if directory is None:continue
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        offset=0
        for phase in ('head','finetune'):
            path=Path(directory)/f'{phase}.csv'
            if not path.exists():continue
            with path.open() as f: rows=list(csv.DictReader(f))
            epochs=range(offset+1,offset+len(rows)+1)
            for ax,key in zip(axes,('accuracy','cross_entropy' if 'cross_entropy' in rows[0] else 'loss')):
                ax.plot(epochs,[float(r[key]) for r in rows],label=f'{phase} train')
                ax.plot(epochs,[float(r['val_'+key]) for r in rows],ls='--',label=f'{phase} val')
                ax.set(xlabel='Epoch',ylabel=key);ax.legend(fontsize=8)
            offset+=len(rows)
        fig.suptitle(m['architecture'])
        fig.savefig(out/f'{m["architecture"]}_training.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('a','b','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--train-a');p.add_argument('--train-b')
    a=p.parse_args();plots(a.a,a.b,a.output,a.train_a,a.train_b)
