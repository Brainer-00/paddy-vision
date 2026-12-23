"""Train and resume either architecture without using the held-out test set."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
import tensorflow as tf
from paddy import CLASSES
from .acquire import filehash
from .data import read_manifest
from paddy.models import ARCHITECTURES, build, unfreeze_tail
from .pipeline import dataset
from .preflight import package_versions


def atomic_json(path, obj):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def save_checkpoint(model, destination, inference_only=False):
    """Stage locally, then replace destination. Never publish a partially written file."""
    destination=Path(destination)
    stage=destination.with_name(destination.name+'.part')
    with tempfile.TemporaryDirectory() as temporary:
        local=Path(temporary)/'model.keras'
        if inference_only:
            # Fresh uncompiled Functional wrapper shares weights but not optimizer slots.
            model=tf.keras.Model(model.inputs,model.outputs,name=model.name)
        model.save(local)
        shutil.copyfile(local,stage)
        os.replace(stage,destination)


def source_revision():
    result=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=False)
    return result.stdout.strip() if result.returncode==0 else None


def validate_config(config):
    for name in ('image_size','batch_size','patience','unfreeze_layers'):
        if not isinstance(config[name],int) or config[name] < (0 if name=='unfreeze_layers' else 1):
            raise ValueError(f'Invalid {name}')
    for name in ('head_epochs','fine_tune_epochs'):
        if not isinstance(config[name],int) or config[name]<0:
            raise ValueError(f'Invalid {name}')
    if not config['head_epochs']+config['fine_tune_epochs']:
        raise ValueError('At least one epoch is required.')
    if any(not math.isfinite(config[n]) or config[n]<=0 for n in ('head_lr','fine_tune_lr')):
        raise ValueError('Learning rates must be positive and finite.')
    if config['preprocessing'] not in ('rgb','gaussian_canny'):
        raise ValueError('Invalid preprocessing mode.')


def metadata_for(architecture,manifest,config):
    return {'architecture':architecture,'classes':list(CLASSES),'config':config,
            'manifest_sha256':filehash(manifest),'tensorflow':tf.__version__,
            'keras':version('keras'),'python':platform.python_version(),
            'packages':package_versions(),
            'source_revision':source_revision(),'devices':[d.name for d in tf.config.list_physical_devices()],
            'gpus':[tf.config.experimental.get_device_details(d).get('device_name') for d in tf.config.list_physical_devices('GPU')],
            'selection_metric':'val_cross_entropy','state_schema':2}


def save_history(output,history):
    for phase in ('head','finetune'):
        rows=[r for r in history if r['phase']==phase]
        if not rows: continue
        path=output/f'{phase}.csv';temp=path.with_suffix('.tmp')
        fields=list(rows[0])
        with temp.open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        os.replace(temp,path)


def train(architecture,root,manifest,config,output,resume=False):
    validate_config(config)
    output=Path(output);tf.keras.utils.set_random_seed(config['seed'])
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError: pass
    rows=read_manifest(root,manifest,verify=True)
    meta=metadata_for(architecture,manifest,config)
    existing=output.exists()
    if existing and not resume:
        raise FileExistsError(f'{output} exists; explicitly use --resume or choose a fresh run.')
    output.mkdir(parents=True,exist_ok=True)
    meta_path=output/'metadata.json';state_path=output/'state.json'
    if meta_path.exists():
        original=json.loads(meta_path.read_text())
        for key in ('architecture','classes','config','manifest_sha256','tensorflow','keras','python','packages','source_revision','selection_metric','state_schema'):
            if original.get(key)!=meta.get(key):
                raise ValueError(f'Cannot resume with changed {key}; use a separate run.')
    else:
        if any(output.iterdir()):raise ValueError('Run directory is not empty and lacks metadata.')
        atomic_json(meta_path,meta)
    state=json.loads(state_path.read_text()) if state_path.exists() else {
        'history':[],'finished_phases':[],'best':None,'latest':None,'complete':False}
    if state['complete']:
        path=output/'best.keras'
        if not path.exists() or filehash(path)!=state['export_sha256']:
            raise ValueError('Completed inference export is missing or changed.')
        save_history(output,state['history'])
        print(f'Already complete: {output}',flush=True)
        return path
    def load(ref):
        path=output/ref['file']
        if not path.is_file() or filehash(path)!=ref['sha256']:
            raise ValueError(f'Resume checkpoint missing or corrupted: {path}')
        return tf.keras.models.load_model(path)
    model=None
    for phase,epochs,lr in [('head',config['head_epochs'],config['head_lr']),('finetune',config['fine_tune_epochs'],config['fine_tune_lr'])]:
        if not epochs or phase in state['finished_phases']:continue
        phase_history=[r for r in state['history'] if r['phase']==phase]
        done=len(phase_history)
        if done:
            model=load(state['latest'])
        else:
            model=load(state['best']) if state['best'] else build(architecture,config['weights'],config['image_size'])
            if phase=='finetune':unfreeze_tail(model,architecture,config['unfreeze_layers'])
            model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',
                          metrics=['accuracy',tf.keras.metrics.SparseCategoricalCrossentropy(name='cross_entropy')],jit_compile=False)
            with (output/f'{phase}-summary.txt').open('w') as f:
                model.summary(print_fn=lambda line:f.write(line+'\n'))
        best_phase=float('inf');stale=0
        for r in phase_history:
            if r['val_cross_entropy']<best_phase:best_phase=r['val_cross_entropy'];stale=0
            else:stale+=1
        val=dataset(rows,root,'val',config,architecture)
        for epoch in range(done,epochs):
            if stale>=config['patience']:break
            # Explicit epoch seed means data order/augmentation can be rebuilt after disconnect.
            absolute_epoch=epoch+(config['head_epochs'] if phase=='finetune' else 0)
            epoch_config=dict(config,seed=config['seed']+1009*absolute_epoch)
            train_ds=dataset(rows,root,'train',epoch_config,architecture)
            start=time.perf_counter()
            print(f'[{architecture} / {phase}] epoch {epoch+1}/{epochs}',flush=True)
            hist=model.fit(train_ds,validation_data=val,initial_epoch=epoch,epochs=epoch+1,verbose=2,shuffle=False).history
            record={'phase':phase,'epoch':epoch,'seconds':time.perf_counter()-start}
            record.update({k:float(v[-1]) for k,v in hist.items()})
            if not all(math.isfinite(v) for v in record.values() if isinstance(v,float)):
                raise RuntimeError('Non-finite training metric; stopping before checkpoint publication.')
            checkpoint=output/f'checkpoint-{phase}-{epoch+1:03d}.keras'
            save_checkpoint(model,checkpoint)
            ref={'file':checkpoint.name,'sha256':filehash(checkpoint),'phase':phase,'epoch':epoch+1,'val_cross_entropy':record['val_cross_entropy']}
            state['history'].append(record);state['latest']=ref
            if state['best'] is None or ref['val_cross_entropy']<state['best']['val_cross_entropy']:
                state['best']=ref
            if ref['val_cross_entropy']<best_phase:
                best_phase=ref['val_cross_entropy'];stale=0
            else:stale+=1
            # State points only to fully saved checkpoints; clean obsolete files afterwards.
            atomic_json(state_path,state);save_history(output,state['history'])
            keep={state['best']['file'],state['latest']['file']}
            for previous in output.glob('checkpoint-*.keras'):
                if previous.name not in keep:previous.unlink()
        state['finished_phases'].append(phase);atomic_json(state_path,state)
    if not state['best']:raise RuntimeError('No training stages completed.')
    best=load(state['best'])
    save_checkpoint(best,output/'best.keras',inference_only=True)
    state['export_sha256']=filehash(output/'best.keras');state['complete']=True
    atomic_json(state_path,state);save_history(output,state['history'])
    print(f'Completed {architecture}: selected {state["best"]["phase"]} epoch {state["best"]["epoch"]}',flush=True)
    return output/'best.keras'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=ARCHITECTURES,required=True)
    for name in ('root','manifest','config','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();train(a.model,a.root,a.manifest,json.loads(Path(a.config).read_text()),a.output,a.resume)

if __name__=='__main__':main()
