"""Train one paper-derived model without accessing the test set."""
import argparse
import hashlib
import json
from pathlib import Path
import tensorflow as tf
from . import CLASSES
from .data import read_manifest
from .models import ARCHITECTURES, build, unfreeze_tail
from .pipeline import dataset


def train(architecture, root, manifest, config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(config['seed'])
    tf.config.experimental.enable_op_determinism()
    rows = read_manifest(root, manifest, verify=True)
    train_ds = dataset(rows, root, 'train', config, architecture)
    val_ds = dataset(rows, root, 'val', config, architecture)
    model = build(architecture, config['weights'], config['image_size'])
    metadata = {'architecture': architecture, 'classes': list(CLASSES), 'config': config,
                'manifest_sha256': hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                'tensorflow': tf.__version__, 'devices': [d.name for d in tf.config.list_physical_devices()]}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    (output/'summary.txt').write_text('')
    with (output/'summary.txt').open('w') as f:
        model.summary(print_fn=lambda line: f.write(line+'\n'))
    best_loss = float('inf')
    for phase, epochs, lr in [('head', config['head_epochs'], config['head_lr']),
                               ('finetune', config['fine_tune_epochs'], config['fine_tune_lr'])]:
        if not epochs:
            continue
        if phase == 'finetune':
            unfreeze_tail(model, architecture, config['unfreeze_layers'])
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        checkpoint = output/f'{phase}.keras'
        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[
            tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config['patience'], restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(output/f'{phase}.csv'),
        ])
        model = tf.keras.models.load_model(checkpoint)
        loss = min(history.history['val_loss'])
        if loss < best_loss:
            best_loss = loss
            model.save(output/'best.keras', include_optimizer=False)
    if not (output/'best.keras').exists():
        raise ValueError('No training stages completed')
    return output/'best.keras'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=ARCHITECTURES, required=True)
    for name in ('root','manifest','config','output'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    train(a.model,a.root,a.manifest,json.loads(Path(a.config).read_text()),a.output)

if __name__ == '__main__':
    main()
