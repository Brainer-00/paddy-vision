import tensorflow as tf
import numpy as np
from pathlib import Path
from paddy import CLASSES
from paddy.preprocessing import load_image
from paddy.models import normalize


def dataset(rows, root, split, config, architecture):
    rows = [r for r in rows if r['split'] == split]
    paths = [str(Path(root)/r['path']) for r in rows]
    labels = [CLASSES.index(r['label']) for r in rows]
    size = config['image_size']
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == 'train':
        ds = ds.shuffle(len(rows), seed=config['seed'], reshuffle_each_iteration=True)
    def decode(path, label):
        def read(p):
            return load_image(p.decode() if isinstance(p, bytes) else p.item().decode(), size, config['preprocessing']).astype(np.float32)
        image = tf.numpy_function(read, [path], tf.float32)
        image.set_shape((size,size,3))
        return image, label
    ds = ds.map(decode, num_parallel_calls=4, deterministic=True).batch(config['batch_size'])
    if split == 'train':
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal', seed=config['seed']),
            tf.keras.layers.RandomRotation(0.06, seed=config['seed']+1),
        ])
        ds = ds.map(lambda x,y: (augment(x, training=True), y), num_parallel_calls=1, deterministic=True)
    return ds.map(lambda x,y: (normalize(x, architecture), y), num_parallel_calls=1).prefetch(2)
