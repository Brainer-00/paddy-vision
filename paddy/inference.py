"""Single-image inference and class-score Grad-CAM for either checkpoint."""
import argparse
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from . import CLASSES
from .models import normalize, CAM_LAYERS
from .preprocessing import load_image


def gradcam(model, x, layer, class_index):
    feature_model = tf.keras.Model(model.inputs,[model.get_layer(layer).output,model.get_layer('logits').output])
    with tf.GradientTape() as tape:
        tape.watch(x)
        features, logits = feature_model(x,training=False)
        score=logits[:,class_index]
    grads=tape.gradient(score,features)
    alpha=tf.reduce_mean(grads,axis=(1,2),keepdims=True)
    heat=tf.nn.relu(tf.reduce_sum(alpha*features,axis=-1))[0]
    return tf.math.divide_no_nan(heat,tf.reduce_max(heat)).numpy()


def predict(run, image, heatmap_path=None):
    run=Path(run)
    meta=json.loads((run/'metadata.json').read_text())
    model=tf.keras.models.load_model(run/'best.keras',compile=False)
    cfg=meta['config']; arch=meta['architecture']
    x=normalize(tf.convert_to_tensor(load_image(image,cfg['image_size'],cfg['preprocessing'])[None],tf.float32),arch)
    prob=model(x,training=False).numpy()[0]
    idx=int(prob.argmax())
    if heatmap_path:
        np.save(heatmap_path,gradcam(model,x,CAM_LAYERS[arch],idx))
    return {'architecture':arch,'predicted':CLASSES[idx],'confidence':float(prob[idx]),'probabilities':dict(zip(CLASSES,map(float,prob)))}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--image',required=True);p.add_argument('--heatmap')
    a=p.parse_args()
    print(json.dumps(predict(a.run,a.image,a.heatmap),indent=2))
