"""Single-image inference and class-score Grad-CAM for either checkpoint."""
import argparse
import time
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from . import CLASSES
from .models import normalize, CAM_LAYERS
from .preprocessing import prepare_image
from PIL import Image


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


class Predictor:
    """Load once, then reuse for individual uploaded images in the Space API."""
    def __init__(self,directory):
        directory=Path(directory)
        self.meta=json.loads((directory/'metadata.json').read_text())
        if self.meta['classes']!=list(CLASSES):raise ValueError('Unexpected class mapping')
        self.arch=self.meta['architecture'];self.cfg=self.meta['config']
        checkpoint=directory/'best.keras'
        if not checkpoint.exists():checkpoint=directory/'model.keras'
        self.model=tf.keras.models.load_model(checkpoint,compile=False)
        if tuple(self.model.input_shape[1:])!=(self.cfg['image_size'],self.cfg['image_size'],3) or self.model.output_shape[-1]!=len(CLASSES):
            raise ValueError('Checkpoint and input/class contract differ.')

    def predict_pil(self,image,include_heatmap=False):
        started = time.perf_counter()
        pixels=prepare_image(image,self.cfg['image_size'],self.cfg['preprocessing'])
        x=normalize(tf.convert_to_tensor(pixels[None],tf.float32),self.arch)
        prob=self.model(x,training=False).numpy()[0]
        if prob.shape!=(len(CLASSES),) or not np.isfinite(prob).all() or not np.isclose(prob.sum(),1,atol=1e-5):
            raise ValueError('Invalid model probabilities')
        idx=int(prob.argmax())
        result={'architecture':self.arch,'predicted':CLASSES[idx],'confidence':float(prob[idx]),'probabilities':dict(zip(CLASSES,map(float,prob)))}
        scored = time.perf_counter()
        heat=gradcam(self.model,x,CAM_LAYERS[self.arch],idx) if include_heatmap else None
        result["prediction_ms"] = round((scored - started) * 1000, 3)
        result["explanation_ms"] = round((time.perf_counter() - scored) * 1000, 3) if include_heatmap else None
        return result,heat


def predict(run,image,heatmap_path=None):
    predictor=Predictor(run)
    with Image.open(image) as src:
        result,heat=predictor.predict_pil(src,include_heatmap=bool(heatmap_path))
    if heatmap_path:np.save(heatmap_path,heat)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--image',required=True);p.add_argument('--heatmap')
    a=p.parse_args()
    print(json.dumps(predict(a.run,a.image,a.heatmap),indent=2))
