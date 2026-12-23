"""Inspect the existing Colab stack; do not replace the GPU-enabled TensorFlow install."""
import argparse
import importlib.metadata as md
import json
import platform
import shutil
from pathlib import Path
import tensorflow as tf


def package_versions():
    names=('tensorflow','tensorflow-cpu','keras','numpy','Pillow','opencv-python-headless','opencv-python','scikit-learn','scipy','matplotlib','pyarrow')
    versions={}
    for name in names:
        try: versions[name]=md.version(name)
        except md.PackageNotFoundError:pass
    return versions


def check(require_gpu=False):
    import cv2, numpy, PIL, sklearn, scipy, matplotlib, pyarrow
    major,minor=map(int,tf.__version__.split('.')[:2])
    if (major,minor) not in {(2,19),(2,20),(2,21)}:
        raise RuntimeError(f'Unsupported TensorFlow version for this protocol: {tf.__version__}. Use the supported 2.19–2.21 series (2.19 and 2.21 locally tested).')
    gpus=tf.config.list_physical_devices('GPU')
    if require_gpu and not gpus:
        raise RuntimeError('No GPU available. Select the remote Colab Tesla T4 runtime.')
    if gpus:
        for gpu in gpus:
            try:tf.config.experimental.set_memory_growth(gpu,True)
            except RuntimeError:pass
        with tf.device('/GPU:0'):
            a=tf.ones((128,128)); b=tf.linalg.matmul(a,a)
            if 'GPU' not in b.device.upper() or float(tf.reduce_sum(b).numpy())!=128**3:
                raise RuntimeError('GPU tensor execution test failed.')
    return {'python':platform.python_version(),'tensorflow':tf.__version__,'keras':tf.keras.__version__,
            'gpu_devices':[tf.config.experimental.get_device_details(g).get('device_name',g.name) for g in gpus],
            'gpu_operation_verified':bool(gpus),'packages':package_versions(),
            'opencv_import_version':cv2.__version__,'free_disk_gb':round(shutil.disk_usage('/content' if Path('/content').exists() else '.').free/1e9,2)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-gpu',action='store_true');p.add_argument('--output')
    a=p.parse_args();result=check(a.require_gpu)
    print(json.dumps(result,indent=2))
    if a.output:Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
