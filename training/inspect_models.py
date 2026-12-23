"""Measure model structure before training; no accuracy claims are produced."""
import argparse
import json
from pathlib import Path
import tensorflow as tf
from paddy.models import build, ARCHITECTURES
from .evaluate import estimate_macs


def inspect(size=224):
    report=[]
    for arch in ARCHITECTURES:
        tf.keras.backend.clear_session()
        model=build(arch,weights=None,size=size)
        macs=estimate_macs(model)
        report.append({'architecture':arch,'input_size':size,'parameters':model.count_params(),
                       'estimated_conv_dense_macs':macs,'estimated_conv_dense_flops':2*macs,
                       'fp32_raw_parameter_bytes':4*model.count_params()})
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size',type=int,default=224)
    p.add_argument('--output')
    a=p.parse_args()
    result=json.dumps(inspect(a.size),indent=2)
    if a.output: Path(a.output).write_text(result+'\n')
    print(result)
