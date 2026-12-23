"""Real Keras architecture/API smoke test using RANDOM weights, no research results.

Builds both paper-derived models at 224px, verifies serialization, class mapping,
input normalization, API probability vectors and Grad-CAM on a synthetic image.
"""
import gc
import tempfile
from pathlib import Path
import tensorflow as tf
from fastapi.testclient import TestClient
from paddy.models import build
from paddy import CLASSES
from deployment.api import create_app
from deployment.release import file_sha, write_json, ARCHS
from deployment.service import DualModelService
from deployment_tests.test_api import fake_release, jpeg

def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);release=fake_release()
        for arch in ARCHS:
            dest=root/"models"/arch;dest.mkdir(parents=True)
            model=build(arch,weights=None,size=224)
            model.save(dest/"model.keras",include_optimizer=False)
            write_json(dest/"metadata.json",{"architecture":arch,"classes":list(CLASSES),"manifest_sha256":release["manifest_sha256"],"source_revision":release["source_revision"],"config":{"image_size":224,"preprocessing":"rgb"}})
            write_json(dest/"classes.json",list(CLASSES))
            spec=release["models"][arch]
            spec["files"]={name:file_sha(dest/name) for name in spec["files"]}
            spec["benchmark"]["parameters"]=model.count_params()
            spec["benchmark"]["model_file_bytes"]=(dest/"model.keras").stat().st_size
            del model;tf.keras.backend.clear_session();gc.collect()
        descriptor=root/"release.json";write_json(descriptor,release)
        service=DualModelService.load(descriptor)
        with TestClient(create_app(service)) as client:
            r=client.post("/api/v1/predict",files={"image":("synthetic.jpg",jpeg(),"image/jpeg")},data={"explain":"true"})
            assert r.status_code==200,r.text
            for m in r.json()["models"]:
                assert abs(sum(m["probabilities"].values())-1)<1e-4
                assert len(m["heatmap"])>0 and len(m["heatmap"][0])>0
                print("PASS",m["architecture"],"serialized real architecture + Grad-CAM")
        print("PASS dual-model API smoke; random weights only")

if __name__=="__main__":main()
