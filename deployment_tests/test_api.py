import io
import json
import tempfile
import unittest
import zipfile
import hashlib
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from deployment.api import create_app, MAX_BODY
from deployment.release import ARCHS, stage_bundle, file_sha, read_json, verify_model_dir, validate_release, verify_receipt
from deployment.service import DualModelService, BusyError
from paddy import CLASSES

def jpeg(fmt="JPEG", size=(50, 73)):
    b=io.BytesIO()
    Image.new("RGB",size,(50,150,60)).save(b,format=fmt)
    return b.getvalue()

def fake_release():
    return {"schema":1,"classes":list(CLASSES),"source_revision":"a"*40,"manifest_sha256":"b"*64,"image_size":224,"preprocessing":"rgb","models":{
        arch:{"files":{n:"c"*64 for n in ("model.keras","metadata.json","classes.json")},"benchmark":{"accuracy":.8,"macro_f1":.7,"macro_precision":.7,"macro_recall":.7,"n_test":826,"parameters":100,"model_file_bytes":100,"estimated_conv_dense_flops":100,"median_cpu_ms":1.0,"p95_cpu_ms":2.0}}
        for arch in ARCHS}}

class FakePredictor:
    def __init__(self,arch): self.arch=arch
    def predict_pil(self,image,include_heatmap=False):
        assert image.mode=="RGB"
        return {"prediction_ms":1.0,"explanation_ms":2.0 if include_heatmap else None,"architecture":self.arch,"predicted":"healthy","confidence":.7,"probabilities":dict(zip(CLASSES,[.1,.7,.1,.1]))}, [[0.,1.],[.5,.2]] if include_heatmap else None

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.service=DualModelService(fake_release(),{arch:FakePredictor(arch) for arch in ARCHS})
        self.client=TestClient(create_app(self.service))
        self.client.__enter__()
    def test_single_prediction_per_classifier(self):
        predictor = self.service.predictors["dbla"]
        with patch.object(predictor, "predict_pil", wraps=predictor.predict_pil) as call:
            self.assertEqual(self.post(jpeg(), "true").status_code, 200)
            self.assertEqual(call.call_count, 1)
            self.assertTrue(call.call_args.kwargs["include_heatmap"])

    def tearDown(self): self.client.__exit__(None,None,None)
    def post(self,raw,explain="false"):
        return self.client.post("/api/v1/predict",files={"image":("test.jpg",raw,"image/jpeg")},data={"explain":explain})
    def test_ready_and_prediction(self):
        self.assertEqual(self.client.get("/api/v1/health").status_code,200)
        self.assertTrue(self.client.get("/api/v1/models").json()["ready"])
        r=self.post(jpeg(),"true");self.assertEqual(r.status_code,200,r.text)
        self.assertEqual([m["architecture"] for m in r.json()["models"]],list(ARCHS))
        self.assertTrue(r.json()["agree"])
        self.assertEqual(r.json()["models"][0]["heatmap"],[[0.,1.],[.5,.2]])
        self.assertIsNone(self.post(jpeg()).json()["models"][0]["heatmap"])
    def test_validation(self):
        self.assertEqual(self.post(b"bad image").status_code,415)
        self.assertEqual(self.post(jpeg("GIF")).status_code,415)
        self.assertEqual(self.post(b"").status_code,400)
        self.assertEqual(self.post(jpeg("PNG",(8193,1))).status_code,413)
        self.assertEqual(self.post(b"x"*(MAX_BODY+1)).status_code,413)
    def test_busy(self):
        self.service.lock.acquire()
        try: self.assertEqual(self.post(jpeg()).status_code,429)
        finally:self.service.lock.release()
    def test_chunked_limit(self):
        r=self.client.post("/api/v1/predict",content=(b"x"*1024*1024 for _ in range(11)),headers={"content-type":"application/octet-stream"})
        self.assertEqual(r.status_code,413)
    def test_unavailable(self):
        with patch.dict("os.environ",{"PADDY_RELEASE":"/nonexistent/release.json"}),TestClient(create_app()) as c:
            self.assertEqual(c.get("/api/v1/health").status_code,503)
            status=c.get("/api/v1/models").json()
            self.assertFalse(status["ready"])
            self.assertIsNone(status["release"])
            self.assertEqual(status["benchmark"]["models"]["resnet50"]["benchmark"]["n_test"],826)
            self.assertEqual(c.post("/api/v1/predict",files={"image":("test.jpg",jpeg(),"image/jpeg")}).status_code,503)
    def test_failure_does_not_leak_internal_exception(self):
        with patch.object(self.service,"predict",side_effect=ValueError("private internal path")):
            r=self.post(jpeg())
            self.assertEqual(r.status_code,500)
            self.assertNotIn("private internal",r.text)

class ReleaseTests(unittest.TestCase):
    def test_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"fixture.zip"; path.write_bytes(b"test")
            receipt=path.with_suffix(".receipt.json")
            receipt.write_text(json.dumps({"file":path.name,"bytes":4,"sha256":file_sha(path)}))
            verify_receipt(path,receipt)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_receipt(path,receipt)
    def test_space_staging_is_minimal(self):
        from deployment.prepare_space import prepare_space
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);reference=read_json("results/benchmark-v2/benchmark.json")
            for arch in ARCHS:
                reference["models"][arch]["hub"]={"repo_id":"owner/"+arch,"revision":"a"*40}
            descriptor=root/"pinned.json";descriptor.write_text(json.dumps(reference))
            path=prepare_space(descriptor,root/"space")
            self.assertTrue((path/"frontend/index.html").is_file())
            self.assertTrue((path/"docs/mathematics.md").is_file())
            for arch in ARCHS:
                for filename in ("metrics.json", "head.csv", "finetune.csv"):
                    self.assertTrue((path/"results/benchmark-v2"/arch/filename).is_file())
            self.assertTrue((path/"deployment/api.py").is_file())
            self.assertFalse((path/"paddy/train.py").exists())
            self.assertFalse((path/"frontend/node_modules").exists())
            self.assertFalse((path/"deployment/audit.py").exists())
            reference["models"]["dbla"]["benchmark"]["accuracy"]=0.1
            descriptor.write_text(json.dumps(reference))
            with self.assertRaises(ValueError):prepare_space(descriptor,root/"bad_space")

    def test_invalid_release(self):
        r=fake_release();r["models"]["dbla"]["hub"]={"repo_id":"owner/repo","revision":"main"}
        with self.assertRaises(ValueError):validate_release(r)
    def test_checksum_and_stage(self):
        # A deliberately tiny synthetic archive; does not represent measured research.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);zpath=root/"fixture.zip";output=root/"release"
            manifest=b"synthetic manifest"
            sha=hashlib.sha256(manifest).hexdigest()
            records={"evidence/manifest.csv":manifest,"evidence/source-revision.txt":b"a"*40}
            comparison={}
            for i,arch in enumerate(ARCHS):
                model=b"fixture "+arch.encode();model_sha=hashlib.sha256(model).hexdigest()
                pred=b"synthetic predictions"
                records[f"models/{arch}/model.keras"]=model
                records[f"models/{arch}/metadata.json"]=json.dumps({"architecture":arch,"classes":list(CLASSES),"manifest_sha256":sha,"source_revision":"a"*40,"config":{"image_size":224,"preprocessing":"rgb"}}).encode()
                records[f"models/{arch}/classes.json"]=json.dumps(list(CLASSES)).encode()
                records[f"models/{arch}/README.md"]=b"synthetic fixture"
                records[f"evidence/{arch}/predictions.csv"]=pred
                m=dict(fake_release()["models"][arch]["benchmark"],architecture=arch,manifest_sha256=sha,checkpoint_sha256=model_sha,predictions_sha256=hashlib.sha256(pred).hexdigest(),model_file_bytes=len(model),latency_ms={"median":1,"p95":2},benchmark={"device":"CPU:0","scope":"fixture"})
                comparison["ab"[i]]=m
                records[f"evidence/{arch}/metrics.json"]=json.dumps(m).encode()
                records[f"evidence/{arch}/training-state.json"]=json.dumps({"complete":True,"export_sha256":model_sha}).encode()
            records["evidence/comparison/comparison.json"]=json.dumps(comparison).encode()
            hashes={k:hashlib.sha256(v).hexdigest() for k,v in records.items()}
            with zipfile.ZipFile(zpath,"w") as z:
                for name,value in records.items():z.writestr(name,value)
                z.writestr("SHA256SUMS.json",json.dumps(hashes))
            with patch("deployment.release.read_json",side_effect=lambda p: {"manifest_sha256":sha} if str(p).endswith("portable-split.json") else read_json(p)):
                stage_bundle(zpath,output)
            rel=read_json(output/"release.json");self.assertEqual(rel["manifest_sha256"],sha)
            (output/"models/dbla/model.keras").write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_model_dir(output/"models/dbla","dbla",rel)

if __name__=="__main__":unittest.main()
