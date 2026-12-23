"""Real-model local API and optional browser test using the audited private ZIP.

No test fixtures or mocked network responses. Raw images and screenshots stay
local. Run from repository root after staging the model release and building UI.
"""
import argparse
import csv
import io
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from paddy import CLASSES
from deployment.release import ARCHS


def evidence(bundle):
    with zipfile.ZipFile(bundle) as z:
        predictions = {
            a: {r["path"]:r for r in csv.DictReader(io.StringIO(z.read(f"evidence/{a}/predictions.csv").decode()))}
            for a in ARCHS
        }
        examples = json.loads(z.read("evidence/gradcam/examples.json"))
    return predictions,examples


def check_prediction(result, path, expected, explain):
    assert [m["architecture"] for m in result["models"]] == list(ARCHS)
    for m in result["models"]:
        row = expected[m["architecture"]][path]
        assert m["predicted"] == row["predicted"]
        assert abs(sum(m["probabilities"].values())-1)<1e-5
        assert max(abs(m["probabilities"][c]-float(row[c])) for c in CLASSES)<0.002
        assert m["prediction_ms"] >= 0
        if explain:
            assert len(m["heatmap"])==7 and all(len(r)==7 and all(0<=v<=1 for v in r) for r in m["heatmap"])
        else:
            assert m["heatmap"] is None and m["explanation_ms"] is None


def run(bundle, release, data_root, browser=False, output=None):
    import httpx
    expected,examples=evidence(bundle)
    env=dict(os.environ,PADDY_RELEASE=str(Path(release).resolve()),CUDA_VISIBLE_DEVICES="-1",
             TF_NUM_INTRAOP_THREADS="2",TF_NUM_INTEROP_THREADS="2")
    host="http://127.0.0.1:7862"
    server=subprocess.Popen([sys.executable,"-m","uvicorn","deployment.api:app","--host","127.0.0.1","--port","7862"],env=env)
    summary={"api_cases":0,"sample_cases":0,"browser_viewports":[]}
    try:
        for _ in range(180):
            if server.poll() is not None:raise RuntimeError("API exited")
            try:
                if urllib.request.urlopen(host+"/api/v1/health",timeout=2).status==200:break
            except OSError:pass
            time.sleep(1)
        else:raise RuntimeError("API not ready")
        with httpx.Client(base_url=host,timeout=90,trust_env=False) as client:
            assert client.get("/api/v1/models").json()["ready"]
            for example in examples:
                path=example["path"]
                response=client.post("/api/v1/predict",files={"image":("leaf.jpg",(Path(data_root)/path).read_bytes(),"image/jpeg")},data={"explain":"true"})
                assert response.status_code==200,response.text
                check_prediction(response.json(),path,expected,True)
                summary["api_cases"]+=1
            sample_manifest = Path(__file__).resolve().parents[1]/"examples"/"expected-predictions.csv"
            with sample_manifest.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    path=row["original_path"]
                    data=(Path(data_root)/path).read_bytes()
                    assert hashlib.sha256(data).hexdigest()==row["sha256"]
                    for arch in ARCHS:
                        assert expected[arch][path]["predicted"]==row[f"{arch}_prediction"]
                    response=client.post("/api/v1/predict",files={"image":(row["filename"],data,"image/jpeg")},data={"explain":"true"})
                    assert response.status_code==200,response.text
                    check_prediction(response.json(),path,expected,True)
                    summary["sample_cases"]+=1
            path=examples[0]["path"]
            response=client.post("/api/v1/predict",files={"image":("leaf.jpg",(Path(data_root)/path).read_bytes(),"image/jpeg")},data={"explain":"false"})
            assert response.status_code==200
            check_prediction(response.json(),path,expected,False)
            summary["api_cases"]+=1
            assert client.post("/api/v1/predict",files={"image":("bad.jpg",b"bad","image/jpeg")}).status_code==415
        if browser:
            from playwright.sync_api import sync_playwright
            labels={"brown_spot":"Brown spot","leaf_blast":"Leaf blast","healthy":"Healthy","tungro":"Tungro"}
            with sync_playwright() as p:
                b=p.chromium.launch(executable_path=os.environ.get("PADDY_CHROMIUM"),headless=True,
                                    args=["--no-sandbox","--enable-unsafe-swiftshader","--use-gl=angle","--use-angle=swiftshader"])
                for width,height in ((1440,1000),(390,844)):
                    page=b.new_page(viewport={"width":width,"height":height})
                    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
                    page.goto(host+"/results/",wait_until="networkidle")
                    assert "96.37%" in page.locator("#benchmark-rows").inner_text()
                    assert "90.56%" in page.locator("#benchmark-rows").inner_text()
                    page.goto(host+"/lab/",wait_until="networkidle")
                    assert page.locator("#status").inner_text()=="Models ready"
                    assert not page.evaluate("document.documentElement.scrollWidth>innerWidth")
                    # Two different correctness categories; no API route interception.
                    example=examples[0 if width==1440 else 1];path=example["path"]
                    page.locator("#file").set_input_files(str(Path(data_root)/path))
                    page.wait_for_function("!document.getElementById('analyze').disabled")
                    with page.expect_response(lambda r:r.url.endswith("/api/v1/predict"),timeout=120000) as resp:
                        page.locator("#analyze").click()
                    result=resp.value.json()
                    check_prediction(result,path,expected,True)
                    page.get_by_text("Models agree" if result["agree"] else "Models disagree",exact=True).wait_for(timeout=30000)
                    assert page.locator(".prediction").all_text_contents()==[labels[m["predicted"]] for m in result["models"]]
                    assert page.locator(".cam canvas").count()==2
                    assert page.locator("#scene canvas").count()>0
                    page.locator("#heat-toggle").click()
                    page.locator("[data-mode=architecture]").click()
                    page.locator("[data-mode=specimen]").click()
                    page.locator("#rotate-left").click()
                    page.locator("#zoom-in").click()
                    page.locator("#reset-view").click()
                    assert not errors,errors
                    page.locator("#clear").click()
                    assert page.locator("#analyze").is_disabled()
                    summary["browser_viewports"].append(width)
                    page.close()
                b.close()
        summary["status"]="passed"
        if output:Path(output).write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        server.terminate();server.wait(timeout=20)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle");p.add_argument("release");p.add_argument("--data-root",required=True)
    p.add_argument("--browser",action="store_true");p.add_argument("--output")
    a=p.parse_args();run(a.bundle,a.release,a.data_root,a.browser,a.output)
