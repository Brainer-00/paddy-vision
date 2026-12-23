"""Optional Playwright smoke: real built UI, intercepted SYNTHETIC API responses.

Requires: pip install playwright; playwright install chromium; npm run build.
Can use a previously installed Chromium via PADDY_CHROMIUM.
"""
import os
import subprocess
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from deployment_tests.test_api import fake_release, jpeg
from paddy import CLASSES

def main():
    server=subprocess.Popen([sys.executable,"-m","uvicorn","deployment.api:app","--host","127.0.0.1","--port","7861"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path=os.environ.get("PADDY_CHROMIUM"),headless=True,args=["--no-sandbox","--enable-unsafe-swiftshader","--use-gl=angle","--use-angle=swiftshader"])
            for width,height in ((1440,1000),(390,844)):
                page=browser.new_page(viewport={"width":width,"height":height})
                errors=[];page.on("pageerror",lambda err:errors.append(err.stack or str(err)))
                page.route("**/api/v1/models",lambda route:route.fulfill(json={"ready":True,"release":fake_release(),"classes":list(CLASSES)}))
                host="http://127.0.0.1:7861"
                for path in ("/", "/research/", "/methods/", "/results/", "/lab/"):
                    page.goto(host+path,wait_until="networkidle")
                    assert page.locator("nav [aria-current]").get_attribute("href")==path
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),path
                    if path=="/":
                        if page.locator("#plant canvas").count():
                            page.locator("#macro").click()
                            assert page.locator("#macro").get_attribute("aria-pressed")=="true"
                        page.locator("#theme").click()
                        page.wait_for_function("document.documentElement.dataset.theme==='dark'")
                    if path=="/methods/":
                        assert page.locator(".formula math").count()==44
                        page.evaluate("document.fonts.ready")
                        assert page.evaluate("""[...document.querySelectorAll('.notes .katex,.formula,.notes p')].every(el=>
                            !['scroll','auto'].includes(getComputedStyle(el).overflowY)
                            && (!el.clientWidth || el.scrollWidth<=el.clientWidth+2))""")
                    if path=="/results/":
                        page.locator("#normalize").click()
                        assert page.locator(".matrix button").count()==32
                        page.locator("#epoch").fill("20")
                        assert "Fine-tune epoch 10" in page.locator("#reading").inner_text()
                page.wait_for_function("document.documentElement.dataset.theme==='dark'")
                assert page.locator("#status").inner_text()=="Models ready"
                assert not page.evaluate("document.documentElement.scrollWidth>innerWidth")
                assert page.locator("#analyze").is_disabled()
                # Mode and focus controls are linked to real Three.js scene state.
                if page.locator("#scene canvas").count():
                    page.locator('button[data-mode="architecture"]').click()
                    assert page.locator('button[data-mode="architecture"]').get_attribute("aria-pressed")=="true"
                    page.get_by_text("Architecture schematic · not to scale",exact=True).wait_for()
                    page.locator("#next-step").click()
                    assert "Feature extraction" in page.locator("#stage").inner_text()
                    page.evaluate("document.querySelector('#next-step').click();document.querySelector('#back-step').click()")
                    page.locator('[data-focus="dbla"]').click()
                    assert page.locator('[data-focus="dbla"]').get_attribute("aria-pressed")=="true"
                    page.locator('[data-focus="both"]').click()
                    page.locator('button[data-mode="specimen"]').click()
                    page.locator("#expand").click()
                    page.wait_for_function("document.fullscreenElement || document.querySelector('#scene-panel').classList.contains('expanded')")
                    page.locator("#expand").click()
                    page.wait_for_function("!document.fullscreenElement && !document.querySelector('#scene-panel').classList.contains('expanded')")
                page.locator("#file").set_input_files({"name":"synthetic.jpg","mimeType":"image/jpeg","buffer":jpeg()})
                page.locator("#analyze").wait_for()
                page.wait_for_function("!document.getElementById('analyze').disabled")
                fixture={"agree":True,"source_revision":"a"*40,"models":[{"architecture":arch,"predicted":"healthy","confidence":.7,"probabilities":dict(zip(CLASSES,[.1,.7,.1,.1])),"prediction_ms":12.5,"heatmap":[[0,1],[.5,.25]],"explanation_ms":14.5} for arch in ("resnet50","dbla")]}
                page.route("**/api/v1/predict",lambda route:route.fulfill(json=fixture))
                page.locator("#analyze").click()
                page.get_by_text("Models agree",exact=True).wait_for()
                assert page.locator(".prediction").all_text_contents()==["Healthy","Healthy"]
                assert page.locator(".cam canvas").count()==2
                if page.locator("#scene canvas").count():
                    assert page.locator("#heat-toggle").get_attribute("aria-pressed")=="true"
                    page.locator("#heat-toggle").click()
                    assert page.locator("#heat-toggle").get_attribute("aria-pressed")=="false"
                    page.locator("#heat-toggle").click()
                    page.locator("#rotate-left").click();page.locator("#zoom-in").click();page.locator("#reset-view").click()
                assert not errors,errors
                page.unroute("**/api/v1/predict")
                page.route("**/api/v1/predict",lambda route:route.fulfill(status=429,json={"detail":"Busy; retry."}))
                page.locator("#analyze").click()
                page.get_by_text("Busy; retry.",exact=True).wait_for()
                page.locator("#clear").click()
                assert page.locator("#analyze").is_disabled()
                print(f"PASS {width}px browser upload, response, Grad-CAM, focus, architecture, fullscreen, camera, error, reset; fixture only",flush=True)
                page.close()
            browser.close()
    finally:
        server.terminate();server.wait(timeout=10)

if __name__=="__main__":main()
