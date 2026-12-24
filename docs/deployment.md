# Deployment and live integration

The final experiment was trained at immutable commit **8e34a6e**. Its private ZIP and receipt have passed full audit, including independent inference replay. The current repository contains deployment and documentation updates; do not resume old training under this new Git revision.

## Architecture and API

One Hugging Face Docker Space hosts the FastAPI backend and built Three.js frontend on port 7860. This makes the frontend and API same-origin; no browser token, CORS workaround or additional hosting is needed. The model weights remain separately versioned on Hugging Face Hub. The app downloads exact commit revisions and verifies SHA-256, metadata, class mapping, architecture, parameter counts and image preparation before inference. Missing or invalid models disable predictions instead of producing fake results.

Supported input: one static JPEG, PNG or WebP, up to 10 MiB, maximum 20 megapixels and 8192 pixels on either side. EXIF orientation is corrected, images are converted to RGB and resized with the same function used for training, then normalized per model. Inputs are not retained permanently. One model inference request runs at a time; concurrent requests get HTTP 429. The server is CPU-only by default.

| Endpoint | Purpose |
|---|---|
| GET /api/v1/health | 200 ready, 503 unavailable |
| GET /api/v1/models | readiness, class order, verified benchmark and release provenance |
| POST /api/v1/predict | multipart field `image` and optional boolean `explain` (default true) |
| GET /docs | interactive OpenAPI documentation |
| GET / | compiled Three.js application |

Example with curl (after replacing HOST with the actual Space app hostname):

```sh
curl -f -F "image=@leaf.jpg" -F "explain=true" "https://HOST/api/v1/predict"
```

Successful response fields: `models` (two entries in ResNet50, DBLA order), `agree` and `source_revision`. Each entry includes `architecture`, `predicted`, `confidence`, `probabilities` (four named class scores), `prediction_ms`, `heatmap` (2-D array 0–1, or null), and `explanation_ms` (or null). Prediction time includes preprocessing plus a forward pass; explanation time includes a second forward pass and Grad-CAM. These are not the held-out CPU benchmark times. Heatmaps are class-specific normalized gradients, not segmented disease boundaries. Error responses have a human-readable `detail`; invalid images 400/415, oversized inputs 413, unavailable models 503, busy 429, unexpected inference failure 500. The frontend has upload validation, loading, readable error states and a non-WebGL fallback.

## Local development

From the repository root (Python 3.12, Node 22 or newer):

```sh
python -m venv .venv
# Activate the virtual environment for your OS.
pip install -r deployment/requirements.txt httpx
cd frontend
npm ci
npm test
npm run build
cd ..
python -m unittest discover -s deployment_tests -v
uvicorn deployment.api:app --host 127.0.0.1 --port 7860
```

Open http://127.0.0.1:7860/ and http://127.0.0.1:7860/docs. The release template intentionally does not contain trained models; the UI shows audited archived research metrics, but Analyze stays disabled until both weights are loaded. To serve real local models, first stage a verified export and set `PADDY_RELEASE` to the generated release JSON (absolute path). Run `python -m deployment_tests.real_models` for the slower actual-architecture inference smoke test. It uses random weights, not trained research weights.

## Move to another computer (Windows PowerShell)

Install Git, Python 3.12 and Node.js 22 or newer. Download the final ZIP from the
project owner's Google Drive folder `PaddyVision/benchmark-v2-seed42/evaluations/20261223T205001Z/`
using an account with access. The owner can download it directly on the new
computer; no transfer from the original laptop or retraining is required.
The archive must be exactly 201,154,458 bytes. The verified receipt is in this repository.

```powershell
git clone https://github.com/Brainer-00/paddy-vision.git
cd paddy-vision
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r deployment/requirements.txt
cd frontend
npm ci
npm run build
cd ..
.venv\Scripts\python.exe -m deployment.release stage "$env:USERPROFILE\Downloads\paddy-vision-inference-and-evidence.zip" release-local --receipt deployment/export.receipt.json
$env:PADDY_RELEASE=(Resolve-Path release-local/release.json).Path
.venv\Scripts\python.exe -m uvicorn deployment.api:app --host 127.0.0.1 --port 7860
```

Visit http://127.0.0.1:7860/ and use the images in `examples/images/`.
On subsequent launches only set `PADDY_RELEASE` and start Uvicorn; run
`npm run build` again after frontend changes. The local archive and staged
weights are ignored by Git; the future Hugging Face model repositories will
provide a separate versioned distribution mechanism.

## Publishing procedure — final audited export

1. Preserve the complete ZIP and adjacent receipt privately. The audit has passed
   (see [audit.json](../results/benchmark-v2/audit.json)). Verify model and
   dataset terms before sharing derived artifacts; see [credits.md](credits.md).
   No original dataset images, predictions or attribution example images are
   uploaded by the following model staging process. The original archive is located
   under Drive/PaddyVision/benchmark-v2-seed42/evaluations/20261223T205001Z/;
   no new training is required.
2. From this branch, run:

   ```sh
   python -m deployment.release stage /path/to/paddy-vision-inference-and-evidence.zip release-local --receipt deployment/export.receipt.json
   ```

   This verifies the receipt and exact archive hash against the independent full-replay audit, the inventory, every archive checksum, pinned split digest, completed states, prediction/model hashes, metrics and metadata. It stages only two model directories and a release descriptor. It does not authenticate the original experiment against maliciously fabricated evidence; independently inspect the run and reproduce a sample prediction. The deployment expects the primary v2 RGB benchmark and 826 test examples, not the old training archive.
3. Review each staged model card, paper and code attribution, dataset licensing and planned public release. Create **two model repositories** (for example `YOUR_ACCOUNT/paddy-vision-resnet50` and `YOUR_ACCOUNT/paddy-vision-dbla`). Authenticate with `hf auth login` in your own terminal (never paste tokens in chat, source or Git). Upload each staged folder to its matching model repository:

   ```sh
   hf upload YOUR_ACCOUNT/paddy-vision-resnet50 release-local/models/resnet50 . --repo-type model
   hf upload YOUR_ACCOUNT/paddy-vision-dbla release-local/models/dbla . --repo-type model
   ```

   Retrieve each full 40-character commit SHA from the resulting Hub commit or the model repository's files/history. Review model card license before publishing; do not invent a license.
4. Bind exact revisions:

   ```sh
   python -m deployment.release pin-hub release-local/release.json release-local/hub-release.json --resnet-repo YOUR_ACCOUNT/paddy-vision-resnet50 --resnet-rev RESNET_FULL_SHA --dbla-repo YOUR_ACCOUNT/paddy-vision-dbla --dbla-rev DBLA_FULL_SHA
   python -m deployment.prepare_space release-local/hub-release.json release-local/space
   ```

5. Create a Docker Space named `paddy-vision` under your account (CPU Basic initially), and upload `release-local/space` into the Space repository:

   ```sh
   hf upload YOUR_ACCOUNT/paddy-vision release-local/space . --repo-type space
   ```

   If models are public, the Space needs no token. If private, put a narrowly-scoped read token in Space Settings as the secret `HF_TOKEN`; never embed it in frontend code or the Docker image. The Space README provides Docker SDK and port metadata. Build and startup may take time. Verify the public Space and actual app URLs.
6. Verify the live `/api/v1/health` endpoint, compare both model predictions on at least one held-out example with the frozen predictions, try unsupported upload and repeat with explanations disabled. In the browser, check input preview, simultaneous predictions, confidence bars, Grad-CAM overlays, orbit rotation, zoom, hover, loading/error states, benchmark values and mobile layout. Check that refresh after a sleeping Space recovers readiness.
7. Add the actual two model links and live Space URL to the project README and report, then record the demo.

## Repeat the post-training audit (optional)

From a CPU environment install `deployment/requirements-audit.txt`. Restore
the original dataset with the pinned importer, then run:

```sh
python -m deployment.audit /path/to/paddy-vision-inference-and-evidence.zip /path/to/paddy-vision-inference-and-evidence.receipt.json --data-root data/raw --output runs/recheck.json --replay
```

This rehashes all 5,508 original images, recomputes metrics and paired
statistics, and runs both exported models on all 826 test images. No GPU
or retraining is necessary. The recorded run matched all 1,652 class
predictions. To verify a staged local release with the actual browser/API,
install httpx/Playwright and Chromium, build frontend, and run (checks the eight
[demonstration specimens](../examples/images/) as well):

```sh
python -m deployment_tests.trained_release /path/to/paddy-vision-inference-and-evidence.zip release-local/release.json --data-root data/raw --browser
```

See [final local release validation](final-validation.md) for the latest recorded checks.

## Technical references
- [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/en/spaces-sdks-docker)
- [Hugging Face Spaces configuration](https://huggingface.co/docs/hub/main/spaces-config-reference)
- [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Three.js installation](https://threejs.org/manual/pages/installation.html) and [OrbitControls](https://threejs.org/docs/pages/OrbitControls)
- [TensorFlow](https://www.tensorflow.org/), [Keras](https://keras.io/), [Pillow](https://pillow.readthedocs.io/), [OpenCV](https://opencv.org/)

For UI implementation details, asset credits and the enhanced interaction tests, see [Frontend design and interaction](frontend-design.md).
