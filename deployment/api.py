"""Same-origin FastAPI service for the Three.js application and external clients."""
import io
import logging
import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from .service import DualModelService, BusyError
from .release import read_json, validate_release
from paddy import CLASSES

LOG = logging.getLogger("paddy.api")
MAX_FILE = 10 * 1024 * 1024
MAX_BODY = MAX_FILE + 64 * 1024
MAX_PIXELS = 20_000_000
FORMATS = {"JPEG", "PNG", "WEBP"}

class BodyLimit:
    """Bound incoming multipart bodies (including chunked requests) before parsing."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/v1/predict":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
        if length > MAX_BODY or length < 0:
            return await JSONResponse({"detail": "Upload exceeds 10 MiB"}, 413)(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_BODY:
                return await JSONResponse({"detail": "Upload exceeds 10 MiB"}, 413)(scope, receive, send)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        # Replay the bounded body to Starlette; never write user images to permanent storage.
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()
        return await self.app(scope, replay, send)

def decode_image(raw):
    if not raw:
        raise HTTPException(400, "Choose an image first.")
    if len(raw) > MAX_FILE:
        raise HTTPException(413, "Image exceeds 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as src:
                if src.format not in FORMATS:
                    raise HTTPException(415, "Only JPEG, PNG and WebP are accepted.")
                if src.width * src.height > MAX_PIXELS or max(src.size) > 8192:
                    raise HTTPException(413, "Image resolution is too large (maximum 20 MP and 8192 px per side).")
                if getattr(src, "n_frames", 1) != 1:
                    raise HTTPException(415, "Animated images are not accepted.")
                src.verify()
            with Image.open(io.BytesIO(raw)) as src:
                return ImageOps.exif_transpose(src).convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image resolution is too large.") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(415, "The uploaded file is not a valid supported image.") from None

def create_app(service=None, static_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        if service is not None:
            app.state.service = service
        else:
            descriptor = Path(os.environ.get("PADDY_RELEASE", "release.json"))
            app.state.service = None
            if descriptor.is_file():
                try:
                    if read_json(descriptor).get("status") == "pending_verified_models":
                        LOG.warning("Pending verified model release: predictions disabled.")
                    else:
                        app.state.service = await run_in_threadpool(DualModelService.load, descriptor)
                except Exception:
                    LOG.exception("Verified release could not be loaded")
            else:
                LOG.warning("No release descriptor: predictions disabled.")
        yield

    # The archived benchmark is measured research evidence, not an inference
    # fallback. It remains visible during a cold start or missing release.
    try:
        archive = Path(__file__).resolve().parents[1]/"results/benchmark-v2/benchmark.json"
        archived_benchmark = validate_release(read_json(archive))
    except (OSError, ValueError, KeyError, TypeError):
        archived_benchmark = None

    app = FastAPI(title="Paddy Vision API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(BodyLimit)

    @app.get("/api/v1/health")
    def health(request: Request):
        ready = getattr(request.app.state, "service", None) is not None
        return JSONResponse({"status": "ready" if ready else "models_unavailable"}, 200 if ready else 503)

    @app.get("/api/v1/models")
    def models(request: Request):
        engine = getattr(request.app.state, "service", None)
        return {"ready": engine is not None, "classes": list(CLASSES),
                "release": engine.release if engine is not None else None,
                "benchmark": engine.release if engine is not None else archived_benchmark,
                "limitations": "Research prototype: four trained rice-leaf conditions only. Scores are not calibrated certainty or a confirmed diagnosis."}

    @app.post("/api/v1/predict")
    async def predict(request: Request, image: UploadFile = File(...), explain: bool = Form(True)):
        engine = getattr(request.app.state, "service", None)
        try:
            if engine is None:
                raise HTTPException(503, "Verified model release is not loaded.")
            decoded = await run_in_threadpool(decode_image, await image.read(MAX_FILE+1))
            try:
                return await run_in_threadpool(engine.predict, decoded, explain)
            finally:
                decoded.close()
        except BusyError as exc:
            raise HTTPException(429, str(exc), headers={"Retry-After": "3"}) from None
        except HTTPException:
            raise
        except Exception:
            LOG.exception("Prediction failed")
            raise HTTPException(500, "Prediction failed. Please try again.") from None
        finally:
            await image.close()

    directory = Path(static_dir or os.environ.get("PADDY_STATIC", "frontend/dist"))
    if directory.is_dir():
        app.mount("/", StaticFiles(directory=directory, html=True), name="frontend")
    return app

app = create_app()
