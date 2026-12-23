"""Verified, immutable dual-model service. No training or synthetic fallback."""
import time
import threading
from pathlib import Path
from .release import ARCHS, validate_release, read_json, verify_model_dir

class BusyError(Exception):
    pass

class DualModelService:
    def __init__(self, release, predictors):
        self.release = validate_release(release)
        self.predictors = predictors
        self.lock = threading.Lock()

    @classmethod
    def load(cls, descriptor):
        # Lazy imports: API health and tests do not require TensorFlow.
        from paddy.inference import Predictor
        path = Path(descriptor)
        release = validate_release(read_json(path))
        predictors = {}
        for arch in ARCHS:
            spec = release["models"][arch]
            if "hub" in spec:
                from huggingface_hub import hf_hub_download
                hub = spec["hub"]
                files = [Path(hf_hub_download(repo_id=hub["repo_id"], revision=hub["revision"], filename=name))
                         for name in spec["files"]]
                directory = files[0].parent
                if any(p.parent != directory for p in files):
                    raise ValueError("Hub snapshot does not share an immutable directory")
            else:
                directory = path.parent/"models"/arch
            verify_model_dir(directory, arch, release)
            predictor = Predictor(directory)
            if predictor.model.count_params() != spec["benchmark"]["parameters"]:
                raise ValueError(f"Model parameter count mismatch: {arch}")
            predictors[arch] = predictor
        # Warm both models before accepting public traffic; results are discarded.
        from PIL import Image
        service = cls(release, predictors)
        service.predict(Image.new("RGB", (224, 224)), explain=False)
        return service

    def predict(self, image, explain=True):
        if not self.lock.acquire(blocking=False):
            raise BusyError("The model is processing another image; please retry.")
        try:
            outputs = []
            for arch in ARCHS:
                started = time.perf_counter()
                prediction, _ = self.predictors[arch].predict_pil(image, include_heatmap=False)
                prediction["prediction_ms"] = round((time.perf_counter()-started)*1000, 3)
                if explain:
                    import numpy as np
                    started = time.perf_counter()
                    # Reuse the same inference/preprocessing path for Grad-CAM.
                    _, heat = self.predictors[arch].predict_pil(image, include_heatmap=True)
                    heat = np.asarray(heat)
                    if heat.ndim != 2 or not np.isfinite(heat).all() or heat.size > 4096:
                        raise ValueError("Invalid attribution map")
                    prediction["heatmap"] = np.clip(heat, 0, 1).round(5).tolist()
                    prediction["explanation_ms"] = round((time.perf_counter()-started)*1000, 3)
                else:
                    prediction["heatmap"] = None
                    prediction["explanation_ms"] = None
                outputs.append(prediction)
            return {"models": outputs, "agree": outputs[0]["predicted"] == outputs[1]["predicted"],
                    "source_revision": self.release["source_revision"]}
        finally:
            self.lock.release()
