"""ImageClass — FastAPI backend.

Serves the single-page UI and exposes a small prediction API around
``Model.keras`` (a Keras 3 Sequential CNN trained on six natural-scene classes).

Run from this folder:
    uvicorn app:app --reload
"""

from __future__ import annotations

import io
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODEL_PATH = ROOT_DIR / "Model.keras"
STATIC_DIR = BASE_DIR / "static"

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMG_SIZE = (180, 180)
MAX_UPLOAD = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

_model = None
_engine_error: str | None = None
_model_lock = threading.Lock()


def load_model() -> None:
    """Load the Keras model once at startup and keep any error for /api/health."""
    global _model, _engine_error
    try:
        import keras

        _model = keras.models.load_model(MODEL_PATH, compile=False)
        _engine_error = None
    except Exception as exc:  # pragma: no cover - depends on local environment
        _model = None
        _engine_error = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield
    global _model
    _model = None


app = FastAPI(
    title="ImageClass API",
    description="Six-class natural scene classifier",
    version="1.0.0",
    lifespan=lifespan,
)


def _read_image(data: bytes) -> np.ndarray:
    """Validate, resize and normalize an uploaded image into a model batch."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="That file is not a readable image.") from exc

    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The image could not be decoded.") from exc

    return arr[None, ...]


@app.get("/api/health")
def health() -> dict:
    engine = None
    if _model is not None:
        try:
            import keras

            engine = keras.__version__
        except Exception:  # pragma: no cover
            engine = "unknown"

    return {
        "status": "ok" if _model is not None else "degraded",
        "model_loaded": _model is not None,
        "engine": engine,
        "error": _engine_error,
        "classes": list(CLASS_NAMES),
        "input_size": list(IMG_SIZE),
        "max_upload_mb": MAX_UPLOAD // (1024 * 1024),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=_engine_error
            or "The model engine is not loaded. Install TensorFlow and restart the server.",
        )

    content_type = file.content_type or ""
    if content_type not in ALLOWED_TYPES and content_type not in {
        "image/jpg",
        "application/octet-stream",
    }:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a JPG, PNG, WebP or BMP image.",
        )

    data = await file.read(MAX_UPLOAD + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than {MAX_UPLOAD // (1024 * 1024)} MB.",
        )

    batch = _read_image(data)

    started = time.perf_counter()
    with _model_lock:
        probabilities = np.asarray(_model.predict(batch, verbose=0)[0], dtype=np.float32)
    took_ms = (time.perf_counter() - started) * 1000

    order = np.argsort(probabilities)[::-1]
    predictions = [
        {
            "class": CLASS_NAMES[int(index)],
            "probability": round(float(probabilities[int(index)]), 6),
        }
        for index in order
    ]

    return {
        "top": predictions[0],
        "predictions": predictions,
        "took_ms": round(took_ms, 1),
        "image": {
            "filename": file.filename or "upload",
            "bytes": len(data),
        },
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
