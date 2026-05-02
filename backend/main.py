from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Final

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

CLASS_NAMES: Final[list[str]] = [
    "bacterial_leaf_blight",
    "blast",
    "brownspot",
]

IMAGE_SIZE: Final[tuple[int, int]] = (224, 224)
MAX_UPLOAD_BYTES: Final[int] = 10 * 1024 * 1024  # 10MB


class PredictResponse(BaseModel):
    predicted_class: str = Field(..., description="Predicted rice disease class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability score for the predicted class")


def _default_model_path() -> Path:
    base_dir = Path(__file__).resolve().parent
    return base_dir / "model" / "rice_disease_model.h5"


def _load_model(model_path: Path) -> tf.keras.Model:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    # Ensure the model is loaded only once and kept in memory.
    return tf.keras.models.load_model(str(model_path))


def _preprocess_image(image_bytes: bytes) -> np.ndarray:
    try:
        image = Image.open(BytesIO(image_bytes))
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=415, detail="Unsupported image format") from exc

    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", str(_default_model_path()))).expanduser().resolve()
    try:
        app.state.model = _load_model(model_path)
    except Exception as exc:
        # Fail fast at startup if model cannot be loaded.
        raise RuntimeError(f"Failed to load model from {model_path}: {exc}") from exc

    app.state.predict_lock = threading.Lock()
    yield


app = FastAPI(title="Rice Disease Classification API", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "API running"}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image uploads are supported")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_BYTES} bytes)")

    input_tensor = _preprocess_image(image_bytes)

    model: tf.keras.Model = app.state.model
    lock: threading.Lock = app.state.predict_lock

    with lock:
        preds = model.predict(input_tensor, verbose=0)

    probs = np.asarray(preds).reshape(-1)
    if probs.size != len(CLASS_NAMES):
        raise HTTPException(status_code=500, detail="Model output shape does not match expected class count")

    idx = int(np.argmax(probs))
    predicted_class = CLASS_NAMES[idx]
    confidence = float(probs[idx])

    return JSONResponse(content=PredictResponse(predicted_class=predicted_class, confidence=confidence).model_dump())
