"""FastAPI service: upload one or three noisy frames, get a denoised PNG back."""

import io
import os
import time
from contextlib import asynccontextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from PIL import Image, UnidentifiedImageError

from em_denoiser.inference import DenoiserSession

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MAX_TOTAL_BYTES = 4 * 1024 * 1024  # AWS Lambda accepts 6 MB after base64 encoding
MAX_SIDE = 2048


class Precision(StrEnum):
    fp32 = "fp32"
    int8 = "int8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = {
        p.value: DenoiserSession(MODEL_DIR / f"unet_{p.value}.onnx") for p in Precision
    }
    yield


app = FastAPI(title="EM denoiser", version="0.1.0", lifespan=lifespan)


def read_frame(raw: bytes) -> np.ndarray:
    """Decode an 8- or 16-bit image to greyscale float32 in [0, 1]."""
    try:
        img = Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "TIFF"))
        if max(img.size) > MAX_SIDE:
            raise HTTPException(413, f"images may be at most {MAX_SIDE} pixels per side")
        if img.mode.startswith("I"):
            return np.clip(np.asarray(img, dtype=np.float32) / 65535, 0, 1)
        return np.asarray(img.convert("L"), dtype=np.float32) / 255
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(415, "each file must be a readable PNG, JPEG or TIFF") from exc


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "models": sorted(request.app.state.models)}


@app.post("/denoise", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def denoise(
    request: Request,
    files: Annotated[list[UploadFile], File(description="One or three frames")],
    precision: Annotated[Precision, Query()] = Precision.fp32,
) -> Response:
    if len(files) not in (1, 3):
        raise HTTPException(422, "send one frame, or three frames of the same object")
    if sum(f.size or 0 for f in files) > MAX_TOTAL_BYTES:
        raise HTTPException(413, "uploads may total at most 4 MB")

    frames = [read_frame(f.file.read()) for f in files]
    if len({f.shape for f in frames}) != 1:
        raise HTTPException(422, "all frames must have the same size")
    if len(frames) == 1:
        frames *= 3

    start = time.perf_counter()
    out = request.app.state.models[precision.value].run(np.stack(frames)[None])[0, 0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    buffer = io.BytesIO()
    Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8)).save(buffer, "PNG")
    headers = {"X-Inference-Ms": f"{elapsed_ms:.2f}", "X-Precision": precision.value}
    return Response(buffer.getvalue(), media_type="image/png", headers=headers)
