import io

import numpy as np
import pytest
from PIL import Image

from em_denoiser.data import make_sample
from em_denoiser.metrics import iou

TEST_SEED = 3_000_000


def upload(*frames: bytes) -> list:
    return [("files", (f"{i}.png", frame, "image/png")) for i, frame in enumerate(frames)]


def decode(response) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(response.content)), dtype=np.float32) / 255


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models": ["fp32", "int8"]}


@pytest.mark.parametrize("precision", ["fp32", "int8"])
@pytest.mark.parametrize("bits", [8, 16])
def test_recovers_circle(client, to_png, precision, bits):
    noisy, clean = make_sample(TEST_SEED)
    response = client.post(
        "/denoise", params={"precision": precision}, files=upload(*(to_png(f, bits) for f in noisy))
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-precision"] == precision
    assert iou(decode(response), clean[0]) > 0.9


def test_single_frame_with_odd_size(client, to_png):
    response = client.post("/denoise", files=upload(to_png(np.zeros((101, 67)))))
    assert response.status_code == 200
    assert decode(response).shape == (101, 67)


def test_rejects_two_frames(client, to_png):
    frame = to_png(np.zeros((32, 32)))
    assert client.post("/denoise", files=upload(frame, frame)).status_code == 422


def test_rejects_different_sizes(client, to_png):
    small, large = to_png(np.zeros((32, 32))), to_png(np.zeros((48, 48)))
    assert client.post("/denoise", files=upload(small, small, large)).status_code == 422


def test_rejects_non_image(client):
    assert client.post("/denoise", files=upload(b"not an image")).status_code == 415


def test_rejects_truncated_image(client, to_png):
    raw = to_png(np.random.default_rng(0).random((64, 64)))
    assert client.post("/denoise", files=upload(raw[: len(raw) // 2])).status_code == 415


def test_rejects_large_side(client, to_png):
    assert client.post("/denoise", files=upload(to_png(np.zeros((8, 2049))))).status_code == 413


def test_rejects_large_upload(client):
    assert client.post("/denoise", files=upload(bytes(4 * 1024 * 1024 + 1))).status_code == 413


def test_rejects_unknown_precision(client, to_png):
    response = client.post(
        "/denoise", params={"precision": "int4"}, files=upload(to_png(np.zeros((32, 32))))
    )
    assert response.status_code == 422
