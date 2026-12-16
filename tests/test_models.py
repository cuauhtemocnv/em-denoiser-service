from pathlib import Path

import numpy as np
import pytest

from em_denoiser.data import make_batch, make_sample
from em_denoiser.inference import DenoiserSession
from em_denoiser.metrics import summarise


def test_samples_are_reproducible():
    for a, b in zip(make_sample(7), make_sample(7), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def quality():
    noisy, clean = make_batch(4_000_000, 40)
    scores = {"mean": summarise(noisy.mean(axis=1, keepdims=True), clean)}
    for precision in ("fp32", "int8"):
        session = DenoiserSession(Path("models") / f"unet_{precision}.onnx")
        scores[precision] = summarise(session.run(noisy), clean)
    return scores


def test_beats_averaging(quality):
    assert quality["fp32"]["iou"] > quality["mean"]["iou"]
    assert quality["fp32"]["psnr"] > quality["mean"]["psnr"]


def test_quantization_keeps_quality(quality):
    assert quality["int8"]["iou"] > quality["fp32"]["iou"] - 0.01


def test_rejects_wrong_shape():
    with pytest.raises(ValueError, match="expected"):
        DenoiserSession("models/unet_int8.onnx").run(np.zeros((1, 1, 32, 32), np.float32))
