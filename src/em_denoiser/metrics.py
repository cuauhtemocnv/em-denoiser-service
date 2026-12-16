"""Image quality metrics."""

import numpy as np
from skimage.metrics import structural_similarity


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    return float(10 * np.log10(1 / np.mean((pred - target) ** 2)))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    return float(structural_similarity(pred, target, data_range=1.0))


def iou(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    p, t = pred > threshold, target > threshold
    return float((p & t).sum() / (p | t).sum())


def summarise(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Mean metrics over (N, 1, H, W) arrays."""
    pairs = [(p[0], t[0]) for p, t in zip(pred, target, strict=True)]
    return {
        f.__name__: round(float(np.mean([f(p, t) for p, t in pairs])), 4) for f in (psnr, ssim, iou)
    }
