"""Simulated EM-style images of circles.

Same steps as EM-Circle-Denoiser (shift, defocus, astigmatic blur, MTF, Gaussian
noise, triangle distractors), but every sample is reproducible from its seed.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.draw import disk, polygon


def make_circle(rng: np.random.Generator, size: int) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.float32)
    r = int(rng.integers(size // 6, size // 4))
    centre = rng.integers(r, size - r, size=2)
    img[disk(tuple(centre), r, shape=img.shape)] = 1.0
    return img


def add_triangle(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    pts = rng.integers(0, img.shape[0], size=(3, 2))
    img = img.copy()
    img[polygon(pts[:, 0], pts[:, 1], shape=img.shape)] = 1.0
    return img


def apply_mtf(img: np.ndarray, mtf_sigma: float = 0.3) -> np.ndarray:
    """Attenuate high spatial frequencies, as a camera does."""
    rows, cols = img.shape
    y, x = np.ogrid[:rows, :cols]
    radius = np.hypot(x - cols // 2, y - rows // 2)
    mtf = np.exp(-((radius / (rows * mtf_sigma)) ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(img)) * mtf
    return np.clip(np.fft.ifft2(np.fft.ifftshift(spectrum)).real, 0, 1)


def add_em_effects(
    rng: np.random.Generator, img: np.ndarray, noise: float = 0.05, max_shift: int = 2
) -> np.ndarray:
    img = shift(img, rng.integers(-max_shift, max_shift + 1, size=2), order=0)
    img = gaussian_filter(img, rng.uniform(0.5, 1.5))
    img = gaussian_filter(img, rng.uniform(0.8, 1.2, size=2))
    img = apply_mtf(img)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1)


def make_sample(
    seed: int, size: int = 128, noise: float = 0.05, triangle_prob: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    """Return (noisy, clean) with shapes (3, size, size) and (1, size, size)."""
    rng = np.random.default_rng(seed)
    clean = make_circle(rng, size)
    frames = []
    for _ in range(3):
        img = add_triangle(rng, clean) if rng.random() < triangle_prob else clean
        frames.append(add_em_effects(rng, img, noise))
    return np.stack(frames).astype(np.float32), clean[None]


def make_batch(first_seed: int, count: int, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    samples = [make_sample(first_seed + i, **kwargs) for i in range(count)]
    return np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])
