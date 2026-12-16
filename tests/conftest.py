import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from em_denoiser.api import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def to_png():
    def encode(frame: np.ndarray, bits: int = 8) -> bytes:
        dtype, scale = (np.uint8, 255) if bits == 8 else (np.uint16, 65535)
        buffer = io.BytesIO()
        Image.fromarray((frame * scale).round().astype(dtype)).save(buffer, "PNG")
        return buffer.getvalue()

    return encode
