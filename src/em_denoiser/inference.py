"""ONNX Runtime inference. Does not need PyTorch, which keeps the image small."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

STRIDE = 16  # the U-Net halves the image four times


class DenoiserSession:
    def __init__(self, path: str | Path, threads: int = 0) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(self, batch: np.ndarray) -> np.ndarray:
        """Run (N, 3, H, W) float32 input of any size, padding to a multiple of 16."""
        if batch.ndim != 4 or batch.shape[1] != 3:
            raise ValueError(f"expected (N, 3, H, W), got {batch.shape}")
        h, w = batch.shape[2:]
        pad = ((0, 0), (0, 0), (0, -h % STRIDE), (0, -w % STRIDE))
        padded = np.pad(batch, pad, mode="edge").astype(np.float32)
        return self._session.run(None, {"frames": padded})[0][..., :h, :w]
