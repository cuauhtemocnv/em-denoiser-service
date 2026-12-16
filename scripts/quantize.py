"""Post-training static int8 quantization with ONNX Runtime."""

import argparse
import tempfile
from pathlib import Path

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from em_denoiser.data import make_sample

CALIBRATION_SEED = 1_000_000  # never used for training or testing


class Calibration(CalibrationDataReader):
    def __init__(self, count: int) -> None:
        self._seeds = iter(range(CALIBRATION_SEED, CALIBRATION_SEED + count))

    def get_next(self) -> dict | None:
        seed = next(self._seeds, None)
        return None if seed is None else {"frames": make_sample(seed)[0][None]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--arch", default="unet")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        # Symbolic shape inference cannot follow the U-Net's resizes with a free image size.
        quant_pre_process(
            str(args.models / f"{args.arch}_fp32.onnx"), str(prepared), skip_symbolic_shape=True
        )
        quantize_static(
            str(prepared),
            str(args.models / f"{args.arch}_int8.onnx"),
            Calibration(args.samples),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )


if __name__ == "__main__":
    main()
