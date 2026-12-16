"""Compare quality, size and CPU latency of the float32 and int8 models."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from em_denoiser.data import make_batch
from em_denoiser.inference import DenoiserSession
from em_denoiser.metrics import summarise

TEST_SEED = 2_000_000  # never used for training or calibration


def latency_ms(sessions: dict, batch: np.ndarray, runs: int) -> dict[str, dict[str, float]]:
    """Time the models in alternation, so background load affects them equally."""
    times: dict[str, list[float]] = {name: [] for name in sessions}
    for i in range(runs + 10):
        for name, session in sessions.items():
            start = time.perf_counter()
            session.run(batch)
            if i >= 10:
                times[name].append((time.perf_counter() - start) * 1000)
    return {
        name: {"p50": round(float(np.median(t)), 2), "p95": round(float(np.percentile(t, 95)), 2)}
        for name, t in times.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    noisy, clean = make_batch(TEST_SEED, args.samples)
    paths = sorted(args.models.glob("*_*.onnx"))
    sessions = {p.stem.replace("_", " "): DenoiserSession(p, args.threads) for p in paths}

    results = {
        "machine": {"cpu": platform.processor(), "threads": args.threads},
        "quality": {
            "mean of 3 frames": summarise(noisy.mean(axis=1, keepdims=True), clean),
            "median of 3 frames": summarise(np.median(noisy, axis=1, keepdims=True), clean),
            **{name: summarise(s.run(noisy), clean) for name, s in sessions.items()},
        },
        "size_kb": {
            n: round(p.stat().st_size / 1024, 1) for n, p in zip(sessions, paths, strict=True)
        },
        "latency_ms": {
            f"{side}x{side}": latency_ms(
                sessions, np.random.default_rng(0).random((1, 3, side, side), np.float32), args.runs
            )
            for side in (128, 512)
        },
    }
    print(json.dumps(results, indent=2))
    (args.models / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
