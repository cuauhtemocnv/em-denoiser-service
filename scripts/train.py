"""Train a denoiser and export it to ONNX (float32)."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from em_denoiser.data import make_batch
from em_denoiser.model import MODELS


def weighted_mse(out: torch.Tensor, target: torch.Tensor, weight: float = 10.0) -> torch.Tensor:
    """Loss from EM-Circle-Denoiser: errors inside the circle count ten times more."""
    fg = target > 0.1
    return F.mse_loss(out[~fg], target[~fg]) + weight * F.mse_loss(out[fg], target[fg])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=MODELS, default="unet")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()

    torch.manual_seed(0)
    noisy, clean = map(torch.from_numpy, make_batch(0, args.samples))
    model = MODELS[args.arch]()
    loss_fn = weighted_mse if args.arch == "original" else F.binary_cross_entropy
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = -(-args.samples // 32)
    if args.arch == "original":
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=4e-3, total_steps=args.epochs * batches
        )

    for epoch in range(args.epochs):
        losses = []
        for idx in torch.randperm(args.samples).split(32):
            loss = loss_fn(model(noisy[idx]), clean[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}: loss {sum(losses) / len(losses):.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.eval()
    dims = {0: "batch", 2: "height", 3: "width"}
    torch.onnx.export(
        model,
        (noisy[:1],),
        str(args.out / f"{args.arch}_fp32.onnx"),
        input_names=["frames"],
        output_names=["denoised"],
        dynamic_axes={"frames": dims, "denoised": dims},
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    main()
