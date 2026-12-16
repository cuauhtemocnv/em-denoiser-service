"""Draw example inputs and outputs for the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from em_denoiser.data import make_batch
from em_denoiser.inference import DenoiserSession

FIRST_SEED = 2_000_000  # the first test images, not a hand-picked selection


def main() -> None:
    noisy, clean = make_batch(FIRST_SEED, 4)
    columns = {f"noisy frame {i + 1}": noisy[:, i] for i in range(3)}
    columns["mean of 3"] = noisy.mean(axis=1)
    for title, name in (("original", "original_fp32"), ("U-Net int8", "unet_int8")):
        columns[title] = DenoiserSession(Path("models") / f"{name}.onnx").run(noisy)[:, 0]
    columns["ground truth"] = clean[:, 0]

    fig, axes = plt.subplots(len(noisy), len(columns), figsize=(11, 6.5))
    for row, row_axes in enumerate(axes):
        for ax, (title, images) in zip(row_axes, columns.items(), strict=True):
            ax.imshow(np.clip(images[row], 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title, fontsize=10)
    fig.tight_layout(pad=0.4)
    fig.savefig("docs/examples.png", dpi=110)


if __name__ == "__main__":
    main()
