"""Qualitative prediction figures stratified by target length."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

plt.rcParams["font.sans-serif"] = [
    "Noto Sans Bengali",
    "Bangla MN",
    "Kohinoor Bangla",
    "Nirmala UI",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_prediction_samples(
    predictions: pd.DataFrame,
    output_path: str | Path,
    samples_per_group: int = 3,
    seed: int = 42,
) -> None:
    sampled = []
    for group in ("short", "medium", "long"):
        subset = predictions[predictions["length_group"] == group]
        if len(subset):
            sampled.append(subset.sample(min(samples_per_group, len(subset)), random_state=seed))
    if not sampled:
        return
    frame = pd.concat(sampled, ignore_index=True)
    figure, axes = plt.subplots(len(frame), 1, figsize=(11, 2.0 * len(frame)), squeeze=False)
    for axis, (_, row) in zip(axes.flat, frame.iterrows(), strict=True):
        with Image.open(row["image_path"]) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        status = "correct" if row["exact_match"] else "incorrect"
        axis.set_title(
            f"GT: {row['ground_truth']} | Prediction: {row['prediction']} | "
            f"{status} | CER={row['sample_cer']:.3f}",
            fontsize=9,
        )
        axis.axis("off")
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)
