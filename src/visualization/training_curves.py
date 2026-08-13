"""High-resolution, undecorated PNG/PDF training curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training_curves(history: pd.DataFrame, output_stem: str | Path) -> None:
    required = {"epoch", "train_loss", "val_loss", "val_cer", "val_wer", "learning_rate"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Training history is missing columns: {sorted(missing)}")
    output = Path(output_stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(history["epoch"], history["train_loss"], label="Training")
    axes[0, 0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[0, 0].set(xlabel="Epoch", ylabel="CTC loss")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(history["epoch"], history["val_cer"])
    axes[0, 1].set(xlabel="Epoch", ylabel="Validation CER")
    axes[1, 0].plot(history["epoch"], history["val_wer"])
    axes[1, 0].set(xlabel="Epoch", ylabel="Validation WER")
    axes[1, 1].plot(history["epoch"], history["learning_rate"])
    axes[1, 1].set(xlabel="Epoch", ylabel="Learning rate")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(figure)
