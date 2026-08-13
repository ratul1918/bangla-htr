"""Length and writer robustness plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_length_analysis(frame: pd.DataFrame, output_stem: str | Path) -> None:
    output = Path(output_stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    axis.bar(frame["length_group"], frame["cer"], color="0.35")
    axis.set(xlabel="Target grapheme-length group", ylabel="CER")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_writer_cer(frame: pd.DataFrame, output_stem: str | Path) -> None:
    if frame.empty:
        return
    output = Path(output_stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values("cer").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(7, 3.8))
    axis.plot(range(len(ordered)), ordered["cer"], marker="o", markersize=3)
    axis.set(xlabel="Held-out writer (ordered by CER)", ylabel="CER")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(figure)
