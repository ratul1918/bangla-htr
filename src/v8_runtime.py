"""Small hydrated runtime utilities used by the V8 command-line pipeline."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def select_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> dict[str, Any]:
    result = {"selected": str(device), "cuda_available": torch.cuda.is_available(),
              "mps_available": torch.backends.mps.is_available()}
    result["name"] = (
        torch.cuda.get_device_name(device) if device.type == "cuda"
        else "Apple Metal Performance Shaders" if device.type == "mps" else "CPU"
    )
    return result


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def environment_metadata(seed: int) -> dict[str, Any]:
    return {"seed": seed, "python": sys.version.split()[0], "pytorch": torch.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(), "machine": platform.machine()}


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def append_csv(path: str | Path, row: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    exists = output.exists()
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class EarlyStopping:
    def __init__(self, patience: int = 10, mode: str = "min", min_delta: float = 0.0) -> None:
        if patience < 1 or mode not in {"min", "max"}:
            raise ValueError("Invalid early-stopping configuration")
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best = float("inf") if mode == "min" else float("-inf")
        self.bad_epochs = 0

    def update(self, value: float) -> tuple[bool, bool]:
        improved = value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta
        if improved:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"patience": self.patience, "mode": self.mode, "min_delta": self.min_delta,
                "best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            self.best = float(state.get("best", self.best))
            self.bad_epochs = int(state.get("bad_epochs", self.bad_epochs))


def plot_training_curves(history: pd.DataFrame, output_stem: str | Path) -> None:
    output = Path(output_stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(history["epoch"], history["train_loss"], label="Training")
    axes[0, 0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(history["epoch"], history["val_cer"])
    axes[1, 0].plot(history["epoch"], history["val_wer"])
    axes[1, 1].plot(history["epoch"], history["learning_rate"])
    for axis, label in zip(axes.flat, ("CTC loss", "Validation CER", "Validation WER", "Learning rate"), strict=True):
        axis.set(xlabel="Epoch", ylabel=label)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
