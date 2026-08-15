"""Learning-rate schedulers, including linear warmup plus cosine decay."""

from __future__ import annotations

import math
from typing import Any

import torch


def build_scheduler(optimizer, config: dict[str, Any], batches_per_epoch: int):
    name = str(config.get("scheduler", "cosine")).lower()
    epochs = int(config.get("epochs", 100))
    accumulation_steps = int(config.get("gradient_accumulation_steps", 1))
    if accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    optimizer_steps_per_epoch = max(1, math.ceil(batches_per_epoch / accumulation_steps))
    if name in {"none", "null"}:
        return None, "epoch"
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs), "epoch"
    if name == "plateau":
        return (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=float(config.get("scheduler_factor", 0.5)),
                patience=int(config.get("scheduler_patience", 3)),
            ),
            "metric",
        )
    if name == "onecycle":
        return (
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=float(config.get("learning_rate", 3e-4)),
                epochs=epochs,
                steps_per_epoch=optimizer_steps_per_epoch,
            ),
            "batch",
        )
    if name == "warmup_cosine":
        total_steps = max(1, epochs * optimizer_steps_per_epoch)
        warmup_steps = int(config.get("warmup_steps", optimizer_steps_per_epoch))

        def schedule(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule), "batch"
    raise ValueError(f"Unsupported scheduler: {name}")
