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
        return (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=float(config.get("min_lr", 0.0)),
            ),
            "epoch",
        )
    if name == "plateau":
        minimum = config.get("min_lr", 0.0)
        if isinstance(minimum, (list, tuple)):
            minimum_lr = [float(value) for value in minimum]
        else:
            minimum_lr = float(minimum)
        if (isinstance(minimum_lr, list) and any(value < 0 for value in minimum_lr)) or (
            isinstance(minimum_lr, float) and minimum_lr < 0
        ):
            raise ValueError("training.min_lr must not be negative")
        return (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=float(config.get("scheduler_factor", 0.5)),
                patience=int(config.get("scheduler_patience", 3)),
                min_lr=minimum_lr,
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
        if "warmup_epochs" in config:
            warmup_steps = int(config["warmup_epochs"]) * optimizer_steps_per_epoch
        else:
            warmup_steps = int(config.get("warmup_steps", optimizer_steps_per_epoch))
        warmup_steps = min(max(0, warmup_steps), total_steps)
        min_lr = float(config.get("min_lr", 0.0))
        if min_lr < 0:
            raise ValueError("training.min_lr must not be negative")

        def schedule_for(base_lr: float):
            floor = min(1.0, min_lr / base_lr) if base_lr > 0 else 0.0

            def schedule(step: int) -> float:
                if warmup_steps and step < warmup_steps:
                    return (step + 1) / warmup_steps
                progress = (step - warmup_steps) / max(
                    1, total_steps - warmup_steps
                )
                cosine = 0.5 * (
                    1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0))
                )
                return floor + (1.0 - floor) * cosine

            return schedule

        schedules = [
            schedule_for(float(group["lr"])) for group in optimizer.param_groups
        ]
        return torch.optim.lr_scheduler.LambdaLR(optimizer, schedules), "batch"
    raise ValueError(f"Unsupported scheduler: {name}")
