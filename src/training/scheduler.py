"""Learning-rate schedulers, including linear warmup plus cosine decay."""

from __future__ import annotations

import math
from typing import Any

import torch


def build_scheduler(optimizer, config: dict[str, Any], batches_per_epoch: int):
    name = str(config.get("scheduler", "cosine")).lower()
    epochs = int(config.get("scheduler_epochs", config.get("epochs", 100)))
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
        raw_floors = config.get("min_lrs")
        scalar_floor = float(config.get("min_lr", 0.0))
        if scalar_floor < 0:
            raise ValueError("training.min_lr must not be negative")
        if isinstance(raw_floors, dict):
            known = {str(group.get("group_name", index)) for index, group in enumerate(optimizer.param_groups)}
            unknown = set(raw_floors) - known
            if unknown:
                raise ValueError(f"training.min_lrs contains unknown groups: {sorted(unknown)}")
            floors = [float(raw_floors.get(group.get("group_name", index), scalar_floor))
                      for index, group in enumerate(optimizer.param_groups)]
        elif isinstance(raw_floors, (list, tuple)):
            if len(raw_floors) != len(optimizer.param_groups):
                raise ValueError("training.min_lrs must have one value per optimizer group")
            floors = [float(value) for value in raw_floors]
        elif raw_floors is None:
            floors = [scalar_floor] * len(optimizer.param_groups)
        else:
            raise ValueError("training.min_lrs must be a mapping or sequence")
        if any(value < 0 for value in floors):
            raise ValueError("training.min_lrs must not contain negative values")
        for floor, group in zip(floors, optimizer.param_groups, strict=True):
            if floor > float(group["lr"]):
                raise ValueError(
                    f"Minimum LR for {group.get('group_name')} exceeds its initial LR"
                )

        stages = config.get("fine_tuning_stages") or []

        def stage_multiplier(step: int, group_name: str) -> float:
            if not stages:
                return 1.0
            remaining = step // optimizer_steps_per_epoch + 1
            for stage in stages:
                duration = stage.get("duration_epochs")
                if duration is None:
                    selected = stage
                    break
                duration = int(duration)
                if duration < 1:
                    raise ValueError("fine_tuning_stages duration_epochs must be positive")
                if remaining <= duration:
                    selected = stage
                    break
                remaining -= duration
            else:
                selected = {}
            multipliers = selected.get("lr_multipliers", {})
            value = multipliers.get(group_name, selected.get("lr_multiplier", 1.0))
            value = float(value)
            if value < 0:
                raise ValueError("fine_tuning stage LR multipliers must not be negative")
            return value

        def schedule_for(base_lr: float, minimum_lr: float, group_name: str):
            floor = min(1.0, minimum_lr / base_lr) if base_lr > 0 else 0.0

            def schedule(step: int) -> float:
                multiplier = stage_multiplier(step, group_name)
                if warmup_steps and step < warmup_steps:
                    progress = (step + 1) / warmup_steps
                    return progress * multiplier
                progress = (step - warmup_steps) / max(
                    1, total_steps - warmup_steps
                )
                cosine = 0.5 * (
                    1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0))
                )
                return floor + (1.0 - floor) * cosine * multiplier

            return schedule

        schedules = [schedule_for(float(group["lr"]), floor, str(group.get("group_name", index)))
                     for index, (group, floor) in enumerate(zip(optimizer.param_groups, floors, strict=True))]
        return torch.optim.lr_scheduler.LambdaLR(optimizer, schedules), "batch"
    raise ValueError(f"Unsupported scheduler: {name}")
