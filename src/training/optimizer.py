"""Configuration-driven optimizer construction."""

from __future__ import annotations

from typing import Any

import torch


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]):
    name = str(config.get("optimizer", "adamw")).lower()
    kwargs = {
        "lr": float(config.get("learning_rate", 3e-4)),
        "weight_decay": float(config.get("weight_decay", 1e-4)),
        "betas": tuple(config.get("betas", [0.9, 0.999])),
    }
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    raise ValueError(f"Unsupported optimizer: {name}")
