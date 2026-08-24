"""Configuration-driven optimizer construction."""

from __future__ import annotations

from typing import Any

import torch


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]):
    name = str(config.get("optimizer", "adamw")).lower()
    learning_rate = float(config.get("learning_rate", 3e-4))
    kwargs = {
        "lr": learning_rate,
        "weight_decay": float(config.get("weight_decay", 1e-4)),
        "betas": tuple(config.get("betas", [0.9, 0.999])),
    }
    parameters: Any = model.parameters()
    encoder_learning_rate = config.get("encoder_learning_rate")
    visual_encoder = getattr(model, "visual_encoder", None)
    if encoder_learning_rate is not None and visual_encoder is not None:
        encoder_parameters = list(visual_encoder.parameters())
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        head_parameters = [
            parameter for parameter in model.parameters() if id(parameter) not in encoder_ids
        ]
        parameters = [
            {
                "params": encoder_parameters,
                "lr": float(encoder_learning_rate),
                "group_name": "visual_encoder",
            },
            {
                "params": head_parameters,
                "lr": learning_rate,
                "group_name": "sequence_head",
            },
        ]
    if name == "adamw":
        return torch.optim.AdamW(parameters, **kwargs)
    if name == "adam":
        return torch.optim.Adam(parameters, **kwargs)
    raise ValueError(f"Unsupported optimizer: {name}")
