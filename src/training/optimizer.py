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
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters: Any = trainable
    encoder_learning_rate = config.get("encoder_learning_rate")
    visual_encoder = getattr(model, "visual_encoder", None)
    if encoder_learning_rate is not None and visual_encoder is not None:
        encoder_parameters = [
            parameter for parameter in visual_encoder.parameters() if parameter.requires_grad
        ]
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        head_parameters = [
            parameter for parameter in trainable if id(parameter) not in encoder_ids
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
    if not trainable:
        raise ValueError("Model has no trainable parameters")
    if isinstance(parameters, list) and parameters and isinstance(parameters[0], dict):
        assigned = [parameter for group in parameters for parameter in group["params"]]
        assigned_ids = [id(parameter) for parameter in assigned]
        expected_ids = {id(parameter) for parameter in trainable}
        if len(assigned_ids) != len(set(assigned_ids)) or set(assigned_ids) != expected_ids:
            raise RuntimeError("Optimizer groups must contain every trainable parameter exactly once")
    if name == "adamw":
        optimizer = torch.optim.AdamW(parameters, **kwargs)
    elif name == "adam":
        optimizer = torch.optim.Adam(parameters, **kwargs)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")
    for index, group in enumerate(optimizer.param_groups):
        group.setdefault("group_name", "all_parameters" if len(optimizer.param_groups) == 1 else f"group_{index}")
    return optimizer


def optimizer_group_summary(optimizer) -> list[dict[str, Any]]:
    return [
        {
            "name": group.get("group_name", f"group_{index}"),
            "learning_rate": float(group["lr"]),
            "parameter_count": sum(parameter.numel() for parameter in group["params"]),
            "tensor_count": len(group["params"]),
        }
        for index, group in enumerate(optimizer.param_groups)
    ]
