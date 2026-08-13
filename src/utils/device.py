"""CUDA/MPS/CPU selection with safe hardware reporting."""

from __future__ import annotations

from typing import Any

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
    result: dict[str, Any] = {
        "selected": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result.update(name=props.name, total_memory_gib=round(props.total_memory / 2**30, 2))
    elif device.type == "mps":
        result["name"] = "Apple Metal Performance Shaders"
    else:
        result["name"] = "CPU"
    return result
