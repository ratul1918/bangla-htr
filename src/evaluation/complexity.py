"""Parameter, size, latency, and throughput measurements."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.models.factory import count_parameters


@torch.no_grad()
def measure_complexity(
    model: torch.nn.Module,
    device: torch.device,
    image_height: int = 64,
    image_width: int = 512,
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, Any]:
    model.eval()
    images = torch.randn(1, 1, image_height, image_width, device=device)
    widths = torch.tensor([image_width], device=device)
    for _ in range(warmup):
        model(images, widths)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        model(images, widths)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - started) * 1000 / repeats
    return {
        **count_parameters(model),
        "latency_ms_batch1": latency_ms,
        "throughput_samples_per_second": 1000 / latency_ms,
        "flops_macs": "NOT MEASURED (optional profiler dependency not installed)",
        "input_height": image_height,
        "input_width": image_width,
        "device": str(device),
    }
