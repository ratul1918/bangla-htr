#!/usr/bin/env python3
"""Fail-fast validation for a local NVIDIA/PyTorch training environment."""

from __future__ import annotations

import json
import platform
import sys

import torch


def inspect_cuda() -> dict:
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "pytorch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if not torch.cuda.is_available():
        return report

    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "compute_capability": f"{properties.major}.{properties.minor}",
                "total_memory_gib": round(total_bytes / 2**30, 2),
                "free_memory_gib": round(free_bytes / 2**30, 2),
            }
        )
    report["devices"] = devices

    # A successful allocation and kernel run catches installations where CUDA
    # is reported but the driver/runtime cannot execute training operations.
    left = torch.ones((32, 32), device="cuda")
    right = torch.ones((32, 32), device="cuda")
    result = left @ right
    torch.cuda.synchronize()
    report["cuda_kernel_test"] = bool(result[0, 0].item() == 32.0)
    return report


def main() -> None:
    report = inspect_cuda()
    print(json.dumps(report, indent=2))
    if not report["cuda_available"]:
        raise SystemExit(
            "CUDA is unavailable. Install an NVIDIA driver and a CUDA-enabled "
            "PyTorch build before starting local GPU training."
        )
    if not report.get("cuda_kernel_test"):
        raise SystemExit("CUDA was detected, but the allocation/kernel test failed")
    print("LOCAL GPU CHECK PASS")


if __name__ == "__main__":
    main()
