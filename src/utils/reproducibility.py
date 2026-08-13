"""Deterministic seeding and environment capture."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any

import numpy as np
import torch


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
    cuda_version = torch.version.cuda if torch.cuda.is_available() else None
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "seed": seed,
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda": cuda_version,
        "gpu": gpu_name,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
