"""
Hardware Device Selection and Diagnostic Utility for Apple Silicon MPS, NVIDIA CUDA, and CPU.
"""

import os
import sys
import platform
from typing import Dict, Any

# Enable PyTorch MPS fallback for ops not yet natively implemented on MPS
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

try:
    import torch
except ImportError:
    torch = None

def get_device() -> torch.device:
    """
    Selects hardware device with priority:
    1. NVIDIA CUDA (if available)
    2. Apple Silicon MPS (if available)
    3. CPU fallback
    Returns PyTorch device object.
    """
    if torch is None:
        return "cpu"

    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def get_device_info() -> Dict[str, Any]:
    """
    Reports detailed environment hardware diagnostics:
    PyTorch version, Python version, OS, machine architecture,
    CUDA availability, MPS availability, and selected device.
    """
    cuda_avail = torch.cuda.is_available() if torch else False
    mps_avail = torch.backends.mps.is_available() if torch else False
    selected_device = get_device()

    info = {
        "pytorch_version": torch.__version__ if torch else "Not Installed",
        "python_version": sys.version.split()[0],
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "cuda_available": cuda_avail,
        "cuda_device_count": torch.cuda.device_count() if cuda_avail else 0,
        "mps_available": mps_avail,
        "selected_device": str(selected_device)
    }

    return info

def print_device_info():
    """Prints a formatted summary of hardware device diagnostics."""
    info = get_device_info()
    print("="*65)
    print("                HARDWARE DEVICE DIAGNOSTICS                ")
    print("="*65)
    print(f"  PyTorch Version    : {info['pytorch_version']}")
    print(f"  Python Version     : {info['python_version']}")
    print(f"  Operating System   : {info['os']} ({info['architecture']})")
    print(f"  NVIDIA CUDA Avail  : {info['cuda_available']}")
    print(f"  Apple MPS Avail    : {info['mps_available']}")
    print(f"  Selected Device    : {info['selected_device'].upper()}")
    print("="*65)

if __name__ == "__main__":
    print_device_info()
