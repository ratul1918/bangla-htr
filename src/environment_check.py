"""
Environment and Dependency Diagnostic Verification Script for Bangla-HTR.
Auto-detects and switches to .venv if invoked with system/Homebrew Python.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Always change working directory to project root
os.chdir(str(PROJECT_ROOT))

# Auto-switch to local .venv Python if invoked with global/Homebrew Python
venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
    if not os.environ.get("_BANGLA_HTR_VENV_SWITCHED"):
        os.environ["_BANGLA_HTR_VENV_SWITCHED"] = "1"
        os.execv(str(venv_python), [str(venv_python), "src/environment_check.py"])

# Perform explicit package imports
import matplotlib
import numpy
import pandas
import PIL
import torch
import torchvision
import tqdm
import yaml

from src.metrics import calculate_cer, calculate_exact_match, calculate_wer


def run_environment_check():
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    
    if torch.cuda.is_available():
        selected_device = "cuda"
    elif mps_available:
        selected_device = "mps"
    else:
        selected_device = "cpu"

    print("=" * 60)
    print("           BANGLA-HTR ENVIRONMENT CHECK           ")
    print("=" * 60)
    print(f"Python executable:  {sys.executable}")
    print(f"Python version:     {sys.version.split()[0]}")
    print(f"PyTorch version:    {torch.__version__}")
    print(f"Torchvision version:{torchvision.__version__}")
    print(f"NumPy version:      {numpy.__version__}")
    print(f"Pandas version:     {pandas.__version__}")
    print(f"Pillow version:     {PIL.__version__}")
    print(f"Matplotlib version: {matplotlib.__version__}")
    print(f"tqdm version:       {tqdm.__version__}")
    print(f"PyYAML version:     {yaml.__version__}")
    print(f"MPS available:      {mps_available}")
    print(f"MPS built:          {mps_built}")
    print(f"Selected device:    {selected_device}")
    sample = ["বাংলা"]
    assert calculate_cer(sample, sample) == 0.0
    assert calculate_wer(sample, sample) == 0.0
    assert calculate_exact_match(sample, sample) == 100.0
    print("=" * 60)
    print("All required package imports verified successfully.")
    print("=" * 60)

if __name__ == "__main__":
    run_environment_check()
