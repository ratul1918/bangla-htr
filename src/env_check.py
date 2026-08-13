"""
Alias script for src/environment_check.py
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

from src.environment_check import run_environment_check

if __name__ == "__main__":
    run_environment_check()
