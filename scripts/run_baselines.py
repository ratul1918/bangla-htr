#!/usr/bin/env python3
"""Launch required baselines with identical immutable splits."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    configs = [
        "configs/baseline_crnn.yaml",
        "configs/baseline_bilstm.yaml",
        "configs/transformer_ctc.yaml",
    ]
    for config in configs:
        command = [sys.executable, "scripts/train.py", "--config", config]
        if args.smoke_test:
            command.append("--smoke-test")
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
