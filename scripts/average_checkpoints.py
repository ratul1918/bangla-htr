#!/usr/bin/env python3
"""Create one model-only checkpoint by averaging compatible top checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.checkpoint import average_model_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoints", nargs="+", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = args.checkpoints
    if args.run_dir:
        paths = sorted(args.run_dir.glob("top_epoch_*_cer_*.pt"))
        if len(paths) != 3:
            raise SystemExit(f"Expected exactly three retained checkpoints; found {len(paths)}")
    average_model_checkpoints(paths or [], args.output)
    print(f"Averaged {len(paths or [])} checkpoints into {args.output.resolve()}")


if __name__ == "__main__":
    main()
