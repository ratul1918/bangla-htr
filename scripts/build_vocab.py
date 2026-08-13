#!/usr/bin/env python3
"""Build and persist the training-only grapheme vocabulary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config
from src.experiment import build_vocabulary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/transformer_ctc.yaml")
    parser.add_argument("--output", default="data/metadata/grapheme_vocabulary.json")
    args = parser.parse_args()
    vocabulary = build_vocabulary(load_config(args.config))
    vocabulary.save(PROJECT_ROOT / args.output)
    print(f"Saved {len(vocabulary)} tokens to {args.output}")


if __name__ == "__main__":
    main()
