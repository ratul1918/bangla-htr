#!/usr/bin/env python3
"""Aggregate measured multi-seed results without inventing missing runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.statistics import aggregate_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/multiseed_summary.csv")
    args = parser.parse_args()
    records = []
    for path in args.metrics:
        data = json.loads(path.read_text(encoding="utf-8"))
        records.append(data)
    required = {"experiment", "seed", "cer", "wer", "exact_accuracy"}
    if any(required - record.keys() for record in records):
        raise ValueError(f"Every metric JSON must include {sorted(required)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aggregate_seeds(pd.DataFrame(records)).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
