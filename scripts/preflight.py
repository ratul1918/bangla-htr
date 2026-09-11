#!/usr/bin/env python3
"""Validate V8 config, train/validation splits, and CTC frame budgets only."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config, resolve_path
from src.data.split_validator import validate_ctc_feasibility, validate_splits
from src.experiment import build_vocabulary
from src.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    data = config["data"]
    paths = {split: resolve_path(data[f"{split}_csv"]) for split in ("train", "val")}
    split_report = validate_splits(
        paths, resolve_path(data["root"]), hash_images=False, inspect_images=False,
        max_label_graphemes=int(data.get("max_label_graphemes", 200)),
    )
    vocabulary = build_vocabulary(config)
    model_config = copy.deepcopy(config["model"])
    model_config["pretrained"] = False
    model = build_model(model_config, len(vocabulary))
    ctc_report = validate_ctc_feasibility(
        paths, resolve_path(data["root"]), vocabulary,
        int(config["image"]["height"]), int(config["image"]["max_width"]),
        model.output_lengths,
        min_width=int(config["image"].get("min_width", 8)),
    )
    result = {
        "config": "PASS",
        "architecture": config["model"]["type"],
        "input_height": config["image"]["height"],
        "min_width": config["image"].get("min_width", 8),
        "horizontal_stride": model.horizontal_stride,
        "vocabulary_size": len(vocabulary),
        "splits": split_report,
        "ctc_feasibility": ctc_report,
        "test_csv_opened": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not split_report["passed"] or not ctc_report["passed"]:
        raise SystemExit("PREFLIGHT FAILED")
    print("V8 PREFLIGHT PASS (train/validation only; test metadata was not opened)")


if __name__ == "__main__":
    main()
