#!/usr/bin/env python3
"""Compare greedy and prefix-beam decoding on validation data only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import resolve_path
from src.data.split_validator import validate_ctc_feasibility
from src.evaluation.evaluate import evaluate_model
from src.experiment import build_validation_loader
from src.training.checkpoint import vocabulary_from_checkpoint
from src.v8_runtime import select_device
from src.v10.inference import build_checkpoint_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--beam-widths", nargs="+", type=int, default=[5, 10, 25])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(width < 1 for width in args.beam_widths):
        raise SystemExit("Beam widths must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    required = {"config", "model_state_dict", "vocabulary"}
    if not isinstance(checkpoint, dict) or required - checkpoint.keys():
        raise SystemExit("V7 checkpoint must include config, model_state_dict, and vocabulary")
    config = checkpoint["config"]
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"].get("device", "auto"))
    model = build_checkpoint_model(checkpoint, len(vocabulary), device)
    report = validate_ctc_feasibility(
        {"val": resolve_path(config["data"]["val_csv"])},
        resolve_path(config["data"]["root"]),
        vocabulary,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        model.output_lengths,
        min_width=int(config["image"].get("min_width", 1)),
    )
    exclusions = {record["image_path"] for record in report["infeasible"]}
    loader = build_validation_loader(
        config, vocabulary, model, exclusions, limit=4 if args.smoke_test else None
    )
    results = []
    normalization = config["data"].get("unicode_normalization", "NFC")
    metrics, _ = evaluate_model(
        model, loader, vocabulary, device, "greedy", normalization=normalization
    )
    results.append(metrics)
    for width in args.beam_widths:
        metrics, _ = evaluate_model(
            model, loader, vocabulary, device, "beam", width, normalization=normalization
        )
        results.append(metrics)
    payload = {"split": "validation", "checkpoint": str(args.checkpoint.resolve()), "results": results}
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
