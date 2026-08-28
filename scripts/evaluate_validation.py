#!/usr/bin/env python3
"""Evaluate validation only and export model/image failure diagnostics."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import resolve_path
from src.data.split_validator import validate_ctc_feasibility
from src.decoding.language_model import TokenNGramLanguageModel
from src.evaluation.diagnostics import (
    attach_image_diagnostics,
    build_condition_analysis,
    confidence_reliability,
    warning_counts,
    worst_predictions,
)
from src.evaluation.error_analysis import build_error_analysis
from src.evaluation.evaluate import evaluate_model
from src.evaluation.writer_analysis import analyze_writers
from src.experiment import build_evaluation_loader
from src.metrics.length_analysis import analyze_lengths
from src.models.factory import build_model
from src.training.checkpoint import vocabulary_from_checkpoint
from src.utils.device import select_device
from src.utils.logging import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lm-order", type=int, default=0)
    parser.add_argument("--lm-weight", type=float, default=0.0)
    parser.add_argument("--word-bonus", type=float, default=0.0)
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Apply deterministic robust cleanup for a validation-only comparison",
    )
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    required = {"config", "model_state_dict", "vocabulary"}
    missing = required - checkpoint.keys()
    if missing:
        raise SystemExit(f"Checkpoint is missing required fields: {sorted(missing)}")
    config = copy.deepcopy(checkpoint["config"])
    if args.cleanup:
        config.setdefault("preprocessing", {})["enabled"] = True
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"].get("device", "auto"))
    model_config = copy.deepcopy(config["model"])
    model_config["pretrained"] = False
    model = build_model(model_config, len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    data = config["data"]
    report = validate_ctc_feasibility(
        {"val": resolve_path(data["val_csv"])},
        resolve_path(data["root"]),
        vocabulary,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        model.output_lengths,
    )
    exclusions = {record["image_path"] for record in report["infeasible"]}
    loader = build_evaluation_loader(
        config, vocabulary, model, "val", exclusions, limit=args.limit
    )
    language_model = None
    if args.lm_order:
        if args.decoder != "beam":
            raise SystemExit("Language-model fusion requires --decoder beam")
        train_frame = pd.read_csv(resolve_path(data["train_csv"]), keep_default_na=False)
        language_model = TokenNGramLanguageModel.from_texts(
            train_frame["text"].astype(str), vocabulary, order=args.lm_order
        )
    metrics, predictions = evaluate_model(
        model,
        loader,
        vocabulary,
        device,
        args.decoder,
        args.beam_width,
        language_model,
        args.lm_weight,
        args.word_bonus,
    )
    predictions = attach_image_diagnostics(predictions)
    errors, confusions = build_error_analysis(predictions)
    writers, writer_summary = analyze_writers(predictions)
    thresholds = config.get("evaluation", {}).get("length_groups", {})
    lengths = analyze_lengths(
        predictions,
        int(thresholds.get("short_max", 3)),
        int(thresholds.get("medium_max", 7)),
    )
    conditions = build_condition_analysis(predictions)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    errors.to_csv(output / "validation_error_analysis.csv", index=False)
    confusions.to_csv(output / "validation_grapheme_confusions.csv", index=False)
    writers.to_csv(output / "validation_writer_results.csv", index=False)
    lengths.to_csv(output / "validation_length_analysis.csv", index=False)
    conditions["quality"].to_csv(output / "validation_quality_groups.csv", index=False)
    conditions["width"].to_csv(output / "validation_width_groups.csv", index=False)
    conditions["bands"].to_csv(output / "validation_text_band_groups.csv", index=False)
    warning_counts(predictions).to_csv(output / "validation_quality_warnings.csv", index=False)
    confidence_reliability(predictions).to_csv(
        output / "validation_confidence_reliability.csv", index=False
    )
    worst_predictions(predictions).to_csv(output / "validation_worst_100.csv", index=False)
    write_json(output / "validation_metrics.json", metrics)
    write_json(output / "validation_writer_summary.json", writer_summary)
    write_json(output / "validation_ctc_feasibility.json", report)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Validation diagnostics: {output}")
    print("The test split was not loaded.")


if __name__ == "__main__":
    main()
