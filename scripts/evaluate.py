#!/usr/bin/env python3
"""Evaluate a frozen checkpoint and export research-ready tables and plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import resolve_path
from src.data.split_validator import validate_ctc_feasibility
from src.evaluation.complexity import measure_complexity
from src.evaluation.error_analysis import build_error_analysis
from src.evaluation.evaluate import evaluate_model
from src.evaluation.writer_analysis import analyze_writers
from src.experiment import build_test_loader
from src.metrics.length_analysis import analyze_lengths
from src.training.checkpoint import vocabulary_from_checkpoint
from src.v10.inference import build_checkpoint_model
from src.utils.device import select_device
from src.utils.logging import write_json
from src.visualization.analysis_plots import plot_length_analysis, plot_writer_cer
from src.visualization.prediction_samples import plot_prediction_samples


def load_evaluation_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary")
    required = {"config", "model_state_dict", "vocabulary"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(
            "Legacy or incomplete checkpoint; missing "
            f"{sorted(missing)}. Use experiments/<run>/best_model.pt from scripts/train.py."
        )
    return checkpoint


def upsert_csv(path: Path, row: dict, keys: list[str]) -> None:
    incoming = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        duplicate = pd.Series(True, index=existing.index)
        for key in keys:
            duplicate &= existing[key].astype(str) == str(row[key])
        incoming = pd.concat([existing.loc[~duplicate], incoming], ignore_index=True)
    incoming.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--decoder", choices=["greedy", "beam"])
    parser.add_argument("--beam-width", type=int)
    parser.add_argument(
        "--smoke-test", action="store_true", help="Evaluate four samples to validate exports"
    )
    args = parser.parse_args()
    try:
        checkpoint = load_evaluation_checkpoint(args.checkpoint)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Cannot evaluate checkpoint: {error}") from error
    config = checkpoint["config"]
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"].get("device", "auto"))
    model = build_checkpoint_model(checkpoint, len(vocabulary), device)
    data = config["data"]
    ctc_report = validate_ctc_feasibility(
        {"test": resolve_path(data["test_csv"])},
        resolve_path(data["root"]),
        vocabulary,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        model.output_lengths,
        min_width=int(config["image"].get("min_width", 1)),
    )
    policy = data.get("ctc_infeasible_policy", "error")
    if ctc_report["infeasible"] and policy != "exclude_with_manifest":
        raise SystemExit("Test split contains CTC-infeasible samples and policy is not exclusion")
    test_exclusions = {record["image_path"] for record in ctc_report["infeasible"]}
    loader = build_test_loader(
        config, vocabulary, model, test_exclusions, limit=4 if args.smoke_test else None
    )
    decoder = args.decoder or config["decoder"].get("type", "greedy")
    beam_width = args.beam_width or int(config["decoder"].get("beam_width", 10))
    metrics, predictions = evaluate_model(
        model,
        loader,
        vocabulary,
        device,
        decoder,
        beam_width,
        normalization=config["data"].get("unicode_normalization", "NFC"),
    )
    metrics.update(
        experiment=config["experiment"]["name"],
        seed=int(config["experiment"].get("seed", 42)),
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "ctc_feasibility.json", ctc_report)
    pd.DataFrame(ctc_report["infeasible"]).to_csv(output / "ctc_exclusions.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    write_json(output / "final_metrics.json", metrics)

    thresholds = config.get("evaluation", {}).get("length_groups", {})
    length_results = analyze_lengths(
        predictions,
        int(thresholds.get("short_max", 3)),
        int(thresholds.get("medium_max", 7)),
    )
    length_results.to_csv(output / "length_analysis.csv", index=False)
    writer_results, writer_summary = analyze_writers(predictions)
    writer_results.to_csv(output / "writer_results.csv", index=False)
    write_json(output / "writer_summary.json", writer_summary)
    errors, confusions = build_error_analysis(predictions)
    errors.to_csv(output / "error_analysis.csv", index=False)
    confusions.to_csv(output / "grapheme_confusions.csv", index=False)

    complexity = {
        "experiment": config["experiment"]["name"],
        **measure_complexity(
            model,
            device,
            image_height=int(config["image"]["height"]),
            image_width=min(512, int(config["image"]["max_width"])),
        ),
    }
    complexity["seed"] = int(config["experiment"].get("seed", 42))
    upsert_csv(output / "model_complexity.csv", complexity, ["experiment", "seed"])
    comparison = {
        "model": config["experiment"]["name"],
        "seed": config["experiment"].get("seed", 42),
        "cer": metrics["cer"],
        "wer": metrics["wer"],
        "exact_accuracy": metrics["exact_accuracy"],
        "parameters": complexity["total_parameters"],
    }
    upsert_csv(output / "model_comparison.csv", comparison, ["model", "seed"])
    if config["experiment"].get("ablation"):
        ablation_row = {
            "experiment": config["experiment"]["name"],
            "ablation": config["experiment"]["ablation"],
            **comparison,
        }
        upsert_csv(
            output / "ablation_results.csv", ablation_row, ["experiment", "seed"]
        )
    plot_length_analysis(length_results, PROJECT_ROOT / "plots/length_analysis")
    plot_writer_cer(writer_results, PROJECT_ROOT / "plots/writer_cer")
    plot_prediction_samples(predictions, PROJECT_ROOT / "plots/prediction_samples.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
