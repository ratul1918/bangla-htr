#!/usr/bin/env python3
"""Evaluate a user-owned clean-line smoke suite with explicit labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.vocabulary import normalize_text
from src.metrics.text_metrics import corpus_metrics
from src.recognition import HTRRecognizer
from src.utils.logging import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest, keep_default_na=False)
    required = {"image_path", "text"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"Manifest is missing columns: {sorted(missing)}")
    recognizer = HTRRecognizer(args.checkpoint, device=args.device)
    records = []
    for index, row in frame.iterrows():
        path = Path(str(row["image_path"])).expanduser()
        if not path.is_absolute():
            path = args.manifest.parent / path
        ground_truth = normalize_text(str(row["text"]))
        prediction = recognizer.predict_line(path)
        records.append(
            {
                "sample": index + 1,
                "image_path": str(path.resolve()),
                "ground_truth": ground_truth,
                "prediction": prediction.text,
                "exact_match": ground_truth == prediction.text,
                "frame_confidence_not_accuracy": prediction.frame_confidence,
                "quality_acceptable": prediction.quality.acceptable,
                "quality_warnings": " ".join(prediction.quality.warnings),
            }
        )
    results = pd.DataFrame(records)
    metrics = corpus_metrics(
        results["ground_truth"].tolist(), results["prediction"].tolist()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "clean_line_predictions.csv", index=False)
    write_json(args.output_dir / "clean_line_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
