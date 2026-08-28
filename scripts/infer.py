#!/usr/bin/env python3
"""Quality-aware line, folder, and single-column page inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_processing import PreprocessConfig
from src.recognition import HTRRecognizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--folder", type=Path)
    source.add_argument("--page", type=Path)
    parser.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument(
        "--allow-flagged",
        action="store_true",
        help="Return text even when the input quality gate fails",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results/custom_predictions.csv"
    )
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    recognizer = HTRRecognizer(
        args.checkpoint,
        device=args.device,
        decoder=args.decoder,
        beam_width=args.beam_width,
        preprocessing=PreprocessConfig(enabled=not args.no_cleanup),
    )
    if args.page:
        prediction = recognizer.predict_page(args.page)
        print(prediction.text)
        records = [
            {
                "line": index,
                "prediction": line.text,
                "frame_confidence_heuristic": line.frame_confidence,
                "quality_acceptable": line.quality.acceptable,
                "quality_warnings": " ".join(line.quality.warnings),
            }
            for index, line in enumerate(prediction.lines, start=1)
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(args.output, index=False)
        preview = args.preview or args.output.with_name("page_line_detection.png")
        prediction.preview.save(preview)
        print(f"Detected-line preview: {preview}")
        return
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    paths = (
        [args.image]
        if args.image
        else sorted(path for path in args.folder.iterdir() if path.suffix.lower() in suffixes)
    )
    records = []
    for path in paths:
        prediction = recognizer.predict_line(path)
        rejected = not prediction.quality.acceptable and not args.allow_flagged
        record = {
            "image_path": str(path),
            "prediction": prediction.text,
            "frame_confidence_heuristic": prediction.frame_confidence,
            "frame_confidence_is_calibrated": False,
            "quality_acceptable": prediction.quality.acceptable,
            "quality_warnings": " ".join(prediction.quality.warnings),
            "quality": json.dumps(prediction.quality.to_dict(), ensure_ascii=False),
            "rejected": rejected,
        }
        if rejected:
            record["prediction"] = ""
        records.append(record)
        print(f"{path.name}: {'[REJECTED: RECROP REQUIRED]' if rejected else prediction.text}")
        print(
            "Frame confidence (not recognition accuracy): "
            f"{prediction.frame_confidence:.4f}"
        )
        if prediction.quality.warnings:
            print(f"Input warnings: {', '.join(prediction.quality.warnings)}")
    if args.folder:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
