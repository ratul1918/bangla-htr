#!/usr/bin/env python3
"""Segment a single-column handwritten page into ordered line crops."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_processing import PreprocessConfig, segment_page_lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--no-deskew", action="store_true")
    args = parser.parse_args()

    config = PreprocessConfig(enabled=True, deskew=not args.no_deskew)
    segments, preview = segment_page_lines(args.page, config)
    if not segments:
        raise SystemExit("No handwritten lines were detected")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = output_dir / "line_detection_preview.png"
    preview.save(preview_path)

    records = []
    for segment in segments:
        filename = f"line_{segment.index:03d}.png"
        segment.image.save(output_dir / filename)
        left, top, right, bottom = segment.bbox
        records.append(
            {
                "line": segment.index,
                "image_path": filename,
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "quality_acceptable": segment.quality.acceptable,
                "quality_warnings": " ".join(segment.quality.warnings),
            }
        )

    with (output_dir / "lines.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(segments)} line crops and preview to {output_dir}")


if __name__ == "__main__":
    main()
