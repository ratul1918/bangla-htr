#!/usr/bin/env python3
"""Validate split integrity, images, normalization, and vocabulary coverage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config, resolve_path
from src.data.split_validator import (
    save_report,
    validate_ctc_feasibility,
    validate_splits,
    validate_vocabulary_coverage,
)
from src.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/local_gpu_crnn.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--skip-hashes", action="store_true")
    parser.add_argument("--skip-image-validation", action="store_true")
    args = parser.parse_args()
    overrides = []
    if args.data_root is not None:
        overrides.append(f"data.root={json.dumps(str(args.data_root.expanduser().resolve()))}")
    if args.metadata_dir is not None:
        metadata_dir = args.metadata_dir.expanduser().resolve()
        for split in ("train", "val", "test"):
            overrides.append(
                f"data.{split}_csv={json.dumps(str(metadata_dir / f'{split}.csv'))}"
            )
    config = load_config(args.config, overrides)
    data = config["data"]
    split_paths = {
        split: resolve_path(data[f"{split}_csv"]) for split in ("train", "val", "test")
    }
    report = validate_splits(
        split_paths,
        data_root=resolve_path(data["root"]),
        hash_images=not args.skip_hashes,
        inspect_images=not args.skip_image_validation,
        max_label_graphemes=int(data.get("max_label_graphemes", 200)),
    )
    vocabulary, coverage = validate_vocabulary_coverage(
        split_paths["train"], {"val": split_paths["val"], "test": split_paths["test"]}, data.get("tokenization", "grapheme")
    )
    report["vocabulary_coverage"] = coverage
    model = build_model(config["model"], len(vocabulary))
    ctc_report = validate_ctc_feasibility(
        split_paths,
        resolve_path(data["root"]),
        vocabulary,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        model.output_lengths,
    )
    report["ctc_feasibility"] = ctc_report
    report["usable_with_documented_exclusions"] = (
        report["passed"]
        and (ctc_report["passed"] or data.get("ctc_infeasible_policy") == "exclude_with_manifest")
    )
    save_report(
        report,
        PROJECT_ROOT / "results/data_leakage_report.json",
        PROJECT_ROOT / "results/data_leakage_report.txt",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["usable_with_documented_exclusions"]:
        raise SystemExit("Dataset validation failed; training is blocked")


if __name__ == "__main__":
    main()
