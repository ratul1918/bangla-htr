#!/usr/bin/env python3
"""Rebuild BN-HTRd line metadata from correctly parsed word ground truth."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ground_truth import find_writer_workbook, parse_xlsx_word_map
from src.data.vocabulary import normalize_text

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _numeric_suffix(path: Path) -> tuple[int, str]:
    suffix = path.stem.rsplit("_", 1)[-1]
    return (int(suffix) if suffix.isdigit() else 0, path.name)


def _existing_writer_splits(metadata_dir: Path) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = metadata_dir / f"{split}.csv"
        if not path.is_file():
            return {}
        frame = pd.read_csv(path, keep_default_na=False)
        if "writer_id" not in frame:
            return {}
        for writer_id in frame["writer_id"].astype(str).unique():
            previous = assignments.setdefault(writer_id, split)
            if previous != split:
                raise ValueError(f"Writer {writer_id} occurs in {previous} and {split}")
    return assignments


def _new_writer_splits(writer_ids: list[str], seed: int) -> dict[str, str]:
    shuffled = sorted(writer_ids, key=lambda value: int(value))
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.8)
    val_end = train_end + int(len(shuffled) * 0.1)
    return {
        writer_id: "train" if index < train_end else "val" if index < val_end else "test"
        for index, writer_id in enumerate(shuffled)
    }


def rebuild_metadata(
    data_root: str | Path,
    metadata_dir: str | Path,
    seed: int = 42,
) -> dict:
    root = Path(data_root).expanduser().resolve()
    destination = Path(metadata_dir).expanduser().resolve()
    dataset = root / "BN-HTR_Dataset"
    lines_root = dataset / "Segmentation_Images" / "Lines"
    words_root = dataset / "Segmentation_Images" / "Words"
    ground_truth_root = dataset / "Recognition_Ground_Truth_Texts"
    for required in (lines_root, words_root, ground_truth_root):
        if not required.is_dir():
            raise FileNotFoundError(f"Required dataset directory is missing: {required}")

    writers = sorted(
        (path for path in lines_root.iterdir() if path.is_dir()),
        key=lambda path: int(path.name),
    )
    assignments = _existing_writer_splits(destination)
    if not assignments:
        assignments = _new_writer_splits([path.name for path in writers], seed)
    else:
        # A previously excluded writer has no rows in corrected CSVs. Preserve
        # known assignments and deterministically fill only those absent IDs.
        defaults = _new_writer_splits([path.name for path in writers], seed)
        for writer_id in defaults.keys() - assignments.keys():
            assignments[writer_id] = defaults[writer_id]

    records: list[dict] = []
    exclusions: list[dict] = []
    workbook_reports: list[dict] = []
    for writer_dir in writers:
        writer_id = writer_dir.name
        workbook_path = find_writer_workbook(
            ground_truth_root / writer_id, writer_id
        )
        workbook = parse_xlsx_word_map(workbook_path)
        workbook_reports.append(
            {
                "writer_id": writer_id,
                "workbook": workbook_path.name,
                "word_mappings": len(workbook.word_map),
                "conflicting_word_ids": len(workbook.conflicts),
            }
        )
        document_dirs = sorted(
            (path for path in writer_dir.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )
        for document_dir in document_dirs:
            line_images = sorted(
                (
                    path
                    for path in document_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                ),
                key=_numeric_suffix,
            )
            for line_image in line_images:
                line_id = line_image.stem
                word_dir = words_root / writer_id / document_dir.name / line_id
                reason = ""
                details: list[str] = []
                if not word_dir.is_dir():
                    reason = "missing_word_directory"
                else:
                    word_images = sorted(
                        (
                            path
                            for path in word_dir.iterdir()
                            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                        ),
                        key=_numeric_suffix,
                    )
                    word_ids = [path.stem for path in word_images]
                    if not word_ids:
                        reason = "missing_word_images"
                    else:
                        conflicts = [
                            word_id for word_id in word_ids if word_id in workbook.conflicts
                        ]
                        missing = [
                            word_id
                            for word_id in word_ids
                            if not workbook.word_map.get(word_id, "").strip()
                        ]
                        if conflicts:
                            reason, details = "conflicting_word_transcription", conflicts
                        elif missing:
                            reason, details = "missing_word_transcription", missing
                if reason:
                    exclusions.append(
                        {
                            "image_path": str(line_image.relative_to(root)),
                            "writer_id": writer_id,
                            "document_id": document_dir.name,
                            "line_id": line_id,
                            "reason": reason,
                            "details": " ".join(details),
                        }
                    )
                    continue
                text = normalize_text(
                    " ".join(workbook.word_map[word_id] for word_id in word_ids)
                ).strip()
                records.append(
                    {
                        "image_path": str(line_image.relative_to(root)),
                        "text": text,
                        "writer_id": writer_id,
                        "document_id": document_dir.name,
                        "line_id": line_id,
                        "split": assignments[writer_id],
                    }
                )

    frame = pd.DataFrame(records)
    if frame.empty:
        raise RuntimeError("Metadata rebuild produced no usable samples")
    if frame["text"].str.contains(r"\b\d+_\d+_\d+_\d+\b", regex=True).any():
        raise RuntimeError("Filename-like word IDs remain in rebuilt labels")
    if frame["image_path"].duplicated().any():
        raise RuntimeError("Duplicate image paths remain in rebuilt metadata")

    destination.mkdir(parents=True, exist_ok=True)
    existing = [destination / f"{name}.csv" for name in ("all_lines", "train", "val", "test")]
    existing = [path for path in existing if path.is_file()]
    backup_dir: Path | None = None
    if existing:
        backup_dir = destination / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir.mkdir(parents=True, exist_ok=False)
        for path in existing:
            shutil.copy2(path, backup_dir / path.name)

    columns = ["image_path", "text", "writer_id", "document_id", "line_id"]
    frame[columns].to_csv(destination / "all_lines.csv", index=False)
    split_counts: dict[str, int] = {}
    split_writers: dict[str, int] = {}
    for split in ("train", "val", "test"):
        subset = frame.loc[frame["split"] == split, columns].reset_index(drop=True)
        subset.to_csv(destination / f"{split}.csv", index=False)
        split_counts[split] = len(subset)
        split_writers[split] = int(subset["writer_id"].nunique())

    exclusion_frame = pd.DataFrame(exclusions)
    exclusion_frame.to_csv(destination / "metadata_exclusions.csv", index=False)
    report = {
        "status": "PASS",
        "data_root": str(root),
        "usable_samples": len(frame),
        "excluded_samples": len(exclusions),
        "split_samples": split_counts,
        "split_writers": split_writers,
        "word_id_placeholders": 0,
        "backup_directory": str(backup_dir) if backup_dir else None,
        "exclusion_reasons": exclusion_frame["reason"].value_counts().to_dict()
        if not exclusion_frame.empty
        else {},
        "workbooks": workbook_reports,
    }
    with (destination / "metadata_rebuild_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw"
    )
    parser.add_argument(
        "--metadata-dir", type=Path, default=PROJECT_ROOT / "data" / "metadata"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = rebuild_metadata(args.data_root, args.metadata_dir, args.seed)
    summary = {key: value for key, value in report.items() if key != "workbooks"}
    summary["workbooks_checked"] = len(report["workbooks"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
