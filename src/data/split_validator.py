"""Research-grade split leakage and label-quality validation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image

from src.data.collate import required_ctc_timesteps
from src.data.ground_truth import WORD_ID_PATTERN
from src.data.vocabulary import GraphemeVocabulary, graphemes, normalize_text

REQUIRED_COLUMNS = {"image_path", "text"}


def _resolve_image(value: str, csv_path: Path, data_root: Path | None) -> Path:
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        *( [data_root / path] if data_root else [] ),
        csv_path.parent / path,
        csv_path.parents[2] / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0]


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_splits(
    split_paths: dict[str, str | Path],
    data_root: str | Path | None = None,
    hash_images: bool = True,
    inspect_images: bool = True,
    max_label_graphemes: int = 200,
) -> dict[str, Any]:
    """Validate immutable split CSVs without modifying or redistributing samples."""
    root = Path(data_root).expanduser().resolve() if data_root else None
    frames: dict[str, pd.DataFrame] = {}
    paths: dict[str, Path] = {}
    report: dict[str, Any] = {"splits": {}, "overlaps": {}, "issues": [], "serious": []}
    image_records: dict[str, list[tuple[str, str, str]]] = {}

    for split, raw_path in split_paths.items():
        csv_path = Path(raw_path).expanduser().resolve()
        paths[split] = csv_path
        frame = pd.read_csv(csv_path, keep_default_na=False)
        missing_columns = REQUIRED_COLUMNS - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{csv_path} missing columns {sorted(missing_columns)}")
        frames[split] = frame
        empty_labels = int(frame["text"].astype(str).str.len().eq(0).sum())
        duplicate_paths = int(frame["image_path"].duplicated().sum())
        non_nfc = int(sum(text != normalize_text(text) for text in frame["text"].astype(str)))
        word_id_placeholders = int(
            sum(
                bool(WORD_ID_PATTERN.fullmatch(token))
                for text in frame["text"].astype(str)
                for token in text.split()
            )
        )
        too_long = int(
            sum(len(graphemes(text)) > max_label_graphemes for text in frame["text"].astype(str))
        )
        missing_images = 0
        corrupted_images = 0
        resolved: list[Path] = []
        for value in frame["image_path"].astype(str):
            image_path = _resolve_image(value, csv_path, root)
            resolved.append(image_path)
            if not image_path.is_file():
                missing_images += 1
                continue
            if inspect_images:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except Exception:
                    corrupted_images += 1
        report["splits"][split] = {
            "samples": len(frame),
            "writers": int(frame["writer_id"].nunique()) if "writer_id" in frame else None,
            "empty_labels": empty_labels,
            "duplicate_paths": duplicate_paths,
            "non_nfc_labels": non_nfc,
            "word_id_placeholders": word_id_placeholders,
            "labels_over_max_graphemes": too_long,
            "missing_images": missing_images,
            "corrupted_images": corrupted_images,
        }
        if (
            empty_labels
            or duplicate_paths
            or non_nfc
            or word_id_placeholders
            or too_long
            or missing_images
            or corrupted_images
        ):
            report["issues"].append({split: report["splits"][split]})
        if empty_labels or missing_images or corrupted_images:
            report["serious"].append(f"{split} has unusable samples")
        if word_id_placeholders:
            report["serious"].append(
                f"{split} labels contain {word_id_placeholders} filename-like word IDs"
            )
        if hash_images:
            for image_path, label in zip(resolved, frame["text"].astype(str), strict=True):
                if image_path.is_file():
                    digest = _sha256(image_path)
                    image_records.setdefault(digest, []).append((split, str(image_path), label))

    split_names = list(frames)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            left_frame, right_frame = frames[left], frames[right]
            key = f"{left}_vs_{right}"
            writer_overlap: set[str] = set()
            if "writer_id" in left_frame and "writer_id" in right_frame:
                writer_overlap = set(left_frame["writer_id"].astype(str)) & set(
                    right_frame["writer_id"].astype(str)
                )
            path_overlap = set(left_frame["image_path"].astype(str)) & set(
                right_frame["image_path"].astype(str)
            )
            report["overlaps"][key] = {
                "writers": sorted(writer_overlap),
                "image_paths": sorted(path_overlap),
            }
            if writer_overlap:
                report["serious"].append(f"Writer leakage in {key}: {sorted(writer_overlap)}")
            if path_overlap:
                report["serious"].append(f"Image-path leakage in {key}")

    cross_split_hashes = []
    if hash_images:
        for digest, records in image_records.items():
            if len({record[0] for record in records}) > 1:
                cross_split_hashes.append({"sha256": digest, "records": records})
        report["cross_split_image_hashes"] = cross_split_hashes
        if cross_split_hashes:
            report["serious"].append("Identical image bytes occur across splits")

    report["passed"] = not report["serious"]
    return report


def validate_vocabulary_coverage(
    train_csv: str | Path,
    other_splits: dict[str, str | Path],
    strategy: str = "grapheme",
) -> tuple[GraphemeVocabulary, dict[str, Any]]:
    train = pd.read_csv(train_csv, keep_default_na=False)
    vocabulary = GraphemeVocabulary.build(train["text"].astype(str), strategy=strategy)
    coverage: dict[str, Any] = {}
    for split, path in other_splits.items():
        frame = pd.read_csv(path, keep_default_na=False)
        unknown = Counter(
            token
            for text in frame["text"].astype(str)
            for token in vocabulary.tokenize(text)
            if token not in vocabulary.token_to_id
        )
        coverage[split] = {"unknown_graphemes": dict(unknown), "unknown_count": sum(unknown.values())}
    return vocabulary, coverage


def validate_ctc_feasibility(
    split_paths: dict[str, str | Path],
    data_root: str | Path,
    vocabulary: GraphemeVocabulary,
    image_height: int,
    max_width: int,
    output_length_fn,
    warning_ratio: float = 0.8,
    min_width: int = 1,
) -> dict[str, Any]:
    """Check every label against its post-resize CTC frame budget."""
    root = Path(data_root).expanduser().resolve()
    min_width_output_frames = int(output_length_fn(torch.tensor([min_width]))[0])
    report: dict[str, Any] = {
        "configuration": {
            "image_height": image_height,
            "min_width": min_width,
            "max_width": max_width,
            "min_width_output_frames": min_width_output_frames,
            "warning_ratio": warning_ratio,
        },
        "splits": {},
        "infeasible": [],
        "near_limit": [],
    }
    maximum_required_frames = 0
    minimum_input_frames: int | None = None
    for split, raw_csv in split_paths.items():
        csv_path = Path(raw_csv).expanduser().resolve()
        frame = pd.read_csv(csv_path, keep_default_na=False)
        ratios: list[float] = []
        for row_index, row in frame.iterrows():
            path = _resolve_image(str(row["image_path"]), csv_path, root)
            with Image.open(path) as image:
                original_width, original_height = image.size
            resized_width = min(
                max_width, max(1, round(original_width * image_height / original_height))
            )
            effective_width = max(min_width, resized_width)
            input_frames = int(output_length_fn(torch.tensor([effective_width]))[0])
            target = vocabulary.encode(str(row["text"]))
            required_frames = required_ctc_timesteps(target)
            maximum_required_frames = max(maximum_required_frames, required_frames)
            minimum_input_frames = (
                input_frames
                if minimum_input_frames is None
                else min(minimum_input_frames, input_frames)
            )
            ratio = required_frames / max(1, input_frames)
            ratios.append(ratio)
            record = {
                "split": split,
                "row": int(row_index),
                "image_path": str(row["image_path"]),
                "required_frames": required_frames,
                "input_frames": input_frames,
                "effective_width": effective_width,
                "ratio": ratio,
            }
            if required_frames > input_frames:
                report["infeasible"].append(record)
            elif ratio >= warning_ratio:
                report["near_limit"].append(record)
        report["splits"][split] = {
            "samples": len(frame),
            "maximum_feasibility_ratio": max(ratios, default=0.0),
            "mean_feasibility_ratio": sum(ratios) / max(1, len(ratios)),
        }
    report["maximum_required_frames"] = maximum_required_frames
    report["minimum_input_frames"] = minimum_input_frames or 0
    report["passed"] = not report["infeasible"]
    return report


def save_report(report: dict[str, Any], json_path: str | Path, text_path: str | Path) -> None:
    json_destination, text_destination = Path(json_path), Path(text_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    text_destination.parent.mkdir(parents=True, exist_ok=True)
    with json_destination.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    lines = [
        "BANGLA HTR DATA LEAKAGE AND QUALITY REPORT",
        "=" * 46,
        f"Status: {'PASS' if report['passed'] else 'FAIL'}",
        "",
    ]
    for split, values in report["splits"].items():
        lines.append(f"{split}: {values}")
    lines.extend(["", f"Overlaps: {report['overlaps']}", "", f"Serious: {report['serious']}"])
    text_destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
