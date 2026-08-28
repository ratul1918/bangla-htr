"""Validation-only diagnostics for image conditions and recognition failures."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from src.image_processing import PreprocessConfig, assess_line_quality
from src.metrics.text_metrics import corpus_metrics


def attach_image_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    records: list[dict[str, Any]] = []
    for value in frame["image_path"].astype(str):
        path = Path(value)
        with Image.open(path) as opened:
            width, height = opened.size
            report = assess_line_quality(opened, config=PreprocessConfig(enabled=False))
        records.append(
            {
                "image_width": width,
                "image_height": height,
                "image_aspect_ratio": width / max(1, height),
                "image_quality_acceptable": report.acceptable,
                "image_quality_warnings": " ".join(report.warnings),
                "image_ink_fraction": report.ink_fraction,
                "image_contrast": report.contrast,
                "image_sharpness": report.sharpness,
                "detected_text_bands": report.detected_text_bands,
            }
        )
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(records)], axis=1)


def _group_metrics(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    records = []
    for name, subset in frame.groupby(column, dropna=False, observed=True):
        metrics = corpus_metrics(
            subset["ground_truth"].astype(str).tolist(),
            subset["prediction"].astype(str).tolist(),
        )
        records.append({column: str(name), "samples": len(subset), **metrics})
    return pd.DataFrame(records)


def build_condition_analysis(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frame = predictions.copy()
    if frame.empty:
        return {"quality": pd.DataFrame(), "width": pd.DataFrame(), "bands": pd.DataFrame()}
    frame["quality_group"] = frame["image_quality_acceptable"].map(
        {True: "acceptable", False: "flagged"}
    )
    unique_widths = frame["image_width"].nunique()
    bins = min(4, unique_widths)
    if bins > 1:
        frame["width_group"] = pd.qcut(
            frame["image_width"], q=bins, duplicates="drop"
        ).astype(str)
    else:
        frame["width_group"] = "all"
    frame["band_group"] = frame["detected_text_bands"].map(
        lambda value: "one" if int(value) == 1 else "none" if int(value) == 0 else "multiple"
    )
    return {
        "quality": _group_metrics(frame, "quality_group"),
        "width": _group_metrics(frame, "width_group"),
        "bands": _group_metrics(frame, "band_group"),
    }


def warning_counts(predictions: pd.DataFrame) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    for warnings in predictions["image_quality_warnings"].fillna("").astype(str):
        counts.update(item for item in warnings.split() if item)
    return pd.DataFrame(
        [{"warning": warning, "samples": count} for warning, count in counts.most_common()]
    )


def worst_predictions(predictions: pd.DataFrame, limit: int = 100) -> pd.DataFrame:
    return predictions.sort_values(
        ["sample_cer", "edit_distance"], ascending=[False, False]
    ).head(limit)


def confidence_reliability(predictions: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Measure empirical exact accuracy by heuristic-confidence interval."""
    frame = predictions.copy()
    if frame.empty or "frame_confidence_heuristic" not in frame:
        return pd.DataFrame()
    edges = [index / bins for index in range(bins + 1)]
    frame["confidence_bin"] = pd.cut(
        frame["frame_confidence_heuristic"],
        bins=edges,
        include_lowest=True,
        right=True,
    )
    records = []
    for interval, subset in frame.groupby("confidence_bin", observed=True):
        records.append(
            {
                "confidence_bin": str(interval),
                "samples": len(subset),
                "mean_frame_confidence": subset["frame_confidence_heuristic"].mean(),
                "empirical_exact_accuracy": subset["exact_match"].astype(float).mean(),
                "mean_sample_cer": subset["sample_cer"].mean(),
            }
        )
    return pd.DataFrame(records)
