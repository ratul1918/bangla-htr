"""Macro writer-level evaluation for unseen handwriting styles."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.metrics.text_metrics import corpus_metrics


def analyze_writers(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if "writer_id" not in predictions or predictions["writer_id"].astype(str).eq("").all():
        return pd.DataFrame(), {"available": False}
    records = []
    for writer_id, subset in predictions.groupby("writer_id", dropna=False):
        metrics = corpus_metrics(
            subset["ground_truth"].astype(str).tolist(),
            subset["prediction"].astype(str).tolist(),
        )
        records.append({"writer_id": str(writer_id), **metrics})
    frame = pd.DataFrame(records).sort_values("cer").reset_index(drop=True)
    summary = {
        "available": True,
        "writers": len(frame),
        "mean_writer_cer": float(frame["cer"].mean()),
        "median_writer_cer": float(frame["cer"].median()),
        "std_writer_cer": float(frame["cer"].std(ddof=1)) if len(frame) > 1 else 0.0,
        "best_writer": frame.iloc[0]["writer_id"] if len(frame) else None,
        "worst_writer": frame.iloc[-1]["writer_id"] if len(frame) else None,
    }
    return frame, summary
