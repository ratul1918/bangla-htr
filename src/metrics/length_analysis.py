"""Short/medium/long sequence performance aggregation."""

from __future__ import annotations

import pandas as pd

from src.data.vocabulary import graphemes
from src.metrics.text_metrics import corpus_metrics


def length_group(length: int, short_max: int = 3, medium_max: int = 7) -> str:
    if length <= short_max:
        return "short"
    if length <= medium_max:
        return "medium"
    return "long"


def analyze_lengths(
    predictions: pd.DataFrame, short_max: int = 3, medium_max: int = 7
) -> pd.DataFrame:
    frame = predictions.copy()
    frame["target_length"] = frame["ground_truth"].map(lambda text: len(graphemes(str(text))))
    frame["prediction_length"] = frame["prediction"].map(
        lambda text: len(graphemes(str(text)))
    )
    frame["length_group"] = frame["target_length"].map(
        lambda length: length_group(length, short_max, medium_max)
    )
    records = []
    for group in ("short", "medium", "long"):
        subset = frame[frame["length_group"] == group]
        metrics = corpus_metrics(
            subset["ground_truth"].astype(str).tolist(),
            subset["prediction"].astype(str).tolist(),
        )
        records.append(
            {
                "length_group": group,
                **metrics,
                "average_predicted_length": subset["prediction_length"].mean()
                if len(subset)
                else 0.0,
                "average_target_length": subset["target_length"].mean()
                if len(subset)
                else 0.0,
            }
        )
    return pd.DataFrame(records)
