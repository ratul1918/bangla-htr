"""Multi-seed aggregation, model improvements, and paired bootstrap CIs."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.metrics.text_metrics import corpus_metrics


def aggregate_seeds(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby("experiment", as_index=False)
        .agg(
            runs=("seed", "count"),
            mean_cer=("cer", "mean"),
            std_cer=("cer", "std"),
            mean_wer=("wer", "mean"),
            std_wer=("wer", "std"),
            mean_exact_accuracy=("exact_accuracy", "mean"),
            std_exact_accuracy=("exact_accuracy", "std"),
        )
        .fillna(0.0)
    )


def relative_improvements(baseline: dict, proposed: dict) -> dict[str, float]:
    cer_delta = baseline["cer"] - proposed["cer"]
    wer_delta = baseline["wer"] - proposed["wer"]
    return {
        "absolute_cer_improvement": cer_delta,
        "relative_cer_reduction_percent": 100 * cer_delta / baseline["cer"]
        if baseline["cer"]
        else 0.0,
        "absolute_wer_improvement": wer_delta,
        "relative_wer_reduction_percent": 100 * wer_delta / baseline["wer"]
        if baseline["wer"]
        else 0.0,
    }


def paired_bootstrap_cer_difference(
    references: list[str],
    baseline: list[str],
    proposed: list[str],
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if not (len(references) == len(baseline) == len(proposed)):
        raise ValueError("Paired predictions must have equal length")
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(iterations):
        indices = rng.integers(0, len(references), len(references))
        sampled_references = [references[index] for index in indices]
        baseline_cer = corpus_metrics(
            sampled_references, [baseline[index] for index in indices]
        )["cer"]
        proposed_cer = corpus_metrics(
            sampled_references, [proposed[index] for index in indices]
        )["cer"]
        differences.append(float(baseline_cer) - float(proposed_cer))
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return {
        "mean_cer_difference": float(np.mean(differences)),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "iterations": iterations,
    }
