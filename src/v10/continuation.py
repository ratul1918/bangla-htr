"""Pure continuation safeguards for same-architecture optimization recovery."""

from __future__ import annotations

import math
from typing import Any, Iterable


def excellent_status(metrics):
    values = [float(metrics.get(key, float("nan"))) for key in ("cer", "wer", "exact_accuracy")]
    valid = int(metrics.get("samples", 0)) > 0 and all(math.isfinite(v) for v in values)
    cer, wer, exact = values
    return {"cer_target_met": valid and cer <= 0.05,
            "wer_target_met": valid and wer <= 0.15,
            "exact_target_met": valid and exact > 0.50,
            "excellent_target_met": valid and cer <= 0.05 and wer <= 0.15 and exact > 0.50,
            "stretch_target_met": valid and cer <= 0.03 and wer <= 0.08 and exact > 0.50,
            "targets": {"cer_max": 0.05, "wer_max": 0.15, "exact_accuracy_min_exclusive": 0.50}}


def assert_vocabulary(state, char_vocab, graph_vocab):
    for name, vocabulary in [("vocabulary", char_vocab), ("grapheme_vocabulary", graph_vocab)]:
        checkpoint = state.get(name) or {}
        expected = vocabulary.to_dict()
        # Frequencies are descriptive metadata and can differ when a caller
        # rebuilds a vocabulary from a filtered development manifest. Token
        # order, blank/UNK semantics, strategy, and normalization define the
        # class mapping and therefore must match exactly.
        comparable = ("tokens", "blank_id", "unk_token", "strategy", "normalization")
        if any(checkpoint.get(key, expected.get(key)) != expected.get(key) for key in comparable):
            raise ValueError(f"{name} changed: resume would corrupt token-to-class mapping")


def accumulation_divisor(batch_index, batches, accumulation):
    if accumulation < 1 or batches < 1 or not 0 <= batch_index < batches:
        raise ValueError("Invalid gradient accumulation window")
    start = (batch_index // accumulation) * accumulation
    return min(accumulation, batches - start)


def metric_value(metrics: dict[str, Any], name: str, default: float = math.inf) -> float:
    """Read a validation metric from either row or checkpoint naming."""
    for key in (name, f"val_{name}"):
        if key in metrics and metrics[key] is not None:
            try:
                value = float(metrics[key])
            except (TypeError, ValueError):
                break
            return value if math.isfinite(value) else default
    return default


def metric_rank(metrics: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Return the requested deterministic checkpoint-selection ordering."""
    return (
        metric_value(metrics, "cer"),
        metric_value(metrics, "grapheme_cer"),
        metric_value(metrics, "wer"),
        -metric_value(metrics, "exact_accuracy", default=-math.inf),
        metric_value(metrics, "loss"),
    )


def is_better_metrics(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    """Compare validation results without allowing a worse CER to replace a best."""
    if not incumbent:
        return math.isfinite(metric_value(candidate, "cer"))
    return metric_rank(candidate) < metric_rank(incumbent)


def best_metrics_from_history(history: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in history if math.isfinite(metric_value(row, "cer"))]
    if not rows:
        return {}
    selected = min(rows, key=metric_rank)
    return {
        "epoch": selected.get("epoch"),
        "samples": int(selected.get("samples", selected.get("val_samples", 0))),
        **{
            name: metric_value(selected, name)
            for name in ("cer", "grapheme_cer", "wer", "exact_accuracy", "loss")
        },
    }


def architecture_signature(config: dict[str, Any]) -> dict[str, Any]:
    """Capture only topology/semantics that must remain fixed for a restart."""
    model = config.get("model", {})
    v10 = config.get("v10", {})
    return {
        "model": {
            key: model.get(key)
            for key in (
                "type", "in_channels", "d_model", "transformer_layers",
                "attention_heads", "feedforward_dim", "hidden_size",
                "recurrent_layers", "dropout"
            )
            if key in model
        },
        "v10": {
            key: v10.get(key)
            for key in ("enabled", "temporal_kernel", "refinement_dropout")
            if key in v10
        },
        "data": {
            key: config.get("data", {}).get(key)
            for key in ("tokenization", "unicode_normalization", "add_unk")
            if key in config.get("data", {})
        },
    }


def assert_architecture_compatible(
    checkpoint_config: dict[str, Any], current_config: dict[str, Any]
) -> None:
    previous = architecture_signature(checkpoint_config)
    current = architecture_signature(current_config)
    if previous != current:
        raise ValueError(
            "Initialization checkpoint architecture/vocabulary semantics differ: "
            f"checkpoint={previous}, current={current}"
        )


def stage_for_epoch(
    stages: list[dict[str, Any]] | None, phase_epoch: int
) -> dict[str, Any]:
    """Resolve a one-based epoch within a configurable fine-tuning curriculum."""
    if phase_epoch < 1:
        raise ValueError("phase_epoch must be positive")
    if not stages:
        return {"name": "whole_network", "freeze_visual_encoder": False}
    remaining = phase_epoch
    for index, raw_stage in enumerate(stages):
        stage = dict(raw_stage)
        duration = stage.get("duration_epochs")
        if duration is None:
            return {"name": stage.get("name", f"stage_{index + 1}"), **stage}
        duration = int(duration)
        if duration < 1:
            raise ValueError("fine_tuning_stages duration_epochs must be positive")
        if remaining <= duration:
            return {"name": stage.get("name", f"stage_{index + 1}"), **stage}
        remaining -= duration
    return {"name": "whole_network", "freeze_visual_encoder": False}
