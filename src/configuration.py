"""YAML configuration loading, validation, and command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_scalar(value: str) -> Any:
    return yaml.safe_load(value)


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides without mutating the input."""
    result = copy.deepcopy(config)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid override {override!r}; expected key=value")
        dotted_key, raw_value = override.split("=", 1)
        keys = dotted_key.split(".")
        cursor = result
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_scalar(raw_value)
    return result


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a config, optionally inheriting another YAML via ``extends``."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    parent = raw.pop("extends", None)
    if parent:
        parent_path = (config_path.parent / parent).resolve()
        config = _deep_merge(load_config(parent_path), raw)
    else:
        config = raw
    config = apply_overrides(config, overrides)
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {"experiment", "data", "image", "model", "training", "decoder"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")
    model = config["model"]
    if model.get("type") not in {
        "cnn_bilstm_ctc",
        "resnet_bilstm_ctc",
        "resnet_transformer_ctc",
        "cnn_transformer_ctc",
    }:
        raise ValueError(f"Unsupported model.type: {model.get('type')}")
    d_model = int(model.get("d_model", 256))
    heads = int(model.get("attention_heads", 8))
    if "transformer" in model["type"] and d_model % heads:
        raise ValueError("model.d_model must be divisible by attention_heads")
    if int(config["image"].get("height", 64)) < 16:
        raise ValueError("image.height must be at least 16")
    if int(config["image"].get("max_width", 0)) < 16:
        raise ValueError("image.max_width must be at least 16")
    training = config["training"]
    for key in ("epochs", "batch_size", "gradient_accumulation_steps"):
        try:
            value = int(training[key])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"training.{key} must be an integer") from error
        if value < 1:
            raise ValueError(f"training.{key} must be at least 1")
    try:
        learning_rate = float(training["learning_rate"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("training.learning_rate must be numeric") from error
    if learning_rate <= 0:
        raise ValueError("training.learning_rate must be greater than 0")
    try:
        num_workers = int(training.get("num_workers", 0))
    except (TypeError, ValueError) as error:
        raise ValueError("training.num_workers must be an integer") from error
    if num_workers < 0:
        raise ValueError("training.num_workers cannot be negative")
    if training.get("device", "auto") not in {"auto", "cuda", "cpu", "mps"}:
        raise ValueError("training.device must be auto, cuda, cpu, or mps")
    if not isinstance(training.get("mixed_precision", True), bool):
        raise ValueError("training.mixed_precision must be true or false")
    try:
        freeze_encoder_epochs = int(training.get("freeze_encoder_epochs", 0))
    except (TypeError, ValueError) as error:
        raise ValueError("training.freeze_encoder_epochs must be an integer") from error
    if freeze_encoder_epochs < 0:
        raise ValueError("training.freeze_encoder_epochs cannot be negative")
    guard = config.get("initialization_guard", {})
    if guard.get("enabled", False):
        for key in ("max_val_cer", "max_val_wer"):
            try:
                threshold = float(guard[key])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"initialization_guard.{key} must be numeric") from error
            if threshold < 0:
                raise ValueError(f"initialization_guard.{key} cannot be negative")
    early_stopping = config.get("early_stopping", {})
    if "enabled" in early_stopping and not isinstance(
        early_stopping["enabled"], bool
    ):
        raise ValueError("early_stopping.enabled must be true or false")
    try:
        early_stopping_patience = int(early_stopping.get("patience", 10))
        early_stopping_delta = float(early_stopping.get("min_delta", 0.0))
    except (TypeError, ValueError) as error:
        raise ValueError("early_stopping patience/min_delta values are invalid") from error
    if early_stopping_patience < 1:
        raise ValueError("early_stopping.patience must be at least 1")
    if early_stopping_delta < 0:
        raise ValueError("early_stopping.min_delta cannot be negative")
    tokenization = config["data"].get("tokenization", "grapheme")
    if tokenization not in {"grapheme", "codepoint"}:
        raise ValueError("data.tokenization must be grapheme or codepoint")
    preprocessing = config.get("preprocessing", {})
    try:
        maximum_skew = float(preprocessing.get("max_skew_degrees", 3.0))
    except (TypeError, ValueError) as error:
        raise ValueError("preprocessing.max_skew_degrees must be numeric") from error
    if maximum_skew < 0 or maximum_skew > 15:
        raise ValueError("preprocessing.max_skew_degrees must be between 0 and 15")
    decoder_type = str(config["decoder"].get("type", "greedy"))
    if decoder_type not in {"greedy", "beam"}:
        raise ValueError(f"Unsupported decoder.type: {decoder_type}")


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def save_config(config: dict[str, Any], destination: str | Path) -> None:
    serializable = {key: value for key, value in config.items() if not key.startswith("_")}
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(serializable, handle, sort_keys=False, allow_unicode=True)
