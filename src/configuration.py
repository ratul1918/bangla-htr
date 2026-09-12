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
    image = config["image"]
    if int(image.get("height", 64)) < 16:
        raise ValueError("image.height must be at least 16")
    min_width = int(image.get("min_width", 8))
    max_width = int(image.get("max_width", 0))
    if min_width <= 0:
        raise ValueError("image.min_width must be greater than 0")
    if max_width < min_width:
        raise ValueError("image.max_width must be greater than or equal to image.min_width")
    if min_width % 8:
        raise ValueError("image.min_width must be compatible with horizontal stride 8")
    if max_width < 16:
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
    if "scheduler_epochs" in training and int(training["scheduler_epochs"]) < 1:
        raise ValueError("training.scheduler_epochs must be at least 1")
    min_lrs = training.get("min_lrs")
    if isinstance(min_lrs, dict) and any(float(value) < 0 for value in min_lrs.values()):
        raise ValueError("training.min_lrs must not contain negative values")
    if isinstance(min_lrs, (list, tuple)) and any(float(value) < 0 for value in min_lrs):
        raise ValueError("training.min_lrs must not contain negative values")
    decoder_type = str(config["decoder"].get("type", "greedy"))
    if decoder_type not in {"greedy", "beam"}:
        raise ValueError(f"Unsupported decoder.type: {decoder_type}")
    normalization = config["data"].get("unicode_normalization", "NFC")
    if normalization is not None and str(normalization).upper() not in {
        "NFC", "NFD", "NFKC", "NFKD", "NONE"
    }:
        raise ValueError("data.unicode_normalization must be NFC, NFD, NFKC, NFKD, or none")
    widths = config["decoder"].get("validation_beam_widths", [])
    if any(int(width) < 1 for width in widths):
        raise ValueError("decoder.validation_beam_widths must contain positive integers")
    sampling = config.get("sampling", {})
    confusion = sampling.get("confusion_aware", {})
    if float(confusion.get("multiplier", 1.5)) < 1.0:
        raise ValueError("sampling.confusion_aware.multiplier must be at least 1.0")
    hard = sampling.get("hard_example_mining", {})
    mixture = float(hard.get("mixture_fraction", 0.25))
    if not 0 <= mixture < 1:
        raise ValueError("sampling.hard_example_mining.mixture_fraction must be in [0, 1)")


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def save_config(config: dict[str, Any], destination: str | Path) -> None:
    serializable = {key: value for key, value in config.items() if not key.startswith("_")}
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(serializable, handle, sort_keys=False, allow_unicode=True)
