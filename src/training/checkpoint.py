"""Complete, atomic-enough checkpoint save and reliable resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.data.vocabulary import GraphemeVocabulary


def checkpoint_state(
    epoch: int,
    model: torch.nn.Module,
    optimizer,
    scheduler,
    scaler,
    best_val_cer: float,
    config: dict[str, Any],
    vocabulary: GraphemeVocabulary,
    history: list[dict[str, Any]],
    early_stopping: dict[str, Any],
    initialization: dict[str, Any] | None = None,
    best_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "format_version": 2,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "best_val_cer": best_val_cer,
        "config": {key: value for key, value in config.items() if not key.startswith("_")},
        "vocabulary": vocabulary.to_dict(),
        "history": history,
        "early_stopping": early_stopping,
        "initialization": initialization or {"mode": "fresh"},
        "best_metrics": best_metrics or {},
    }


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(destination)
    except BaseException:
        # A failed write (for example, when the disk fills up) must not leave a
        # large, unusable checkpoint that makes the next attempt fail sooner.
        temporary.unlink(missing_ok=True)
        raise


class TopKCheckpointManager:
    """Retain only the K lowest-validation-CER checkpoints."""

    def __init__(self, directory: str | Path, k: int = 3) -> None:
        if k < 1:
            raise ValueError("Top-k checkpoint retention requires k >= 1")
        self.directory = Path(directory)
        self.k = int(k)
        self.entries: list[tuple[float, int, Path]] = []
        for path in self.directory.glob("top_epoch_*_cer_*.pt"):
            try:
                parts = path.stem.split("_")
                self.entries.append((float(parts[-1]), int(parts[2]), path))
            except (ValueError, IndexError):
                continue
        self.entries.sort(key=lambda item: (item[0], item[1]))

    def consider(self, val_cer: float, epoch: int, state: dict[str, Any]) -> list[Path]:
        path = self.directory / f"top_epoch_{epoch:03d}_cer_{val_cer:.6f}.pt"
        save_checkpoint(path, state)
        self.entries.append((float(val_cer), int(epoch), path))
        self.entries.sort(key=lambda item: (item[0], item[1]))
        removed: list[Path] = []
        while len(self.entries) > self.k:
            _, _, discarded = self.entries.pop()
            discarded.unlink(missing_ok=True)
            removed.append(discarded)
        return removed

    @property
    def paths(self) -> list[Path]:
        return [entry[2] for entry in self.entries]


def average_model_checkpoints(
    paths: list[str | Path], output_path: str | Path
) -> dict[str, Any]:
    """Average model weights only after strict key/shape/vocabulary checks."""
    if not paths:
        raise ValueError("At least one checkpoint is required for averaging")
    checkpoints = [
        torch.load(Path(path), map_location="cpu", weights_only=False) for path in paths
    ]
    states = [_checkpoint_model_state(checkpoint) for checkpoint in checkpoints]
    reference_keys = set(states[0])
    for index, state in enumerate(states[1:], start=2):
        if set(state) != reference_keys:
            raise ValueError(f"Checkpoint {index} model keys do not match")
        for key in reference_keys:
            if state[key].shape != states[0][key].shape:
                raise ValueError(f"Checkpoint {index} tensor shape differs for {key}")
    reference_vocabulary = checkpoints[0].get("vocabulary")
    if any(checkpoint.get("vocabulary") != reference_vocabulary for checkpoint in checkpoints[1:]):
        raise ValueError("Checkpoint vocabularies do not match")
    averaged: dict[str, torch.Tensor] = {}
    newest_index = max(
        range(len(checkpoints)), key=lambda index: int(checkpoints[index].get("epoch", -1))
    )
    for key in states[0]:
        tensors = [state[key] for state in states]
        if tensors[0].is_floating_point() or tensors[0].is_complex():
            averaged[key] = torch.stack([tensor.to(torch.float64) for tensor in tensors]).mean(0).to(tensors[0].dtype)
        else:
            # Integer BatchNorm counters legitimately differ across epochs and
            # cannot be averaged. Keep the newest checkpoint's value.
            averaged[key] = tensors[newest_index].clone()
    output = dict(checkpoints[0])
    output["model_state_dict"] = averaged
    output.pop("optimizer_state_dict", None)
    output.pop("scheduler_state_dict", None)
    output.pop("scaler_state_dict", None)
    output["averaged_from"] = [str(Path(path).expanduser().resolve()) for path in paths]
    save_checkpoint(output_path, output)
    return output


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer=None,
    scheduler=None,
    scaler=None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    required = {"epoch", "model_state_dict", "config", "vocabulary"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {sorted(missing)}")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


def _checkpoint_model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint does not contain a model state_dict")
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint model_state_dict contains non-tensor values")
    return state


def _translate_legacy_v7_state(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], bool]:
    """Translate the original V7 ResNet/Transformer parameter names.

    The old and modular models have the same trainable ResNet, projection,
    Transformer, and classifier tensors; only their module paths differ.  The
    sinusoidal positional table is deterministic and is intentionally ignored.
    """
    if not any(key.startswith("cnn_backbone.") for key in state):
        return state, False
    feature_prefixes = {
        "conv1.": "features.0.",
        "bn1.": "features.1.",
        "layer1.": "features.4.",
        "layer2.": "features.5.",
        "layer3.": "features.6.",
        "layer4.": "features.7.",
    }
    translated: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key == "pos_encoder.pe":
            continue
        if key.startswith("cnn_backbone."):
            suffix = key[len("cnn_backbone.") :]
            for old, new in feature_prefixes.items():
                if suffix.startswith(old):
                    translated[f"visual_encoder.{new}{suffix[len(old):]}"] = value
                    break
            else:
                translated[key] = value
        elif key.startswith("proj."):
            translated[f"sequence_head.projection.{key[len('proj.'):]}"] = value
        elif key.startswith("transformer_encoder."):
            translated[
                f"sequence_head.encoder.{key[len('transformer_encoder.'):]}"
            ] = value
        elif key.startswith("fc_classifier."):
            translated[
                f"sequence_head.classifier.{key[len('fc_classifier.'):]}"
            ] = value
        else:
            translated[key] = value
    return translated, True


def _validate_vocabulary(
    checkpoint: dict[str, Any], vocabulary: GraphemeVocabulary
) -> None:
    checkpoint_vocabulary = checkpoint.get("vocabulary")
    if isinstance(checkpoint_vocabulary, dict):
        checkpoint_tokens = checkpoint_vocabulary.get("tokens")
        if checkpoint_tokens != vocabulary.tokens:
            raise ValueError(
                "Initialization checkpoint vocabulary/token ordering does not match "
                "the current training vocabulary"
            )
        checkpoint_blank = checkpoint_vocabulary.get("blank_id", 0)
        if int(checkpoint_blank) != vocabulary.blank_id:
            raise ValueError(
                f"Initialization checkpoint blank index is {checkpoint_blank}, but "
                f"the current blank index is {vocabulary.blank_id}"
            )
    elif checkpoint.get("vocab_size") is not None:
        checkpoint_size = int(checkpoint["vocab_size"])
        if checkpoint_size != len(vocabulary):
            raise ValueError(
                f"Initialization checkpoint has {checkpoint_size} vocabulary classes, "
                f"but the current vocabulary has {len(vocabulary)}"
            )


def _validate_architecture(
    checkpoint: dict[str, Any], current_config: dict[str, Any]
) -> None:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, dict):
        return
    checkpoint_model = checkpoint_config.get("model")
    current_model = current_config.get("model")
    if not isinstance(checkpoint_model, dict) or not isinstance(current_model, dict):
        return
    # Dropout and pretrained initialization may intentionally differ for a new
    # fine-tuning experiment. These fields define parameter topology/shapes.
    topology_fields = (
        "type",
        "in_channels",
        "d_model",
        "transformer_layers",
        "attention_heads",
        "feedforward_dim",
        "hidden_size",
        "recurrent_layers",
    )
    mismatches = {
        field: (checkpoint_model[field], current_model[field])
        for field in topology_fields
        if field in checkpoint_model
        and field in current_model
        and checkpoint_model[field] != current_model[field]
    }
    if mismatches:
        details = ", ".join(
            f"{field}: checkpoint={old!r}, current={new!r}"
            for field, (old, new) in mismatches.items()
        )
        raise ValueError(f"Initialization checkpoint architecture mismatch: {details}")


def load_model_weights(
    path: str | Path,
    model: torch.nn.Module,
    vocabulary: GraphemeVocabulary,
    current_config: dict[str, Any],
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load only compatible recognition weights for a new experiment.

    Optimizer, scheduler, scaler, epoch, history, and early-stopping state are
    deliberately ignored. Exact state keys and tensor shapes are required.
    """
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Initialization checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    state, legacy_v7 = _translate_legacy_v7_state(
        _checkpoint_model_state(checkpoint)
    )
    _validate_vocabulary(checkpoint, vocabulary)
    _validate_architecture(checkpoint, current_config)

    current_state = model.state_dict()
    missing = sorted(set(current_state) - set(state))
    unexpected = sorted(set(state) - set(current_state))
    # The modular Transformer has an identity-initialized final LayerNorm. V7
    # had no final norm; retaining the identity values is the exact safe bridge.
    allowed_legacy_missing = {
        "sequence_head.encoder.norm.weight",
        "sequence_head.encoder.norm.bias",
    }
    if legacy_v7 and set(missing).issubset(allowed_legacy_missing):
        missing = []
    print(f"Missing model keys: {missing if missing else 'NONE'}")
    print(f"Unexpected model keys: {unexpected if unexpected else 'NONE'}")
    if missing or unexpected:
        raise ValueError(
            "Initialization checkpoint model keys are incompatible with the current architecture"
        )
    shape_mismatches = {
        key: (tuple(state[key].shape), tuple(current_state[key].shape))
        for key in current_state
        if key in state and state[key].shape != current_state[key].shape
    }
    if shape_mismatches:
        details = ", ".join(
            f"{key}: checkpoint={old}, current={new}"
            for key, (old, new) in shape_mismatches.items()
        )
        raise ValueError(f"Initialization checkpoint tensor-shape mismatch: {details}")
    model.load_state_dict(state, strict=not legacy_v7)
    if legacy_v7:
        checkpoint = dict(checkpoint)
        checkpoint["legacy_v7_key_translation"] = True
    return checkpoint


def vocabulary_from_checkpoint(checkpoint: dict[str, Any]) -> GraphemeVocabulary:
    data = checkpoint["vocabulary"]
    vocabulary = GraphemeVocabulary(
        tokens=data["tokens"][2 if data.get("unk_token") else 1 :],
        add_unk=bool(data.get("unk_token")),
        strategy=data.get("strategy", "grapheme"),
        normalization=data.get("normalization", "NFC"),
    )
    if vocabulary.tokens != data["tokens"]:
        raise ValueError("Checkpoint vocabulary is inconsistent")
    return vocabulary
