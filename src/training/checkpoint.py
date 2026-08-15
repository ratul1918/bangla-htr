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


def vocabulary_from_checkpoint(checkpoint: dict[str, Any]) -> GraphemeVocabulary:
    data = checkpoint["vocabulary"]
    vocabulary = GraphemeVocabulary(
        tokens=data["tokens"][2 if data.get("unk_token") else 1 :],
        add_unk=bool(data.get("unk_token")),
        strategy=data.get("strategy", "grapheme"),
    )
    if vocabulary.tokens != data["tokens"]:
        raise ValueError("Checkpoint vocabulary is inconsistent")
    return vocabulary
