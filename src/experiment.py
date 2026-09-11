"""Shared experiment assembly used by CLI scripts and notebooks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Subset

from src.configuration import resolve_path
from src.data.collate import CTCCollator
from src.data.dataset import BanglaHTRDataset, create_dataloader
from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.data.vocabulary import GraphemeVocabulary
from src.training.sampling import DEFAULT_CONFUSION_TOKENS, TargetedTrainingSampler


def build_vocabulary(config: dict[str, Any]) -> GraphemeVocabulary:
    train_csv = resolve_path(config["data"]["train_csv"])
    frame = pd.read_csv(train_csv, keep_default_na=False)
    vocabulary = GraphemeVocabulary.build(
        frame["text"].astype(str),
        add_unk=bool(config["data"].get("add_unk", True)),
        strategy=str(config["data"].get("tokenization", "grapheme")),
        normalization=config["data"].get("unicode_normalization", "NFC"),
    )
    return vocabulary


def create_run_directory(config: dict[str, Any], smoke_test: bool = False) -> Path:
    name = config["experiment"]["name"]
    seed = int(config["experiment"].get("seed", 42))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "smoke_" if smoke_test else ""
    root = resolve_path(config["experiment"].get("output_dir", "experiments"))
    return root / f"{prefix}{name}_seed{seed}_{timestamp}"


def _short_subset(dataset: BanglaHTRDataset, count: int) -> Subset:
    lengths = dataset.frame["text"].astype(str).str.len()
    indices = lengths.sort_values().index[:count].tolist()
    return Subset(dataset, indices)


def _deterministic_subset(dataset: BanglaHTRDataset, count: int, seed: int) -> Subset:
    count = min(max(1, count), len(dataset))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[
        :count
    ].tolist()
    return Subset(dataset, indices)


def build_loaders(
    config: dict[str, Any],
    vocabulary: GraphemeVocabulary,
    model: torch.nn.Module,
    smoke_test: bool = False,
    exclusions: dict[str, set[str]] | None = None,
):
    exclusions = exclusions or {}
    image_config = ImageTransformConfig.from_dict(
        config["image"], config.get("augmentation")
    )
    data_root = resolve_path(config["data"]["root"])
    train_dataset = BanglaHTRDataset(
        resolve_path(config["data"]["train_csv"]),
        vocabulary,
        HandwritingTransform(image_config, training=True),
        data_root,
        excluded_image_paths=exclusions.get("train"),
    )
    val_dataset = BanglaHTRDataset(
        resolve_path(config["data"]["val_csv"]),
        vocabulary,
        HandwritingTransform(image_config, training=False),
        data_root,
        excluded_image_paths=exclusions.get("val"),
    )
    seed = int(config["experiment"].get("seed", 42))
    if smoke_test:
        train_dataset = _short_subset(train_dataset, 8)
        val_dataset = _short_subset(val_dataset, 4)
    else:
        train_limit = config["data"].get("train_limit")
        val_limit = config["data"].get("val_limit")
        if train_limit is not None:
            train_dataset = _deterministic_subset(
                train_dataset, int(train_limit), seed
            )
        if val_limit is not None:
            val_dataset = _deterministic_subset(
                val_dataset, int(val_limit), seed + 1
            )
    pad_value = (image_config.pad_value - image_config.mean) / image_config.std
    collator = CTCCollator(
        model.output_lengths,
        width_multiple=model.horizontal_stride,
        normalized_pad_value=pad_value,
    )
    training = config["training"]
    configured_batch_size = int(training.get("batch_size", 16))
    if configured_batch_size < 1:
        raise ValueError("training.batch_size must be at least 1")
    batch_size = min(2, configured_batch_size) if smoke_test else configured_batch_size
    workers = 0 if smoke_test else int(training.get("num_workers", 0))
    common = {
        "collate_fn": collator,
        "batch_size": batch_size,
        "seed": seed,
        "num_workers": workers,
        "pin_memory": bool(training.get("pin_memory", False)),
        "persistent_workers": bool(training.get("persistent_workers", False)),
        "prefetch_factor": training.get("prefetch_factor", 2),
    }
    sampling = config.get("sampling", {})
    sampler = None
    confusion_enabled = bool(sampling.get("confusion_aware", {}).get("enabled", False))
    hard_enabled = bool(sampling.get("hard_example_mining", {}).get("enabled", False))
    if not smoke_test and (confusion_enabled or hard_enabled):
        if isinstance(train_dataset, Subset):
            labels = [
                str(train_dataset.dataset.frame.iloc[index]["text"])
                for index in train_dataset.indices
            ]
        else:
            labels = train_dataset.frame["text"].astype(str).tolist()
        confusion = sampling.get("confusion_aware", {})
        hard = sampling.get("hard_example_mining", {})
        sampler = TargetedTrainingSampler(
            labels,
            confusion_enabled=confusion_enabled,
            confusion_multiplier=float(confusion.get("multiplier", 1.5)),
            confusion_tokens=confusion.get("tokens", DEFAULT_CONFUSION_TOKENS),
            hard_enabled=hard_enabled,
            hard_fraction=float(hard.get("mixture_fraction", 0.25)),
            hard_pool_fraction=float(hard.get("pool_fraction", 0.20)),
            seed=seed,
        )
    train_loader = create_dataloader(train_dataset, shuffle=True, sampler=sampler, **common)
    val_loader = create_dataloader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader


def build_test_loader(
    config: dict[str, Any],
    vocabulary: GraphemeVocabulary,
    model: torch.nn.Module,
    excluded_image_paths: set[str] | None = None,
    limit: int | None = None,
):
    image_config = ImageTransformConfig.from_dict(config["image"], {"enabled": False})
    dataset = BanglaHTRDataset(
        resolve_path(config["data"]["test_csv"]),
        vocabulary,
        HandwritingTransform(image_config, training=False),
        resolve_path(config["data"]["root"]),
        limit=limit,
        excluded_image_paths=excluded_image_paths,
    )
    collator = CTCCollator(
        model.output_lengths,
        width_multiple=model.horizontal_stride,
        normalized_pad_value=(image_config.pad_value - image_config.mean) / image_config.std,
    )
    training = config["training"]
    return create_dataloader(
        dataset,
        collator,
        batch_size=int(training.get("batch_size", 16)),
        shuffle=False,
        seed=int(config["experiment"].get("seed", 42)),
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=bool(training.get("pin_memory", False)),
        persistent_workers=bool(training.get("persistent_workers", False)),
        prefetch_factor=training.get("prefetch_factor", 2),
    )


def build_validation_loader(
    config: dict[str, Any],
    vocabulary: GraphemeVocabulary,
    model: torch.nn.Module,
    excluded_image_paths: set[str] | None = None,
    limit: int | None = None,
):
    """Build a deterministic validation-only loader without opening test CSV."""
    image_config = ImageTransformConfig.from_dict(config["image"], {"enabled": False})
    dataset = BanglaHTRDataset(
        resolve_path(config["data"]["val_csv"]),
        vocabulary,
        HandwritingTransform(image_config, training=False),
        resolve_path(config["data"]["root"]),
        limit=limit,
        excluded_image_paths=excluded_image_paths,
    )
    collator = CTCCollator(
        model.output_lengths,
        width_multiple=model.horizontal_stride,
        normalized_pad_value=(image_config.pad_value - image_config.mean) / image_config.std,
    )
    training = config["training"]
    return create_dataloader(
        dataset,
        collator,
        batch_size=int(training.get("batch_size", 16)),
        shuffle=False,
        seed=int(config["experiment"].get("seed", 42)),
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=bool(training.get("pin_memory", False)),
        persistent_workers=bool(training.get("persistent_workers", False)),
        prefetch_factor=training.get("prefetch_factor", 2),
    )
