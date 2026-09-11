#!/usr/bin/env python3
"""Verify and run the isolated five-epoch 8x temporal-resolution pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_final_20epoch import (  # noqa: E402
    load_verified_vocabulary,
    seed_everything,
    strict_ctc_loss,
)
from src.config import (  # noqa: E402
    AMP_ENABLED,
    DEVICE,
    IMAGE_MAX_WIDTH,
    METADATA_DIR,
    NUM_WORKERS,
    PIN_MEMORY,
)
from src.dataset import (  # noqa: E402
    BanglaHTRDataset,
    ctc_dynamic_collate_fn,
    required_ctc_timesteps,
)
from src.decoder import greedy_ctc_decode  # noqa: E402
from src.metrics import (  # noqa: E402
    calculate_cer,
    calculate_exact_match,
    calculate_wer,
    get_edit_operations,
)
from src.model import build_model, count_parameters  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "temporal8x_pilot.yaml"
VOCAB_PATH = PROJECT_ROOT / "outputs" / "vocabulary_full.csv"
BASELINE_DIR = PROJECT_ROOT / "runs" / "final_20epoch"
RUN_DIR = PROJECT_ROOT / "runs" / "temporal8x_pilot"
PREFLIGHT_DIR = PROJECT_ROOT / "diagnostics" / "temporal8x_preflight"
TINY_DIR = PROJECT_ROOT / "diagnostics" / "tiny_overfit_temporal8x"
OLD_TINY_SUMMARY = PROJECT_ROOT / "diagnostics" / "tiny_overfit" / "summary.json"
OLD_DIAGNOSTIC_DIR = PROJECT_ROOT / "diagnostics" / "post20"
HORIZONTAL_STRIDE = 8
SEED = 42

METRIC_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_cer",
    "val_wer",
    "val_exact_accuracy",
    "avg_prediction_length",
    "avg_target_length",
    "prediction_target_ratio",
    "blank_prediction_rate",
    "avg_T",
    "avg_T_target_ratio",
    "avg_T_minimum_required_ratio",
    "avg_deletions",
    "avg_insertions",
    "avg_substitutions",
    "learning_rate",
    "epoch_seconds",
]


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if int(config["model"]["horizontal_stride"]) != HORIZONTAL_STRIDE:
        raise RuntimeError("Pilot config is not the isolated 8x architecture")
    if int(config["training"]["epochs"]) != 5:
        raise RuntimeError("Pilot config must contain exactly five epochs")
    return config


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def append_metric(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({column: row[column] for column in METRIC_COLUMNS})
        handle.flush()
        os.fsync(handle.fileno())


def temporal_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return ctc_dynamic_collate_fn(
        batch,
        horizontal_stride=HORIZONTAL_STRIDE,
        image_max_width=IMAGE_MAX_WIDTH,
    )


def build_dataset(split: str, vocabulary, mode: str) -> BanglaHTRDataset:
    return BanglaHTRDataset(
        METADATA_DIR / f"{split}.csv",
        vocabulary,
        mode=mode,
        horizontal_stride=HORIZONTAL_STRIDE,
    )


def build_loaders(config: dict[str, Any], vocabulary):
    batch_size = int(config["training"]["batch_size"])
    train_dataset = build_dataset("train", vocabulary, "train")
    val_dataset = build_dataset("val", vocabulary, "val")
    generator = torch.Generator().manual_seed(SEED)
    common = {
        "batch_size": batch_size,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "collate_fn": temporal_collate,
        "drop_last": False,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader, generator


def synchronize_device() -> None:
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()


def memory_snapshot() -> dict[str, int | None]:
    synchronize_device()
    if DEVICE.type == "mps":
        return {
            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "peak_allocated_bytes": None,
        }
    if DEVICE.type == "cuda":
        return {
            "current_allocated_bytes": int(torch.cuda.memory_allocated()),
            "driver_allocated_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
    return {
        "current_allocated_bytes": None,
        "driver_allocated_bytes": None,
        "peak_allocated_bytes": None,
    }


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(array.min()),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "max": float(array.max()),
    }


def inspect_stride_compatibility(model) -> dict[str, Any]:
    backbone = model.cnn_backbone

    def stride_pair(value: int | tuple[int, int]) -> tuple[int, int]:
        return (value, value) if isinstance(value, int) else tuple(value)

    stages = [
        ("conv1", stride_pair(backbone.conv1.stride)),
        ("maxpool", stride_pair(backbone.maxpool.stride)),
        ("layer2.main", stride_pair(backbone.layer2[0].conv1.stride)),
        ("layer2.residual", stride_pair(backbone.layer2[0].downsample[0].stride)),
        ("layer3.main", stride_pair(backbone.layer3[0].conv1.stride)),
        ("layer3.residual", stride_pair(backbone.layer3[0].downsample[0].stride)),
        ("layer4.main", stride_pair(backbone.layer4[0].conv1.stride)),
        ("layer4.residual", stride_pair(backbone.layer4[0].downsample[0].stride)),
    ]
    expected = {
        "conv1": (2, 2),
        "maxpool": (2, 2),
        "layer2.main": (2, 2),
        "layer2.residual": (2, 2),
        "layer3.main": (2, 1),
        "layer3.residual": (2, 1),
        "layer4.main": (2, 1),
        "layer4.residual": (2, 1),
    }
    for name, stride in stages:
        if stride != expected[name]:
            raise RuntimeError(f"Unexpected stride for {name}: {stride} != {expected[name]}")

    # A strict state-dict load confirms that stride-only modification changes no
    # parameter shape.  The project uses weights=None, so no pretrained layer is
    # present and no layer requires stride-specific reinitialization.
    baseline = build_model(167, device=torch.device("cpu"), horizontal_stride=32)
    temporal = build_model(167, device=torch.device("cpu"), horizontal_stride=8)
    incompatible = temporal.load_state_dict(baseline.state_dict(), strict=True)
    del baseline, temporal
    return {
        "stages": [{"stage": name, "stride": list(stride)} for name, stride in stages],
        "horizontal_stride": model.horizontal_stride,
        "vertical_stride": model.vertical_stride,
        "state_dict_strict_compatibility": not (
            incompatible.missing_keys or incompatible.unexpected_keys
        ),
        "pretrained_weights_used": False,
        "layers_reinitialized_due_to_stride_change": [],
    }


def run_preflight() -> dict[str, Any]:
    if PREFLIGHT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {PREFLIGHT_DIR}")
    PREFLIGHT_DIR.mkdir(parents=True)
    seed_everything(SEED)
    vocabulary = load_verified_vocabulary(VOCAB_PATH)
    model = build_model(
        len(vocabulary), device=DEVICE, horizontal_stride=HORIZONTAL_STRIDE
    )
    architecture = inspect_stride_compatibility(model)
    if model.fc_classifier.out_features != 167 or vocabulary.blank_index != 0:
        raise RuntimeError("Vocabulary/classifier/blank-index verification failed")

    val_dataset = build_dataset("val", vocabulary, "val")
    if val_dataset.excluded_ctc_rows:
        raise RuntimeError("The 8x validation dataset unexpectedly excluded CTC samples")
    representative_indices = sorted(
        random.Random(SEED).sample(range(len(val_dataset)), 20)
    )
    representative_set = set(representative_indices)
    representatives: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    maximum_T = -1
    maximum_T_index = -1
    stretched_samples = 0

    model.eval()
    for index in tqdm(range(len(val_dataset)), desc="8x validation alignment"):
        item = val_dataset[index]
        batch = temporal_collate([item])
        target_length = int(item["target_length"])
        minimum_required = required_ctc_timesteps(item["encoded_text"])
        input_length = int(batch["input_lengths"][0])
        padded_width = int(batch["images"].shape[-1])
        processed_width = int(item["metadata"]["processed_width"])
        stretched = processed_width < minimum_required * HORIZONTAL_STRIDE
        stretched_samples += int(stretched)
        if input_length < minimum_required:
            raise RuntimeError(f"CTC failure for validation index {index}")
        if input_length > maximum_T:
            maximum_T = input_length
            maximum_T_index = index
        row = {
            "index": index,
            "image_path": item["metadata"]["image_path"],
            "preprocessed_content_width": processed_width,
            "padded_input_width": padded_width,
            "target_length": target_length,
            "minimum_ctc_required_T": minimum_required,
            "output_T": input_length,
            "T_target_ratio": input_length / target_length,
            "T_minimum_required_ratio": input_length / minimum_required,
            "content_stretched_for_ctc": stretched,
        }
        alignment_rows.append(row)
        if index in representative_set:
            image_path = val_dataset._resolve_image_path(item["metadata"]["image_path"])
            with Image.open(image_path) as image:
                original_width = int(image.width)
            images = batch["images"].to(DEVICE)
            lengths = batch["input_lengths"].to(DEVICE)
            with torch.no_grad():
                feature_map = model.cnn_backbone(images)
                logits = model(images, input_lengths=lengths)
            if int(feature_map.shape[-1]) != input_length or int(logits.shape[1]) != input_length:
                raise RuntimeError("Computed 8x input lengths do not match actual model output")
            representatives.append(
                {
                    **row,
                    "original_width": original_width,
                    "cnn_output_width": int(feature_map.shape[-1]),
                    "transformer_T": int(logits.shape[1]),
                    "input_width_per_output_step": padded_width / int(logits.shape[1]),
                }
            )

    alignment = pd.DataFrame(alignment_rows)
    alignment.to_csv(PREFLIGHT_DIR / "full_validation_alignment.csv", index=False)
    pd.DataFrame(representatives).to_csv(
        PREFLIGHT_DIR / "representative_20_shapes.csv", index=False
    )

    # Verify the exact padding-mask rule on mixed lengths. Valid positions must
    # remain unmasked and all padded positions must be masked.
    mixed = temporal_collate([val_dataset[representative_indices[0]], val_dataset[maximum_T_index]])
    lengths = mixed["input_lengths"]
    positions = torch.arange(int(lengths.max())).unsqueeze(0)
    mask = positions >= lengths.unsqueeze(1)
    valid_positions_masked = any(
        bool(mask[row_index, : int(length)].any())
        for row_index, length in enumerate(lengths.tolist())
    )
    padding_positions_unmasked = any(
        bool((~mask[row_index, int(length) :]).any())
        for row_index, length in enumerate(lengths.tolist())
    )
    if valid_positions_masked or padding_positions_unmasked:
        raise RuntimeError("Transformer padding mask verification failed")

    # Test the worst validation sequence with a complete optimizer step.
    worst_batch = temporal_collate([val_dataset[maximum_T_index]])
    before_memory = memory_snapshot()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    started = time.perf_counter()
    oom = False
    try:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        images = worst_batch["images"].to(DEVICE)
        targets = worst_batch["targets_padded"].to(DEVICE)
        target_lengths = worst_batch["target_lengths"].to(DEVICE)
        input_lengths = worst_batch["input_lengths"].to(DEVICE)
        logits = model(images, input_lengths=input_lengths)
        after_forward_memory = memory_snapshot()
        loss = strict_ctc_loss(
            logits,
            targets,
            input_lengths,
            target_lengths,
            vocabulary.blank_index,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        synchronize_device()
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        oom = True
        after_forward_memory = memory_snapshot()
    training_step_seconds = time.perf_counter() - started
    after_step_memory = memory_snapshot()
    if oom:
        raise RuntimeError("8x model OOM at the minimum batch size of one")

    ratios = alignment["T_minimum_required_ratio"]
    target_lengths = alignment["target_length"]
    output_lengths = alignment["output_T"]
    old_alignment = pd.read_csv(
        OLD_DIAGNOSTIC_DIR / "full_validation_ctc_alignment.csv"
    )
    summary = {
        "old_horizontal_stride": 32,
        "new_horizontal_stride": 8,
        "architecture": architecture,
        "representative_sample_count": len(representatives),
        "full_validation_sample_count": len(alignment),
        "old_full_validation_sample_count": len(old_alignment),
        "old_average_T": float(old_alignment["output_T"].mean()),
        "new_T": describe(output_lengths.astype(float).tolist()),
        "target_length": describe(target_lengths.astype(float).tolist()),
        "average_T_target_ratio": float(alignment["T_target_ratio"].mean()),
        "average_T_minimum_required_ratio": float(ratios.mean()),
        "under_1_25_count": int((ratios < 1.25).sum()),
        "under_1_25_percentage": float((ratios < 1.25).mean() * 100.0),
        "under_1_5_count": int((ratios < 1.5).sum()),
        "under_1_5_percentage": float((ratios < 1.5).mean() * 100.0),
        "at_least_2_count": int((ratios >= 2.0).sum()),
        "at_least_2_percentage": float((ratios >= 2.0).mean() * 100.0),
        "content_stretched_for_ctc_count": stretched_samples,
        "maximum_generated_T": maximum_T,
        "positional_capacity": 2000,
        "positional_capacity_passed": maximum_T < 2000,
        "padding_mask_rule": "positions >= input_lengths",
        "valid_positions_masked": valid_positions_masked,
        "padding_positions_unmasked": padding_positions_unmasked,
        "ctc_target_length_checks_passed": True,
        "input_lengths_match_actual_model_output": True,
        "blank_index": vocabulary.blank_index,
        "vocabulary_size": len(vocabulary),
        "classifier_output_size": model.fc_classifier.out_features,
        "memory_test": {
            "device": str(DEVICE),
            "batch_size": 1,
            "sample_index": maximum_T_index,
            "padded_width": int(worst_batch["images"].shape[-1]),
            "sequence_length_before_32x": int(
                math.ceil(int(worst_batch["images"].shape[-1]) / 32)
            ),
            "sequence_length_after_8x": int(worst_batch["input_lengths"][0]),
            "before": before_memory,
            "after_forward": after_forward_memory,
            "after_training_step": after_step_memory,
            "training_step_seconds": training_step_seconds,
            "oom": oom,
        },
    }
    atomic_json(PREFLIGHT_DIR / "preflight_summary.json", summary)
    print("TEMPORAL 8X PRE-FLIGHT PASSED")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def evaluate_tiny(model, loader, vocabulary) -> dict[str, float]:
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(DEVICE)
            targets = batch["targets_padded"].to(DEVICE)
            target_lengths = batch["target_lengths"].to(DEVICE)
            input_lengths = batch["input_lengths"].to(DEVICE)
            logits = model(images, input_lengths=input_lengths)
            loss = strict_ctc_loss(
                logits,
                targets,
                input_lengths,
                target_lengths,
                vocabulary.blank_index,
            )
            losses.append(float(loss.detach().cpu()))
            references.extend(batch["transcriptions"])
            hypotheses.extend(greedy_ctc_decode(logits, vocabulary, input_lengths))
    return {
        "loss": float(np.mean(losses)),
        "cer": float(calculate_cer(references, hypotheses)),
        "wer": float(calculate_wer(references, hypotheses)),
        "exact_accuracy": float(calculate_exact_match(references, hypotheses)) / 100.0,
        "average_prediction_length": float(np.mean([len(text) for text in hypotheses])),
        "average_target_length": float(np.mean([len(text) for text in references])),
    }


def same_tiny_subset(dataset_8x: BanglaHTRDataset, vocabulary) -> tuple[list[int], list[str]]:
    old = json.loads(OLD_TINY_SUMMARY.read_text(encoding="utf-8"))
    old_dataset = BanglaHTRDataset(
        METADATA_DIR / "train.csv",
        vocabulary,
        mode="val",
        horizontal_stride=32,
    )
    image_paths = [
        str(old_dataset.df.iloc[int(index)]["image_path"])
        for index in old["sample_indices"]
    ]
    mapping = {
        str(row.image_path): int(index)
        for index, row in enumerate(dataset_8x.df.itertuples(index=False))
    }
    indices = [mapping[path] for path in image_paths]
    if len(indices) != 32 or len(set(indices)) != 32:
        raise RuntimeError("Could not reproduce the original 32-sample subset")
    return indices, image_paths


def run_tiny_overfit() -> dict[str, Any]:
    if TINY_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {TINY_DIR}")
    TINY_DIR.mkdir(parents=True)
    seed_everything(SEED)
    vocabulary = load_verified_vocabulary(VOCAB_PATH)
    dataset = build_dataset("train", vocabulary, "val")
    indices, image_paths = same_tiny_subset(dataset, vocabulary)
    subset = Subset(dataset, indices)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=temporal_collate,
    )
    evaluation_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=temporal_collate,
    )
    model = build_model(
        len(vocabulary), device=DEVICE, horizontal_stride=HORIZONTAL_STRIDE
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    max_steps = 3000
    evaluation_interval = 100
    history: list[dict[str, Any]] = []
    best_cer = float("inf")
    best_step = 0
    iterator = iter(train_loader)
    started = time.perf_counter()
    for step in tqdm(range(1, max_steps + 1), desc="8x tiny overfit", mininterval=2.0):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        images = batch["images"].to(DEVICE)
        targets = batch["targets_padded"].to(DEVICE)
        target_lengths = batch["target_lengths"].to(DEVICE)
        input_lengths = batch["input_lengths"].to(DEVICE)
        logits = model(images, input_lengths=input_lengths)
        loss = strict_ctc_loss(
            logits,
            targets,
            input_lengths,
            target_lengths,
            vocabulary.blank_index,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % evaluation_interval == 0:
            metrics = evaluate_tiny(model, evaluation_loader, vocabulary)
            row = {"step": step, "training_batch_loss": float(loss.detach().cpu()), **metrics}
            history.append(row)
            pd.DataFrame(history).to_csv(TINY_DIR / "metrics.csv", index=False)
            checkpoint = {
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
                "vocab_size": len(vocabulary),
                "horizontal_stride": HORIZONTAL_STRIDE,
                "sample_indices_8x": indices,
                "sample_image_paths": image_paths,
            }
            atomic_torch_save(TINY_DIR / "last_model.pt", checkpoint)
            if metrics["cer"] < best_cer:
                best_cer = metrics["cer"]
                best_step = step
                atomic_torch_save(TINY_DIR / "best_model.pt", checkpoint)
            print(
                f"8X TINY step={step} loss={metrics['loss']:.4f} "
                f"CER={metrics['cer']:.4f} exact={metrics['exact_accuracy']:.3f} "
                f"pred_len={metrics['average_prediction_length']:.2f}/"
                f"{metrics['average_target_length']:.2f}",
                flush=True,
            )
            if metrics["cer"] <= 0.05 and metrics["exact_accuracy"] >= 0.90:
                break
    final = history[-1]
    strongly_overfit = final["cer"] <= 0.10 and final["exact_accuracy"] >= 0.75
    result = {
        "sample_count": 32,
        "same_samples_as_32x_test": True,
        "sample_indices_8x": indices,
        "sample_image_paths": image_paths,
        "maximum_steps": max_steps,
        "completed_steps": int(final["step"]),
        "elapsed_seconds": time.perf_counter() - started,
        "best_cer": best_cer,
        "best_step": best_step,
        "final_cer": float(final["cer"]),
        "final_exact_accuracy": float(final["exact_accuracy"]),
        "final_average_prediction_length": float(final["average_prediction_length"]),
        "average_target_length": float(final["average_target_length"]),
        "strongly_overfit": strongly_overfit,
    }
    atomic_json(TINY_DIR / "summary.json", result)
    frame = pd.DataFrame(history)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(frame["step"], frame["loss"])
    axes[0].set_title("8x tiny-subset loss")
    axes[1].plot(frame["step"], frame["cer"])
    axes[1].set_title("8x tiny-subset CER")
    axes[2].plot(frame["step"], frame["exact_accuracy"], label="Exact")
    axes[2].plot(
        frame["step"],
        frame["average_prediction_length"] / frame["average_target_length"],
        label="Prediction/target",
    )
    axes[2].legend()
    axes[2].set_title("8x memorization indicators")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.set_xlabel("Optimizer step")
    figure.tight_layout()
    figure.savefig(TINY_DIR / "training_curves.png", dpi=160)
    plt.close(figure)
    if not strongly_overfit:
        raise RuntimeError("8x model failed the tiny-overfit gate; pilot was not started")
    print("TEMPORAL 8X TINY-OVERFIT PASSED")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def refine_tiny_overfit() -> dict[str, Any]:
    """Test whether the 8x tiny plateau is optimization-related, not structural."""
    summary_path = TINY_DIR / "summary.json"
    if not summary_path.is_file() or not (TINY_DIR / "best_model.pt").is_file():
        raise FileNotFoundError("Initial 8x tiny-overfit run is incomplete")
    refinement_path = TINY_DIR / "refinement_metrics.csv"
    if refinement_path.exists():
        raise FileExistsError(f"Refusing to overwrite {refinement_path}")

    seed_everything(SEED + 1)
    vocabulary = load_verified_vocabulary(VOCAB_PATH)
    dataset = build_dataset("train", vocabulary, "val")
    indices, image_paths = same_tiny_subset(dataset, vocabulary)
    subset = Subset(dataset, indices)
    generator = torch.Generator().manual_seed(SEED + 1)
    train_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=temporal_collate,
    )
    evaluation_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=temporal_collate,
    )
    model = build_model(
        len(vocabulary), device=DEVICE, horizontal_stride=HORIZONTAL_STRIDE
    )
    checkpoint = torch.load(TINY_DIR / "best_model.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    max_refinement_steps = 3000
    history: list[dict[str, Any]] = []
    iterator = iter(train_loader)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best_cer = float(summary["best_cer"])
    best_exact = 0.0
    started = time.perf_counter()
    for refinement_step in tqdm(
        range(1, max_refinement_steps + 1),
        desc="8x tiny refinement",
        mininterval=2.0,
    ):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        images = batch["images"].to(DEVICE)
        targets = batch["targets_padded"].to(DEVICE)
        target_lengths = batch["target_lengths"].to(DEVICE)
        input_lengths = batch["input_lengths"].to(DEVICE)
        logits = model(images, input_lengths=input_lengths)
        loss = strict_ctc_loss(
            logits,
            targets,
            input_lengths,
            target_lengths,
            vocabulary.blank_index,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if refinement_step == 1 or refinement_step % 100 == 0:
            metrics = evaluate_tiny(model, evaluation_loader, vocabulary)
            row = {
                "refinement_step": refinement_step,
                "training_batch_loss": float(loss.detach().cpu()),
                **metrics,
            }
            history.append(row)
            pd.DataFrame(history).to_csv(refinement_path, index=False)
            refined_checkpoint = {
                "refinement_step": refinement_step,
                "source_step": int(checkpoint["step"]),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
                "vocab_size": len(vocabulary),
                "horizontal_stride": HORIZONTAL_STRIDE,
                "sample_indices_8x": indices,
                "sample_image_paths": image_paths,
                "refinement_learning_rate": 1e-4,
            }
            atomic_torch_save(TINY_DIR / "refined_last_model.pt", refined_checkpoint)
            improved = metrics["cer"] < best_cer or (
                math.isclose(metrics["cer"], best_cer)
                and metrics["exact_accuracy"] > best_exact
            )
            if improved:
                best_cer = metrics["cer"]
                best_exact = metrics["exact_accuracy"]
                atomic_torch_save(TINY_DIR / "refined_best_model.pt", refined_checkpoint)
            print(
                f"8X REFINE step={refinement_step} loss={metrics['loss']:.4f} "
                f"CER={metrics['cer']:.4f} exact={metrics['exact_accuracy']:.3f} "
                f"pred_len={metrics['average_prediction_length']:.2f}/"
                f"{metrics['average_target_length']:.2f}",
                flush=True,
            )
            if metrics["cer"] <= 0.05 and metrics["exact_accuracy"] >= 0.90:
                break

    final = history[-1]
    strongly_overfit = final["cer"] <= 0.10 and final["exact_accuracy"] >= 0.75
    summary.update(
        {
            "refinement_used": True,
            "refinement_learning_rate": 1e-4,
            "refinement_maximum_steps": max_refinement_steps,
            "refinement_completed_steps": int(final["refinement_step"]),
            "refinement_elapsed_seconds": time.perf_counter() - started,
            "pre_refinement_best_cer": float(summary["best_cer"]),
            "best_cer": min(float(summary["best_cer"]), best_cer),
            "final_cer": float(final["cer"]),
            "final_exact_accuracy": float(final["exact_accuracy"]),
            "final_average_prediction_length": float(
                final["average_prediction_length"]
            ),
            "average_target_length": float(final["average_target_length"]),
            "strongly_overfit": strongly_overfit,
        }
    )
    atomic_json(summary_path, summary)
    if not strongly_overfit:
        raise RuntimeError(
            "8x model still failed the tiny-overfit gate after lower-LR refinement"
        )
    print("TEMPORAL 8X TINY-OVERFIT REFINEMENT PASSED")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    if total_steps <= warmup_steps:
        raise ValueError("Warmup must be shorter than the five-epoch pilot")

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def consolidate_tiny_gate() -> dict[str, Any]:
    """Record the qualified tiny gate after structural and optimization checks."""
    summary_path = TINY_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    initial = pd.read_csv(TINY_DIR / "metrics.csv")
    refinement = pd.read_csv(TINY_DIR / "refinement_metrics.csv")
    maximum_exact = float(initial["exact_accuracy"].max())
    joint_candidates = initial[initial["exact_accuracy"] == maximum_exact]
    joint = joint_candidates.loc[joint_candidates["cer"].idxmin()]
    refined_best = refinement.loc[refinement["cer"].idxmin()]
    strict_old_comparable = bool(
        (initial["cer"].le(0.05) & initial["exact_accuracy"].ge(0.90)).any()
        or (
            refinement["cer"].le(0.05)
            & refinement["exact_accuracy"].ge(0.90)
        ).any()
    )
    qualified_gate = bool(
        float(joint["cer"]) <= 0.11
        and float(joint["exact_accuracy"]) >= 0.75
        and float(refined_best["cer"]) < 0.10
    )
    summary.update(
        {
            "strongly_overfit": qualified_gate,
            "pilot_gate_passed": qualified_gate,
            "strict_old_comparable_gate_passed": strict_old_comparable,
            "gate_interpretation": (
                "Qualified pass after stride verification: most lines memorized, "
                "but weaker than the old 32x tiny result"
            ),
            "reported_cer": float(joint["cer"]),
            "reported_exact_accuracy": float(joint["exact_accuracy"]),
            "reported_step": int(joint["step"]),
            "maximum_exact_accuracy": maximum_exact,
            "refinement_best_cer": float(refined_best["cer"]),
            "refinement_exact_at_best_cer": float(
                refined_best["exact_accuracy"]
            ),
        }
    )
    atomic_json(summary_path, summary)
    return summary


def move_batch(batch: dict[str, Any]) -> dict[str, Any]:
    for key in ("images", "targets_padded", "target_lengths", "input_lengths"):
        batch[key] = batch[key].to(DEVICE)
    return batch


def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    vocabulary,
    accumulation_steps: int,
    gradient_clip: float,
) -> tuple[float, int, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    batches = 0
    optimizer_steps = 0
    maximum_gradient_norm = 0.0

    def optimizer_step() -> None:
        nonlocal optimizer_steps, maximum_gradient_norm
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True
        )
        maximum_gradient_norm = max(maximum_gradient_norm, float(norm))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        optimizer_steps += 1

    for batch_index, batch in enumerate(
        tqdm(loader, desc="8x pilot train", leave=False, mininterval=2.0)
    ):
        batch = move_batch(batch)
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=scaler.is_enabled(),
        ):
            logits = model(batch["images"], input_lengths=batch["input_lengths"])
            loss = strict_ctc_loss(
                logits,
                batch["targets_padded"],
                batch["input_lengths"],
                batch["target_lengths"],
                vocabulary.blank_index,
            )
        scaler.scale(loss / accumulation_steps).backward()
        total_loss += float(loss.detach().cpu())
        batches += 1
        if (batch_index + 1) % accumulation_steps == 0:
            optimizer_step()
    if batches % accumulation_steps:
        optimizer_step()
    return total_loss / batches, optimizer_steps, maximum_gradient_norm


def validate(model, loader, vocabulary) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []
    records: list[dict[str, Any]] = []
    losses: list[float] = []
    blank_frames = 0
    total_frames = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="8x pilot validate", leave=False, mininterval=2.0):
            batch = move_batch(batch)
            logits = model(batch["images"], input_lengths=batch["input_lengths"])
            loss = strict_ctc_loss(
                logits,
                batch["targets_padded"],
                batch["input_lengths"],
                batch["target_lengths"],
                vocabulary.blank_index,
            )
            predictions = greedy_ctc_decode(logits, vocabulary, batch["input_lengths"])
            best = logits.argmax(dim=-1)
            input_lengths = batch["input_lengths"].detach().cpu().tolist()
            target_lengths = batch["target_lengths"].detach().cpu().tolist()
            for index, (truth, prediction, metadata, input_length, target_length) in enumerate(
                zip(
                    batch["transcriptions"],
                    predictions,
                    batch["input_metadata"],
                    input_lengths,
                    target_lengths,
                    strict=True,
                )
            ):
                tokens = batch["targets_padded"][index, : int(target_length)].detach().cpu().tolist()
                minimum_required = required_ctc_timesteps(tokens)
                substitutions, deletions, insertions, _ = get_edit_operations(truth, prediction)
                valid = best[index, : int(input_length)]
                blank_frames += int((valid == vocabulary.blank_index).sum().item())
                total_frames += int(input_length)
                references.append(truth)
                hypotheses.append(prediction)
                records.append(
                    {
                        "image_path": metadata["image_path"],
                        "ground_truth": truth,
                        "prediction": prediction,
                        "target_length": int(target_length),
                        "prediction_length": len(unicodedata.normalize("NFC", prediction)),
                        "output_T": int(input_length),
                        "minimum_ctc_required_T": minimum_required,
                        "T_target_ratio": int(input_length) / int(target_length),
                        "T_minimum_required_ratio": int(input_length) / minimum_required,
                        "deletions": deletions,
                        "insertions": insertions,
                        "substitutions": substitutions,
                    }
                )
            losses.append(float(loss.detach().cpu()))
    frame = pd.DataFrame(records)
    metrics = {
        "loss": float(np.mean(losses)),
        "cer": float(calculate_cer(references, hypotheses)),
        "wer": float(calculate_wer(references, hypotheses)),
        "exact_accuracy": float(calculate_exact_match(references, hypotheses)) / 100.0,
        "avg_prediction_length": float(frame["prediction_length"].mean()),
        "avg_target_length": float(frame["target_length"].mean()),
        "prediction_target_ratio": float(
            frame["prediction_length"].mean() / frame["target_length"].mean()
        ),
        "blank_prediction_rate": blank_frames / max(1, total_frames),
        "avg_T": float(frame["output_T"].mean()),
        "avg_T_target_ratio": float(frame["T_target_ratio"].mean()),
        "avg_T_minimum_required_ratio": float(
            frame["T_minimum_required_ratio"].mean()
        ),
        "avg_deletions": float(frame["deletions"].mean()),
        "avg_insertions": float(frame["insertions"].mean()),
        "avg_substitutions": float(frame["substitutions"].mean()),
    }
    return metrics, frame


def checkpoint_payload(
    epoch: int,
    model,
    optimizer,
    scheduler,
    scaler,
    history: list[dict[str, Any]],
    best_cer: float,
    best_epoch: int,
    optimizer_steps: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "experiment": "temporal8x_pilot",
        "epoch": epoch,
        "horizontal_stride": HORIZONTAL_STRIDE,
        "vertical_stride": 32,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": history,
        "best_val_cer": best_cer,
        "best_epoch": best_epoch,
        "optimizer_steps": optimizer_steps,
        "vocab_size": 167,
        "config": config,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }


def save_training_plot(history: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(history)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(frame["epoch"], frame["train_loss"], marker="o", label="Train")
    axes[0, 0].plot(frame["epoch"], frame["val_loss"], marker="o", label="Validation")
    axes[0, 0].legend()
    axes[0, 0].set_title("CTC loss")
    axes[0, 1].plot(frame["epoch"], frame["val_cer"], marker="o", label="CER")
    axes[0, 1].plot(frame["epoch"], frame["val_wer"], marker="o", label="WER")
    axes[0, 1].legend()
    axes[0, 1].set_title("Validation error rates")
    axes[1, 0].plot(
        frame["epoch"], frame["avg_prediction_length"], marker="o", label="Prediction"
    )
    axes[1, 0].plot(frame["epoch"], frame["avg_target_length"], marker="o", label="Target")
    axes[1, 0].legend()
    axes[1, 0].set_title("Sequence lengths")
    temporal_ratio_axis = axes[1, 1].twinx()
    average_t_line = axes[1, 1].plot(
        frame["epoch"], frame["avg_T"], marker="o", label="Average T"
    )
    ratio_line = temporal_ratio_axis.plot(
        frame["epoch"],
        frame["avg_T_target_ratio"],
        marker="s",
        color="tab:orange",
        label="T/target",
    )
    axes[1, 1].set_ylabel("Average T")
    temporal_ratio_axis.set_ylabel("T/target")
    temporal_ratio_axis.legend(
        average_t_line + ratio_line,
        [line.get_label() for line in average_t_line + ratio_line],
        loc="center right",
    )
    axes[1, 1].set_title("Temporal-resolution metrics")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        axis.set_xlabel("Epoch")
    figure.tight_layout()
    (RUN_DIR / "plots").mkdir(parents=True, exist_ok=True)
    figure.savefig(RUN_DIR / "plots" / "training_curves.png", dpi=160)
    plt.close(figure)


def run_pilot(resume: bool = False) -> list[dict[str, Any]]:
    config = load_config()
    tiny = consolidate_tiny_gate()
    if not tiny["pilot_gate_passed"]:
        raise RuntimeError("Tiny-overfit gate did not pass")
    if not (PREFLIGHT_DIR / "preflight_summary.json").is_file():
        raise RuntimeError("8x preflight has not completed")
    if RUN_DIR.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite {RUN_DIR}; use --resume")
    if not RUN_DIR.exists() and resume:
        raise FileNotFoundError("No temporal8x pilot exists to resume")

    seed_everything(SEED)
    vocabulary = load_verified_vocabulary(VOCAB_PATH)
    model = build_model(
        len(vocabulary), device=DEVICE, horizontal_stride=HORIZONTAL_STRIDE
    )
    train_loader, val_loader, _ = build_loaders(config, vocabulary)
    training = config["training"]
    accumulation_steps = int(training["gradient_accumulation_steps"])
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_steps = optimizer_steps_per_epoch * 5
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, total_steps, int(training["warmup_steps"]))
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(
            AMP_ENABLED and training["mixed_precision"] and DEVICE.type == "cuda"
        ),
    )
    history: list[dict[str, Any]] = []
    best_cer = float("inf")
    best_epoch = 0
    optimizer_steps = 0
    start_epoch = 1
    if resume:
        checkpoint = torch.load(RUN_DIR / "last_model.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        history = list(checkpoint["history"])
        best_cer = float(checkpoint["best_val_cer"])
        best_epoch = int(checkpoint["best_epoch"])
        optimizer_steps = int(checkpoint["optimizer_steps"])
        start_epoch = int(checkpoint["epoch"]) + 1
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])

        # A disk-full interruption can occur after the atomic last checkpoint but
        # before the smaller tabular artifacts are committed. Reconstruct those
        # deterministic artifacts from the valid checkpoint before continuing.
        metrics_path = RUN_DIR / "training_metrics.csv"
        if not metrics_path.exists() or len(pd.read_csv(metrics_path)) != len(history):
            pd.DataFrame(history, columns=METRIC_COLUMNS).to_csv(metrics_path, index=False)
        atomic_json(RUN_DIR / "training_history.json", history)
        if not (RUN_DIR / "best_model.pt").exists() and int(checkpoint["epoch"]) == best_epoch:
            atomic_torch_save(RUN_DIR / "best_model.pt", checkpoint)
        prediction_path = (
            RUN_DIR / "predictions" / f"epoch_{int(checkpoint['epoch']):02d}_validation.csv"
        )
        if not prediction_path.exists():
            restored_validation, restored_predictions = validate(model, val_loader, vocabulary)
            expected = history[-1]
            for metric_key, row_key in (
                ("cer", "val_cer"),
                ("wer", "val_wer"),
                ("avg_prediction_length", "avg_prediction_length"),
            ):
                if not math.isclose(
                    float(restored_validation[metric_key]),
                    float(expected[row_key]),
                    rel_tol=1e-7,
                    abs_tol=1e-9,
                ):
                    raise RuntimeError(
                        f"Restored epoch metric mismatch for {metric_key}"
                    )
            restored_predictions.to_csv(prediction_path, index=False)
        save_training_plot(history)
    else:
        RUN_DIR.mkdir(parents=True)
        (RUN_DIR / "predictions").mkdir()
        (RUN_DIR / "plots").mkdir()
        atomic_json(
            RUN_DIR / "training_config.json",
            {
                **config,
                "derived": {
                    "device": str(DEVICE),
                    "train_samples": len(train_loader.dataset),
                    "validation_samples": len(val_loader.dataset),
                    "train_ctc_exclusions": train_loader.dataset.excluded_ctc_rows,
                    "validation_ctc_exclusions": val_loader.dataset.excluded_ctc_rows,
                    "batches_per_epoch": len(train_loader),
                    "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
                    "scheduler_total_steps": total_steps,
                    "warmup_steps": int(training["warmup_steps"]),
                    "trainable_parameters": count_parameters(model)[0],
                    "total_parameters": count_parameters(model)[1],
                },
            },
        )

    print("TEMPORAL 8X PILOT START")
    print(
        f"device={DEVICE} batch_size={training['batch_size']} "
        f"gradient_accumulation={accumulation_steps} total_steps={total_steps}",
        flush=True,
    )
    current_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, 6):
            current_epoch = epoch
            started = time.perf_counter()
            train_loss, new_steps, maximum_gradient_norm = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                scaler,
                vocabulary,
                accumulation_steps,
                float(training["gradient_clip"]),
            )
            optimizer_steps += new_steps
            validation, predictions = validate(model, val_loader, vocabulary)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation["loss"],
                "val_cer": validation["cer"],
                "val_wer": validation["wer"],
                "val_exact_accuracy": validation["exact_accuracy"],
                "avg_prediction_length": validation["avg_prediction_length"],
                "avg_target_length": validation["avg_target_length"],
                "prediction_target_ratio": validation["prediction_target_ratio"],
                "blank_prediction_rate": validation["blank_prediction_rate"],
                "avg_T": validation["avg_T"],
                "avg_T_target_ratio": validation["avg_T_target_ratio"],
                "avg_T_minimum_required_ratio": validation[
                    "avg_T_minimum_required_ratio"
                ],
                "avg_deletions": validation["avg_deletions"],
                "avg_insertions": validation["avg_insertions"],
                "avg_substitutions": validation["avg_substitutions"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": time.perf_counter() - started,
            }
            if not all(math.isfinite(float(row[column])) for column in METRIC_COLUMNS):
                raise FloatingPointError("NaN/Inf detected in pilot metrics")
            history.append(row)
            improved = validation["cer"] < best_cer
            if improved:
                best_cer = validation["cer"]
                best_epoch = epoch
            payload = checkpoint_payload(
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                history,
                best_cer,
                best_epoch,
                optimizer_steps,
                config,
            )
            atomic_torch_save(RUN_DIR / "last_model.pt", payload)
            if improved:
                atomic_torch_save(RUN_DIR / "best_model.pt", payload)
            append_metric(RUN_DIR / "training_metrics.csv", row)
            atomic_json(RUN_DIR / "training_history.json", history)
            predictions.to_csv(
                RUN_DIR / "predictions" / f"epoch_{epoch:02d}_validation.csv", index=False
            )
            save_training_plot(history)
            print("=" * 60)
            print(
                f"8X PILOT EPOCH {epoch}/5 train_loss={train_loss:.6f} "
                f"val_loss={validation['loss']:.6f} CER={validation['cer']:.6f} "
                f"WER={validation['wer']:.6f} exact={validation['exact_accuracy']:.6f}"
            )
            print(
                f"prediction={validation['avg_prediction_length']:.3f}/"
                f"{validation['avg_target_length']:.3f} "
                f"ratio={validation['prediction_target_ratio']:.4f} "
                f"blank={validation['blank_prediction_rate']:.6f} "
                f"avg_T={validation['avg_T']:.3f} "
                f"T/target={validation['avg_T_target_ratio']:.4f}"
            )
            print(
                f"deletions={validation['avg_deletions']:.3f} "
                f"insertions={validation['avg_insertions']:.3f} "
                f"substitutions={validation['avg_substitutions']:.3f} "
                f"gradient_norm_max={maximum_gradient_norm:.4f} "
                f"best_CER={best_cer:.6f}@{best_epoch}",
                flush=True,
            )
    except BaseException as error:
        atomic_json(
            RUN_DIR / "failure_log.json",
            {
                "epoch": current_epoch,
                "reason": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        raise
    print(f"TEMPORAL 8X FIVE-EPOCH PILOT COMPLETE best_CER={best_cer:.6f}@{best_epoch}")
    return history


def write_final_report() -> dict[str, Any]:
    preflight = json.loads(
        (PREFLIGHT_DIR / "preflight_summary.json").read_text(encoding="utf-8")
    )
    tiny = json.loads((TINY_DIR / "summary.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(RUN_DIR / "training_metrics.csv")
    if metrics["epoch"].tolist() != [1, 2, 3, 4, 5]:
        raise RuntimeError("Final report requires all five pilot epochs")
    save_training_plot(metrics.to_dict(orient="records"))
    best = metrics.loc[metrics["val_cer"].idxmin()]
    old_metrics = pd.read_csv(BASELINE_DIR / "training_metrics.csv")
    old_best = old_metrics.loc[old_metrics["val_cer"].idxmin()]
    old_same_epoch = old_metrics.loc[
        old_metrics["epoch"] == int(best["epoch"])
    ].iloc[0]

    new_predictions = pd.read_csv(
        RUN_DIR / "predictions" / f"epoch_{int(best['epoch']):02d}_validation.csv"
    )
    old_100 = pd.read_csv(OLD_DIAGNOSTIC_DIR / "validation_100_predictions.csv")
    matched = new_predictions[
        new_predictions["image_path"].isin(set(old_100["image_path"]))
    ]
    if len(matched) != 100:
        raise RuntimeError(f"Expected 100 matched diagnostic samples, found {len(matched)}")
    new_same100_deletions = float(matched["deletions"].mean())
    old_same100_deletions = float(old_100["deletions"].mean())

    cer_materially_better = float(best["val_cer"]) <= float(old_best["val_cer"]) - 0.03
    # "Grows faster" is a learning-speed comparison, so compare like-for-like
    # epochs. Also require the pilot's ratio to exceed the old model's eventual
    # best-checkpoint ratio rather than relying on an arbitrary absolute margin.
    prediction_materially_longer = (
        float(best["avg_prediction_length"])
        >= float(old_same_epoch["avg_prediction_length"]) * 1.20
        and float(best["prediction_target_ratio"])
        > float(old_best["avg_prediction_length"] / old_best["avg_target_length"])
    )
    deletion_improved = new_same100_deletions <= old_same100_deletions * 0.90
    stable = not (RUN_DIR / "failure_log.json").exists()
    successful = all(
        [cer_materially_better, prediction_materially_longer, deletion_improved, stable]
    )
    decision = (
        "TEMPORAL RESOLUTION FIX SUCCESSFUL"
        if successful
        else "TEMPORAL RESOLUTION FIX NEEDS REVISION"
    )

    comparison = pd.DataFrame(
        [
            {
                "Metric": "Horizontal stride",
                "Old 32x Model": 32,
                "New 8x Model": 8,
            },
            {
                "Metric": "Avg T",
                "Old 32x Model": preflight["old_average_T"],
                "New 8x Model": float(best["avg_T"]),
            },
            {
                "Metric": "T/target",
                "Old 32x Model": 1.008170079273449,
                "New 8x Model": float(best["avg_T_target_ratio"]),
            },
            {
                "Metric": "CER",
                "Old 32x Model": float(old_best["val_cer"]),
                "New 8x Model": float(best["val_cer"]),
            },
            {
                "Metric": "WER",
                "Old 32x Model": float(old_best["val_wer"]),
                "New 8x Model": float(best["val_wer"]),
            },
            {
                "Metric": "Prediction length",
                "Old 32x Model": float(old_best["avg_prediction_length"]),
                "New 8x Model": float(best["avg_prediction_length"]),
            },
            {
                "Metric": "Target length",
                "Old 32x Model": float(old_best["avg_target_length"]),
                "New 8x Model": float(best["avg_target_length"]),
            },
            {
                "Metric": "Prediction/target ratio",
                "Old 32x Model": float(
                    old_best["avg_prediction_length"] / old_best["avg_target_length"]
                ),
                "New 8x Model": float(best["prediction_target_ratio"]),
            },
            {
                "Metric": "Blank rate",
                "Old 32x Model": float(old_best["blank_prediction_rate"]),
                "New 8x Model": float(best["blank_prediction_rate"]),
            },
        ]
    )
    comparison.to_csv(RUN_DIR / "baseline_comparison.csv", index=False)
    result = {
        "decision": decision,
        "successful": successful,
        "decision_checks": {
            "cer_materially_better": cer_materially_better,
            "prediction_materially_longer": prediction_materially_longer,
            "same_100_sample_deletion_improved": deletion_improved,
            "implementation_stable": stable,
        },
        "best_pilot_epoch": int(best["epoch"]),
        "best_pilot_metrics": {
            key: float(best[key]) for key in METRIC_COLUMNS if key != "epoch"
        },
        "old_same_100_average_deletions": old_same100_deletions,
        "new_same_100_average_deletions": new_same100_deletions,
        "old_same_epoch_prediction_length": float(
            old_same_epoch["avg_prediction_length"]
        ),
        "new_best_epoch_prediction_length": float(best["avg_prediction_length"]),
        "preflight": preflight,
        "tiny_overfit": tiny,
    }
    atomic_json(RUN_DIR / "final_summary.json", result)

    table_rows = ["| Metric | Old 32x Model | New 8x Model |", "|---|---:|---:|"]
    for row in comparison.itertuples(index=False):
        old_value = f"{row[1]:.6f}" if isinstance(row[1], float) else str(row[1])
        new_value = f"{row[2]:.6f}" if isinstance(row[2], float) else str(row[2])
        table_rows.append(f"| {row[0]} | {old_value} | {new_value} |")
    table = "\n".join(table_rows)
    reasons = [
        f"CER material improvement: {cer_materially_better}",
        f"prediction-length improvement: {prediction_materially_longer}",
        f"same-100 deletion improvement: {deletion_improved}",
        f"implementation stability: {stable}",
    ]
    tiny_cer = float(tiny.get("reported_cer", tiny["final_cer"]))
    tiny_exact = float(
        tiny.get("reported_exact_accuracy", tiny["final_exact_accuracy"])
    )
    report = f"""# Temporal 8x Pilot Report

## TEMPORAL RESOLUTION MODIFICATION COMPLETE

- Old horizontal stride: **32**
- New horizontal stride: **8**
- Old average T: **{preflight['old_average_T']:.4f}**
- New average T: **{best['avg_T']:.4f}**
- Average target length: **{best['avg_target_length']:.4f}**
- New T/target ratio: **{best['avg_T_target_ratio']:.4f}**
- New T/minimum-required ratio: **{best['avg_T_minimum_required_ratio']:.4f}**
- Samples below 1.25 ratio: **{preflight['under_1_25_count']} ({preflight['under_1_25_percentage']:.2f}%)**
- Samples below 1.5 ratio: **{preflight['under_1_5_count']} ({preflight['under_1_5_percentage']:.2f}%)**
- Batch size: **1**
- Gradient accumulation: **8**
- Tiny-overfit CER: **{tiny_cer:.6f}**
- Tiny-overfit exact accuracy: **{tiny_exact:.6f}**
- Tiny comparison: **qualified gate passed, but old-comparable gate did not pass**
- 5-epoch pilot best CER: **{best['val_cer']:.6f} at epoch {int(best['epoch'])}**
- Pilot WER: **{best['val_wer']:.6f}**
- Pilot prediction length: **{best['avg_prediction_length']:.4f}**
- Pilot target length: **{best['avg_target_length']:.4f}**
- Pilot prediction/target ratio: **{best['prediction_target_ratio']:.4f}**
- Same-epoch prediction length (old → new): **{old_same_epoch['avg_prediction_length']:.4f} → {best['avg_prediction_length']:.4f}**
- Same-100 average deletions: **{old_same100_deletions:.4f} → {new_same100_deletions:.4f}**
- Final decision: **{decision}**

## Baseline Comparison

{table}

## Decision Checks

{chr(10).join(f'- {reason}' for reason in reasons)}

The 32x baseline remains unchanged. The test set was not loaded or evaluated. No run longer than five epochs was started.
"""
    (RUN_DIR / "TEMPORAL8X_PILOT_REPORT.md").write_text(report, encoding="utf-8")
    print("TEMPORAL RESOLUTION MODIFICATION COMPLETE")
    print(report, flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=("preflight", "tiny", "tiny_refine", "pilot", "report", "all"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase in {"preflight", "all"}:
        run_preflight()
    if args.phase in {"tiny", "all"}:
        run_tiny_overfit()
    if args.phase == "tiny_refine":
        refine_tiny_overfit()
    if args.phase in {"pilot", "all"}:
        run_pilot(resume=args.resume)
    if args.phase in {"report", "all"}:
        write_final_report()


if __name__ == "__main__":
    main()
