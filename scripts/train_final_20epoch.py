#!/usr/bin/env python3
"""Fresh, resumable 20-epoch training for the verified 167-class HTR pipeline."""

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
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
import yaml
from matplotlib.font_manager import FontProperties
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AMP_ENABLED,
    BATCH_SIZE,
    DEVICE,
    GRADIENT_ACCUMULATION_STEPS,
    IMAGE_HEIGHT,
    IMAGE_MAX_WIDTH,
    LEARNING_RATE,
    NUM_WORKERS,
    PIN_MEMORY,
    WEIGHT_DECAY,
)
from src.dataset import BanglaHTRDataset, ctc_dynamic_collate_fn, required_ctc_timesteps
from src.decoder import greedy_ctc_decode
from src.metrics import calculate_cer, calculate_exact_match, calculate_wer
from src.model import build_model, count_parameters
from src.vocabulary import BanglaVocabulary

METRIC_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_cer",
    "val_wer",
    "val_exact_accuracy",
    "learning_rate",
    "epoch_seconds",
    "avg_prediction_length",
    "avg_target_length",
    "blank_prediction_rate",
]


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_configuration(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"experiment", "data", "image", "model", "training", "monitoring"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Final configuration is missing sections: {sorted(missing)}")
    return config


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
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


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def capture_rng_state(train_generator: torch.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "train_loader_generator": train_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    get_mps_state = getattr(torch.mps, "get_rng_state", None)
    if callable(get_mps_state):
        state["mps"] = get_mps_state()
    return state


def restore_rng_state(state: dict[str, Any], train_generator: torch.Generator) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    train_generator.set_state(state["train_loader_generator"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    set_mps_state = getattr(torch.mps, "set_rng_state", None)
    if callable(set_mps_state) and state.get("mps") is not None:
        set_mps_state(state["mps"])


def load_verified_vocabulary(path: Path) -> BanglaVocabulary:
    frame = pd.read_csv(path, keep_default_na=False)
    if not {"Index", "Token"}.issubset(frame.columns):
        raise ValueError(f"Verified vocabulary file has invalid columns: {path}")
    frame = frame.sort_values("Index")
    indices = [int(value) for value in frame["Index"]]
    if indices != list(range(len(frame))):
        raise ValueError("Verified vocabulary indices must be contiguous from zero")
    vocabulary = BanglaVocabulary()
    vocabulary.char2idx = {str(row.Token): int(row.Index) for row in frame.itertuples(index=False)}
    vocabulary.idx2char = {index: token for token, index in vocabulary.char2idx.items()}
    vocabulary.blank_token = "<BLANK>"
    vocabulary.blank_index = 0
    vocabulary.unk_token = "<UNK>"
    if "Frequency" in frame.columns:
        vocabulary.freq_counter = Counter(
            {
                str(row.Token): int(row.Frequency)
                for row in frame.itertuples(index=False)
                if str(row.Token) not in {"<BLANK>", "<UNK>"}
            }
        )
    if len(vocabulary) != 167:
        raise RuntimeError(f"Expected verified vocabulary size 167, received {len(vocabulary)}")
    if vocabulary.blank_index != 0 or vocabulary.char2idx.get("<BLANK>") != 0:
        raise RuntimeError("Verified CTC blank token is not at index 0")
    if vocabulary.char2idx.get("<UNK>") != 166:
        raise RuntimeError("Verified <UNK> token is not at index 166")
    return vocabulary


def validate_splits_and_round_trip(
    config: dict[str, Any], vocabulary: BanglaVocabulary
) -> dict[str, Any]:
    frames = {
        split: pd.read_csv(resolve_path(config["data"][f"{split}_csv"]), keep_default_na=False)
        for split in ("train", "val", "test")
    }
    writer_overlaps: dict[str, list[str]] = {}
    image_overlaps: dict[str, list[str]] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        writers = set(frames[left]["writer_id"].astype(str)) & set(
            frames[right]["writer_id"].astype(str)
        )
        images = set(frames[left]["image_path"].astype(str)) & set(
            frames[right]["image_path"].astype(str)
        )
        writer_overlaps[f"{left}_{right}"] = sorted(writers)
        image_overlaps[f"{left}_{right}"] = sorted(images)
    if any(writer_overlaps.values()) or any(image_overlaps.values()):
        raise RuntimeError("Writer-independent split validation failed")

    round_trip_failures: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    non_nfc: list[dict[str, Any]] = []
    for split, frame in frames.items():
        for row_index, raw_text in enumerate(frame["text"].astype(str)):
            normalized = unicodedata.normalize("NFC", raw_text)
            if normalized != raw_text:
                non_nfc.append({"split": split, "row": row_index})
            decoded = vocabulary.decode_tokens(vocabulary.encode_text(normalized))
            if decoded != normalized:
                round_trip_failures[split].append({"split": split, "row": row_index})
                if len(round_trip_failures[split]) >= 10:
                    break
    if non_nfc:
        raise RuntimeError(f"Found {len(non_nfc)} labels outside verified NFC normalization")
    if round_trip_failures["train"] or round_trip_failures["val"]:
        raise RuntimeError(
            "Training/validation vocabulary round-trip failures: "
            f"{round_trip_failures}"
        )
    return {
        "source_samples": {split: len(frame) for split, frame in frames.items()},
        "writer_overlap": writer_overlaps,
        "image_overlap": image_overlaps,
        "unicode_normalization": "NFC",
        "training_validation_round_trip_failures": 0,
        "test_round_trip_failures": len(round_trip_failures["test"]),
        "test_round_trip_failure_rows": round_trip_failures["test"],
    }


def build_loaders(
    config: dict[str, Any], vocabulary: BanglaVocabulary, seed: int
) -> tuple[DataLoader, DataLoader, torch.Generator]:
    training = config["training"]
    train_dataset = BanglaHTRDataset(
        resolve_path(config["data"]["train_csv"]), vocabulary, mode="train"
    )
    val_dataset = BanglaHTRDataset(resolve_path(config["data"]["val_csv"]), vocabulary, mode="val")
    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": int(training["batch_size"]),
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "collate_fn": ctc_dynamic_collate_fn,
        "drop_last": False,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader, generator


def strict_ctc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_index: int,
) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [B,T,C], received {tuple(logits.shape)}")
    batch_size, time_steps, classes = logits.shape
    if input_lengths.numel() != batch_size or target_lengths.numel() != batch_size:
        raise ValueError("CTC length vectors do not match the batch")
    if int(input_lengths.max()) > time_steps:
        raise ValueError("CTC input length exceeds the model output sequence")
    if targets.ndim != 2 or targets.size(0) != batch_size:
        raise ValueError("Expected padded CTC targets shaped [B,S]")
    for index, target_length in enumerate(target_lengths.detach().cpu().tolist()):
        tokens = targets[index, : int(target_length)]
        if tokens.numel() == 0:
            raise ValueError("Empty CTC target detected")
        if int(tokens.min()) <= blank_index or int(tokens.max()) >= classes:
            raise ValueError("CTC target contains blank or an out-of-range class")
        required = required_ctc_timesteps(tokens.detach().cpu().tolist())
        if int(input_lengths[index]) < required:
            raise ValueError(
                f"CTC alignment failure at batch index {index}: "
                f"input={int(input_lengths[index])}, required={required}"
            )
    log_probs = functional.log_softmax(logits, dim=-1).transpose(0, 1)
    loss_fn = torch.nn.CTCLoss(blank=blank_index, zero_infinity=True)
    if log_probs.device.type == "mps":
        loss = loss_fn(
            log_probs.cpu(),
            targets.cpu(),
            input_lengths.cpu(),
            target_lengths.cpu(),
        ).to(logits.device)
    else:
        loss = loss_fn(log_probs, targets, input_lengths, target_lengths)
    if not torch.isfinite(loss):
        raise FloatingPointError("NaN/Inf CTC loss detected")
    return loss


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    if not batch or batch["images"].size(0) == 0:
        raise RuntimeError("Empty batch detected")
    for key in ("images", "targets_padded", "target_lengths", "input_lengths"):
        batch[key] = batch[key].to(device)
    return batch


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    if warmup_steps != 500:
        raise ValueError("The final experiment requires exactly 500 warmup optimizer steps")
    if total_steps <= warmup_steps:
        raise ValueError("Scheduler total steps must exceed the warmup")

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def preflight_optimizer_step(model, optimizer, batch, vocabulary, device) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = move_batch(batch, device)
    logits = model(batch["images"], input_lengths=batch["input_lengths"])
    loss = strict_ctc_loss(
        logits,
        batch["targets_padded"],
        batch["input_lengths"],
        batch["target_lengths"],
        vocabulary.blank_index,
    )
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def fixed_validation_manifest(
    val_loader: DataLoader, count: int, seed: int
) -> list[dict[str, Any]]:
    dataset = val_loader.dataset
    if count > len(dataset):
        raise ValueError("Not enough validation samples for fixed monitoring")
    indices = sorted(random.Random(seed).sample(range(len(dataset)), count))
    manifest: list[dict[str, Any]] = []
    for index in indices:
        row = dataset.df.iloc[index]
        relative_path = str(row["image_path"])
        manifest.append(
            {
                "index": index,
                "sample_id": str(row.get("line_id", index)),
                "dataset_image_path": relative_path,
                "image_path": str(dataset._resolve_image_path(relative_path).resolve()),
                "ground_truth": unicodedata.normalize("NFC", str(row["text"])),
            }
        )
    return manifest


def bangla_font() -> FontProperties | None:
    for path in (
        Path("/System/Library/Fonts/KohinoorBangla.ttc"),
        Path("/System/Library/Fonts/Supplemental/Bangla MN.ttc"),
        Path("/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc"),
    ):
        if path.is_file():
            return FontProperties(fname=str(path))
    return None


def save_prediction_panel(
    path: Path,
    epoch: int,
    manifest: list[dict[str, Any]],
    predictions: dict[str, str],
) -> None:
    font = bangla_font()
    figure, axes = plt.subplots(len(manifest), 2, figsize=(22, 2.15 * len(manifest)))
    for row_number, item in enumerate(manifest):
        image_axis, text_axis = axes[row_number]
        with Image.open(item["image_path"]) as image:
            image_axis.imshow(image.convert("L"), cmap="gray")
        image_axis.set_title(f"IMAGE {row_number + 1} · {item['sample_id']}", fontsize=9)
        image_axis.axis("off")
        prediction = predictions.get(item["dataset_image_path"])
        if prediction is None:
            raise RuntimeError(f"Missing fixed prediction for {item['dataset_image_path']}")
        truth = item["ground_truth"]
        sample_cer = float(calculate_cer(truth, prediction))
        text_axis.axis("off")
        text_axis.text(
            0.0,
            0.9,
            f"Ground Truth:\n{truth}\n\nPrediction:\n{prediction}\n\nCER: {sample_cer:.4f}",
            va="top",
            ha="left",
            fontsize=11,
            fontproperties=font,
            wrap=True,
        )
    figure.suptitle(f"Fixed validation predictions · Epoch {epoch:02d}", fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.995))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_training_plot(path: Path, history: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(history)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(frame["epoch"], frame["train_loss"], marker="o", label="Train")
    axes[0, 0].plot(frame["epoch"], frame["val_loss"], marker="o", label="Validation")
    axes[0, 0].set_title("CTC loss")
    axes[0, 0].legend()
    axes[0, 1].plot(frame["epoch"], frame["val_cer"], marker="o", label="CER")
    axes[0, 1].plot(frame["epoch"], frame["val_wer"], marker="o", label="WER")
    axes[0, 1].set_title("Validation error rates")
    axes[0, 1].legend()
    axes[1, 0].plot(frame["epoch"], frame["avg_prediction_length"], marker="o", label="Prediction")
    axes[1, 0].plot(frame["epoch"], frame["avg_target_length"], marker="o", label="Target")
    axes[1, 0].set_title("Average character length")
    axes[1, 0].legend()
    axes[1, 1].plot(frame["epoch"], frame["blank_prediction_rate"], marker="o")
    axes[1, 1].set_title("Blank prediction rate")
    for axis in axes.flat:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    vocabulary,
    device,
    accumulation_steps: int,
    gradient_clip: float,
    explosion_threshold: float,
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
        norm_value = float(norm)
        maximum_gradient_norm = max(maximum_gradient_norm, norm_value)
        if norm_value > explosion_threshold:
            print(
                f"WARNING: exploding gradient detected (norm={norm_value:.4f}); "
                f"clipped to {gradient_clip:.4f}"
            )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        optimizer_steps += 1

    for batch_index, batch in enumerate(tqdm(loader, desc="train", leave=False)):
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type,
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
        total_loss += float(loss.detach())
        batches += 1
        if (batch_index + 1) % accumulation_steps == 0:
            optimizer_step()
    if batches == 0:
        raise RuntimeError("Training loader produced no batches")
    if batches % accumulation_steps:
        optimizer_step()
    return total_loss / batches, optimizer_steps, maximum_gradient_norm


def validate(
    model,
    loader,
    vocabulary,
    device,
    monitored_paths: set[str],
) -> dict[str, Any]:
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []
    monitored: dict[str, str] = {}
    total_loss = 0.0
    batches = 0
    blank_frames = 0
    total_frames = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="validate", leave=False):
            batch = move_batch(batch, device)
            logits = model(batch["images"], input_lengths=batch["input_lengths"])
            loss = strict_ctc_loss(
                logits,
                batch["targets_padded"],
                batch["input_lengths"],
                batch["target_lengths"],
                vocabulary.blank_index,
            )
            predictions = greedy_ctc_decode(logits, vocabulary, batch["input_lengths"])
            references.extend(batch["transcriptions"])
            hypotheses.extend(predictions)
            for metadata, prediction in zip(batch["input_metadata"], predictions, strict=True):
                image_path = str(metadata["image_path"])
                if image_path in monitored_paths:
                    monitored[image_path] = prediction
            best = logits.argmax(dim=-1)
            for index, length in enumerate(batch["input_lengths"].detach().cpu().tolist()):
                valid = best[index, : int(length)]
                blank_frames += int((valid == vocabulary.blank_index).sum().item())
                total_frames += int(length)
            total_loss += float(loss)
            batches += 1
    if batches == 0 or not references:
        raise RuntimeError("Validation loader produced no samples")
    exact_percent = float(calculate_exact_match(references, hypotheses))
    return {
        "loss": total_loss / batches,
        "cer": float(calculate_cer(references, hypotheses)),
        "wer": float(calculate_wer(references, hypotheses)),
        "exact_accuracy": exact_percent / 100.0,
        "avg_prediction_length": float(
            np.mean([len(unicodedata.normalize("NFC", text)) for text in hypotheses])
        ),
        "avg_target_length": float(
            np.mean([len(unicodedata.normalize("NFC", text)) for text in references])
        ),
        "blank_prediction_rate": blank_frames / max(1, total_frames),
        "monitored_predictions": monitored,
    }


def checkpoint_payload(
    *,
    epoch: int,
    model,
    optimizer,
    scheduler,
    scaler,
    best_val_cer: float,
    best_epoch: int,
    config: dict[str, Any],
    vocabulary,
    history: list[dict[str, Any]],
    train_generator: torch.Generator,
    optimizer_steps: int,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    payload = {
        "format_version": 3,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_cer": best_val_cer,
        "best_epoch": best_epoch,
        "training_config": config,
        "config": config,
        "vocab_size": len(vocabulary),
        "vocabulary": vocabulary.to_dict(),
        "history": history,
        "rng_state": capture_rng_state(train_generator),
        "optimizer_steps": optimizer_steps,
    }
    if failure_reason is not None:
        payload["failure_reason"] = failure_reason
    return payload


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def print_epoch_summary(row: dict[str, Any], best_cer: float, best_epoch: int) -> None:
    print("========================================")
    print(f"Epoch {row['epoch']} / 20\n")
    print(f"Train Loss: {row['train_loss']:.6f}")
    print(f"Validation Loss: {row['val_loss']:.6f}")
    print(f"CER: {row['val_cer']:.6f}")
    print(f"WER: {row['val_wer']:.6f}")
    print(f"Exact Accuracy: {row['val_exact_accuracy']:.6f}")
    print(f"Average Prediction Length: {row['avg_prediction_length']:.3f}")
    print(f"Average Target Length: {row['avg_target_length']:.3f}")
    print(f"Blank Prediction Rate: {row['blank_prediction_rate']:.6f}")
    print(f"Learning Rate: {row['learning_rate']:.10f}")
    print(f"Epoch Time: {row['epoch_seconds']:.2f} seconds\n")
    print(f"Best CER: {best_cer:.6f}")
    print(f"Best Epoch: {best_epoch}")
    print("===========", flush=True)


def epoch_five_health_check(history: list[dict[str, Any]], config: dict[str, Any]) -> None:
    current = history[-1]
    print("EPOCH 5 HEALTH CHECK")
    diagnostic_path = resolve_path(config["monitoring"]["diagnostic_checkpoint"])
    if diagnostic_path.is_file():
        diagnostic = torch.load(diagnostic_path, map_location="cpu", weights_only=False)
        print(
            "Earlier weak diagnostic: "
            f"epoch={diagnostic.get('epoch')}, CER={diagnostic.get('val_cer', float('nan')):.6f}, "
            f"WER={diagnostic.get('val_wer', float('nan')):.6f}"
        )
    print(
        "Current epoch 5: "
        f"train_loss={current['train_loss']:.6f}, val_loss={current['val_loss']:.6f}, "
        f"CER={current['val_cer']:.6f}, WER={current['val_wer']:.6f}, "
        f"prediction_length={current['avg_prediction_length']:.3f}, "
        f"target_length={current['avg_target_length']:.3f}, "
        f"blank_rate={current['blank_prediction_rate']:.6f}"
    )
    cer_drop = float(history[0]["val_cer"]) - float(current["val_cer"])
    loss_drop = float(history[0]["val_loss"]) - float(current["val_loss"])
    length_ratio = current["avg_prediction_length"] / max(1.0, current["avg_target_length"])
    warnings: list[str] = []
    if 0.78 <= current["val_cer"] <= 0.92 and cer_drop < 0.03:
        warnings.append("CER remains around 0.80–0.90 with almost no downward trend")
    if length_ratio < float(config["monitoring"]["short_prediction_ratio_warning"]):
        warnings.append("prediction length remains extremely short")
    if loss_drop <= 0.0:
        warnings.append("validation loss has stopped improving")
    if current["blank_prediction_rate"] >= float(config["monitoring"]["blank_rate_warning"]):
        warnings.append("blank prediction rate is abnormally high")
    if warnings:
        for warning in warnings:
            print(f"WARNING: {warning}")
        print("Training will continue because no critical numerical failure occurred.")
    else:
        print("Epoch-5 trends do not trigger a health warning.")


def run(args: argparse.Namespace) -> None:
    config = load_configuration(args.config.resolve())
    training = config["training"]
    if int(training["epochs"]) != 20:
        raise ValueError("The final experiment must use exactly 20 epochs")
    validated_constants = {
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "image_height": IMAGE_HEIGHT,
        "image_max_width": IMAGE_MAX_WIDTH,
    }
    expected_constants = {
        "batch_size": int(training["batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "image_height": int(config["image"]["height"]),
        "image_max_width": int(config["image"]["max_width"]),
    }
    if validated_constants != expected_constants:
        raise RuntimeError(
            f"Final config differs from validated preprocessing/training constants: "
            f"{validated_constants} != {expected_constants}"
        )

    seed = int(config["experiment"]["seed"])
    run_dir = resolve_path(config["experiment"]["run_dir"])
    metrics_path = run_dir / "training_metrics.csv"
    predictions_dir = run_dir / "predictions"
    plots_dir = run_dir / "plots"
    resume_path = args.resume.expanduser().resolve() if args.resume else None
    if resume_path and resume_path.parent != run_dir:
        raise ValueError("Resume checkpoint must belong to runs/final_20epoch")
    if not resume_path:
        protected = [
            metrics_path,
            run_dir / "best_model.pt",
            run_dir / "last_model.pt",
            run_dir / "training_config.json",
        ]
        if any(path.exists() for path in protected):
            raise FileExistsError("Final experiment outputs already exist; refusing to overwrite")

    seed_everything(seed)
    vocabulary = load_verified_vocabulary(resolve_path(config["data"]["vocabulary_csv"]))
    split_report = validate_splits_and_round_trip(config, vocabulary)
    model = build_model(len(vocabulary), device=DEVICE)
    if model.vocab_size != 167 or model.fc_classifier.out_features != 167:
        raise RuntimeError("Classifier output dimension does not match the verified vocabulary")
    train_loader, val_loader, train_generator = build_loaders(config, vocabulary, seed)
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError("Train/validation loader produced zero batches")
    remaining_invalid = 0
    for dataset in (train_loader.dataset, val_loader.dataset):
        for text in dataset.df["text"].astype(str):
            if required_ctc_timesteps(vocabulary.encode_text(text)) > IMAGE_MAX_WIDTH // 32:
                remaining_invalid += 1
    if remaining_invalid:
        raise RuntimeError(f"CTC-safe dataset still has {remaining_invalid} invalid samples")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    preflight_gradient_norm = preflight_optimizer_step(
        model, optimizer, next(iter(train_loader)), vocabulary, DEVICE
    )
    with torch.no_grad():
        check_batch = move_batch(next(iter(val_loader)), DEVICE)
        check_logits = model(check_batch["images"], input_lengths=check_batch["input_lengths"])
        if check_logits.shape[-1] != 167:
            raise RuntimeError("Validation loader/model classifier mismatch")
        strict_ctc_loss(
            check_logits,
            check_batch["targets_padded"],
            check_batch["input_lengths"],
            check_batch["target_lengths"],
            vocabulary.blank_index,
        )

    # Rebuild after the mutating optimizer preflight: this is the actual fresh start.
    del model, optimizer, train_loader, val_loader, train_generator
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    seed_everything(seed)
    model = build_model(len(vocabulary), device=DEVICE)
    train_loader, val_loader, train_generator = build_loaders(config, vocabulary, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    accumulation_steps = int(training["gradient_accumulation_steps"])
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_scheduler_steps = optimizer_steps_per_epoch * 20
    scheduler = build_scheduler(optimizer, total_scheduler_steps, int(training["warmup_steps"]))
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(AMP_ENABLED and training["mixed_precision"] and DEVICE.type == "cuda")
    )
    manifest = fixed_validation_manifest(
        val_loader, int(config["monitoring"]["fixed_validation_samples"]), seed
    )
    monitored_paths = {item["dataset_image_path"] for item in manifest}

    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    training_record = {
        **config,
        "derived": {
            "device": str(DEVICE),
            "vocabulary_size": len(vocabulary),
            "ctc_blank_index": vocabulary.blank_index,
            "classifier_output_dimension": model.fc_classifier.out_features,
            "source_samples": split_report["source_samples"],
            "train_samples_after_existing_ctc_filter": len(train_loader.dataset),
            "validation_samples_after_existing_ctc_filter": len(val_loader.dataset),
            "train_ctc_exclusions": train_loader.dataset.excluded_ctc_rows,
            "validation_ctc_exclusions": val_loader.dataset.excluded_ctc_rows,
            "invalid_samples_after_dynamic_ctc_filter": remaining_invalid,
            "batches_per_epoch": len(train_loader),
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "scheduler_total_steps": total_scheduler_steps,
            "warmup_optimizer_steps": int(training["warmup_steps"]),
            "preflight_gradient_norm": preflight_gradient_norm,
            "trainable_parameters": count_parameters(model)[0],
            "total_parameters": count_parameters(model)[1],
            "split_validation": split_report,
        },
    }
    atomic_json(run_dir / "training_config.json", training_record)
    atomic_json(predictions_dir / "fixed_validation_samples.json", manifest)

    print("PRE-FLIGHT PASSED")
    print(f"Run directory: {run_dir}")
    print(f"Device: {DEVICE}")
    print(f"Vocabulary/classes: {len(vocabulary)}")
    print(f"CTC blank index: {vocabulary.blank_index}")
    print(f"Train/validation batches: {len(train_loader)}/{len(val_loader)}")
    print(f"Invalid samples after dynamic CTC filtering: {remaining_invalid}")
    print(f"Optimizer steps per epoch: {optimizer_steps_per_epoch}")
    print(f"Scheduler total steps: {total_scheduler_steps} (warmup: 500)")
    print("Fresh initialization confirmed", flush=True)

    history: list[dict[str, Any]] = []
    best_val_cer = float("inf")
    best_epoch = 0
    start_epoch = 1
    optimizer_steps = 0
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=DEVICE, weights_only=False)
        if int(checkpoint.get("vocab_size", -1)) != 167:
            raise RuntimeError("Resume checkpoint vocabulary mismatch")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        history = list(checkpoint.get("history", []))
        best_val_cer = float(checkpoint.get("best_val_cer", float("inf")))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        start_epoch = int(checkpoint["epoch"]) + 1
        optimizer_steps = int(checkpoint.get("optimizer_steps", 0))
        restore_rng_state(checkpoint.get("rng_state", {}), train_generator)
        print(f"Exact resume prepared from epoch {start_epoch - 1}", flush=True)

    current_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, 21):
            current_epoch = epoch
            started = time.perf_counter()
            train_loss, new_steps, maximum_gradient_norm = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                scaler,
                vocabulary,
                DEVICE,
                accumulation_steps,
                float(training["gradient_clip"]),
                float(config["monitoring"]["exploding_gradient_norm"]),
            )
            optimizer_steps += new_steps
            validation = validate(model, val_loader, vocabulary, DEVICE, monitored_paths)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation["loss"],
                "val_cer": validation["cer"],
                "val_wer": validation["wer"],
                "val_exact_accuracy": validation["exact_accuracy"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": time.perf_counter() - started,
                "avg_prediction_length": validation["avg_prediction_length"],
                "avg_target_length": validation["avg_target_length"],
                "blank_prediction_rate": validation["blank_prediction_rate"],
            }
            if not all(
                math.isfinite(float(row[column])) for column in METRIC_COLUMNS if column != "epoch"
            ):
                raise FloatingPointError("NaN/Inf detected in epoch metrics")
            history.append(row)
            improved = float(validation["cer"]) < best_val_cer
            if improved:
                best_val_cer = float(validation["cer"])
                best_epoch = epoch
            payload = checkpoint_payload(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_cer=best_val_cer,
                best_epoch=best_epoch,
                config=config,
                vocabulary=vocabulary,
                history=history,
                train_generator=train_generator,
                optimizer_steps=optimizer_steps,
            )
            save_checkpoint(run_dir / "last_model.pt", payload)
            if improved:
                save_checkpoint(run_dir / "best_model.pt", payload)
                print("NEW BEST MODEL SAVED", flush=True)
            append_metric(metrics_path, row)
            atomic_json(run_dir / "training_history.json", history)
            save_training_plot(plots_dir / "training_curves.png", history)
            if epoch in set(config["monitoring"]["prediction_epochs"]):
                save_prediction_panel(
                    predictions_dir / f"epoch_{epoch:02d}_predictions.png",
                    epoch,
                    manifest,
                    validation["monitored_predictions"],
                )
            print_epoch_summary(row, best_val_cer, best_epoch)
            print(f"Maximum gradient norm: {maximum_gradient_norm:.6f}")
            if validation["blank_prediction_rate"] >= float(
                config["monitoring"]["blank_rate_warning"]
            ) and validation["avg_prediction_length"] < validation["avg_target_length"] * float(
                config["monitoring"]["short_prediction_ratio_warning"]
            ):
                print("WARNING: possible CTC blank collapse detected; training will continue.")
            if epoch == 5:
                epoch_five_health_check(history, config)
        print(
            f"TRAINING COMPLETE: best validation CER {best_val_cer:.6f} at epoch {best_epoch}",
            flush=True,
        )
    except BaseException as error:
        reason = f"{type(error).__name__}: {error}"
        emergency = checkpoint_payload(
            epoch=current_epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_val_cer=best_val_cer,
            best_epoch=best_epoch,
            config=config,
            vocabulary=vocabulary,
            history=history,
            train_generator=train_generator,
            optimizer_steps=optimizer_steps,
            failure_reason=reason,
        )
        save_checkpoint(run_dir / "emergency_checkpoint.pt", emergency)
        atomic_json(
            run_dir / "failure_log.json",
            {
                "epoch": current_epoch,
                "reason": reason,
                "traceback": traceback.format_exc(),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        print(f"CRITICAL FAILURE: {reason}")
        print(f"Emergency checkpoint saved: {run_dir / 'emergency_checkpoint.pt'}", flush=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "final_20epoch.yaml"
    )
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
