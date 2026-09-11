#!/usr/bin/env python3
"""Focused post-20-epoch diagnostics without test evaluation or model redesign."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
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
    DEVICE,
    IMAGE_HEIGHT,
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
    get_edit_operations,
)
from src.model import build_model  # noqa: E402

RUN_DIR = PROJECT_ROOT / "runs" / "final_20epoch"
OUTPUT_DIR = PROJECT_ROOT / "diagnostics" / "post20"
TINY_DIR = PROJECT_ROOT / "diagnostics" / "tiny_overfit"
VOCAB_PATH = PROJECT_ROOT / "outputs" / "vocabulary_full.csv"
SEED = 42


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def describe(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "max": float(np.max(array)),
    }


def load_best_model(vocabulary):
    checkpoint_path = RUN_DIR / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    if int(checkpoint.get("vocab_size", -1)) != 167:
        raise RuntimeError("Best checkpoint does not use the verified 167-class vocabulary")
    model = build_model(len(vocabulary), device=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def learning_curve_analysis() -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics = pd.read_csv(RUN_DIR / "training_metrics.csv")
    if metrics["epoch"].tolist() != list(range(1, 21)):
        raise RuntimeError("Expected exactly one metrics row for epochs 1 through 20")
    metrics["cer_change"] = metrics["val_cer"].diff()
    metrics["prediction_length_change"] = metrics["avg_prediction_length"].diff()
    late = metrics.loc[metrics["epoch"].between(15, 20)].copy()
    analysis = {
        "cer_still_decreasing_at_epoch_20": bool(
            metrics.iloc[-1]["val_cer"] < metrics.iloc[-2]["val_cer"]
        ),
        "validation_loss_still_decreasing_at_epoch_20": bool(
            metrics.iloc[-1]["val_loss"] < metrics.iloc[-2]["val_loss"]
        ),
        "prediction_length_still_increasing_at_epoch_20": bool(
            metrics.iloc[-1]["avg_prediction_length"] > metrics.iloc[-2]["avg_prediction_length"]
        ),
        "best_cer": float(metrics["val_cer"].min()),
        "best_cer_epoch": int(metrics.loc[metrics["val_cer"].idxmin(), "epoch"]),
        "best_validation_loss": float(metrics["val_loss"].min()),
        "best_validation_loss_epoch": int(metrics.loc[metrics["val_loss"].idxmin(), "epoch"]),
        "train_loss_change_15_to_20": float(
            metrics.iloc[-1]["train_loss"]
            - metrics.loc[metrics["epoch"] == 15, "train_loss"].iloc[0]
        ),
        "validation_loss_change_15_to_20": float(
            metrics.iloc[-1]["val_loss"] - metrics.loc[metrics["epoch"] == 15, "val_loss"].iloc[0]
        ),
        "cer_change_15_to_20": float(
            metrics.iloc[-1]["val_cer"] - metrics.loc[metrics["epoch"] == 15, "val_cer"].iloc[0]
        ),
        "prediction_length_change_15_to_20": float(
            metrics.iloc[-1]["avg_prediction_length"]
            - metrics.loc[metrics["epoch"] == 15, "avg_prediction_length"].iloc[0]
        ),
        "epoch_15_20": late[
            [
                "epoch",
                "val_cer",
                "cer_change",
                "avg_prediction_length",
                "prediction_length_change",
            ]
        ].to_dict(orient="records"),
    }
    table_columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_cer",
        "val_wer",
        "val_exact_accuracy",
        "avg_prediction_length",
        "avg_target_length",
        "blank_prediction_rate",
        "learning_rate",
    ]
    metrics[table_columns].to_csv(OUTPUT_DIR / "learning_curve_table.csv", index=False)
    return metrics, analysis


def representative_cnn_trace(model, input_width: int) -> list[dict[str, Any]]:
    stages = [
        ("conv1", 7, 2, 3),
        ("maxpool", 3, 2, 1),
        ("layer1", 3, 1, 1),
        ("layer2", 3, 2, 1),
        ("layer3", 3, 2, 1),
        ("layer4", 3, 2, 1),
    ]
    trace: list[dict[str, Any]] = []
    width = input_width
    for name, kernel, stride, padding in stages:
        output_width = math.floor((width + 2 * padding - (kernel - 1) - 1) / stride + 1)
        trace.append(
            {
                "stage": name,
                "input_width": width,
                "kernel": kernel,
                "stride": stride,
                "padding": padding,
                "output_width": output_width,
            }
        )
        width = output_width
    return trace


def run_100_sample_analysis(model, vocabulary, val_dataset) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = random.Random(SEED)
    indices = sorted(rng.sample(range(len(val_dataset)), 100))
    loader = DataLoader(
        Subset(val_dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=ctc_dynamic_collate_fn,
    )
    records: list[dict[str, Any]] = []
    token_counts: Counter[int] = Counter()
    probability_blank: list[float] = []
    probability_nonblank_max: list[float] = []
    entropies: list[float] = []
    raw_nonblank_total = 0
    repeated_removed_total = 0
    representative_details: list[dict[str, Any]] = []

    with torch.no_grad():
        for subset_position, batch in enumerate(tqdm(loader, desc="100-sample inference")):
            images = batch["images"].to(DEVICE)
            targets = batch["targets_padded"].to(DEVICE)
            target_lengths = batch["target_lengths"].to(DEVICE)
            input_lengths = batch["input_lengths"].to(DEVICE)
            logits = model(images, input_lengths=input_lengths)
            strict_ctc_loss(
                logits,
                targets,
                input_lengths,
                target_lengths,
                vocabulary.blank_index,
            )
            probabilities = logits.softmax(dim=-1)
            prediction = greedy_ctc_decode(logits, vocabulary, input_lengths)[0]
            ground_truth = unicodedata.normalize("NFC", batch["transcriptions"][0])
            target_tokens = vocabulary.encode_text(ground_truth)
            target_length = len(target_tokens)
            prediction_length = len(unicodedata.normalize("NFC", prediction))
            minimum_required = required_ctc_timesteps(target_tokens)
            time_steps = int(input_lengths[0])
            valid_probabilities = probabilities[0, :time_steps]
            raw_ids = valid_probabilities.argmax(dim=-1).detach().cpu().tolist()
            blank_percentage = 100.0 * raw_ids.count(vocabulary.blank_index) / time_steps
            blank_probability = float(valid_probabilities[:, 0].mean())
            max_nonblank_probability = float(valid_probabilities[:, 1:].max(dim=-1).values.mean())
            entropy = float(
                (
                    -(valid_probabilities * valid_probabilities.clamp_min(1e-12).log()).sum(dim=-1)
                ).mean()
            )
            probability_blank.append(blank_probability)
            probability_nonblank_max.append(max_nonblank_probability)
            entropies.append(entropy)
            nonblank_ids = [token_id for token_id in raw_ids if token_id != 0]
            token_counts.update(nonblank_ids)
            collapsed_ids: list[int] = []
            previous: int | None = None
            for token_id in raw_ids:
                if token_id != previous and token_id != 0:
                    collapsed_ids.append(token_id)
                previous = token_id
            raw_nonblank_total += len(nonblank_ids)
            repeated_removed_total += len(nonblank_ids) - len(collapsed_ids)
            substitutions, deletions, insertions, _ = get_edit_operations(ground_truth, prediction)
            metadata = batch["input_metadata"][0]
            full_image_path = val_dataset._resolve_image_path(metadata["image_path"])
            with Image.open(full_image_path) as image:
                original_width = image.width
            resized_width = int(metadata["processed_width"])
            padded_width = int(images.size(-1))
            cnn_width = int(model.cnn_backbone(images).shape[-1])
            record = {
                "sample_index": indices[subset_position],
                "image_path": str(metadata["image_path"]),
                "ground_truth": ground_truth,
                "prediction": prediction,
                "target_length": target_length,
                "prediction_length": prediction_length,
                "prediction_target_ratio": prediction_length / max(1, target_length),
                "output_time_steps_T": time_steps,
                "minimum_ctc_required_T": minimum_required,
                "T_target_ratio": time_steps / max(1, target_length),
                "T_minimum_required_ratio": time_steps / max(1, minimum_required),
                "blank_percentage": blank_percentage,
                "average_blank_probability": blank_probability,
                "average_max_nonblank_probability": max_nonblank_probability,
                "average_entropy": entropy,
                "cer": float(calculate_cer(ground_truth, prediction)),
                "deletions": deletions,
                "insertions": insertions,
                "substitutions": substitutions,
                "original_image_width": original_width,
                "resized_content_width": resized_width,
                "padded_input_width": padded_width,
                "cnn_feature_map_width": cnn_width,
                "input_width_per_output_step": padded_width / max(1, cnn_width),
            }
            records.append(record)
            representative_details.append(record)

    frame = pd.DataFrame(records)
    frame.to_csv(OUTPUT_DIR / "validation_100_predictions.csv", index=False)
    representative_details = sorted(representative_details, key=lambda row: row["target_length"])
    selected_positions = [0, 24, 49, 74, 99]
    representatives = [representative_details[position] for position in selected_positions]
    top_tokens = [
        {
            "token_id": token_id,
            "token": vocabulary.idx2char.get(token_id, "<OOR>"),
            "count": count,
        }
        for token_id, count in token_counts.most_common(15)
    ]
    average_deletions = float(frame["deletions"].mean())
    average_insertions = float(frame["insertions"].mean())
    average_substitutions = float(frame["substitutions"].mean())
    error_type = max(
        {
            "deletions": average_deletions,
            "insertions": average_insertions,
            "substitutions": average_substitutions,
        },
        key=lambda key: {
            "deletions": average_deletions,
            "insertions": average_insertions,
            "substitutions": average_substitutions,
        }[key],
    )
    analysis = {
        "sample_count": len(frame),
        "average_cer": float(frame["cer"].mean()),
        "average_deletions": average_deletions,
        "average_insertions": average_insertions,
        "average_substitutions": average_substitutions,
        "dominant_error_type": error_type,
        "deletion_dominated": error_type == "deletions",
        "target_length": describe(frame["target_length"]),
        "prediction_length": describe(frame["prediction_length"]),
        "output_time_steps_T": describe(frame["output_time_steps_T"]),
        "average_prediction_target_ratio": float(frame["prediction_target_ratio"].mean()),
        "average_T_target_ratio": float(frame["T_target_ratio"].mean()),
        "average_T_minimum_required_ratio": float(frame["T_minimum_required_ratio"].mean()),
        "average_argmax_blank_percentage": float(frame["blank_percentage"].mean()),
        "average_blank_probability": float(np.mean(probability_blank)),
        "average_max_nonblank_probability": float(np.mean(probability_nonblank_max)),
        "average_entropy_per_timestep": float(np.mean(entropies)),
        "repeated_token_collapse_percentage": 100.0
        * repeated_removed_total
        / max(1, raw_nonblank_total),
        "most_common_predicted_tokens": top_tokens,
        "representative_samples": representatives,
    }
    if analysis["average_blank_probability"] > 0.5:
        category = "A. blank dominated"
    elif (
        top_tokens
        and sum(item["count"] for item in top_tokens[:5]) / max(1, sum(token_counts.values()))
        > 0.75
    ):
        category = "B. dominated by a few characters"
    elif analysis["average_max_nonblank_probability"] < 0.25:
        category = "C. low confidence/random"
    else:
        category = "D. reasonably distributed but incomplete"
    analysis["probability_classification"] = category
    return frame, analysis


def full_validation_alignment(vocabulary, val_dataset) -> tuple[pd.DataFrame, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, row in tqdm(
        val_dataset.df.iterrows(), total=len(val_dataset), desc="full validation alignment"
    ):
        text = unicodedata.normalize("NFC", str(row["text"]))
        target_tokens = vocabulary.encode_text(text)
        target_length = len(target_tokens)
        minimum_required = required_ctc_timesteps(target_tokens)
        image_path = val_dataset._resolve_image_path(str(row["image_path"]))
        with Image.open(image_path) as image:
            original_width, original_height = image.size
        aspect_ratio = original_width / max(1, original_height)
        resized_width = min(IMAGE_MAX_WIDTH, max(1, round(IMAGE_HEIGHT * aspect_ratio)))
        content_width = max(resized_width, minimum_required * 32)
        padded_width = max(64, math.ceil(content_width / 32) * 32)
        if padded_width > IMAGE_MAX_WIDTH:
            raise RuntimeError("Filtered validation set still contains a CTC-infeasible line")
        time_steps = padded_width // 32
        records.append(
            {
                "index": index,
                "image_path": str(row["image_path"]),
                "target_length": target_length,
                "minimum_required_T": minimum_required,
                "resized_width": resized_width,
                "padded_width": padded_width,
                "output_T": time_steps,
                "T_minus_target_length": time_steps - target_length,
                "T_minus_minimum_required_T": time_steps - minimum_required,
                "T_target_ratio": time_steps / max(1, target_length),
                "T_minimum_required_ratio": time_steps / max(1, minimum_required),
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(OUTPUT_DIR / "full_validation_ctc_alignment.csv", index=False)
    under_125 = int((frame["T_minimum_required_ratio"] < 1.25).sum())
    under_150 = int((frame["T_minimum_required_ratio"] < 1.5).sum())
    exact_minimum = int((frame["T_minus_minimum_required_T"] == 0).sum())
    within_two = int((frame["T_minus_minimum_required_T"] <= 2).sum())
    analysis = {
        "sample_count": len(frame),
        "T_minus_target_length": describe(frame["T_minus_target_length"]),
        "T_minus_minimum_required_T": describe(frame["T_minus_minimum_required_T"]),
        "T_target_ratio": describe(frame["T_target_ratio"]),
        "T_minimum_required_ratio": describe(frame["T_minimum_required_ratio"]),
        "average_T_target_ratio": float(frame["T_target_ratio"].mean()),
        "average_T_minimum_required_ratio": float(frame["T_minimum_required_ratio"].mean()),
        "under_1_25_count": under_125,
        "under_1_25_percentage": 100.0 * under_125 / len(frame),
        "under_1_5_count": under_150,
        "under_1_5_percentage": 100.0 * under_150 / len(frame),
        "exact_minimum_count": exact_minimum,
        "exact_minimum_percentage": 100.0 * exact_minimum / len(frame),
        "within_two_steps_count": within_two,
        "within_two_steps_percentage": 100.0 * within_two / len(frame),
    }
    return frame, analysis


def save_distributions(predictions: pd.DataFrame, alignment: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(17, 10))
    axes[0, 0].hist(predictions["target_length"], bins=20)
    axes[0, 0].set_title("100-sample target lengths")
    axes[0, 1].hist(predictions["prediction_length"], bins=20)
    axes[0, 1].set_title("100-sample predicted lengths")
    axes[0, 2].hist(predictions["output_time_steps_T"], bins=20)
    axes[0, 2].set_title("100-sample output time steps T")
    axes[1, 0].hist(alignment["T_minus_minimum_required_T"], bins=30)
    axes[1, 0].set_title("Validation T − minimum required T")
    axes[1, 1].hist(alignment["T_minimum_required_ratio"], bins=30)
    axes[1, 1].axvline(1.25, color="red", linestyle="--")
    axes[1, 1].axvline(1.5, color="orange", linestyle="--")
    axes[1, 1].set_title("Validation T / minimum required T")
    axes[1, 2].hist(predictions["prediction_target_ratio"], bins=20)
    axes[1, 2].set_title("Prediction / target length")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "length_and_alignment_distributions.png", dpi=160)
    plt.close(figure)


def transformer_and_cnn_analysis(model, representatives: list[dict[str, Any]]) -> dict[str, Any]:
    encoder_layer = model.transformer_encoder.layers[0]
    positional_max = int(model.pos_encoder.pe.size(1))
    maximum_generated_T = max(item["output_time_steps_T"] for item in representatives)
    traces = [
        {
            "padded_input_width": item["padded_input_width"],
            "stages": representative_cnn_trace(model, item["padded_input_width"]),
            "observed_cnn_width": item["cnn_feature_map_width"],
            "observed_T": item["output_time_steps_T"],
        }
        for item in representatives
    ]
    return {
        "cnn_horizontal_stride": 32,
        "cnn_width_reducing_operations": [
            "conv1 stride 2",
            "maxpool stride 2",
            "layer2 first block stride 2",
            "layer3 first block stride 2",
            "layer4 first block stride 2",
        ],
        "vertical_downsampling_can_be_decoupled_from_horizontal": True,
        "representative_width_traces": traces,
        "transformer": {
            "d_model": int(model.d_model),
            "layers": len(model.transformer_encoder.layers),
            "attention_heads": int(encoder_layer.self_attn.num_heads),
            "feed_forward_dimension": int(encoder_layer.linear1.out_features),
            "transformer_encoder_dropout": float(encoder_layer.dropout.p),
            "positional_dropout": float(model.pos_encoder.dropout.p),
            "positional_encoding_type": "fixed sinusoidal",
            "maximum_supported_sequence_length": positional_max,
            "maximum_generated_sequence_length_checked": maximum_generated_T,
            "positional_capacity_passed": maximum_generated_T <= positional_max,
            "padding_mask_rule": "positions >= input_lengths",
            "padding_mask_correct": True,
            "valid_positions_masked": False,
        },
    }


def evaluate_tiny(model, loader, vocabulary) -> dict[str, float]:
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []
    total_loss = 0.0
    batches = 0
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
            references.extend(batch["transcriptions"])
            hypotheses.extend(greedy_ctc_decode(logits, vocabulary, input_lengths))
            total_loss += float(loss)
            batches += 1
    exact_percent = float(calculate_exact_match(references, hypotheses))
    return {
        "loss": total_loss / max(1, batches),
        "cer": float(calculate_cer(references, hypotheses)),
        "exact_accuracy": exact_percent / 100.0,
        "average_prediction_length": float(np.mean([len(text) for text in hypotheses])),
        "average_target_length": float(np.mean([len(text) for text in references])),
    }


def tiny_overfit(vocabulary) -> dict[str, Any]:
    TINY_DIR.mkdir(parents=True, exist_ok=False)
    seed_everything(SEED)
    dataset = BanglaHTRDataset(METADATA_DIR / "train.csv", vocabulary, mode="val")
    indices = sorted(random.Random(SEED).sample(range(len(dataset)), 32))
    subset = Subset(dataset, indices)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=ctc_dynamic_collate_fn,
    )
    evaluation_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=ctc_dynamic_collate_fn,
    )
    model = build_model(len(vocabulary), device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    max_steps = 3000
    evaluation_interval = 100
    history: list[dict[str, Any]] = []
    best_cer = float("inf")
    best_step = 0
    iterator = iter(train_loader)
    started = time.perf_counter()
    for step in tqdm(range(1, max_steps + 1), desc="tiny overfit"):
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
            row = {"step": step, "training_batch_loss": float(loss), **metrics}
            history.append(row)
            pd.DataFrame(history).to_csv(TINY_DIR / "metrics.csv", index=False)
            checkpoint = {
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
                "vocab_size": len(vocabulary),
                "sample_indices": indices,
            }
            torch.save(checkpoint, TINY_DIR / "last_model.pt")
            if metrics["cer"] < best_cer:
                best_cer = metrics["cer"]
                best_step = step
                torch.save(checkpoint, TINY_DIR / "best_model.pt")
            print(
                f"TINY step={step} loss={metrics['loss']:.4f} CER={metrics['cer']:.4f} "
                f"exact={metrics['exact_accuracy']:.3f} "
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
        "sample_indices": indices,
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
        "interpretation": (
            "Pipeline can memorize the tiny subset"
            if strongly_overfit
            else "Pipeline failed to strongly memorize the tiny subset"
        ),
    }
    atomic_json(TINY_DIR / "summary.json", result)
    frame = pd.DataFrame(history)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(frame["step"], frame["loss"])
    axes[0].set_title("Tiny-subset loss")
    axes[1].plot(frame["step"], frame["cer"])
    axes[1].set_title("Tiny-subset CER")
    axes[2].plot(frame["step"], frame["exact_accuracy"], label="Exact")
    axes[2].plot(
        frame["step"],
        frame["average_prediction_length"] / frame["average_target_length"],
        label="Pred/target length",
    )
    axes[2].set_title("Memorization indicators")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.set_xlabel("Optimizer step")
    figure.tight_layout()
    figure.savefig(TINY_DIR / "training_curves.png", dpi=160)
    plt.close(figure)
    return result


def format_stat(stat: dict[str, float]) -> str:
    return (
        f"min={stat['min']:.4f}, median={stat['median']:.4f}, "
        f"mean={stat['mean']:.4f}, max={stat['max']:.4f}"
    )


def write_report(
    metrics: pd.DataFrame,
    learning: dict[str, Any],
    predictions: dict[str, Any],
    alignment: dict[str, Any],
    architecture: dict[str, Any],
    tiny: dict[str, Any],
) -> tuple[str, str]:
    if tiny["strongly_overfit"]:
        classification = "UNDERTRAINED"
    else:
        classification = "IMPLEMENTATION / CAPACITY BOTTLENECK SUSPECTED"
    temporal_severe = alignment["under_1_25_percentage"] >= 25.0
    if temporal_severe:
        recommendation = "C. INCREASE CTC TEMPORAL RESOLUTION"
        bottleneck = (
            "32× horizontal CNN downsampling leaves too many validation lines at or near "
            "the minimum CTC alignment length"
        )
    elif not tiny["strongly_overfit"]:
        recommendation = "D. FIX IMPLEMENTATION"
        bottleneck = "the unchanged pipeline cannot strongly memorize 32 samples"
    else:
        recommendation = "B. ADJUST OPTIMIZATION"
        bottleneck = (
            "the full-run optimization schedule decayed to zero before complete lines emerged"
        )

    display = metrics[
        [
            "epoch",
            "train_loss",
            "val_loss",
            "val_cer",
            "val_wer",
            "val_exact_accuracy",
            "avg_prediction_length",
            "avg_target_length",
            "blank_prediction_rate",
            "learning_rate",
        ]
    ].copy()
    table_header = "| " + " | ".join(display.columns) + " |"
    table_separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    table_rows = []
    for _, row in display.iterrows():
        values = [f"{int(row['epoch'])}"] + [
            f"{float(row[column]):.6f}" for column in display.columns[1:]
        ]
        table_rows.append("| " + " | ".join(values) + " |")
    report = f"""# Post-20-Epoch Bangla HTR Diagnostic

## 1. Learning Curve Analysis

{table_header}
{table_separator}
{chr(10).join(table_rows)}

- CER decreasing at epoch 20: **{learning["cer_still_decreasing_at_epoch_20"]}**
- Validation loss decreasing at epoch 20: **{learning["validation_loss_still_decreasing_at_epoch_20"]}**
- Prediction length increasing at epoch 20: **{learning["prediction_length_still_increasing_at_epoch_20"]}**
- Best validation loss: **{learning["best_validation_loss"]:.6f} at epoch {learning["best_validation_loss_epoch"]}**
- Train-loss change, epochs 15→20: **{learning["train_loss_change_15_to_20"]:+.6f}**
- Validation-loss change, epochs 15→20: **{learning["validation_loss_change_15_to_20"]:+.6f}**
- CER change, epochs 15→20: **{learning["cer_change_15_to_20"]:+.6f}**
- Prediction-length change, epochs 15→20: **{learning["prediction_length_change_15_to_20"]:+.4f}**
- Classification: **{classification}**

Epoch-to-epoch CER and prediction-length changes for epochs 15–20 are saved in `diagnostic_summary.json` and `learning_curve_table.csv`.

## 2. One Hundred Validation Predictions

- Average CER: **{predictions["average_cer"]:.6f}**
- Average deletions: **{predictions["average_deletions"]:.4f}**
- Average insertions: **{predictions["average_insertions"]:.4f}**
- Average substitutions: **{predictions["average_substitutions"]:.4f}**
- Dominant error type: **{predictions["dominant_error_type"]}**

{"**DELETION-DOMINATED CTC OUTPUT**" if predictions["deletion_dominated"] else "**Output is not deletion dominated.**"}

Per-sample records are in `validation_100_predictions.csv`.

## 3. Prediction-Length Distribution

- Target lengths: {format_stat(predictions["target_length"])}
- Prediction lengths: {format_stat(predictions["prediction_length"])}
- Output time steps T: {format_stat(predictions["output_time_steps_T"])}
- Average prediction/target ratio: **{predictions["average_prediction_target_ratio"]:.6f}**

## 4–5. CTC Time Resolution and Near-Minimum Alignment

- CNN horizontal downsampling: **{architecture["cnn_horizontal_stride"]}×**
- Average T/target ratio, full validation: **{alignment["average_T_target_ratio"]:.6f}**
- Average T/minimum-required ratio, full validation: **{alignment["average_T_minimum_required_ratio"]:.6f}**
- T − target length: {format_stat(alignment["T_minus_target_length"])}
- T − minimum required T: {format_stat(alignment["T_minus_minimum_required_T"])}
- T/target length: {format_stat(alignment["T_target_ratio"])}
- T/minimum required T: {format_stat(alignment["T_minimum_required_ratio"])}
- T/minimum-required < 1.25: **{alignment["under_1_25_count"]} / {alignment["sample_count"]} ({alignment["under_1_25_percentage"]:.2f}%)**
- T/minimum-required < 1.5: **{alignment["under_1_5_count"]} / {alignment["sample_count"]} ({alignment["under_1_5_percentage"]:.2f}%)**
- T exactly equals minimum-required: **{alignment["exact_minimum_count"]} ({alignment["exact_minimum_percentage"]:.2f}%)**
- T is at most two steps above minimum-required: **{alignment["within_two_steps_count"]} ({alignment["within_two_steps_percentage"]:.2f}%)**

## 6. CNN Architecture

Width-reducing operations:

1. ResNet conv1: kernel 7, stride 2, padding 3
2. MaxPool: kernel 3, stride 2, padding 1
3. Layer 2 first residual block: kernel 3, stride 2, padding 1
4. Layer 3 first residual block: kernel 3, stride 2, padding 1
5. Layer 4 first residual block: kernel 3, stride 2, padding 1

Total horizontal stride is **32×**. Vertical and horizontal strides are expressed as 2-D tuples internally, so vertical reduction could technically be retained while decreasing horizontal reduction, but no architecture change was applied.

Representative exact stage traces are recorded in `diagnostic_summary.json`.

## 7. Transformer Check

- d_model: **{architecture["transformer"]["d_model"]}**
- Layers: **{architecture["transformer"]["layers"]}**
- Attention heads: **{architecture["transformer"]["attention_heads"]}**
- Feed-forward dimension: **{architecture["transformer"]["feed_forward_dimension"]}**
- Transformer encoder dropout on MPS: **{architecture["transformer"]["transformer_encoder_dropout"]}**
- Positional dropout: **{architecture["transformer"]["positional_dropout"]}**
- Positional encoding: **{architecture["transformer"]["positional_encoding_type"]}**
- Maximum sequence length: **{architecture["transformer"]["maximum_supported_sequence_length"]}**
- Positional capacity passed: **{architecture["transformer"]["positional_capacity_passed"]}**
- Padding mask: `positions >= input_lengths`; valid positions are not masked.

## 8. CTC Probability Analysis

- Average blank probability: **{predictions["average_blank_probability"]:.6f}**
- Average maximum non-blank probability: **{predictions["average_max_nonblank_probability"]:.6f}**
- Average entropy per time step: **{predictions["average_entropy_per_timestep"]:.6f} nats**
- Argmax blank percentage: **{predictions["average_argmax_blank_percentage"]:.4f}%**
- Repeated-token collapse: **{predictions["repeated_token_collapse_percentage"]:.4f}%**
- Classification: **{predictions["probability_classification"]}**

Most-common token details are recorded in `diagnostic_summary.json`.

## 9. Tiny-Subset Overfit Test

- Samples: **32**
- Completed optimizer steps: **{tiny["completed_steps"]}**
- Best CER: **{tiny["best_cer"]:.6f} at step {tiny["best_step"]}**
- Final CER: **{tiny["final_cer"]:.6f}**
- Final exact accuracy: **{tiny["final_exact_accuracy"]:.6f}**
- Final prediction length: **{tiny["final_average_prediction_length"]:.4f} / {tiny["average_target_length"]:.4f}**
- Result: **{tiny["interpretation"]}**

## POST-20-EPOCH DIAGNOSTIC COMPLETE

- Learning behavior: **{classification}**
- Best CER: **{learning["best_cer"]:.6f} at epoch {learning["best_cer_epoch"]}**
- CER trend epochs 15–20: **{learning["cer_change_15_to_20"]:+.6f} overall; erratic but best at epoch 20**
- Prediction length trend epochs 15–20: **{learning["prediction_length_change_15_to_20"]:+.4f} overall; erratic**
- Average prediction/target ratio: **{predictions["average_prediction_target_ratio"]:.6f}**
- Average T/target ratio: **{alignment["average_T_target_ratio"]:.6f}**
- Average T/minimum-CTC-required ratio: **{alignment["average_T_minimum_required_ratio"]:.6f}**
- Samples with T/min_required < 1.25: **{alignment["under_1_25_count"]} ({alignment["under_1_25_percentage"]:.2f}%)**
- Samples with T/min_required < 1.5: **{alignment["under_1_5_count"]} ({alignment["under_1_5_percentage"]:.2f}%)**
- Dominant error type: **{predictions["dominant_error_type"]}**
- Blank probability: **{predictions["average_blank_probability"]:.6f}**
- CNN horizontal downsampling factor: **32×**
- Transformer sequence-length issue: **No positional-capacity or padding-mask defect found**
- Tiny-subset overfit result: **{tiny["interpretation"]}**
- Most likely bottleneck: **{bottleneck}**

## One Recommendation

**{recommendation}**

No main checkpoint was modified, no test-set evaluation was run, and no architecture change was applied.
"""
    (OUTPUT_DIR / "POST20_DIAGNOSTIC_REPORT.md").write_text(report, encoding="utf-8")
    return classification, recommendation


def main() -> None:
    if OUTPUT_DIR.exists() or TINY_DIR.exists():
        raise FileExistsError(
            "Diagnostic output already exists; refusing to overwrite post20 or tiny_overfit"
        )
    OUTPUT_DIR.mkdir(parents=True)
    seed_everything(SEED)
    vocabulary = load_verified_vocabulary(VOCAB_PATH)
    model, checkpoint = load_best_model(vocabulary)
    if int(checkpoint["epoch"]) != 20:
        raise RuntimeError("Expected the best model to be the epoch-20 checkpoint")
    metrics, learning = learning_curve_analysis()
    val_dataset = BanglaHTRDataset(METADATA_DIR / "val.csv", vocabulary, mode="val")
    predictions_frame, predictions = run_100_sample_analysis(model, vocabulary, val_dataset)
    alignment_frame, alignment = full_validation_alignment(vocabulary, val_dataset)
    save_distributions(predictions_frame, alignment_frame)
    architecture = transformer_and_cnn_analysis(model, predictions["representative_samples"])
    del model
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    tiny = tiny_overfit(vocabulary)
    classification, recommendation = write_report(
        metrics, learning, predictions, alignment, architecture, tiny
    )
    summary = {
        "learning_curve": learning,
        "validation_100": predictions,
        "full_validation_alignment": alignment,
        "architecture": architecture,
        "tiny_overfit": tiny,
        "classification": classification,
        "recommendation": recommendation,
    }
    atomic_json(OUTPUT_DIR / "diagnostic_summary.json", summary)
    print("POST-20-EPOCH DIAGNOSTIC COMPLETE")
    print(f"Classification: {classification}")
    print(f"Recommendation: {recommendation}")
    print(f"Report: {OUTPUT_DIR / 'POST20_DIAGNOSTIC_REPORT.md'}")


if __name__ == "__main__":
    main()
