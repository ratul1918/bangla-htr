#!/usr/bin/env python3
"""Tune a train-only character LM on validation, then apply one frozen decoder."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config
from src.data.vocabulary import normalize_text
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode
from src.decoding.ngram_lm import CharacterNGramLM
from src.experiment import build_test_loader, build_validation_loader
from src.metrics.text_metrics import corpus_metrics
from src.training.checkpoint import vocabulary_from_checkpoint
from src.v10.continuation import excellent_status
from src.v10.inference import build_checkpoint_model
from src.v8_runtime import select_device


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def train_language_model(config: dict, vocabulary) -> CharacterNGramLM:
    frame = pd.read_csv(config["data"]["train_csv"], keep_default_na=False)
    normalization = config["data"].get("unicode_normalization", "NFC")
    sequences = [
        vocabulary.encode(normalize_text(str(text), normalization))
        for text in frame["text"]
    ]
    return CharacterNGramLM(order=5, smoothing=0.1).fit(sequences)


def subset_loader(loader, count: int, seed: int = 42):
    count = min(int(count), len(loader.dataset))
    indices = torch.randperm(
        len(loader.dataset), generator=torch.Generator().manual_seed(seed)
    )[:count].tolist()
    return DataLoader(
        Subset(loader.dataset, indices),
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=loader.collate_fn,
        drop_last=False,
    )


@torch.no_grad()
def evaluate_settings(model, loader, vocabulary, device, settings, language_model, normalization):
    references: list[str] = []
    hypotheses = [[] for _ in settings]
    model.eval()
    for batch in loader:
        logits, lengths = model(batch["images"].to(device), batch["widths"].to(device))
        references.extend(batch["texts"])
        for index, setting in enumerate(settings):
            if setting["decoder"] == "greedy":
                decoded = greedy_decode(logits, vocabulary, lengths)
            else:
                decoded = beam_search_decode(
                    logits,
                    vocabulary,
                    lengths,
                    beam_width=int(setting["beam_width"]),
                    language_model=language_model if setting["lm_weight"] > 0 else None,
                    language_model_weight=float(setting["lm_weight"]),
                    word_bonus=float(setting["word_bonus"]),
                    token_prune=int(setting["token_prune"]),
                )
            hypotheses[index].extend(decoded)
    if not references:
        raise ValueError("Evaluation loader is empty")
    results = []
    for setting, predictions in zip(settings, hypotheses, strict=True):
        metrics = corpus_metrics(references, predictions, normalization=normalization)
        metrics.update(setting)
        metrics.update(excellent_status(metrics))
        results.append(metrics)
    return results, references, hypotheses


def rank(metrics: dict) -> tuple:
    return (
        not metrics["excellent_target_met"],
        float(metrics["wer"]),
        float(metrics["cer"]),
        -float(metrics["exact_accuracy"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tune-samples", type=int, default=320)
    parser.add_argument("--frozen-selection", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    runtime = load_config(args.config)
    config = copy.deepcopy(checkpoint["config"])
    config["data"] = runtime["data"]
    config["training"]["device"] = runtime["training"]["device"]
    config["training"]["num_workers"] = 0
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"]["device"])
    model = build_checkpoint_model(checkpoint, len(vocabulary), device)
    language_model = train_language_model(config, vocabulary)
    train_hash = file_hash(config["data"]["train_csv"])
    checkpoint_hash = file_hash(args.checkpoint)
    normalization = config["data"].get("unicode_normalization", "NFC")

    if args.frozen_selection:
        frozen = json.loads(args.frozen_selection.read_text(encoding="utf-8"))
        if frozen["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Frozen checkpoint changed")
        if frozen["train_csv_sha256"] != train_hash:
            raise ValueError("Training labels changed after LM selection")
        settings = [frozen["selected_setting"]]
        loader = build_test_loader(config, vocabulary, model)
        split = "test"
        tuning_results = None
    else:
        settings = [
            {"decoder": "greedy", "beam_width": None, "lm_weight": 0.0, "word_bonus": 0.0, "token_prune": 15},
            {"decoder": "beam", "beam_width": 10, "lm_weight": 0.0, "word_bonus": 0.0, "token_prune": 15},
        ]
        for weight in (0.10, 0.20, 0.35, 0.50):
            for bonus in (-0.10, 0.0, 0.10):
                settings.append({"decoder": "beam", "beam_width": 10, "lm_weight": weight,
                                 "word_bonus": bonus, "token_prune": 15})
        full_loader = build_validation_loader(config, vocabulary, model)
        tuning_loader = subset_loader(full_loader, args.tune_samples)
        tuning_results, _, _ = evaluate_settings(
            model, tuning_loader, vocabulary, device, settings, language_model, normalization
        )
        settings = [min(tuning_results, key=rank)]
        loader = full_loader
        split = "validation"

    results, references, all_predictions = evaluate_settings(
        model, loader, vocabulary, device, settings, language_model, normalization
    )
    selected = results[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"reference": references, "prediction": all_predictions[0]})
    predictions["exact_match"] = predictions["reference"] == predictions["prediction"]
    predictions.to_csv(args.output.with_suffix(".predictions.csv"), index=False)
    payload = {
        "split": split,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "train_csv_sha256": train_hash,
        "language_model": {"order": language_model.order, "smoothing": language_model.smoothing,
                           "training_split_only": True},
        "tuning_samples": args.tune_samples if tuning_results is not None else None,
        "tuning_results": tuning_results,
        "selected_setting": {key: selected[key] for key in
                             ("decoder", "beam_width", "lm_weight", "word_bonus", "token_prune")},
        "selected_metrics": selected,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
