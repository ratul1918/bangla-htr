#!/usr/bin/env python3
"""Train any configured baseline or proposed CTC architecture."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config, resolve_path, save_config
from src.data.split_validator import validate_ctc_feasibility, validate_splits
from src.experiment import build_loaders, build_vocabulary, create_run_directory
from src.losses.ctc_loss import CTCLossWithChecks
from src.models.factory import build_model, count_parameters
from src.training.checkpoint import load_checkpoint, vocabulary_from_checkpoint
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.trainer import Trainer
from src.utils.device import describe_device, select_device
from src.utils.logging import write_json
from src.utils.reproducibility import environment_metadata, seed_everything
from src.visualization.training_curves import plot_training_curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument("--resume", type=Path)
    checkpoint_mode.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Load compatible model weights but reset optimizer, scheduler, history, and early stopping",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    seed = int(config["experiment"].get("seed", 42))
    seed_everything(seed, deterministic=bool(config["experiment"].get("deterministic", True)))

    data = config["data"]
    split_report = validate_splits(
        {split: resolve_path(data[f"{split}_csv"]) for split in ("train", "val", "test")},
        data_root=resolve_path(data["root"]),
        hash_images=False,
        inspect_images=False,
        max_label_graphemes=int(data.get("max_label_graphemes", 200)),
    )
    if not split_report["passed"] and not data.get("allow_leakage", False):
        raise SystemExit(f"Serious data leakage detected: {split_report['serious']}")

    device = select_device(config["training"].get("device", "auto"))
    vocabulary = build_vocabulary(config)
    model_config = copy.deepcopy(config["model"])
    if args.resume or args.init_checkpoint:
        model_config["pretrained"] = False
    model = build_model(model_config, len(vocabulary)).to(device)
    initialization = None
    if args.init_checkpoint:
        initial_path = args.init_checkpoint.expanduser().resolve()
        initial = load_checkpoint(initial_path, model, map_location=device)
        initial_vocabulary = vocabulary_from_checkpoint(initial)
        if initial_vocabulary.tokens != vocabulary.tokens:
            raise SystemExit(
                "Initialization checkpoint vocabulary differs from the current training vocabulary"
            )
        initialization = {
            "checkpoint": str(initial_path),
            "source_epoch": int(initial["epoch"]),
            "optimizer_reset": True,
            "scheduler_reset": True,
            "history_reset": True,
            "early_stopping_reset": True,
        }
        print(
            f"Initialized model weights from {initial_path} at epoch {initial['epoch']}; "
            "optimizer, scheduler, history, and early stopping were reset.",
            flush=True,
        )
    ctc_report = validate_ctc_feasibility(
        {split: resolve_path(data[f"{split}_csv"]) for split in ("train", "val", "test")},
        resolve_path(data["root"]),
        vocabulary,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        model.output_lengths,
    )
    policy = data.get("ctc_infeasible_policy", "error")
    if not ctc_report["passed"] and policy == "error":
        raise SystemExit(
            f"CTC-infeasible samples detected; adjust image width/encoder stride: "
            f"{ctc_report['infeasible'][:10]}"
        )
    if not ctc_report["passed"] and policy != "exclude_with_manifest":
        raise SystemExit(f"Unsupported data.ctc_infeasible_policy: {policy}")
    exclusions = {
        split: {
            record["image_path"]
            for record in ctc_report["infeasible"]
            if record["split"] == split
        }
        for split in ("train", "val", "test")
    }
    train_loader, val_loader = build_loaders(
        config, vocabulary, model, args.smoke_test, exclusions=exclusions
    )
    optimizer = build_optimizer(model, config["training"])
    scheduler, interval = build_scheduler(optimizer, config["training"], len(train_loader))
    # Keep a resumed experiment in its original run directory so its metrics,
    # plots, and checkpoints remain one continuous, auditable record.
    run_dir = (
        args.resume.expanduser().resolve().parent
        if args.resume
        else create_run_directory(config, args.smoke_test)
    )
    save_config(config, run_dir / "config.yaml")
    vocabulary.save(run_dir / "vocabulary.json")
    ctc_summary = {
        "splits": ctc_report["splits"],
        "infeasible_samples": len(ctc_report["infeasible"]),
        "near_limit_samples": len(ctc_report["near_limit"]),
        "passed_without_exclusions": ctc_report["passed"],
        "policy": policy,
    }
    metadata = {
        **environment_metadata(seed),
        "device": describe_device(device),
        "parameters": count_parameters(model),
        "vocabulary": {
            "strategy": vocabulary.strategy,
            "classes": len(vocabulary),
            "rare_tokens_below_10": sum(
                frequency < 10 for frequency in vocabulary.frequencies.values()
            ),
        },
        "split_validation": split_report,
        "ctc_feasibility": ctc_summary,
        "initialization": initialization,
    }
    write_json(run_dir / "environment.json", metadata)
    write_json(run_dir / "ctc_feasibility.json", ctc_report)
    pd.DataFrame(ctc_report["infeasible"]).to_csv(
        run_dir / "ctc_exclusions.csv", index=False
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))

    trainer = Trainer(
        model,
        optimizer,
        scheduler,
        interval,
        CTCLossWithChecks(vocabulary.blank_id),
        vocabulary,
        device,
        config,
        run_dir,
    )
    if args.resume:
        trainer.resume(args.resume)
    guard = config.get("initialization_guard", {})
    if (
        args.init_checkpoint
        and not args.smoke_test
        and bool(guard.get("enabled", False))
    ):
        print(
            "Running initialization validation guard before training...",
            flush=True,
        )
        initial_validation = trainer.validate(val_loader)
        write_json(run_dir / "initial_validation.json", initial_validation)
        initial_cer = float(initial_validation["cer"])
        initial_wer = float(initial_validation["wer"])
        maximum_cer = float(guard["max_val_cer"])
        maximum_wer = float(guard["max_val_wer"])
        print(
            f"Initialization validation | CER={initial_cer:.4f} "
            f"(maximum {maximum_cer:.4f}) | WER={initial_wer:.4f} "
            f"(maximum {maximum_wer:.4f})",
            flush=True,
        )
        if initial_cer > maximum_cer or initial_wer > maximum_wer:
            raise SystemExit(
                "INITIALIZATION GUARD FAILED: the checkpoint does not reproduce "
                "acceptable clean validation quality through this configuration. "
                "Training was not started."
            )
        print("INITIALIZATION GUARD PASS: starting training.", flush=True)
    epochs = 1 if args.smoke_test else int(config["training"]["epochs"])
    if args.overfit_one_batch:
        epochs = int(config["training"].get("overfit_epochs", 30))
        fixed_batch = next(iter(train_loader))
        train_loader = [fixed_batch]
        trainer.early_stopping.patience = epochs + 1
    history = trainer.fit(
        train_loader,
        val_loader if not args.overfit_one_batch else train_loader,
        epochs,
        max_train_batches=2 if args.smoke_test else (1 if args.overfit_one_batch else None),
        max_val_batches=1 if (args.smoke_test or args.overfit_one_batch) else None,
    )
    if not history:
        raise RuntimeError("Training produced no history")
    plot_training_curves(pd.DataFrame(history), run_dir / "training_curves")
    if args.smoke_test:
        reload_config = copy.deepcopy(config["model"])
        reload_config["pretrained"] = False
        reloaded = build_model(reload_config, len(vocabulary)).to(device)
        load_checkpoint(run_dir / "last_model.pt", reloaded, map_location=device)
        print("SMOKE TEST PASS: data, forward, CTC, backward, decode, save, and reload completed")
    print(f"Run directory: {run_dir}")
    print("Test split was not evaluated; freeze the configuration, then run scripts/evaluate.py")


if __name__ == "__main__":
    main()
