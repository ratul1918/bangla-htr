#!/usr/bin/env python3
"""Prepare an immutable second 20-epoch V10 fine-tuning phase."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(run_dir: str | Path, runtime_config: str | Path) -> dict:
    run_dir = Path(run_dir)
    config = load_config(runtime_config)
    plan_path = run_dir / "phase2_20epoch_plan.json"
    split_hashes = {
        split: digest(config["data"][f"{split}_csv"])
        for split in ("train", "val", "test")
    }
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["split_sha256"] != split_hashes:
            raise ValueError("Split CSVs changed since phase two was created")
        return plan

    last_path = run_dir / "last_model.pt"
    best_path = run_dir / "best_model.pt"
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    for state in (last, best):
        if state.get("format_version") != 10:
            raise ValueError("Phase two requires a V10 checkpoint")
        if state.get("model_family") != "BN_HTR_V10_HIGH_ACCURACY":
            raise ValueError("Unexpected checkpoint model family")
    for key in ("vocabulary", "grapheme_vocabulary"):
        if last.get(key) != best.get(key):
            raise ValueError(f"Checkpoint {key} mismatch")
    if last["model_state_dict"].keys() != best["model_state_dict"].keys():
        raise ValueError("Checkpoint architecture differs")
    for key, tensor in last["model_state_dict"].items():
        if tensor.shape != best["model_state_dict"][key].shape:
            raise ValueError(f"Checkpoint tensor shape differs: {key}")

    start_epoch = int(last["epoch"])
    if start_epoch < 42:
        raise ValueError(f"Finish phase one through epoch 42 first; found epoch {start_epoch}")
    backup = run_dir / "before_phase2_20epochs"
    backup.mkdir(exist_ok=True)
    for name in (
        "last_model.pt", "best_model.pt", "metrics.csv", "training_history.json",
        "experiment_config.yaml", "target_status.json",
    ):
        source = run_dir / name
        destination = backup / name
        if source.is_file() and not destination.exists():
            shutil.copyfile(source, destination)

    plan = {
        "start_epoch": start_epoch,
        "target_epoch": start_epoch + 20,
        "additional_epochs": 20,
        "seed": 42,
        "source_weight_epoch": int(best["epoch"]),
        "source_best_val_cer": float(best.get("best_val_cer", float("inf"))),
        "split_sha256": split_hashes,
        "mode": "phase2_best_weights_fresh_optimizer_same_architecture",
    }
    restart = dict(last)
    restart["model_state_dict"] = best["model_state_dict"]
    restart["best_val_cer"] = best["best_val_cer"]
    restart["phase2_source"] = plan
    torch.save(restart, run_dir / "phase2_restart_input.pt")
    temporary = plan_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    temporary.replace(plan_path)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.run_dir, args.config), indent=2))


if __name__ == "__main__":
    main()
