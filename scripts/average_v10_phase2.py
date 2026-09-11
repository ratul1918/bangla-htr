#!/usr/bin/env python3
"""Average the lowest-WER phase-two V10 checkpoints without changing architecture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.checkpoint import average_model_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.count < 2:
        raise ValueError("Checkpoint averaging requires at least two checkpoints")
    plan = json.loads((args.run_dir / "phase2_20epoch_plan.json").read_text())
    history = pd.read_csv(args.run_dir / "metrics.csv")
    phase = history.loc[
        (history["epoch"] > int(plan["start_epoch"]))
        & (history["epoch"] <= int(plan["target_epoch"]))
    ].sort_values(
        ["val_wer", "val_cer", "val_loss", "val_exact_accuracy"],
        ascending=[True, True, True, False],
    )
    if len(phase) < args.count:
        raise ValueError(f"Need {args.count} completed phase-two checkpoints; found {len(phase)}")
    selected = phase.head(args.count)
    paths = [args.run_dir / "checkpoints" / f"epoch_{int(epoch):03d}.pt" for epoch in selected["epoch"]]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing selected checkpoints: {missing}")
    averaged = average_model_checkpoints(paths, args.output)
    manifest = {
        "output": str(args.output),
        "epochs": selected["epoch"].astype(int).tolist(),
        "validation_cer": selected["val_cer"].tolist(),
        "validation_wer": selected["val_wer"].tolist(),
        "architecture_changed": False,
        "averaged_from": averaged["averaged_from"],
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
