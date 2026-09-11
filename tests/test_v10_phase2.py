from pathlib import Path

import pandas as pd
import pytest
import torch

from scripts.prepare_v10_phase2 import prepare
from src.configuration import load_config, save_config


ROOT = Path(__file__).resolve().parents[1]


def checkpoint(epoch: int, weight: float) -> dict:
    return {
        "format_version": 10,
        "model_family": "BN_HTR_V10_HIGH_ACCURACY",
        "epoch": epoch,
        "best_val_cer": 0.10,
        "model_state_dict": {"weight": torch.tensor([weight])},
        "vocabulary": {"tokens": ["blank", "a"]},
        "grapheme_vocabulary": {"tokens": ["blank", "a"]},
        "history": [{"epoch": epoch}],
    }


def phase_fixture(tmp_path: Path, epoch: int = 42) -> Path:
    config = load_config(ROOT / "configs/v10_high_accuracy.yaml")
    for split in ("train", "val", "test"):
        csv = tmp_path / f"{split}.csv"
        csv.write_text("image_path,text\nx,a\n", encoding="utf-8")
        config["data"][f"{split}_csv"] = str(csv)
    runtime = tmp_path / "runtime.yaml"
    save_config(config, runtime)
    torch.save(checkpoint(epoch, 2.0), tmp_path / "last_model.pt")
    torch.save(checkpoint(36, 1.0), tmp_path / "best_model.pt")
    return runtime


def test_phase2_adds_exactly_twenty_epochs_and_uses_best_weights(tmp_path):
    runtime = phase_fixture(tmp_path)
    original = (tmp_path / "last_model.pt").read_bytes()
    plan = prepare(tmp_path, runtime)
    assert plan["start_epoch"] == 42
    assert plan["target_epoch"] == 62
    restart = torch.load(tmp_path / "phase2_restart_input.pt", weights_only=False)
    assert restart["epoch"] == 42
    assert restart["model_state_dict"]["weight"].item() == 1.0
    assert (tmp_path / "last_model.pt").read_bytes() == original
    assert (tmp_path / "before_phase2_20epochs/last_model.pt").read_bytes() == original


def test_phase2_refuses_incomplete_phase1(tmp_path):
    runtime = phase_fixture(tmp_path, epoch=41)
    with pytest.raises(ValueError, match="epoch 42"):
        prepare(tmp_path, runtime)


def test_phase2_plan_is_immutable(tmp_path):
    runtime = phase_fixture(tmp_path)
    first = prepare(tmp_path, runtime)
    torch.save(checkpoint(48, 3.0), tmp_path / "last_model.pt")
    assert prepare(tmp_path, runtime) == first
