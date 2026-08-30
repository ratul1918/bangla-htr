from pathlib import Path

import pytest

from scripts.check_gpu import inspect_cuda
from scripts.train import select_run_directory
from src.configuration import load_config


def test_local_gpu_config_is_crnn_ctc_and_epoch_is_runtime_configurable():
    config = load_config(
        "configs/local_gpu_crnn.yaml", ["training.epochs=73", "training.num_workers=2"]
    )

    assert config["model"]["type"] == "cnn_bilstm_ctc"
    assert config["model"]["recurrent_layers"] == 2
    assert config["training"]["epochs"] == 73
    assert config["training"]["device"] == "cuda"
    assert config["early_stopping"]["enabled"] is True
    assert config["data"]["tokenization"] == "codepoint"


def test_stable_run_directory_refuses_checkpoint_overwrite(tmp_path: Path):
    config = load_config("configs/local_gpu_crnn.yaml")
    run_dir = tmp_path / "stable_run"
    run_dir.mkdir()
    (run_dir / "last_model.pt").write_bytes(b"checkpoint")

    with pytest.raises(FileExistsError, match="use --resume"):
        select_run_directory(config, False, None, run_dir)


def test_resume_must_use_checkpoint_parent_as_run_directory(tmp_path: Path):
    config = load_config("configs/local_gpu_crnn.yaml")
    checkpoint = tmp_path / "run" / "last_model.pt"

    assert select_run_directory(config, False, checkpoint, None) == checkpoint.parent
    with pytest.raises(ValueError, match="parent directory"):
        select_run_directory(config, False, checkpoint, tmp_path / "other")


def test_cuda_inspection_is_structured_even_without_a_gpu():
    report = inspect_cuda()

    assert report["python"]
    assert report["pytorch"]
    assert isinstance(report["cuda_available"], bool)
    assert isinstance(report["gpu_count"], int)
