from pathlib import Path

import pytest
import torch

from src.data.vocabulary import GraphemeVocabulary
from src.models.factory import build_model
from src.training.checkpoint import checkpoint_state, load_checkpoint, save_checkpoint


def test_complete_checkpoint_roundtrip(tmp_path: Path):
    config = {
        "model": {
            "type": "cnn_bilstm_ctc",
            "in_channels": 1,
            "hidden_size": 16,
            "recurrent_layers": 1,
            "dropout": 0.0,
        }
    }
    vocabulary = GraphemeVocabulary.build(["বাংলা"])
    model = build_model(config["model"], len(vocabulary))
    optimizer = torch.optim.AdamW(model.parameters())
    state = checkpoint_state(
        3, model, optimizer, None, None, 0.2, config, vocabulary, [], {"best": 0.2}
    )
    path = tmp_path / "model.pt"
    save_checkpoint(path, state)
    restored = build_model(config["model"], len(vocabulary))
    loaded = load_checkpoint(path, restored)
    assert loaded["epoch"] == 3
    assert loaded["best_val_cer"] == 0.2
    assert loaded["vocabulary"]["tokens"] == vocabulary.tokens


def test_failed_checkpoint_write_removes_partial_file(tmp_path: Path, monkeypatch):
    path = tmp_path / "model.pt"
    temporary = tmp_path / "model.pt.tmp"

    def fail_after_partial_write(_state, destination):
        Path(destination).write_bytes(b"incomplete checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, {"epoch": 1})

    assert not temporary.exists()
    assert not path.exists()
