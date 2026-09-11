from pathlib import Path

import pytest
import torch

from src.data.vocabulary import GraphemeVocabulary
from src.models.factory import build_model
from src.training.checkpoint import (
    checkpoint_state,
    load_checkpoint,
    load_model_weights,
    save_checkpoint,
)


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


def test_initialization_loads_weights_only_with_strict_vocabulary(tmp_path: Path):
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
    source = build_model(config["model"], len(vocabulary))
    optimizer = torch.optim.AdamW(source.parameters(), lr=0.9)
    path = tmp_path / "source.pt"
    save_checkpoint(
        path,
        checkpoint_state(
            9,
            source,
            optimizer,
            None,
            None,
            0.2,
            config,
            vocabulary,
            [],
            {"best": 0.2},
        ),
    )
    target = build_model(config["model"], len(vocabulary))
    loaded = load_model_weights(path, target, vocabulary, config)

    assert loaded["epoch"] == 9
    assert all(
        torch.equal(source.state_dict()[key], target.state_dict()[key])
        for key in source.state_dict()
    )

    different_vocabulary = GraphemeVocabulary.build(["বাংলাদেশ"])
    with pytest.raises(ValueError, match="vocabulary/token ordering"):
        load_model_weights(path, target, different_vocabulary, config)
