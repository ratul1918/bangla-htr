from pathlib import Path

import torch

from src.configuration import load_config
from src.models.factory import build_model
from src.v10.model import V10GraphemeAwareCTC, load_v9_weights_only
from src.v9.model import GraphemeAwareCTC


def tiny_base(vocab_size=13):
    return build_model(
        {
            "type": "cnn_transformer_ctc",
            "in_channels": 1,
            "d_model": 32,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 64,
            "dropout": 0.0,
        },
        vocab_size,
    )


def test_v10_preserves_proposed_architecture_and_output_contract():
    model = V10GraphemeAwareCTC(tiny_base(), 9, temporal_kernel=3)
    images = torch.randn(2, 1, 64, 128)
    widths = torch.tensor([128, 111])
    chars, graphemes, lengths = model(images, widths)
    assert chars.shape[:2] == graphemes.shape[:2]
    assert chars.shape[-1] == 13
    assert graphemes.shape[-1] == 9
    assert torch.all(lengths > 0)


def test_v10_warm_start_allows_only_new_refiner(tmp_path: Path):
    v9 = GraphemeAwareCTC(tiny_base(), 9)
    path = tmp_path / "v9.pt"
    torch.save(
        {
            "model_family": "BN_HTR_V9_GRAPHEME_AWARE",
            "epoch": 7,
            "best_val_cer": 0.13,
            "model_state_dict": v9.state_dict(),
        },
        path,
    )
    v10 = V10GraphemeAwareCTC(tiny_base(), 9, temporal_kernel=3)
    metadata = load_v9_weights_only(v10, path)
    assert metadata["source_epoch"] == 7
    assert metadata["missing_keys"]
    assert all(key.startswith("sequence_refiner.") for key in metadata["missing_keys"])


def test_v10_targets_are_declared_as_goals():
    config = load_config("configs/v10_high_accuracy.yaml")
    assert config["targets"]["held_out_test_cer"] == 0.05
    assert config["targets"]["held_out_test_wer"] == 0.15
    assert config["early_stopping"]["min_delta"] == 0.0
