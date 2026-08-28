import pytest
import torch

from src.models.factory import build_model
from src.training.optimizer import build_optimizer
from src.training.trainer import Trainer


def test_differential_encoder_learning_rate():
    model = build_model(
        {
            "type": "cnn_transformer_ctc",
            "in_channels": 1,
            "d_model": 32,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 64,
            "dropout": 0.0,
        },
        vocab_size=12,
    )

    optimizer = build_optimizer(
        model,
        {
            "optimizer": "adamw",
            "learning_rate": 3e-4,
            "encoder_learning_rate": 1e-4,
        },
    )

    assert [group["group_name"] for group in optimizer.param_groups] == [
        "visual_encoder",
        "sequence_head",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [1e-4, 3e-4]
    )


def test_encoder_can_be_frozen_and_unfrozen_for_reset_state_finetuning():
    trainer = Trainer.__new__(Trainer)
    trainer.model = torch.nn.Module()
    trainer.model.visual_encoder = torch.nn.Linear(3, 3)
    trainer._set_encoder_frozen(True)
    assert trainer.encoder_frozen is True
    assert all(not parameter.requires_grad for parameter in trainer.model.visual_encoder.parameters())
    trainer._set_encoder_frozen(False)
    assert trainer.encoder_frozen is False
    assert all(parameter.requires_grad for parameter in trainer.model.visual_encoder.parameters())
