"""Configuration-driven construction of all baseline and proposed models."""

from __future__ import annotations

from typing import Any

from torch import nn

from src.models.cnn_encoder_v8 import CNNEncoder
from src.models.ctc_models import make_bilstm_model, make_transformer_model
from src.models.resnet_encoder import ResNet18Encoder


def build_model(config: dict[str, Any], vocab_size: int) -> nn.Module:
    model_type = config["type"]
    if model_type.startswith("cnn_"):
        encoder = CNNEncoder(in_channels=int(config.get("in_channels", 1)))
    else:
        encoder = ResNet18Encoder(
            in_channels=int(config.get("in_channels", 1)),
            pretrained=bool(config.get("pretrained", False)),
        )
    if "bilstm" in model_type:
        return make_bilstm_model(
            encoder,
            vocab_size,
            hidden_size=int(config.get("hidden_size", 256)),
            layers=int(config.get("recurrent_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
        )
    return make_transformer_model(
        encoder,
        vocab_size,
        d_model=int(config.get("d_model", 256)),
        layers=int(config.get("transformer_layers", 4)),
        heads=int(config.get("attention_heads", 8)),
        feedforward_dim=int(config.get("feedforward_dim", 1024)),
        dropout=float(config.get("dropout", 0.1)),
    )


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "model_size_mb_fp32": total * 4 / 1024**2,
    }
