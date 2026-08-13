"""Composable visual encoder to sequence head CTC architectures."""

from __future__ import annotations

import torch
from torch import nn

from src.models.sequence_heads import BiLSTMHead, TransformerHead


class VisualSequenceCTC(nn.Module):
    def __init__(self, visual_encoder: nn.Module, sequence_head: nn.Module) -> None:
        super().__init__()
        self.visual_encoder = visual_encoder
        self.sequence_head = sequence_head
        self.horizontal_stride = visual_encoder.horizontal_stride

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        return self.visual_encoder.output_lengths(widths)

    def forward(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.visual_encoder(images)
        sequence = feature_map.mean(dim=2).transpose(1, 2).contiguous()
        lengths = self.output_lengths(widths).clamp(max=sequence.size(1))
        logits = self.sequence_head(sequence, lengths)
        return logits, lengths


def make_bilstm_model(
    encoder: nn.Module,
    vocab_size: int,
    hidden_size: int,
    layers: int,
    dropout: float,
) -> VisualSequenceCTC:
    return VisualSequenceCTC(
        encoder,
        BiLSTMHead(
            encoder.output_channels, hidden_size, layers, dropout, vocab_size
        ),
    )


def make_transformer_model(
    encoder: nn.Module,
    vocab_size: int,
    d_model: int,
    layers: int,
    heads: int,
    feedforward_dim: int,
    dropout: float,
) -> VisualSequenceCTC:
    return VisualSequenceCTC(
        encoder,
        TransformerHead(
            encoder.output_channels,
            d_model,
            layers,
            heads,
            feedforward_dim,
            dropout,
            vocab_size,
        ),
    )
