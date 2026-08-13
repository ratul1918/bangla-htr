"""BiLSTM and Transformer sequence heads shared by model variants."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_length: int = 4096) -> None:
        super().__init__()
        position = torch.arange(max_length).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10_000.0) / d_model)
        )
        encoding = torch.zeros(1, max_length, d_model)
        encoding[0, :, 0::2] = torch.sin(position * scale)
        encoding[0, :, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.size(1) > self.encoding.size(1):
            raise ValueError("Sequence exceeds positional encoding capacity")
        return self.dropout(sequence + self.encoding[:, : sequence.size(1)])


class BiLSTMHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        layers: int,
        dropout: float,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_dim,
            hidden_size,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=sequence.size(1)
        )
        return self.classifier(output)


class TransformerHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        layers: int,
        heads: int,
        feedforward_dim: int,
        dropout: float,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, d_model)
        self.positions = SinusoidalPositionEncoding(d_model, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        sequence = self.positions(self.projection(sequence))
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        padding_mask = positions >= lengths.to(sequence.device).unsqueeze(1)
        return self.classifier(self.encoder(sequence, src_key_padding_mask=padding_mask))
