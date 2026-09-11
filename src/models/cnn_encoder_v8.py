"""Compact CNN baseline retained for compatibility tests and ablations."""

from __future__ import annotations

import torch
from torch import nn


class CNNEncoder(nn.Module):
    output_channels = 256
    horizontal_stride = 8

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        lengths = widths
        for _ in range(3):
            lengths = torch.div(lengths, 2, rounding_mode="floor")
        return lengths
