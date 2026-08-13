"""Lightweight CNN visual sequence encoder with horizontal stride four."""

from __future__ import annotations

import torch
from torch import nn


def _ceil_divide_by_two(lengths: torch.Tensor) -> torch.Tensor:
    return torch.div(lengths + 1, 2, rounding_mode="floor")


class CNNEncoder(nn.Module):
    output_channels = 256
    horizontal_stride = 4

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, self.output_channels, 3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(self.output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        return _ceil_divide_by_two(_ceil_divide_by_two(widths))
