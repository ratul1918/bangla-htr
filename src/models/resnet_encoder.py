"""ResNet-18 visual encoder modified to retain handwriting time resolution."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def _ceil_divide_by_two(lengths: torch.Tensor) -> torch.Tensor:
    return torch.div(lengths + 1, 2, rounding_mode="floor")


class ResNet18Encoder(nn.Module):
    """ResNet-18 with width downsampling stopped after layer2 (stride eight)."""

    output_channels = 512
    horizontal_stride = 8

    def __init__(self, in_channels: int = 1, pretrained: bool = False) -> None:
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        backbone.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        for layer in (backbone.layer3, backbone.layer4):
            layer[0].conv1.stride = (2, 1)
            layer[0].downsample[0].stride = (2, 1)
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        lengths = widths
        for _ in range(3):
            lengths = _ceil_divide_by_two(lengths)
        return lengths
