"""ResNet-18 visual encoder modified to retain handwriting time resolution."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def _ceil_divide_by_two(lengths: torch.Tensor) -> torch.Tensor:
    return torch.div(lengths + 1, 2, rounding_mode="floor")


def _adapt_input_conv(
    convolution: nn.Conv2d,
    in_channels: int,
    preserve_weights: bool,
) -> nn.Conv2d:
    """Change input channels without silently discarding pretrained filters."""
    if in_channels < 1:
        raise ValueError("in_channels must be positive")
    if in_channels == convolution.in_channels:
        return convolution
    replacement = nn.Conv2d(
        in_channels,
        convolution.out_channels,
        kernel_size=convolution.kernel_size,
        stride=convolution.stride,
        padding=convolution.padding,
        dilation=convolution.dilation,
        groups=convolution.groups,
        bias=convolution.bias is not None,
        padding_mode=convolution.padding_mode,
    )
    if preserve_weights:
        # Averaging RGB filters is stable for normalized grayscale handwriting.
        grayscale = convolution.weight.detach().mean(dim=1, keepdim=True)
        adapted = grayscale.repeat(1, in_channels, 1, 1)
        with torch.no_grad():
            replacement.weight.copy_(adapted)
            if replacement.bias is not None and convolution.bias is not None:
                replacement.bias.copy_(convolution.bias.detach())
    else:
        nn.init.kaiming_normal_(replacement.weight, mode="fan_out", nonlinearity="relu")
    return replacement


class ResNet18Encoder(nn.Module):
    """ResNet-18 with width downsampling stopped after layer2 (stride eight)."""

    output_channels = 512
    horizontal_stride = 8

    def __init__(self, in_channels: int = 1, pretrained: bool = False) -> None:
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        backbone.conv1 = _adapt_input_conv(
            backbone.conv1, in_channels, preserve_weights=pretrained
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
