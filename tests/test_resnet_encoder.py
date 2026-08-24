import torch
from torch import nn

from src.models.resnet_encoder import _adapt_input_conv


def test_pretrained_rgb_filters_are_averaged_for_grayscale():
    original = nn.Conv2d(3, 2, kernel_size=3, bias=False)
    with torch.no_grad():
        original.weight.copy_(torch.arange(original.weight.numel()).reshape_as(original.weight))

    adapted = _adapt_input_conv(original, 1, preserve_weights=True)

    assert adapted.in_channels == 1
    assert torch.equal(adapted.weight, original.weight.mean(dim=1, keepdim=True))
