"""A minimally invasive auxiliary grapheme head for the V8 Transformer model."""

from __future__ import annotations

import torch
from torch import nn


class GraphemeAwareCTC(nn.Module):
    """Preserve all V8 parameter names and add a CTC head on shared states.

    The wrapped V8 model is registered by reusing its ``visual_encoder`` and
    ``sequence_head`` attributes. Consequently its state-dict keys remain
    ``visual_encoder.*`` and ``sequence_head.*``; only ``grapheme_head.*`` is new.
    """

    def __init__(self, v8_model: nn.Module, grapheme_vocab_size: int) -> None:
        super().__init__()
        head = getattr(v8_model, "sequence_head", None)
        required = ("projection", "positions", "encoder", "classifier")
        if head is None or any(not hasattr(head, name) for name in required):
            raise TypeError("V9 grapheme supervision requires the V8 Transformer sequence head")
        self.visual_encoder = v8_model.visual_encoder
        self.sequence_head = head
        self.horizontal_stride = v8_model.horizontal_stride
        self.grapheme_head = nn.Linear(head.classifier.in_features, grapheme_vocab_size)

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        return self.visual_encoder.output_lengths(widths)

    def shared_representation(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.visual_encoder(images)
        sequence = feature_map.mean(dim=2).transpose(1, 2).contiguous()
        lengths = self.output_lengths(widths).clamp(max=sequence.size(1))
        sequence = self.sequence_head.positions(self.sequence_head.projection(sequence))
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        padding_mask = positions >= lengths.to(sequence.device).unsqueeze(1)
        shared = self.sequence_head.encoder(sequence, src_key_padding_mask=padding_mask)
        return shared, lengths

    def forward(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared, lengths = self.shared_representation(images, widths)
        return self.sequence_head.classifier(shared), self.grapheme_head(shared), lengths


def load_v8_weights_only(
    model: GraphemeAwareCTC, checkpoint_path, map_location="cpu"
) -> dict:
    """Load V8 model tensors, allowing only the newly introduced head to be absent."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
    if not isinstance(state, dict):
        raise ValueError("V8 checkpoint does not contain a model state dictionary")
    incompat = model.load_state_dict(state, strict=False)
    missing = list(incompat.missing_keys)
    unexpected = list(incompat.unexpected_keys)
    illegal_missing = [key for key in missing if not key.startswith("grapheme_head.")]
    if illegal_missing or unexpected:
        raise RuntimeError(
            f"Incompatible V8 checkpoint; illegal missing={illegal_missing}, unexpected={unexpected}"
        )
    loaded = sorted(set(model.state_dict()) & set(state))
    return {
        "checkpoint": str(checkpoint_path),
        "source_epoch": checkpoint.get("epoch"),
        "loaded_keys": loaded,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "weights_only": True,
        "optimizer_restored": False,
        "scheduler_restored": False,
        "scaler_restored": False,
    }
