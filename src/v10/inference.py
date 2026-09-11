"""Strict checkpoint construction for V8, V9, and V10 evaluation."""

from __future__ import annotations

import copy

from torch import nn

from src.models.factory import build_model
from src.v9.model import GraphemeAwareCTC
from src.v10.model import V10GraphemeAwareCTC


class CharacterInferenceAdapter(nn.Module):
    """Expose the primary character CTC branch of a multi-task model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.horizontal_stride = model.horizontal_stride

    def output_lengths(self, widths):
        return self.model.output_lengths(widths)

    def forward(self, images, widths):
        character_logits, _, lengths = self.model(images, widths)
        return character_logits, lengths


def build_checkpoint_model(checkpoint: dict, vocabulary_size: int, device):
    """Build the exact recorded family and reject every incompatible tensor."""
    config = checkpoint["config"]
    base_config = copy.deepcopy(config["model"])
    base_config["pretrained"] = False
    base = build_model(base_config, vocabulary_size)
    family = checkpoint.get("model_family")
    grapheme_data = checkpoint.get("grapheme_vocabulary", {})
    grapheme_size = len(grapheme_data.get("tokens", []))

    if family == "BN_HTR_V9_GRAPHEME_AWARE":
        if not grapheme_size:
            raise ValueError("V9 checkpoint is missing grapheme vocabulary tokens")
        multitask = GraphemeAwareCTC(base, grapheme_size).to(device)
        multitask.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return CharacterInferenceAdapter(multitask).to(device)

    if family == "BN_HTR_V10_HIGH_ACCURACY":
        if not grapheme_size:
            raise ValueError("V10 checkpoint is missing grapheme vocabulary tokens")
        v10 = config.get("v10", {})
        multitask = V10GraphemeAwareCTC(
            base,
            grapheme_size,
            temporal_kernel=int(v10.get("temporal_kernel", 5)),
            refinement_dropout=float(v10.get("refinement_dropout", 0.15)),
        ).to(device)
        multitask.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return CharacterInferenceAdapter(multitask).to(device)

    model = base.to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model
