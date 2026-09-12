"""V10 model: the proposed ResNet -> Transformer -> CTC architecture, strengthened.

The visual encoder, Transformer, character head, and auxiliary grapheme head retain
their V9 parameter names.  V10 inserts a residual local-context refiner immediately
before the Transformer so fine stroke details and neighbouring visual evidence are
combined without changing the published high-level architecture.
"""

from __future__ import annotations

import torch
from torch import nn

from src.v10.continuation import assert_architecture_compatible, assert_vocabulary


class TemporalResidualRefiner(nn.Module):
    """Depthwise/local temporal refinement with a stable residual initialization."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.15) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("V10 temporal kernel must be an odd integer >= 3")
        self.norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pointwise = nn.Conv1d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        refined = self.norm(sequence).transpose(1, 2)
        refined = self.pointwise(self.activation(self.depthwise(refined)))
        refined = self.dropout(refined.transpose(1, 2))
        return sequence + torch.tanh(self.residual_scale) * refined


class V10GraphemeAwareCTC(nn.Module):
    """Primary codepoint CTC plus auxiliary grapheme CTC on shared representations."""

    def __init__(
        self,
        base_model: nn.Module,
        grapheme_vocab_size: int,
        temporal_kernel: int = 5,
        refinement_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        head = getattr(base_model, "sequence_head", None)
        required = ("projection", "positions", "encoder", "classifier")
        if head is None or any(not hasattr(head, name) for name in required):
            raise TypeError("V10 requires the proposed Transformer sequence head")
        self.visual_encoder = base_model.visual_encoder
        self.sequence_head = head
        self.horizontal_stride = base_model.horizontal_stride
        d_model = int(head.classifier.in_features)
        self.sequence_refiner = TemporalResidualRefiner(
            d_model, kernel_size=temporal_kernel, dropout=refinement_dropout
        )
        self.grapheme_head = nn.Linear(d_model, grapheme_vocab_size)

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        return self.visual_encoder.output_lengths(widths)

    def shared_representation(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.visual_encoder(images)
        sequence = feature_map.mean(dim=2).transpose(1, 2).contiguous()
        lengths = self.output_lengths(widths).clamp(max=sequence.size(1))
        sequence = self.sequence_head.positions(self.sequence_head.projection(sequence))
        sequence = self.sequence_refiner(sequence)
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        padding_mask = positions >= lengths.to(sequence.device).unsqueeze(1)
        shared = self.sequence_head.encoder(sequence, src_key_padding_mask=padding_mask)
        return shared, lengths

    def forward(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared, lengths = self.shared_representation(images, widths)
        return self.sequence_head.classifier(shared), self.grapheme_head(shared), lengths


def load_v9_weights_only(model: V10GraphemeAwareCTC, checkpoint_path, map_location="cpu") -> dict:
    """Warm-start V10 strictly from V9, allowing only the new refiner to be absent."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if checkpoint.get("model_family") != "BN_HTR_V9_GRAPHEME_AWARE":
        raise ValueError("V10 initialization requires a BN_HTR_V9_GRAPHEME_AWARE checkpoint")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("V9 checkpoint has no model_state_dict")
    incompat = model.load_state_dict(state, strict=False)
    missing = list(incompat.missing_keys)
    unexpected = list(incompat.unexpected_keys)
    illegal_missing = [key for key in missing if not key.startswith("sequence_refiner.")]
    if illegal_missing or unexpected:
        raise RuntimeError(
            f"Incompatible V9 checkpoint; illegal missing={illegal_missing}, "
            f"unexpected={unexpected}"
        )
    return {
        "checkpoint": str(checkpoint_path),
        "source_epoch": checkpoint.get("epoch"),
        "source_best_val_cer": checkpoint.get("best_val_cer"),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "weights_only": True,
    }


def load_v10_weights_only(
    model: V10GraphemeAwareCTC,
    checkpoint_path,
    char_vocab,
    graph_vocab,
    current_config: dict,
    map_location="cpu",
) -> dict:
    """Load a same-architecture V10 checkpoint without optimizer state.

    This is the explicit optimization-recovery path: recognition tensors,
    vocabulary semantics, and topology are checked, while optimizer,
    scheduler, scaler, epoch counter, and early-stopping state are ignored by
    the caller and freshly constructed for the new stage.
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if checkpoint.get("format_version") != 10 or checkpoint.get("model_family") != "BN_HTR_V10_HIGH_ACCURACY":
        raise ValueError("V10 initialization requires a BN_HTR_V10_HIGH_ACCURACY checkpoint")
    assert_vocabulary(checkpoint, char_vocab, graph_vocab)
    assert_architecture_compatible(checkpoint.get("config", {}), current_config)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("V10 checkpoint has no model_state_dict")
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    shape_mismatches = {
        key: (tuple(state[key].shape), tuple(current[key].shape))
        for key in current
        if key in state and state[key].shape != current[key].shape
    }
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Incompatible V10 initialization checkpoint: "
            f"missing={missing}, unexpected={unexpected}, shapes={shape_mismatches}"
        )
    model.load_state_dict(state, strict=True)
    return {
        "checkpoint": str(checkpoint_path),
        "source_epoch": checkpoint.get("epoch"),
        "source_best_val_cer": checkpoint.get("best_val_cer"),
        "source_best_metrics": checkpoint.get("best_metrics", {}),
        "missing_keys": [],
        "unexpected_keys": [],
        "weights_only": True,
        "optimizer_restored": False,
        "scheduler_restored": False,
        "scaler_restored": False,
    }
