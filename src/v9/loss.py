"""Character-primary, optional grapheme and train-frequency-aware CTC loss."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _sample_weights(flat_targets, lengths, token_weights):
    chunks = flat_targets.split(lengths.tolist())
    return torch.stack([token_weights[chunk].mean() for chunk in chunks])


class V9MultiTaskCTCLoss(nn.Module):
    def __init__(
        self,
        char_blank: int,
        grapheme_blank: int,
        grapheme_weight: float = 0.2,
        error_aware: bool = False,
        char_token_weights: torch.Tensor | None = None,
        grapheme_token_weights: torch.Tensor | None = None,
        normalize_by_target_length: bool = False,
        char_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if char_weight <= 0:
            raise ValueError("char_weight must be greater than 0")
        if not 0 <= grapheme_weight <= 1:
            raise ValueError("grapheme_weight must be in [0, 1]")
        self.char_blank = char_blank
        self.grapheme_blank = grapheme_blank
        self.char_weight = float(char_weight)
        self.grapheme_weight = grapheme_weight
        self.error_aware = error_aware
        self.normalize_by_target_length = bool(normalize_by_target_length)
        self.register_buffer("char_token_weights", char_token_weights)
        self.register_buffer("grapheme_token_weights", grapheme_token_weights)

    @staticmethod
    def _ctc(logits, targets, input_lengths, target_lengths, blank):
        return F.ctc_loss(
            logits.float().log_softmax(-1).transpose(0, 1), targets,
            input_lengths.cpu(), target_lengths.cpu(), blank=blank,
            reduction="none", zero_infinity=False,
        )

    def forward(self, char_logits, grapheme_logits, input_lengths, batch):
        char_each = self._ctc(
            char_logits, batch["targets"], input_lengths, batch["target_lengths"], self.char_blank
        )
        grapheme_each = self._ctc(
            grapheme_logits, batch["grapheme_targets"], input_lengths,
            batch["grapheme_target_lengths"], self.grapheme_blank,
        )
        if self.normalize_by_target_length:
            char_each = char_each / batch["target_lengths"].to(char_each).clamp_min(1)
            grapheme_each = grapheme_each / batch["grapheme_target_lengths"].to(
                grapheme_each
            ).clamp_min(1)
        char_weights = torch.ones_like(char_each)
        graph_weights = torch.ones_like(grapheme_each)
        if self.error_aware:
            if self.char_token_weights is None or self.grapheme_token_weights is None:
                raise ValueError("error-aware loss requires train-derived token weights")
            char_weights = _sample_weights(
                batch["targets"], batch["target_lengths"], self.char_token_weights
            ).to(char_each)
            graph_weights = _sample_weights(
                batch["grapheme_targets"], batch["grapheme_target_lengths"],
                self.grapheme_token_weights,
            ).to(grapheme_each)
        char_loss = (char_each * char_weights).sum() / char_weights.sum()
        graph_loss = (grapheme_each * graph_weights).sum() / graph_weights.sum()
        weighted_char = self.char_weight * char_loss
        auxiliary = self.grapheme_weight * graph_loss
        total = weighted_char + auxiliary
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite V9 CTC loss")
        return {
            "total": total,
            "char": char_loss,
            "grapheme": graph_loss,
            "auxiliary": auxiliary,
            "weighted_char": weighted_char,
        }
