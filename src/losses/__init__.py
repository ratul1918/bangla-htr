"""Loss functions with compatibility helpers for the original API."""

from __future__ import annotations

import torch

from .ctc_loss import CTCLossWithChecks


def get_ctc_loss_fn(blank_index: int = 0, blank_idx=None, blank=None, zero_infinity=True, **_):
    selected = blank_idx if blank_idx is not None else blank if blank is not None else blank_index
    return torch.nn.CTCLoss(blank=selected, zero_infinity=zero_infinity)


def compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn):
    log_probs = logits.log_softmax(-1).transpose(0, 1)
    if log_probs.device.type == "mps":
        return ctc_loss_fn(
            log_probs.cpu(), targets.cpu(), input_lengths.cpu(), target_lengths.cpu()
        ).to(logits.device)
    return ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)


__all__ = ["CTCLossWithChecks", "compute_ctc_loss", "get_ctc_loss_fn"]
