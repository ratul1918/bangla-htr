"""
CTC Loss Functions and Utilities for Bangla-HTR.
Includes Apple Silicon MPS CPU fallback handling for CTCLoss.
"""

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CTC_BLANK_INDEX

def get_ctc_loss_fn(
    blank_index: int = CTC_BLANK_INDEX,
    blank_idx: Optional[int] = None,
    blank: Optional[int] = None,
    zero_infinity: bool = True,
    **kwargs
) -> nn.CTCLoss:
    """Returns PyTorch CTCLoss instance configured with zero_infinity=True."""
    if blank_idx is not None:
        blank_index = blank_idx
    elif blank is not None:
        blank_index = blank
    return nn.CTCLoss(blank=blank_index, zero_infinity=zero_infinity)

def compute_ctc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss
) -> Optional[torch.Tensor]:
    """
    Computes CTC loss for a batch:
    1. Converts logits shape from (B, T, C) to (T, B, C).
    2. Applies log_softmax over vocabulary dimension C.
    3. Computes CTCLoss (falling back to CPU if on MPS device).
    4. Detects NaN/Inf loss values safely.
    """
    logits_ctc = logits.permute(1, 0, 2)
    log_probs = nn.functional.log_softmax(logits_ctc, dim=2)

    # PyTorch CTCLoss fallback for MPS device
    if log_probs.device.type == "mps":
        loss = ctc_loss_fn(
            log_probs.cpu(),
            targets.cpu(),
            input_lengths.cpu(),
            target_lengths.cpu()
        ).to(logits.device)
    else:
        loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

    # NaN / Inf Detection
    if torch.isnan(loss) or torch.isinf(loss):
        print("WARNING: NaN/Inf detected in CTC loss calculation! Skipping step.")
        return None

    return loss
