"""CTC loss with explicit tensor and alignment assertions."""

from __future__ import annotations

import torch
from torch import nn


class CTCLossWithChecks(nn.Module):
    def __init__(self, blank_id: int = 0, zero_infinity: bool = True) -> None:
        super().__init__()
        self.blank_id = blank_id
        self.loss = nn.CTCLoss(blank=blank_id, zero_infinity=zero_infinity)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        required_timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 3:
            raise ValueError(f"Expected logits [B,T,C], received {tuple(logits.shape)}")
        batch, time, classes = logits.shape
        if input_lengths.numel() != batch or target_lengths.numel() != batch:
            raise ValueError("Length vectors must contain one value per sample")
        if int(input_lengths.max()) > time:
            raise ValueError("An input length exceeds the logits time dimension")
        minimum = required_timesteps if required_timesteps is not None else target_lengths
        invalid = torch.nonzero(input_lengths.cpu() < minimum.cpu()).flatten().tolist()
        if invalid:
            raise ValueError(f"CTC alignment is impossible for batch indices {invalid}")
        if targets.numel() != int(target_lengths.sum()):
            raise ValueError("Concatenated target size does not match target_lengths")
        if targets.numel() and (int(targets.min()) <= self.blank_id or int(targets.max()) >= classes):
            raise ValueError("Targets include blank or an out-of-range class")
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        loss_device = log_probs.device
        if loss_device.type == "mps":
            value = self.loss(
                log_probs.cpu(), targets.cpu(), input_lengths.cpu(), target_lengths.cpu()
            ).to(loss_device)
        else:
            value = self.loss(log_probs, targets, input_lengths, target_lengths)
        if not torch.isfinite(value):
            raise FloatingPointError("CTC loss is NaN or infinite")
        return value
