"""Greedy CTC decoding."""

from __future__ import annotations

import torch

from src.data.vocabulary import GraphemeVocabulary


def greedy_decode(
    logits: torch.Tensor,
    vocabulary: GraphemeVocabulary,
    input_lengths: torch.Tensor | None = None,
) -> list[str]:
    best = logits.argmax(dim=-1).detach().cpu()
    lengths = (
        input_lengths.detach().cpu().tolist()
        if input_lengths is not None
        else [best.size(1)] * best.size(0)
    )
    return [
        vocabulary.decode_ctc(best[index, : int(length)].tolist())
        for index, length in enumerate(lengths)
    ]


def heuristic_confidence(logits: torch.Tensor, input_lengths: torch.Tensor) -> list[float]:
    """Mean maximum frame probability; this is not calibrated sequence confidence."""
    maxima = logits.softmax(dim=-1).max(dim=-1).values.detach().cpu()
    return [
        float(maxima[index, : int(length)].mean())
        for index, length in enumerate(input_lengths.cpu().tolist())
    ]
