"""Dual character/grapheme targets without changing the V8 dataset."""

from __future__ import annotations

from collections import Counter

import torch

from src.data.collate import required_ctc_timesteps


class DualTargetCollator:
    def __init__(self, base_collator, grapheme_vocabulary) -> None:
        self.base_collator = base_collator
        self.grapheme_vocabulary = grapheme_vocabulary

    def __call__(self, samples):
        batch = self.base_collator(samples)
        encoded = [self.grapheme_vocabulary.encode(item["text"]) for item in samples]
        batch["grapheme_targets"] = torch.tensor(
            [token for sequence in encoded for token in sequence], dtype=torch.long
        )
        batch["grapheme_target_lengths"] = torch.tensor(
            [len(sequence) for sequence in encoded], dtype=torch.long
        )
        batch["grapheme_required_timesteps"] = torch.tensor(
            [required_ctc_timesteps(sequence) for sequence in encoded], dtype=torch.long
        )
        invalid = batch["input_lengths"] < batch["grapheme_required_timesteps"]
        if invalid.any():
            ids = [batch["sample_ids"][i] for i in invalid.nonzero().flatten().tolist()]
            raise ValueError(f"Grapheme CTC-infeasible samples: {ids}")
        return batch


def token_difficulty(vocabulary, power: float = 0.5, maximum: float = 3.0) -> torch.Tensor:
    """Inverse-frequency weights derived exclusively from the training vocabulary."""
    frequencies = Counter(vocabulary.frequencies)
    positive = [value for value in frequencies.values() if value > 0]
    reference = sorted(positive)[len(positive) // 2] if positive else 1
    weights = torch.ones(len(vocabulary), dtype=torch.float32)
    for token, index in vocabulary.token_to_id.items():
        if index == vocabulary.blank_id:
            continue
        frequency = max(1, frequencies.get(token, 1))
        weights[index] = min(maximum, max(1.0, (reference / frequency) ** power))
    return weights
