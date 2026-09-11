"""Train-only confusion weighting and 75/25 hard-example sampling."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler

DEFAULT_CONFUSION_TOKENS = (
    "কা", "ক", "রা", "র", "তা", "ত", "পা", "প", "হা", "হ",
    "ল", "ন", "ব", "লে", "নে", "য়", "আ", "া", "ি", "ী", "ু",
    "ূ", "ৃ", "ে", "ৈ", "ো", "ৌ",
)


class TargetedTrainingSampler(Sampler[int]):
    """Sample training rows with optional confusion and hard-example emphasis."""

    split = "train"

    def __init__(
        self,
        labels: Sequence[str],
        *,
        confusion_enabled: bool = False,
        confusion_multiplier: float = 1.5,
        confusion_tokens: Sequence[str] = DEFAULT_CONFUSION_TOKENS,
        hard_enabled: bool = False,
        hard_fraction: float = 0.25,
        hard_pool_fraction: float = 0.20,
        seed: int = 42,
    ) -> None:
        if not labels:
            raise ValueError("Training sampler requires at least one label")
        if confusion_multiplier < 1.0:
            raise ValueError("confusion_multiplier must be at least 1.0")
        if not 0 <= hard_fraction < 1:
            raise ValueError("hard_fraction must be in [0, 1)")
        if not 0 < hard_pool_fraction <= 1:
            raise ValueError("hard_pool_fraction must be in (0, 1]")
        self.labels = [str(label) for label in labels]
        self.confusion_enabled = confusion_enabled
        self.confusion_multiplier = float(confusion_multiplier)
        self.confusion_tokens = tuple(str(token) for token in confusion_tokens)
        self.hard_enabled = hard_enabled
        self.hard_fraction = float(hard_fraction)
        self.hard_pool_fraction = float(hard_pool_fraction)
        self.seed = int(seed)
        self.epoch = 0
        self.hard_indices: list[int] = []
        self.weights = torch.tensor(
            [
                self.confusion_multiplier
                if confusion_enabled and any(token in label for token in self.confusion_tokens)
                else 1.0
                for label in self.labels
            ],
            dtype=torch.double,
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_hard_examples(self, scores: dict[int, float]) -> None:
        """Select the worst-scoring rows; callers must supply train-row scores."""
        if not self.hard_enabled or not scores:
            self.hard_indices = []
            return
        invalid = [index for index in scores if index < 0 or index >= len(self.labels)]
        if invalid:
            raise ValueError(f"Hard-example indices are outside the training dataset: {invalid[:5]}")
        count = max(1, math.ceil(len(scores) * self.hard_pool_fraction))
        self.hard_indices = [
            index for index, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:count]
        ]

    def _draw(self, indices: torch.Tensor, count: int, generator: torch.Generator) -> list[int]:
        if count <= 0:
            return []
        probabilities = self.weights[indices]
        choices = torch.multinomial(probabilities, count, replacement=True, generator=generator)
        return indices[choices].tolist()

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        all_indices = torch.arange(len(self.labels), dtype=torch.long)
        hard_count = (
            round(len(self.labels) * self.hard_fraction)
            if self.hard_enabled and self.hard_indices
            else 0
        )
        normal = self._draw(all_indices, len(self.labels) - hard_count, generator)
        hard = self._draw(torch.tensor(self.hard_indices, dtype=torch.long), hard_count, generator)
        combined = torch.tensor(normal + hard, dtype=torch.long)
        order = torch.randperm(len(combined), generator=generator)
        return iter(combined[order].tolist())

    def __len__(self) -> int:
        return len(self.labels)
