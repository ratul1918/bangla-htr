"""Serializable add-k character n-gram model trained only from training labels."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence


class CharacterNGramLM:
    def __init__(self, order: int = 5, smoothing: float = 0.1) -> None:
        if order < 1:
            raise ValueError("N-gram order must be positive")
        if smoothing <= 0:
            raise ValueError("N-gram smoothing must be positive")
        self.order = int(order)
        self.smoothing = float(smoothing)
        self.counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.tokens: set[int] = set()

    def fit(self, sequences: Iterable[Sequence[int]]) -> "CharacterNGramLM":
        for raw_sequence in sequences:
            sequence = [int(token) for token in raw_sequence]
            self.tokens.update(sequence)
            for index, token in enumerate(sequence):
                maximum = min(self.order - 1, index)
                for size in range(maximum + 1):
                    context = tuple(sequence[index - size : index]) if size else ()
                    self.counts[context][token] += 1
        if not self.tokens:
            raise ValueError("Cannot fit a language model on an empty corpus")
        return self

    def log_probability(self, prefix: Sequence[int], token: int) -> float:
        token = int(token)
        maximum = min(self.order - 1, len(prefix))
        context = ()
        for size in range(maximum, -1, -1):
            candidate = tuple(int(value) for value in prefix[-size:]) if size else ()
            if candidate in self.counts:
                context = candidate
                break
        counts = self.counts[context]
        vocabulary_size = max(1, len(self.tokens))
        denominator = sum(counts.values()) + self.smoothing * vocabulary_size
        return math.log((counts[token] + self.smoothing) / denominator)

    def to_dict(self) -> dict:
        rows = []
        for context, counts in sorted(self.counts.items()):
            rows.append({"context": list(context), "counts": dict(sorted(counts.items()))})
        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "tokens": sorted(self.tokens),
            "rows": rows,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CharacterNGramLM":
        model = cls(int(payload["order"]), float(payload["smoothing"]))
        model.tokens = {int(token) for token in payload["tokens"]}
        for row in payload["rows"]:
            model.counts[tuple(int(token) for token in row["context"])] = Counter(
                {int(token): int(count) for token, count in row["counts"].items()}
            )
        if not model.tokens or not model.counts:
            raise ValueError("Serialized language model is empty")
        return model
