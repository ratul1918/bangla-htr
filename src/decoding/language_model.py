"""Small training-label token n-gram model for validation-selected CTC fusion."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.data.vocabulary import GraphemeVocabulary


class TokenNGramLanguageModel:
    """Add-k smoothed token n-gram model built only from training labels."""

    def __init__(
        self,
        sequences: Iterable[list[int]],
        vocabulary_size: int,
        order: int = 3,
        add_k: float = 0.1,
        space_token_id: int | None = None,
    ) -> None:
        if order < 1:
            raise ValueError("Language-model order must be positive")
        if add_k <= 0:
            raise ValueError("Language-model smoothing must be positive")
        self.order = int(order)
        self.add_k = float(add_k)
        self.vocabulary_size = int(vocabulary_size)
        self.space_token_id = space_token_id
        self.counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        for sequence in sequences:
            tokens = [int(token) for token in sequence]
            for index, token in enumerate(tokens):
                maximum = min(self.order - 1, index)
                for context_length in range(maximum + 1):
                    context = tuple(tokens[index - context_length : index])
                    self.counts[context][token] += 1

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        vocabulary: GraphemeVocabulary,
        order: int = 3,
        add_k: float = 0.1,
    ) -> TokenNGramLanguageModel:
        token_to_id = {token: index for index, token in enumerate(vocabulary.tokens)}
        return cls(
            (vocabulary.encode(str(text)) for text in texts),
            len(vocabulary),
            order,
            add_k,
            token_to_id.get(" "),
        )

    def log_probability(self, prefix: tuple[int, ...], token: int) -> float:
        maximum = min(self.order - 1, len(prefix))
        context: tuple[int, ...] = ()
        for length in range(maximum, -1, -1):
            candidate = tuple(prefix[-length:]) if length else ()
            if candidate in self.counts:
                context = candidate
                break
        counts = self.counts.get(context, Counter())
        numerator = counts.get(int(token), 0) + self.add_k
        denominator = sum(counts.values()) + self.add_k * self.vocabulary_size
        return math.log(numerator / denominator)

    def extension_score(
        self,
        prefix: tuple[int, ...],
        token: int,
        lm_weight: float,
        word_bonus: float,
    ) -> float:
        bonus = word_bonus if token == self.space_token_id else 0.0
        return lm_weight * self.log_probability(prefix, token) + bonus
