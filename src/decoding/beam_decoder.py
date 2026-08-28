"""Dependency-free CTC prefix beam search for validation-selected beam widths."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from src.data.vocabulary import GraphemeVocabulary
from src.decoding.language_model import TokenNGramLanguageModel

NEG_INF = float("-inf")


def _log_add(*values: float) -> float:
    finite = [value for value in values if value != NEG_INF]
    if not finite:
        return NEG_INF
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def _decode_one(
    log_probs: torch.Tensor,
    blank_id: int,
    beam_width: int,
    language_model: TokenNGramLanguageModel | None = None,
    lm_weight: float = 0.0,
    word_bonus: float = 0.0,
) -> list[int]:
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    for frame in log_probs:
        next_beams: dict[tuple[int, ...], list[float]] = defaultdict(
            lambda: [NEG_INF, NEG_INF]
        )
        top_ids = torch.topk(frame, min(frame.numel(), beam_width * 2)).indices.tolist()
        for prefix, (prob_blank, prob_nonblank) in beams.items():
            for token in top_ids:
                probability = float(frame[token])
                if token == blank_id:
                    next_beams[prefix][0] = _log_add(
                        next_beams[prefix][0], prob_blank + probability, prob_nonblank + probability
                    )
                    continue
                end = prefix[-1] if prefix else None
                extended = prefix + (token,)
                fusion = (
                    language_model.extension_score(prefix, token, lm_weight, word_bonus)
                    if language_model is not None
                    else 0.0
                )
                if token == end:
                    next_beams[prefix][1] = _log_add(
                        next_beams[prefix][1], prob_nonblank + probability
                    )
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1], prob_blank + probability + fusion
                    )
                else:
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + probability,
                        prob_nonblank + probability,
                    )
                    next_beams[extended][1] += fusion
        ranked = sorted(
            next_beams.items(),
            key=lambda item: _log_add(item[1][0], item[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {prefix: (values[0], values[1]) for prefix, values in ranked}
    return list(
        max(beams, key=lambda prefix: _log_add(beams[prefix][0], beams[prefix][1]))
    )


def beam_search_decode(
    logits: torch.Tensor,
    vocabulary: GraphemeVocabulary,
    input_lengths: torch.Tensor,
    beam_width: int = 10,
    language_model: TokenNGramLanguageModel | None = None,
    lm_weight: float = 0.0,
    word_bonus: float = 0.0,
) -> list[str]:
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    log_probs = logits.log_softmax(dim=-1).detach().cpu()
    return [
        vocabulary.decode(
            _decode_one(
                log_probs[index, : int(length)],
                vocabulary.blank_id,
                beam_width,
                language_model,
                lm_weight,
                word_bonus,
            )
        )
        for index, length in enumerate(input_lengths.cpu().tolist())
    ]
