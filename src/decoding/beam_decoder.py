"""Dependency-free CTC prefix beam search for validation-selected beam widths."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from src.data.vocabulary import GraphemeVocabulary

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
    language_model=None,
    language_model_weight: float = 0.0,
    word_bonus: float = 0.0,
    space_id: int | None = None,
    token_prune: int | None = None,
) -> list[int]:
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    for frame in log_probs:
        next_beams: dict[tuple[int, ...], list[float]] = defaultdict(
            lambda: [NEG_INF, NEG_INF]
        )
        # Consider every class. Token-level top-k pruning is not equivalent to
        # prefix beam search because many alignments can accumulate probability
        # into a prefix whose individual frame scores are not locally top-k.
        if token_prune is not None and token_prune < frame.numel():
            token_ids = set(frame.topk(token_prune).indices.tolist())
            token_ids.add(blank_id)
        else:
            token_ids = range(frame.numel())
        for prefix, (prob_blank, prob_nonblank) in beams.items():
            for token in token_ids:
                probability = float(frame[token])
                if token == blank_id:
                    next_beams[prefix][0] = _log_add(
                        next_beams[prefix][0], prob_blank + probability, prob_nonblank + probability
                    )
                    continue
                end = prefix[-1] if prefix else None
                extended = prefix + (token,)
                language_delta = 0.0
                if language_model is not None and language_model_weight:
                    language_delta += language_model_weight * language_model.log_probability(
                        prefix, token
                    )
                if space_id is not None and token == space_id:
                    language_delta += word_bonus
                if token == end:
                    next_beams[prefix][1] = _log_add(
                        next_beams[prefix][1], prob_nonblank + probability
                    )
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + probability + language_delta,
                    )
                else:
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + probability + language_delta,
                        prob_nonblank + probability + language_delta,
                    )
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
    language_model=None,
    language_model_weight: float = 0.0,
    word_bonus: float = 0.0,
    token_prune: int | None = None,
    lm_weight: float | None = None,
) -> list[str]:
    if lm_weight is not None:
        if language_model_weight != 0.0 and language_model_weight != float(lm_weight):
            raise ValueError("Conflicting language-model weights")
        language_model_weight = float(lm_weight)
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    if language_model_weight < 0:
        raise ValueError("language_model_weight must not be negative")
    if token_prune is not None and token_prune < 1:
        raise ValueError("token_prune must be positive")
    log_probs = logits.log_softmax(dim=-1).detach().cpu()
    space_id = vocabulary.token_to_id.get(" ")
    return [
        vocabulary.decode(
            _decode_one(
                log_probs[index, : int(length)], vocabulary.blank_id, beam_width,
                language_model=language_model,
                language_model_weight=language_model_weight,
                word_bonus=word_bonus,
                space_id=space_id,
                token_prune=token_prune,
            )
        )
        for index, length in enumerate(input_lengths.cpu().tolist())
    ]
