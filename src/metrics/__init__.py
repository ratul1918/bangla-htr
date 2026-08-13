"""Corpus-level HTR metrics with original-function compatibility aliases."""

from src.data.vocabulary import graphemes, normalize_text

from .text_metrics import corpus_metrics, edit_distance, edit_operations


def calculate_cer(reference, hypothesis):
    if isinstance(reference, str):
        if not graphemes(normalize_text(reference)):
            return 0.0 if not graphemes(normalize_text(hypothesis)) else 1.0
        reference, hypothesis = [reference], [hypothesis]
    return corpus_metrics(list(reference), list(hypothesis))["cer"]


def calculate_wer(reference, hypothesis):
    if isinstance(reference, str):
        if not normalize_text(reference).split():
            return 0.0 if not normalize_text(hypothesis).split() else 1.0
        reference, hypothesis = [reference], [hypothesis]
    return corpus_metrics(list(reference), list(hypothesis))["wer"]


def calculate_exact_match(reference, hypothesis):
    if isinstance(reference, str):
        return normalize_text(reference) == normalize_text(hypothesis)
    return corpus_metrics(list(reference), list(hypothesis))["exact_accuracy"] * 100.0


def get_edit_operations(reference, hypothesis):
    reference_tokens = graphemes(reference) if isinstance(reference, str) else reference
    hypothesis_tokens = graphemes(hypothesis) if isinstance(hypothesis, str) else hypothesis
    values = edit_operations(reference_tokens, hypothesis_tokens)
    total = sum(values.values())
    return values["substitutions"], values["deletions"], values["insertions"], total


levenshtein_distance = edit_distance
calculate_batch_cer = calculate_cer
calculate_batch_wer = calculate_wer
compute_cer = calculate_cer
compute_wer = calculate_wer

__all__ = [
    "calculate_batch_cer", "calculate_batch_wer", "calculate_cer", "calculate_exact_match",
    "calculate_wer", "compute_cer", "compute_wer", "corpus_metrics", "edit_distance",
    "edit_operations", "get_edit_operations", "levenshtein_distance", "normalize_text",
]
