"""Unicode-safe codepoint CER, grapheme CER, WER, and Bangla diagnostics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from src.data.vocabulary import graphemes, normalize_text

BANGLA_VOWEL_SIGNS = tuple("ািীুূৃেৈোৌ")


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(min(previous[column] + 1, current[column - 1] + 1,
                               previous[column - 1] + (reference_item != hypothesis_item)))
        previous = current
    return previous[-1]


def _edit_trace(reference: Sequence, hypothesis: Sequence) -> tuple[
    dict[str, int], list[tuple[str, object | None, object | None]]
]:
    """Return deterministic Levenshtein counts and aligned edit events."""
    rows, columns = len(reference), len(hypothesis)
    matrix = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        matrix[row][0] = row
    for column in range(columns + 1):
        matrix[0][column] = column
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            matrix[row][column] = min(
                matrix[row - 1][column] + 1,
                matrix[row][column - 1] + 1,
                matrix[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1]),
            )
    result = {"substitutions": 0, "deletions": 0, "insertions": 0}
    events: list[tuple[str, object | None, object | None]] = []
    row, column = rows, columns
    while row or column:
        if row and column and reference[row - 1] == hypothesis[column - 1]:
            row, column = row - 1, column - 1
        elif row and column and matrix[row][column] == matrix[row - 1][column - 1] + 1:
            result["substitutions"] += 1
            events.append(("substitution", reference[row - 1], hypothesis[column - 1]))
            row, column = row - 1, column - 1
        elif row and matrix[row][column] == matrix[row - 1][column] + 1:
            result["deletions"] += 1
            events.append(("deletion", reference[row - 1], None))
            row -= 1
        else:
            result["insertions"] += 1
            events.append(("insertion", None, hypothesis[column - 1]))
            column -= 1
    events.reverse()
    return result, events


def edit_operations(reference: Sequence, hypothesis: Sequence) -> dict[str, int]:
    return _edit_trace(reference, hypothesis)[0]


def _confusion_records(counter: Counter[tuple[str, str]]) -> list[dict[str, Any]]:
    return [
        {"ground_truth": source, "prediction": destination, "count": count}
        for (source, destination), count in sorted(
            counter.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
        )
    ]


def vowel_sign_error_analysis(
    references: list[str], hypotheses: list[str], normalization: str | None = "NFC"
) -> dict[str, Any]:
    """Account for errors involving each requested Bangla vowel sign."""
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis counts differ")
    stats = {
        sign: {"reference_count": 0, "substitutions_from": 0,
               "substitutions_to": 0, "deletions": 0, "insertions": 0}
        for sign in BANGLA_VOWEL_SIGNS
    }
    for raw_reference, raw_hypothesis in zip(references, hypotheses, strict=True):
        reference = normalize_text(raw_reference, normalization)
        hypothesis = normalize_text(raw_hypothesis, normalization)
        for sign in BANGLA_VOWEL_SIGNS:
            stats[sign]["reference_count"] += reference.count(sign)
        _, events = _edit_trace(list(reference), list(hypothesis))
        for operation, source, destination in events:
            if operation == "deletion" and source in stats:
                stats[str(source)]["deletions"] += 1
            elif operation == "insertion" and destination in stats:
                stats[str(destination)]["insertions"] += 1
            elif operation == "substitution":
                if source in stats:
                    stats[str(source)]["substitutions_from"] += 1
                if destination in stats:
                    stats[str(destination)]["substitutions_to"] += 1
    total_errors = sum(
        item["substitutions_from"] + item["deletions"] + item["insertions"]
        for item in stats.values()
    )
    return {"signs": stats, "total_vowel_sign_errors": total_errors}


def corpus_metrics(
    references: list[str], hypotheses: list[str], normalization: str | None = "NFC"
) -> dict[str, object]:
    """Return standard codepoint CER plus extended-grapheme-cluster CER."""
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis counts differ")
    codepoint_total = grapheme_total = word_total = 0
    predicted_codepoints = predicted_graphemes = predicted_words = 0
    codepoint_ops = {"substitutions": 0, "deletions": 0, "insertions": 0}
    grapheme_ops = {"substitutions": 0, "deletions": 0, "insertions": 0}
    word_ops = {"substitutions": 0, "deletions": 0, "insertions": 0}
    codepoint_confusions: Counter[tuple[str, str]] = Counter()
    grapheme_confusions: Counter[tuple[str, str]] = Counter()
    exact = normalization_changes = 0
    normalized_references: list[str] = []
    normalized_hypotheses: list[str] = []
    for raw_reference, raw_hypothesis in zip(references, hypotheses, strict=True):
        reference = normalize_text(raw_reference, normalization)
        hypothesis = normalize_text(raw_hypothesis, normalization)
        normalized_references.append(reference)
        normalized_hypotheses.append(hypothesis)
        normalization_changes += int(reference != raw_reference) + int(hypothesis != raw_hypothesis)
        exact += reference == hypothesis

        reference_codepoints, hypothesis_codepoints = list(reference), list(hypothesis)
        operations, events = _edit_trace(reference_codepoints, hypothesis_codepoints)
        for name, count in operations.items():
            codepoint_ops[name] += count
        codepoint_confusions.update(
            (str(source), str(destination)) for operation, source, destination in events
            if operation == "substitution"
        )
        codepoint_total += len(reference_codepoints)
        predicted_codepoints += len(hypothesis_codepoints)

        reference_graphemes = graphemes(reference, normalization=None)
        hypothesis_graphemes = graphemes(hypothesis, normalization=None)
        operations, events = _edit_trace(reference_graphemes, hypothesis_graphemes)
        for name, count in operations.items():
            grapheme_ops[name] += count
        grapheme_confusions.update(
            (str(source), str(destination)) for operation, source, destination in events
            if operation == "substitution"
        )
        grapheme_total += len(reference_graphemes)
        predicted_graphemes += len(hypothesis_graphemes)

        reference_words, hypothesis_words = reference.split(), hypothesis.split()
        operations = edit_operations(reference_words, hypothesis_words)
        for name, count in operations.items():
            word_ops[name] += count
        word_total += len(reference_words)
        predicted_words += len(hypothesis_words)

    codepoint_errors, grapheme_errors, word_errors = (
        sum(codepoint_ops.values()), sum(grapheme_ops.values()), sum(word_ops.values())
    )
    samples = len(references)
    codepoint_records = _confusion_records(codepoint_confusions)
    grapheme_records = _confusion_records(grapheme_confusions)
    return {
        "samples": samples,
        "normalization": normalization,
        "cer": codepoint_errors / max(1, codepoint_total),
        "grapheme_cer": grapheme_errors / max(1, grapheme_total),
        "gcer": grapheme_errors / max(1, grapheme_total),
        "wer": word_errors / max(1, word_total),
        "exact_accuracy": exact / samples if samples else 0.0,
        "sequence_accuracy": exact / samples if samples else 0.0,
        "average_edit_distance": codepoint_errors / samples if samples else 0.0,
        "substitutions": codepoint_ops["substitutions"],
        "deletions": codepoint_ops["deletions"],
        "insertions": codepoint_ops["insertions"],
        "character_errors": codepoint_errors,
        "reference_codepoints": codepoint_total,
        "predicted_codepoints": predicted_codepoints,
        "reference_graphemes": grapheme_total,
        "predicted_graphemes": predicted_graphemes,
        "length_ratio": predicted_codepoints / max(1, codepoint_total),
        "prediction_reference_ratio": predicted_codepoints / max(1, codepoint_total),
        "grapheme_length_ratio": predicted_graphemes / max(1, grapheme_total),
        "character_substitutions": codepoint_ops["substitutions"],
        "character_deletions": codepoint_ops["deletions"],
        "character_insertions": codepoint_ops["insertions"],
        "grapheme_substitutions": grapheme_ops["substitutions"],
        "grapheme_deletions": grapheme_ops["deletions"],
        "grapheme_insertions": grapheme_ops["insertions"],
        "character_substitution_percentage": codepoint_ops["substitutions"] / max(1, codepoint_errors),
        "character_deletion_percentage": codepoint_ops["deletions"] / max(1, codepoint_errors),
        "character_insertion_percentage": codepoint_ops["insertions"] / max(1, codepoint_errors),
        "character_confusions": codepoint_records,
        "codepoint_confusions": codepoint_records,
        "grapheme_confusions": grapheme_records,
        "vowel_sign_errors": vowel_sign_error_analysis(
            normalized_references, normalized_hypotheses, normalization=None
        ),
        "unicode_normalization_changes": normalization_changes,
        "word_errors": word_errors,
        "reference_words": word_total,
        "predicted_words": predicted_words,
        "word_prediction_reference_ratio": predicted_words / max(1, word_total),
        "word_substitutions": word_ops["substitutions"],
        "word_deletions": word_ops["deletions"],
        "word_insertions": word_ops["insertions"],
    }
