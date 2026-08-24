"""Grapheme CER, WER, exact accuracy, and edit-operation accounting."""

from __future__ import annotations

from collections.abc import Sequence

from src.data.vocabulary import graphemes, normalize_text


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def edit_operations(reference: Sequence, hypothesis: Sequence) -> dict[str, int]:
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
                matrix[row - 1][column - 1]
                + (reference[row - 1] != hypothesis[column - 1]),
            )
    result = {"substitutions": 0, "deletions": 0, "insertions": 0}
    row, column = rows, columns
    while row or column:
        if row and column and reference[row - 1] == hypothesis[column - 1]:
            row, column = row - 1, column - 1
        elif row and column and matrix[row][column] == matrix[row - 1][column - 1] + 1:
            result["substitutions"] += 1
            row, column = row - 1, column - 1
        elif row and matrix[row][column] == matrix[row - 1][column] + 1:
            result["deletions"] += 1
            row -= 1
        else:
            result["insertions"] += 1
            column -= 1
    return result


def corpus_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float | int]:
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis counts differ")
    character_errors = character_total = word_errors = word_total = exact = 0
    total_edit_distance = 0
    character_operations = {"substitutions": 0, "deletions": 0, "insertions": 0}
    word_operations = {"substitutions": 0, "deletions": 0, "insertions": 0}
    predicted_graphemes = predicted_words = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        reference = normalize_text(reference)
        hypothesis = normalize_text(hypothesis)
        reference_graphemes = graphemes(reference)
        hypothesis_graphemes = graphemes(hypothesis)
        operations = edit_operations(reference_graphemes, hypothesis_graphemes)
        distance = sum(operations.values())
        for name, count in operations.items():
            character_operations[name] += count
        character_errors += distance
        total_edit_distance += distance
        character_total += len(reference_graphemes)
        predicted_graphemes += len(hypothesis_graphemes)
        reference_words, hypothesis_words = reference.split(), hypothesis.split()
        operations = edit_operations(reference_words, hypothesis_words)
        word_errors += sum(operations.values())
        for name, count in operations.items():
            word_operations[name] += count
        word_total += len(reference_words)
        predicted_words += len(hypothesis_words)
        exact += reference == hypothesis
    sample_count = len(references)
    return {
        "samples": sample_count,
        "cer": character_errors / max(1, character_total),
        "wer": word_errors / max(1, word_total),
        "exact_accuracy": exact / sample_count if sample_count else 0.0,
        "sequence_accuracy": exact / sample_count if sample_count else 0.0,
        "average_edit_distance": total_edit_distance / sample_count if sample_count else 0.0,
        "character_errors": character_errors,
        "reference_graphemes": character_total,
        "predicted_graphemes": predicted_graphemes,
        "prediction_reference_ratio": predicted_graphemes / max(1, character_total),
        "character_substitutions": character_operations["substitutions"],
        "character_deletions": character_operations["deletions"],
        "character_insertions": character_operations["insertions"],
        "word_errors": word_errors,
        "reference_words": word_total,
        "predicted_words": predicted_words,
        "word_prediction_reference_ratio": predicted_words / max(1, word_total),
        "word_substitutions": word_operations["substitutions"],
        "word_deletions": word_operations["deletions"],
        "word_insertions": word_operations["insertions"],
    }
