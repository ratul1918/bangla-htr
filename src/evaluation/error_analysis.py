"""Detailed grapheme error records and aligned confusion counts."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from src.data.vocabulary import graphemes
from src.metrics.text_metrics import edit_operations


def _align(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str]]:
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
    aligned: list[tuple[str, str]] = []
    row, column = rows, columns
    while row or column:
        if row and column and matrix[row][column] == matrix[row - 1][column - 1] + (
            reference[row - 1] != hypothesis[column - 1]
        ):
            aligned.append((reference[row - 1], hypothesis[column - 1]))
            row, column = row - 1, column - 1
        elif row and matrix[row][column] == matrix[row - 1][column] + 1:
            aligned.append((reference[row - 1], "<DEL>"))
            row -= 1
        else:
            aligned.append(("<INS>", hypothesis[column - 1]))
            column -= 1
    return list(reversed(aligned))


def build_error_analysis(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    incorrect = predictions.loc[~predictions["exact_match"]].copy()
    operation_records = []
    confusions: Counter[tuple[str, str]] = Counter()
    for index, row in incorrect.iterrows():
        reference = graphemes(str(row["ground_truth"]))
        hypothesis = graphemes(str(row["prediction"]))
        operations = edit_operations(reference, hypothesis)
        for source, destination in _align(reference, hypothesis):
            if source != destination:
                confusions[(source, destination)] += 1
        operation_records.append({"index": index, **operations})
    if operation_records:
        operation_frame = pd.DataFrame(operation_records).set_index("index")
        incorrect = incorrect.join(operation_frame)
    else:
        for column in ("substitutions", "deletions", "insertions"):
            incorrect[column] = pd.Series(dtype=int)
    confusion_frame = pd.DataFrame(
        [
            {"source": source, "prediction": destination, "count": count}
            for (source, destination), count in confusions.most_common()
        ]
    )
    return incorrect.reset_index(drop=True), confusion_frame
