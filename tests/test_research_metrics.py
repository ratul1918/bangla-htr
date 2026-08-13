import pytest

from src.metrics.text_metrics import corpus_metrics, edit_operations


def test_metrics_are_corpus_aggregated_by_denominator():
    metrics = corpus_metrics(["ক", "বাংলা"], ["", "বাংলা"])
    assert metrics["character_errors"] == 1
    assert metrics["reference_graphemes"] == 3
    assert metrics["cer"] == pytest.approx(1 / 3)
    assert metrics["exact_accuracy"] == 0.5


def test_edit_operation_accounting():
    assert edit_operations(list("cat"), list("cars")) == {
        "substitutions": 1,
        "deletions": 0,
        "insertions": 1,
    }


def test_mismatched_corpus_lengths_are_rejected():
    with pytest.raises(ValueError):
        corpus_metrics(["ক"], [])
