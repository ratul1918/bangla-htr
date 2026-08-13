import pandas as pd

from src.evaluation.error_analysis import build_error_analysis
from src.evaluation.writer_analysis import analyze_writers
from src.metrics.length_analysis import analyze_lengths


def predictions_frame():
    return pd.DataFrame(
        [
            {"writer_id": "w1", "ground_truth": "ক", "prediction": "ক", "exact_match": True},
            {"writer_id": "w1", "ground_truth": "বাংলা", "prediction": "বাংল", "exact_match": False},
            {"writer_id": "w2", "ground_truth": "গণপ্রজাতন্ত্রী", "prediction": "গণজাতন্ত্রী", "exact_match": False},
        ]
    )


def test_length_and_writer_analysis_use_corpus_metrics():
    frame = predictions_frame()
    lengths = analyze_lengths(frame)
    assert lengths.length_group.tolist() == ["short", "medium", "long"]
    writers, summary = analyze_writers(frame)
    assert len(writers) == 2
    assert summary["available"]
    assert summary["best_writer"] in {"w1", "w2"}


def test_error_analysis_records_operations_and_confusions():
    errors, confusions = build_error_analysis(predictions_frame())
    assert len(errors) == 2
    assert set(["substitutions", "deletions", "insertions"]).issubset(errors.columns)
    assert not confusions.empty
