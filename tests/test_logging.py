import csv
from pathlib import Path

from src.utils.logging import write_csv


def test_write_csv_replaces_complete_history_without_duplicates(tmp_path: Path):
    destination = tmp_path / "metrics.csv"
    write_csv(destination, [{"epoch": 1, "cer": 0.9}])
    write_csv(
        destination,
        [
            {"epoch": 1, "cer": 0.9},
            {"epoch": 2, "cer": 0.7},
        ],
    )

    with destination.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert not destination.with_suffix(".csv.tmp").exists()
