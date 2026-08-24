from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.split_validator import validate_splits


def _write_split(root: Path, name: str, writer: str, value: int):
    image = root / f"{name}.png"
    Image.new("L", (20, 10), color=value).save(image)
    csv = root / f"{name}.csv"
    pd.DataFrame([{"image_path": image.name, "text": "কথা", "writer_id": writer}]).to_csv(
        csv, index=False
    )
    return csv


def test_writer_independent_splits_pass(tmp_path: Path):
    paths = {
        "train": _write_split(tmp_path, "train", "w1", 0),
        "val": _write_split(tmp_path, "val", "w2", 64),
        "test": _write_split(tmp_path, "test", "w3", 128),
    }
    report = validate_splits(paths, data_root=tmp_path, hash_images=True)
    assert report["passed"]


def test_writer_leakage_blocks_training(tmp_path: Path):
    paths = {
        "train": _write_split(tmp_path, "train", "shared", 0),
        "val": _write_split(tmp_path, "val", "shared", 64),
        "test": _write_split(tmp_path, "test", "w3", 128),
    }
    report = validate_splits(paths, data_root=tmp_path, hash_images=False)
    assert not report["passed"]
    assert any("Writer leakage" in issue for issue in report["serious"])


def test_filename_like_word_ids_block_training(tmp_path: Path):
    paths = {
        "train": _write_split(tmp_path, "train", "w1", 0),
        "val": _write_split(tmp_path, "val", "w2", 64),
        "test": _write_split(tmp_path, "test", "w3", 128),
    }
    frame = pd.read_csv(paths["train"])
    frame.loc[0, "text"] = "বাংলা 1_2_3_4 লেখা"
    frame.to_csv(paths["train"], index=False)

    report = validate_splits(paths, data_root=tmp_path, hash_images=False)

    assert not report["passed"]
    assert report["splits"]["train"]["word_id_placeholders"] == 1
    assert any("filename-like word IDs" in issue for issue in report["serious"])
