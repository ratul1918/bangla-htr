import zipfile
from pathlib import Path

import pytest

from scripts.extract_dataset import extract_dataset


def _empty_directory_entry(archive: zipfile.ZipFile, name: str) -> None:
    archive.writestr(name.rstrip("/") + "/", b"")


def test_nested_mendeley_archive_extracts_only_bn_htr_dataset(tmp_path: Path):
    inner = tmp_path / "BN-HTR_Dataset.zip"
    with zipfile.ZipFile(inner, "w") as archive:
        _empty_directory_entry(archive, "BN-HTR_Dataset/Segmentation_Images/Lines")
        _empty_directory_entry(archive, "BN-HTR_Dataset/Segmentation_Images/Words")
        _empty_directory_entry(archive, "BN-HTR_Dataset/Recognition_Ground_Truth_Texts")

    outer = tmp_path / "download.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(inner, "BN-HTRd download/BN-HTR_Dataset.zip")
        archive.writestr("BN-HTRd download/Sample_Small.zip", b"not selected")
        archive.writestr("BN-HTRd download/Automatic_Annotation.zip", b"not selected")

    root = extract_dataset(outer, tmp_path / "data")

    assert root.name == "BN-HTR_Dataset"
    assert (root / "Segmentation_Images/Lines").is_dir()
    assert (root / "Segmentation_Images/Words").is_dir()
    assert (root / "Recognition_Ground_Truth_Texts").is_dir()


def test_existing_dataset_is_never_overwritten(tmp_path: Path):
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("placeholder.txt", "x")
    target = tmp_path / "data" / "BN-HTR_Dataset"
    target.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        extract_dataset(archive, tmp_path / "data")
