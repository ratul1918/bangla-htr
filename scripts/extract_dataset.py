#!/usr/bin/env python3
"""Extract the nested BN-HTRd download into the canonical local data layout."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PATHS = (
    Path("Segmentation_Images/Lines"),
    Path("Segmentation_Images/Words"),
    Path("Recognition_Ground_Truth_Texts"),
)


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            member_path = (destination / member.filename).resolve()
            if destination not in member_path.parents and member_path != destination:
                raise ValueError(f"Unsafe ZIP member path: {member.filename}")
        handle.extractall(destination)


def _dataset_roots(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in (directory, *directory.rglob("*"))
        if path.is_dir() and all((path / required).is_dir() for required in REQUIRED_PATHS)
    )


def extract_dataset(archive: str | Path, destination: str | Path) -> Path:
    source = Path(archive).expanduser().resolve()
    destination_root = Path(destination).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Dataset archive does not exist: {source}")
    if not zipfile.is_zipfile(source):
        raise ValueError(f"Dataset archive is not a valid ZIP: {source}")

    target = destination_root / "BN-HTR_Dataset"
    if target.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing dataset directory: {target}"
        )

    destination_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bn_htr_extract_") as temporary:
        temporary_root = Path(temporary)
        outer = temporary_root / "outer"
        outer.mkdir()
        _safe_extract(source, outer)

        roots = _dataset_roots(outer)
        if not roots:
            inner_archives = [
                path
                for path in outer.rglob("*")
                if path.is_file()
                and path.suffix.lower() == ".zip"
                and path.stem.lower().replace("-", "_") == "bn_htr_dataset"
            ]
            if len(inner_archives) != 1:
                raise RuntimeError(
                    "Expected exactly one BN-HTR_Dataset.zip inside the download; "
                    f"found: {[str(path) for path in inner_archives]}"
                )
            inner = temporary_root / "inner"
            inner.mkdir()
            _safe_extract(inner_archives[0], inner)
            roots = _dataset_roots(inner)

        if len(roots) != 1:
            raise RuntimeError(
                "Expected exactly one extracted BN-HTR_Dataset root; "
                f"found: {[str(path) for path in roots]}"
            )
        shutil.copytree(roots[0], target)

    print(f"Dataset ready: {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument(
        "--destination", type=Path, default=PROJECT_ROOT / "data" / "raw"
    )
    args = parser.parse_args()
    extract_dataset(args.archive, args.destination)


if __name__ == "__main__":
    main()
