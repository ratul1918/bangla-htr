#!/usr/bin/env python3
"""Copy configured dataset images to fast local storage before Colab training."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config, resolve_path


def _copy_one(source_root: Path, destination_root: Path, relative: Path) -> int:
    source = source_root / relative
    if not source.is_file():
        raise FileNotFoundError(f"Configured image is missing: {source}")
    destination = destination_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == source.stat().st_size:
        return 0
    shutil.copy2(source, destination)
    return source.stat().st_size


def stage_dataset(
    config_path: str | Path,
    destination: str | Path,
    workers: int = 4,
) -> dict[str, object]:
    config = load_config(config_path)
    source_root = resolve_path(config["data"]["root"]).resolve()
    destination_root = Path(destination).expanduser().resolve()
    if source_root == destination_root:
        raise ValueError("Source and destination dataset roots must differ")
    destination_root.mkdir(parents=True, exist_ok=True)

    relative_paths: set[Path] = set()
    split_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(resolve_path(config["data"][f"{split}_csv"]), keep_default_na=False)
        values = frame["image_path"].astype(str).tolist()
        split_counts[split] = len(values)
        for value in values:
            relative = Path(value)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    "Local staging requires portable image_path values relative to data.root; "
                    f"found {value!r}"
                )
            relative_paths.add(relative)

    copied_bytes = 0
    paths = sorted(relative_paths, key=lambda item: item.as_posix())
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        copier = partial(_copy_one, source_root, destination_root)
        for byte_count in tqdm(
            executor.map(copier, paths), total=len(paths), desc="stage dataset"
        ):
            copied_bytes += byte_count

    report = {
        "source_root": str(source_root),
        "destination_root": str(destination_root),
        "unique_images": len(paths),
        "split_rows": split_counts,
        "copied_bytes": copied_bytes,
    }
    with (destination_root / "staging_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--destination", default="/content/bangla_htr_dataset")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = stage_dataset(args.config, args.destination, args.workers)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Use training override: --set data.root={report['destination_root']}")


if __name__ == "__main__":
    main()
