"""CSV-backed dataset with portable image-path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import Sampler

from src.data.transforms import HandwritingTransform
from src.data.vocabulary import GraphemeVocabulary, normalize_text
from src.v8_runtime import seed_worker


class BanglaHTRDataset(Dataset):
    REQUIRED_COLUMNS = {"image_path", "text"}

    def __init__(
        self,
        csv_path: str | Path,
        vocabulary: GraphemeVocabulary,
        transform: HandwritingTransform,
        data_root: str | Path | None = None,
        limit: int | None = None,
        excluded_image_paths: set[str] | None = None,
        normalization: str | None = None,
    ) -> None:
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.frame = pd.read_csv(self.csv_path, keep_default_na=False)
        missing = self.REQUIRED_COLUMNS - set(self.frame.columns)
        if missing:
            raise ValueError(f"{self.csv_path} is missing columns: {sorted(missing)}")
        if limit is not None:
            self.frame = self.frame.iloc[:limit].copy()
        if excluded_image_paths:
            self.frame = self.frame.loc[
                ~self.frame["image_path"].astype(str).isin(excluded_image_paths)
            ].reset_index(drop=True)
        self.vocabulary = vocabulary
        self.normalization = (
            vocabulary.normalization if normalization is None else normalization
        )
        self.transform = transform
        self.data_root = Path(data_root).expanduser().resolve() if data_root else None

    def __len__(self) -> int:
        return len(self.frame)

    def resolve_image_path(self, value: str) -> Path:
        candidate = Path(value).expanduser()
        candidates = [candidate]
        if not candidate.is_absolute():
            candidates = [
                *( [self.data_root / candidate] if self.data_root else [] ),
                self.csv_path.parent / candidate,
                self.csv_path.parents[2] / candidate if len(self.csv_path.parents) > 2 else candidate,
            ]
        for path in candidates:
            if path.is_file():
                return path.resolve()
        raise FileNotFoundError(f"Cannot resolve image {value!r} from {self.csv_path}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image_path = self.resolve_image_path(str(row["image_path"]))
        text = normalize_text(str(row["text"]), self.normalization)
        image, width = self.transform(image_path)
        target = self.vocabulary.encode(text)
        if not target:
            raise ValueError(f"Empty encoded label at row {index} in {self.csv_path}")
        return {
            "image": image,
            "width": width,
            "target": target,
            "target_length": len(target),
            "text": text,
            "image_path": str(image_path),
            "writer_id": str(row.get("writer_id", "")),
            "sample_id": str(row.get("sample_id", row.get("line_id", index))),
            "dataset_index": int(index),
        }


def create_dataloader(
    dataset: Dataset,
    collate_fn,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
    sampler: Sampler[int] | None = None,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    kwargs: dict[str, Any] = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
        **kwargs,
    )
