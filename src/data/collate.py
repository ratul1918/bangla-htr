"""Variable-width image and variable-length target collation for CTC."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as functional


def required_ctc_timesteps(tokens: list[int]) -> int:
    return len(tokens) + sum(
        left == right for left, right in zip(tokens, tokens[1:], strict=False)
    )


class CTCCollator:
    def __init__(
        self,
        output_length_fn: Callable[[torch.Tensor], torch.Tensor],
        width_multiple: int = 8,
        normalized_pad_value: float = 1.0,
    ) -> None:
        self.output_length_fn = output_length_fn
        self.width_multiple = width_multiple
        self.pad_value = normalized_pad_value

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")
        inconsistent = [
            item.get("sample_id", index)
            for index, item in enumerate(batch)
            if int(item["image"].shape[-1]) != int(item["width"])
        ]
        if inconsistent:
            raise ValueError(
                "Sample width must equal its final preprocessed canvas width: "
                f"{inconsistent}"
            )
        max_width = max(item["width"] for item in batch)
        padded_width = math.ceil(max_width / self.width_multiple) * self.width_multiple
        images = [
            functional.pad(item["image"], (0, padded_width - item["width"]), value=self.pad_value)
            for item in batch
        ]
        # These widths include intentional min-width background. Only any later
        # batch-to-maximum padding is excluded by the Transformer mask and CTC.
        widths = torch.tensor([item["width"] for item in batch], dtype=torch.long)
        input_lengths = self.output_length_fn(widths)
        targets = torch.tensor(
            [token for item in batch for token in item["target"]], dtype=torch.long
        )
        target_lengths = torch.tensor(
            [item["target_length"] for item in batch], dtype=torch.long
        )
        required = torch.tensor(
            [required_ctc_timesteps(item["target"]) for item in batch], dtype=torch.long
        )
        invalid = torch.nonzero(input_lengths < required).flatten().tolist()
        if invalid:
            details = [
                {
                    "sample": batch[index]["sample_id"],
                    "input_frames": int(input_lengths[index]),
                    "required_frames": int(required[index]),
                }
                for index in invalid
            ]
            raise ValueError(f"CTC-infeasible samples; increase width or reduce horizontal stride: {details}")
        return {
            "images": torch.stack(images),
            "widths": widths,
            "input_lengths": input_lengths,
            "targets": targets,
            "target_lengths": target_lengths,
            "required_timesteps": required,
            "texts": [item["text"] for item in batch],
            "image_paths": [item["image_path"] for item in batch],
            "writer_ids": [item["writer_id"] for item in batch],
            "sample_ids": [item["sample_id"] for item in batch],
            "dataset_indices": [
                int(item.get("dataset_index", index)) for index, item in enumerate(batch)
            ],
        }
