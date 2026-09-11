from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from src.configuration import load_config, validate_config
from src.data.collate import CTCCollator
from src.data.split_validator import validate_ctc_feasibility
from src.data.transforms import (
    HandwritingTransform,
    ImageTransformConfig,
    calculate_image_geometry,
)
from src.data.vocabulary import GraphemeVocabulary
from src.models.resnet_encoder import ResNet18Encoder


def v8_image_config() -> ImageTransformConfig:
    return ImageTransformConfig(
        height=80,
        min_width=640,
        max_width=2048,
        mean=0.5,
        std=0.5,
        pad_value=1.0,
        augmentation_enabled=False,
    )


def test_narrow_image_is_right_padded_to_640_with_background_value():
    image = Image.new("L", (208, 80), color=0)
    tensor, final_width = HandwritingTransform(v8_image_config(), training=False)(image)
    assert final_width == 640
    assert tensor.shape == (1, 80, 640)
    assert torch.all(tensor[:, :, :208] == -1.0)
    assert torch.all(tensor[:, :, 208:] == 1.0)


def test_wide_image_keeps_aspect_width_and_is_not_stretched():
    geometry = calculate_image_geometry(800, 80, 80, 640, 2048)
    assert geometry.content_width == 800
    assert geometry.content_height == 80
    assert geometry.final_width == 800
    tensor, final_width = HandwritingTransform(v8_image_config(), training=False)(
        Image.new("L", (800, 80), color=255)
    )
    assert final_width == 800
    assert tensor.shape[-2:] == (80, 800)


def test_final_width_drives_model_collator_and_ctc_input_length():
    transform = HandwritingTransform(v8_image_config(), training=False)
    image, final_width = transform(Image.new("L", (208, 80), color=255))
    assert final_width == 640
    expected = ResNet18Encoder.output_lengths(torch.tensor([final_width]))
    assert expected.tolist() == [80]
    collator = CTCCollator(ResNet18Encoder.output_lengths, width_multiple=8)
    batch = collator(
        [
            {
                "image": image,
                "width": final_width,
                "target": list(range(1, 80)),
                "target_length": 79,
                "text": "x" * 79,
                "image_path": "narrow.png",
                "writer_id": "train_writer",
                "sample_id": "narrow",
            }
        ]
    )
    assert batch["widths"].tolist() == [640]
    assert batch["input_lengths"].tolist() == [80]


def test_reported_train_validation_maximum_79_is_feasible_after_padding(tmp_path: Path):
    # Regression fixture for the user's current preflight: a 79-frame maximum
    # and a narrow 49-frame label that previously received only 26 input frames.
    train_text = "".join(chr(0x1000 + index) for index in range(79))
    val_text = "".join(chr(0x1100 + index) for index in range(49))
    Image.new("L", (208, 80), color=255).save(tmp_path / "train.png")
    Image.new("L", (208, 80), color=255).save(tmp_path / "val.png")
    pd.DataFrame([{"image_path": "train.png", "text": train_text}]).to_csv(
        tmp_path / "train.csv", index=False
    )
    pd.DataFrame([{"image_path": "val.png", "text": val_text}]).to_csv(
        tmp_path / "val.csv", index=False
    )
    vocabulary = GraphemeVocabulary.build(
        [train_text, val_text], add_unk=False, strategy="codepoint"
    )
    report = validate_ctc_feasibility(
        {"train": tmp_path / "train.csv", "val": tmp_path / "val.csv"},
        tmp_path,
        vocabulary,
        image_height=80,
        max_width=2048,
        output_length_fn=ResNet18Encoder.output_lengths,
        min_width=640,
    )
    assert report["configuration"]["min_width_output_frames"] == 80
    assert report["maximum_required_frames"] == 79
    assert report["minimum_input_frames"] == 80
    assert report["infeasible"] == []
    assert report["passed"] is True


@pytest.mark.parametrize(
    ("min_width", "max_width", "message"),
    [(0, 2048, "greater than 0"), (640, 639, "greater than or equal"), (641, 2048, "stride 8")],
)
def test_min_width_config_validation(min_width: int, max_width: int, message: str):
    config = copy.deepcopy(load_config("configs/v8_grapheme_error_reduction.yaml"))
    config["image"]["min_width"] = min_width
    config["image"]["max_width"] = max_width
    with pytest.raises(ValueError, match=message):
        validate_config(config)
