#!/usr/bin/env python3
"""Verify V10 preprocessing, augmentation, Transformer encoder, and CTC decoding."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config
from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode
from src.models.factory import build_model
from src.training.checkpoint import vocabulary_from_checkpoint
from src.v10.inference import build_checkpoint_model


def validate_pipeline(checkpoint_path: Path, runtime_config_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    runtime = load_config(runtime_config_path)
    model_config = copy.deepcopy(checkpoint["config"]["model"])
    model_config["pretrained"] = False
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    model = build_checkpoint_model(checkpoint, len(vocabulary), torch.device("cpu"))
    inner = getattr(model, "model", model)
    transformer = getattr(getattr(inner, "sequence_head", None), "encoder", None)
    if not isinstance(transformer, nn.TransformerEncoder):
        raise TypeError("Checkpoint does not construct the required Transformer encoder")

    augmentation = runtime.get("augmentation", {})
    if not augmentation.get("enabled") or float(augmentation.get("probability", 0)) <= 0:
        raise ValueError("Training augmentation is disabled")
    image_config = ImageTransformConfig.from_dict(runtime["image"], augmentation)
    train_transform = HandwritingTransform(image_config, training=True)
    validation_transform = HandwritingTransform(image_config, training=False)
    if not train_transform.config.augmentation_enabled:
        raise ValueError("Training transform did not receive augmentation settings")

    array = np.full((32, 96), 255, dtype=np.uint8)
    array[6:25, 12:18] = 0
    array[18:23, 18:75] = 40
    image = Image.fromarray(array)
    first, first_width = validation_transform(image)
    second, second_width = validation_transform(image)
    if not torch.equal(first, second):
        raise RuntimeError("Augmentation leaked into validation preprocessing")
    if first.shape[0] != 1 or first.shape[1] != int(runtime["image"]["height"]):
        raise RuntimeError("Preprocessing shape contract failed")
    if first_width != second_width or first_width < int(runtime["image"].get("min_width", 1)):
        raise RuntimeError("Preprocessing width contract failed")
    if not torch.isfinite(first).all():
        raise RuntimeError("Preprocessing produced non-finite pixels")
    torch.manual_seed(42)
    import random
    random.seed(42)
    np.random.seed(42)
    augmented, _ = train_transform(image)
    if torch.equal(augmented, first):
        raise RuntimeError("Training augmentation was configured but produced no change")

    token = next(index for index in range(len(vocabulary)) if index != vocabulary.blank_id)
    logits = torch.full((1, 4, len(vocabulary)), -20.0)
    logits[0, 0:2, token] = 20.0
    logits[0, 2, vocabulary.blank_id] = 20.0
    logits[0, 3, token] = 20.0
    lengths = torch.tensor([4])
    greedy = greedy_decode(logits, vocabulary, lengths)
    beam = beam_search_decode(logits, vocabulary, lengths, beam_width=5)
    if greedy != beam or not greedy[0]:
        raise RuntimeError("Greedy and prefix-beam CTC decoder validation failed")

    base = build_model(model_config, len(vocabulary))
    if not isinstance(base.sequence_head.encoder, nn.TransformerEncoder):
        raise TypeError("Runtime model is not Transformer-encoder CTC")
    return {
        "passed": True,
        "preprocessing": "grayscale, aspect-ratio resize, width pad, normalization",
        "training_augmentation_enabled": True,
        "validation_augmentation_enabled": False,
        "sequence_encoder": "torch.nn.TransformerEncoder",
        "decoders_validated": ["CTC greedy", "CTC prefix beam width 5"],
        "transformer_decoder_present": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_pipeline(args.checkpoint, args.config)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
