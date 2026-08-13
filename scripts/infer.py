#!/usr/bin/env python3
"""Single-image and folder inference with explicitly heuristic confidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode, heuristic_confidence
from src.models.factory import build_model
from src.training.checkpoint import vocabulary_from_checkpoint
from src.utils.device import select_device


def predict(path: Path, model, vocabulary, transform, device, decoder: str, beam_width: int):
    image, width = transform(path)
    images = image.unsqueeze(0).to(device)
    widths = torch.tensor([width], device=device)
    with torch.no_grad():
        logits, lengths = model(images, widths)
    if decoder == "beam":
        text = beam_search_decode(logits, vocabulary, lengths, beam_width)[0]
    else:
        text = greedy_decode(logits, vocabulary, lengths)[0]
    confidence = heuristic_confidence(logits, lengths)[0]
    return text, confidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--folder", type=Path)
    parser.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/custom_predictions.csv")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"].get("device", "auto"))
    model = build_model(config["model"], len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    transform = HandwritingTransform(
        ImageTransformConfig.from_dict(config["image"], {"enabled": False}), training=False
    )
    if args.image:
        paths = [args.image]
    else:
        suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        paths = sorted(path for path in args.folder.iterdir() if path.suffix.lower() in suffixes)
    records = []
    for path in paths:
        prediction, confidence = predict(
            path, model, vocabulary, transform, device, args.decoder, args.beam_width
        )
        records.append(
            {
                "image_path": str(path),
                "prediction": prediction,
                "mean_max_frame_probability_heuristic": confidence,
            }
        )
        print(f"{path.name}: {prediction}")
        print(f"Heuristic mean max-frame probability: {confidence:.4f}")
    if args.folder:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
