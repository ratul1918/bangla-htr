"""Checkpoint-compatible line and page recognition runtime."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode, heuristic_confidence
from src.image_processing import (
    LineSegment,
    PreprocessConfig,
    QualityReport,
    prepare_line_image,
    segment_page_lines,
)
from src.models.factory import build_model
from src.training.checkpoint import vocabulary_from_checkpoint


@dataclass(frozen=True)
class LinePrediction:
    text: str
    frame_confidence: float
    quality: QualityReport
    processed_image: Image.Image

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "frame_confidence": self.frame_confidence,
            "frame_confidence_is_calibrated": False,
            "quality": self.quality.to_dict(),
        }


@dataclass(frozen=True)
class PagePrediction:
    text: str
    lines: tuple[LinePrediction, ...]
    segments: tuple[LineSegment, ...]
    preview: Image.Image


class HTRRecognizer:
    """Load one research checkpoint and recognize line or page images."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "auto",
        decoder: str = "greedy",
        beam_width: int = 10,
        preprocessing: PreprocessConfig | dict[str, Any] | None = None,
    ) -> None:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        required = {"config", "model_state_dict", "vocabulary"}
        missing = required - checkpoint.keys()
        if missing:
            raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")
        if device == "auto":
            selected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            selected = torch.device(device)
        if decoder not in {"greedy", "beam"}:
            raise ValueError(f"Unsupported decoder: {decoder}")
        self.checkpoint_path = path
        self.device = selected
        self.decoder = decoder
        self.beam_width = int(beam_width)
        self.config = checkpoint["config"]
        self.vocabulary = vocabulary_from_checkpoint(checkpoint)
        model_config = copy.deepcopy(self.config["model"])
        # Every visual weight is loaded from the checkpoint.  Avoid an
        # unnecessary network download of torchvision's initialization.
        model_config["pretrained"] = False
        self.model = build_model(model_config, len(self.vocabulary)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        configured_preprocessing = preprocessing
        if configured_preprocessing is None:
            configured_preprocessing = self.config.get("preprocessing", {"enabled": True})
        if not isinstance(configured_preprocessing, PreprocessConfig):
            configured_preprocessing = PreprocessConfig.from_dict(configured_preprocessing)
        self.preprocessing = configured_preprocessing
        image_config = ImageTransformConfig.from_dict(
            self.config["image"],
            {"enabled": False},
            {"enabled": False},
        )
        self.transform = HandwritingTransform(image_config, training=False)

    def predict_line(self, image_input: str | Path | Image.Image) -> LinePrediction:
        cleaned, quality = prepare_line_image(image_input, self.preprocessing)
        image, width = self.transform(cleaned)
        images = image.unsqueeze(0).to(self.device)
        widths = torch.tensor([width], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits, lengths = self.model(images, widths)
        if self.decoder == "beam":
            text = beam_search_decode(
                logits, self.vocabulary, lengths, beam_width=self.beam_width
            )[0]
        else:
            text = greedy_decode(logits, self.vocabulary, lengths)[0]
        confidence = heuristic_confidence(logits, lengths)[0]
        return LinePrediction(
            text=text,
            frame_confidence=confidence,
            quality=quality,
            processed_image=cleaned,
        )

    def predict_page(self, image_input: str | Path | Image.Image) -> PagePrediction:
        segments, preview = segment_page_lines(image_input, self.preprocessing)
        if not segments:
            raise ValueError("No handwritten lines were detected")
        lines = tuple(self.predict_line(segment.image) for segment in segments)
        return PagePrediction(
            text="\n".join(line.text for line in lines),
            lines=lines,
            segments=tuple(segments),
            preview=preview,
        )
