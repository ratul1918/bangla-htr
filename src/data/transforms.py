"""Aspect-ratio-preserving preprocessing and conservative augmentation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass(frozen=True)
class ImageTransformConfig:
    height: int = 64
    max_width: int = 2048
    mean: float = 0.5
    std: float = 0.5
    pad_value: float = 1.0
    augmentation_enabled: bool = True
    probability: float = 0.5
    rotation_degrees: float = 2.5
    translate_fraction: float = 0.02
    scale_min: float = 0.95
    scale_max: float = 1.05
    brightness: float = 0.08
    contrast: float = 0.12
    blur_probability: float = 0.12
    noise_probability: float = 0.12
    noise_std: float = 0.015

    @classmethod
    def from_dict(cls, image: dict[str, Any], augmentation: dict[str, Any] | None = None):
        augmentation = augmentation or {}
        values = {
            "height": image.get("height", 64),
            "max_width": image.get("max_width", 2048),
            "mean": image.get("mean", 0.5),
            "std": image.get("std", 0.5),
            "pad_value": image.get("pad_value", 1.0),
            "augmentation_enabled": augmentation.get("enabled", True),
            "probability": augmentation.get("probability", 0.5),
            "rotation_degrees": augmentation.get("rotation_degrees", 2.5),
            "translate_fraction": augmentation.get("translate_fraction", 0.02),
            "scale_min": augmentation.get("scale_min", 0.95),
            "scale_max": augmentation.get("scale_max", 1.05),
            "brightness": augmentation.get("brightness", 0.08),
            "contrast": augmentation.get("contrast", 0.12),
            "blur_probability": augmentation.get("blur_probability", 0.12),
            "noise_probability": augmentation.get("noise_probability", 0.12),
            "noise_std": augmentation.get("noise_std", 0.015),
        }
        return cls(**values)


class HandwritingTransform:
    def __init__(self, config: ImageTransformConfig, training: bool) -> None:
        if config.std <= 0:
            raise ValueError("Normalization standard deviation must be positive")
        self.config = config
        self.training = training

    def _augment(self, image: Image.Image) -> Image.Image:
        cfg = self.config
        if random.random() < cfg.probability:
            image = image.rotate(
                random.uniform(-cfg.rotation_degrees, cfg.rotation_degrees),
                Image.Resampling.BILINEAR,
                fillcolor=255,
            )
        if random.random() < cfg.probability:
            scale = random.uniform(cfg.scale_min, cfg.scale_max)
            width, height = image.size
            scaled_width = max(1, round(width * scale))
            scaled_height = max(1, round(height * scale))
            scaled = image.resize(
                (scaled_width, scaled_height), Image.Resampling.BILINEAR
            )
            if scale >= 1.0:
                left = max(0, (scaled_width - width) // 2)
                top = max(0, (scaled_height - height) // 2)
                image = scaled.crop((left, top, left + width, top + height))
            else:
                canvas = Image.new(image.mode, (width, height), color=255)
                left = (width - scaled_width) // 2
                top = (height - scaled_height) // 2
                canvas.paste(scaled, (left, top))
                image = canvas
        if random.random() < cfg.probability:
            image = ImageEnhance.Brightness(image).enhance(
                1 + random.uniform(-cfg.brightness, cfg.brightness)
            )
            image = ImageEnhance.Contrast(image).enhance(
                1 + random.uniform(-cfg.contrast, cfg.contrast)
            )
        if random.random() < cfg.blur_probability:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.6)))
        return image

    def __call__(self, image_input: str | Path | Image.Image) -> tuple[torch.Tensor, int]:
        if isinstance(image_input, Image.Image):
            image = image_input.copy()
        else:
            with Image.open(image_input) as opened:
                image = ImageOps.exif_transpose(opened).convert("L")
        image = image.convert("L")
        if self.training and self.config.augmentation_enabled:
            image = self._augment(image)
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("Image has invalid dimensions")
        resized_width = max(1, round(width * self.config.height / height))
        if resized_width > self.config.max_width:
            resized_width = self.config.max_width
        image = image.resize((resized_width, self.config.height), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        if self.training and random.random() < self.config.noise_probability:
            noise = np.random.normal(0.0, self.config.noise_std, array.shape).astype(np.float32)
            array = np.clip(array + noise, 0.0, 1.0)
        tensor = torch.from_numpy(array.copy()).unsqueeze(0)
        tensor = (tensor - self.config.mean) / self.config.std
        return tensor, resized_width
