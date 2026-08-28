"""Aspect-ratio-preserving preprocessing and conservative augmentation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.image_processing import PreprocessConfig, prepare_line_image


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
    shear_probability: float = 0.0
    shear_degrees: float = 0.0
    shadow_probability: float = 0.0
    compression_probability: float = 0.0
    jpeg_quality_min: int = 55
    jpeg_quality_max: int = 90
    stroke_probability: float = 0.0
    crop_jitter_fraction: float = 0.0
    neighboring_fragment_probability: float = 0.0
    preprocessing: PreprocessConfig = PreprocessConfig()

    @classmethod
    def from_dict(
        cls,
        image: dict[str, Any],
        augmentation: dict[str, Any] | None = None,
        preprocessing: dict[str, Any] | None = None,
    ):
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
            "shear_probability": augmentation.get("shear_probability", 0.0),
            "shear_degrees": augmentation.get("shear_degrees", 0.0),
            "shadow_probability": augmentation.get("shadow_probability", 0.0),
            "compression_probability": augmentation.get("compression_probability", 0.0),
            "jpeg_quality_min": augmentation.get("jpeg_quality_min", 55),
            "jpeg_quality_max": augmentation.get("jpeg_quality_max", 90),
            "stroke_probability": augmentation.get("stroke_probability", 0.0),
            "crop_jitter_fraction": augmentation.get("crop_jitter_fraction", 0.0),
            "neighboring_fragment_probability": augmentation.get(
                "neighboring_fragment_probability", 0.0
            ),
            "preprocessing": PreprocessConfig.from_dict(preprocessing),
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
        if cfg.shear_degrees and random.random() < cfg.shear_probability:
            shear = np.tan(np.deg2rad(random.uniform(-cfg.shear_degrees, cfg.shear_degrees)))
            image = image.transform(
                image.size,
                Image.Transform.AFFINE,
                (1.0, shear, -shear * image.height / 2, 0.0, 1.0, 0.0),
                resample=Image.Resampling.BILINEAR,
                fillcolor=255,
            )
        if random.random() < cfg.shadow_probability:
            array = np.asarray(image, dtype=np.float32)
            horizontal = random.random() < 0.5
            length = image.width if horizontal else image.height
            start, end = random.uniform(0.68, 0.92), random.uniform(0.92, 1.0)
            gradient = np.linspace(start, end, length, dtype=np.float32)
            if random.random() < 0.5:
                gradient = gradient[::-1]
            shading = gradient[None, :] if horizontal else gradient[:, None]
            image = Image.fromarray(np.clip(array * shading, 0, 255).astype(np.uint8))
        if random.random() < cfg.stroke_probability:
            image = image.filter(
                ImageFilter.MinFilter(3) if random.random() < 0.5 else ImageFilter.MaxFilter(3)
            )
        if cfg.crop_jitter_fraction and random.random() < cfg.probability:
            width, height = image.size
            maximum_x = max(0, int(round(width * cfg.crop_jitter_fraction)))
            maximum_y = max(0, int(round(height * cfg.crop_jitter_fraction)))
            left = random.randint(0, maximum_x) if maximum_x else 0
            right = random.randint(0, maximum_x) if maximum_x else 0
            top = random.randint(0, maximum_y) if maximum_y else 0
            bottom = random.randint(0, maximum_y) if maximum_y else 0
            if left + right < width and top + bottom < height:
                cropped = image.crop((left, top, width - right, height - bottom))
                canvas = Image.new("L", image.size, color=255)
                canvas.paste(cropped, ((width - cropped.width) // 2, (height - cropped.height) // 2))
                image = canvas
        if random.random() < cfg.neighboring_fragment_probability and image.height >= 12:
            width, height = image.size
            strip_height = max(2, height // 10)
            source_top = max(0, height // 2 - strip_height // 2)
            fragment = image.crop((0, source_top, width, source_top + strip_height))
            canvas = image.copy()
            edge = 0 if random.random() < 0.5 else height - strip_height
            offset = random.randint(-max(1, width // 8), max(1, width // 8))
            canvas.paste(fragment, (offset, edge))
            image = canvas
        if random.random() < cfg.compression_probability:
            minimum = min(cfg.jpeg_quality_min, cfg.jpeg_quality_max)
            maximum = max(cfg.jpeg_quality_min, cfg.jpeg_quality_max)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(minimum, maximum))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                image = compressed.convert("L")
        return image

    def __call__(self, image_input: str | Path | Image.Image) -> tuple[torch.Tensor, int]:
        if isinstance(image_input, Image.Image):
            image = image_input.copy()
        else:
            with Image.open(image_input) as opened:
                image = ImageOps.exif_transpose(opened).convert("L")
        image = image.convert("L")
        if self.config.preprocessing.enabled:
            image, _ = prepare_line_image(image, self.config.preprocessing)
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
