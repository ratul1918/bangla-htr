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
    min_width: int = 1
    mean: float = 0.5
    std: float = 0.5
    pad_value: float = 1.0
    augmentation_enabled: bool = True
    probability: float = 0.5
    rotation_degrees: float = 2.5
    shear_degrees: float = 3.0
    translate_fraction: float = 0.02
    scale_min: float = 0.95
    scale_max: float = 1.05
    perspective_probability: float = 0.08
    perspective_magnitude: float = 0.015
    brightness_contrast_probability: float = 0.5
    brightness: float = 0.08
    contrast: float = 0.12
    blur_probability: float = 0.12
    noise_probability: float = 0.12
    noise_std: float = 0.015
    stroke_variation_probability: float = 0.08
    width_mask_probability: float = 0.0
    width_mask_max_fraction: float = 0.0

    # These presets only affect training-time perturbations. Validation and
    # test transforms always pass ``training=False`` and therefore never use
    # stochastic augmentation, regardless of the selected strength.
    AUGMENTATION_PRESETS = {
        "light": {
            "probability": 0.35,
            "rotation_degrees": 1.5,
            "shear_degrees": 1.0,
            "translate_fraction": 0.015,
            "scale_min": 0.98,
            "scale_max": 1.02,
            "perspective_probability": 0.02,
            "perspective_magnitude": 0.005,
            "brightness_contrast_probability": 0.30,
            "brightness": 0.04,
            "contrast": 0.08,
            "blur_probability": 0.03,
            "noise_probability": 0.05,
            "noise_std": 0.006,
            "stroke_variation_probability": 0.02,
        },
        "normal": {
            "probability": 0.50,
            "rotation_degrees": 2.5,
            "shear_degrees": 3.0,
            "translate_fraction": 0.02,
            "scale_min": 0.95,
            "scale_max": 1.05,
            "perspective_probability": 0.08,
            "perspective_magnitude": 0.015,
            "brightness_contrast_probability": 0.50,
            "brightness": 0.08,
            "contrast": 0.12,
            "blur_probability": 0.12,
            "noise_probability": 0.12,
            "noise_std": 0.015,
            "stroke_variation_probability": 0.08,
        },
        "strong": {
            "probability": 0.65,
            "rotation_degrees": 3.5,
            "shear_degrees": 4.0,
            "translate_fraction": 0.03,
            "scale_min": 0.93,
            "scale_max": 1.07,
            "perspective_probability": 0.12,
            "perspective_magnitude": 0.025,
            "brightness_contrast_probability": 0.65,
            "brightness": 0.12,
            "contrast": 0.18,
            "blur_probability": 0.16,
            "noise_probability": 0.18,
            "noise_std": 0.020,
            "stroke_variation_probability": 0.12,
        },
    }

    @classmethod
    def from_dict(cls, image: dict[str, Any], augmentation: dict[str, Any] | None = None):
        augmentation = dict(augmentation or {})
        strength = augmentation.get("strength")
        if strength is not None:
            strength = str(strength).lower()
            if strength not in cls.AUGMENTATION_PRESETS:
                raise ValueError(
                    "augmentation.strength must be one of light, normal, or strong"
                )
            preset = dict(cls.AUGMENTATION_PRESETS[strength])
            # Explicit values remain authoritative over a named preset.
            preset.update(augmentation)
            augmentation = preset
        values = {
            "height": image.get("height", 64),
            "max_width": image.get("max_width", 2048),
            "min_width": image.get("min_width", 1),
            "mean": image.get("mean", 0.5),
            "std": image.get("std", 0.5),
            "pad_value": image.get("pad_value", 1.0),
            "augmentation_enabled": augmentation.get("enabled", True),
            "probability": augmentation.get("probability", 0.5),
            "rotation_degrees": augmentation.get("rotation_degrees", 2.5),
            "shear_degrees": augmentation.get("shear_degrees", 3.0),
            "translate_fraction": augmentation.get("translate_fraction", 0.02),
            "scale_min": augmentation.get("scale_min", 0.95),
            "scale_max": augmentation.get("scale_max", 1.05),
            "perspective_probability": augmentation.get(
                "perspective_probability", 0.08
            ),
            "perspective_magnitude": augmentation.get(
                "perspective_magnitude", 0.015
            ),
            "brightness_contrast_probability": augmentation.get(
                "brightness_contrast_probability",
                augmentation.get("probability", 0.5),
            ),
            "brightness": augmentation.get("brightness", 0.08),
            "contrast": augmentation.get("contrast", 0.12),
            "blur_probability": augmentation.get("blur_probability", 0.12),
            "noise_probability": augmentation.get("noise_probability", 0.12),
            "noise_std": augmentation.get("noise_std", 0.015),
            "stroke_variation_probability": augmentation.get(
                "stroke_variation_probability", 0.08
            ),
            "width_mask_probability": augmentation.get(
                "width_mask_probability", 0.0
            ),
            "width_mask_max_fraction": augmentation.get(
                "width_mask_max_fraction", 0.0
            ),
        }
        return cls(**values)


@dataclass(frozen=True)
class ImageGeometry:
    """Dimensions produced by the aspect-ratio resize and width padding."""

    content_width: int
    content_height: int
    final_width: int


def calculate_image_geometry(
    width: int,
    height: int,
    target_height: int,
    min_width: int,
    max_width: int,
) -> ImageGeometry:
    """Calculate preprocessing dimensions without loading or resizing an image."""
    if width <= 0 or height <= 0 or target_height <= 0:
        raise ValueError("Image width, height, and target height must be positive")
    if min_width <= 0 or max_width < min_width:
        raise ValueError("Width bounds must be positive and ordered")
    content_width = min(max_width, max(1, round(width * target_height / height)))
    return ImageGeometry(
        content_width=content_width,
        content_height=target_height,
        final_width=max(content_width, min_width),
    )


class HandwritingTransform:
    def __init__(self, config: ImageTransformConfig, training: bool) -> None:
        if config.std <= 0:
            raise ValueError("Normalization standard deviation must be positive")
        probabilities = (
            config.probability,
            config.perspective_probability,
            config.brightness_contrast_probability,
            config.blur_probability,
            config.noise_probability,
            config.stroke_variation_probability,
            config.width_mask_probability,
        )
        if any(probability < 0 or probability > 1 for probability in probabilities):
            raise ValueError("Augmentation probabilities must be between 0 and 1")
        if not 0 < config.scale_min <= config.scale_max:
            raise ValueError("Augmentation scale range must be positive and ordered")
        if not 0 <= config.translate_fraction <= 0.1:
            raise ValueError("Translation fraction must be between 0 and 0.1")
        if not 0 <= config.perspective_magnitude <= 0.1:
            raise ValueError("Perspective magnitude must be between 0 and 0.1")
        if not 0 <= config.width_mask_max_fraction <= 0.15:
            raise ValueError("Width-mask fraction must be between 0 and 0.15")
        if config.min_width < 1 or config.min_width > config.max_width:
            raise ValueError("image.min_width must be between 1 and image.max_width")
        self.config = config
        self.training = training

    def _affine(self, image: Image.Image) -> Image.Image:
        """Apply centered horizontal shear plus a small x/y translation."""
        cfg = self.config
        width, height = image.size
        shear = np.tan(np.deg2rad(random.uniform(-cfg.shear_degrees, cfg.shear_degrees)))
        translate_x = random.uniform(-cfg.translate_fraction, cfg.translate_fraction) * width
        translate_y = random.uniform(-cfg.translate_fraction, cfg.translate_fraction) * height
        # PIL expects an inverse mapping from output pixels to input pixels.
        coefficients = (
            1.0,
            -float(shear),
            float(shear * height / 2.0 - translate_x),
            0.0,
            1.0,
            float(-translate_y),
        )
        return image.transform(
            image.size,
            Image.Transform.AFFINE,
            coefficients,
            resample=Image.Resampling.BILINEAR,
            fillcolor=255,
        )

    def _perspective(self, image: Image.Image) -> Image.Image:
        cfg = self.config
        width, height = image.size
        dx = cfg.perspective_magnitude * width
        dy = cfg.perspective_magnitude * height
        quad = (
            random.uniform(0, dx),
            random.uniform(0, dy),
            random.uniform(0, dx),
            height - random.uniform(0, dy),
            width - random.uniform(0, dx),
            height - random.uniform(0, dy),
            width - random.uniform(0, dx),
            random.uniform(0, dy),
        )
        return image.transform(
            image.size,
            Image.Transform.QUAD,
            quad,
            resample=Image.Resampling.BILINEAR,
            fillcolor=255,
        )

    def _augment(self, image: Image.Image) -> Image.Image:
        cfg = self.config
        if random.random() < cfg.probability:
            geometry = random.choice(("rotate", "affine", "scale"))
            if geometry == "rotate":
                image = image.rotate(
                    random.uniform(-cfg.rotation_degrees, cfg.rotation_degrees),
                    Image.Resampling.BILINEAR,
                    fillcolor=255,
                )
            elif geometry == "affine":
                image = self._affine(image)
            else:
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
        if random.random() < cfg.perspective_probability:
            image = self._perspective(image)
        if random.random() < cfg.brightness_contrast_probability:
            image = ImageEnhance.Brightness(image).enhance(
                1 + random.uniform(-cfg.brightness, cfg.brightness)
            )
            image = ImageEnhance.Contrast(image).enhance(
                1 + random.uniform(-cfg.contrast, cfg.contrast)
            )
        if random.random() < cfg.blur_probability:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.6)))
        if random.random() < cfg.stroke_variation_probability:
            # MinFilter grows dark strokes; MaxFilter thins them. A 3x3 kernel
            # is deliberately the smallest useful morphology operation.
            image = image.filter(
                ImageFilter.MinFilter(3)
                if random.random() < 0.5
                else ImageFilter.MaxFilter(3)
            )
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
        geometry = calculate_image_geometry(
            width,
            height,
            self.config.height,
            self.config.min_width,
            self.config.max_width,
        )
        resized_width = geometry.content_width
        image = image.resize(
            (resized_width, geometry.content_height), Image.Resampling.BILINEAR
        )
        effective_width = geometry.final_width
        if effective_width != resized_width:
            canvas = Image.new("L", (effective_width, self.config.height), color=255)
            canvas.paste(image, (0, 0))
            image = canvas
        array = np.asarray(image, dtype=np.float32) / 255.0
        if (
            self.training
            and self.config.augmentation_enabled
            and random.random() < self.config.noise_probability
        ):
            noise = np.random.normal(0.0, self.config.noise_std, array.shape).astype(np.float32)
            array = np.clip(array + noise, 0.0, 1.0)
        if (
            self.training
            and self.config.augmentation_enabled
            and random.random() < self.config.width_mask_probability
            and self.config.width_mask_max_fraction > 0
        ):
            # A narrow white time mask regularizes local visual evidence while
            # retaining the label and the monotonic CTC alignment contract.
            maximum = max(1, round(array.shape[1] * self.config.width_mask_max_fraction))
            mask_width = random.randint(1, maximum)
            left = random.randint(0, max(0, array.shape[1] - mask_width))
            array[:, left : left + mask_width] = 1.0
        tensor = torch.from_numpy(array.copy()).unsqueeze(0)
        tensor = (tensor - self.config.mean) / self.config.std
        return tensor, effective_width
