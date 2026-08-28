"""Deterministic cleanup, quality assessment, and line segmentation.

The recognizer is trained on pre-segmented line images.  This module keeps the
recognition model honest by separating page segmentation and input-quality
checks from resizing/normalization.  Cleanup is deliberately conservative:
Bangla matras and lower vowel signs are never removed by morphology.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps


@dataclass(frozen=True)
class PreprocessConfig:
    enabled: bool = False
    trim_margins: bool = True
    select_dominant_band: bool = True
    normalize_contrast: bool = True
    deskew: bool = True
    max_skew_degrees: float = 3.0
    skew_step_degrees: float = 0.5
    margin_fraction: float = 0.06
    minimum_margin: int = 4
    minimum_ink_fraction: float = 0.001
    maximum_ink_fraction: float = 0.40
    minimum_aspect_ratio: float = 1.20
    preserve_aspect_ratio_budget: bool = True

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> PreprocessConfig:
        values = values or {}
        known = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in values.items() if key in known})


@dataclass(frozen=True)
class QualityReport:
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    aspect_ratio: float
    ink_fraction: float
    contrast: float
    sharpness: float
    detected_text_bands: int
    estimated_skew_degrees: float
    ink_touches_border: bool
    acceptable: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["warnings"] = list(self.warnings)
        return result


@dataclass(frozen=True)
class LineSegment:
    index: int
    bbox: tuple[int, int, int, int]
    image: Image.Image
    quality: QualityReport


def load_grayscale(image_input: str | Path | Image.Image) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return ImageOps.exif_transpose(image_input.copy()).convert("L")
    with Image.open(Path(image_input).expanduser()) as opened:
        return ImageOps.exif_transpose(opened).convert("L")


def otsu_threshold(array: np.ndarray) -> int:
    """Return a stable global ink threshold for an 8-bit grayscale image."""
    values = np.asarray(array, dtype=np.uint8)
    histogram = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = float(values.size)
    if total == 0:
        return 127
    probabilities = histogram / total
    cumulative = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * np.arange(256))
    global_mean = cumulative_mean[-1]
    denominator = cumulative * (1.0 - cumulative)
    numerator = (global_mean * cumulative - cumulative_mean) ** 2
    variance = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )
    threshold = int(np.argmax(variance))
    # Binary scans often produce an Otsu threshold of zero.  Include the black
    # mode while avoiding a threshold so high that paper texture becomes ink.
    return max(16, min(235, threshold))


def _ink_mask(image: Image.Image, threshold: int | None = None) -> np.ndarray:
    array = np.asarray(image.convert("L"), dtype=np.uint8)
    selected = otsu_threshold(array) if threshold is None else int(threshold)
    return array <= selected


def _runs(active: np.ndarray) -> list[list[int]]:
    runs: list[list[int]] = []
    start: int | None = None
    for index, value in enumerate(active.tolist()):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append([start, index])
            start = None
    if start is not None:
        runs.append([start, len(active)])
    return runs


def _merge_runs(runs: list[list[int]], maximum_gap: int) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= maximum_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def detect_line_boxes(
    image_input: str | Path | Image.Image,
    *,
    threshold: int | None = None,
    minimum_row_ink_fraction: float = 0.002,
    merge_gap_fraction: float = 0.025,
    minimum_height: int = 5,
    margin_fraction: float = 0.04,
) -> list[tuple[int, int, int, int]]:
    """Detect top-to-bottom line boxes in a single-column page or crop."""
    image = load_grayscale(image_input)
    mask = _ink_mask(image, threshold)
    height, width = mask.shape
    # Page borders and table ruling lines otherwise connect every text row into
    # one projection band.  Removing only near-full-span rules preserves Bangla
    # matras, which do not normally cover almost the complete page width.
    mask[mask.sum(axis=1) >= max(1, int(round(width * 0.85))), :] = False
    mask[:, mask.sum(axis=0) >= max(1, int(round(height * 0.85)))] = False
    required = max(2, int(round(width * minimum_row_ink_fraction)))
    active_rows = mask.sum(axis=1) >= required
    runs = _merge_runs(
        _runs(active_rows), max(2, int(round(height * merge_gap_fraction)))
    )
    boxes: list[tuple[int, int, int, int]] = []
    margin_y = max(2, int(round(height * margin_fraction)))
    margin_x = max(3, int(round(width * margin_fraction * 0.5)))
    for top, bottom in runs:
        if bottom - top < minimum_height:
            continue
        band = mask[top:bottom]
        active_columns = band.any(axis=0)
        if not active_columns.any():
            continue
        left, right = np.flatnonzero(active_columns)[[0, -1]]
        boxes.append(
            (
                max(0, int(left) - margin_x),
                max(0, top - margin_y),
                min(width, int(right) + margin_x + 1),
                min(height, bottom + margin_y),
            )
        )
    return boxes


def _projection_score(image: Image.Image) -> float:
    mask = _ink_mask(image)
    if not mask.any():
        return 0.0
    projection = mask.sum(axis=1).astype(np.float64)
    return float(np.square(projection).sum() / max(1, int(mask.sum())))


def deskew_image(
    image_input: str | Path | Image.Image,
    maximum_degrees: float = 3.0,
    step_degrees: float = 0.5,
) -> tuple[Image.Image, float]:
    """Deskew small rotations by maximizing horizontal ink projection."""
    image = load_grayscale(image_input)
    if maximum_degrees <= 0 or step_degrees <= 0:
        return image, 0.0
    base_score = _projection_score(image)
    best_score, best_angle, best_image = base_score, 0.0, image
    angles = np.arange(-maximum_degrees, maximum_degrees + step_degrees / 2, step_degrees)
    for angle in angles:
        if abs(float(angle)) < 1e-9:
            continue
        candidate = image.rotate(
            float(angle),
            resample=Image.Resampling.BILINEAR,
            expand=True,
            fillcolor=255,
        )
        score = _projection_score(candidate)
        if score > best_score:
            best_score, best_angle, best_image = score, float(angle), candidate
    # Tiny score differences cause unstable rotations on nearly blank inputs.
    if best_score < base_score * 1.02:
        return image, 0.0
    return best_image, best_angle


def _sharpness(array: np.ndarray) -> float:
    values = array.astype(np.float32)
    if min(values.shape) < 3:
        return 0.0
    laplacian = (
        -4.0 * values[1:-1, 1:-1]
        + values[:-2, 1:-1]
        + values[2:, 1:-1]
        + values[1:-1, :-2]
        + values[1:-1, 2:]
    )
    return float(laplacian.var())


def assess_line_quality(
    image_input: str | Path | Image.Image,
    *,
    original_size: tuple[int, int] | None = None,
    detected_bands: int | None = None,
    estimated_skew_degrees: float = 0.0,
    config: PreprocessConfig | None = None,
) -> QualityReport:
    config = config or PreprocessConfig()
    image = load_grayscale(image_input)
    array = np.asarray(image, dtype=np.uint8)
    mask = _ink_mask(image)
    height, width = array.shape
    original_width, original_height = original_size or image.size
    border = max(1, min(width, height) // 100)
    border_ink = bool(
        mask[:border].any()
        or mask[-border:].any()
        or mask[:, :border].any()
        or mask[:, -border:].any()
    )
    ink_fraction = float(mask.mean())
    contrast = float(np.percentile(array, 95) - np.percentile(array, 5))
    sharpness = _sharpness(array)
    bands = detected_bands
    if bands is None:
        bands = len(detect_line_boxes(image, margin_fraction=0.0))
    warnings: list[str] = []
    if not mask.any() or ink_fraction < config.minimum_ink_fraction:
        warnings.append("too_little_ink")
    if ink_fraction > config.maximum_ink_fraction:
        warnings.append("too_much_ink_or_dark_background")
    aspect_ratio = width / max(1, height)
    if aspect_ratio < config.minimum_aspect_ratio:
        warnings.append("not_line_shaped")
    if bands > 1:
        warnings.append("multiple_text_bands")
    if border_ink:
        warnings.append("ink_touches_border")
    if contrast < 35:
        warnings.append("low_contrast")
    if sharpness < 20:
        warnings.append("possibly_blurry")
    severe = {
        "too_little_ink",
        "too_much_ink_or_dark_background",
        "not_line_shaped",
        "multiple_text_bands",
        "ink_touches_border",
    }
    return QualityReport(
        original_width=int(original_width),
        original_height=int(original_height),
        processed_width=int(width),
        processed_height=int(height),
        aspect_ratio=float(aspect_ratio),
        ink_fraction=ink_fraction,
        contrast=contrast,
        sharpness=sharpness,
        detected_text_bands=int(bands),
        estimated_skew_degrees=float(estimated_skew_degrees),
        ink_touches_border=border_ink,
        acceptable=not any(item in severe for item in warnings),
        warnings=tuple(warnings),
    )


def prepare_line_image(
    image_input: str | Path | Image.Image,
    config: PreprocessConfig | dict[str, Any] | None = None,
) -> tuple[Image.Image, QualityReport]:
    """Clean one line crop without thresholding away Bangla components."""
    if not isinstance(config, PreprocessConfig):
        config = PreprocessConfig.from_dict(config)
    original = load_grayscale(image_input)
    image = original
    initial_boxes = detect_line_boxes(image, margin_fraction=0.0)
    if config.enabled and config.select_dominant_band and len(initial_boxes) > 1:
        mask = _ink_mask(image)

        def band_score(box: tuple[int, int, int, int]) -> int:
            left, top, right, bottom = box
            return int(mask[top:bottom, left:right].sum())

        selected = max(initial_boxes, key=band_score)
        left, top, right, bottom = selected
        margin = max(config.minimum_margin, int(round(original.height * config.margin_fraction)))
        image = image.crop(
            (
                max(0, left - margin),
                max(0, top - margin),
                min(image.width, right + margin),
                min(image.height, bottom + margin),
            )
        )
    elif config.enabled and config.trim_margins:
        mask = _ink_mask(image)
        if mask.any():
            rows, columns = np.nonzero(mask)
            margin = max(config.minimum_margin, int(round(original.height * config.margin_fraction)))
            image = image.crop(
                (
                    max(0, int(columns.min()) - margin),
                    max(0, int(rows.min()) - margin),
                    min(image.width, int(columns.max()) + margin + 1),
                    min(image.height, int(rows.max()) + margin + 1),
                )
            )
    angle = 0.0
    if config.enabled and config.deskew:
        image, angle = deskew_image(
            image, config.max_skew_degrees, config.skew_step_degrees
        )
    if config.enabled and config.normalize_contrast:
        image = ImageOps.autocontrast(image, cutoff=(0.5, 1.0))
    if config.enabled and config.preserve_aspect_ratio_budget:
        original_ratio = original.width / max(1, original.height)
        required_width = int(np.ceil(original_ratio * image.height))
        if image.width < required_width:
            canvas = Image.new("L", (required_width, image.height), color=255)
            canvas.paste(image, ((required_width - image.width) // 2, 0))
            image = canvas
    report = assess_line_quality(
        image,
        original_size=original.size,
        detected_bands=len(initial_boxes),
        estimated_skew_degrees=angle,
        config=config,
    )
    return image, report


def segment_page_lines(
    image_input: str | Path | Image.Image,
    config: PreprocessConfig | dict[str, Any] | None = None,
) -> tuple[list[LineSegment], Image.Image]:
    """Deskew and segment a single-column page in top-to-bottom order."""
    if not isinstance(config, PreprocessConfig):
        config = PreprocessConfig.from_dict(config)
    page = load_grayscale(image_input)
    if config.enabled and config.normalize_contrast:
        page = ImageOps.autocontrast(page, cutoff=(0.5, 1.0))
    angle = 0.0
    if config.enabled and config.deskew:
        page, angle = deskew_image(page, config.max_skew_degrees, config.skew_step_degrees)
    boxes = detect_line_boxes(page, margin_fraction=config.margin_fraction)
    segments: list[LineSegment] = []
    for index, box in enumerate(boxes, start=1):
        crop = page.crop(box)
        cleaned, quality = prepare_line_image(
            crop,
            PreprocessConfig(
                **{
                    **asdict(config),
                    "deskew": False,
                    "select_dominant_band": False,
                }
            ),
        )
        quality = QualityReport(
            **{
                **quality.to_dict(),
                "warnings": tuple(quality.warnings),
                "estimated_skew_degrees": angle,
            }
        )
        segments.append(LineSegment(index=index, bbox=box, image=cleaned, quality=quality))
    preview = page.convert("RGB")
    draw = ImageDraw.Draw(preview)
    for segment in segments:
        draw.rectangle(segment.bbox, outline=(0, 102, 255), width=max(2, page.width // 500))
        draw.text((segment.bbox[0] + 3, segment.bbox[1] + 2), str(segment.index), fill=(220, 0, 0))
    return segments, preview
