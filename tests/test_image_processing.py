from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from src.evaluation.diagnostics import (
    attach_image_diagnostics,
    build_condition_analysis,
    confidence_reliability,
    warning_counts,
    worst_predictions,
)
from src.image_processing import (
    PreprocessConfig,
    assess_line_quality,
    detect_line_boxes,
    prepare_line_image,
    segment_page_lines,
)


def _scribble(draw: ImageDraw.ImageDraw, y: int, width: int = 320) -> None:
    for offset in range(0, width, 24):
        draw.line(
            [(20 + offset, y + 8), (30 + offset, y), (40 + offset, y + 9)],
            fill=0,
            width=2,
        )
    draw.line((15, y + 3, min(width + 20, 380), y + 3), fill=0, width=1)


def test_page_segmentation_detects_lines_in_reading_order():
    image = Image.new("L", (420, 180), 255)
    draw = ImageDraw.Draw(image)
    _scribble(draw, 25)
    _scribble(draw, 105)
    boxes = detect_line_boxes(image)
    segments, preview = segment_page_lines(
        image, PreprocessConfig(enabled=True, deskew=False)
    )
    assert len(boxes) == 2
    assert len(segments) == 2
    assert segments[0].bbox[1] < segments[1].bbox[1]
    assert preview.mode == "RGB"


def test_cleanup_selects_main_line_over_neighbor_fragment():
    image = Image.new("L", (420, 120), 255)
    draw = ImageDraw.Draw(image)
    draw.line((250, 2, 330, 2), fill=0, width=2)
    _scribble(draw, 65)
    cleaned, report = prepare_line_image(
        image,
        PreprocessConfig(enabled=True, deskew=False, margin_fraction=0.03),
    )
    assert cleaned.height < image.height
    assert cleaned.width < image.width
    assert report.detected_text_bands >= 1


def test_quality_gate_rejects_non_line_shaped_input():
    image = Image.new("L", (100, 100), 255)
    draw = ImageDraw.Draw(image)
    draw.line((10, 50, 90, 50), fill=0, width=2)
    report = assess_line_quality(image)
    assert not report.acceptable
    assert "not_line_shaped" in report.warnings
    assert report.to_dict()["acceptable"] is False


def test_validation_diagnostics_group_images_without_test_data(tmp_path: Path):
    clean = tmp_path / "clean.png"
    square = tmp_path / "square.png"
    clean_image = Image.new("L", (300, 60), 255)
    clean_draw = ImageDraw.Draw(clean_image)
    _scribble(clean_draw, 25, width=240)
    clean_image.save(clean)
    square_image = Image.new("L", (80, 80), 255)
    ImageDraw.Draw(square_image).line((5, 40, 75, 40), fill=0, width=2)
    square_image.save(square)
    predictions = pd.DataFrame(
        [
            {
                "image_path": str(clean),
                "ground_truth": "বাংলা",
                "prediction": "বাংলা",
                "sample_cer": 0.0,
                "edit_distance": 0,
                "exact_match": True,
                "frame_confidence_heuristic": 0.9,
            },
            {
                "image_path": str(square),
                "ground_truth": "দেশ",
                "prediction": "দশ",
                "sample_cer": 0.5,
                "edit_distance": 1,
                "exact_match": False,
                "frame_confidence_heuristic": 0.8,
            },
        ]
    )
    enriched = attach_image_diagnostics(predictions)
    analyses = build_condition_analysis(enriched)
    assert len(enriched) == 2
    assert set(analyses) == {"quality", "width", "bands"}
    assert len(warning_counts(enriched)) >= 1
    assert confidence_reliability(enriched)["samples"].sum() == 2
    assert worst_predictions(enriched, limit=1).iloc[0]["edit_distance"] == 1
