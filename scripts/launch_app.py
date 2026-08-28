#!/usr/bin/env python3
"""Launch the quality-aware Gradio prototype for line or page images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_processing import PreprocessConfig
from src.recognition import HTRRecognizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    try:
        import gradio as gr
    except ImportError as error:
        raise SystemExit(
            "Gradio is not installed. Run: python -m pip install -r requirements-app.txt"
        ) from error

    recognizer = HTRRecognizer(
        args.checkpoint,
        device=args.device,
        decoder=args.decoder,
        beam_width=args.beam_width,
        preprocessing=PreprocessConfig(enabled=True),
    )

    def recognize(image, mode, allow_flagged):
        if image is None:
            return None, "", {"error": "Upload an image"}, []
        if mode == "Full page (single column)":
            result = recognizer.predict_page(image)
            reports = [
                {
                    "line": index,
                    "text": line.text,
                    "frame_confidence_not_accuracy": line.frame_confidence,
                    "quality": line.quality.to_dict(),
                }
                for index, line in enumerate(result.lines, start=1)
            ]
            gallery = [
                (line.processed_image, f"Line {index}: {line.text}")
                for index, line in enumerate(result.lines, start=1)
            ]
            return result.preview, result.text, {"lines": reports}, gallery
        result = recognizer.predict_line(image)
        if not result.quality.acceptable and not allow_flagged:
            return (
                result.processed_image,
                "",
                {
                    "rejected": True,
                    "reason": "Input quality check failed. Recrop the line or explicitly override.",
                    "frame_confidence_not_accuracy": result.frame_confidence,
                    "quality": result.quality.to_dict(),
                },
                [(result.processed_image, "Rejected: recrop required")],
            )
        return (
            result.processed_image,
            result.text,
            {
                "frame_confidence_not_accuracy": result.frame_confidence,
                "quality": result.quality.to_dict(),
            },
            [(result.processed_image, result.text)],
        )

    with gr.Blocks(title="Bangla Handwritten Text Recognition") as demo:
        gr.Markdown(
            "# Bangla Handwritten Text Recognition\n"
            "Use **single line** for a tightly cropped line. Full-page mode is an "
            "initial single-column segmenter. Frame confidence is not recognition accuracy."
        )
        with gr.Row():
            source = gr.Image(type="pil", label="Handwritten image")
            preview = gr.Image(type="pil", label="Cleanup / detected-line preview")
        mode = gr.Radio(
            ["Single line", "Full page (single column)"],
            value="Single line",
            label="Input type",
        )
        allow_flagged = gr.Checkbox(
            value=False,
            label="Recognize flagged input anyway (may return confidently wrong text)",
        )
        run = gr.Button("Recognize", variant="primary")
        text = gr.Textbox(label="Recognized Bangla text", lines=6)
        quality = gr.JSON(label="Quality report and uncalibrated diagnostics")
        gallery = gr.Gallery(label="Detected line crops", columns=2, height="auto")
        run.click(
            recognize,
            [source, mode, allow_flagged],
            [preview, text, quality, gallery],
        )
    demo.queue().launch(share=args.share)


if __name__ == "__main__":
    main()
