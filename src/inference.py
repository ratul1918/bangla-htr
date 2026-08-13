"""Line and paragraph inference for Bangla handwritten text recognition."""

from pathlib import Path
from typing import List, Tuple
import sys

import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, DEVICE
from src.preprocessing import preprocess_line_image
from src.vocabulary import BanglaVocabulary
from src.model import build_model
from src.decoder import greedy_ctc_decode


def _load_model(checkpoint_path: Path, vocab: BanglaVocabulary, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    expected_size = checkpoint.get("vocab_size") if isinstance(checkpoint, dict) else None
    if expected_size is not None and expected_size != len(vocab):
        raise ValueError(f"Checkpoint expects {expected_size} vocabulary tokens; found {len(vocab)}.")
    model = build_model(vocab_size=len(vocab), device=device)
    model.load_state_dict(checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint)
    return model.eval()


def _predict_line(image_input, model, vocab: BanglaVocabulary, device: torch.device) -> str:
    image, metadata = preprocess_line_image(image_input, mode="test")
    width = metadata["processed_dimensions"][0]
    image = image[:, :, :width].unsqueeze(0).to(device)
    input_lengths = torch.tensor([(width + 31) // 32], device=device)
    with torch.no_grad():
        logits = model(image, input_lengths=input_lengths)
    return greedy_ctc_decode(logits, vocab, input_lengths)[0]


def predict_image(image_path: Path, checkpoint_path: Path = CHECKPOINTS_DIR / "best_model.pt",
                  vocab: BanglaVocabulary = None, device: torch.device = DEVICE) -> str:
    """Recognize one pre-segmented handwritten line image."""
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    vocab = vocab or BanglaVocabulary.load()
    return _predict_line(image_path, _load_model(checkpoint_path, vocab, device), vocab, device)


def segment_paragraph_lines(image_input, threshold: int = 220, min_height: int = 8,
                            merge_gap: int = 12, margin: int = 8) -> List[Image.Image]:
    """Split a single-column paragraph/page into top-to-bottom line crops.

    The projection-based segmenter is intended for clean scans. Multi-column,
    curved, or heavily skewed pages should be segmented externally first.
    """
    image = Image.open(image_input) if isinstance(image_input, (str, Path)) else image_input
    if not isinstance(image, Image.Image):
        raise TypeError("image_input must be a path or PIL Image")
    gray = np.asarray(image.convert("L"))
    ink_rows = np.any(gray < threshold, axis=1)
    runs, start = [], None
    for row, has_ink in enumerate(ink_rows):
        if has_ink and start is None:
            start = row
        elif not has_ink and start is not None:
            runs.append([start, row])
            start = None
    if start is not None:
        runs.append([start, gray.shape[0]])

    merged = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    lines = []
    for start, end in merged:
        if end - start < min_height:
            continue
        crop_top, crop_bottom = max(0, start - margin), min(gray.shape[0], end + margin)
        crop = gray[crop_top:crop_bottom]
        ink_cols = np.any(crop < threshold, axis=0)
        if not ink_cols.any():
            continue
        left, right = np.flatnonzero(ink_cols)[[0, -1]]
        lines.append(Image.fromarray(gray[crop_top:crop_bottom, max(0, left-margin):min(gray.shape[1], right+margin+1)]))
    return lines


def predict_paragraph(image_path: Path, checkpoint_path: Path = CHECKPOINTS_DIR / "best_model.pt",
                      vocab: BanglaVocabulary = None, device: torch.device = DEVICE) -> str:
    """Recognize a clean, single-column paragraph and join lines with newlines."""
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    vocab = vocab or BanglaVocabulary.load()
    model = _load_model(checkpoint_path, vocab, device)
    lines = segment_paragraph_lines(image_path)
    if not lines:
        raise ValueError("No handwritten lines were detected in the paragraph image.")
    return "\n".join(_predict_line(line, model, vocab, device) for line in lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recognize Bangla handwritten line or paragraph images.")
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--paragraph", action="store_true", help="Segment a clean single-column paragraph first")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "best_model.pt")
    args = parser.parse_args()
    fn = predict_paragraph if args.paragraph else predict_image
    print(fn(args.image_path, args.checkpoint))
