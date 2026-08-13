"""
PyTorch Dataset, Custom Dynamic Collate Function, and DataLoader System for Bangla-HTR.

Features:
- Reads train.csv, val.csv, test.csv.
- Dynamic Batch Padding to maximum width in batch (preserves handwriting proportions).
- Integrates LineImagePreprocessor (train mode random augmentation vs. val/test deterministic preprocessing).
- Encodes ground-truth text into token IDs via BanglaVocabulary.
- Returns batch dictionary compatible with PyTorch nn.CTCLoss format.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    METADATA_DIR, RAW_DATA_DIR, IMAGE_HEIGHT, IMAGE_MAX_WIDTH,
    IN_CHANNELS, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY
)
from src.preprocessing import LineImagePreprocessor
from src.vocabulary import BanglaVocabulary


def required_ctc_timesteps(tokens: List[int]) -> int:
    """Minimum CTC frames: one per token plus one for every adjacent repeat."""
    if not tokens:
        return 1
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))

class BanglaHTRDataset(Dataset):
    def __init__(
        self,
        metadata_csv: Union[str, Path],
        vocab: Optional[BanglaVocabulary] = None,
        mode: str = "train",
        target_height: int = IMAGE_HEIGHT,
        max_width: int = IMAGE_MAX_WIDTH
    ):
        self.metadata_csv = Path(metadata_csv)
        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV file not found at {self.metadata_csv}")

        self.df = pd.read_csv(self.metadata_csv, encoding='utf-8')
        self.mode = mode.lower()

        # Load Vocabulary if not provided
        if vocab is not None:
            self.vocab = vocab
        else:
            vocab_path = METADATA_DIR / "vocabulary.json"
            if vocab_path.exists():
                self.vocab = BanglaVocabulary.load(vocab_path)
            else:
                self.vocab = BanglaVocabulary()
                self.vocab.build_from_train_metadata()

        # A line requiring more frames than the configured canvas can never be
        # aligned by CTC.  Exclude it explicitly instead of truncating its
        # label during training (which would make reported metrics misleading).
        max_ctc_steps = max_width // 32
        token_sequences = [self.vocab.encode_text(str(text)) for text in self.df["text"].fillna("")]
        required_steps = np.array([required_ctc_timesteps(tokens) for tokens in token_sequences])
        invalid = required_steps > max_ctc_steps
        self.excluded_ctc_rows = int(invalid.sum())
        if self.excluded_ctc_rows:
            self.df = self.df.loc[~invalid].reset_index(drop=True)
            print(
                f"Excluded {self.excluded_ctc_rows} CTC-infeasible samples from "
                f"{self.metadata_csv.name} (limit: {max_ctc_steps} frames)."
            )

        # Initialize Image Preprocessor
        self.preprocessor = LineImagePreprocessor(
            target_height=target_height,
            max_width=max_width,
            in_channels=IN_CHANNELS,
            denoise=False
        )

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, rel_img_path: str) -> Path:
        """Resolves image path, trying multiple base directories."""
        # Try relative to RAW_DATA_DIR first (new audit format)
        raw_path = RAW_DATA_DIR / rel_img_path
        if raw_path.exists():
            return raw_path
        
        # Try relative to PROJECT_ROOT (old format: data/processed/lines/...)
        proj_path = PROJECT_ROOT / rel_img_path
        if proj_path.exists():
            return proj_path
        
        # Try as absolute path
        abs_path = Path(rel_img_path)
        if abs_path.exists():
            return abs_path
        
        # Return the raw path (will raise FileNotFoundError in preprocess)
        return raw_path

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        rel_img_path = str(row['image_path'])
        full_img_path = self._resolve_image_path(rel_img_path)

        # Preprocess line image
        img_tensor, prep_meta = self.preprocessor.preprocess(full_img_path, mode=self.mode)

        # Get transcription text and encode
        transcription = str(row['text']) if pd.notna(row['text']) else ""
        encoded_text = self.vocab.encode_text(transcription)

        item_metadata = {
            "writer_id": str(row.get('writer_id', '')),
            "document_id": str(row.get('document_id', '')),
            "line_id": str(row.get('line_id', '')),
            "image_path": rel_img_path,
            "processed_width": prep_meta["processed_dimensions"][0],
            "padding_amount": prep_meta["padding_amount"],
            "aspect_ratio": prep_meta["aspect_ratio"]
        }

        return {
            "image": img_tensor,            # (1, 64, MAX_WIDTH)
            "text": transcription,          # Bangla string
            "encoded_text": encoded_text,   # List[int]
            "target_length": len(encoded_text),
            "metadata": item_metadata
        }

def ctc_dynamic_collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom Dynamic Batch Collate Function for PyTorch DataLoader.

    1. Computes max unpadded width in current batch.
    2. Crops/pads images dynamically to batch maximum width W_max_batch.
    3. Concatenates target token IDs into 1D tensor for PyTorch nn.CTCLoss.
    4. Computes CNN time steps T for each line crop.
    """
    # 1. Determine dynamic maximum width in this batch
    processed_widths = [b["metadata"]["processed_width"] for b in batch]
    required_steps = [required_ctc_timesteps(b["encoded_text"]) for b in batch]
    
    # Ensure batch width is large enough for CTC: T >= max_target_length
    # CNN downsamples by 32x, so we need width >= max_target_len * 32
    min_ctc_width = max(required_steps) * 32
    max_batch_w = max(max(processed_widths), min_ctc_width)
    
    # Ensure width is at least 64px, multiple of 32, and capped at IMAGE_MAX_WIDTH
    max_batch_w = max(64, int(np.ceil(max_batch_w / 32.0) * 32))
    max_batch_w = min(max_batch_w, IMAGE_MAX_WIDTH)  # Cap to prevent OOM

    # 2. Slice/Pad images to max_batch_w
    batch_images = []
    content_widths = []
    for b, required_steps_for_item in zip(batch, required_steps):
        img_t = b["image"] # (1, H, MAX_WIDTH)
        original_width = b["metadata"]["processed_width"]
        required_width = required_steps_for_item * 32
        content_width = max(original_width, required_width)
        if content_width > IMAGE_MAX_WIDTH:
            raise ValueError(
                f"CTC-infeasible sample requires {content_width // 32} frames; "
                f"maximum is {IMAGE_MAX_WIDTH // 32}."
            )

        # Stretch only when needed to provide enough CTC frames.  Padding
        # alone would give CTC empty frames and cannot represent the label.
        content = img_t[:, :, :original_width]
        if content_width != original_width:
            content = F.interpolate(
                content.unsqueeze(0), size=(content.size(1), content_width),
                mode="bilinear", align_corners=False
            ).squeeze(0)

        sliced_img = content[:, :, :max_batch_w]
        # Pad right if necessary
        if sliced_img.size(-1) < max_batch_w:
            pad_w = max_batch_w - sliced_img.size(-1)
            sliced_img = F.pad(sliced_img, (0, pad_w), mode='constant', value=1.0)
        batch_images.append(sliced_img)
        content_widths.append(content_width)

    images_tensor = torch.stack(batch_images, dim=0) # (B, 1, 64, max_batch_w)

    # 3. Concatenate target tokens for CTC Loss (1D tensor)
    all_target_tokens = []
    target_lengths_list = []
    for b in batch:
        tokens = b["encoded_text"]
        all_target_tokens.extend(tokens)
        target_lengths_list.append(len(tokens))

    targets_concat = torch.tensor(all_target_tokens, dtype=torch.long)
    target_lengths = torch.tensor(target_lengths_list, dtype=torch.long)

    # 4. Create 2D padded targets tensor (B, max_target_len)
    max_target_len = max(target_lengths_list) if target_lengths_list else 1
    padded_targets = torch.full((len(batch), max_target_len), fill_value=0, dtype=torch.long)
    for i, b in enumerate(batch):
        tokens = b["encoded_text"]
        if tokens:
            padded_targets[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)

    # 5. Compute CNN Feature Sequence Time Steps T for CTC
    # ResNet-18 has an effective horizontal stride of 32 and ceil-style output
    # sizing.  Per-item lengths let CTC and the Transformer ignore batch padding.
    input_lengths = torch.tensor(
        [max(1, int(np.ceil(width / 32.0))) for width in content_widths], dtype=torch.long
    )

    transcriptions = [b["text"] for b in batch]
    input_metadata = [b["metadata"] for b in batch]

    return {
        "images": images_tensor,          # (B, 1, 64, max_batch_w)
        "targets": targets_concat,        # 1D concatenated target tokens
        "targets_padded": padded_targets,  # (B, max_target_len)
        "target_lengths": target_lengths, # (B,)
        "input_lengths": input_lengths,   # (B,)
        "transcriptions": transcriptions, # List[str]
        "input_metadata": input_metadata, # List[dict]
        "metadata": input_metadata        # List[dict] alias
    }

def create_htr_dataloader(
    metadata_csv: Union[str, Path],
    vocab: Optional[BanglaVocabulary] = None,
    mode: str = "train",
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    pin_memory: bool = PIN_MEMORY,
    shuffle: Optional[bool] = None
) -> DataLoader:
    """Factory helper to build a PyTorch DataLoader with ctc_dynamic_collate_fn."""
    dataset = BanglaHTRDataset(
        metadata_csv=metadata_csv,
        vocab=vocab,
        mode=mode,
        target_height=IMAGE_HEIGHT,
        max_width=IMAGE_MAX_WIDTH
    )

    if shuffle is None:
        shuffle = (mode.lower() == "train")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ctc_dynamic_collate_fn,
        drop_last=False
    )
