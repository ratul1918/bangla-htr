"""
DataLoader Test and Pipeline Verification Script for Bangla-HTR.

Verifies the end-to-end pipeline:
Image File -> Preprocessing & Augmentation -> PyTorch Tensor -> CTC Dynamic Batch Collate -> Vocabulary Decoding -> Text.

Saves visualization plot in outputs/plots/dataloader_samples.png.
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import METADATA_DIR, OUTPUTS_DIR, PLOTS_DIR, BATCH_SIZE
from src.vocabulary import BanglaVocabulary
from src.dataset import create_htr_dataloader, BanglaHTRDataset

# Configure matplotlib font
plt.rcParams['font.sans-serif'] = ['Bangla MN', 'Kohinoor Bangla', 'Bangla Sangam MN', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def run_dataloader_verification():
    print("="*80)
    print("           BANGLA-HTR DATALOADER VERIFICATION & TEST SCRIPT           ")
    print("="*80)

    # 1. Load Vocabulary
    vocab_path = METADATA_DIR / "vocabulary.json"
    vocab = BanglaVocabulary.load(vocab_path)
    print(f"Loaded Vocabulary: {len(vocab)} tokens (Blank Index: {vocab.blank_index})")

    # 2. Test DataLoaders for Train, Val, and Test splits
    train_csv = METADATA_DIR / "train.csv"
    val_csv = METADATA_DIR / "val.csv"
    test_csv = METADATA_DIR / "test.csv"

    loaders = {
        "Train": create_htr_dataloader(train_csv, vocab=vocab, mode="train", batch_size=BATCH_SIZE, shuffle=True),
        "Validation": create_htr_dataloader(val_csv, vocab=vocab, mode="validation", batch_size=BATCH_SIZE, shuffle=False),
        "Test": create_htr_dataloader(test_csv, vocab=vocab, mode="test", batch_size=BATCH_SIZE, shuffle=False)
    }

    for name, loader in loaders.items():
        print(f"\n--- Testing {name} DataLoader ---")
        batch = next(iter(loader))

        images = batch["images"]
        targets_concat = batch["targets"]
        targets_padded = batch["targets_padded"]
        target_lengths = batch["target_lengths"]
        input_lengths = batch["input_lengths"]
        transcriptions = batch["transcriptions"]
        metadata = batch["input_metadata"]

        print(f"  Batch Size (B)      : {images.size(0)}")
        print(f"  Images Tensor Shape : {images.shape} (B, C, H, Dynamic W_max)")
        print(f"  Targets Concat Shape: {targets_concat.shape} (1D concatenated tokens for CTCLoss)")
        print(f"  Targets Padded Shape: {targets_padded.shape} (B, Max Target Length)")
        print(f"  Target Lengths      : {target_lengths[:6].tolist()} ...")
        print(f"  Input Time Steps (T): {input_lengths[:6].tolist()} ...")

        # Verify CTC Compatibility Format (T, B, C)
        # Sequence dimension T = input_lengths.max()
        print(f"  CTC Compatibility Check: Model logit tensor format [T={input_lengths.max().item()}, B={images.size(0)}, C={len(vocab)}]")

        # Decode several target labels
        print(f"\n  Sample Target Label Decoding ({name}):")
        for i in range(min(3, len(transcriptions))):
            raw_gt = transcriptions[i]
            padded_row = targets_padded[i].tolist()
            decoded_raw = vocab.decode_tokens(padded_row)
            decoded_ctc = vocab.decode_ctc(padded_row)
            line_id = metadata[i]["line_id"]
            writer_id = metadata[i]["writer_id"]

            print(f"    Sample #{i+1} [{writer_id} | {line_id}]:")
            print(f"      Original GT Text: '{raw_gt}'")
            print(f"      Decoded Tokens  : '{decoded_raw}'")
            print(f"      CTC Decoded     : '{decoded_ctc}'")
            assert decoded_raw == raw_gt, f"Decoding mismatch! Expected '{raw_gt}', got '{decoded_raw}'"

    # 3. Create Sample Batch Visualization Plot
    print("\nGenerating batch visualization plot in outputs/plots/dataloader_samples.png...")
    train_loader = loaders["Train"]
    sample_batch = next(iter(train_loader))

    images = sample_batch["images"]
    transcriptions = sample_batch["transcriptions"]
    metadata = sample_batch["input_metadata"]

    fig, axes = plt.subplots(4, 1, figsize=(14, 8))
    for i in range(min(4, len(transcriptions))):
        img_np = images[i, 0].numpy() # (H, W)
        gt_text = transcriptions[i]
        line_id = metadata[i]["line_id"]
        writer_id = metadata[i]["writer_id"]

        axes[i].imshow(img_np, cmap='gray')
        axes[i].set_title(f"Sample #{i+1} | {writer_id} ({line_id}) | GT: '{gt_text}'", fontsize=11, fontweight='bold')
        axes[i].axis('off')

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_plot_path = PLOTS_DIR / "dataloader_samples.png"
    plt.savefig(save_plot_path, dpi=200)
    plt.close()

    print(f"Saved DataLoader batch visualization plot to {save_plot_path}")
    print("="*80)
    print("SUCCESS: End-to-end Image -> Tensor -> Vocabulary Text pipeline verified!")
    print("="*80)

if __name__ == "__main__":
    run_dataloader_verification()
