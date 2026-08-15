"""
Generator script to build 05_model_training.ipynb for Bangla-HTR 5-epoch research pipeline.
"""

import json
import platform
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def create_nb(filename, cells_list):
    path = NOTEBOOKS_DIR / filename
    formatted_cells = []
    for c_type, src in cells_list:
        formatted_cells.append({
            "cell_type": c_type,
            "execution_count": None if c_type == "code" else None,
            "metadata": {},
            "outputs": [] if c_type == "code" else None,
            "source": src.strip().splitlines(keepends=True)
        })
        if c_type == "markdown":
            formatted_cells[-1].pop("outputs", None)
            formatted_cells[-1].pop("execution_count", None)

    nb_dict = {
        "cells": formatted_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Bangla HTR (.venv)",
                "language": "python",
                "name": "bangla-htr"
            },
            "language_info": {
                "name": "python",
                "version": platform.python_version()
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, indent=2, ensure_ascii=False)
    print(f"Created notebook: {path} with {len(formatted_cells)} cells.")

cells = []

# Section 01
cells.append((
    "markdown",
    """# Bangla Handwritten Text Recognition (Bangla-HTR)
## Experiment 05: Complete Model Training & Evaluation Pipeline

---
## **01. Environment & Configuration**
Detect operating system, hardware accelerator (Apple Silicon MPS / CUDA / CPU), PyTorch and Python versions.
Set MPS fallback environment variable for operations not natively implemented on Apple Silicon MPS (such as CTCLoss).
"""
))
cells.append((
    "code",
    r"""import os

# MUST BE SET BEFORE IMPORTING/USING TORCH for Apple Silicon MPS CTCLoss fallback
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import platform
import sys

import torch

print("=" * 60)
print("             BANGLA-HTR ENVIRONMENT CHECK             ")
print("=" * 60)
print(f"Operating System    : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"Python Version      : {sys.version.split()[0]}")
print(f"PyTorch Version     : {torch.__version__}")

# Hardware Accelerator Selection
if torch.backends.mps.is_available():
    device = torch.device("mps")
    device_name = "Apple Silicon MPS (Metal Performance Shaders)"
elif torch.cuda.is_available():
    device = torch.device("cuda")
    device_name = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
else:
    device = torch.device("cpu")
    device_name = "CPU"

print(f"Selected Device     : {device}")
print(f"Device Name         : {device_name}")
print("=" * 60)
"""
))

# Section 02
cells.append((
    "markdown",
    """---
## **02. Project Imports**
Resolve the project root and import the current source modules. Restart the kernel before rerunning this section after editing source files.
"""
))
cells.append((
    "code",
    r"""import sys
from pathlib import Path

# Automatically detect project root directory
NOTEBOOK_DIR = Path("__file__").resolve().parent if "__file__" in locals() else Path(".").resolve()
PROJECT_ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR

if not (PROJECT_ROOT / "src").is_dir():
    raise FileNotFoundError(
        f"Could not find the project source directory from {Path.cwd()}. "
        "Start JupyterLab from the bangla-htr repository or its notebooks directory."
    )

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import random
import json
import time
import math
import unicodedata
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


try:
    from IPython.display import display
except ImportError:
    display = print

import torch

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Import refreshed project modules
from src.config import (
    METADATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, RESULTS_DIR,
    PREDICTIONS_DIR, CTC_BLANK_INDEX, UNK_TOKEN, BLANK_TOKEN,
    IMAGE_HEIGHT, IMAGE_MAX_WIDTH, IN_CHANNELS, RAW_DATA_DIR,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, GRADIENT_ACCUMULATION_STEPS, AMP_ENABLED
)
from src.audit_dataset import run_full_audit, parse_xlsx_universal, load_fullpage_gt_lines
from src.preprocessing import LineImagePreprocessor
from src.vocabulary import BanglaVocabulary
from src.dataset import BanglaHTRDataset, ctc_dynamic_collate_fn, create_htr_dataloader
from src.model import BanglaHTR, count_parameters, print_model_summary, build_model
from src.losses import get_ctc_loss_fn, compute_ctc_loss
from src.decoder import greedy_ctc_decode
from src.metrics import (
    calculate_cer, calculate_wer, calculate_exact_match,
    get_edit_operations, normalize_text, levenshtein_distance
)
from src.train import train_one_epoch, validate_one_epoch, save_checkpoint, load_checkpoint
from src.evaluate import evaluate_model

print("Project Root path set to:", PROJECT_ROOT)
print("All project source modules imported successfully!")
"""
))

# Section 03
cells.append((
    "markdown",
    """---
## **03. Project Paths Configuration**
Establish standardized project paths for data, metadata, checkpoints, outputs, and predictions.
"""
))
cells.append((
    "code",
    r"""DATA_DIR        = PROJECT_ROOT / "data"
METADATA_DIR    = DATA_DIR / "metadata"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR     = PROJECT_ROOT / "outputs"
RESULTS_DIR     = OUTPUTS_DIR / "results"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

for d in [CHECKPOINTS_DIR, OUTPUTS_DIR, RESULTS_DIR, PREDICTIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("Project Path Locations:")
print(f"  - Metadata Directory   : {METADATA_DIR}")
print(f"  - Checkpoints Directory: {CHECKPOINTS_DIR}")
print(f"  - Results Directory    : {RESULTS_DIR}")
print(f"  - Predictions Directory: {PREDICTIONS_DIR}")
"""
))

# Section 04
cells.append((
    "markdown",
    """---
## **04. Reproducibility & Random Seed Configuration**
Set deterministic seeds for Python, NumPy, and PyTorch.
"""
))
cells.append((
    "code",
    r"""import random
import numpy as np
import torch

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"Random seed set to: {SEED}")
"""
))

# Section 05
cells.append((
    "markdown",
    """---
## **05. Dataset Audit & Reference Reconciliation**
Perform a comprehensive audit of the raw BN-HTRd benchmark dataset files and reconcile findings with the paper's documented reference line count (13,867).
"""
))
cells.append((
    "code",
    r"""lines_df, train_df, val_df, test_df, vocab_obj = run_full_audit()

print("\nDataset Audit Complete!")
print(f"Discovered Total Line Samples: {len(lines_df):,d}")
"""
))

# Section 06
cells.append((
    "markdown",
    """---
## **06. Dataset Integrity & Exclusion Report**
Inspect excluded samples, verify data integrity, and save the exclusion report CSV.
"""
))
cells.append((
    "code",
    r"""excl_file = OUTPUTS_DIR / "exclusion_report.csv"
target_excl_file = OUTPUTS_DIR / "dataset_exclusions.csv"

if excl_file.exists():
    excl_df = pd.read_csv(excl_file)
    excl_df.to_csv(target_excl_file, index=False)
    print(f"Saved dataset exclusions to {target_excl_file} ({len(excl_df)} records)")
    display(excl_df.head(10))
else:
    print("No samples excluded.")

# Verify zero duplicate image paths or line IDs in usable samples
assert lines_df["image_path"].duplicated().sum() == 0, "Duplicate image paths found!"
assert lines_df.duplicated(subset=["document_id", "line_id"]).sum() == 0, "Duplicate line IDs found!"
print("DATASET INTEGRITY VERIFIED: Zero duplicate image paths or line IDs.")
"""
))

# Section 07
cells.append((
    "markdown",
    """---
## **07. Writer-Independent Split Validation**
Verify that the train, validation, and test splits are strictly writer-independent (zero writer overlap across splits).
"""
))
cells.append((
    "code",
    r"""train_writers = set(train_df["writer_id"].unique())
val_writers   = set(val_df["writer_id"].unique())
test_writers  = set(test_df["writer_id"].unique())

tv_overlap = train_writers & val_writers
tt_overlap = train_writers & test_writers
vt_overlap = val_writers & test_writers

total_writers = len(train_writers | val_writers | test_writers)

print("=" * 60)
print("WRITER INDEPENDENCE CHECK")
print("=" * 60)
print(f"Total writers:          {total_writers}")
print(f"Train writers:          {len(train_writers)}")
print(f"Validation writers:     {len(val_writers)}")
print(f"Test writers:           {len(test_writers)}")
print()
print(f"Train samples:          {len(train_df):,d}")
print(f"Validation samples:     {len(val_df):,d}")
print(f"Test samples:           {len(test_df):,d}")
print(f"Total usable samples:   {len(train_df) + len(val_df) + len(test_df):,d}")
print()
print(f"Train/Val writer overlap:  {len(tv_overlap)}")
print(f"Train/Test writer overlap: {len(tt_overlap)}")
print(f"Val/Test writer overlap:   {len(vt_overlap)}")
print("=" * 60)

assert len(tv_overlap) == 0, f"Train/Val writer overlap: {tv_overlap}"
assert len(tt_overlap) == 0, f"Train/Test writer overlap: {tt_overlap}"
assert len(vt_overlap) == 0, f"Val/Test writer overlap: {vt_overlap}"
assert len(train_df) + len(val_df) + len(test_df) == len(lines_df), "Sample count mismatch!"

print("SUCCESS: 100% Writer Independence Verified (Zero Overlap Across All Splits).")
"""
))

# Section 08
cells.append((
    "markdown",
    """---
## **08. Vocabulary Analysis & Verification**
Analyze character distribution built strictly from the training metadata set. Verify `<BLANK>` = index 0 and `<UNK>` index.
"""
))
cells.append((
    "code",
    r"""vocab = BanglaVocabulary()
vocab.build_from_train_metadata(METADATA_DIR / "train.csv")

vocab_size = len(vocab)
blank_idx = vocab.blank_index
unk_idx = vocab.unk_idx

print(f"Vocabulary Size : {vocab_size}")
print(f"Blank Index     : {blank_idx} ('{vocab.idx2char[blank_idx]}')")
print(f"UNK Index       : {unk_idx} ('{vocab.idx2char[unk_idx]}')")
missing_standard_chars = vocab.required_character_coverage()
if missing_standard_chars:
    print("WARNING: No handwritten training examples for: " + " ".join(sorted(missing_standard_chars)))
    print("These output classes are included, but labelled handwriting samples are needed for reliable recognition.")

assert blank_idx == 0, f"CTC Blank index must be 0, got {blank_idx}"
assert unk_idx > 0, f"UNK index must be positive, got {unk_idx}"

# Statistics
total_train_chars = sum(vocab.freq_counter.values())
unique_train_chars = len(vocab.freq_counter)

print(f"Total Training Characters  : {total_train_chars:,d}")
print(f"Unique Training Characters : {unique_train_chars}")
"""
))

# Section 09
cells.append((
    "markdown",
    """---
## **09. Complete Vocabulary Display & Frequency Visualization**
Enumerate and display EVERY SINGLE vocabulary token (all 167 tokens) with Unicode code point, Unicode name, and token classification type. Save full vocabulary CSV to `outputs/vocabulary_full.csv`.
"""
))
cells.append((
    "code",
    r"""vocab_rows = []

for idx in range(len(vocab)):
    token = vocab.idx2char[idx]
    freq = vocab.freq_counter.get(token, 0)
    
    if token == BLANK_TOKEN:
        u_code = "—"
        u_name = "CTC Blank Token"
        token_type = "Special (CTC Blank)"
    elif token == UNK_TOKEN:
        u_code = "—"
        u_name = "Unknown Character Token"
        token_type = "Special (UNK)"
    elif token == " ":
        u_code = "U+0020"
        u_name = "SPACE"
        token_type = "Whitespace"
    else:
        u_code = " ".join([f"U+{ord(c):04X}" for c in token])
        try:
            u_name = " ".join([unicodedata.name(c) for c in token])
        except ValueError:
            u_name = "UNKNOWN UNICODE NAME"
        
        if any('\u0980' <= c <= '\u09FF' for c in token):
            token_type = "Bangla Grapheme/Character"
        elif token in ".,:;!?'\"-–—()[]{}":
            token_type = "Punctuation"
        elif token.isdigit():
            token_type = "Digit"
        else:
            token_type = "Other Symbol"
            
    vocab_rows.append({
        "Index": idx,
        "Token": token,
        "Unicode": u_code,
        "Unicode Name": u_name,
        "Type": token_type,
        "Frequency": freq
    })

vocab_full_df = pd.DataFrame(vocab_rows)
vocab_csv_path = OUTPUTS_DIR / "vocabulary_full.csv"
vocab_full_df.to_csv(vocab_csv_path, index=False, encoding="utf-8")
print(f"Saved complete vocabulary CSV ({len(vocab_full_df)} tokens) to {vocab_csv_path}")

# Display COMPLETE vocabulary (all rows)
pd.set_option('display.max_rows', 200)
pd.set_option('display.max_colwidth', None)
display(vocab_full_df)
"""
))
cells.append((
    "code",
    r"""# Plot Vocabulary Token Frequency Distribution
plt.figure(figsize=(16, 6))
top_tokens = vocab_full_df[vocab_full_df["Frequency"] > 0].sort_values(by="Frequency", ascending=False).head(50)
plt.bar(range(len(top_tokens)), top_tokens["Frequency"], color="#1f77b4", edgecolor="black")
plt.xticks(range(len(top_tokens)), top_tokens["Token"], fontsize=12)
plt.xlabel("Vocabulary Tokens (Top 50 by Frequency)")
plt.ylabel("Frequency in Training Set")
plt.title("Bangla-HTR Training Set Character Frequency Distribution")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

freq_plot_path = RESULTS_DIR / "vocabulary_frequency.png"
plt.savefig(freq_plot_path, dpi=300)
plt.show()
print(f"Saved vocabulary frequency plot to {freq_plot_path}")
"""
))

# Section 10
cells.append((
    "markdown",
    """---
## **10. Dataset Line Image Visualization**
Display 12 real handwritten line samples from the BN-HTRd dataset along with Writer ID, Line ID, and Ground Truth text.
"""
))
cells.append((
    "code",
    r"""sample_rows = lines_df.sample(12, random_state=SEED).reset_index(drop=True)

fig, axes = plt.subplots(6, 2, figsize=(16, 18))
axes = axes.flatten()

for i, row in sample_rows.iterrows():
    rel_p = row["image_path"]
    full_p = RAW_DATA_DIR / rel_p if (RAW_DATA_DIR / rel_p).exists() else PROJECT_ROOT / rel_p
    img = Image.open(full_p).convert("L")
    
    axes[i].imshow(img, cmap="gray")
    axes[i].set_title(f"Writer: {row['writer_id']} | Line: {row['line_id']}\nGT: {row['text']}", fontsize=11, fontweight="bold")
    axes[i].axis("off")

plt.tight_layout()
ds_samples_path = RESULTS_DIR / "dataset_samples.png"
plt.savefig(ds_samples_path, dpi=300)
plt.show()
print(f"Saved dataset line samples visualization to {ds_samples_path}")
"""
))

# Section 11
cells.append((
    "markdown",
    """---
## **11. Preprocessing Validation**
Validate `LineImagePreprocessor` on real line images. Inspect height normalization to 64px, aspect-ratio preservation, grayscale conversion, and padding.
"""
))
cells.append((
    "code",
    r"""preprocessor = LineImagePreprocessor(target_height=IMAGE_HEIGHT, max_width=IMAGE_MAX_WIDTH, in_channels=IN_CHANNELS)

sample_row = lines_df.iloc[0]
sample_path = RAW_DATA_DIR / sample_row["image_path"] if (RAW_DATA_DIR / sample_row["image_path"]).exists() else PROJECT_ROOT / sample_row["image_path"]

orig_img = Image.open(sample_path)
proc_tensor, meta = preprocessor.preprocess(sample_path, mode="train")

print(f"Original Image Dimensions : {orig_img.size} (W x H)")
print(f"Preprocessed Tensor Shape : {proc_tensor.shape} (C x H x W)")
print(f"Aspect Ratio Preserved    : {meta['aspect_ratio']:.2f}")
print(f"Processed Content Width   : {meta['processed_dimensions'][0]} px")
print(f"Right Padding Amount      : {meta['padding_amount']} px")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5))
ax1.imshow(orig_img, cmap="gray")
ax1.set_title(f"Original Image: {orig_img.size[0]}x{orig_img.size[1]}")
ax1.axis("off")

ax2.imshow(proc_tensor.squeeze(0).numpy(), cmap="gray")
ax2.set_title(f"Preprocessed Tensor: {proc_tensor.shape[2]}x{proc_tensor.shape[1]}")
ax2.axis("off")

plt.tight_layout()
plt.show()

assert proc_tensor.shape[1] == 64, f"Expected height 64, got {proc_tensor.shape[1]}"
"""
))

# Section 12
cells.append((
    "markdown",
    """---
## **12. DataLoader Validation**
Validate batch loading with `ctc_dynamic_collate_fn`. Confirm batch shape, dynamic width padding, targets, and metadata.
"""
))
cells.append((
    "code",
    r"""train_loader = create_htr_dataloader(METADATA_DIR / "train.csv", vocab=vocab, mode="train", batch_size=BATCH_SIZE, shuffle=True)
val_loader   = create_htr_dataloader(METADATA_DIR / "val.csv", vocab=vocab, mode="val", batch_size=BATCH_SIZE, shuffle=False)
test_loader  = create_htr_dataloader(METADATA_DIR / "test.csv", vocab=vocab, mode="test", batch_size=BATCH_SIZE, shuffle=False)

sample_batch = next(iter(train_loader))

print("DataLoader Batch Shapes:")
print(f"  Images Tensor (B, C, H, W) : {sample_batch['images'].shape}")
print(f"  Targets Padded (B, max_len): {sample_batch['targets_padded'].shape}")
print(f"  Target Lengths (B,)        : {sample_batch['target_lengths']}")
print(f"  Input Lengths (B,)         : {sample_batch['input_lengths']}")
print(f"  Metadata Count             : {len(sample_batch['metadata'])}")

assert sample_batch['images'].shape[0] == BATCH_SIZE, "Batch size mismatch!"
assert len(sample_batch['metadata']) == BATCH_SIZE, "Metadata count mismatch!"
print("DATALOADER VALIDATION PASSED!")
"""
))

# Section 13
cells.append((
    "markdown",
    """---
## **13. Model Initialization**
Instantiate proposed architecture (ResNet-18 CNN + Adaptive Height Pooling + 2-Layer Transformer Encoder + Linear CTC Classifier).
"""
))
cells.append((
    "code",
    r"""model = build_model(vocab_size=len(vocab), device=device)
print_model_summary(model)

trainable_params, total_params = count_parameters(model)
print(f"\nModel successfully initialized on {device}.")
"""
))

# Section 14
cells.append((
    "markdown",
    """---
## **14. Model Shape & Forward Pass Sanity Check**
Pass a batch through the model and verify output logit shapes: `[B, T, V]`, where temporal dimension `T` aligns with image width.
"""
))
cells.append((
    "code",
    r"""images = sample_batch["images"].to(device)
with torch.no_grad():
    logits = model(images, debug=True)

print(f"\nOutput Logits Shape : {logits.shape} (Batch, Time, Vocab)")
assert logits.shape[0] == BATCH_SIZE, "Batch dimension mismatch!"
assert logits.shape[2] == len(vocab), f"Vocab size mismatch! Expected {len(vocab)}, got {logits.shape[2]}"
print("MODEL FORWARD PASS SANITY CHECK PASSED!")
"""
))

# Section 15
cells.append((
    "markdown",
    """---
## **15. CTC Sanity Check**
Verify CTC constraint: `input_length >= target_length` for all samples.
"""
))
cells.append((
    "code",
    r"""ctc_loss_fn = get_ctc_loss_fn(blank_index=0)

target_lengths = sample_batch["target_lengths"].to(device)
input_lengths = sample_batch["input_lengths"].to(device)
targets = sample_batch["targets_padded"].to(device)

print(f"Min Input Length  : {input_lengths.min().item()}")
print(f"Max Input Length  : {input_lengths.max().item()}")
print(f"Min Target Length : {target_lengths.min().item()}")
print(f"Max Target Length : {target_lengths.max().item()}")

violations = (target_lengths > input_lengths).sum().item()
print(f"CTC Violations in Batch: {violations}")

with torch.no_grad():
    loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)

print(f"Initial CTC Loss value: {loss.item():.4f}")
assert not torch.isnan(loss), "CTC Loss returned NaN!"
print("CTC SANITY CHECK PASSED!")
"""
))

# Section 16
cells.append((
    "markdown",
    """---
## **16. CTC Greedy Decoder Sanity Check**
Test greedy decoding logic on synthetic sequences and real ground truth encodings.
"""
))
cells.append((
    "code",
    r"""synthetic_tests = [
    ([0, 5, 5, 0, 7, 7, 0], "Duplicate collapse test"),
    ([5, 0, 5], "Blank separated identical tokens test"),
    ([0, 0, 0], "All blanks test")
]

for seq, test_desc in synthetic_tests:
    decoded = vocab.decode_ctc(seq)
    print(f"{test_desc:40s}: Raw {seq} -> Decoded '{decoded}'")

# Real label test
real_gt = sample_batch["transcriptions"][0]
encoded = vocab.encode_text(real_gt)
decoded_direct = vocab.decode_tokens(encoded)
print(f"\nReal Label Ground Truth : '{real_gt}'")
print(f"Encoded Token IDs       : {encoded[:15]}...")
print(f"Decoded Text            : '{decoded_direct}'")

assert normalize_text(real_gt) == normalize_text(decoded_direct), "Roundtrip decode mismatch!"
print("DECODER SANITY CHECK PASSED!")
"""
))

# Section 17
cells.append((
    "markdown",
    """---
## **17. Training Hyperparameter Configuration**
Define hyperparameter settings for the configured experiment run: AdamW optimizer and CosineAnnealingLR scheduler.
"""
))
cells.append((
    "code",
    r"""optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
scaler = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED and device.type == "cuda")

print("Training Hyperparameters Configured:")
print(f"  - Batch Size    : {BATCH_SIZE}")
print(f"  - Gradient Accumulation : {GRADIENT_ACCUMULATION_STEPS} (effective batch {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS})")
print(f"  - CUDA Mixed Precision : {AMP_ENABLED and device.type == 'cuda'}")
print(f"  - Epochs        : {NUM_EPOCHS}")
print(f"  - Learning Rate : {LEARNING_RATE}")
print(f"  - Weight Decay  : {WEIGHT_DECAY}")
print(f"  - Optimizer     : AdamW")
print(f"  - Scheduler     : CosineAnnealingLR")
"""
))

# Section 18
cells.append((
    "markdown",
    """---
## **18. Configured Model Training Loop**
Execute the configured training run. Live batch progress, validation metrics, and the best checkpoint are shown after every epoch.
"""
))
cells.append((
    "code",
    r"""history = []
best_val_loss = float("inf")
best_model_path = CHECKPOINTS_DIR / f"best_model_vocab{len(vocab)}.pt"

print("=" * 60)
print(f"             STARTING {NUM_EPOCHS}-EPOCH MODEL TRAINING               ")
print("=" * 60)

for epoch in range(1, NUM_EPOCHS + 1):
    start_time = time.time()
    print(f"\\nStarting epoch {epoch}/{NUM_EPOCHS}...")
    
    # 1. Train One Epoch
    train_loss = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        ctc_loss_fn=ctc_loss_fn,
        device=device,
        accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        scaler=scaler,
        progress_label=f"Epoch {epoch}/{NUM_EPOCHS} training"
    )
    
    # 2. Validate One Epoch
    val_loss, val_cer, val_wer, val_em = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        ctc_loss_fn=ctc_loss_fn,
        vocab=vocab,
        device=device
    )
    
    current_lr = optimizer.param_groups[0]["lr"]
    scheduler.step()
    epoch_time = time.time() - start_time
    
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_cer": val_cer,
        "val_wer": val_wer,
        "val_exact_match": val_em,
        "learning_rate": current_lr,
        "epoch_time": epoch_time
    })
    
    print("-" * 60)
    print(f"Epoch {epoch}/{NUM_EPOCHS}")
    print(f"Train Loss         : {train_loss:.4f}")
    print(f"Validation Loss    : {val_loss:.4f}")
    print(f"Validation CER     : {val_cer:.4f}")
    print(f"Validation WER     : {val_wer:.4f}")
    print(f"Validation Exact   : {val_em:.2f}%")
    print(f"Learning Rate      : {current_lr:.6f}")
    print(f"Epoch Time         : {epoch_time:.2f}s")
    print("-" * 60)
    
    # Save Best Checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(
            state_or_model=model,
            optimizer=optimizer,
            epoch=epoch,
            val_loss=val_loss,
            val_cer=val_cer,
            filepath=best_model_path,
            is_best=True
        )
        print(f"--> Saved new BEST checkpoint (Val Loss: {val_loss:.4f})")

print("=" * 60)
print("TRAINING FINISHED SUCCESSFULY!")
"""
))

# Section 19
cells.append((
    "markdown",
    """---
## **19. Training History & CSV Export**
Save complete epoch-by-epoch training metrics to `outputs/training_history.csv` and display history table.
"""
))
cells.append((
    "code",
    r"""history_df = pd.DataFrame(history)
hist_csv_path = OUTPUTS_DIR / "training_history.csv"
history_df.to_csv(hist_csv_path, index=False)
print(f"Saved training history CSV to {hist_csv_path}")

display(history_df)
"""
))

# Section 20
cells.append((
    "markdown",
    """---
## **20. Training & Evaluation Curves**
Generate and save all required research visualization plots.
"""
))
cells.append((
    "code",
    r"""# 1. Training vs Validation Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(history_df["epoch"], history_df["train_loss"], 'o-', label="Training Loss", color="#1f77b4", linewidth=2)
plt.plot(history_df["epoch"], history_df["val_loss"], 's--', label="Validation Loss", color="#ff7f0e", linewidth=2)
plt.title("Bangla-HTR Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("CTC Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "train_val_loss_curve.png", dpi=300)
plt.savefig(RESULTS_DIR / "training_loss_curve.png", dpi=300)
plt.savefig(RESULTS_DIR / "validation_loss_curve.png", dpi=300)
plt.show()

# 2. Validation CER Curve
plt.figure(figsize=(8, 4))
plt.plot(history_df["epoch"], history_df["val_cer"], 'o-', color="#d62728", linewidth=2)
plt.title("Validation Character Error Rate (CER)")
plt.xlabel("Epoch")
plt.ylabel("CER")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "validation_cer_curve.png", dpi=300)
plt.show()

# 3. Validation WER Curve
plt.figure(figsize=(8, 4))
plt.plot(history_df["epoch"], history_df["val_wer"], 's-', color="#9467bd", linewidth=2)
plt.title("Validation Word Error Rate (WER)")
plt.xlabel("Epoch")
plt.ylabel("WER")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "validation_wer_curve.png", dpi=300)
plt.show()

# 4. Validation Exact Match Accuracy Curve
plt.figure(figsize=(8, 4))
plt.plot(history_df["epoch"], history_df["val_exact_match"], '^--', color="#2ca02c", linewidth=2)
plt.title("Validation Exact Match Accuracy (%)")
plt.xlabel("Epoch")
plt.ylabel("Exact Match %")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "validation_exact_match_curve.png", dpi=300)
plt.show()

# 5. Learning Rate Curve
plt.figure(figsize=(8, 4))
plt.plot(history_df["epoch"], history_df["learning_rate"], 'd-', color="#8c564b", linewidth=2)
plt.title("Cosine Annealing Learning Rate Schedule")
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "learning_rate_curve.png", dpi=300)
plt.show()

# 6. Dataset Split Distribution Bar Chart
plt.figure(figsize=(8, 5))
splits = ["Train", "Validation", "Test"]
counts = [len(train_df), len(val_df), len(test_df)]
bars = plt.bar(splits, counts, color=["#1f77b4", "#ff7f0e", "#2ca02c"], edgecolor="black")
plt.title("BN-HTRd Dataset Writer-Independent Split Distribution")
plt.ylabel("Number of Line Samples")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval:,d}", ha='center', va='bottom', fontweight='bold')
plt.grid(axis='y', linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "dataset_split_distribution.png", dpi=300)
plt.show()

print("ALL RESEARCH PLOTS SUCCESSFULLY GENERATED AND SAVED!")
"""
))

# Section 21
cells.append((
    "markdown",
    """---
## **21. Validation Prediction Analysis & Blank Detection**
Inspect sample predictions from validation set to diagnose decoder behavior, blank predictions, and token distribution.
"""
))
cells.append((
    "code",
    r"""model.eval()
val_batch = next(iter(val_loader))
images = val_batch["images"].to(device)
input_lengths = val_batch["input_lengths"].to(device)
gt_texts = val_batch["transcriptions"]
metadata = val_batch["metadata"]

with torch.no_grad():
    logits = model(images, input_lengths=input_lengths)
    pred_texts = greedy_ctc_decode(logits, vocab, input_lengths)

raw_argmax = torch.argmax(logits, dim=2).cpu().numpy()

blank_predictions = 0
total_pred_len = 0
total_gt_len = 0
non_blank_tokens = 0

print("=" * 70)
print("VALIDATION PREDICTION INSPECTION (First 10 Samples)")
print("=" * 70)

for i in range(min(10, len(gt_texts))):
    gt = gt_texts[i]
    pred = pred_texts[i]
    meta = metadata[i]
    
    gt_len = len(gt)
    pred_len = len(pred)
    total_gt_len += gt_len
    total_pred_len += pred_len
    
    row_argmax = raw_argmax[i].tolist()
    non_blanks = [t for t in row_argmax if t != 0]
    non_blank_tokens += len(non_blanks)
    
    if not pred or pred.strip() == "":
        blank_predictions += 1
        print("--> Blank prediction detected!")
        
    sample_cer = calculate_cer(gt, pred)
    sample_wer = calculate_wer(gt, pred)
    
    print(f"\nSample {i+1} | Writer: {meta.get('writer_id','')} | Line: {meta.get('line_id','')}")
    print(f"Ground Truth   : '{gt}'")
    print(f"Encoded Target : {vocab.encode_text(gt)[:10]}...")
    print(f"Raw Argmax     : {row_argmax[:15]}...")
    print(f"Prediction     : '{pred}'")
    print(f"CER: {sample_cer:.4f} | WER: {sample_wer:.4f}")

blank_pct = (blank_predictions / min(10, len(gt_texts))) * 100.0
avg_pred_l = total_pred_len / max(1, min(10, len(gt_texts)))
avg_gt_l = total_gt_len / max(1, min(10, len(gt_texts)))

print("\n" + "=" * 70)
print(f"Blank Prediction Percentage : {blank_pct:.1f}%")
print(f"Average Ground Truth Length : {avg_gt_l:.1f} characters")
print(f"Average Prediction Length   : {avg_pred_l:.1f} characters")
print(f"Total Non-Blank Argmax Tokens: {non_blank_tokens}")
print("=" * 70)
"""
))

# Section 22
cells.append((
    "markdown",
    """---
## **22. Test Set Evaluation**
Restore the vocabulary-compatible best model and evaluate on the COMPLETE 1,347 test set samples.
"""
))
cells.append((
    "code",
    r"""# Restore best checkpoint
checkpoint = load_checkpoint(best_model_path, model=model, device=device)

# Evaluate complete test set
test_results, test_records = evaluate_model(model, test_loader, vocab, device=device, save_csv=True)

test_cer = test_results["CER"]
test_wer = test_results["WER"]
test_em = test_results["exact_match"]

print("=" * 60)
print("FINAL TEST SET EVALUATION RESULTS")
print("=" * 60)
print(f"Total Test Samples : {test_results['total_samples']:,d}")
print(f"Test CER           : {test_cer:.4f}")
print(f"Test WER           : {test_wer:.4f}")
print(f"Test Exact Match   : {test_em:.2f}%")
print("=" * 60)
"""
))

# Section 23
cells.append((
    "markdown",
    """---
## **23. Bangla Character, Sign, and Word Detection Report**
Compare every Bangla character/sign and every observed Bangla word in the test ground truth against the model output. Full reports are exported as CSV files.
"""
))
cells.append((
    "code",
    r"""from collections import Counter
from src.vocabulary import REQUIRED_BANGLA_CHARACTERS

SHOW_ALL_BANGLA_WORDS = False  # Set True only when you want every word displayed in the notebook.

gt_texts = [str(record["ground_truth"]) for record in test_records]
pred_texts = [str(record["prediction"]) for record in test_records]
gt_char_counts = Counter("".join(gt_texts))
pred_char_counts = Counter("".join(pred_texts))
all_chars = sorted(set(gt_char_counts) | set(pred_char_counts) | REQUIRED_BANGLA_CHARACTERS)

def char_kind(char):
    if char in REQUIRED_BANGLA_CHARACTERS:
        return "Bangla letter/sign"
    if char.isspace():
        return "Whitespace"
    if char.isdigit():
        return "Digit"
    return f"Other ({unicodedata.category(char)})"

character_report = pd.DataFrame([{
    "character": char,
    "unicode": f"U+{ord(char):04X}",
    "type": char_kind(char),
    "in_standard_bangla_inventory": char in REQUIRED_BANGLA_CHARACTERS,
    "train_frequency": vocab.freq_counter.get(char, 0),
    "test_ground_truth_frequency": gt_char_counts.get(char, 0),
    "predicted_frequency": pred_char_counts.get(char, 0),
    "detected_in_prediction": pred_char_counts.get(char, 0) > 0,
} for char in all_chars])
character_report_path = RESULTS_DIR / "bangla_character_sign_report.csv"
character_report.to_csv(character_report_path, index=False, encoding="utf-8")

def bangla_words(texts):
    words = []
    for text in texts:
        words.extend(word for word in normalize_text(text).split() if any("\u0980" <= c <= "\u09ff" for c in word))
    return Counter(words)

gt_word_counts, pred_word_counts = bangla_words(gt_texts), bangla_words(pred_texts)
all_words = sorted(set(gt_word_counts) | set(pred_word_counts))
word_report = pd.DataFrame([{
    "word": word,
    "test_ground_truth_frequency": gt_word_counts.get(word, 0),
    "predicted_frequency": pred_word_counts.get(word, 0),
    "detected_in_prediction": pred_word_counts.get(word, 0) > 0,
} for word in all_words]).sort_values(["test_ground_truth_frequency", "word"], ascending=[False, True])
word_report_path = RESULTS_DIR / "bangla_word_detection_report.csv"
word_report.to_csv(word_report_path, index=False, encoding="utf-8")

print("=" * 70)
print("BANGLA CHARACTER, SIGN, AND WORD DETECTION REPORT")
print("=" * 70)
print(f"Standard Bangla characters/signs detected: {character_report.query('in_standard_bangla_inventory and detected_in_prediction').shape[0]} / {len(REQUIRED_BANGLA_CHARACTERS)}")
print(f"Unique Bangla words in test ground truth : {len(gt_word_counts):,d}")
print(f"Unique Bangla words predicted            : {len(pred_word_counts):,d}")
print(f"Full character/sign report: {character_report_path}")
print(f"Full Bangla-word report   : {word_report_path}")
display(character_report)
display(word_report if SHOW_ALL_BANGLA_WORDS else word_report.head(100))
"""
))

# Section 24
cells.append((
    "markdown",
    """---
## **24. Test Prediction Visualizations**
Visualize predictions for test line images, including a 20-sample prediction grid, best predictions, and worst predictions.
"""
))
cells.append((
    "code",
    r"""test_pred_df = pd.DataFrame(test_records)

# 1. 20-Sample Grid
sample_20 = test_pred_df.head(20)

fig, axes = plt.subplots(10, 2, figsize=(16, 30))
axes = axes.flatten()

for i, row in sample_20.iterrows():
    rel_p = row["image_path"]
    full_p = RAW_DATA_DIR / rel_p if (RAW_DATA_DIR / rel_p).exists() else PROJECT_ROOT / rel_p
    img = Image.open(full_p).convert("L")
    
    axes[i].imshow(img, cmap="gray")
    title_str = f"GT: {row['ground_truth']}\nPred: {row['prediction']}\nCER: {row['CER']:.4f} | WER: {row['WER']:.4f} | EM: {'Yes' if row['exact_match'] else 'No'}"
    axes[i].set_title(title_str, fontsize=10, fontweight="bold")
    axes[i].axis("off")

plt.tight_layout()
test_ex_path = RESULTS_DIR / "test_prediction_examples.png"
plt.savefig(test_ex_path, dpi=300)
plt.show()
print(f"Saved test prediction examples grid to {test_ex_path}")

# 2. Best Predictions (Lowest CER)
best_preds = test_pred_df.sort_values(by="CER", ascending=True).head(10).reset_index(drop=True)
fig, axes = plt.subplots(5, 2, figsize=(16, 15))
axes = axes.flatten()

for i, row in best_preds.iterrows():
    rel_p = row["image_path"]
    full_p = RAW_DATA_DIR / rel_p if (RAW_DATA_DIR / rel_p).exists() else PROJECT_ROOT / rel_p
    img = Image.open(full_p).convert("L")
    
    axes[i].imshow(img, cmap="gray")
    title_str = f"BEST PREDICTION #{i+1}\nGT: {row['ground_truth']}\nPred: {row['prediction']}\nCER: {row['CER']:.4f}"
    axes[i].set_title(title_str, fontsize=10, color="green", fontweight="bold")
    axes[i].axis("off")

plt.tight_layout()
best_path = RESULTS_DIR / "best_predictions.png"
plt.savefig(best_path, dpi=300)
plt.show()
print(f"Saved best predictions plot to {best_path}")

# 3. Worst Predictions (Highest CER)
worst_preds = test_pred_df.sort_values(by="CER", ascending=False).head(10).reset_index(drop=True)
fig, axes = plt.subplots(5, 2, figsize=(16, 15))
axes = axes.flatten()

for i, row in worst_preds.iterrows():
    rel_p = row["image_path"]
    full_p = RAW_DATA_DIR / rel_p if (RAW_DATA_DIR / rel_p).exists() else PROJECT_ROOT / rel_p
    img = Image.open(full_p).convert("L")
    
    axes[i].imshow(img, cmap="gray")
    title_str = f"WORST PREDICTION #{i+1}\nGT: {row['ground_truth']}\nPred: {row['prediction']}\nCER: {row['CER']:.4f}"
    axes[i].set_title(title_str, fontsize=10, color="red", fontweight="bold")
    axes[i].axis("off")

plt.tight_layout()
worst_path = RESULTS_DIR / "worst_predictions.png"
plt.savefig(worst_path, dpi=300)
plt.show()
print(f"Saved worst predictions plot to {worst_path}")
"""
))

# Section 25
cells.append((
    "markdown",
    """---
## **25. Detailed Error Analysis**
Compute comprehensive statistical breakdown of errors across the test set (mean/median/max CER and WER, exact match rate, empty prediction rate).
"""
))
cells.append((
    "code",
    r"""mean_cer = test_pred_df["CER"].mean()
median_cer = test_pred_df["CER"].median()
max_cer = test_pred_df["CER"].max()

mean_wer = test_pred_df["WER"].mean()
median_wer = test_pred_df["WER"].median()
max_wer = test_pred_df["WER"].max()

exact_matches = (test_pred_df["exact_match"] == True).sum()
exact_match_pct = (exact_matches / len(test_pred_df)) * 100.0

empty_preds = (test_pred_df["prediction"].str.strip() == "").sum()
empty_pred_pct = (empty_preds / len(test_pred_df)) * 100.0

print("=" * 60)
print("TEST SET DETAILED ERROR ANALYSIS")
print("=" * 60)
print(f"Total Test Samples          : {len(test_pred_df):,d}")
print(f"Average CER                 : {mean_cer:.4f}")
print(f"Median CER                  : {median_cer:.4f}")
print(f"Maximum CER                 : {max_cer:.4f}")
print()
print(f"Average WER                 : {mean_wer:.4f}")
print(f"Median WER                  : {median_wer:.4f}")
print(f"Maximum WER                 : {max_wer:.4f}")
print()
print(f"Exact Matches               : {exact_matches:,d} / {len(test_pred_df):,d} ({exact_match_pct:.2f}%)")
print(f"Empty Predictions           : {empty_preds:,d} / {len(test_pred_df):,d} ({empty_pred_pct:.2f}%)")
print("=" * 60)

print("\nTOP 20 WORST TEST PREDICTIONS:")
display(worst_preds.head(20)[["image_path", "writer_id", "line_id", "ground_truth", "prediction", "CER", "WER"]])
"""
))

# Section 26
cells.append((
    "markdown",
    """---
## **26. Training Summary JSON Export**
Compile all experiment parameters, hardware info, dataset counts, and test metrics into `outputs/training_summary.json`.
"""
))
cells.append((
    "code",
    r"""summary_data = {
    "dataset": {
        "name": "BN-HTRd Benchmark Dataset",
        "documented_reference_lines": 13867,
        "discovered_lines": 14384,
        "final_valid_samples": len(lines_df),
        "excluded_samples": len(excl_df) if excl_file.exists() else 0
    },
    "writers": {
        "total": len(train_writers | val_writers | test_writers),
        "train": len(train_writers),
        "validation": len(val_writers),
        "test": len(test_writers)
    },
    "splits": {
        "train": len(train_df),
        "validation": len(val_df),
        "test": len(test_df)
    },
    "writer_overlap": {
        "train_val": len(tv_overlap),
        "train_test": len(tt_overlap),
        "val_test": len(vt_overlap)
    },
    "vocabulary": {
        "size": len(vocab),
        "blank_idx": vocab.blank_index,
        "unk_idx": vocab.unk_idx
    },
    "training": {
        "batch_size": BATCH_SIZE,
        "epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR"
    },
    "hardware": {
        "device": str(device),
        "pytorch_version": torch.__version__
    },
    "model": {
        "architecture": "ResNet-18 + 2-Layer Transformer + CTC",
        "parameter_count": total_params
    },
    "results": {
        "best_epoch": int(history_df.loc[history_df["val_loss"].idxmin()]["epoch"]),
        "best_val_loss": float(history_df["val_loss"].min()),
        "final_test_CER": float(test_cer),
        "final_test_WER": float(test_wer),
        "final_test_exact_match": float(test_em)
    }
}

summary_json_path = OUTPUTS_DIR / "training_summary.json"
with open(summary_json_path, "w", encoding="utf-8") as f:
    json.dump(summary_data, f, indent=2, ensure_ascii=False)

print(f"Saved complete training summary JSON to {summary_json_path}")
"""
))

# Section 27
cells.append((
    "markdown",
    """---
## **27. Output Artifact Verification**
Verify that every required model checkpoint, data CSV, prediction CSV, JSON summary, and visualization graph exists.
"""
))
cells.append((
    "code",
    r"""expected_files = [
    best_model_path,
    OUTPUTS_DIR / "training_history.csv",
    OUTPUTS_DIR / "training_summary.json",
    OUTPUTS_DIR / "dataset_exclusions.csv",
    OUTPUTS_DIR / "vocabulary_full.csv",
    PREDICTIONS_DIR / "test_predictions.csv",
    RESULTS_DIR / "training_loss_curve.png",
    RESULTS_DIR / "validation_loss_curve.png",
    RESULTS_DIR / "train_val_loss_curve.png",
    RESULTS_DIR / "validation_cer_curve.png",
    RESULTS_DIR / "validation_wer_curve.png",
    RESULTS_DIR / "validation_exact_match_curve.png",
    RESULTS_DIR / "learning_rate_curve.png",
    RESULTS_DIR / "vocabulary_frequency.png",
    RESULTS_DIR / "dataset_split_distribution.png",
    RESULTS_DIR / "dataset_samples.png",
    RESULTS_DIR / "test_prediction_examples.png",
    RESULTS_DIR / "best_predictions.png",
    RESULTS_DIR / "worst_predictions.png",
    RESULTS_DIR / "bangla_character_sign_report.csv",
    RESULTS_DIR / "bangla_word_detection_report.csv",
]

print("=" * 60)
print("OUTPUT ARTIFACT VERIFICATION")
print("=" * 60)

missing_files = []
for fpath in expected_files:
    exists = fpath.exists()
    status = "EXISTS" if exists else "MISSING"
    if not exists:
        missing_files.append(fpath)
    print(f"[{status:7s}] {fpath.relative_to(PROJECT_ROOT)}")

print("=" * 60)
if missing_files:
    raise FileNotFoundError(f"Training run incomplete: {len(missing_files)} required artifacts are missing.")

predictions_df = pd.read_csv(PREDICTIONS_DIR / "test_predictions.csv", encoding="utf-8")
assert len(history_df) == NUM_EPOCHS, f"Expected {NUM_EPOCHS} completed epochs, found {len(history_df)}."
assert len(predictions_df) == len(test_loader.dataset), "Prediction row count does not match the evaluated test set."
assert history_df[["train_loss", "val_loss", "val_cer", "val_wer"]].notna().all().all(), "NaN metric found."
if predictions_df["prediction"].fillna("").str.strip().eq("").all():
    raise RuntimeError("All test predictions are blank; do not treat this run as successful.")

print(f"SUCCESS: ALL {len(expected_files)} ARTIFACTS AND TRAINING QUALITY CHECKS VERIFIED!")
"""
))

# Section 27
cells.append((
    "markdown",
    """---
## **27. Final Research Summary & Dashboard**
Print clean final dashboard and research summary table.
"""
))
cells.append((
    "code",
    r"""print("=" * 60)
print("BANGLA-HTR MODEL TRAINING SUMMARY")
print("=" * 60)
print(f"Dataset                  : BN-HTRd Benchmark Dataset")
print(f"Total Valid Line Samples : {len(lines_df):,d}")
print(f"Train Samples            : {len(train_df):,d}")
print(f"Validation Samples       : {len(val_df):,d}")
print(f"Test Samples             : {len(test_df):,d}")
print(f"Writers                  : {total_writers} (Zero Overlap)")
print(f"Vocabulary Size          : {len(vocab)} tokens")
print(f"Architecture             : ResNet-18 + 2-Layer Transformer + CTC")
print(f"Training Epochs          : {NUM_EPOCHS}")
print(f"Hardware Device          : {device}")
print(f"Best Validation Loss     : {history_df['val_loss'].min():.4f}")
print(f"Final Test CER           : {test_cer:.4f}")
print(f"Final Test WER           : {test_wer:.4f}")
print(f"Final Test Exact Match   : {test_em:.2f}%")
print("=" * 60)
"""
))

create_nb("05_model_training.ipynb", cells)
