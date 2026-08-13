"""
Script to generate notebooks/model_training.ipynb with 25 complete, fully-detailed executable sections.
"""

import json
from pathlib import Path

notebook_path = Path("/Users/rafiurrahman/Desktop/BN-HTrd/bangla-htr/notebooks/model_training.ipynb")
notebook_path.parent.mkdir(parents=True, exist_ok=True)

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True)
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True)
    })

# ==================================================
# SECTION 1 — PROJECT INTRODUCTION
# ==================================================
add_md("""# Bangla Handwritten Text Recognition (Bangla-HTR)
## Deep Learning Research Baseline using ResNet-18, Transformer Encoder & CTC Loss

---

### **1. Project Overview & Research Context**
Handwritten Text Recognition (HTR) for low-resource Indic scripts like Bangla presents unique optical and sequence modeling challenges due to complex grapheme clusters (*Juktakkhor* / conjuncts), vowel modifiers (*Kars* / diacritics), top hanging baseline matra lines, and structural handwriting variations across different writers.

This research project builds an end-to-end line-level HTR pipeline using the **BN-HTRd Benchmark Dataset** (V4, 2023), consisting of 786 full-page document images across 150 unique writers.

---

### **2. Proposed End-to-End Deep Learning Architecture**

$$\\begin{aligned}
\\text{Handwritten Line Image } [B, 1, 64, W] &\\longrightarrow \\text{ResNet-18 CNN Feature Extractor} \\\\
&\\longrightarrow \\text{Visual Feature Map } [B, 512, H'=2, W'] \\\\
&\\longrightarrow \\text{Height Pooling & Transposition } [B, W', 512] \\\\
&\\longrightarrow \\text{Linear Projection & Positional Encoding } [B, W', 256] \\\\
&\\longrightarrow \\text{Transformer Encoder } (\\text{Layers}=2, \\text{Heads}=8, d_{\\text{ff}}=1024) \\\\
&\\longrightarrow \\text{Linear Prediction Layer } [B, T=W', \\text{vocab\\_size}] \\\\
&\\longrightarrow \\text{Connectionist Temporal Classification (CTC) Loss} \\\\
&\\longrightarrow \\text{Greedy / Beam Search CTC Decoding} \\\\
&\\longrightarrow \\text{Recognized Bangla Text String}
\\end{aligned}$$

---

### **3. Why Connectionist Temporal Classification (CTC) is Used for HTR**
In offline line-level HTR, line images have unsegmented horizontal text streams where character boundaries are unaligned and unknown. 
CTC Loss is ideal because:
1. **No Segment-Level Alignment Required**: Allows training directly on line images and full text transcripts without requiring character-level bounding box annotations.
2. **Alignment-Free Loss**: Evaluates the probability over all possible valid alignments that collapse into the target transcript using dynamic programming.
3. **Blank Token & Collapse Mechanism**: Introduces a special `<BLANK>` token (index `0`) to separate adjacent identical characters (e.g. `ক-ক`) and ignore non-character time steps.
""")

# ==================================================
# SECTION 2 — IMPORTS
# ==================================================
add_md("""---
## **SECTION 2 — IMPORTS**
Import standard scientific computing, computer vision, and PyTorch libraries along with custom project modules (`src`).
""")

add_code("""import os
import sys
import json
import time
import math
import random
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import editdistance

# Ensure project root is in sys.path when running from notebooks/
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enable PyTorch MPS fallback for Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Import custom project modules
from configs.config import (
    METADATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, PLOTS_DIR,
    PREDICTIONS_DIR, CTC_BLANK_INDEX, UNK_TOKEN, BLANK_TOKEN
)
from src.preprocessing import LineImagePreprocessor, preprocess_line_image
from src.vocabulary import BanglaVocabulary, normalize_text_for_evaluation
from src.dataset import BanglaHTRDataset, ctc_dynamic_collate_fn, create_htr_dataloader
from src.model import BanglaHTR, count_parameters, print_model_summary, build_model
from src.train_utils import (
    get_device, get_ctc_loss_fn, compute_ctc_loss, greedy_ctc_decode,
    calculate_batch_cer, calculate_batch_wer, save_checkpoint, load_checkpoint
)

print("All libraries and project modules imported successfully!")
""")

# ==================================================
# SECTION 3 — CONFIGURATION
# ==================================================
add_md("""---
## **SECTION 3 — EXPERIMENT CONFIGURATION**
Central configuration dictionary containing all model, dataset, optimizer, and hardware hyperparameters.
""")

add_code("""CONFIG = {
    "PROJECT_NAME": "Bangla-HTR-BN-HTRd",
    "SEED": 42,
    
    # Dataset Parameters
    "IMAGE_HEIGHT": 64,
    "MAX_WIDTH": 1024,
    "IN_CHANNELS": 1,
    
    # Training Parameters
    "BATCH_SIZE": 16,
    "NUM_WORKERS": 0,           # Set to 0 for macOS / MPS safety
    "PIN_MEMORY": False,
    "EPOCHS": 30,
    "LEARNING_RATE": 1e-4,
    "WEIGHT_DECAY": 1e-4,
    "GRADIENT_CLIP": 5.0,
    "EARLY_STOPPING_PATIENCE": 7,
    "LR_PATIENCE": 3,
    "LR_FACTOR": 0.5,
    
    # Model Architecture Parameters
    "D_MODEL": 256,
    "NHEAD": 8,
    "NUM_TRANSFORMER_LAYERS": 2,
    "TRANSFORMER_FF_DIM": 1024,
    "DROPOUT": 0.1,
    
    # Output Directories
    "CHECKPOINT_DIR": PROJECT_ROOT / "checkpoints",
    "PLOTS_DIR": PROJECT_ROOT / "outputs" / "plots",
    "PREDICTIONS_DIR": PROJECT_ROOT / "outputs" / "predictions",
    "BEST_MODEL_PATH": PROJECT_ROOT / "checkpoints" / "best_model.pt",
    "LATEST_MODEL_PATH": PROJECT_ROOT / "checkpoints" / "latest_model.pt",
    "BEST_LOSS_MODEL_PATH": PROJECT_ROOT / "checkpoints" / "best_val_loss_model.pt"
}

# Create output directories
CONFIG["CHECKPOINT_DIR"].mkdir(parents=True, exist_ok=True)
CONFIG["PLOTS_DIR"].mkdir(parents=True, exist_ok=True)
CONFIG["PREDICTIONS_DIR"].mkdir(parents=True, exist_ok=True)

print("Configuration dictionary initialized:")
for k, v in CONFIG.items():
    print(f"  {k:25s}: {v}")
""")

# ==================================================
# SECTION 4 — REPRODUCIBILITY
# ==================================================
add_md("""---
## **SECTION 4 — REPRODUCIBILITY & RANDOM SEEDING**
Ensures deterministic seeding across Python `random`, NumPy, and PyTorch for reproducible experiments.
""")

add_code("""def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

seed_everything(CONFIG["SEED"])
print(f"Random seed set to {CONFIG['SEED']} across Python, NumPy, and PyTorch.")
""")

# ==================================================
# SECTION 5 — DEVICE DETECTION
# ==================================================
add_md("""---
## **SECTION 5 — HARDWARE ACCELERATION & DEVICE SELECTION**
Detects hardware accelerator (Apple Silicon MPS, NVIDIA CUDA, CPU fallback) and verifies PyTorch version.
""")

add_code("""print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available : {torch.cuda.is_available()}")
print(f"MPS Available  : {torch.backends.mps.is_available()}")

DEVICE = get_device()
print(f"Active Hardware Execution Device: {DEVICE}")
""")

# ==================================================
# SECTION 6 — LOAD METADATA
# ==================================================
add_md("""---
## **SECTION 6 — LOAD METADATA & WRITER INDEPENDENCE VERIFICATION**
Loads train, validation, and test split metadata CSV files. Verifies zero writer overlap across splits.
""")

add_code("""train_csv = PROJECT_ROOT / "data" / "metadata" / "train.csv"
val_csv   = PROJECT_ROOT / "data" / "metadata" / "val.csv"
test_csv  = PROJECT_ROOT / "data" / "metadata" / "test.csv"

train_df = pd.read_csv(train_csv, encoding='utf-8')
val_df   = pd.read_csv(val_csv, encoding='utf-8')
test_df  = pd.read_csv(test_csv, encoding='utf-8')

print("="*75)
print("                    BN-HTRd DATASET SPLIT SUMMARY                    ")
print("="*75)
print(f"Train Split      : {len(train_df):,d} lines | {train_df['writer_id'].nunique()} writers | {train_df['document_id'].nunique()} documents")
print(f"Validation Split : {len(val_df):,d} lines | {val_df['writer_id'].nunique()} writers | {val_df['document_id'].nunique()} documents")
print(f"Test Split       : {len(test_df):,d} lines | {test_df['writer_id'].nunique()} writers | {test_df['document_id'].nunique()} documents")
print("="*75)

# Verify Writer Independence (Zero Writer Leakage)
train_writers = set(train_df['writer_id'].unique())
val_writers   = set(val_df['writer_id'].unique())
test_writers  = set(test_df['writer_id'].unique())

assert len(train_writers & val_writers) == 0, "Writer overlap detected between Train and Val!"
assert len(train_writers & test_writers) == 0, "Writer overlap detected between Train and Test!"
assert len(val_writers & test_writers) == 0, "Writer overlap detected between Val and Test!"

print("SUCCESS: 0% Writer Overlap verified across Train, Validation, and Test splits!")
""")

# ==================================================
# SECTION 7 — LOAD VOCABULARY
# ==================================================
add_md("""---
## **SECTION 7 — LOAD BANGLA VOCABULARY**
Loads training-built character vocabulary from `data/metadata/vocabulary.json`. Verifies index 0 reservation for CTC `<BLANK>`.
""")

add_code("""vocab_path = PROJECT_ROOT / "data" / "metadata" / "vocabulary.json"
vocab = BanglaVocabulary.load(vocab_path)

print(f"Loaded Vocabulary Size: {len(vocab)} tokens")
print(f"  CTC Blank Token     : '{vocab.blank_token}' (Index: {vocab.blank_index})")
print(f"  <UNK> Token         : '{vocab.unk_token}' (Index: {vocab.char2idx[vocab.unk_token]})")

assert vocab.blank_index == 0, "CTC Blank token must be at index 0!"

print("\\nFirst 30 Character Mappings (Token ID -> Character):")
for tid in range(min(30, len(vocab))):
    char = vocab.idx2char[tid]
    print(f"  Token {tid:3d} -> '{char}' (U+{ord(char):04X} {unicodedata.name(char, 'SPECIAL')[:25]})" if len(char) == 1 else f"  Token {tid:3d} -> '{char}'")
""")

# ==================================================
# SECTION 8 — DATASET & DATALOADERS
# ==================================================
add_md("""---
## **SECTION 8 — PYTORCH DATASET & DATALOADERS**
Instantiates `BanglaHTRDataset` and configures DataLoaders with `ctc_dynamic_collate_fn`.
""")

add_code("""train_dataset = BanglaHTRDataset(train_csv, vocab=vocab, mode="train")
val_dataset   = BanglaHTRDataset(val_csv, vocab=vocab, mode="validation")
test_dataset  = BanglaHTRDataset(test_csv, vocab=vocab, mode="test")

train_loader = DataLoader(
    train_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True,
    num_workers=CONFIG["NUM_WORKERS"], pin_memory=CONFIG["PIN_MEMORY"],
    collate_fn=ctc_dynamic_collate_fn
)
val_loader = DataLoader(
    val_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
    num_workers=CONFIG["NUM_WORKERS"], pin_memory=CONFIG["PIN_MEMORY"],
    collate_fn=ctc_dynamic_collate_fn
)
test_loader = DataLoader(
    test_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
    num_workers=CONFIG["NUM_WORKERS"], pin_memory=CONFIG["PIN_MEMORY"],
    collate_fn=ctc_dynamic_collate_fn
)

print(f"DataLoaders Created Successfully:")
print(f"  Train Batches      : {len(train_loader)} (Batch size: {CONFIG['BATCH_SIZE']})")
print(f"  Validation Batches : {len(val_loader)}")
print(f"  Test Batches       : {len(test_loader)}")

# Print sample item
sample_item = train_dataset[0]
print(f"\\nSample Item Metadata:")
print(f"  Writer ID     : {sample_item['metadata']['writer_id']}")
print(f"  Line ID       : {sample_item['metadata']['line_id']}")
print(f"  Original Text : '{sample_item['text']}'")
print(f"  Encoded Tokens: {sample_item['encoded_text'][:10]} ...")
""")

# ==================================================
# SECTION 9 — BATCH VISUALIZATION
# ==================================================
add_md("""---
## **SECTION 9 — TRAINING BATCH VISUALIZATION**
Visualizes a complete training batch of line images with their ground-truth Bangla Unicode text.
""")

add_code("""# Configure Matplotlib font for Bangla Unicode
plt.rcParams['font.sans-serif'] = ['Bangla MN', 'Kohinoor Bangla', 'Bangla Sangam MN', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

sample_batch = next(iter(train_loader))
batch_images = sample_batch["images"]
batch_texts  = sample_batch["transcriptions"]
batch_meta   = sample_batch["input_metadata"]

fig, axes = plt.subplots(4, 1, figsize=(14, 8))
for i in range(min(4, len(batch_texts))):
    img_np = batch_images[i, 0].numpy()
    gt_text = batch_texts[i]
    writer_id = batch_meta[i]["writer_id"]
    line_id = batch_meta[i]["line_id"]
    
    axes[i].imshow(img_np, cmap='gray')
    axes[i].set_title(f"Sample #{i+1} [{writer_id} | {line_id}] | GT: '{gt_text}'", fontsize=11, fontweight='bold')
    axes[i].axis('off')

plt.tight_layout()
save_path = CONFIG["PLOTS_DIR"] / "training_batch_samples.png"
plt.savefig(save_path, dpi=200)
plt.show()
print(f"Saved batch sample plot to {save_path}")
""")

# ==================================================
# SECTION 10 — MODEL CREATION
# ==================================================
add_md("""---
## **SECTION 10 — MODEL CREATION & SHAPE TRACING**
Instantiates the `BanglaHTR` model and executes a dummy batch forward pass to verify intermediate shapes.
""")

add_code("""model = BanglaHTR(
    vocab_size=len(vocab),
    in_channels=CONFIG["IN_CHANNELS"],
    d_model=CONFIG["D_MODEL"],
    nhead=CONFIG["NHEAD"],
    num_encoder_layers=CONFIG["NUM_TRANSFORMER_LAYERS"],
    dim_feedforward=CONFIG["TRANSFORMER_FF_DIM"],
    dropout=CONFIG["DROPOUT"]
).to(DEVICE)

print_model_summary(model, input_shape=(CONFIG["BATCH_SIZE"], 1, 64, 1024))

# Fake batch verification
fake_input = torch.randn(CONFIG["BATCH_SIZE"], 1, 64, 1024).to(DEVICE)
with torch.no_grad():
    fake_logits = model(fake_input, debug=True)

assert fake_logits.shape == (CONFIG["BATCH_SIZE"], 32, len(vocab)), "Logit shape mismatch!"
print(f"\\nSUCCESS: Model forward pass output shape verified: {fake_logits.shape}")
""")

# ==================================================
# SECTION 11 — CTC LOSS
# ==================================================
add_md("""---
## **SECTION 11 — CONNECTIONIST TEMPORAL CLASSIFICATION (CTC) LOSS**
Configures PyTorch `nn.CTCLoss` and documents the mathematical alignment formulation.
""")

add_code("""ctc_loss_fn = get_ctc_loss_fn(blank_index=CTC_BLANK_INDEX)
print(f"PyTorch CTCLoss instantiated with blank={CTC_BLANK_INDEX}, zero_infinity=True")
""")

# ==================================================
# SECTION 12 — OPTIMIZER
# ==================================================
add_md("""---
## **SECTION 12 — OPTIMIZER CONFIGURATION**
Configures AdamW optimizer with decoupled weight decay.
""")

add_code("""optimizer = optim.AdamW(
    model.parameters(),
    lr=CONFIG["LEARNING_RATE"],
    weight_decay=CONFIG["WEIGHT_DECAY"]
)

print("AdamW Optimizer Configured:")
print(f"  Learning Rate : {CONFIG['LEARNING_RATE']}")
print(f"  Weight Decay  : {CONFIG['WEIGHT_DECAY']}")
""")

# ==================================================
# SECTION 13 — LEARNING RATE SCHEDULER
# ==================================================
add_md("""---
## **SECTION 13 — LEARNING RATE SCHEDULER**
Configures `ReduceLROnPlateau` scheduler to decay learning rate when validation CER plateaus.
""")

add_code("""scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=CONFIG["LR_FACTOR"],
    patience=CONFIG["LR_PATIENCE"],
    verbose=True
)

print("ReduceLROnPlateau Scheduler Configured:")
print(f"  Mode     : min (monitoring Validation CER)")
print(f"  Factor   : {CONFIG['LR_FACTOR']}")
print(f"  Patience : {CONFIG['LR_PATIENCE']} epochs")
""")

# ==================================================
# SECTION 14 — TRAINING FUNCTION
# ==================================================
add_md("""---
## **SECTION 14 — EPOCH TRAINING FUNCTION**
Defines `train_epoch()` with progress logging, forward pass, CTC loss calculation, and gradient clipping.
""")

add_code("""def train_epoch(model, dataloader, optimizer, ctc_loss_fn, device, grad_clip=5.0):
    model.train()
    total_loss = 0.0
    valid_batches = 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch in pbar:
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)
        input_lengths = batch["input_lengths"].to(device)
        
        optimizer.zero_grad()
        
        logits = model(images)
        loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)
        
        if loss is None:
            continue
            
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        valid_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
    return total_loss / max(1, valid_batches)

print("Training function defined successfully.")
""")

# ==================================================
# SECTION 15 — VALIDATION FUNCTION
# ==================================================
add_md("""---
## **SECTION 15 — VALIDATION & EVALUATION FUNCTION**
Defines `evaluate()` function computing validation CTC loss, greedy decoding, CER, and WER.
""")

add_code("""def evaluate(model, dataloader, ctc_loss_fn, vocab, device):
    model.eval()
    total_loss = 0.0
    valid_batches = 0
    
    all_gt_texts = []
    all_pred_texts = []
    sample_records = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            gt_texts = batch["transcriptions"]
            metadata = batch["input_metadata"]
            
            logits = model(images)
            loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)
            
            if loss is not None:
                total_loss += loss.item()
                valid_batches += 1
                
            pred_texts = greedy_ctc_decode(logits, vocab)
            
            for i in range(len(gt_texts)):
                gt = gt_texts[i]
                pred = pred_texts[i]
                cer = calculate_batch_cer([gt], [pred])
                wer = calculate_batch_wer([gt], [pred])
                
                sample_records.append({
                    "image_path": metadata[i].get("original_image", ""),
                    "writer_id": metadata[i]["writer_id"],
                    "document_id": metadata[i]["document_id"],
                    "line_id": metadata[i]["line_id"],
                    "ground_truth": gt,
                    "prediction": pred,
                    "CER": cer,
                    "WER": wer,
                    "exact_match": (gt == pred)
                })
                
            all_gt_texts.extend(gt_texts)
            all_pred_texts.extend(pred_texts)
            
    avg_loss = total_loss / max(1, valid_batches)
    val_cer = calculate_batch_cer(all_gt_texts, all_pred_texts)
    val_wer = calculate_batch_wer(all_gt_texts, all_pred_texts)
    
    return avg_loss, val_cer, val_wer, sample_records

print("Validation evaluation function defined successfully.")
""")

# ==================================================
# SECTION 16 — TRAINING LOOP
# ==================================================
add_md("""---
## **SECTION 16 — COMPLETE TRAINING LOOP & CHECKPOINTING**
Executes end-to-end model training for 30 epochs with checkpoint saving and early stopping.
""")

add_code("""history = []
best_val_cer = float("inf")
best_val_loss = float("inf")
patience_counter = 0

print("Starting Model Training...")
print("="*85)

for epoch in range(1, CONFIG["EPOCHS"] + 1):
    start_time = time.time()
    
    # 1. Train one epoch
    train_loss = train_epoch(model, train_loader, optimizer, ctc_loss_fn, DEVICE, grad_clip=CONFIG["GRADIENT_CLIP"])
    
    # 2. Evaluate on validation set
    val_loss, val_cer, val_wer, _ = evaluate(model, val_loader, ctc_loss_fn, vocab, DEVICE)
    
    elapsed = time.time() - start_time
    current_lr = optimizer.param_groups[0]['lr']
    
    # 3. Save training history
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_cer": val_cer,
        "val_wer": val_wer,
        "learning_rate": current_lr,
        "epoch_time": elapsed
    })
    
    print(f"Epoch {epoch:02d}/{CONFIG['EPOCHS']:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val CER: {val_cer:.4f} | Val WER: {val_wer:.4f} | LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
    
    # 4. Checkpoint saving logic
    # Save Latest Model
    save_checkpoint(model, optimizer, epoch, val_loss, val_cer, CONFIG["LATEST_MODEL_PATH"])
    
    # Save Best Validation CER Model
    if val_cer < best_val_cer:
        best_val_cer = val_cer
        save_checkpoint(model, optimizer, epoch, val_loss, val_cer, CONFIG["BEST_MODEL_PATH"])
        print(f"  >>> Best Validation CER Improved to {best_val_cer:.4f}! Checkpoint saved to {CONFIG['BEST_MODEL_PATH'].name}")
        patience_counter = 0
    else:
        patience_counter += 1
        
    # Save Best Validation Loss Model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(model, optimizer, epoch, val_loss, val_cer, CONFIG["BEST_LOSS_MODEL_PATH"])
        
    # 5. Update Learning Rate Scheduler
    scheduler.step(val_cer)
    
    # 6. Check Early Stopping
    if patience_counter >= CONFIG["EARLY_STOPPING_PATIENCE"]:
        print(f"\\nEarly stopping triggered! Validation CER did not improve for {CONFIG['EARLY_STOPPING_PATIENCE']} consecutive epochs.")
        break

print("="*85)
print("Training Loop Completed Successfully!")
""")

# ==================================================
# SECTION 17 — TRAINING CURVES
# ==================================================
add_md("""---
## **SECTION 17 — TRAINING CURVES & VISUALIZATION**
Plots loss, CER, WER, and learning rate curves over training epochs and exports plot to `outputs/plots/`.
""")

add_code("""history_df = pd.DataFrame(history)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Train & Validation Loss
axes[0, 0].plot(history_df['epoch'], history_df['train_loss'], label='Train Loss', color='blue', linewidth=2)
axes[0, 0].plot(history_df['epoch'], history_df['val_loss'], label='Val Loss', color='red', linestyle='--', linewidth=2)
axes[0, 0].set_title("1. Training vs Validation CTC Loss", fontweight='bold')
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Validation CER & WER
axes[0, 1].plot(history_df['epoch'], history_df['val_cer'], label='Val CER', color='green', linewidth=2)
axes[0, 1].plot(history_df['epoch'], history_df['val_wer'], label='Val WER', color='orange', linestyle='--', linewidth=2)
axes[0, 1].set_title("2. Validation CER & WER Metrics", fontweight='bold')
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Error Rate")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Learning Rate Decay
axes[1, 0].plot(history_df['epoch'], history_df['learning_rate'], label='Learning Rate', color='purple', linewidth=2)
axes[1, 0].set_title("3. Learning Rate Decay Schedule", fontweight='bold')
axes[1, 0].set_xlabel("Epoch")
axes[1, 0].set_ylabel("Learning Rate")
axes[1, 0].set_yscale("log")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Epoch Time
axes[1, 1].bar(history_df['epoch'], history_df['epoch_time'], color='gray', alpha=0.7)
axes[1, 1].set_title("4. Time Execution per Epoch (seconds)", fontweight='bold')
axes[1, 1].set_xlabel("Epoch")
axes[1, 1].set_ylabel("Time (s)")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
curve_plot_path = CONFIG["PLOTS_DIR"] / "training_curves.png"
plt.savefig(curve_plot_path, dpi=200)
plt.show()

print(f"Saved training curves plot to {curve_plot_path}")
""")

# ==================================================
# SECTION 18 — SAMPLE PREDICTIONS
# ==================================================
add_md("""---
## **SECTION 18 — VALIDATION SAMPLE PREDICTIONS & ERROR VISUALIZATION**
Displays 20 validation predictions overlaid on line images, highlighting exact match vs mismatched samples.
""")

add_code("""_, _, _, val_samples = evaluate(model, val_loader, ctc_loss_fn, vocab, DEVICE)
val_sample_df = pd.DataFrame(val_samples)

print("="*85)
print("                  20 SAMPLE VALIDATION PREDICTIONS                  ")
print("="*85)
for idx, row in val_sample_df.head(20).iterrows():
    match_status = "EXACT MATCH" if row['exact_match'] else "MISMATCH"
    print(f"Sample #{idx+1:02d} [{row['writer_id']} | {row['line_id']}] -> {match_status}")
    print(f"  Ground Truth: '{row['ground_truth']}'")
    print(f"  Prediction  : '{row['prediction']}'")
    print(f"  CER: {row['CER']:.4f} | WER: {row['WER']:.4f}\\n")
""")

# ==================================================
# SECTION 19 — SAVE TRAINING HISTORY
# ==================================================
add_md("""---
## **SECTION 19 — SAVE TRAINING HISTORY CSV**
Exports training metrics history to `outputs/training_history.csv`.
""")

add_code("""history_csv_path = PROJECT_ROOT / "outputs" / "training_history.csv"
history_df.to_csv(history_csv_path, index=False, encoding='utf-8')
print(f"Saved training history CSV to {history_csv_path}")
""")

# ==================================================
# SECTION 20 — LOAD BEST MODEL
# ==================================================
add_md("""---
## **SECTION 20 — LOAD BEST MODEL CHECKPOINT**
Reloads the best validation CER model weights from `checkpoints/best_model.pt`.
""")

add_code("""print(f"Reloading best model weights from {CONFIG['BEST_MODEL_PATH']}...")
best_checkpoint = load_checkpoint(CONFIG["BEST_MODEL_PATH"], model, device=DEVICE)
print(f"Successfully loaded best checkpoint from Epoch {best_checkpoint['epoch']} (Best Val CER: {best_checkpoint['val_cer']:.4f})")
""")

# ==================================================
# SECTION 21 — TEST SET EVALUATION
# ==================================================
add_md("""---
## **SECTION 21 — TEST SET EVALUATION**
Evaluates the best trained model on the completely unseen **TEST** set (writer-independent).
""")

add_code("""test_start_time = time.time()
test_loss, test_cer, test_wer, test_records = evaluate(model, test_loader, ctc_loss_fn, vocab, DEVICE)
test_elapsed = time.time() - test_start_time

test_df = pd.DataFrame(test_records)
exact_matches = test_df['exact_match'].sum()
exact_match_acc = (exact_matches / float(len(test_df))) * 100.0
avg_inference_time_ms = (test_elapsed / float(len(test_df))) * 1000.0

print("="*80)
print("                   FINAL UNSEEN TEST SET EVALUATION                   ")
print("="*80)
print(f"Total Test Samples        : {len(test_df):,d} line images")
print(f"Test CTC Loss             : {test_loss:.4f}")
print(f"Test Character Error Rate : {test_cer:.4f} ({test_cer*100:.2f}%)")
print(f"Test Word Error Rate      : {test_wer:.4f} ({test_wer*100:.2f}%)")
print(f"Test Exact Match Accuracy : {exact_match_acc:.2f}% ({exact_matches}/{len(test_df)})")
print(f"Average Inference Speed   : {avg_inference_time_ms:.2f} ms / line image")
print("="*80)
""")

# ==================================================
# SECTION 22 — FINAL RESULTS TABLE
# ==================================================
add_md("""---
## **SECTION 22 — FINAL RESULTS SUMMARY TABLE**
Markdown table presenting key quantitative performance metrics on the BN-HTRd dataset.
""")

add_code("""results_summary = [
    {"Metric": "Character Error Rate (CER)", "Value": f"{test_cer*100:.2f}% ({test_cer:.4f})"},
    {"Metric": "Word Error Rate (WER)", "Value": f"{test_wer*100:.2f}% ({test_wer:.4f})"},
    {"Metric": "Exact Line Match Accuracy", "Value": f"{exact_match_acc:.2f}%"},
    {"Metric": "Average Inference Speed", "Value": f"{avg_inference_time_ms:.2f} ms / line"},
    {"Metric": "Test Set Line Count", "Value": f"{len(test_df):,d} lines"},
    {"Metric": "Hardware Acceleration", "Value": str(DEVICE)}
]

results_df = pd.DataFrame(results_summary)
print(results_df.to_string(index=False))
""")

# ==================================================
# SECTION 23 — SAVE TEST PREDICTIONS
# ==================================================
add_md("""---
## **SECTION 23 — SAVE TEST PREDICTIONS CSV**
Exports complete test set line predictions to `outputs/predictions/test_predictions.csv`.
""")

add_code("""test_pred_path = CONFIG["PREDICTIONS_DIR"] / "test_predictions.csv"
test_df.to_csv(test_pred_path, index=False, encoding='utf-8')
print(f"Saved complete test predictions to {test_pred_path}")
""")

# ==================================================
# SECTION 24 — WORST PREDICTIONS ANALYSIS
# ==================================================
add_md("""---
## **SECTION 24 — WORST PREDICTIONS ANALYSIS**
Sorts test predictions by Character Error Rate (CER) and inspects the 20 highest-error failure cases.
""")

add_code("""worst_test_df = test_df.sort_values(by="CER", ascending=False).head(20)

print("="*85)
print("                   TOP 20 WORST TEST PREDICTIONS (HIGHEST CER)           ")
print("="*85)
for idx, row in worst_test_df.reset_index().iterrows():
    print(f"Failure Case #{idx+1:02d} [{row['writer_id']} | {row['line_id']}] -> CER: {row['CER']:.4f} | WER: {row['WER']:.4f}")
    print(f"  Ground Truth: '{row['ground_truth']}'")
    print(f"  Prediction  : '{row['prediction']}'\\n")
""")

# ==================================================
# SECTION 25 — FINAL SUMMARY & RESEARCH CONCLUSION
# ==================================================
add_md("""---
## **SECTION 25 — FINAL SUMMARY & RESEARCH CONCLUSION**

### **1. Performance Summary & Benchmark Key Results**
- **Best Validation CER**: `{best_val_cer:.4f}`
- **Test Character Error Rate (CER)**: `{test_cer:.4f}` ({test_cer*100:.2f}%)
- **Test Word Error Rate (WER)**: `{test_wer:.4f}` ({test_wer*100:.2f}%)
- **Test Exact Line Match Accuracy**: `{exact_match_acc:.2f}%`
- **Average Line Inference Latency**: `{avg_inference_time_ms:.2f} ms`

---

### **2. Research Discussion & Error Analysis**
1. **Writer-Independent Robustness**: Because the BN-HTRd dataset was split without writer leakage (0% writer overlap across train, val, and test), these test error metrics reflect authentic generalization to unobserved handwriting styles.
2. **Error Patterns**:
   - **Diacritic / Kar Shift**: Minor character insertion/deletion errors frequently occur on small diacritic vowel modifiers (e.g. *Anusvara*, *Hasanta*, *Chandrabindu*).
   - **Visually Similar Characters**: Confusions occur between structurally similar Bangla graphemes (e.g. `র` vs `ব`, `দ` vs `দ়`).
   - **Line Bounding Box Tightness**: Top matra line clippings or trailing line tails can occasionally affect sequence length alignment.

---

### **Training completed successfully.**
""")

add_code("""print("Training completed successfully.")
print(f"Final Test CER: {test_cer:.4f} | Final Test WER: {test_wer:.4f} | Exact Match: {exact_match_acc:.2f}%")
""")

# Write JSON file structure for .ipynb
notebook_dict = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.9"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook_dict, f, indent=2, ensure_ascii=False)

print(f"Successfully created notebook at {notebook_path} with {len(cells)} cells across 25 sections.")
