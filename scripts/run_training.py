#!/usr/bin/env python3
"""
Bangla-HTR: Complete configurable-epoch Training Script

Runs a complete training loop with:
- Fresh model initialization
- CTC loss with MPS fallback
- AdamW optimizer + CosineAnnealingLR scheduler
- Per-epoch validation with CER/WER/Exact Match
- Best model checkpointing
- Test set evaluation
- Training curves and prediction export
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import (
    AMP_ENABLED,
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DEVICE,
    GRADIENT_ACCUMULATION_STEPS,
    IMAGE_HEIGHT,
    IMAGE_MAX_WIDTH,
    LEARNING_RATE,
    METADATA_DIR,
    NUM_EPOCHS,
    NUM_WORKERS,
    OUTPUTS_DIR,
    PIN_MEMORY,
    PLOTS_DIR,
    WEIGHT_DECAY,
)
from src.dataset import BanglaHTRDataset, ctc_dynamic_collate_fn
from src.decoder import greedy_ctc_decode
from src.losses import get_ctc_loss_fn
from src.metrics import calculate_cer, calculate_exact_match, calculate_wer
from src.model import build_model, count_parameters, print_model_summary
from src.train import save_checkpoint, train_one_epoch, validate_one_epoch
from src.vocabulary import BanglaVocabulary

# ============================================================
# CONFIGURATION
# ============================================================
NUM_TRAIN_EPOCHS = NUM_EPOCHS
GRAD_CLIP = 5.0

print("=" * 60)
print("BANGLA-HTR TRAINING PIPELINE")
print("=" * 60)
print(f"  Device:          {DEVICE}")
print(f"  Batch Size:      {BATCH_SIZE}")
print(f"  Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS} (effective batch {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS})")
print(f"  CUDA mixed precision: {AMP_ENABLED and DEVICE.type == 'cuda'}")
print(f"  Learning Rate:   {LEARNING_RATE}")
print(f"  Weight Decay:    {WEIGHT_DECAY}")
print(f"  Epochs:          {NUM_TRAIN_EPOCHS}")
print(f"  Max Width:       {IMAGE_MAX_WIDTH}")
print(f"  Image Height:    {IMAGE_HEIGHT}")
print("=" * 60)

# ============================================================
# 1. BUILD VOCABULARY FROM THE CURRENT TRAINING SPLIT
# ============================================================
vocab = BanglaVocabulary()
vocab.build_from_train_metadata(METADATA_DIR / "train.csv")
missing_standard_chars = vocab.required_character_coverage()
print(f"\nVocabulary built: {len(vocab)} tokens (blank_idx={vocab.blank_index})")
if missing_standard_chars:
    print("WARNING: No handwritten training examples for standard Bangla characters: " + " ".join(sorted(missing_standard_chars)))

# ============================================================
# 2. BUILD MODEL
# ============================================================
model = build_model(vocab_size=len(vocab), device=DEVICE)
print_model_summary(model)

trainable, total = count_parameters(model)
print(f"  Trainable: {trainable:,} | Total: {total:,}")

# ============================================================
# 3. CREATE DATALOADERS
# ============================================================
train_dataset = BanglaHTRDataset(METADATA_DIR / "train.csv", vocab=vocab, mode="train")
val_dataset = BanglaHTRDataset(METADATA_DIR / "val.csv", vocab=vocab, mode="val")
test_dataset = BanglaHTRDataset(METADATA_DIR / "test.csv", vocab=vocab, mode="test")

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    collate_fn=ctc_dynamic_collate_fn, drop_last=False
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    collate_fn=ctc_dynamic_collate_fn, drop_last=False
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    collate_fn=ctc_dynamic_collate_fn, drop_last=False
)

print("\nDatasets loaded:")
print(f"  Train:      {len(train_dataset)} samples ({len(train_loader)} batches)")
print(f"  Validation: {len(val_dataset)} samples ({len(val_loader)} batches)")
print(f"  Test:       {len(test_dataset)} samples ({len(test_loader)} batches)")

# ============================================================
# 4. SETUP OPTIMIZER, SCHEDULER, LOSS
# ============================================================
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_TRAIN_EPOCHS)
ctc_loss_fn = get_ctc_loss_fn(blank_idx=vocab.blank_index, zero_infinity=True)
scaler = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED and DEVICE.type == "cuda")

print(f"\nOptimizer: AdamW (lr={LEARNING_RATE}, wd={WEIGHT_DECAY})")
print(f"Scheduler: CosineAnnealingLR (T_max={NUM_TRAIN_EPOCHS})")
print(f"Loss:      CTCLoss (blank={vocab.blank_index}, zero_infinity=True)")

# ============================================================
# 5. TRAINING LOOP
# ============================================================
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

best_checkpoint_path = CHECKPOINTS_DIR / "best_model.pt"
last_checkpoint_path = CHECKPOINTS_DIR / "last_model.pt"

history = {
    "train_loss": [],
    "val_loss": [],
    "val_cer": [],
    "val_wer": [],
    "lr": [],
    "epoch_time_sec": []
}

best_val_loss = float("inf")
best_val_cer = float("inf")
best_epoch = 0

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

for epoch in range(1, NUM_TRAIN_EPOCHS + 1):
    epoch_start = time.time()
    current_lr = optimizer.param_groups[0]['lr']
    
    print(f"\n{'='*60}")
    print(f"Epoch {epoch}/{NUM_TRAIN_EPOCHS} | LR: {current_lr:.6f}")
    print(f"{'='*60}")
    
    # Train
    avg_train_loss = train_one_epoch(
        model, train_loader, optimizer, ctc_loss_fn,
        device=DEVICE, grad_clip=GRAD_CLIP,
        accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        scaler=scaler,
        progress_label=f"Epoch {epoch}/{NUM_TRAIN_EPOCHS} training"
    )
    
    # Validate
    avg_val_loss, val_cer, val_wer, val_exact_match = validate_one_epoch(
        model, val_loader, ctc_loss_fn, vocab, device=DEVICE
    )
    
    # Scheduler step
    scheduler.step()
    
    epoch_time = time.time() - epoch_start
    
    # Log history
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["val_cer"].append(val_cer)
    history["val_wer"].append(val_wer)
    history["lr"].append(current_lr)
    history["epoch_time_sec"].append(epoch_time)
    
    print(f"\n  Train Loss:    {avg_train_loss:.4f}")
    print(f"  Val Loss:      {avg_val_loss:.4f}")
    print(f"  Val CER:       {val_cer:.4f}")
    print(f"  Val WER:       {val_wer:.4f}")
    print(f"  Val Exact Match: {val_exact_match:.2f}%")
    print(f"  Epoch Time:    {epoch_time:.1f}s")
    
    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_val_cer = val_cer
        best_epoch = epoch
        save_checkpoint({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "val_cer": val_cer,
            "val_wer": val_wer,
            "val_exact_match": val_exact_match,
            "vocab_size": len(vocab)
        }, filepath=best_checkpoint_path)
        print(f"  >>> NEW BEST MODEL (Epoch {epoch}, Val Loss: {avg_val_loss:.4f})")
    
    # Save last checkpoint
    save_checkpoint({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_loss": avg_val_loss,
        "val_cer": val_cer,
        "val_wer": val_wer,
        "val_exact_match": val_exact_match,
        "vocab_size": len(vocab)
    }, filepath=last_checkpoint_path)

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print(f"  Best epoch:    {best_epoch}")
print(f"  Best val loss: {best_val_loss:.4f}")
print(f"  Best val CER:  {best_val_cer:.4f}")

# ============================================================
# 6. TEST SET EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("TEST SET EVALUATION (Best Model)")
print("=" * 60)

# Load best model
checkpoint = torch.load(best_checkpoint_path, map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_gt_texts = []
all_pred_texts = []
all_image_paths = []

with torch.no_grad():
    for batch in test_loader:
        images = batch["images"].to(DEVICE)
        gt_texts = batch["transcriptions"]
        metadata = batch["metadata"]
        
        logits = model(images)
        pred_texts = greedy_ctc_decode(logits, vocab)
        
        all_gt_texts.extend(gt_texts)
        all_pred_texts.extend(pred_texts)
        all_image_paths.extend([m.get("image_path", "") for m in metadata])

test_cer = calculate_cer(all_gt_texts, all_pred_texts)
test_wer = calculate_wer(all_gt_texts, all_pred_texts)
test_exact = calculate_exact_match(all_gt_texts, all_pred_texts)

print(f"\n  Test CER:          {test_cer:.4f}")
print(f"  Test WER:          {test_wer:.4f}")
print(f"  Test Exact Match:  {test_exact:.2f}%")
print(f"  Total Samples:     {len(all_gt_texts)}")

# Show sample predictions
print("\n" + "-" * 60)
print("SAMPLE PREDICTIONS (first 10)")
print("-" * 60)
for i in range(min(10, len(all_gt_texts))):
    gt = all_gt_texts[i]
    pred = all_pred_texts[i]
    sample_cer = calculate_cer(gt, pred)
    print(f"\n  [{i+1}] GT:   \"{gt[:80]}\"")
    print(f"       Pred: \"{pred[:80]}\"")
    print(f"       CER:  {sample_cer:.4f}")

# ============================================================
# 7. SAVE RESULTS
# ============================================================
# Save predictions
predictions_dir = OUTPUTS_DIR / "predictions"
predictions_dir.mkdir(parents=True, exist_ok=True)

import pandas as pd

pred_df = pd.DataFrame({
    "image_path": all_image_paths[:len(all_gt_texts)],
    "ground_truth": all_gt_texts,
    "prediction": all_pred_texts,
    "cer": [
        calculate_cer(g, p)
        for g, p in zip(all_gt_texts, all_pred_texts, strict=True)
    ]
})
pred_df.to_csv(predictions_dir / "test_predictions.csv", index=False, encoding="utf-8")

# Save training summary
summary = {
    "project": "Bangla-HTR (BN-HTRd)",
    "architecture": "ResNet18 + Transformer Encoder (2L) + CTC",
    "device": str(DEVICE),
    "epochs": NUM_TRAIN_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "image_max_width": IMAGE_MAX_WIDTH,
    "image_height": IMAGE_HEIGHT,
    "vocab_size": len(vocab),
    "train_samples": len(train_dataset),
    "val_samples": len(val_dataset),
    "test_samples": len(test_dataset),
    "best_epoch": best_epoch,
    "best_val_loss": best_val_loss,
    "best_val_cer": best_val_cer,
    "test_cer": test_cer,
    "test_wer": test_wer,
    "test_exact_match": test_exact,
    "history": history,
    "total_training_time_sec": sum(history["epoch_time_sec"])
}

with open(OUTPUTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to {OUTPUTS_DIR}")
print("  training_summary.json")
print("  predictions/test_predictions.csv")

# ============================================================
# 8. TRAINING CURVES (matplotlib)
# ============================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs_range = list(range(1, NUM_TRAIN_EPOCHS + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Bangla-HTR Training Curves", fontsize=16, fontweight="bold")

    # Loss
    axes[0, 0].plot(epochs_range, history["train_loss"], "b-o", label="Train Loss")
    axes[0, 0].plot(epochs_range, history["val_loss"], "r-o", label="Val Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("CTC Loss")
    axes[0, 0].set_title("Training & Validation Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # CER
    axes[0, 1].plot(epochs_range, history["val_cer"], "g-o", label="Val CER")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("CER")
    axes[0, 1].set_title("Validation CER")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # WER
    axes[1, 0].plot(epochs_range, history["val_wer"], "m-o", label="Val WER")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("WER")
    axes[1, 0].set_title("Validation WER")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # LR
    axes[1, 1].plot(epochs_range, history["lr"], "k-o", label="Learning Rate")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")
    axes[1, 1].set_title("Learning Rate Schedule")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "training_curves.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"\nTraining curves saved to {plot_path}")
    plt.close()

except ImportError:
    print("\nmatplotlib not available, skipping training curve plots.")

print("\n" + "=" * 60)
print("ALL DONE")
print("=" * 60)
