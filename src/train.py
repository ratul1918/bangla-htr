"""
Training Engine and Checkpointing System for Bangla-HTR.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import greedy_ctc_decode
from src.losses import compute_ctc_loss
from src.metrics import calculate_batch_cer, calculate_batch_wer, calculate_exact_match
from src.vocabulary import BanglaVocabulary


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ctc_loss_fn: nn.CTCLoss,
    device: torch.device,
    scaler: object | None = None,
    grad_clip: float = 5.0,
    accumulation_steps: int = 1,
    progress_label: str = "Training batches",
) -> float:
    """
    Executes one training epoch:
    1. Forward pass
    2. CTC loss computation with NaN check
    3. Backward pass with mixed precision (if scaler enabled)
    4. Gradient clipping (max_norm=5.0)
    5. Optimizer step
    """
    model.train()
    total_loss = 0.0
    valid_batches = 0

    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(dataloader, desc=progress_label, leave=False, dynamic_ncols=True)
    for batch_index, batch in enumerate(progress):
        images = batch["images"].to(device)
        targets = batch["targets_padded"].to(device)
        target_lengths = batch["target_lengths"].to(device)
        input_lengths = batch["input_lengths"].to(device)

        use_amp = scaler is not None and device.type == "cuda"
        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images, input_lengths=input_lengths)
                loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)
        else:
            logits = model(images, input_lengths=input_lengths)
            loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)

        if loss is None:
            continue

        if use_amp and scaler:
            scaler.scale(loss / accumulation_steps).backward()
        else:
            (loss / accumulation_steps).backward()

        should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(dataloader)
        if should_step and use_amp and scaler:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        elif should_step:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        valid_batches += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(1, valid_batches)

def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    ctc_loss_fn: nn.CTCLoss,
    vocab: BanglaVocabulary,
    device: torch.device
) -> tuple[float, float, float, float]:

    """
    Executes validation epoch (without gradients):
    Calculates average validation CTC loss, validation CER, validation WER, and Exact Match %.
    """
    model.eval()
    total_loss = 0.0
    valid_batches = 0

    all_gt_texts = []
    all_pred_texts = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            targets = batch["targets_padded"].to(device)  # 2D padded targets
            target_lengths = batch["target_lengths"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            gt_texts = batch["transcriptions"]

            logits = model(images, input_lengths=input_lengths)
            loss = compute_ctc_loss(logits, targets, input_lengths, target_lengths, ctc_loss_fn)

            if loss is not None:
                total_loss += loss.item()
                valid_batches += 1

            pred_texts = greedy_ctc_decode(logits, vocab, input_lengths)

            all_gt_texts.extend(gt_texts)
            all_pred_texts.extend(pred_texts)

    avg_val_loss = total_loss / max(1, valid_batches)
    val_cer = calculate_batch_cer(all_gt_texts, all_pred_texts)
    val_wer = calculate_batch_wer(all_gt_texts, all_pred_texts)
    val_exact_match = calculate_exact_match(all_gt_texts, all_pred_texts)

    return avg_val_loss, val_cer, val_wer, float(val_exact_match)


def save_checkpoint(
    state_or_model: nn.Module | dict,
    optimizer: torch.optim.Optimizer | str | Path | None = None,
    epoch: int | str | Path | None = None,
    val_loss: float | None = None,
    val_cer: float | None = None,
    filepath: str | Path | None = None,
    is_best: bool = False,
    **kwargs
):
    """
    Saves model weights, optimizer state, epoch, and metric values to checkpoint file.
    Supports both dict state and multi-argument signatures:
    - save_checkpoint(state_dict, is_best=True, filepath=path)
    - save_checkpoint(model, optimizer, epoch, val_loss, val_cer, filepath)
    """
    if isinstance(state_or_model, dict):
        checkpoint = state_or_model
        if filepath is None:
            if isinstance(optimizer, (str, Path)):
                filepath = optimizer
            elif isinstance(epoch, (str, Path)):
                filepath = epoch
    else:
        model = state_or_model
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if hasattr(optimizer, "state_dict") else None,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "vocab_size": getattr(model, "vocab_size", None),
        }

    if filepath is None:
        filepath = kwargs.get("filepath", "checkpoint.pt")

    save_path = Path(filepath)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = save_path.with_suffix(save_path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(save_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Saved checkpoint to {save_path}")

def load_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None
) -> dict:
    """Loads checkpoint weights into model and optimizer."""
    load_path = Path(filepath)
    if not load_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found at {load_path}")

    checkpoint = torch.load(load_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint_vocab_size = checkpoint.get("vocab_size")
        model_vocab_size = getattr(model, "vocab_size", None)
        if (
            checkpoint_vocab_size is not None
            and model_vocab_size is not None
            and int(checkpoint_vocab_size) != int(model_vocab_size)
        ):
            raise ValueError(
                f"Checkpoint vocabulary has {checkpoint_vocab_size} classes, but the current "
                f"model has {model_vocab_size}. Retrain with the current vocabulary; the legacy "
                "checkpoint does not contain a safe token mapping for conversion."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)

    if optimizer and isinstance(checkpoint, dict) and "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"]:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch_info = checkpoint.get("epoch", 0) if isinstance(checkpoint, dict) else 0
    val_cer_info = checkpoint.get("val_cer", 0.0) if isinstance(checkpoint, dict) else 0.0
    print(f"Loaded checkpoint from {load_path} (Epoch: {epoch_info}, Val CER: {val_cer_info:.4f})")
    return checkpoint
