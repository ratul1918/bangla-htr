"""
Model Verification and Unit Test Script for Bangla-HTR.

Verifies:
1. Model instantiation with dynamic vocabulary size.
2. Hardware device selection (Apple Silicon MPS, CUDA, CPU).
3. Shape assertions & debug tracing for intermediate layer tensors.
4. PyTorch nn.CTCLoss compatibility (formatting logits to [T, B, C]).
"""

import os

# Must be set BEFORE importing torch
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BATCH_SIZE, CTC_BLANK_INDEX, DEVICE, METADATA_DIR
from src.model import build_model, print_model_summary


def run_model_verification():
    print("="*80)
    print("             BANGLA-HTR MODEL ARCHITECTURE VERIFICATION TEST             ")
    print("="*80)

    # 1. Load Vocabulary Size
    vocab_path = METADATA_DIR / "vocabulary.json"
    if vocab_path.exists():
        with open(vocab_path, encoding='utf-8') as f:
            v_data = json.load(f)
        vocab_size = v_data["vocab_size"]
    else:
        vocab_size = 169

    print(f"Loaded Vocabulary Size: {vocab_size} tokens (including CTC <BLANK>)")

    # 2. Select Hardware Device
    device = DEVICE
    print(f"Target Hardware Device : {device}")

    # 3. Instantiate BanglaHTR Model
    model = build_model(vocab_size=vocab_size, device=device)
    print_model_summary(model, input_shape=(BATCH_SIZE, 1, 64, 1024))

    # 4. Create Fake Batch of Handwritten Line Images
    batch_size = BATCH_SIZE
    channels = 1
    height = 64
    width = 1024

    fake_batch = torch.randn(batch_size, channels, height, width, dtype=torch.float32).to(device)

    # 5. Run Forward Pass with Debug Shape Tracing
    print("\n--- Running Forward Pass with Shape Assertions ---")
    model.eval()
    with torch.no_grad():
        logits = model(fake_batch, debug=True)

    # Verify Output Logits Tensor Shape
    expected_b = batch_size
    expected_c = vocab_size
    assert logits.dim() == 3, f"Expected 3D logits (B, T, C), got shape {logits.shape}"
    assert logits.size(0) == expected_b, f"Expected batch size {expected_b}, got {logits.size(0)}"
    assert logits.size(2) == expected_c, f"Expected vocab size {expected_c}, got {logits.size(2)}"

    sequence_length_t = logits.size(1)

    print(f"\n[OUTPUT] Final Model Logits Shape (B, T, C): {logits.shape}")

    # 6. Test PyTorch nn.CTCLoss Compatibility
    print("\n--- Testing PyTorch nn.CTCLoss Compatibility ---")
    # CTCLoss expects logits of shape (T, B, C)
    logits_ctc = logits.permute(1, 0, 2) # (T, B, C)
    log_probs = nn.functional.log_softmax(logits_ctc, dim=2)

    print(f"  CTC Log Probs Shape (T, B, C): {log_probs.shape}")

    # Deterministic dummy target lengths for the configured batch size.
    target_lengths = torch.tensor(
        [15 + (index % 4) * 3 for index in range(batch_size)], dtype=torch.long
    ).to(device)
    input_lengths = torch.full((batch_size,), fill_value=sequence_length_t, dtype=torch.long).to(device)

    fake_targets = torch.randint(low=1, high=vocab_size, size=(target_lengths.sum().item(),), dtype=torch.long).to(device)

    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_INDEX, zero_infinity=True)
    loss = ctc_loss_fn(log_probs, fake_targets, input_lengths, target_lengths)

    print(f"  Sample CTC Loss Computation   : {loss.item():.4f}")
    assert not torch.isnan(loss), "CTC Loss returned NaN!"

    print("\n" + "=" * 80)
    print("SUCCESS: BanglaHTR model architecture, tensor shapes, and CTC loss verified!")
    print("="*80)

if __name__ == "__main__":
    run_model_verification()
