"""
Backward-compatibility Wrapper re-exporting modules from src.device, src.losses, src.decoder, src.metrics, src.train.
"""

from src.decoder import greedy_ctc_decode
from src.device import get_device, get_device_info
from src.losses import compute_ctc_loss, get_ctc_loss_fn
from src.metrics import (
    calculate_batch_cer,
    calculate_batch_wer,
    calculate_cer,
    calculate_exact_match,
    calculate_wer,
    compute_cer,
    compute_wer,
    get_edit_operations,
)
from src.train import load_checkpoint, save_checkpoint, train_one_epoch, validate_one_epoch

__all__ = [
    "calculate_batch_cer",
    "calculate_batch_wer",
    "calculate_cer",
    "calculate_exact_match",
    "calculate_wer",
    "compute_cer",
    "compute_ctc_loss",
    "compute_wer",
    "get_ctc_loss_fn",
    "get_device",
    "get_device_info",
    "get_edit_operations",
    "greedy_ctc_decode",
    "load_checkpoint",
    "save_checkpoint",
    "train_one_epoch",
    "validate_one_epoch",
]

if __name__ == "__main__":
    device = get_device()
    gt = ["বাংলা সাহিত্য", "কথা প্রকাশ"]
    pred = ["বাংলা সাহিত্য", "কথা প্রকাশ"]
    print(f"Sample Metrics Test -> CER: {calculate_cer(gt, pred):.4f}, WER: {calculate_wer(gt, pred):.4f}")
