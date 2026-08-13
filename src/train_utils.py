"""
Backward-compatibility Wrapper re-exporting modules from src.device, src.losses, src.decoder, src.metrics, src.train.
"""

from src.device import get_device, get_device_info
from src.losses import get_ctc_loss_fn, compute_ctc_loss
from src.decoder import greedy_ctc_decode
from src.metrics import (
    calculate_cer, calculate_wer, calculate_exact_match, get_edit_operations,
    calculate_batch_cer, calculate_batch_wer, compute_cer, compute_wer
)
from src.train import train_one_epoch, validate_one_epoch, save_checkpoint, load_checkpoint

if __name__ == "__main__":
    device = get_device()
    gt = ["বাংলা সাহিত্য", "কথা প্রকাশ"]
    pred = ["বাংলা সাহিত্য", "কথা প্রকাশ"]
    print(f"Sample Metrics Test -> CER: {calculate_cer(gt, pred):.4f}, WER: {calculate_wer(gt, pred):.4f}")
