"""
Bangla Handwritten Text Recognition (Bangla-HTR) Source Package.
"""

from src.config import (
    METADATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, PLOTS_DIR,
    PREDICTIONS_DIR, CTC_BLANK_INDEX, UNK_TOKEN, BLANK_TOKEN,
    IMAGE_HEIGHT, IMAGE_MAX_WIDTH, IN_CHANNELS, BATCH_SIZE
)
from src.device import get_device, get_device_info
from src.preprocessing import LineImagePreprocessor, preprocess_line_image
from src.vocabulary import BanglaVocabulary, normalize_text_for_evaluation
from src.dataset import BanglaHTRDataset, ctc_dynamic_collate_fn, create_htr_dataloader
from src.model import BanglaHTR, count_parameters, print_model_summary, build_model
from src.losses import get_ctc_loss_fn, compute_ctc_loss
from src.decoder import greedy_ctc_decode
from src.metrics import (
    calculate_cer, calculate_wer, calculate_exact_match, get_edit_operations,
    calculate_batch_cer, calculate_batch_wer, compute_cer, compute_wer
)
from src.train import train_one_epoch, validate_one_epoch, save_checkpoint, load_checkpoint

__all__ = [
    "get_device", "get_device_info", "LineImagePreprocessor", "preprocess_line_image",
    "BanglaVocabulary", "normalize_text_for_evaluation", "BanglaHTRDataset",
    "ctc_dynamic_collate_fn", "create_htr_dataloader", "BanglaHTR", "count_parameters",
    "print_model_summary", "build_model", "get_ctc_loss_fn", "compute_ctc_loss",
    "greedy_ctc_decode", "calculate_cer", "calculate_wer", "calculate_exact_match",
    "get_edit_operations", "calculate_batch_cer", "calculate_batch_wer",
    "compute_cer", "compute_wer", "train_one_epoch", "validate_one_epoch",
    "save_checkpoint", "load_checkpoint"
]
