"""
Bangla Handwritten Text Recognition (Bangla-HTR) Source Package.
"""

from src.config import (
    BATCH_SIZE,
    BLANK_TOKEN,
    CHECKPOINTS_DIR,
    CTC_BLANK_INDEX,
    IMAGE_HEIGHT,
    IMAGE_MAX_WIDTH,
    IN_CHANNELS,
    METADATA_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PREDICTIONS_DIR,
    UNK_TOKEN,
)
from src.dataset import BanglaHTRDataset, create_htr_dataloader, ctc_dynamic_collate_fn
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
from src.model import BanglaHTR, build_model, count_parameters, print_model_summary
from src.preprocessing import LineImagePreprocessor, preprocess_line_image
from src.train import load_checkpoint, save_checkpoint, train_one_epoch, validate_one_epoch
from src.vocabulary import BanglaVocabulary, normalize_text_for_evaluation

__all__ = [
    "BATCH_SIZE", "BLANK_TOKEN", "CHECKPOINTS_DIR", "CTC_BLANK_INDEX",
    "IMAGE_HEIGHT", "IMAGE_MAX_WIDTH", "IN_CHANNELS", "METADATA_DIR",
    "OUTPUTS_DIR", "PLOTS_DIR", "PREDICTIONS_DIR", "UNK_TOKEN",
    "get_device", "get_device_info", "LineImagePreprocessor", "preprocess_line_image",
    "BanglaVocabulary", "normalize_text_for_evaluation", "BanglaHTRDataset",
    "ctc_dynamic_collate_fn", "create_htr_dataloader", "BanglaHTR", "count_parameters",
    "print_model_summary", "build_model", "get_ctc_loss_fn", "compute_ctc_loss",
    "greedy_ctc_decode", "calculate_cer", "calculate_wer", "calculate_exact_match",
    "get_edit_operations", "calculate_batch_cer", "calculate_batch_wer",
    "compute_cer", "compute_wer", "train_one_epoch", "validate_one_epoch",
    "save_checkpoint", "load_checkpoint"
]
