"""
Configuration module for Bangla Handwritten Text Recognition (Bangla-HTR).
Single source of truth for all project settings.
"""

import os
from pathlib import Path

# Enable PyTorch MPS fallback for ops not yet natively implemented on MPS (such as CTCLoss)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Base project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths.  The raw dataset can be placed next to the repository or supplied
# explicitly, which keeps the project portable between workstations.
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = Path(os.environ.get("BN_HTR_RAW_DATA_DIR", PROJECT_ROOT.parent / "Dataset")).expanduser()
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

# Dataset Subfolders
BN_HTR_DATASET_DIR = RAW_DATA_DIR / "BN-HTR_Dataset"
GROUND_TRUTH_TEXTS_DIR = BN_HTR_DATASET_DIR / "Recognition_Ground_Truth_Texts"
SEGMENTATION_IMAGES_DIR = BN_HTR_DATASET_DIR / "Segmentation_Images"
LINES_DIR = SEGMENTATION_IMAGES_DIR / "Lines"
WORDS_DIR = SEGMENTATION_IMAGES_DIR / "Words"
AUTOMATIC_ANNOTATION_DIR = RAW_DATA_DIR / "Automatic_Annotation"

# Outputs & Checkpoints
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
RESULTS_DIR = OUTPUTS_DIR / "results"
PLOTS_DIR = OUTPUTS_DIR / "plots"
ERROR_ANALYSIS_DIR = OUTPUTS_DIR / "error_analysis"

# Hardware Device Selection (NVIDIA CUDA first, then Apple MPS, then CPU).
def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    except ImportError:
        return "cpu"

DEVICE = get_device()

# Model Hyperparameters
IMAGE_HEIGHT = 64         # Normalized line image height
IMAGE_MAX_WIDTH = 3200    # Max width for batch padding (T_max=100 after 32x downsampling, covers 98.8% of texts)
IN_CHANNELS = 1           # Grayscale input (1) or RGB (3)

RESNET_OUT_CHANNELS = 512
D_MODEL = 256             # Transformer d_model
NHEAD = 8                 # Number of attention heads
NUM_ENCODER_LAYERS = 2    # Number of Transformer Encoder layers
DIM_FEEDFORWARD = 1024    # Feedforward dimension in Transformer
DROPOUT = 0.1

# Training Hyperparameters
# Conservative defaults for a 4 GB NVIDIA GPU (such as RTX 2050). Gradient
# accumulation retains an effective batch size of 8 without requiring it in VRAM.
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
AMP_ENABLED = True        # CUDA automatic mixed precision saves substantial VRAM
NUM_WORKERS = 0           # Set to 0 for macOS / MPS multithreading stability
PIN_MEMORY = DEVICE.type == "cuda"
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 30
CTC_BLANK_INDEX = 0       # Token index reserved for CTC blank

# Special Tokens
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BLANK_TOKEN = "<BLANK>"
