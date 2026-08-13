"""
Generator script to build all 5 research notebooks in notebooks/:
- 01_dataset_exploration.ipynb
- 02_preprocessing.ipynb
- 03_dataset_validation.ipynb
- 04_model_validation.ipynb
- 05_model_training.ipynb
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path("/Users/rafiurrahman/Desktop/BN-HTrd/bangla-htr/notebooks")
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

# Standard Root Detection Cell snippet used across all notebooks
ROOT_DETECTION_CELL = """import os
import sys
from pathlib import Path

# Find project root relative to notebook location
NOTEBOOK_DIR = Path("__file__").resolve().parent if "__file__" in locals() else Path(".").resolve()
PROJECT_ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enable PyTorch MPS Fallback for Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

print(f"Python Executable: {sys.executable}")
print(f"Project Root path set to: {PROJECT_ROOT}")
"""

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
                "display_name": "Python (Bangla HTR)",
                "language": "python",
                "name": "bangla-htr"
            },
            "language_info": {"name": "python", "version": "3.9"}
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, indent=2, ensure_ascii=False)
    print(f"Created notebook: {path}")

# ==================================================
# 01_dataset_exploration.ipynb
# ==================================================
nb1 = [
    ("markdown", "# Notebook 01: BN-HTRd Dataset Exploration & Bounding Box Analysis\n---"),
    ("code", ROOT_DETECTION_CELL),
    ("code", """import pandas as pd
import matplotlib.pyplot as plt
from src.config import METADATA_DIR, PROCESSED_DATA_DIR

df = pd.read_csv(METADATA_DIR / "all_lines.csv")
print(f"Total Cropped Line Records: {len(df):,d}")
print(f"Total Unique Writers      : {df['writer_id'].nunique()}")
print(f"Total Unique Documents    : {df['document_id'].nunique()}")
df.head()
"""),
    ("markdown", "### Dataset Split & Writer Distribution")
]

# ==================================================
# 02_preprocessing.ipynb
# ==================================================
nb2 = [
    ("markdown", "# Notebook 02: Image Preprocessing & Data Augmentation Pipeline\n---"),
    ("code", ROOT_DETECTION_CELL),
    ("code", """from src.preprocessing import LineImagePreprocessor, preprocess_line_image
from src.config import METADATA_DIR

preprocessor = LineImagePreprocessor(target_height=64, max_width=1024)
print("LineImagePreprocessor initialized successfully.")
""")
]

# ==================================================
# 03_dataset_validation.ipynb
# ==================================================
nb3 = [
    ("markdown", "# Notebook 03: PyTorch Dataset & DataLoader Validation\n---"),
    ("code", ROOT_DETECTION_CELL),
    ("code", """from src.dataset import create_htr_dataloader, BanglaHTRDataset
from src.vocabulary import BanglaVocabulary
from src.config import METADATA_DIR

vocab = BanglaVocabulary.load(METADATA_DIR / "vocabulary.json")
loader = create_htr_dataloader(METADATA_DIR / "train.csv", vocab=vocab, mode="train", batch_size=8)
batch = next(iter(loader))
print(f"Batch Image Shape : {batch['images'].shape}")
print(f"Target Lengths    : {batch['target_lengths'].tolist()}")
""")
]

# ==================================================
# 04_model_validation.ipynb
# ==================================================
nb4 = [
    ("markdown", "# Notebook 04: ResNet18 + Transformer + CTC Model Architecture Validation\n---"),
    ("code", ROOT_DETECTION_CELL),
    ("code", """import torch
from src.model import build_model, print_model_summary
from src.device import get_device
from src.config import METADATA_DIR

device = get_device()
vocab = BanglaVocabulary.load(METADATA_DIR / "vocabulary.json")
model = build_model(vocab_size=len(vocab), device=device)
print_model_summary(model)

fake_in = torch.randn(4, 1, 64, 1024).to(device)
with torch.no_grad():
    out = model(fake_in, debug=True)
print(f"Output shape: {out.shape}")
""")
]

create_nb("01_dataset_exploration.ipynb", nb1)
create_nb("02_preprocessing.ipynb", nb2)
create_nb("03_dataset_validation.ipynb", nb3)
create_nb("04_model_validation.ipynb", nb4)

print("Created notebooks 01 to 04.")
