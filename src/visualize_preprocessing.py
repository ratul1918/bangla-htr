"""
Preprocessing Visualization Tool for Bangla-HTR.

Generates step-by-step visualizations of handwritten Bangla line images through the preprocessing pipeline:
Original -> Grayscale -> Resized -> Padded -> Normalized -> Augmented.

Saves figures in outputs/plots/preprocessing_examples/.
"""

import sys
import json
import random
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import METADATA_DIR, OUTPUTS_DIR, PLOTS_DIR, IMAGE_HEIGHT, IMAGE_MAX_WIDTH
from src.preprocessing import LineImagePreprocessor

# Configure matplotlib for Bangla Unicode rendering
plt.rcParams['font.sans-serif'] = ['Bangla MN', 'Kohinoor Bangla', 'Bangla Sangam MN', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def run_preprocessing_visualization(
    metadata_csv: Path = METADATA_DIR / "all_lines.csv",
    num_examples: int = 10,
    seed: int = 42
):
    """
    Renders 10 step-by-step preprocessing examples and reports dimension/padding statistics.
    """
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found at {metadata_csv}")

    df = pd.read_csv(metadata_csv, encoding='utf-8')
    save_dir = PLOTS_DIR / "preprocessing_examples"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Select 10 diverse line image samples with non-empty text
    valid_df = df[df['text'].fillna('').str.strip() != '']
    sample_rows = valid_df.sample(n=min(num_examples, len(valid_df)), random_state=seed)

    preprocessor = LineImagePreprocessor(target_height=IMAGE_HEIGHT, max_width=IMAGE_MAX_WIDTH)

    report_records = []

    print(f"Generating step-by-step preprocessing visualizations for {len(sample_rows)} line images...")

    for idx, (_, row) in enumerate(sample_rows.iterrows(), 1):
        img_path = PROJECT_ROOT / row['image_path']
        if not img_path.exists():
            continue

        orig_img = Image.open(img_path)
        orig_w, orig_h = orig_img.size

        # Step 1: Grayscale
        gray_img = orig_img.convert("L")

        # Step 2: Resized (Deterministic validation mode)
        _, val_meta = preprocessor.preprocess(img_path, mode="validation")

        aspect_ratio = val_meta["aspect_ratio"]
        final_w, final_h = val_meta["processed_dimensions"]
        pad_amount = val_meta["padding_amount"]

        resized_img = gray_img.resize((final_w, final_h), Image.Resampling.BILINEAR)

        # Step 3: Padded
        padded_canvas = Image.new("L", (IMAGE_MAX_WIDTH, IMAGE_HEIGHT), color=255)
        y_offset = (IMAGE_HEIGHT - final_h) // 2
        padded_canvas.paste(resized_img, (0, y_offset))

        # Step 4: Normalized (Visualization array)
        norm_arr = np.array(padded_canvas, dtype=np.float32) / 255.0

        # Step 5: Augmented (Train mode)
        aug_tensor, train_meta = preprocessor.preprocess(img_path, mode="train")
        if hasattr(aug_tensor, "numpy"):
            aug_arr = aug_tensor.numpy()[0]
        else:
            aug_arr = aug_tensor[0]

        # Record metadata for report
        report_records.append({
            "sample_index": idx,
            "line_id": row['line_id'],
            "writer_id": row['writer_id'],
            "original_dimensions": f"{orig_w}x{orig_h}",
            "processed_dimensions": f"{final_w}x{final_h}",
            "canvas_dimensions": f"{IMAGE_MAX_WIDTH}x{IMAGE_HEIGHT}",
            "aspect_ratio": round(aspect_ratio, 2),
            "padding_amount_px": pad_amount,
            "gt_text": str(row['text'])
        })

        # Render 6-Subplot Step-by-Step Figure for this example
        fig, axes = plt.subplots(6, 1, figsize=(14, 10))

        gt_snippet = str(row['text'])[:30] + ("..." if len(str(row['text'])) > 30 else "")
        axes[0].imshow(orig_img)
        axes[0].set_title(f"1. Original Image ({orig_w}x{orig_h}px, Aspect Ratio: {aspect_ratio:.2f}) | Text: '{gt_snippet}'", fontsize=11, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(gray_img, cmap='gray')
        axes[1].set_title("2. Grayscale Conversion", fontsize=11, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(resized_img, cmap='gray')
        axes[2].set_title(f"3. Aspect-Ratio Preserving Resized ({final_w}x{final_h}px, Target Height: {IMAGE_HEIGHT}px)", fontsize=11, fontweight='bold')
        axes[2].axis('off')

        axes[3].imshow(padded_canvas, cmap='gray')
        axes[3].set_title(f"4. Right-Padded to Max Width (Canvas: {IMAGE_MAX_WIDTH}x{IMAGE_HEIGHT}px, Pad Amount: {pad_amount}px)", fontsize=11, fontweight='bold')
        axes[3].axis('off')

        axes[4].imshow(norm_arr, cmap='viridis')
        axes[4].set_title("5. Pixel-Value Normalization Float32 [0.0, 1.0]", fontsize=11, fontweight='bold')
        axes[4].axis('off')

        axes[5].imshow(aug_arr, cmap='gray')
        axes[5].set_title("6. Train Mode Random Data Augmentation (Rotation / Shear / Scale / Blur)", fontsize=11, fontweight='bold')
        axes[5].axis('off')

        plt.tight_layout()
        save_plot_path = save_dir / f"example_{idx:02d}.png"
        plt.savefig(save_plot_path, dpi=200)
        plt.close()

    # Save Preprocessing Examples Report JSON
    report_file = save_dir / "preprocessing_dimension_report.json"
    with open(report_file, "w", encoding='utf-8') as f:
        json.dump(report_records, f, indent=2, ensure_ascii=False)

    # Output Summary Table
    report_df = pd.DataFrame(report_records)
    print("\n" + "="*85)
    print("             PREPROCESSING PIPELINE DIMENSION & PADDING REPORT             ")
    print("="*85)
    print(report_df[['sample_index', 'line_id', 'writer_id', 'original_dimensions', 'processed_dimensions', 'aspect_ratio', 'padding_amount_px']].to_string(index=False))
    print("="*85)
    print(f"Saved 10 step-by-step example plots to: {save_dir}")
    print(f"Saved dimension report to: {report_file}")

if __name__ == "__main__":
    run_preprocessing_visualization()
