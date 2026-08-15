"""
Writer-Independent Dataset Splitting Module for Bangla-HTR.

Ensures zero writer overlap between Train, Validation, and Test splits.
Outputs:
- data/metadata/train.csv
- data/metadata/val.csv
- data/metadata/test.csv
- outputs/plots/split_distribution.png
- outputs/plots/line_length_distribution.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METADATA_DIR, PLOTS_DIR, PROCESSED_DATA_DIR


def get_unique_characters(df_split: pd.DataFrame) -> set[str]:
    """Returns set of all unique characters in the text column of a DataFrame split."""
    unique_chars = set()
    for text in df_split['text'].dropna():
        unique_chars.update(str(text))
    return unique_chars

def split_dataset_writer_independent(
    master_csv: Path = METADATA_DIR / "all_lines.csv",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits master line metadata into Writer-Independent Train, Validation, and Test sets.
    Enforces strict zero-leakage assertions.
    """
    if not master_csv.exists():
        raise FileNotFoundError(f"Master metadata CSV not found at {master_csv}. Please run src/prepare_dataset.py first.")

    df = pd.read_csv(master_csv, encoding='utf-8')
    writers = sorted(df['writer_id'].unique())
    n_total_writers = len(writers)

    print(f"Master Dataset Loaded: {len(df)} lines across {n_total_writers} writers.")

    # Reproducible deterministic shuffle of writer IDs
    rng = np.random.RandomState(seed)
    shuffled_writers = list(writers)
    rng.shuffle(shuffled_writers)

    # Calculate writer counts per split
    n_train_w = int(round(n_total_writers * train_ratio))
    n_val_w = int(round(n_total_writers * val_ratio))
    n_test_w = n_total_writers - n_train_w - n_val_w
    if min(n_train_w, n_val_w, n_test_w) < 0:
        raise ValueError("Split ratios allocate a negative writer count")

    train_writers = set(shuffled_writers[:n_train_w])
    val_writers = set(shuffled_writers[n_train_w : n_train_w + n_val_w])
    test_writers = set(shuffled_writers[n_train_w + n_val_w :])
    assert len(test_writers) == n_test_w

    # HARD WRITER LEAKAGE ASSERTIONS
    assert len(train_writers & val_writers) == 0, f"LEAKAGE DETECTED: {train_writers & val_writers} in Train & Val!"
    assert len(train_writers & test_writers) == 0, f"LEAKAGE DETECTED: {train_writers & test_writers} in Train & Test!"
    assert len(val_writers & test_writers) == 0, f"LEAKAGE DETECTED: {val_writers & test_writers} in Val & Test!"

    train_df = df[df['writer_id'].isin(train_writers)].copy()
    val_df = df[df['writer_id'].isin(val_writers)].copy()
    test_df = df[df['writer_id'].isin(test_writers)].copy()

    # Verify line-level leakage assertions
    assert len(set(train_df['writer_id']) & set(val_df['writer_id'])) == 0
    assert len(set(train_df['writer_id']) & set(test_df['writer_id'])) == 0
    assert len(set(val_df['writer_id']) & set(test_df['writer_id'])) == 0
    print("SUCCESS: Writer-independence assertions passed (0% writer overlap between splits).")

    # Write target CSV metadata files
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    train_csv = METADATA_DIR / "train.csv"
    val_csv = METADATA_DIR / "val.csv"
    test_csv = METADATA_DIR / "test.csv"

    train_df.to_csv(train_csv, index=False, encoding='utf-8')
    val_df.to_csv(val_csv, index=False, encoding='utf-8')
    test_df.to_csv(test_csv, index=False, encoding='utf-8')
    print(f"Saved split metadata CSVs to:\n  - {train_csv}\n  - {val_csv}\n  - {test_csv}")

    # Also sync with data/processed/ splits
    (PROCESSED_DATA_DIR / "train").mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "val").mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "test").mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROCESSED_DATA_DIR / "train" / "train_metadata.csv", index=False, encoding='utf-8')
    val_df.to_csv(PROCESSED_DATA_DIR / "val" / "val_metadata.csv", index=False, encoding='utf-8')
    test_df.to_csv(PROCESSED_DATA_DIR / "test" / "test_metadata.csv", index=False, encoding='utf-8')

    # Character Sets
    chars_train = get_unique_characters(train_df)
    chars_val = get_unique_characters(val_df)
    chars_test = get_unique_characters(test_df)

    # Calculate Line Lengths (character count per line)
    train_df['char_count'] = train_df['text'].fillna('').apply(len)
    val_df['char_count'] = val_df['text'].fillna('').apply(len)
    test_df['char_count'] = test_df['text'].fillna('').apply(len)

    # Print Summary Report
    print("\n" + "="*70)
    print("        WRITER-INDEPENDENT DATASET SPLIT REPORT         ")
    print("="*70)

    print("\n[1] NUMBER OF WRITERS:")
    print(f"  - Train      : {len(train_writers)} writers ({len(train_writers)/n_total_writers*100:.1f}%)")
    print(f"  - Validation : {len(val_writers)} writers ({len(val_writers)/n_total_writers*100:.1f}%)")
    print(f"  - Test       : {len(test_writers)} writers ({len(test_writers)/n_total_writers*100:.1f}%)")
    print(f"  - Total      : {n_total_writers} writers")

    print("\n[2] NUMBER OF LINE SAMPLES:")
    print(f"  - Train      : {len(train_df)} lines ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  - Validation : {len(val_df)} lines ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  - Test       : {len(test_df)} lines ({len(test_df)/len(df)*100:.1f}%)")
    print(f"  - Total      : {len(df)} lines")

    print("\n[3] NUMBER OF UNIQUE CHARACTERS:")
    print(f"  - Train      : {len(chars_train)} characters")
    print(f"  - Validation : {len(chars_val)} characters (OOV not in Train: {len(chars_val - chars_train)})")
    print(f"  - Test       : {len(chars_test)} characters (OOV not in Train: {len(chars_test - chars_train)})")

    print("\n[4] DOCUMENT COVERAGE:")
    print(f"  - Train Documents      : {train_df['document_id'].nunique()} source pages")
    print(f"  - Validation Documents : {val_df['document_id'].nunique()} source pages")
    print(f"  - Test Documents       : {test_df['document_id'].nunique()} source pages")

    print("\n[5] LINE LENGTH DISTRIBUTION (Character Count per Line):")
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        c_stats = split_df['char_count']
        print(f"  - {name:5s} : Mean = {c_stats.mean():.1f}, Min = {c_stats.min()}, Max = {c_stats.max()}, Std = {c_stats.std():.1f}")

    print("\n[6] WRITER DISTRIBUTION (Lines per Writer):")
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        w_counts = split_df.groupby('writer_id').size()
        print(f"  - {name:5s} : Mean = {w_counts.mean():.1f} lines/writer, Min = {w_counts.min()}, Max = {w_counts.max()}")

    print("="*70)

    # Generate Visualization Plots
    generate_split_visualizations(train_df, val_df, test_df, chars_train, chars_val, chars_test)

    return train_df, val_df, test_df

def generate_split_visualizations(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
    chars_train: set[str], chars_val: set[str], chars_test: set[str]
):
    """
    Renders bar charts and histograms illustrating split distribution and line lengths.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Plot 1: Split Distribution (Sample Count, Writer Count, Character Count)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    splits = ['Train (70%)', 'Val (15%)', 'Test (15%)']
    palette = ['#2b5c8f', '#e67e22', '#27ae60']

    # 1a. Line Sample Counts
    line_counts = [len(train_df), len(val_df), len(test_df)]
    bars1 = axes[0].bar(splits, line_counts, color=palette, width=0.55)
    axes[0].set_title("Line Samples per Split", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("Number of Line Crops", fontsize=11)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval:,}", ha='center', va='bottom', fontweight='bold')

    # 1b. Writer Counts
    writer_counts = [train_df['writer_id'].nunique(), val_df['writer_id'].nunique(), test_df['writer_id'].nunique()]
    bars2 = axes[1].bar(splits, writer_counts, color=palette, width=0.55)
    axes[1].set_title("Writers per Split (Writer-Independent)", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Number of Writers", fontsize=11)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 1, f"{yval}", ha='center', va='bottom', fontweight='bold')

    # 1c. Unique Character Vocabulary Coverage
    char_counts = [len(chars_train), len(chars_val), len(chars_test)]
    bars3 = axes[2].bar(splits, char_counts, color=palette, width=0.55)
    axes[2].set_title("Unique Characters per Split", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Character Vocabulary Size", fontsize=11)
    for bar in bars3:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2.0, yval + 2, f"{yval}", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plot_file1 = PLOTS_DIR / "split_distribution.png"
    plt.savefig(plot_file1, dpi=300)
    plt.close()
    print(f"Saved split distribution visualization to {plot_file1}")

    # Plot 2: Line Length Distribution Histogram
    plt.figure(figsize=(10, 5))
    sns.kdeplot(train_df['char_count'], label=f"Train (Mean: {train_df['char_count'].mean():.1f})", color='#2b5c8f', fill=True, alpha=0.3, bw_adjust=1.2)
    sns.kdeplot(val_df['char_count'], label=f"Val (Mean: {val_df['char_count'].mean():.1f})", color='#e67e22', fill=True, alpha=0.3, bw_adjust=1.2)
    sns.kdeplot(test_df['char_count'], label=f"Test (Mean: {test_df['char_count'].mean():.1f})", color='#27ae60', fill=True, alpha=0.3, bw_adjust=1.2)

    plt.title("Line Length Distribution (Characters per Line)", fontsize=13, fontweight='bold')
    plt.xlabel("Line Character Length", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.legend(fontsize=11)
    plt.tight_layout()

    plot_file2 = PLOTS_DIR / "line_length_distribution.png"
    plt.savefig(plot_file2, dpi=300)
    plt.close()
    print(f"Saved line length distribution visualization to {plot_file2}")

if __name__ == "__main__":
    split_dataset_writer_independent()
