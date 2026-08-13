"""
Evaluation Module for Bangla-HTR.
Evaluates model performance on validation/test datasets, computing CER, WER, and accuracy metrics.
"""

import sys
import json
import pandas as pd
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import PREDICTIONS_DIR, DEVICE
from src.train_utils import compute_cer, compute_wer

import torch
from src.decoder import greedy_ctc_decode
from src.metrics import calculate_cer, calculate_wer, calculate_exact_match

def evaluate_model(model, dataloader, vocab, device=DEVICE, save_csv: bool = True):
    """
    Runs model evaluation on given dataloader, computes CER, WER, and exact accuracy.
    Optionally saves test predictions CSV.
    """
    model.eval()
    all_gt = []
    all_pred = []
    records = []

    print("Evaluating model across dataset...")
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            gt_texts = batch["transcriptions"]
            metadata = batch.get("metadata", batch.get("input_metadata", []))

            input_lengths = batch["input_lengths"].to(device)
            logits = model(images, input_lengths=input_lengths)
            pred_texts = greedy_ctc_decode(logits, vocab, input_lengths)

            for i in range(len(gt_texts)):
                gt = gt_texts[i]
                pred = pred_texts[i]
                all_gt.append(gt)
                all_pred.append(pred)

                sample_cer = calculate_cer(gt, pred)
                sample_wer = calculate_wer(gt, pred)
                sample_em = calculate_exact_match(gt, pred)

                meta = metadata[i] if i < len(metadata) else {}
                records.append({
                    "image_path": meta.get("image_path", ""),
                    "writer_id": meta.get("writer_id", ""),
                    "line_id": meta.get("line_id", ""),
                    "ground_truth": gt,
                    "prediction": pred,
                    "CER": sample_cer,
                    "WER": sample_wer,
                    "exact_match": sample_em
                })

    cer = calculate_cer(all_gt, all_pred)
    wer = calculate_wer(all_gt, all_pred)
    exact_match = calculate_exact_match(all_gt, all_pred)

    results = {
        "CER": float(cer),
        "WER": float(wer),
        "exact_match": float(exact_match),
        "total_samples": len(all_gt)
    }

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    if save_csv:
        pred_df = pd.DataFrame(records)
        csv_out = PREDICTIONS_DIR / "test_predictions.csv"
        pred_df.to_csv(csv_out, index=False, encoding="utf-8")
        print(f"Saved test predictions to {csv_out} ({len(pred_df)} rows)")

    out_file = PREDICTIONS_DIR / "evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Evaluation finished. CER: {cer:.4f}, WER: {wer:.4f}, Exact Match: {exact_match:.2f}%")
    return results, records

if __name__ == "__main__":
    print("Evaluate module ready.")
