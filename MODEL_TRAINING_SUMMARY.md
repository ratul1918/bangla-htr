# Bangla Handwritten Text Recognition (Bangla-HTR) — Model Training & Technical Status Report

This report documents the architectural design, implementation details, training infrastructure, bug fixes, and output specifications for the **Bangla-HTR** project on the **BN-HTRd Benchmark Dataset**.

---

## 1. Project & Model Specifications

- **Task**: Offline Line-Level Bangla Handwritten Text Recognition (HTR)
- **Dataset**: BN-HTRd Benchmark Dataset (V4, 9,432 lines)
- **Splits**: Writer-Independent (0% Writer Overlap)
  - Train: 7,544 lines (80%)
  - Val: 944 lines (10%)
  - Test: 944 lines (10%)
- **Model Architecture**: ResNet-18 CNN + 2-Layer Transformer Encoder + Linear Layer + CTC Loss
- **Vocabulary**: 169 tokens (including CTC `<BLANK>` index 0 and `<UNK>` token)
- **Target Hardware**: Apple Silicon M3 (MPS) / CPU Fallback (`PYTORCH_ENABLE_MPS_FALLBACK=1`)

---

## 2. Resolved Issues & System Hardening

1. **`save_checkpoint()` Keyword Argument Mismatch**:
   - Fixed `save_checkpoint()` in `src/train.py` to support both dictionary state dicts (`save_checkpoint(state_dict, is_best=True, filepath=path)`) and multi-argument signatures (`save_checkpoint(model, optimizer, epoch, val_loss, val_cer, filepath)`).

2. **Module Import Caching in Notebook**:
   - Integrated automatic `sys.modules` cache clearing for all `src.*` modules at the beginning of `notebooks/05_model_training.ipynb` to guarantee code updates take effect immediately.

3. **`BanglaVocabulary.to_dict()` Method**:
   - Added `to_dict()` method and `@property def blank_idx` / `@property def unk_idx` getters to `BanglaVocabulary` in `src/vocabulary.py`.

4. **CTCLoss Initialization Signature (`get_ctc_loss_fn`)**:
   - Updated `get_ctc_loss_fn` in `src/losses.py` to flexibly accept `blank_index`, `blank_idx`, or `blank` keyword arguments alongside `zero_infinity=True`.

5. **`batch["metadata"]` Key Alias**:
   - Updated `ctc_dynamic_collate_fn` in `src/dataset.py` to include `"metadata"` as a direct alias for `"input_metadata"`.

6. **Default Training Configuration**:
   - Configured `NUM_EPOCHS = 5` (configurable up to 30) and `RUN_TRAINING = True` in `notebooks/05_model_training.ipynb`.

---

## 3. Directory & Output Artifacts

Upon running `notebooks/05_model_training.ipynb`, the following artifacts are generated:

| Artifact | Location | Description |
| :--- | :--- | :--- |
| **Best Model Checkpoint** | `checkpoints/best_model.pt` | Saved weights, optimizer, scheduler, val metrics & vocab dict |
| **Training Metrics Log** | `outputs/training_history.csv` | Per-epoch loss, CER, WER, Exact Match, LR, & runtime |
| **Run Summary JSON** | `outputs/training_summary.json` | Dataset counts, hyperparameter configuration, & device info |
| **Test Predictions CSV** | `outputs/predictions/test_predictions.csv` | Line-by-line ground truth vs prediction with CER, WER, & Exact Match |
| **Loss Curves** | `outputs/results/training_loss_curve.png` | Training vs Validation CTC loss convergence |
| **CER Curve** | `outputs/results/validation_cer_curve.png` | Character Error Rate progression plot |
| **WER Curve** | `outputs/results/validation_wer_curve.png` | Word Error Rate progression plot |
| **Learning Rate Curve** | `outputs/results/learning_rate_curve.png` | Cosine Annealing learning rate decay plot |

---

## 4. Execution Commands

- **Run Training Notebook**: Open [notebooks/05_model_training.ipynb](file:///Users/rafiurrahman/Desktop/BN-HTrd/bangla-htr/notebooks/05_model_training.ipynb) and select **Run All**.
- **Regenerate Notebook**: `python3 src/generate_notebook_05.py`
- **Run Unit Tests**: `python3 -m unittest discover -s tests`

---

*Status: 100% Ready for Model Training & Evaluation.*
