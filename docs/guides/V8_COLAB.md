# Bangla HTR V8 — ordered Colab cells

Run these cells in order. Change only the Drive paths in Cell 3.

The V8 config uses `image.height: 80`, `image.min_width: 640`, and 8× horizontal
downsampling. A 640-pixel final canvas yields exactly 80 CTC input frames.

## 1. Mount Drive and extract the uploaded ZIP

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/bangla_htr_v8
!unzip -q /content/drive/MyDrive/bangla_htr_v8_ready.zip -d /content/bangla_htr_v8
%cd /content/bangla_htr_v8/bangla-htr-v8
```

## 2. Install dependencies

```python
!pip install -q -r requirements.txt
```

## 3. Configure Drive paths

```python
DATA_ROOT = "/content/drive/MyDrive/BN-HTRd"
TRAIN_CSV = f"{DATA_ROOT}/metadata/train.csv"
VAL_CSV = f"{DATA_ROOT}/metadata/val.csv"
TEST_CSV = f"{DATA_ROOT}/metadata/test.csv"
V7_BEST = "/content/drive/MyDrive/v7_experiments/v7_writer_generalization_seed42/best_model.pt"
V8_RUN = "/content/drive/MyDrive/v8_experiments/v8_grapheme_error_reduction_seed42"
```

## 4. Config and data preflight (never opens test CSV)

```python
!python -u scripts/preflight.py --config configs/v8_grapheme_error_reduction.yaml \
  --set data.root=$DATA_ROOT --set data.train_csv=$TRAIN_CSV --set data.val_csv=$VAL_CSV \
  --set data.test_csv=$TEST_CSV
```

## 5. V7 greedy versus beam validation (no retraining)

```python
!python -u scripts/compare_decoders.py --checkpoint $V7_BEST --beam-widths 5 10 25 \
  --output /content/drive/MyDrive/v8_experiments/v7_decoder_validation.json
```

## 6. V8 smoke test initialized from V7 weights

```python
!python -u scripts/train.py --config configs/v8_grapheme_error_reduction.yaml \
  --init-checkpoint $V7_BEST --smoke-test \
  --set data.root=$DATA_ROOT --set data.train_csv=$TRAIN_CSV --set data.val_csv=$VAL_CSV \
  --set data.test_csv=$TEST_CSV
```

## 7. Fresh V8 run from V7 model weights

```python
!python -u scripts/train.py \
  --config configs/v8_grapheme_error_reduction.yaml \
  --init-checkpoint $V7_BEST \
  --run-dir $V8_RUN \
  --set data.root=$DATA_ROOT --set data.train_csv=$TRAIN_CSV --set data.val_csv=$VAL_CSV \
  --set data.test_csv=$TEST_CSV
```

## 8. Safe resume after disconnection

```python
!python -u scripts/train.py --config configs/v8_grapheme_error_reduction.yaml \
  --resume $V8_RUN/last_model.pt --run-dir $V8_RUN \
  --set data.root=$DATA_ROOT --set data.train_csv=$TRAIN_CSV --set data.val_csv=$VAL_CSV \
  --set data.test_csv=$TEST_CSV
```

## 9. Average the retained top three checkpoints

```python
!python -u scripts/average_checkpoints.py --run-dir $V8_RUN \
  --output $V8_RUN/top3_averaged_model.pt
```

## 10. Frozen one-time test evaluation

Run once only after selecting the decoder from validation and freezing all settings.

```python
!python -u scripts/evaluate.py --checkpoint $V8_RUN/top3_averaged_model.pt \
  --decoder beam --beam-width 10 --one-time \
  --output-dir $V8_RUN/frozen_test_results
```
