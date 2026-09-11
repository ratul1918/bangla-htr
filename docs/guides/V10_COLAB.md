# V10 high-accuracy experiment

V10 retains the proposed `ResNet/CNN -> visual sequence -> Transformer -> prediction
head -> CTC` architecture. It adds a residual temporal refiner before the Transformer,
stronger train-only writer augmentation, more regularization, exact V9 warm-starting,
100 maximum epochs with patience-based stopping, and per-epoch checkpoints.

The requested `CER < 0.05` and `WER < 0.20` values are research targets, not hard-coded
claims. Model selection uses validation CER only. The held-out test must remain sealed
until the configuration, checkpoint, and decoder are frozen.

## Colab training

From the project root, first run a smoke test:

```bash
python scripts/train_v10.py \
  --config configs/v10_high_accuracy.yaml \
  --init-checkpoint /content/drive/MyDrive/bangla-htr/experiments/V9_grapheme_error_aware_seed42/best_model.pt \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_smoke_seed42 \
  --smoke-test
```

Then run the full seed-42 experiment in a new directory:

```bash
python scripts/train_v10.py \
  --config configs/v10_high_accuracy.yaml \
  --init-checkpoint /content/drive/MyDrive/bangla-htr/experiments/V9_grapheme_error_aware_seed42/best_model.pt \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42
```

Resume only from V10's `last_model.pt`:

```bash
python scripts/train_v10.py \
  --config configs/v10_high_accuracy.yaml \
  --resume /content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42/last_model.pt \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42
```

## Validation-only decoder selection

After training, compare greedy and beam widths without opening the test set:

```bash
python scripts/compare_decoders.py \
  --checkpoint /content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42/best_model.pt \
  --beam-widths 5 10 20 30 \
  --output /content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42/decoder_validation.json
```

Repeat full training with seeds 123 and 2026 by overriding `experiment.seed` and using
new run directories. Freeze the winning validation protocol before test evaluation.
