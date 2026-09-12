# V10 final optimization experiment

V10 retains the existing `ResNet -> temporal refiner -> Transformer -> character /
grapheme CTC` architecture. The final stage starts from the completed epoch-80
best weights, resets only optimizer/scheduler/scaler state, and uses a
discriminative warmup-cosine recovery schedule with validation-CER early stopping.

The requested `CER < 0.05` and `WER < 0.20` values are research targets, not hard-coded
claims. Model selection uses validation CER first, then grapheme CER, WER, exact
accuracy (higher is better), and validation loss as deterministic tie-breakers. The
held-out test must remain sealed until the configuration, checkpoint, and decoder are
frozen.

## Colab training

Open `notebooks/V10_high_accuracy_seed42_FINAL.ipynb` after uploading
`V10_high_accuracy_seed42_FINAL.zip` to Drive. The notebook performs Drive mount,
dataset discovery, writer-overlap preflight, validation-only baseline checking,
and live unbuffered training. It normally writes the final run to:

`/content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42`

For a local smoke test, use:

```bash
python scripts/train_v10.py \
  --config configs/v10_final_optimization.yaml \
  --init-checkpoint /content/drive/MyDrive/V10_high_accuracy_seed42/best_model.pt \
  --restart-optimization \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_final_smoke_seed42 \
  --smoke-test
```

The full command used by the notebook is:

```bash
python -u scripts/train_v10.py \
  --config /content/v10_final_optimization_runtime.yaml \
  --init-checkpoint /content/drive/MyDrive/V10_high_accuracy_seed42/best_model.pt \
  --restart-optimization \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42
```

Resume only from V10's `last_model.pt`:

```bash
python -u scripts/train_v10.py \
  --config /content/v10_final_optimization_runtime.yaml \
  --resume /content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42/last_model.pt \
  --run-dir /content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42
```

## Validation-only reporting

After training, inspect `best_metrics.json`, `training_history.json`,
`character_confusions.json`, `grapheme_confusions.json`, and
`optimization_config.json`. The notebook renders the validation plots and top
confusions and exports a validation-artifact ZIP. It never opens the test split.

```bash
python scripts/compare_decoders.py \
  --checkpoint /content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42/best_model.pt \
  --beam-widths 5 10 20 30 \
  --output /content/drive/MyDrive/bangla-htr/experiments/V10_final_optimization_seed42/decoder_validation.json
```

Repeat full training with seeds 123 and 2026 by overriding `experiment.seed` and using
new run directories. Freeze the winning validation protocol before test evaluation.
