# Robust input and fine-tuning workflow

The corrected epoch-19 checkpoint recognizes clean, tightly cropped lines but
degrades on scanner artifacts, neighboring-line fragments, and unseen writers.
This workflow improves the input boundary and robustness without tuning on the
already-reported test split.

## Rules

- Preserve the existing 25-epoch run as the immutable baseline.
- Use validation diagnostics for every implementation and decoder decision.
- Use `--init-checkpoint`, not `--resume`, for robustness fine-tuning. It loads
  model weights and resets optimizer, scheduler, history, and early stopping.
- Run height 64 first. Height 96 is a separate, more expensive ablation.
- Frame confidence is an uncalibrated diagnostic, never recognition accuracy.

## Validation-only failure report

```bash
python -u scripts/evaluate_validation.py \
  --checkpoint /path/to/best_model.pt \
  --output-dir /path/to/run/validation_diagnostics \
  --decoder greedy \
  --cleanup
```

This exports validation predictions, the worst 100 lines, grapheme confusions,
writer/length/width/quality groups, text-band groups, and CTC exclusions. It
does not load the test CSV.

After greedy cleanup is measured, prefix-beam and a training-label-only token
language model can be compared on validation:

```bash
python -u scripts/evaluate_validation.py \
  --checkpoint /path/to/best_model.pt \
  --output-dir /path/to/run/validation_beam_lm \
  --decoder beam \
  --beam-width 10 \
  --lm-order 3 \
  --lm-weight 0.2 \
  --word-bonus 0.0 \
  --cleanup
```

Beam width and fusion weights are validation hyperparameters. Do not sweep
them on the test split. The validation export also contains a confidence
reliability table; frame confidence must remain labelled uncalibrated.

## Quality-aware inference

One line:

```bash
python -u scripts/infer.py \
  --checkpoint /path/to/best_model.pt \
  --image /path/to/line.png
```

One single-column page:

```bash
python -u scripts/infer.py \
  --checkpoint /path/to/best_model.pt \
  --page /path/to/page.png \
  --output results/page_predictions.csv \
  --preview results/page_line_detection.png
```

The page preview must be inspected. Curved, multi-column, or overlapping pages
still require a learned detector or manual crop correction.

## Gradio prototype

```bash
python -m pip install -r requirements-app.txt
python -u scripts/launch_app.py \
  --checkpoint /path/to/best_model.pt \
  --share
```

The app supports a clean line or an initial single-column full-page mode. It
shows processed crops and explicit quality warnings.

## Ten-line clean smoke suite

Place user-owned `01.png` through `10.png` beside a verified copy of
`data/clean_line_suite/manifest.example.csv`, then run:

```bash
python -u scripts/evaluate_clean_suite.py \
  --checkpoint /path/to/best_model.pt \
  --manifest /path/to/clean_suite/manifest.csv \
  --output-dir /path/to/run/clean_line_suite
```

The suite is a regression smoke check, not a replacement for writer-independent
validation.

## Colab V3 robustness fine-tuning

V2 is retained only as a failed, auditable experiment. It applied a multi-angle
deskew search to every clean dataset sample, made validation incomparable with
the baseline, and took roughly 27--31 minutes per epoch. V3 keeps cleanup at the
external inference boundary and uses only mild random degradation in training.

After the verified dataset and corrected metadata variables are available:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(PROJECT_DIR))
from src.configuration import load_config, save_config

runtime = load_config(PROJECT_DIR / "configs/robust_finetune_v3_pilot.yaml")
runtime["data"].update(
    root=str(DATA_ROOT),
    train_csv=str(CORRECTED_METADATA / "train.csv"),
    val_csv=str(CORRECTED_METADATA / "val.csv"),
    test_csv=str(CORRECTED_METADATA / "test.csv"),
)
runtime["experiment"]["output_dir"] = str(DRIVE_PROJECT / "experiments")
runtime["training"]["device"] = "cuda"
ROBUST_V3_CONFIG = Path("/content/robust_finetune_v3_pilot.yaml")
save_config(runtime, ROBUST_V3_CONFIG)
```

Copy only referenced dataset images from Drive to fast ephemeral storage. This
is resumable within the same runtime and does not alter Drive:

```python
project_path = str(PROJECT_DIR)
config_path = str(ROBUST_V3_CONFIG)

%cd $project_path
!PYTHONUNBUFFERED=1 python -u scripts/stage_dataset.py \
  --config "$config_path" \
  --destination /content/bangla_htr_dataset \
  --workers 4

runtime["data"]["root"] = "/content/bangla_htr_dataset"
save_config(runtime, ROBUST_V3_CONFIG)
```

Run a checkpoint-compatible smoke test with live output:

```python
checkpoint_path = str(BASELINE_BEST_CHECKPOINT)

!PYTHONUNBUFFERED=1 python -u scripts/train.py \
  --config "$config_path" \
  --init-checkpoint "$checkpoint_path" \
  --smoke-test
```

Then start only the three-epoch pilot, again with live output:

```python
!PYTHONUNBUFFERED=1 python -u scripts/train.py \
  --config "$config_path" \
  --init-checkpoint "$checkpoint_path"
```

Before epoch 1, the initialization guard evaluates the untouched checkpoint
through the exact V3 validation path. It aborts unless CER is at most `0.17`
and WER at most `0.36`. This prevents another long run with a damaged validation
pipeline. The source weights remain immutable while optimizer, scheduler,
history, and early stopping start fresh.

Only after the pilot passes the gates below, resume its own `last_model.pt` to
12 total epochs. Do not initialize from the baseline a second time:

```python
pilot_last_checkpoint = "/content/drive/MyDrive/bangla-htr/experiments/<V3-RUN>/last_model.pt"

!PYTHONUNBUFFERED=1 python -u scripts/train.py \
  --config "$config_path" \
  --set training.epochs=12 \
  --resume "$pilot_last_checkpoint"
```

## Promotion gates

Baseline validation: CER `0.1453`, WER `0.3254`.

Authorize the 12-epoch continuation only if the three-epoch pilot has clean
validation CER `<= 0.15`, WER `<= 0.34`, prediction/reference length in
`[0.97, 1.03]`, and no collapse in exact accuracy. Promotion to the application
also requires improvement on a labelled noisy-line suite and broad writer-level
results; a tiny clean-metric tradeoff alone is not evidence of robustness.
Stop after three stagnant epochs. Do not evaluate the test split during this
loop.

Do not run height 96 until the height-64 V3 pilot and continuation pass. Keep
height changes as a separate ablation.
