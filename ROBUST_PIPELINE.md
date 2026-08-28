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

## Colab robustness fine-tuning

After the verified dataset and corrected metadata variables are available:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(PROJECT_DIR))
from src.configuration import load_config, save_config

runtime = load_config(PROJECT_DIR / "configs/robust_finetune_v2.yaml")
runtime["data"].update(
    root=str(DATA_ROOT),
    train_csv=str(CORRECTED_METADATA / "train.csv"),
    val_csv=str(CORRECTED_METADATA / "val.csv"),
    test_csv=str(CORRECTED_METADATA / "test.csv"),
)
runtime["experiment"]["output_dir"] = str(DRIVE_PROJECT / "experiments")
runtime["training"].update(
    device="cuda",
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
)
ROBUST_CONFIG = Path("/content/robust_finetune_v2.yaml")
save_config(runtime, ROBUST_CONFIG)
```

Run a checkpoint-compatible smoke test before the full candidate:

```python
import subprocess
import sys

subprocess.run(
    [
        sys.executable, "-u", str(PROJECT_DIR / "scripts/train.py"),
        "--config", str(ROBUST_CONFIG),
        "--init-checkpoint", str(BASELINE_BEST_CHECKPOINT),
        "--smoke-test",
    ],
    cwd=PROJECT_DIR,
    check=True,
)
```

Then start the 12-epoch validation-controlled candidate:

```python
subprocess.run(
    [
        sys.executable, "-u", str(PROJECT_DIR / "scripts/train.py"),
        "--config", str(ROBUST_CONFIG),
        "--init-checkpoint", str(BASELINE_BEST_CHECKPOINT),
    ],
    cwd=PROJECT_DIR,
    check=True,
)
```

The experiment writes to a new run directory. The source model weights are
loaded while optimizer, scheduler, history, and early stopping start fresh.

## Promotion gates

Baseline validation: CER `0.1453`, WER `0.3254`.

Promote a candidate only when validation reaches approximately CER `<= 0.13`,
WER `<= 0.29`, prediction/reference length remains near 1, and writer-level
results improve broadly. Stop after four stagnant epochs. Do not evaluate the
test split during this loop.

If height-64 robustness fine-tuning passes, repeat as a separate experiment
with `configs/robust_finetune_v2_height96.yaml`. Do not combine both changes in
one comparison.
