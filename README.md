# Bangla Handwritten Text Recognition Research Framework

This repository provides a reproducible, writer-independent framework for offline Bangla handwritten text recognition (HTR). It supports variable-length words and lines with three directly comparable CTC systems:

Quality-aware line/page inference, validation-only failure analysis, the
clean-line regression suite, and reset-state robustness fine-tuning are
documented in [`ROBUST_PIPELINE.md`](ROBUST_PIPELINE.md).
 
- CNN → BiLSTM → CTC
- ResNet-18 → BiLSTM → CTC
- ResNet-18 → Transformer Encoder → CTC 

The code is ready for controlled experiments; it does **not** claim unmeasured accuracy. Full baseline and ablation training has not been run with this refactored framework.

## Dataset and split protocol

The checked-in code expects CSV files with at least `image_path` and `text`; `writer_id` is required for writer-independent verification and writer-level analysis. Correctly parsed local metadata contains 14,100 complete line samples from 149 usable writers:

| Split | Samples | Writers |
|---|---:|---:|
| Train | 11,082 | 119 |
| Validation | 1,626 | 15 |
| Test | 1,392 | 15 |

The actual local data differs from the 21,234-word/260-writer description in the original brief. No sample was redistributed. The current split has zero writer and image-path overlap. The metadata rebuild excludes 284 incomplete or contradictory annotations; writer 84 is unusable because its workbook contains another writer's IDs. With codepoint tokenization, whole-dataset CTC diagnostics identify 132 additional rows (119 train, 3 validation, 10 test) whose label cannot align to the resized image. These rows are excluded consistently through a per-run `ctc_exclusions.csv` manifest—not deleted, silently skipped, or made feasible by label-dependent stretching. Run the complete byte-hash, image-integrity, and CTC validation before training:

```bash
python scripts/verify_dataset.py --config configs/colab_verified.yaml
```

The BN-HTRd XLSX files can contain rich-text shared strings. Always regenerate
metadata with `scripts/rebuild_metadata.py`; training now refuses labels that
still contain filename-like word IDs. The guarded Colab sequence is documented
in [`COLAB_VERIFIED.md`](COLAB_VERIFIED.md).

Training refuses serious writer or path leakage unless the configuration explicitly opts out. CTC-infeasible rows follow the declared `data.ctc_infeasible_policy`; the default research protocol is `exclude_with_manifest`, shared across baselines. Do not tune architecture, decoding, or augmentation using the test set. Use training for weight updates, validation for early stopping and model selection, and test exactly after the configuration is frozen.

## Research design

Text is normalized with Unicode NFC and tokenized into extended grapheme clusters using Unicode `\X` semantics. This keeps Bangla vowel signs, diacritics, and conjunct behavior together more faithfully than codepoint tokenization. The vocabulary is built only from training labels, saved with each run, and embedded in every checkpoint.

Images are converted to grayscale, resized to a fixed height while preserving aspect ratio, normalized, and padded only to the widest image in a batch. Augmentation is conservative and training-only. The ResNet encoder retains horizontal resolution (stride 8 instead of the usual 32), and CTC feasibility accounts for adjacent repeated tokens. Infeasible samples raise a diagnostic error; labels are never silently truncated and images are never stretched merely to hide an alignment failure.

Checkpoints are selected by lowest validation CER and contain model, optimizer, scheduler, scaler, complete configuration, exact vocabulary, history, and early-stopping state. All metrics are corpus-aggregated using the correct denominators.

## Installation

Python 3.10–3.14 is supported. Create an isolated environment and install the appropriate PyTorch build for the machine, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA is selected first, then Apple MPS, then CPU. Mixed precision is enabled only for CUDA. DataLoader defaults are safe for macOS and can be raised in YAML on Linux.

## Repository layout

```text
configs/                 baseline, proposed-model, and ablation YAML files
data/metadata/           local CSV splits and generated vocabulary (not committed)
src/data/                grapheme vocabulary, transforms, dataset, collate, validation
src/models/              CNN/ResNet encoders, BiLSTM/Transformer heads, model factory
src/losses/              checked CTC objective
src/decoding/            greedy and prefix-beam CTC decoders
src/metrics/             corpus CER/WER/exact metrics and length analysis
src/training/            optimizer, scheduler, checkpointing, early stopping, trainer
src/evaluation/          writer, error, complexity, and statistical analysis
src/visualization/       publication-oriented PNG/PDF figures
scripts/                 verification, training, evaluation, inference, orchestration
notebooks/               thin research demonstrations importing from src
experiments/             unique training runs (not committed)
results/                 measured evaluation tables (not committed)
plots/                   generated PNG/PDF figures (not committed)
tests/                   unit and pipeline tests
```

Raw images, split CSVs, checkpoints, and generated results are intentionally excluded from Git because the dataset is large and checkpoints exceed GitHub's normal file limit. Configure paths in `configs/base.yaml`; no source file contains a machine-specific absolute path.

## Vocabulary and verification

```bash
python scripts/build_vocab.py --config configs/transformer_ctc.yaml
python scripts/verify_dataset.py --config configs/transformer_ctc.yaml
python -m pytest
```

For a quicker validation that skips byte hashing but still checks split integrity:

```bash
python scripts/verify_dataset.py --config configs/transformer_ctc.yaml --skip-hashes
```

## Smoke test and one-batch debugging

Run the smoke test before any long experiment. It loads real samples, performs forward and backward passes, computes finite CTC loss, decodes predictions, saves a checkpoint, and reloads it:

```bash
python scripts/train.py --config configs/transformer_ctc.yaml --smoke-test
```

If a new model or tokenizer cannot reduce one deterministic batch, debug it before full training:

```bash
python scripts/train.py --config configs/transformer_ctc.yaml --overfit-one-batch
```

## Training

Run the experiments in the same split order:

```bash
python scripts/train.py --config configs/baseline_crnn.yaml
python scripts/train.py --config configs/baseline_bilstm.yaml
python scripts/train.py --config configs/transformer_ctc.yaml
```

Resume from a complete last checkpoint:

```bash
python scripts/train.py \
  --config configs/transformer_ctc.yaml \
  --resume experiments/RUN_NAME/last_model.pt
```

Override YAML values without editing the source config:

```bash
python scripts/train.py \
  --config configs/transformer_ctc.yaml \
  --set experiment.seed=123 \
  --set training.batch_size=2
```

Seeds 42, 123, and 2026 are recommended for final comparisons. `scripts/run_baselines.py` and `scripts/run_ablations.py` can orchestrate complete or smoke runs.

## Evaluation

After model and decoder choices are frozen on validation data:

```bash
python scripts/evaluate.py \
  --checkpoint experiments/RUN_NAME/best_model.pt \
  --decoder greedy
```

Validate all export paths on four samples without treating the output as a research result:

```bash
python scripts/evaluate.py \
  --checkpoint experiments/SMOKE_RUN/best_model.pt \
  --output-dir experiments/SMOKE_RUN/evaluation_smoke \
  --smoke-test
```

Beam width must be chosen on validation data, never on test:

```bash
python scripts/evaluate.py \
  --checkpoint experiments/RUN_NAME/best_model.pt \
  --decoder beam \
  --beam-width 10
```

Evaluation exports measured `final_metrics.json`, `test_predictions.csv`, `length_analysis.csv`, `writer_results.csv`, `writer_summary.json`, `error_analysis.csv`, `grapheme_confusions.csv`, `model_complexity.csv`, and `model_comparison.csv`. Length groups default to 1–3, 4–7, and 8+ graphemes. Writer metrics include macro mean, median, standard deviation, best writer, and worst writer. Plots are written as 300-DPI PNG and vector PDF where applicable.

CER and WER use corpus totals:

```text
CER = total grapheme substitutions + deletions + insertions
      ----------------------------------------------------
                    total reference graphemes

WER = total word substitutions + deletions + insertions
      ------------------------------------------------
                    total reference words
```

Exact/sequence accuracy is the fraction of complete normalized strings that match.

## Inference

```bash
python scripts/infer.py \
  --checkpoint experiments/RUN_NAME/best_model.pt \
  --image sample.png
```

Batch a folder and save `results/custom_predictions.csv`:

```bash
python scripts/infer.py \
  --checkpoint experiments/RUN_NAME/best_model.pt \
  --folder custom_test_images/
```

The displayed confidence is explicitly a mean maximum frame probability heuristic, not a calibrated CTC sequence probability.

## Ablations and statistical comparison

Configurations cover no augmentation, CNN versus ResNet, 2/4/6 Transformer layers, `d_model` 128/256/512, and grapheme versus codepoint tokenization. Evaluate each measured checkpoint, then aggregate seed-level JSON files:

```bash
python scripts/aggregate_results.py results/seed42.json results/seed123.json results/seed2026.json
```

Utilities in `src/evaluation/statistics.py` compute absolute improvements, relative error reductions, multi-seed means/standard deviations, and paired bootstrap CER confidence intervals. A confidence interval is produced only from actual paired predictions; the code never manufactures statistical significance.

## Notebooks

- `notebooks/dataset_analysis.ipynb`: split sizes, writers, grapheme/length distributions, image dimensions, and samples.
- `notebooks/model_training.ipynb`: device, config, model size, a forward pass, CTC shapes, and measured history.
- `notebooks/error_analysis.ipynb`: CER distribution, length/writer performance, edit types, and grapheme confusions.

The notebooks import modules from `src`; they do not duplicate training code.

## Current research status

The refactored framework has no fabricated paper results. Legacy checkpoints and outputs were created by the previous code and are not compatible evidence for the new grapheme vocabulary/model definitions. Re-run baselines under the new configs before making comparative claims. The discovered CTC exclusion population and train-only vocabulary OOV counts must be disclosed in any paper. See `CODEBASE_AUDIT.md` for the full audit and remaining risks.
