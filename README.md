# Bangla Handwritten Text Recognition — V10

Research-oriented, writer-independent Bangla handwritten text recognition
(HTR) using a fixed ResNet-18 visual encoder, temporal residual refinement,
Transformer sequence modelling, and character/grapheme CTC objectives.

This repository contains the complete training pipeline, validation metrics,
checkpoint continuation logic, Colab notebook, dataset checks, decoding tools,
tests, and research documentation. Datasets and learned checkpoints are not
stored in Git.

> **Current status:** the original seed-42 model has completed epoch 80. The
> final optimization stage is prepared to test whether validation performance
> can improve beyond the measured 8.27% CER and 28.11% WER. That continuation
> has not been run here, so this repository makes no claim about its eventual
> result.

## Model architecture

```mermaid
flowchart LR
    A[Variable-width Bangla line image] --> B[Grayscale, aspect-ratio resize,<br/>right padding, normalization]
    B --> C[Modified ResNet-18 visual encoder<br/>horizontal stride 8]
    C --> D[Mean pool feature-map height<br/>to a temporal sequence]
    D --> E[Linear projection +<br/>sinusoidal positions]
    E --> F[Temporal residual refiner<br/>depthwise Conv1D + pointwise Conv1D]
    F --> G[Transformer encoder<br/>padding-aware self-attention]
    G --> H[Primary character/codepoint<br/>CTC head]
    G --> I[Auxiliary grapheme-cluster<br/>CTC head]
    H --> J[Greedy or CTC prefix-beam<br/>decoding]
    I --> K[Training-only auxiliary signal]
```

The model consumes a normalized grayscale line image and emits frame-level CTC
logits. The ResNet retains horizontal detail by stopping width downsampling
after layer 2. Image widths are propagated through the encoder and used both by
CTC and by the Transformer padding mask. The two heads share the complete
visual/refinement/Transformer representation.

The V10 continuation does **not** replace the backbone, Transformer, heads,
hidden dimensions, vocabulary, or input/output semantics. Same-family
initialization verifies architecture metadata and checkpoint tensor shapes
before loading weights.

## Measured validation baseline

These values come from the completed run and are historical observations—not
projected final-stage results.

| Metric | Epoch 50 | Epoch 80 |
| --- | ---: | ---: |
| Character error rate (CER) | 0.086926 | 0.082736 |
| Grapheme CER | 0.121659 | 0.113824 |
| Word error rate (WER) | 0.297764 | 0.281073 |
| Exact sequence accuracy | 0.147602 | 0.153137 |
| Validation loss | 0.404896 | 0.404680 |

At epoch 80, the prediction/reference length ratio was `0.99523` and the
frame-level blank rate was `0.49789`. Character errors comprised 2,986
substitutions, 1,587 deletions, and 1,251 insertions. Training loss continued
to fall while validation loss plateaued, and the old scheduler reduced all
parameter-group learning rates to approximately `1e-7`.

## Final optimization stage

[`configs/v10_final_optimization.yaml`](configs/v10_final_optimization.yaml)
defines an epoch-81+ recovery experiment with:

- weights-only initialization from the best checkpoint through epoch 80;
- a fresh AdamW optimizer, AMP scaler, and warmup-cosine scheduler;
- discriminative learning rates for the visual encoder, Transformer,
  character head, grapheme head, and temporal refiner;
- group-specific learning-rate floors;
- a configurable visual-encoder freeze/unfreeze curriculum;
- target-length-normalized character and grapheme CTC losses;
- training-only handwriting augmentation;
- gradient clipping and deterministic seed controls;
- CER early stopping with lexicographic checkpoint tie-breakers: grapheme CER,
  WER, exact accuracy, then validation loss.

The optimization targets (`CER < 7%`, `WER < 25%`) are hypotheses to test, not
hard-coded or guaranteed outcomes.

## Data contract and leakage policy

The dataset is external to this repository. A metadata CSV must contain at
least:

```text
image_path,text
```

Writer-independent experiments should also provide `writer_id`; `sample_id` or
`line_id` is recommended for diagnostics. Relative image paths are resolved
against `data.root` and the metadata location.

During model selection, the trainer opens only the training and validation
manifests. It logs:

```text
TEST SET NOT ACCESSED DURING MODEL SELECTION
```

The held-out test set must remain sealed until the architecture, weights, and
decoder configuration are frozen. Validation/test transforms are deterministic
and never apply stochastic augmentation.

## Installation

Python 3.10–3.14 is supported. Install a CUDA-compatible PyTorch build for the
target GPU first when necessary.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,notebooks]'
```

Check the environment:

```bash
python scripts/check_gpu.py
python -m pytest -q
```

On Apple Silicon, explicitly use `training.device=cpu` for CTC smoke tests;
PyTorch MPS does not currently implement the CTC operator used here.

## Dataset preparation and preflight

Extract the official dataset and create/verify metadata using:

```bash
python scripts/extract_dataset.py --archive /absolute/path/to/dataset.zip
python scripts/rebuild_metadata.py --data-root /absolute/path/to/data-root
python scripts/verify_dataset.py --data-root /absolute/path/to/data-root
```

Before training, run the validation-only preflight with paths appropriate to
your machine:

```bash
python scripts/preflight.py \
  --config configs/v10_final_optimization.yaml \
  --set data.root=/absolute/path/to/data-root \
  --set data.train_csv=/absolute/path/to/train.csv \
  --set data.val_csv=/absolute/path/to/val.csv
```

The preflight checks manifest structure, writer/image-path overlap, image
availability, vocabulary construction, and CTC frame feasibility without
opening the test manifest.

## Continue from the epoch-80 checkpoint

Start a new final-stage run from `best_model.pt` while deliberately discarding
the exhausted optimizer/scheduler state:

```bash
python -u scripts/train_v10.py \
  --config configs/v10_final_optimization.yaml \
  --init-checkpoint /absolute/path/to/V10_high_accuracy_seed42/best_model.pt \
  --restart-optimization \
  --run-dir experiments/V10_final_optimization_seed42
```

Resume an interrupted final-stage run from its own `last_model.pt` without
resetting optimization:

```bash
python -u scripts/train_v10.py \
  --config configs/v10_final_optimization.yaml \
  --resume experiments/V10_final_optimization_seed42/last_model.pt \
  --run-dir experiments/V10_final_optimization_seed42
```

Do not use `--restart-optimization` for an ordinary interrupted-run resume.

## Google Colab workflow

The authoritative notebook is
[`notebooks/V10_high_accuracy_seed42_FINAL.ipynb`](notebooks/V10_high_accuracy_seed42_FINAL.ipynb).
The complete walkthrough is in
[`docs/guides/V10_COLAB.md`](docs/guides/V10_COLAB.md).

Before running it, place these resources in Google Drive:

```text
/content/drive/MyDrive/V10_high_accuracy_seed42_FINAL.zip
/content/drive/MyDrive/V10_high_accuracy_seed42/best_model.pt
/content/drive/MyDrive/V10_high_accuracy_seed42/last_model.pt
/content/drive/MyDrive/bangla-htr/metadata_corrected_v6/train.csv
/content/drive/MyDrive/bangla-htr/metadata_corrected_v6/val.csv
```

The notebook mounts Drive, discovers and extracts the dataset, reconstructs the
checkpoint-compatible runtime configuration, validates the epoch-80 model on
validation data, starts or resumes training with live output, and produces a
validation-only artifact summary.

Keep the original source-checkpoint directory available for notebook reruns.
Also monitor Drive capacity: the inherited V10 configuration currently retains
per-epoch checkpoints in addition to `best_model.pt` and `last_model.pt`.

### Pre-run cautions

The final continuation implementation is a research candidate rather than a
completed experiment. Before a long GPU run, verify the following against the
actual epoch-80 artifacts:

- preserve and compare the original train/validation manifest hashes—the
  current preflight proves internal separation but cannot prove that a newly
  supplied manifest is byte-identical to the source run;
- keep complete vocabulary metadata in both checkpoints; token order defines
  the CTC class mapping;
- retain the source checkpoint pair until the first final-stage `last_model.pt`
  has been written;
- confirm the resolved loss configuration, because the inherited V9
  configuration enables error-aware weighting;
- budget Drive space for per-epoch optimizer checkpoints, or explicitly disable
  that retention before starting the experiment.

## Checkpoints and generated artifacts

A completed or interrupted run directory can contain:

| Artifact | Purpose |
| --- | --- |
| `best_model.pt` | Best lexicographically selected validation checkpoint |
| `last_model.pt` | Latest resumable model/optimizer/scheduler/scaler state |
| `best_metrics.json` | Metrics and epoch associated with the best checkpoint |
| `training_history.json`, `metrics.csv` | Complete epoch history |
| `training_summary.json` | Final status, best epoch, targets, and stop reason |
| `optimization_config.json` | Optimizer, LR groups, loss weights, stages, and split metadata |
| `character_confusions.json` | Latest character-level S/D/I and confusion report |
| `grapheme_confusions.json` | Latest grapheme-level S/D/I and confusion report |
| `validation_diagnostics/` | Per-epoch metrics and confusion snapshots |
| `training_curves.png` | Training/validation loss and error curves |
| `ctc_feasibility.json`, `ctc_exclusions.csv` | CTC alignment audit |

Generated datasets, checkpoints, predictions, and experiment outputs are
excluded by `.gitignore`.

## Evaluation and decoding

Checkpoint selection during training uses deterministic greedy CTC decoding.
Validation-only decoder comparisons can be run separately:

```bash
python scripts/compare_decoders.py \
  --checkpoint experiments/V10_final_optimization_seed42/best_model.pt \
  --beam-widths 5 10 20 30 \
  --output experiments/V10_final_optimization_seed42/decoder_validation.json
```

Prefix-beam decoding and optional train-label-only n-gram shallow fusion live
under `src/decoding/`. Decoder parameters must be chosen exclusively from
validation results before any frozen test evaluation.

## Repository map

```text
configs/       versioned experiment and ablation configurations
data/          placeholders for local metadata; raw data is ignored
docs/          audits, guides, research notes, and release reports
notebooks/     Colab and analysis notebooks
scripts/       training, evaluation, inference, and data entry points
src/           reusable data/model/training/decoding implementation
tests/         unit, regression, and pipeline tests
```

Important implementation entry points:

| Area | Location |
| --- | --- |
| V10 model and checkpoint initialization | [`src/v10/model.py`](src/v10/model.py) |
| ResNet visual encoder | [`src/models/resnet_encoder.py`](src/models/resnet_encoder.py) |
| Transformer sequence head | [`src/models/sequence_heads.py`](src/models/sequence_heads.py) |
| Character/grapheme CTC loss | [`src/v9/loss.py`](src/v9/loss.py) |
| Training and continuation | [`scripts/train_v10.py`](scripts/train_v10.py), [`scripts/train_v9.py`](scripts/train_v9.py) |
| Scheduler | [`src/training/scheduler.py`](src/training/scheduler.py) |
| Transforms and augmentation | [`src/data/transforms.py`](src/data/transforms.py) |
| Validation diagnostics | [`src/v9/metrics.py`](src/v9/metrics.py) |
| Split and CTC validation | [`src/data/split_validator.py`](src/data/split_validator.py) |

## Documentation index

### Current V10 workflow

- [V10 Colab guide](docs/guides/V10_COLAB.md) — Drive layout, start, resume,
  validation reporting, and export.
- [V10 final implementation report](docs/releases/V10_FINAL_IMPLEMENTATION.md)
  — recovery-stage design and implementation map.
- [Project structure](docs/guides/PROJECT_STRUCTURE.md) — directory and
  responsibility map.
- [Robust pipeline guide](docs/guides/ROBUST_PIPELINE.md) — validation and
  reliability workflow.
- [Local GPU runbook](docs/guides/LOCAL_GPU_TRAINING.md) — local setup,
  dataset preparation, training, and troubleshooting.

### Historical design material

- [Research notes](docs/research/RESEARCH_NOTES.md) — earlier experiments and
  research rationale; measured values may describe pre-epoch-80 phases.
- [V9 audit](docs/audits/V9_AUDIT.md) — V8/V9 compatibility and design record.
- [V8 Colab guide](docs/guides/V8_COLAB.md) — superseded V8 workflow retained
  for reproducibility.

## Verification status

The latest local verification completed:

```text
126 passed, 2 skipped
```

The skipped tests require a real external vocabulary artifact. Python
compilation, notebook JSON/code-cell parsing, synthetic CPU continuation, and
portable ZIP integrity checks also passed. A synthetic interrupted-vs-
uninterrupted comparison produced identical model, optimizer, and scheduler
states apart from wall-clock timing fields.

These checks validate software behavior; they do not substitute for the final
GPU experiment on the real writer-independent dataset.

## Citation and license

If this repository is used in a paper, report the exact configuration,
checkpoint provenance, train/validation manifest hashes, seed, dependency
versions, decoder settings, and whether the held-out test was accessed.

The source code is released under the [MIT License](LICENSE).
