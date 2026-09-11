# Bangla HTR V10

Writer-independent Bangla handwritten text recognition with reproducible CTC
training, validation-selected decoding, and guarded held-out evaluation.

The V10 architecture is:

```text
line image
  -> ResNet-18 visual encoder
  -> temporal residual refiner
  -> Transformer encoder
  -> character CTC head + auxiliary grapheme CTC head
```

The final seed-42 continuation workflow adds exactly 20 epochs to a completed
V10 run. It targets lower validation loss and WER with frozen ResNet BatchNorm
statistics, brief encoder freezing, target-length-normalized CTC, conservative
training augmentation, validation-loss scheduling, best-WER and best-loss
checkpoints, checkpoint averaging, and a train-label-only character 5-gram
language model for CTC prefix-beam decoding.

## Repository layout

```text
configs/                 experiment configurations
docs/audits/             model and pipeline audits
docs/guides/             local, Colab, and architecture guides
docs/research/           research rationale and sources
docs/releases/           complete release implementation reports
notebooks/               runnable analysis and Colab notebooks
scripts/                 training, evaluation, inference, and data CLIs
src/                     reusable Python package
tests/                   unit and pipeline regression tests
```

The complete final implementation report is
[`docs/releases/V10_FINAL_IMPLEMENTATION.md`](docs/releases/V10_FINAL_IMPLEMENTATION.md).
The runnable notebook is
[`notebooks/V10_high_accuracy_seed42_FINAL.ipynb`](notebooks/V10_high_accuracy_seed42_FINAL.ipynb).

## V10 Colab continuation

Upload the portable V10 code ZIP to Google Drive, open the final notebook in
Colab, enable a GPU runtime, and run the cells in order. The notebook accepts
either of these existing checkpoint directories:

```text
/content/drive/MyDrive/V10_high_accuracy_seed42
/content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42
```

The directory must contain `last_model.pt` and `best_model.pt`. An epoch-42
checkpoint normally continues through epoch 62. Interrupted runs resume from
the newest complete `last_model.pt` without extending the fixed endpoint.

See [`docs/guides/V10_COLAB.md`](docs/guides/V10_COLAB.md) for the workflow and
[`docs/research/RESEARCH_NOTES.md`](docs/research/RESEARCH_NOTES.md) for the
technical rationale.

## Validation gate

The notebook tunes model and decoder choices on validation data only. The
held-out test remains blocked until one frozen validation configuration jointly
achieves:

- CER no greater than 5%
- WER no greater than 15%
- exact sequence accuracy greater than 50%

The numerical targets are measured outcomes and cannot be guaranteed before
the GPU continuation and full validation run complete.

## Local checks

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

Before publication, the complete portable suite reported 120 passing tests and
two metadata-dependent skips. Dataset archives, generated metadata,
checkpoints, predictions, and experiment outputs are excluded from Git.

## Earlier workflows

- [`docs/guides/V8_COLAB.md`](docs/guides/V8_COLAB.md)
- [`docs/audits/V9_AUDIT.md`](docs/audits/V9_AUDIT.md)
- [`docs/guides/LOCAL_GPU_TRAINING.md`](docs/guides/LOCAL_GPU_TRAINING.md)
- [`docs/guides/ROBUST_PIPELINE.md`](docs/guides/ROBUST_PIPELINE.md)
- [`docs/guides/PROJECT_STRUCTURE.md`](docs/guides/PROJECT_STRUCTURE.md)
