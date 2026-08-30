# Local GPU training runbook

This runbook is the shortest reliable path from the original nested BN-HTRd ZIP to a resumable local NVIDIA-GPU experiment.

## 1. Prepare the environment

Create and activate a Python 3.10-3.14 virtual environment. Install a CUDA-enabled PyTorch build compatible with the installed NVIDIA driver, then run:

```bash
python -m pip install -e .
python scripts/check_gpu.py
```

Do not start a long run unless the check ends with `LOCAL GPU CHECK PASS`.

## 2. Extract and validate BN-HTRd

```bash
python scripts/extract_dataset.py --archive "/absolute/path/to/download.zip"
python scripts/rebuild_metadata.py
python scripts/verify_dataset.py
```

The extractor supports both the outer Mendeley-style download and a direct full-dataset ZIP. It refuses to overwrite an existing `data/raw/BN-HTR_Dataset` directory. This protects a previously extracted dataset from accidental deletion.

For an already extracted dataset in a different location:

```bash
python scripts/rebuild_metadata.py --data-root /data/bn-htr
python scripts/verify_dataset.py --data-root /data/bn-htr
```

The supplied root must directly contain `BN-HTR_Dataset`.

## 3. Smoke test

```bash
python -u scripts/train.py \
  --data-root /data/bn-htr \
  --smoke-test \
  --run-dir experiments/smoke_local_gpu
```

The smoke test exercises real image loading, CNN/BiLSTM forward pass, checked CTC loss, backward pass, decoding, checkpoint save, and checkpoint reload.

## 4. Start training

```bash
python -u scripts/train.py \
  --data-root /data/bn-htr \
  --epochs 100 \
  --batch-size 1 \
  --num-workers 4 \
  --run-dir experiments/crnn_seed42
```

The epoch count is a target, not proof of readiness. The run can stop earlier through validation-CER early stopping. If GPU memory permits, increase `--batch-size`; otherwise leave it at 1 and keep gradient accumulation.

Each run directory contains:

```text
best_model.pt          lowest validation CER
last_model.pt          most recent resumable state
config.yaml            exact resolved configuration
vocabulary.json        exact training-only token mapping
environment.json       Python, package, seed, and GPU metadata
ctc_feasibility.json   alignment audit
ctc_exclusions.csv     declared infeasible rows
metrics.csv/json       complete de-duplicated epoch history
training_curves.*      loss and error plots
```

## 5. Resume safely

```bash
python -u scripts/train.py \
  --epochs 120 \
  --resume experiments/crnn_seed42/last_model.pt
```

The resume checkpoint's parent directory is always reused. The command refuses a different `--run-dir`, a mismatched vocabulary, a target epoch below the saved epoch, or accidental overwrite of an existing checkpoint.

## 6. Final evaluation

```bash
python scripts/evaluate.py \
  --checkpoint experiments/crnn_seed42/best_model.pt \
  --output-dir results/crnn_seed42
```

Run held-out test evaluation only after the model configuration and decoding settings are frozen. Report corpus CER and WER together with writer-level results and the declared CTC exclusions.

## Troubleshooting

- CUDA unavailable: the installed PyTorch build is CPU-only, the NVIDIA driver is missing, or the process cannot access the GPU.
- Out of memory: lower `--batch-size`; do not reduce image width merely to hide CTC feasibility errors.
- No visible progress: use `python -u`; training and validation use live `tqdm` bars and print a complete epoch summary.
- Training interrupted: resume `last_model.pt`; do not initialize a new run from it.
- Validation worsens while train loss falls: this is overfitting; use `best_model.pt`, not the last epoch.
