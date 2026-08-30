# Bangla Handwritten Text Recognition

A local-GPU training and inference pipeline for the BN-HTRd dataset. The implementation follows the attached project guide's two-stage design:

```text
page image -> classical line segmentation -> line images
line image -> CNN -> 2-layer BiLSTM -> CTC -> Bangla text
```

The repository reconstructs line labels from BN-HTRd word-level XLSX ground truth, creates writer-independent train/validation/test splits, trains resumable CRNN checkpoints, selects the best checkpoint by validation CER, reports CER/WER, recognizes individual lines or full pages, and exposes an optional Gradio app.

## Local NVIDIA GPU quick start

Requirements: Linux or Windows with an NVIDIA GPU and driver, Python 3.10-3.14, Git, and enough disk space for BN-HTRd plus checkpoints.

```bash
git clone https://github.com/ratul1918/bangla-htr.git
cd bangla-htr

python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA-enabled `torch` and `torchvision` wheels appropriate for the machine from the official PyTorch installer, then install this project:

```bash
python -m pip install -e .
python scripts/check_gpu.py
```

`LOCAL GPU CHECK PASS` confirms that PyTorch can allocate CUDA memory and execute a kernel. A CPU-only PyTorch installation is rejected by the default local training configuration.

## Dataset preparation

The original download is an outer ZIP containing `BN-HTR_Dataset.zip`, `Sample_Small.zip`, and `Automatic_Annotation.zip`. The extractor deliberately selects only the full dataset archive:

```bash
python scripts/extract_dataset.py --archive "/path/to/BN-HTRd download.zip"
python scripts/rebuild_metadata.py
python scripts/verify_dataset.py
```

Afterward, the expected local layout is:

```text
data/
├── raw/
│   └── BN-HTR_Dataset/
│       ├── Segmentation_Images/
│       │   ├── Lines/
│       │   └── Words/
│       └── Recognition_Ground_Truth_Texts/
└── metadata/
    ├── train.csv
    ├── val.csv
    ├── test.csv
    └── metadata_exclusions.csv
```

Raw data and generated metadata are intentionally ignored by Git. `rebuild_metadata.py` groups ordered word crops by line prefix, reads the corresponding XLSX word labels, joins them into line transcriptions, and preserves writer-wise separation. `verify_dataset.py` blocks training on writer/path leakage, broken images, unsafe labels, vocabulary problems, or undocumented CTC-infeasible samples.

## Train locally

First run the end-to-end smoke test:

```bash
python -u scripts/train.py --smoke-test --run-dir experiments/smoke_local_gpu
```

Choose the epoch target when training starts; it is not hard-coded into the codebase:

```bash
python -u scripts/train.py \
  --epochs 100 \
  --run-dir experiments/crnn_seed42
```

Tune memory and input loading for the machine without editing YAML:

```bash
python -u scripts/train.py \
  --epochs 60 \
  --batch-size 2 \
  --num-workers 8 \
  --run-dir experiments/crnn_seed42
```

The default effective batch is `batch_size 1 x gradient_accumulation_steps 8`, mixed precision is enabled on CUDA, and every epoch displays batch progress followed by train loss, validation loss, CER, WER, exact accuracy, learning rate, and elapsed time.

Resume after interruption by setting the new total target epoch:

```bash
python -u scripts/train.py \
  --epochs 100 \
  --resume experiments/crnn_seed42/last_model.pt
```

Resume restores model, optimizer, scheduler, AMP scaler, full history, vocabulary, best validation CER, and early-stopping state. `best_model.pt` is selected only by validation CER; the held-out test split is not evaluated during training.

## Evaluate and use the model

Evaluate exactly once after model and decoder choices are frozen:

```bash
python scripts/evaluate.py \
  --checkpoint experiments/crnn_seed42/best_model.pt \
  --output-dir results/crnn_seed42
```

Recognize one line, a folder, or a single-column page:

```bash
python scripts/infer.py --checkpoint experiments/crnn_seed42/best_model.pt --image line.png
python scripts/infer.py --checkpoint experiments/crnn_seed42/best_model.pt --folder line_images/
python scripts/infer.py --checkpoint experiments/crnn_seed42/best_model.pt --page page.png
```

Run segmentation separately when line crops need inspection or correction:

```bash
python scripts/segment_lines.py --page page.png --output-dir results/page_lines
```

Launch the optional application:

```bash
python -m pip install -r requirements-app.txt
python scripts/launch_app.py --checkpoint experiments/crnn_seed42/best_model.pt
```

## Important training rules

- Keep train, validation, and test writers disjoint.
- Build the vocabulary from training labels only.
- Use validation CER for checkpoint selection and early stopping.
- Do not infer that a model is ready from epoch count alone. Continue only while validation CER/WER improve, and retain the best checkpoint.
- Never tune architecture, augmentation, or decoding on the test split.
- Inspect the detected-line preview for full-page inference; the classical segmenter is intended for single-column pages and can fail on touching or curved lines.

See [LOCAL_GPU_TRAINING.md](LOCAL_GPU_TRAINING.md) for the operational checklist and [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the PDF-to-code mapping.

## Development checks

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

The codebase does not commit datasets, checkpoints, generated metrics, plots, or machine-specific paths.
