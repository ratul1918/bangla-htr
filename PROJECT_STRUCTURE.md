# Project structure and guide mapping

The beginner PDF describes responsibilities as individual conceptual files. This repository keeps the same responsibilities in a modular package so training, evaluation, and inference share one implementation.

| Guide responsibility | Canonical implementation |
|---|---|
| Prepare line manifest from word-level XLSX labels | `scripts/rebuild_metadata.py`, `src/data/ground_truth.py` |
| Character/codepoint vocabulary | `src/data/vocabulary.py`, `scripts/build_vocab.py` |
| PyTorch dataset, preprocessing, augmentation | `src/data/dataset.py`, `src/data/transforms.py`, `src/data/collate.py` |
| CRNN: CNN + two-layer BiLSTM | `src/models/cnn_encoder.py`, `src/models/sequence_heads.py`, `src/models/ctc_models.py` |
| CTC loss and feasibility checks | `src/losses/ctc_loss.py`, `src/data/split_validator.py` |
| Training, validation CER/WER, checkpoints | `scripts/train.py`, `src/training/` |
| Held-out evaluation | `scripts/evaluate.py`, `src/evaluation/` |
| Line and folder inference | `scripts/infer.py`, `src/recognition.py` |
| Full-page line segmentation | `scripts/segment_lines.py`, `src/image_processing.py` |
| Page -> lines -> recognition -> text | `scripts/infer.py --page ...` |
| Application integration | `scripts/launch_app.py` |

Canonical repository layout:

```text
bangla-htr/
├── configs/
│   ├── base.yaml                 shared data/image/training settings
│   ├── baseline_crnn.yaml        CNN + BiLSTM + CTC architecture
│   └── local_gpu_crnn.yaml       strict CUDA workstation defaults
├── data/
│   ├── raw/                      extracted BN-HTRd (ignored)
│   └── metadata/                 generated writer-wise CSVs (ignored)
├── scripts/
│   ├── check_gpu.py              CUDA allocation and kernel preflight
│   ├── extract_dataset.py        nested ZIP extraction
│   ├── rebuild_metadata.py       XLSX word labels -> line manifests
│   ├── verify_dataset.py         leakage/image/vocabulary/CTC audit
│   ├── train.py                  configurable, resumable training CLI
│   ├── evaluate.py               frozen held-out evaluation
│   ├── infer.py                  line/folder/page recognition
│   ├── segment_lines.py          inspectable page line crops
│   └── launch_app.py             optional UI
├── src/
│   ├── data/                     input pipeline and vocabulary
│   ├── models/                   visual and sequence networks
│   ├── losses/                   checked CTC objective
│   ├── decoding/                 greedy/beam CTC decoding
│   ├── metrics/                  corpus CER/WER
│   ├── training/                 optimizer/scheduler/checkpoint/trainer
│   ├── evaluation/               error and writer analysis
│   └── visualization/            generated training/evaluation plots
├── tests/                        unit and pipeline regression tests
├── LOCAL_GPU_TRAINING.md         operational runbook
└── README.md                     quick start and usage
```

Generated datasets, checkpoints, experiment directories, results, and plots are excluded from Git. A fresh clone recreates them through the documented commands.
