# Project structure

The repository separates executable code, configurations, notebooks,
documentation, and tests so generated training artifacts never mix with source
files.

```text
bangla-htr/
├── configs/                     YAML experiment and ablation configurations
├── docs/
│   ├── audits/                  architecture and training audits
│   ├── guides/                  Colab and local operation guides
│   ├── research/                research rationale and references
│   └── releases/                final implementation reports
├── notebooks/                   runnable Jupyter and Colab notebooks
├── scripts/                     command-line entry points
├── src/
│   ├── data/                    datasets, transforms, vocabulary, validation
│   ├── decoding/                greedy, prefix-beam, and n-gram decoding
│   ├── evaluation/              evaluation reports
│   ├── losses/                  CTC objectives
│   ├── metrics/                 corpus CER, grapheme CER, WER, and diagnostics
│   ├── models/                  visual encoders and sequence heads
│   ├── training/                optimizers, schedulers, checkpoints, trainer
│   ├── v9/                      grapheme-aware auxiliary training components
│   └── v10/                     V10 model, continuation, and inference helpers
├── tests/                       unit and end-to-end regression tests
├── README.md                    project overview and quick start
├── pyproject.toml               package and tool configuration
└── requirements*.txt            runtime, development, and app dependencies
```

## Responsibility map

| Responsibility | Canonical location |
| --- | --- |
| Dataset extraction and metadata reconstruction | `scripts/extract_dataset.py`, `scripts/rebuild_metadata.py` |
| Split leakage and CTC feasibility checks | `src/data/split_validator.py`, `scripts/verify_dataset.py` |
| Preprocessing and augmentation | `src/data/transforms.py` |
| Dataset and variable-width collation | `src/data/dataset.py`, `src/data/collate.py` |
| Character and grapheme vocabularies | `src/data/vocabulary.py` |
| ResNet and sequence models | `src/models/`, `src/v9/`, `src/v10/` |
| CTC training and checkpoint continuation | `scripts/train_v9.py`, `scripts/train_v10.py`, `src/training/` |
| Greedy, beam, and language-model decoding | `src/decoding/` |
| Validation and frozen test evaluation | `scripts/evaluate_v10_excellent.py`, `scripts/evaluate_v10_ngram.py` |
| Final 20-epoch continuation planning | `scripts/prepare_v10_phase2.py` |
| Checkpoint averaging | `scripts/average_v10_phase2.py`, `src/training/checkpoint.py` |
| Pipeline validation | `scripts/validate_v10_pipeline.py` |
| Final Colab workflow | `notebooks/V10_high_accuracy_seed42_FINAL.ipynb` |
| Complete V10 release report | `docs/releases/V10_FINAL_IMPLEMENTATION.md` |

Raw datasets belong under `data/raw/`, generated metadata under
`data/metadata/`, training checkpoints under `experiments/`, and evaluation
outputs under `results/`. These generated locations are excluded from Git.
