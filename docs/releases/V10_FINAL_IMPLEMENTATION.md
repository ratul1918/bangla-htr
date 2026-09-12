# V10 final optimization recovery guide

## Purpose

This version continues the completed seed-42 V10 experiment after epoch 80 for
up to 50 additional epochs (normally targeting epoch 130). It addresses the
observed gap between falling training loss and stagnant validation loss by
resetting the exhausted optimization state while keeping checkpoint tensor
shapes and the neural model family unchanged.

The epoch-50–80 measurements that motivated the update were:

| Measurement | Observed value |
| --- | ---: |
| Validation CER, epoch 50 → 80 | 8.6926% → 8.2735% |
| Validation WER, epoch 50 → 80 | 29.7764% → 28.1073% |
| Exact sequence accuracy at epoch 80 | 15.3137% |
| Training loss, epoch 50 → 80 | 0.459734 → 0.382172 |
| Validation loss, epoch 50 → 80 | approximately flat at 0.405 |

The requested improvement targets (CER below 7%, WER below 25%) are measured
outcomes, not hard-coded assertions or guaranteed results. The notebook keeps
the held-out test sealed during model selection.

## Preserved architecture

The neural architecture remains:

```text
grayscale line image
  -> aspect-ratio resize and width padding
  -> ResNet-18 visual encoder
  -> temporal residual refiner
  -> Transformer encoder
  -> primary character CTC head
  -> auxiliary grapheme CTC head
```

Inference supports greedy CTC and CTC prefix-beam decoding. The language model
is used only as a shallow-fusion score inside prefix-beam search. It is not a
Transformer decoder and it does not change the trained model architecture.

## Training changes

The continuation starts from `best_model.pt` through epoch 80 while preserving
the completed epoch number and history. The first run creates a fresh AdamW
optimizer, warmup-cosine scheduler, and CER patience counter. Interrupted runs
resume from `last_model.pt` with optimizer, scheduler, scaler, random state,
DataLoader state, and history restored.

The anti-overfitting changes are:

- freeze ResNet BatchNorm running statistics because the physical batch size
  is one and gradient accumulation does not enlarge a BatchNorm batch;
- freeze visual encoder weights for the first three continuation epochs, then
  fine-tune them with the smallest parameter-group learning rate;
- normalize each sample's CTC loss by its target length before batch averaging;
- disable the inherited error-aware whole-line weighting;
- reduce the auxiliary grapheme loss weight to 0.05;
- use AdamW with a conservative final-stage weight decay;
- monitor validation CER with lexicographic CER/grapheme-CER/WER/exact/loss
  checkpoint selection and meaningful per-group learning-rate floors;
- retain `best_model.pt`, `last_model.pt`, per-epoch diagnostics, and a
  machine-readable `optimization_config.json`.

## Preprocessing and augmentation

Every image is converted to grayscale, resized to the configured height while
preserving aspect ratio, capped at the maximum width, right-padded to the
minimum width, converted to a tensor, and normalized.

Training augmentation remains enabled. It uses conservative rotation, affine
or scale geometry, brightness and contrast variation, light blur, light noise,
stroke-width variation, and a narrow width mask. Validation and test transforms
are deterministic and contain no augmentation. The pipeline validator applies
the training transform to synthetic handwriting, confirms that augmentation
changes its pixels, and confirms that repeated validation preprocessing is
identical.

## WER-oriented decoding and selection

The optimization stage uses deterministic greedy CTC decoding for checkpoint
selection. Any future decoder experiment must remain validation-only and
label-independent.

Checkpoint selection is lexicographic: lowest validation CER, then grapheme
CER, WER, exact accuracy, and validation loss. No validation ground truth is
used to alter predictions after decoding.

## Colab workflow

Upload `V10_high_accuracy_seed42_FINAL.zip` to Google Drive and open
`notebooks/V10_high_accuracy_seed42_FINAL.ipynb` in Colab. The notebook accepts either of
these checkpoint locations:

```text
/content/drive/MyDrive/V10_high_accuracy_seed42
/content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42
```

The selected directory must contain both `last_model.pt` and `best_model.pt`.
The notebook creates a separate `V10_final_optimization_seed42` directory and
stores split hashes plus `optimization_config.json` for reproducibility.

Run the notebook from top to bottom. The training cell streams subprocess
output. The trainer reports metrics, S/D/I percentages, ratios, blank rate,
confusions, and every parameter-group LR after each epoch. The held-out test is
not evaluated.

## Main implementation files

- `configs/v10_final_optimization.yaml`: recovery LRs, floors, stages, and
  validation-CER early stopping.
- `scripts/train_v10.py` and `scripts/train_v9.py`: V10 entry point and shared
  continuation trainer.
- `src/v9/loss.py`: target-length-normalized character and grapheme CTC loss.
- `src/data/transforms.py`: deterministic preprocessing and training-only
  augmentation.
- `src/training/scheduler.py`: warmup-cosine scheduling with per-group floors.
- `src/training/checkpoint.py`: safe checkpoint averaging, including
  non-floating BatchNorm buffers.
- `src/decoding/ngram_lm.py`: serializable add-k character n-gram model.
- `src/decoding/beam_decoder.py`: optional shallow-fusion prefix-beam search.
- `scripts/evaluate_v10_excellent.py`: validation-only baseline reporting.
- `scripts/validate_v10_pipeline.py`: executable preprocessing, augmentation,
  Transformer encoder, and decoder validation.
- `notebooks/V10_high_accuracy_seed42_FINAL.ipynb`: end-to-end Google Colab workflow.

## Validation performed before publication

The local regression suite and notebook syntax checks should be run before the
GPU stage. This document intentionally reports no unexecuted training result.

## Research basis

- PyTorch CTC loss reduction behavior:
  <https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html>
- PyTorch warmup/cosine scheduling primitives:
  <https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html>
- SpecAugment time masking:
  <https://arxiv.org/abs/1904.08779>
- Stochastic weight averaging:
  <https://arxiv.org/abs/1803.05407>
- CTC OCR language models with custom vocabulary:
  <https://arxiv.org/abs/2308.09671>
- HTR generalization and augmentation study:
  <https://openaccess.thecvf.com/content/CVPR2025/papers/Garrido-Munoz_On_the_Generalization_of_Handwritten_Text_Recognition_Models_CVPR_2025_paper.pdf>

## Reproducibility and test-set policy

The random seed remains 42. Split CSV hashes are stored in the phase plan.
Vocabulary order must match the checkpoints exactly. Decoder weights are tuned
only on validation predictions using a language model fitted only to training
labels. The test set is not used to select training parameters, model weights,
beam width, language-model weight, or word bonus.
