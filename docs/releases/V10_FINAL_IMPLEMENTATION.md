# V10 final continuation and evaluation guide

## Purpose

This version continues the completed seed-42 V10 experiment for exactly 20
additional epochs. A checkpoint at epoch 42 normally continues through epoch
62. The update addresses the observed gap between falling training loss and
stagnant validation loss, with the main practical objective of reducing word
error rate without changing checkpoint tensor shapes or the neural model
family.

The phase-one measurements that motivated the update were:

| Measurement | Observed value |
| --- | ---: |
| Best validation CER | 10.97% |
| Validation WER at the best-CER point | 35.19% |
| Exact sequence accuracy | 10.89% |
| Training loss, epoch 23 to 42 | 16.42 to 11.13 |
| Validation loss range | approximately 22.5 to 24.4 |

The numerical acceptance gate for the final validation configuration is:

- CER no greater than 5%
- WER no greater than 15%
- exact sequence accuracy greater than 50%

These are measured targets. The code does not claim that an unexecuted
training run has achieved them. It prevents held-out test evaluation until one
frozen validation configuration passes all three conditions together.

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

The continuation starts from the historically best model weights while
preserving the completed epoch number and history. The first continuation run
creates a fresh optimizer, scheduler, and early-stopping counter. Interrupted
runs resume from `last_model.pt` with optimizer, scheduler, scaler, random
state, and history restored.

The anti-overfitting changes are:

- freeze ResNet BatchNorm running statistics because the physical batch size
  is one and gradient accumulation does not enlarge a BatchNorm batch;
- freeze visual encoder weights for the first three continuation epochs, then
  fine-tune them with the smallest parameter-group learning rate;
- normalize each sample's CTC loss by its target length before batch averaging;
- disable the inherited error-aware whole-line weighting;
- reduce the auxiliary grapheme loss weight to 0.05;
- use AdamW weight decay of 0.001 and dropout of 0.25;
- monitor validation loss with `ReduceLROnPlateau` and enforce a learning-rate
  floor;
- retain every continuation checkpoint plus separate best-CER, best-WER, and
  best-loss checkpoints;
- average the three lowest-WER continuation checkpoints while copying integer
  BatchNorm counters from the newest selected checkpoint.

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

`scripts/evaluate_v10_ngram.py` builds a character 5-gram language model from
training labels only. A fixed seed-42 validation subset tunes the language-model
weight and word insertion bonus. The selected setting is then evaluated on the
complete validation split.

Candidate selection covers:

- the historical or updated best-CER checkpoint;
- the best-WER continuation checkpoint;
- the best-validation-loss continuation checkpoint;
- the average of the three lowest-WER continuation checkpoints.

All candidates receive full-validation greedy screening. The two candidates
with the lowest greedy WER receive language-model tuning. Joint target status is
checked before WER, CER, and exact accuracy are used as deterministic
tie-breakers.

The final model file and decoder configuration are copied to
`final_frozen_model.pt` and `final_frozen_selection.json`. Their SHA-256 values,
along with the training-label CSV hash, are checked before the one permitted
held-out test evaluation.

## Colab workflow

Upload `V10_high_accuracy_seed42_FINAL.zip` to Google Drive and open
`notebooks/V10_high_accuracy_seed42_FINAL.ipynb` in Colab. The notebook accepts either of
these checkpoint locations:

```text
/content/drive/MyDrive/V10_high_accuracy_seed42
/content/drive/MyDrive/bangla-htr/experiments/V10_high_accuracy_seed42
```

The selected directory must contain both `last_model.pt` and `best_model.pt`.
The notebook creates `phase2_20epoch_plan.json`, whose start epoch, target
epoch, and split hashes make the continuation repeatable and safe after a
Colab disconnect.

Run the notebook from top to bottom. The training cell streams subprocess
output. The trainer reports metrics after each completed epoch. After epoch 62,
the notebook averages checkpoints, screens candidates, tunes the train-only
language model, freezes the selected configuration, enforces the validation
gate, and then performs the held-out test if the gate passed.

## Main implementation files

- `scripts/prepare_v10_phase2.py`: immutable 20-epoch continuation plan and
  checkpoint compatibility checks.
- `scripts/train_v10.py` and `scripts/train_v9.py`: V10 entry point and shared
  continuation trainer.
- `src/v9/loss.py`: target-length-normalized character and grapheme CTC loss.
- `src/data/transforms.py`: deterministic preprocessing and training-only
  augmentation.
- `src/training/scheduler.py`: validation-loss plateau scheduling with a real
  minimum learning rate.
- `src/training/checkpoint.py`: safe checkpoint averaging, including
  non-floating BatchNorm buffers.
- `src/decoding/ngram_lm.py`: serializable add-k character n-gram model.
- `src/decoding/beam_decoder.py`: optional shallow-fusion prefix-beam search.
- `scripts/evaluate_v10_ngram.py`: validation-only decoder tuning and frozen
  held-out test evaluation.
- `scripts/validate_v10_pipeline.py`: executable preprocessing, augmentation,
  Transformer encoder, and decoder validation.
- `notebooks/V10_high_accuracy_seed42_FINAL.ipynb`: end-to-end Google Colab workflow.

## Validation performed before publication

The complete local test suite passed with 120 tests passing and two tests
skipped because the optional real vocabulary metadata was not included in the
portable code package. All Python modules compiled. The final notebook parsed
as valid JSON, every code cell compiled, both notebook copies were byte-identical,
and all saved outputs were clear. The generated ZIP passed its archive integrity
test and excluded cache files.

## Research basis

- PyTorch CTC loss reduction behavior:
  <https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html>
- PyTorch plateau scheduler:
  <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html>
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
