# V8 audit and V9 compatibility record

## Current V8 design

V8 is configuration-driven and uses a grayscale ResNet18 visual encoder, height pooling, a Transformer encoder, and a character/code-point CTC classifier. The ResNet reports its temporal output length to the CTC collator; labels are checked against both output frames and the extra frames required by repeated CTC tokens. The V8 configuration uses an 80-pixel image height, conservative fine-tuning, AdamW, warmup/cosine scheduling, validation-CER checkpoint selection, patience-based early stopping, greedy validation decoding, and train-only handwriting augmentation.

The training vocabulary is built only from train labels. Text is NFC-normalized. The blank token is index zero and decoding collapses repeats before removing blank. Extended Unicode grapheme clusters use the `regex` implementation of Unicode `\\X`. Existing metrics include grapheme-oriented CER, WER, exact accuracy, blank rate, length ratios, and edit operations. Split validation checks writer and image-path overlap. Checkpoints are written through a temporary file and contain full optimizer, scheduler, scaler, history, vocabulary, and early-stopping state. `--init-checkpoint` and `--resume` are already mutually exclusive.

## Files requiring V9 extension

- `configs/v9_grapheme_error_aware.yaml`: V9 feature flags and four learning-rate groups.
- `src/v9/model.py`: shared-representation grapheme CTC head and strict V8 weights-only loading.
- `src/v9/data.py`: grapheme targets and train-frequency difficulty weights.
- `src/v9/loss.py`: character-primary multi-task CTC objective.
- `src/v9/metrics.py`: separate code-point, grapheme, writer, confusion, and confidence reports.
- `scripts/train_v9.py`: V9-only training/resume and output orchestration.
- `BN_HTR_v9_Q1.ipynb`: Colab preflight, live training, and validation-only comparison.

No V8 source module or previous experiment directory is modified.

## Proposed V9 changes

V9 retains every V8 model parameter name and adds only `grapheme_head.*`. Both character and grapheme heads consume the same Transformer states and use separate valid CTC target streams. The objective is

`L_total = L_char_ctc + lambda_g * L_grapheme_ctc`.

Optional inverse-frequency sample weighting is derived solely from train-label token frequencies and is bounded by configuration. It does not introduce an arbitrary deletion penalty. Four AdamW groups separately tune the visual encoder, Transformer, existing character head, and new grapheme head. Validation CER remains the sole model-selection metric.

## Compatibility risks

- V9 requires the V8 Transformer head attributes `projection`, `positions`, `encoder`, and `classifier`; a BiLSTM V8 checkpoint is rejected.
- V8 vocabulary order and model dimensions must match the supplied V8 checkpoint. Missing keys outside `grapheme_head.*` or any unexpected key cause an error.
- A checkpoint without the V9 format and model-family markers cannot be used with `--resume`.
- The Colab Drive project must contain the V9 source files and the configured V8 best checkpoint.

## CTC and grapheme alignment risks

No character-to-grapheme frame alignment is assumed. Each branch independently marginalizes valid alignments with CTC over the shared frame sequence. Both target streams receive repeated-token feasibility checks. Grapheme clustering depends on the installed Unicode/`regex` version, which is recorded in the environment and sanity-checked on Bengali cases.

## Data-leakage risks and controls

The immutable split CSVs are never regenerated. Train/validation/test writer intersections and image paths are asserted empty. The test CSV is opened only by the split-integrity audit; no test dataset or evaluator is constructed. Vocabulary and difficulty weights use train labels only. Augmentation is enabled only in the train transform. Validation preprocessing is deterministic, and validation statistics never feed training weights.
