# Codebase Audit

Audit date: 2026-08-14  
Scope: every Python module, configuration file, notebook, dependency manifest, local split CSV, saved summary, prediction file, and checkpoint interface in the pre-refactor `bangla-htr` workspace.

## Executive finding

The original project contained a functioning single-model line-recognition prototype, dataset preparation utilities, writer-level splitting, a ResNet-18/Transformer/CTC forward path, a training loop, basic metrics, inference, notebooks, checkpoints, and generated outputs. It was not yet a research framework suitable for controlled baseline/ablation comparison.

The local dataset does not match the dataset description supplied with this task. Current immutable CSVs contain 14,193 line samples and 150 writers (11,208/1,638/1,347 samples and 120/15/15 writers), while the brief describes 21,234 word samples and 260 writers. This refactor does not redistribute the current splits. It supports either word or line rows using the same schema.

## Current implemented components before refactor

- Dataset inspection, preparation, and writer-independent splitting scripts.
- Train/validation/test CSVs with `image_path`, `text`, `writer_id`, `document_id`, and `line_id`.
- Zero writer overlap and zero path overlap in the three current CSVs.
- Grayscale preprocessing with aspect-ratio-aware resizing.
- A dynamic collate function and CTC target preparation.
- ResNet-18 visual encoder, two-layer Transformer encoder, and CTC classifier.
- Greedy decoding, basic CER/WER/exact-match functions, checkpoint save/load, and MPS fallback.
- Five epochs of legacy training artifacts, two approximately 150 MB checkpoints, predictions, plots, and six notebooks.
- Unit tests for legacy decoding, metrics, CTC collation, checkpointing, and paragraph segmentation.

## Missing components before refactor

- CNN-BiLSTM and ResNet-BiLSTM baselines under an identical experiment interface.
- YAML configuration and immutable per-run config capture.
- Grapheme-aware vocabulary and grapheme CER.
- Prefix-beam decoding.
- Early stopping and checkpoint selection by validation CER.
- Reliable resume with embedded vocabulary/config/scaler/early-stopping state.
- Full writer-level, length-stratified, confusion, error, complexity, multi-seed, and bootstrap analysis.
- Consolidated research exports and publication-oriented PNG/PDF figures.
- Real smoke-test CLI and one-batch overfit mode.
- Dataset hash leakage checking and corrupted-image validation.
- Folder inference and explicitly qualified confidence.

## Potential bugs found

1. The original vocabulary iterated Python strings by Unicode codepoint. Bangla combining marks and conjunct components were therefore learned and scored independently despite the brief requiring grapheme awareness.
2. Evaluation normalization removed zero-width joiners and non-joiners. Those codepoints can affect legitimate Bangla conjunct shaping; silently deleting them can change labels.
3. The original ResNet reduced width by 32. Long labels then had too few CTC frames.
4. The collator compensated by stretching image content to satisfy label length. This changes handwriting geometry based on the ground-truth label and introduces label-dependent preprocessing.
5. The dataset class silently excluded CTC-infeasible rows. This changes evaluation populations and can bias reported results toward easier sequences.
6. CTC feasibility checked target length but was not consistently based on the extra blank frames required by adjacent repeated tokens.
7. The main training script selected its “best” checkpoint by validation loss despite tracking validation CER.
8. The legacy test evaluation called the model and decoder without per-sample input lengths, allowing padded frames to influence predictions.
9. `zero_infinity=True` could turn impossible alignments into zero loss without a mandatory pre-loss assertion in every training route.
10. Empty/non-finite losses could be skipped, hiding a systematic pipeline defect.
11. Legacy checkpoint fields varied between call sites and omitted the exact serialized vocabulary/configuration.
12. The error-analysis module emitted a placeholder summary rather than actual aligned errors.

## Data leakage risks

- Positive finding: current CSVs have no writer or path overlap.
- The original vocabulary was built from training data, which is correct, but it also injected a hand-written “required Bangla” inventory absent from training. That changes the output space without observed training examples and makes vocabulary provenance less clear.
- No cross-split byte-hash validation existed, so differently named copies of the same image were not detected.
- Label-dependent image stretching used target information in preprocessing.
- The original split creation utility can generate new ratios that differ from the supplied immutable splits. It must not be run when reproducing the current benchmark.

## CTC implementation risks

- Horizontal stride 32 was too aggressive for long sequences.
- Adjacent duplicate tokens need `target_length + adjacent_repeats` time steps, not only `target_length`.
- Fixed 3,200-pixel canvases consumed unnecessary memory before batch cropping.
- Some code paths used padded two-dimensional targets while others expected concatenated targets.
- Test decoding sometimes ignored input lengths.
- CPU fallback for MPS CTC is valid but can be slow and must remain visible in hardware reporting.

## Evaluation problems

- CER was codepoint-based rather than grapheme-based.
- Legacy outputs report validation CER and WER as 1.0 for all five epochs while reporting 5.82% exact match; the saved prediction file contains mostly empty predictions and synthetic-looking writer/sample IDs. These artifacts are internally questionable and cannot support publication claims.
- `outputs/results/final_report.json` records dataset counts different from the current CSVs and stores test CER/WER/exact accuracy as null.
- No short/medium/long corpus aggregation, writer macro statistics, aligned grapheme confusion counts, beam comparison, or paired statistical comparison existed.
- Exact accuracy was represented as a percentage in legacy APIs and a fraction elsewhere, inviting reporting mistakes.

## Reproducibility issues

- No central function seeded Python, NumPy, PyTorch, CUDA, and DataLoader workers together.
- Config values were split across Python modules, notebook cells, and scripts.
- Environment, device, seed, parameter count, and full configuration were not saved consistently with each run.
- Notebook 05 duplicated substantial training logic and could diverge from `src/`.
- Generated artifacts used inconsistent dataset counts (14,193 current CSV rows, 14,384 in one legacy report, and 14,193 versus 13,867 references elsewhere).

## Performance bottlenecks

- Every sample was first padded to a 3,200-pixel canvas.
- Batch size one plus gradient accumulation limited hardware utilization.
- No width bucketing was available.
- Transformer attention cost grew on a sequence generated after stride 32, but changing stride requires careful memory tuning; the refactor uses stride 8 and conservative batch defaults.
- MPS CTC falls back to CPU.
- Beam search is a correct dependency-free reference implementation, not a high-performance production decoder.

## Research-quality weaknesses

- One proposed model without required baselines or ablations.
- No multiple-seed aggregation.
- No computational comparison.
- No statistical uncertainty.
- No explicit validation-only decoder tuning protocol.
- Placeholder error analysis and incomplete research exports.
- No safeguards against treating legacy/null outputs as scientific evidence.

## Implemented changes

- Added hierarchical YAML configs with command-line overrides and immutable per-run copies.
- Added NFC extended-grapheme tokenization, training-only vocabulary construction, exact persistence, and a codepoint ablation.
- Added non-destructive variable-width preprocessing and conservative training-only augmentation.
- Added strict split, label, missing/corrupt image, path, writer, and SHA-256 duplicate validation.
- Reduced ResNet horizontal stride to 8 and added a CNN encoder with stride 4.
- Added CNN-BiLSTM, ResNet-BiLSTM, CNN-Transformer, and ResNet-Transformer CTC models.
- Added strict CTC shape/class/alignment checks, including adjacent repeated token requirements.
- Added greedy and prefix-beam decoders.
- Added corpus grapheme CER, WER, exact/sequence accuracy, and average edit distance.
- Added validation-CER early stopping, full best/last checkpoints, resume, AMP, accumulation, gradient clipping, and multiple scheduler choices.
- Added writer, length, error, confusion, complexity, multi-seed, relative-improvement, and paired-bootstrap utilities.
- Added batch inference, smoke-test, one-batch overfit, publication plots, and thin research notebooks.
- Kept legacy modules and tests where possible; new code lives in modular subpackages.

## Recommended experiment protocol

1. Run complete dataset verification and archive its hash report.
2. Run the full test suite and all three smoke tests.
3. Run CNN-BiLSTM, ResNet-BiLSTM, and ResNet-Transformer with seed 42.
4. Select augmentation, depth, embedding size, and beam width using validation only.
5. Freeze the final configuration.
6. Repeat final baselines and proposed model with seeds 42, 123, and 2026.
7. Evaluate the frozen checkpoints once on test and compute paired bootstrap intervals.
8. Export writer/length/error/complexity analyses and disclose all exclusions or failures.

## Remaining risks

- The current source data is line-level and differs from the supplied word-level statistics. Scientific reporting must identify which dataset/version is actually used.
- Whole-dataset feasibility validation finds 352 image/label pairs that cannot align at ResNet stride 8 (269 train, 71 validation, 12 test); examples indicate crop/label mismatches. The framework excludes them via an immutable per-run manifest shared by all models, and publications must disclose split-wise counts.
- The train-only grapheme vocabulary produces 58 validation and 53 test OOV occurrences in the current splits. They map visibly to `<UNK>` and must be included in limitation/error analysis.
- No full refactored training experiment has been run, so performance and convergence are **NOT YET MEASURED**.
- FLOPs/MACs are left explicitly unmeasured unless an optional profiler is introduced and validated.
- Width bucketing is not enabled in the initial implementation; dynamic batch padding is present, and a bucket sampler is a future optimization if profiling warrants it.
- MPS correctness is covered by safe routing, but CUDA and MPS execution require validation on machines providing those accelerators.
- Legacy checkpoints use codepoint vocabulary/model definitions and should not be compared directly with refactored runs.
