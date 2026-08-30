# Robustness and validation workflow

Use this workflow only after the baseline local-GPU CRNN is reproducible. Preserve its run directory and use validation data for all decisions.

## Validation failure analysis

```bash
python scripts/evaluate_validation.py \
  --checkpoint experiments/crnn_seed42/best_model.pt \
  --output-dir experiments/crnn_seed42/validation_diagnostics \
  --decoder greedy \
  --cleanup
```

This exports worst lines, grapheme confusions, writer/length/width/quality groups, CTC exclusions, and a confidence diagnostic without loading the test CSV.

Beam search and a training-label-only token language model may be compared on validation:

```bash
python scripts/evaluate_validation.py \
  --checkpoint experiments/crnn_seed42/best_model.pt \
  --output-dir experiments/crnn_seed42/validation_beam \
  --decoder beam \
  --beam-width 10 \
  --lm-order 3 \
  --lm-weight 0.2 \
  --cleanup
```

Do not choose decoder settings on test data. Frame confidence is an uncalibrated diagnostic, not recognition accuracy.

## Conservative robustness fine-tuning

`--init-checkpoint` loads compatible weights but resets the optimizer, scheduler, history, and early stopping. It is intentionally different from `--resume`.

```bash
python -u scripts/train.py \
  --config configs/robust_finetune.yaml \
  --init-checkpoint experiments/crnn_seed42/best_model.pt \
  --epochs 3 \
  --run-dir experiments/robust_pilot_seed42
```

Before training, the initialization guard evaluates the unchanged checkpoint through the fine-tune validation path. Training aborts if validation CER exceeds 0.17 or WER exceeds 0.36.

Continue only when the pilot preserves clean validation quality and improves a separately labelled noisy-line suite:

```bash
python -u scripts/train.py \
  --config configs/robust_finetune.yaml \
  --epochs 12 \
  --resume experiments/robust_pilot_seed42/last_model.pt
```

## Page input boundary

```bash
python scripts/segment_lines.py --page page.png --output-dir results/page_lines
python scripts/infer.py \
  --checkpoint experiments/crnn_seed42/best_model.pt \
  --page page.png \
  --output results/page_predictions.csv \
  --preview results/page_line_detection.png
```

Always inspect the preview. The classical single-column segmenter can merge or split cramped, curved, overlapping, or multi-column writing. Such inputs need manual crop correction or a learned line detector.
