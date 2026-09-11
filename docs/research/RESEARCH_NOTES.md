# V10 final anti-overfitting and WER design

The completed phase-one run reduced training loss from 16.42 to 11.13 while
validation loss remained around 22.5–24.4. Its best validation CER was 10.97%,
WER was 35.19%, and exact accuracy was 10.89%. This is an overfitting pattern,
and acoustic-only beam width changes cannot address the dominant word
substitutions by themselves.

The final package keeps the existing ResNet-18, temporal residual refiner,
Transformer encoder, and two CTC heads. It changes training regularization,
checkpoint selection, and decoding:

- CTC losses are divided by each target length before batch averaging. This
  matches PyTorch's documented `CTCLoss(reduction="mean")` behavior and stops
  long lines from dominating the reported validation objective.
  https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html
- ResNet BatchNorm statistics remain frozen because the physical batch size is
  one; gradient accumulation does not create a larger BatchNorm batch. Visual
  weights are also frozen briefly, then fine-tuned at the smallest group LR.
- Only one geometric transform is selected for an image, limiting accidental
  compounding and cropping. Training also uses narrow width masking inspired by
  SpecAugment's time masking; validation/test augmentation remains disabled.
  https://arxiv.org/abs/1904.08779
- The plateau scheduler now monitors normalized validation loss and enforces a
  real LR floor, following the scheduler's documented contract.
  https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html
- Every epoch is retained. The three lowest-WER phase checkpoints are averaged,
  with non-floating BatchNorm counters copied from the newest checkpoint.
  Weight averaging is motivated by SWA's generalization results.
  https://arxiv.org/abs/1803.05407
- Final selection considers best-CER, best-WER, best-loss, and averaged models.
  The two best greedy-WER candidates receive a train-label-only character
  5-gram model during prefix-beam decoding. LM weight and word insertion bonus
  are tuned on a fixed validation subset, then the chosen decoder is evaluated
  on the full validation split. Language models attached to CTC OCR decoding
  have been shown to reduce domain-specific WER.
  https://arxiv.org/abs/2308.09671
- The held-out test cannot execute until one frozen model/decoder combination
  jointly passes CER <= 5%, WER <= 15%, and exact accuracy > 50% on validation.

These changes are evidence-based experiments. They improve the chance of lower
validation loss and WER but cannot guarantee a numerical target before the GPU
run produces measurements.
