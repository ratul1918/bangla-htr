"""Reusable trainer selecting checkpoints exclusively by validation CER."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from src.data.vocabulary import GraphemeVocabulary
from src.decoding.greedy_decoder import greedy_decode
from src.metrics.text_metrics import corpus_metrics
from src.training.checkpoint import (
    checkpoint_state,
    load_checkpoint,
    save_checkpoint,
    vocabulary_from_checkpoint,
)
from src.training.early_stopping import EarlyStopping
from src.utils.logging import write_csv, write_json


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer,
        scheduler,
        scheduler_interval: str,
        loss_fn,
        vocabulary: GraphemeVocabulary,
        device: torch.device,
        config: dict[str, Any],
        run_dir: str | Path,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_interval = scheduler_interval
        self.loss_fn = loss_fn
        self.vocabulary = vocabulary
        self.device = device
        self.config = config
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        training = config["training"]
        self.gradient_clip = float(training.get("gradient_clip", 5.0))
        self.accumulation_steps = int(training.get("gradient_accumulation_steps", 1))
        self.freeze_encoder_epochs = int(training.get("freeze_encoder_epochs", 0))
        self.encoder_frozen = False
        amp_enabled = bool(training.get("mixed_precision", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        early = config.get("early_stopping", {})
        self.early_stopping_enabled = bool(early.get("enabled", True))
        self.early_stopping = EarlyStopping(
            patience=int(early.get("patience", 10)), mode="min", min_delta=float(early.get("min_delta", 0.0))
        )
        self.history: list[dict[str, Any]] = []
        self.start_epoch = 1
        self.current_epoch = 0
        self.target_epochs = int(training.get("epochs", 1))
        self.best_val_cer = float("inf")

    def _set_encoder_frozen(self, frozen: bool) -> None:
        encoder = getattr(self.model, "visual_encoder", None)
        if encoder is None:
            self.encoder_frozen = False
            return
        for parameter in encoder.parameters():
            parameter.requires_grad_(not frozen)
        self.encoder_frozen = frozen

    def _move(self, batch: dict[str, Any]) -> dict[str, Any]:
        non_blocking = self.device.type == "cuda"
        for key in ("images", "widths", "targets", "target_lengths", "required_timesteps"):
            batch[key] = batch[key].to(self.device, non_blocking=non_blocking)
        return batch

    def train_epoch(self, loader, max_batches: int | None = None) -> float:
        self.model.train()
        if self.encoder_frozen:
            # Frozen batch-normalization statistics are part of freezing the
            # pretrained visual representation, not merely its gradients.
            self.model.visual_encoder.eval()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        progress = tqdm(
            loader,
            desc=f"Epoch {self.current_epoch}/{self.target_epochs} train",
            dynamic_ncols=True,
            leave=True,
        )
        for batch_index, batch in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = self._move(batch)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.scaler.is_enabled(),
            ):
                logits, input_lengths = self.model(batch["images"], batch["widths"])
                loss = self.loss_fn(
                    logits,
                    batch["targets"],
                    input_lengths,
                    batch["target_lengths"],
                    batch["required_timesteps"],
                )
                scaled_loss = loss / self.accumulation_steps
            self.scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % self.accumulation_steps == 0
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler and self.scheduler_interval == "batch":
                    self.scheduler.step()
            total_loss += float(loss.detach())
            steps += 1
            progress.set_postfix(loss=f"{total_loss / steps:.4f}")
        if steps and steps % self.accumulation_steps:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler and self.scheduler_interval == "batch":
                self.scheduler.step()
        return total_loss / max(1, steps)

    @torch.no_grad()
    def validate(self, loader, max_batches: int | None = None) -> dict[str, Any]:
        self.model.eval()
        references: list[str] = []
        hypotheses: list[str] = []
        total_loss = 0.0
        batches = 0
        blank_frames = 0
        valid_frames = 0
        progress = tqdm(
            loader,
            desc=f"Epoch {self.current_epoch}/{self.target_epochs} validate",
            dynamic_ncols=True,
            leave=True,
        )
        for batch_index, batch in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = self._move(batch)
            logits, input_lengths = self.model(batch["images"], batch["widths"])
            loss = self.loss_fn(
                logits,
                batch["targets"],
                input_lengths,
                batch["target_lengths"],
                batch["required_timesteps"],
            )
            references.extend(batch["texts"])
            hypotheses.extend(greedy_decode(logits, self.vocabulary, input_lengths))
            best = logits.argmax(dim=-1)
            for sample_index, length in enumerate(input_lengths.tolist()):
                valid = best[sample_index, : int(length)]
                blank_frames += int((valid == self.vocabulary.blank_id).sum())
                valid_frames += int(length)
            total_loss += float(loss)
            batches += 1
            progress.set_postfix(loss=f"{total_loss / batches:.4f}")
        return {
            "loss": total_loss / max(1, batches),
            "blank_rate": blank_frames / max(1, valid_frames),
            **corpus_metrics(references, hypotheses),
        }

    def _state(self, epoch: int) -> dict[str, Any]:
        return checkpoint_state(
            epoch,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.best_val_cer,
            self.config,
            self.vocabulary,
            self.history,
            self.early_stopping.state_dict(),
        )

    def resume(self, path: str | Path) -> None:
        checkpoint = load_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.device,
        )
        checkpoint_vocabulary = vocabulary_from_checkpoint(checkpoint)
        if checkpoint_vocabulary.tokens != self.vocabulary.tokens:
            raise ValueError(
                "Resume checkpoint vocabulary differs from the current training vocabulary"
            )
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_val_cer = float(checkpoint.get("best_val_cer", float("inf")))
        self.history = checkpoint.get("history", [])
        self.early_stopping.load_state_dict(checkpoint.get("early_stopping", {}))

    def fit(
        self,
        train_loader,
        val_loader,
        epochs: int,
        max_train_batches: int | None = None,
        max_val_batches: int | None = None,
    ) -> list[dict[str, Any]]:
        self.target_epochs = epochs
        for epoch in range(self.start_epoch, epochs + 1):
            self.current_epoch = epoch
            self._set_encoder_frozen(epoch <= self.freeze_encoder_epochs)
            started = time.perf_counter()
            train_loss = self.train_epoch(train_loader, max_train_batches)
            validation = self.validate(val_loader, max_val_batches)
            if self.scheduler and self.scheduler_interval == "epoch":
                self.scheduler.step()
            elif self.scheduler and self.scheduler_interval == "metric":
                self.scheduler.step(validation["cer"])
            learning_rates = [group["lr"] for group in self.optimizer.param_groups]
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation["loss"],
                "val_cer": validation["cer"],
                "val_wer": validation["wer"],
                "val_exact_accuracy": validation["exact_accuracy"],
                "val_blank_rate": validation["blank_rate"],
                "val_prediction_reference_ratio": validation[
                    "prediction_reference_ratio"
                ],
                "val_word_prediction_reference_ratio": validation[
                    "word_prediction_reference_ratio"
                ],
                "val_character_insertions": validation["character_insertions"],
                "val_character_deletions": validation["character_deletions"],
                "val_word_insertions": validation["word_insertions"],
                "val_word_deletions": validation["word_deletions"],
                "learning_rate": max(learning_rates),
                "encoder_learning_rate": min(learning_rates),
                "encoder_frozen": self.encoder_frozen,
                "epoch_seconds": time.perf_counter() - started,
            }
            self.history.append(row)
            improved, should_stop = self.early_stopping.update(float(validation["cer"]))
            should_stop = should_stop and self.early_stopping_enabled
            if improved:
                self.best_val_cer = float(validation["cer"])
            state = self._state(epoch)
            save_checkpoint(self.run_dir / "last_model.pt", state)
            if improved:
                save_checkpoint(self.run_dir / "best_model.pt", state)
            # Publish metrics only after a resumable checkpoint exists. This
            # prevents a failed checkpoint write from recording an epoch that
            # cannot actually be resumed.
            write_csv(self.run_dir / "metrics.csv", self.history)
            write_json(self.run_dir / "metrics.json", self.history)
            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={validation['loss']:.4f} | "
                f"CER={validation['cer']:.4f} | WER={validation['wer']:.4f} | "
                f"blank={validation['blank_rate']:.3f} | "
                f"length_ratio={validation['prediction_reference_ratio']:.3f} | "
                f"best_CER={self.best_val_cer:.4f} | seconds={row['epoch_seconds']:.1f}",
                flush=True,
            )
            if should_stop:
                print(f"Early stopping after epoch {epoch}", flush=True)
                break
        return self.history
