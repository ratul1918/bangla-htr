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
from src.metrics.text_metrics import edit_distance
from src.training.checkpoint import (
    TopKCheckpointManager,
    checkpoint_state,
    load_checkpoint,
    save_checkpoint,
)
from src.training.sampling import TargetedTrainingSampler
from src.v8_runtime import EarlyStopping, append_csv, write_json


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
        monitor = str(early.get("monitor", early.get("metric", "val_cer")))
        mode = str(early.get("mode", "min"))
        if monitor != "val_cer" or mode != "min":
            raise ValueError("This trainer selects checkpoints using val_cer in min mode")
        self.early_stopping = EarlyStopping(
            patience=int(early.get("patience", 10)),
            mode=mode,
            min_delta=float(early.get("min_delta", 0.0)),
        )
        self.history: list[dict[str, Any]] = []
        self.start_epoch = 1
        self.best_val_cer = float("inf")
        self.best_metrics: dict[str, Any] = {}
        self.initialization = config["experiment"].get(
            "initialization", {"mode": "fresh"}
        )
        retention = config.get("checkpointing", {}).get("top_k", {})
        self.top_k_manager = (
            TopKCheckpointManager(self.run_dir, int(retention.get("k", 3)))
            if bool(retention.get("enabled", False))
            else None
        )
        self._epoch_difficulty: dict[int, float] = {}

    def _set_encoder_frozen(self, frozen: bool) -> None:
        encoder = getattr(self.model, "visual_encoder", None)
        if encoder is None:
            self.encoder_frozen = False
            return
        for parameter in encoder.parameters():
            parameter.requires_grad_(not frozen)
        self.encoder_frozen = frozen

    def _move(self, batch: dict[str, Any]) -> dict[str, Any]:
        for key in ("images", "widths", "targets", "target_lengths", "required_timesteps"):
            batch[key] = batch[key].to(self.device)
        return batch

    def train_epoch(self, loader, max_batches: int | None = None) -> float:
        self.model.train()
        if self.encoder_frozen:
            self.model.visual_encoder.eval()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        self._epoch_difficulty = {}
        targeted_sampler = (
            loader.sampler if isinstance(getattr(loader, "sampler", None), TargetedTrainingSampler) else None
        )
        for batch_index, batch in enumerate(tqdm(loader, desc="train", leave=False)):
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
            if targeted_sampler is not None and targeted_sampler.hard_enabled:
                hypotheses = greedy_decode(logits.detach(), self.vocabulary, input_lengths)
                for dataset_index, reference, hypothesis in zip(
                    batch["dataset_indices"], batch["texts"], hypotheses, strict=True
                ):
                    score = edit_distance(list(reference), list(hypothesis)) / max(1, len(reference))
                    self._epoch_difficulty[int(dataset_index)] = float(score)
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
        for batch_index, batch in enumerate(tqdm(loader, desc="validate", leave=False)):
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
        metrics = corpus_metrics(
            references,
            hypotheses,
            normalization=self.config["data"].get("unicode_normalization", "NFC"),
        )
        if metrics["unicode_normalization_changes"]:
            print(
                "Unicode NFC diagnostic: normalization changed "
                f"{metrics['unicode_normalization_changes']} validation strings",
                flush=True,
            )
        return {
            "loss": total_loss / max(1, batches),
            "blank_rate": blank_frames / max(1, valid_frames),
            **metrics,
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
            self.initialization,
            self.best_metrics,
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
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_val_cer = float(checkpoint.get("best_val_cer", float("inf")))
        self.history = checkpoint.get("history", [])
        self.early_stopping.load_state_dict(checkpoint.get("early_stopping", {}))
        self.best_metrics = checkpoint.get("best_metrics", {})
        self.initialization = checkpoint.get(
            "initialization", {"mode": "fresh"}
        )

    def fit(
        self,
        train_loader,
        val_loader,
        epochs: int,
        max_train_batches: int | None = None,
        max_val_batches: int | None = None,
    ) -> list[dict[str, Any]]:
        for epoch in range(self.start_epoch, epochs + 1):
            sampler = getattr(train_loader, "sampler", None)
            if isinstance(sampler, TargetedTrainingSampler):
                if sampler.split != "train":
                    raise RuntimeError("Targeted sampling is permitted only for the training split")
                sampler.set_epoch(epoch)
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
                "val_grapheme_cer": validation["grapheme_cer"],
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
                "val_character_substitutions": validation[
                    "character_substitutions"
                ],
                "val_character_substitution_percentage": validation[
                    "character_substitution_percentage"
                ],
                "val_character_deletion_percentage": validation[
                    "character_deletion_percentage"
                ],
                "val_character_insertion_percentage": validation[
                    "character_insertion_percentage"
                ],
                "val_word_insertions": validation["word_insertions"],
                "val_word_deletions": validation["word_deletions"],
                "val_unicode_normalization_changes": validation[
                    "unicode_normalization_changes"
                ],
                "learning_rate": max(learning_rates),
                "encoder_learning_rate": min(learning_rates),
                "encoder_frozen": self.encoder_frozen,
                "epoch_seconds": time.perf_counter() - started,
            }
            self.history.append(row)
            improved, should_stop = self.early_stopping.update(float(validation["cer"]))
            if improved:
                self.best_val_cer = float(validation["cer"])
                self.best_metrics = {
                    "best_epoch": epoch,
                    "best_val_cer": float(validation["cer"]),
                    "best_val_wer": float(validation["wer"]),
                    "best_val_exact_accuracy": float(validation["exact_accuracy"]),
                }
            state = self._state(epoch)
            save_checkpoint(self.run_dir / "last_model.pt", state)
            if improved:
                save_checkpoint(self.run_dir / "best_model.pt", state)
            if self.top_k_manager is not None:
                self.top_k_manager.consider(float(validation["cer"]), epoch, state)
                write_json(
                    self.run_dir / "top_checkpoints.json",
                    {
                        "selection_metric": "val_cer",
                        "checkpoints": [str(path.name) for path in self.top_k_manager.paths],
                    },
                )
            if isinstance(sampler, TargetedTrainingSampler) and sampler.hard_enabled:
                sampler.set_hard_examples(self._epoch_difficulty)
                write_json(
                    self.run_dir / "hard_examples.json",
                    {
                        "source_split": "train",
                        "epoch": epoch,
                        "mixture": {
                            "normal": 1.0 - sampler.hard_fraction,
                            "hard": sampler.hard_fraction,
                        },
                        "indices": sampler.hard_indices,
                    },
                )
            # Publish metrics only after a resumable checkpoint exists. This
            # prevents a failed checkpoint write from recording an epoch that
            # cannot actually be resumed.
            append_csv(self.run_dir / "metrics.csv", row)
            write_json(self.run_dir / "metrics.json", self.history)
            write_json(self.run_dir / "best_metrics.json", self.best_metrics)
            diagnostics = self.config.get("diagnostics", {}).get(
                "character_confusions", {}
            )
            if bool(diagnostics.get("enabled", True)):
                top_k = int(diagnostics.get("top_k", 50))
                codepoint_confusions = validation["codepoint_confusions"][:top_k]
                grapheme_confusions = validation["grapheme_confusions"][:top_k]
                write_json(
                    self.run_dir / "character_confusions.json",
                    {
                        "epoch": epoch,
                        "top_k": top_k,
                        "codepoint_confusions": codepoint_confusions,
                        "grapheme_confusions": grapheme_confusions,
                    },
                )
                write_json(
                    self.run_dir / "vowel_sign_errors.json",
                    {"epoch": epoch, **validation["vowel_sign_errors"]},
                )
                if codepoint_confusions:
                    print("Top character confusions (GT -> Pred: count):", flush=True)
                    for item in codepoint_confusions[: min(10, top_k)]:
                        print(
                            f"  {item['ground_truth']} -> {item['prediction']}: "
                            f"{item['count']}",
                            flush=True,
                        )
            write_json(
                self.run_dir / "training_summary.json",
                {
                    "initialization": self.initialization,
                    "best_metrics": self.best_metrics,
                    "epochs_completed": len(self.history),
                    "early_stopping": self.early_stopping.state_dict(),
                },
            )
            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={validation['loss']:.4f} | "
                f"CER={validation['cer']:.4f} | G-CER={validation['grapheme_cer']:.4f} | "
                f"WER={validation['wer']:.4f} | "
                f"blank={validation['blank_rate']:.3f} | "
                f"length_ratio={validation['prediction_reference_ratio']:.3f} | "
                f"best_CER={self.best_val_cer:.4f}",
                flush=True,
            )
            if should_stop:
                print(f"Early stopping after epoch {epoch}", flush=True)
                break
        return self.history
