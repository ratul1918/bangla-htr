#!/usr/bin/env python3
"""Train V9 with character-primary CTC and optional grapheme/error-aware losses."""

from __future__ import annotations

import argparse, copy, json, math, shutil, sys, time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_config, resolve_path, save_config
from src.data.split_validator import validate_ctc_feasibility, validate_splits
from src.data.vocabulary import GraphemeVocabulary, graphemes
from src.decoding.greedy_decoder import greedy_decode
from src.experiment import build_loaders, build_vocabulary
from src.models.factory import build_model
from src.training.early_stopping import EarlyStopping
from src.training.scheduler import build_scheduler
from src.v8_runtime import environment_metadata, seed_everything, select_device, write_json
from src.v9.data import DualTargetCollator, token_difficulty
from src.v9.loss import V9MultiTaskCTCLoss
from src.v9.metrics import confidence_report, validation_report, writer_report
from src.v9.model import GraphemeAwareCTC, load_v8_weights_only
from src.v10.continuation import excellent_status, assert_vocabulary, accumulation_divisor
from src.v10.model import V10GraphemeAwareCTC, load_v9_weights_only


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init-checkpoint", type=Path)
    mode.add_argument("--resume", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--best-checkpoint", type=Path,
                   help="Existing best checkpoint to preserve when resuming into a new run directory")
    p.add_argument("--reset-early-stopping", action="store_true",
                   help="Reset the saved patience counter while preserving the historical best CER")
    p.add_argument("--run-to-target-epoch", action="store_true",
                   help="Ignore early stopping and complete training through training.epochs")
    p.add_argument("--restart-optimization", action="store_true", help="One-time fresh optimizer/scheduler while preserving weights and history")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--smoke-test", action="store_true")
    return p


def atomic_save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not path.parent.is_dir(): raise OSError(f"Run directory unavailable: {path.parent}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(value, temporary); temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True); raise


def make_optimizer(model, cfg):
    training = cfg["training"]
    groups = [
        ("visual_encoder", model.visual_encoder.parameters(), "visual_encoder_learning_rate", 3e-6),
        ("transformer", list(model.sequence_head.projection.parameters()) +
         list(model.sequence_head.encoder.parameters()), "transformer_learning_rate", 8e-6),
        ("character_head", model.sequence_head.classifier.parameters(), "character_head_learning_rate", 8e-6),
        ("v9_components", model.grapheme_head.parameters(), "v9_learning_rate", 3e-5),
    ]
    if hasattr(model, "sequence_refiner"):
        groups.append(
            ("v10_refiner", model.sequence_refiner.parameters(), "v10_learning_rate", 3e-5)
        )
    parameters = [{"params": list(values), "lr": float(training.get(key, default)), "group_name": name}
                  for name, values, key, default in groups]
    return torch.optim.AdamW(parameters, weight_decay=float(training.get("weight_decay", 1e-4)),
                             betas=tuple(training.get("betas", [0.9, 0.999])))


def dual_loader(loader, graph_vocab):
    kwargs = dict(batch_size=loader.batch_size, num_workers=loader.num_workers,
                  pin_memory=loader.pin_memory, collate_fn=DualTargetCollator(loader.collate_fn, graph_vocab),
                  drop_last=False)
    if loader.sampler.__class__.__name__ == "RandomSampler": kwargs["shuffle"] = True
    else: kwargs["sampler"] = loader.sampler
    return DataLoader(loader.dataset, **kwargs)


def move(batch, device):
    keys = ("images", "widths", "targets", "target_lengths", "required_timesteps",
            "grapheme_targets", "grapheme_target_lengths", "grapheme_required_timesteps")
    for key in keys: batch[key] = batch[key].to(device)
    return batch


def optimizer_step(scaler, optimizer, scheduler, interval, model, gradient_clip):
    """Step the scheduler only when GradScaler performed an optimizer update."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=not scaler.is_enabled())
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    update_was_applied = scaler.get_scale() >= scale_before
    if update_was_applied and scheduler and interval == "batch":
        scheduler.step()
    return update_was_applied


def set_visual_encoder_trainable(model, trainable, freeze_batch_norm=False):
    """Freeze parameters and batch-normalization statistics without changing topology."""
    for parameter in model.visual_encoder.parameters():
        parameter.requires_grad_(trainable)
    if not trainable:
        model.visual_encoder.eval()
    elif freeze_batch_norm:
        for module in model.visual_encoder.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


def decode_confidence(logits, lengths, blank):
    probabilities = logits.float().softmax(-1)
    result = []
    for index, length in enumerate(lengths.tolist()):
        frames = probabilities[index, :int(length)]
        best_probability, best_token = frames.max(-1)
        nonblank = best_token != blank
        result.append(float(best_probability[nonblank].mean()) if nonblank.any() else 0.0)
    return result


def validate(model, loader, loss_fn, char_vocab, device):
    model.eval(); records = []; losses = []; blank = valid = 0; sample_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            char_logits, graph_logits, lengths = model(batch["images"], batch["widths"])
            parts = loss_fn(char_logits, graph_logits, lengths, batch); losses.append(float(parts["total"]) * len(batch["texts"])); sample_count += len(batch["texts"])
            predictions = greedy_decode(char_logits, char_vocab, lengths)
            confidences = decode_confidence(char_logits, lengths, char_vocab.blank_id)
            best = char_logits.argmax(-1)
            for i, length in enumerate(lengths.tolist()):
                blank += int((best[i, :int(length)] == char_vocab.blank_id).sum()); valid += int(length)
            for ref, hyp, writer, sample, confidence in zip(
                batch["texts"], predictions, batch["writer_ids"], batch["sample_ids"], confidences, strict=True
            ):
                operations = __import__("src.metrics.text_metrics", fromlist=["edit_operations"]).edit_operations(
                    graphemes(ref), graphemes(hyp))
                distance = sum(operations.values())
                records.append({"reference": ref, "prediction": hyp, "writer_id": writer,
                                "sample_id": sample, "confidence": confidence,
                                "sample_grapheme_cer": distance / max(1, len(graphemes(ref))),
                                "sample_deletions": operations["deletions"]})
    if not records: raise ValueError("Validation loader is empty")
    metrics, char_conf, graph_conf = validation_report(records)
    metrics.update({"loss": sum(losses)/max(1, sample_count), "blank_rate": blank/max(1, valid)})
    return metrics, records, char_conf, graph_conf


def checkpoint(epoch, model, optimizer, scheduler, scaler, config, char_vocab, graph_vocab,
               history, early, best):
    is_v10 = bool(config.get("v10", {}).get("enabled", False))
    return {"format_version": 10 if is_v10 else 9,
            "model_family": "BN_HTR_V10_HIGH_ACCURACY" if is_v10 else "BN_HTR_V9_GRAPHEME_AWARE",
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict(), "config": config,
            "vocabulary": char_vocab.to_dict(), "grapheme_vocabulary": graph_vocab.to_dict(),
            "history": history, "early_stopping": early.state_dict(), "best_val_cer": best}


def main():
    args = parser().parse_args(); config = load_config(args.config, args.set)
    run_dir = args.run_dir.expanduser().resolve()
    if args.restart_optimization and not args.resume:
        raise ValueError("Optimization restart requires --resume")
    if args.resume:
        if not args.resume.is_file(): raise FileNotFoundError(args.resume)
        if args.best_checkpoint and not args.best_checkpoint.is_file():
            raise FileNotFoundError(args.best_checkpoint)
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty V9 run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["experiment"].get("seed", 42)); seed_everything(seed, True)
    data = config["data"]
    split_paths = {name: resolve_path(data[f"{name}_csv"]) for name in ("train", "val", "test")}
    split_report = validate_splits(split_paths, data_root=resolve_path(data["root"]),
                                   hash_images=False, inspect_images=False,
                                   max_label_graphemes=int(data.get("max_label_graphemes", 200)))
    if not split_report["passed"]: raise RuntimeError(f"Writer/split leakage: {split_report['serious']}")
    char_vocab = build_vocabulary(config)
    train_frame = pd.read_csv(split_paths["train"], keep_default_na=False)
    graph_vocab = GraphemeVocabulary.build(train_frame["text"].astype(str), strategy="grapheme",
                                            add_unk=bool(data.get("add_unk", True)))
    device = select_device(config["training"].get("device", "auto"))
    base_cfg = copy.deepcopy(config["model"]); base_cfg["pretrained"] = False
    v10_cfg = config.get("v10", {})
    is_v10 = bool(v10_cfg.get("enabled", False))
    base_model = build_model(base_cfg, len(char_vocab))
    if is_v10:
        model = V10GraphemeAwareCTC(
            base_model,
            len(graph_vocab),
            temporal_kernel=int(v10_cfg.get("temporal_kernel", 5)),
            refinement_dropout=float(v10_cfg.get("refinement_dropout", 0.15)),
        ).to(device)
    else:
        model = GraphemeAwareCTC(base_model, len(graph_vocab)).to(device)
    init_metadata = None
    if args.init_checkpoint:
        initializer = load_v9_weights_only if is_v10 else load_v8_weights_only
        init_metadata = initializer(model, args.init_checkpoint.expanduser().resolve(), device)
        write_json(run_dir / "initialization_metadata.json", init_metadata)
    development_splits = ("train", "val")
    minimum_width = int(config["image"].get("min_width", 1))

    def feasibility_output_lengths(widths):
        # The transform pads every image to min_width before the encoder.
        return model.output_lengths(widths.clamp_min(minimum_width))

    ctc_report = validate_ctc_feasibility(
        {split: split_paths[split] for split in development_splits},
        resolve_path(data["root"]),
        char_vocab,
        int(config["image"]["height"]),
        int(config["image"]["max_width"]),
        feasibility_output_lengths,
    )
    ctc_policy = data.get("ctc_infeasible_policy", "error")
    if not ctc_report["passed"] and ctc_policy == "error":
        raise RuntimeError(
            f"CTC-infeasible samples detected: {ctc_report['infeasible'][:10]}"
        )
    if not ctc_report["passed"] and ctc_policy != "exclude_with_manifest":
        raise ValueError(f"Unsupported data.ctc_infeasible_policy: {ctc_policy}")
    exclusions = {
        split: {
            record["image_path"]
            for record in ctc_report["infeasible"]
            if record["split"] == split
        }
        for split in development_splits
    }
    write_json(run_dir / "ctc_feasibility.json", ctc_report)
    pd.DataFrame(ctc_report["infeasible"]).to_csv(
        run_dir / "ctc_exclusions.csv", index=False
    )
    print(
        f"CTC feasibility policy={ctc_policy}; "
        f"excluded train={len(exclusions['train'])}, val={len(exclusions['val'])}",
        flush=True,
    )
    base_train, base_val = build_loaders(
        config,
        char_vocab,
        model,
        smoke_test=args.smoke_test,
        exclusions=exclusions,
    )
    train_loader, val_loader = dual_loader(base_train, graph_vocab), dual_loader(base_val, graph_vocab)
    optimizer = make_optimizer(model, config)
    scheduler, interval = build_scheduler(optimizer, config["training"], len(train_loader))
    error = config.get("error_aware", {}); graph_cfg = config.get("grapheme_aux", {})
    enabled = bool(error.get("enabled", False)); power = float(error.get("frequency_power", .5))
    maximum = float(error.get("maximum_weight", 3.0))
    loss_fn = V9MultiTaskCTCLoss(char_vocab.blank_id, graph_vocab.blank_id,
        float(graph_cfg.get("weight", .2)) if graph_cfg.get("enabled", True) else 0.0, enabled,
        token_difficulty(char_vocab, power, maximum) if enabled else None,
        token_difficulty(graph_vocab, power, maximum) if enabled else None,
        normalize_by_target_length=bool(config["training"].get("normalize_ctc_by_target_length", False))).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(config["training"].get("mixed_precision", True)))
    early_cfg = config.get("early_stopping", {}); early = EarlyStopping(
        patience=int(early_cfg.get("patience", 8)), mode="min", min_delta=float(early_cfg.get("min_delta", .001)))
    history = []; start = 1; best = math.inf
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        expected_version = 10 if is_v10 else 9
        expected_family = "BN_HTR_V10_HIGH_ACCURACY" if is_v10 else "BN_HTR_V9_GRAPHEME_AWARE"
        if state.get("format_version") != expected_version or state.get("model_family") != expected_family:
            raise ValueError(f"--resume accepts only a matching V{expected_version} checkpoint")
        assert_vocabulary(state, char_vocab, graph_vocab)
        model.load_state_dict(state["model_state_dict"], strict=True)
        if args.restart_optimization:
            optimizer = make_optimizer(model, config)
            schedule_config = dict(config["training"])
            schedule_config["epochs"] = int(config["training"]["epochs"]) - int(state["epoch"])
            scheduler, interval = build_scheduler(optimizer, schedule_config, len(train_loader))
        else:
            optimizer.load_state_dict(state["optimizer_state_dict"])
            if scheduler and state.get("scheduler_state_dict"): scheduler.load_state_dict(state["scheduler_state_dict"])
            if state.get("scaler_state_dict"): scaler.load_state_dict(state["scaler_state_dict"])
        if not args.restart_optimization and state.get("rng_state"):
            import random, numpy as np
            rng = state["rng_state"]
            random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if device.type == "cuda" and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])
        history = state.get("history", [])
        if not args.reset_early_stopping:
            early.load_state_dict(state.get("early_stopping", {}))
        best = float(state.get("best_val_cer", math.inf)); start = int(state["epoch"]) + 1
        if args.best_checkpoint:
            preserved = torch.load(args.best_checkpoint, map_location="cpu", weights_only=False)
            if preserved.get("format_version") != expected_version or preserved.get("model_family") != expected_family:
                raise ValueError(f"--best-checkpoint must be a matching V{expected_version} checkpoint")
            assert_vocabulary(preserved, char_vocab, graph_vocab)
            preserved_best = float(preserved.get("best_val_cer", math.inf))
            if preserved_best > best + 1e-12:
                raise ValueError("--best-checkpoint is worse than the best CER recorded by --resume")
            best_destination = run_dir / "best_model.pt"
            if args.best_checkpoint.expanduser().resolve() != best_destination.resolve():
                shutil.copy2(args.best_checkpoint, best_destination)
            preserved_history = preserved.get("history", [])
            candidates = [row for row in preserved_history if "val_cer" in row]
            if candidates:
                best_row = min(candidates, key=lambda row: float(row["val_cer"]))
                write_json(run_dir / "best_metrics.json", {
                    key.removeprefix("val_"): value for key, value in best_row.items()
                    if key == "epoch" or key.startswith("val_")
                })
        if start > int(config["training"]["epochs"]):
            raise ValueError(
                f"Checkpoint is already at epoch {state['epoch']}; target epoch "
                f"{config['training']['epochs']} must be greater than the checkpoint epoch"
            )
    save_config(config, run_dir / "experiment_config.yaml"); char_vocab.save(run_dir / "vocabulary.json")
    graph_vocab.save(run_dir / "grapheme_vocabulary.json")
    write_json(run_dir / "environment.json", {**environment_metadata(seed), "device": str(device),
               "split_integrity": split_report, "test_evaluated": False})
    epochs = start if args.smoke_test else int(config["training"]["epochs"])
    final = None
    phase_start = start
    freeze_epochs = int(config["training"].get("freeze_visual_encoder_epochs", 0))
    freeze_visual_batch_norm = bool(config["training"].get("freeze_visual_batch_norm", False))
    if freeze_epochs < 0:
        raise ValueError("training.freeze_visual_encoder_epochs must not be negative")
    configured_freeze_until = config["training"].get("freeze_visual_encoder_until_epoch")
    freeze_until = (
        int(configured_freeze_until)
        if configured_freeze_until is not None
        else phase_start + freeze_epochs - 1
    )
    for epoch in range(start, epochs + 1):
        model.train()
        visual_encoder_frozen = epoch <= freeze_until
        set_visual_encoder_trainable(
            model, not visual_encoder_frozen, freeze_batch_norm=freeze_visual_batch_norm
        )
        optimizer.zero_grad(set_to_none=True); totals = {k: 0.0 for k in ("total","char","grapheme","auxiliary")}; steps = 0
        began = time.perf_counter()
        for batch_index, batch in enumerate(train_loader):
            if args.smoke_test and batch_index >= 2: break
            batch = move(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                char_logits, graph_logits, lengths = model(batch["images"], batch["widths"])
                parts = loss_fn(char_logits, graph_logits, lengths, batch); scaled = parts["total"] / accumulation_divisor(batch_index, min(2, len(train_loader)) if args.smoke_test else len(train_loader), int(config["training"].get("gradient_accumulation_steps", 1)))
            scaler.scale(scaled).backward(); accumulation = int(config["training"].get("gradient_accumulation_steps", 1))
            if (batch_index + 1) % accumulation == 0:
                optimizer_step(
                    scaler, optimizer, scheduler, interval, model,
                    float(config["training"].get("gradient_clip", 5)),
                )
            for key in totals: totals[key] += float(parts[key].detach())
            steps += 1
        if steps and steps % accumulation:
            optimizer_step(
                scaler, optimizer, scheduler, interval, model,
                float(config["training"].get("gradient_clip", 5)),
            )
        final, records, char_conf, graph_conf = validate(model, val_loader, loss_fn, char_vocab, device)
        if scheduler and interval == "epoch": scheduler.step()
        elif scheduler and interval == "metric":
            scheduler_metric = str(config["training"].get("scheduler_metric", "cer"))
            if scheduler_metric not in final:
                raise ValueError(f"Unknown scheduler metric: {scheduler_metric}")
            scheduler.step(final[scheduler_metric])
        _, stop = early.update(final["cer"])
        improved = float(final["cer"]) < best
        best = min(best, float(final["cer"]))
        row = {"epoch": epoch, **{f"train_{k}_loss": value/max(1,steps) for k,value in totals.items()},
               **{f"val_{k}": value for k,value in final.items()}, "lr": max(g["lr"] for g in optimizer.param_groups),
               "learning_rates": {g["group_name"]: g["lr"] for g in optimizer.param_groups},
               "visual_encoder_frozen": visual_encoder_frozen,
               "epoch_seconds": time.perf_counter()-began}
        history.append(row); state = checkpoint(epoch, model, optimizer, scheduler, scaler, config,
                                                char_vocab, graph_vocab, history, early, best)
        import random, numpy as np
        state["rng_state"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(),
                              "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        atomic_save(run_dir / "last_model.pt", state)
        previous_rows = history[:-1]
        previous_best_wer = min(
            (float(item["val_wer"]) for item in previous_rows if "val_wer" in item),
            default=math.inf,
        )
        previous_best_loss = min(
            (float(item["val_loss"]) for item in previous_rows if "val_loss" in item),
            default=math.inf,
        )
        if float(row["val_wer"]) < previous_best_wer:
            atomic_save(run_dir / "best_wer_model.pt", state)
        if float(row["val_loss"]) < previous_best_loss:
            atomic_save(run_dir / "best_loss_model.pt", state)
        status = excellent_status(final)
        if status["excellent_target_met"]:
            atomic_save(run_dir / "excellent_model.pt", state)
            write_json(run_dir / "excellent_metrics.json", {**final, "epoch": epoch, **status})
        if improved: atomic_save(run_dir / "best_model.pt", state); write_json(run_dir / "best_metrics.json", {**final, "epoch": epoch})
        if is_v10 and bool(v10_cfg.get("save_every_epoch", True)):
            atomic_save(run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt", state)
        pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False); write_json(run_dir / "training_history.json", history)
        char_ops = {k: final[f"character_{k}"] for k in ("substitutions","deletions","insertions")}
        graph_ops = {k: final[f"grapheme_{k}"] for k in ("substitutions","deletions","insertions")}
        char_errors, graph_errors = sum(char_ops.values()), sum(graph_ops.values())
        write_json(run_dir / "character_confusions.json", {"operations": char_ops,
            "percentages": {k: 100*v/max(1,char_errors) for k,v in char_ops.items()}, "top_confusions": char_conf})
        write_json(run_dir / "grapheme_confusions.json", {"operations": graph_ops,
            "percentages": {k: 100*v/max(1,graph_errors) for k,v in graph_ops.items()}, "top_confusions": graph_conf})
        if config.get("writer_analysis", {}).get("enabled", True):
            report = writer_report(records)
            if report is not None: write_json(run_dir / "writer_metrics.json", report)
        if config.get("confidence_analysis", {}).get("enabled", True): write_json(run_dir / "confidence_analysis.json", confidence_report(records))
        print(f"Epoch {epoch}/{epochs} train={row['train_total_loss']:.4f} val={final['loss']:.4f} CER={final['cer']:.4f} gCER={final['grapheme_cer']:.4f} WER={final['wer']:.4f} best={best:.4f}", flush=True)
        if stop and not args.smoke_test and not args.run_to_target_epoch: break
    targets = config.get("targets", {})
    best_rows = [row for row in history if "val_cer" in row]
    best_row = min(best_rows, key=lambda row: float(row["val_cer"])) if best_rows else {}
    best_model_wer = float(best_row.get("val_wer", math.inf))
    target_status = {
        "validation_cer_target": targets.get("validation_cer"),
        "validation_wer_target": targets.get("validation_wer"),
        "best_validation_cer": best,
        "best_model_validation_wer": best_model_wer,
        "cer_target_met": best < float(targets["validation_cer"]) if targets.get("validation_cer") is not None else None,
        "wer_target_met": best_model_wer < float(targets["validation_wer"])
                          if targets.get("validation_wer") is not None else None,
    }
    target_status.update(excellent_status({key.removeprefix("val_"): value for key, value in best_row.items()}))
    target_status["any_epoch_excellent"] = any(excellent_status({key.removeprefix("val_"): value for key, value in row.items()})["excellent_target_met"] for row in history)
    write_json(run_dir / "target_status.json", target_status)
    write_json(run_dir / "training_summary.json", {"last_epoch": history[-1]["epoch"],
               "best_val_cer": best, "features": {"grapheme_aux": graph_cfg, "error_aware": error},
               "target_status": target_status, "test_evaluated": False})
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(history); figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0,0].plot(frame.epoch, frame.train_total_loss, label="train"); axes[0,0].plot(frame.epoch, frame.val_loss, label="validation"); axes[0,0].legend(); axes[0,0].set_title("Loss")
    axes[0,1].plot(frame.epoch, frame.val_cer); axes[0,1].set_title("Character CER")
    axes[1,0].plot(frame.epoch, frame.val_grapheme_cer, label="grapheme CER"); axes[1,0].plot(frame.epoch, frame.val_wer, label="WER"); axes[1,0].legend()
    axes[1,1].plot(frame.epoch, frame.lr); axes[1,1].set_title("Learning rate")
    figure.tight_layout(); figure.savefig(run_dir / "training_curves.png", dpi=160); plt.close(figure)
    version = "V10" if is_v10 else "V9"
    print(f"{version} training finished. HELD-OUT TEST SET HAS NOT BEEN EVALUATED.", flush=True)


if __name__ == "__main__": main()
