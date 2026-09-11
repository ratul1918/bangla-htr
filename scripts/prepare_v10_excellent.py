"""Create one immutable 20-epoch continuation plan in the existing run directory."""
import argparse, copy, hashlib, json, shutil, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configuration import load_config, save_config

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(run_dir, runtime_config):
    run_dir = Path(run_dir); config = load_config(runtime_config)
    plan_path = run_dir / "excellent_20epoch_plan.json"
    hashes = {split: digest(config["data"][f"{split}_csv"]) for split in ("train", "val", "test")}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if hashes != plan["split_sha256"]:
            raise ValueError("Split CSVs changed since continuation started")
        return plan
    last = torch.load(run_dir / "last_model.pt", map_location="cpu", weights_only=False)
    best = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    for state in (last, best):
        if state.get("format_version") != 10 or state.get("model_family") != "BN_HTR_V10_HIGH_ACCURACY":
            raise ValueError("Expected compatible V10 checkpoints")
    for key in ("vocabulary", "grapheme_vocabulary"):
        if last[key] != best[key]: raise ValueError(f"Checkpoint {key} mismatch")
    if last["model_state_dict"].keys() != best["model_state_dict"].keys():
        raise ValueError("Model parameter names differ")
    for key in last["model_state_dict"]:
        if last["model_state_dict"][key].shape != best["model_state_dict"][key].shape:
            raise ValueError(f"Incompatible tensor {key}")
    if float(best["best_val_cer"]) > float(last["best_val_cer"]) + 1e-12:
        raise ValueError("Supplied best checkpoint is worse than the recorded best")
    backup = run_dir / "before_excellent_20epochs"; backup.mkdir(exist_ok=True)
    for name in ("last_model.pt", "best_model.pt", "metrics.csv", "training_history.json", "experiment_config.yaml"):
        source = run_dir / name
        if source.is_file() and not (backup / name).exists(): shutil.copyfile(source, backup / name)
    plan = {"start_epoch": int(last["epoch"]), "target_epoch": int(last["epoch"]) + 20,
            "additional_epochs": 20, "seed": 42, "source_weight_epoch": int(best["epoch"]),
            "split_sha256": hashes, "mode": "best_weights_fresh_optimizer_preserved_epoch_history"}
    initial = dict(last); initial["model_state_dict"] = best["model_state_dict"]
    initial["best_val_cer"] = best["best_val_cer"]
    initial["continuation_source"] = plan
    torch.save(initial, run_dir / "excellent_restart_input.pt")
    tmp = plan_path.with_suffix(".tmp"); tmp.write_text(json.dumps(plan, indent=2)); tmp.replace(plan_path)
    return plan

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--run-dir", required=True); parser.add_argument("--config", required=True)
    args = parser.parse_args(); print(json.dumps(prepare(args.run_dir, args.config), indent=2))
