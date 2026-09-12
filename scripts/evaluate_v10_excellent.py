"""Full validation selection and one frozen full-test evaluation, without exclusions."""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configuration import load_config
from src.experiment import build_validation_loader, build_test_loader
from src.evaluation.evaluate import evaluate_model
from src.training.checkpoint import vocabulary_from_checkpoint
from src.v10.inference import build_checkpoint_model
from src.v10.continuation import excellent_status
from src.v8_runtime import select_device

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--config", required=True); p.add_argument("--output", required=True, type=Path)
    p.add_argument("--beam-widths", nargs="*", type=int, default=[5, 10])
    p.add_argument("--frozen-selection", type=Path)
    args = p.parse_args()
    if any(w < 1 for w in args.beam_widths): raise ValueError("Invalid beam width")
    if args.output.exists(): raise FileExistsError(f"Refusing to overwrite {args.output}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    runtime = load_config(args.config)
    config = checkpoint["config"]
    config["data"] = runtime["data"]
    config["training"]["device"] = runtime["training"]["device"]
    config["training"]["num_workers"] = 0
    vocabulary = vocabulary_from_checkpoint(checkpoint)
    device = select_device(config["training"]["device"])
    model = build_checkpoint_model(checkpoint, len(vocabulary), device)
    fingerprint = file_hash(args.checkpoint)
    split = "test" if args.frozen_selection else "validation"
    if args.frozen_selection:
        frozen = json.loads(args.frozen_selection.read_text())
        if frozen["checkpoint_sha256"] != fingerprint: raise ValueError("Frozen checkpoint changed")
        if frozen["test_csv_sha256"] != file_hash(config["data"]["test_csv"]): raise ValueError("Test split changed")
        choice = frozen["selected"]
        decoders = [(choice["decoder"], choice.get("beam_width") or 10)]
        loader = build_test_loader(config, vocabulary, model)
    else:
        decoders = [("greedy", 10)] + [("beam", w) for w in args.beam_widths]
        loader = build_validation_loader(config, vocabulary, model)
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for decoder, width in decoders:
        metrics, predictions = evaluate_model(model, loader, vocabulary, device, decoder, width,
                                               normalization=config["data"].get("unicode_normalization", "NFC"))
        if metrics["samples"] != len(loader.dataset): raise ValueError("Incomplete evaluation")
        metrics.update(excellent_status(metrics)); results.append(metrics)
        predictions.to_csv(args.output.with_name(args.output.stem + f"_{decoder}_{width}_predictions.csv"), index=False)
    selected = min(results, key=lambda r: (not r["excellent_target_met"], r["cer"], r["wer"], -r["exact_accuracy"]))
    payload = {"split": split, "checkpoint": str(args.checkpoint), "checkpoint_sha256": fingerprint,
               "samples_excluded": 0, "results": results, "selected": selected,
               "test_evaluated": bool(args.frozen_selection)}
    if args.frozen_selection:
        payload["test_csv_sha256"] = file_hash(config["data"]["test_csv"])
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))

if __name__ == "__main__": main()
