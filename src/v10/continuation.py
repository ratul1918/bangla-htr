"""Pure continuation safeguards and joint, measured excellent-target gates."""
import math


def excellent_status(metrics):
    values = [float(metrics.get(key, float("nan"))) for key in ("cer", "wer", "exact_accuracy")]
    valid = int(metrics.get("samples", 0)) > 0 and all(math.isfinite(v) for v in values)
    cer, wer, exact = values
    return {"cer_target_met": valid and cer <= 0.05,
            "wer_target_met": valid and wer <= 0.15,
            "exact_target_met": valid and exact > 0.50,
            "excellent_target_met": valid and cer <= 0.05 and wer <= 0.15 and exact > 0.50,
            "stretch_target_met": valid and cer <= 0.03 and wer <= 0.08 and exact > 0.50,
            "targets": {"cer_max": 0.05, "wer_max": 0.15, "exact_accuracy_min_exclusive": 0.50}}


def assert_vocabulary(state, char_vocab, graph_vocab):
    for name, vocabulary in [("vocabulary", char_vocab), ("grapheme_vocabulary", graph_vocab)]:
        if state.get(name) != vocabulary.to_dict():
            raise ValueError(f"{name} changed: resume would corrupt token-to-class mapping")


def accumulation_divisor(batch_index, batches, accumulation):
    if accumulation < 1 or batches < 1 or not 0 <= batch_index < batches:
        raise ValueError("Invalid gradient accumulation window")
    start = (batch_index // accumulation) * accumulation
    return min(accumulation, batches - start)
