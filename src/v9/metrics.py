"""Validation-only V9 metrics, error analysis, writer analysis, and confidence."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median, pstdev
import unicodedata

from src.data.vocabulary import graphemes, normalize_text
from src.metrics.text_metrics import edit_operations


def _aligned(reference, hypothesis):
    rows, cols = len(reference), len(hypothesis)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1): cost[i][0] = i
    for j in range(cols + 1): cost[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost[i][j] = min(cost[i-1][j]+1, cost[i][j-1]+1,
                             cost[i-1][j-1]+(reference[i-1] != hypothesis[j-1]))
    out, i, j = [], rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + (reference[i-1] != hypothesis[j-1]):
            out.append((reference[i-1], hypothesis[j-1])); i -= 1; j -= 1
        elif i and cost[i][j] == cost[i-1][j] + 1:
            out.append((reference[i-1], "<DEL>")); i -= 1
        else:
            out.append(("<INS>", hypothesis[j-1])); j -= 1
    return reversed(out)


def sequence_metrics(references, hypotheses, unit):
    totals = Counter(); ref_total = pred_total = exact = 0
    confusions = Counter()
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref, hyp = normalize_text(ref), normalize_text(hyp)
        a, b = unit(ref), unit(hyp)
        ops = edit_operations(a, b); totals.update(ops)
        ref_total += len(a); pred_total += len(b); exact += ref == hyp
        confusions.update(pair for pair in _aligned(a, b) if pair[0] != pair[1])
    errors = sum(totals.values())
    report = {
        "error_rate": errors / max(1, ref_total), "errors": errors,
        "substitutions": totals["substitutions"], "deletions": totals["deletions"],
        "insertions": totals["insertions"], "reference_units": ref_total,
        "predicted_units": pred_total, "prediction_reference_ratio": pred_total / max(1, ref_total),
        "exact_accuracy": exact / max(1, len(references)),
    }
    for name in ("substitutions", "deletions", "insertions"):
        report[f"{name}_percentage"] = 100.0 * report[name] / max(1, errors)
    confusion_rows = []
    for (a, b), n in confusions.most_common(100):
        source = "" if a == "<INS>" else a
        confusion_rows.append({"reference": a, "prediction": b, "count": n,
            "reference_contains_virama": "\u09cd" in source,
            "reference_contains_combining_mark": any(unicodedata.combining(ch) for ch in source),
            "reference_is_multicodepoint": len(source) > 1})
    return report, confusion_rows


def validation_report(records):
    refs = [r["reference"] for r in records]; hyps = [r["prediction"] for r in records]
    char, char_conf = sequence_metrics(refs, hyps, list)
    graph, graph_conf = sequence_metrics(refs, hyps, graphemes)
    word, _ = sequence_metrics(refs, hyps, str.split)
    metrics = {
        "samples": len(records), "cer": char["error_rate"],
        "grapheme_cer": graph["error_rate"], "wer": word["error_rate"],
        "exact_accuracy": char["exact_accuracy"],
        "prediction_reference_ratio": char["prediction_reference_ratio"],
        "word_prediction_reference_ratio": word["prediction_reference_ratio"],
        **{f"character_{k}": char[k] for k in ("substitutions", "deletions", "insertions")},
        **{f"grapheme_{k}": graph[k] for k in ("substitutions", "deletions", "insertions")},
        **{f"character_{k}_percentage": char[f"{k}_percentage"] for k in ("substitutions", "deletions", "insertions")},
        **{f"grapheme_{k}_percentage": graph[f"{k}_percentage"] for k in ("substitutions", "deletions", "insertions")},
        "character_reference_units": char["reference_units"],
        "character_predicted_units": char["predicted_units"],
        "grapheme_reference_units": graph["reference_units"],
        "grapheme_predicted_units": graph["predicted_units"],
    }
    return metrics, char_conf, graph_conf


def writer_report(records):
    groups = defaultdict(list)
    for row in records:
        if str(row.get("writer_id", "")): groups[str(row["writer_id"])].append(row)
    if not groups: return None
    writers = []
    for writer, rows in groups.items():
        metrics, _, _ = validation_report(rows)
        writers.append({"writer_id": writer, "sample_count": len(rows),
                        "cer": metrics["cer"], "grapheme_cer": metrics["grapheme_cer"],
                        "wer": metrics["wer"]})
    writers.sort(key=lambda row: row["cer"])
    summary = {"writer_count": len(writers), "writers": writers,
               "best_writer": writers[0], "worst_writer": writers[-1]}
    for key in ("cer", "grapheme_cer", "wer"):
        values = [row[key] for row in writers]
        summary[f"mean_{key}"] = mean(values); summary[f"median_{key}"] = median(values)
        summary[f"std_{key}"] = pstdev(values)
    return summary


def confidence_report(records, bins=10):
    if not records: return {"available": False}
    bucket_total = [0] * bins; bucket_conf = [0.0] * bins; bucket_correct = [0.0] * bins
    for row in records:
        confidence = min(1.0, max(0.0, float(row["confidence"])))
        index = min(bins - 1, int(confidence * bins))
        bucket_total[index] += 1; bucket_conf[index] += confidence
        bucket_correct[index] += float(row["reference"] == row["prediction"])
    n = len(records); ece = 0.0; table = []
    for i, count in enumerate(bucket_total):
        if not count: continue
        avg_conf, accuracy = bucket_conf[i] / count, bucket_correct[i] / count
        ece += count / n * abs(avg_conf - accuracy)
        table.append({"lower": i/bins, "upper": (i+1)/bins, "count": count,
                      "mean_confidence": avg_conf, "sequence_accuracy": accuracy})
    ordered = sorted(records, key=lambda row: row["confidence"])
    quartile = max(1, len(records) // 4)
    def correlation(left, right):
        if len(left) < 2 or pstdev(left) == 0 or pstdev(right) == 0: return None
        a, b = mean(left), mean(right)
        return sum((x-a)*(y-b) for x,y in zip(left,right,strict=True)) / (
            len(left) * pstdev(left) * pstdev(right))
    confidences = [float(r["confidence"]) for r in records]
    writer_groups = defaultdict(list)
    for row in records:
        if str(row.get("writer_id", "")): writer_groups[str(row["writer_id"])].append(row)
    writer_points = [{"writer_id": writer, "mean_confidence": mean(r["confidence"] for r in rows),
                      "mean_grapheme_cer": mean(r["sample_grapheme_cer"] for r in rows)}
                     for writer, rows in writer_groups.items()]
    return {"available": True, "ece_sequence_exact": ece, "bins": table,
            "lowest_confidence_mean_grapheme_cer": mean(r["sample_grapheme_cer"] for r in ordered[:quartile]),
            "highest_confidence_mean_grapheme_cer": mean(r["sample_grapheme_cer"] for r in ordered[-quartile:]),
            "confidence_grapheme_cer_correlation": correlation(confidences, [r["sample_grapheme_cer"] for r in records]),
            "confidence_deletions_correlation": correlation(confidences, [r["sample_deletions"] for r in records]),
            "writer_confidence_summary": writer_points,
            "note": "Confidence is mean max non-blank frame probability; ECE uses sequence exactness."}
