"""Full-dataset evaluation with greedy or prefix-beam decoding."""

from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data.vocabulary import GraphemeVocabulary, graphemes
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode
from src.metrics.length_analysis import length_group
from src.metrics.text_metrics import corpus_metrics, edit_distance


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    vocabulary: GraphemeVocabulary,
    device: torch.device,
    decoder: str = "greedy",
    beam_width: int = 10,
    normalization: str | None = "NFC",
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    records: list[dict[str, Any]] = []
    for batch in tqdm(dataloader, desc=f"evaluate:{decoder}", leave=False):
        images = batch["images"].to(device)
        widths = batch["widths"].to(device)
        logits, input_lengths = model(images, widths)
        if decoder == "greedy":
            predictions = greedy_decode(logits, vocabulary, input_lengths)
        elif decoder == "beam":
            predictions = beam_search_decode(
                logits, vocabulary, input_lengths, beam_width=beam_width
            )
        else:
            raise ValueError(f"Unsupported decoder: {decoder}")
        for index, (ground_truth, prediction) in enumerate(
            zip(batch["texts"], predictions, strict=True)
        ):
            target_tokens = graphemes(ground_truth)
            prediction_tokens = graphemes(prediction)
            distance = edit_distance(target_tokens, prediction_tokens)
            records.append(
                {
                    "image_path": batch["image_paths"][index],
                    "writer_id": batch["writer_ids"][index],
                    "sample_id": batch["sample_ids"][index],
                    "ground_truth": ground_truth,
                    "prediction": prediction,
                    "target_length": len(target_tokens),
                    "prediction_length": len(prediction_tokens),
                    "edit_distance": distance,
                    "sample_cer": distance / max(1, len(target_tokens)),
                    "exact_match": ground_truth == prediction,
                    "length_group": length_group(len(target_tokens)),
                    "decoder": decoder,
                }
            )
    predictions = pd.DataFrame(records)
    metrics = corpus_metrics(
        predictions["ground_truth"].tolist(),
        predictions["prediction"].tolist(),
        normalization=normalization,
    )
    metrics.update(decoder=decoder, beam_width=beam_width if decoder == "beam" else None)
    return metrics, predictions
