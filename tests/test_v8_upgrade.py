from __future__ import annotations

from pathlib import Path

import pytest
import pandas as pd
import torch

from scripts.train import build_argument_parser, select_run_directory
from src.configuration import load_config
from src.data.vocabulary import GraphemeVocabulary, graphemes, normalize_text
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode
from src.metrics.text_metrics import corpus_metrics, vowel_sign_error_analysis
from src.models.factory import build_model
from src import experiment as experiment_module
from src.training.checkpoint import average_model_checkpoints, save_checkpoint
from src.training.optimizer import build_optimizer, optimizer_group_summary
from src.training.sampling import TargetedTrainingSampler


def test_nfc_normalization_and_bangla_graphemes():
    decomposed = "A\u030a"
    assert normalize_text(decomposed) == "Å"
    assert normalize_text(decomposed, None) == decomposed
    assert graphemes("বাংলা") == ["বাং", "লা"]


def test_codepoint_cer_grapheme_cer_wer_and_vowel_analysis():
    metrics = corpus_metrics(["কা কথা"], ["ক কথা"])
    assert metrics["cer"] == pytest.approx(1 / 6)
    assert metrics["grapheme_cer"] == pytest.approx(1 / 4)
    assert metrics["wer"] == pytest.approx(0.5)
    assert metrics["deletions"] == 1
    assert metrics["length_ratio"] == pytest.approx(5 / 6)
    assert metrics["codepoint_confusions"] == []
    assert metrics["grapheme_confusions"][0]["ground_truth"] == "কা"
    analysis = vowel_sign_error_analysis(["কা"], ["ক"])
    assert analysis["signs"]["া"]["deletions"] == 1
    assert analysis["total_vowel_sign_errors"] == 1


def test_optimizer_groups_have_separate_lrs_and_exact_coverage():
    model = build_model(
        {"type": "cnn_transformer_ctc", "d_model": 32, "transformer_layers": 1,
         "attention_heads": 4, "feedforward_dim": 64, "dropout": 0.0},
        12,
    )
    optimizer = build_optimizer(
        model, {"optimizer": "adamw", "learning_rate": 2e-5,
                "encoder_learning_rate": 5e-6, "weight_decay": 1e-4}
    )
    summary = optimizer_group_summary(optimizer)
    assert [item["name"] for item in summary] == ["visual_encoder", "sequence_head"]
    assert [item["learning_rate"] for item in summary] == pytest.approx([5e-6, 2e-5])
    grouped = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert len({id(parameter) for parameter in grouped}) == len(grouped)
    assert {id(parameter) for parameter in grouped} == {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }


def test_greedy_and_prefix_beam_handle_blanks_and_repeats():
    vocabulary = GraphemeVocabulary(tokens=["ক", "া"], add_unk=False, strategy="codepoint")
    logits = torch.full((1, 5, len(vocabulary)), -8.0)
    for time, token in enumerate([1, 1, 0, 1, 2]):
        logits[0, time, token] = 8.0
    lengths = torch.tensor([5])
    assert greedy_decode(logits, vocabulary, lengths) == ["ককা"]
    for width in (5, 10, 25):
        assert beam_search_decode(logits, vocabulary, lengths, width) == ["ককা"]


def test_confusion_and_hard_sampling_are_train_only_and_75_25():
    labels = ["কা", "ঘর", "তা", "পথ"]
    sampler = TargetedTrainingSampler(
        labels, confusion_enabled=True, confusion_multiplier=1.5,
        confusion_tokens=["কা", "তা"], hard_enabled=True,
        hard_fraction=0.25, hard_pool_fraction=0.25, seed=42,
    )
    assert sampler.split == "train"
    assert sampler.weights.tolist() == [1.5, 1.0, 1.5, 1.0]
    sampler.set_hard_examples({0: 0.1, 1: 0.9, 2: 0.2, 3: 0.3})
    assert sampler.hard_indices == [1]
    drawn = list(iter(sampler))
    assert len(drawn) == 4 and drawn.count(1) >= 1


def test_checkpoint_averaging_and_init_resume_cli(tmp_path: Path):
    paths = []
    for index, value in enumerate((1.0, 3.0, 5.0)):
        path = tmp_path / f"model_{index}.pt"
        save_checkpoint(path, {"model_state_dict": {"weight": torch.tensor([value])},
                               "vocabulary": {"tokens": ["<BLANK>", "ক"]}})
        paths.append(path)
    output = tmp_path / "averaged.pt"
    averaged = average_model_checkpoints(paths, output)
    assert averaged["model_state_dict"]["weight"].item() == pytest.approx(3.0)
    assert "optimizer_state_dict" not in averaged
    parser = build_argument_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "x", "--resume", "a", "--init-checkpoint", "b"])


def test_v8_config_and_run_directory_overwrite_protection(tmp_path: Path):
    config = load_config("configs/v8_grapheme_error_reduction.yaml")
    assert config["image"]["height"] == 80
    assert config["model"]["type"] == "resnet_transformer_ctc"
    assert config["training"]["encoder_learning_rate"] == pytest.approx(5e-6)
    occupied = tmp_path / "run"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        select_run_directory(config, False, None, occupied)


def test_training_loader_never_opens_test_csv(monkeypatch):
    opened: list[str] = []

    class FakeDataset:
        def __init__(self, csv_path, *args, **kwargs):
            opened.append(Path(csv_path).name)
            self.frame = pd.DataFrame({"text": ["কা", "ঘর"]})

        def __len__(self):
            return len(self.frame)

    class FakeModel:
        horizontal_stride = 8

        @staticmethod
        def output_lengths(widths):
            return widths // 8

    monkeypatch.setattr(experiment_module, "BanglaHTRDataset", FakeDataset)
    config = load_config("configs/v8_grapheme_error_reduction.yaml")
    config["data"].update(train_csv="train.csv", val_csv="val.csv", test_csv="DO_NOT_READ_test.csv")
    config["training"].update(num_workers=0, persistent_workers=False)
    vocabulary = GraphemeVocabulary.build(["কা", "ঘর"], strategy="codepoint")
    experiment_module.build_loaders(config, vocabulary, FakeModel())
    assert opened == ["train.csv", "val.csv"]
    assert "DO_NOT_READ_test.csv" not in opened
