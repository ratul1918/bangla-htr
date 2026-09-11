from pathlib import Path

import torch
from torch import nn

from src.data.vocabulary import GraphemeVocabulary, graphemes, normalize_text
from src.models.sequence_heads import TransformerHead
from src.v9.loss import V9MultiTaskCTCLoss
from src.v9.model import GraphemeAwareCTC, load_v8_weights_only


class TinyVisual(nn.Module):
    horizontal_stride = 1
    output_channels = 8

    def forward(self, images):
        return images.repeat(1, 8, 1, 1)

    @staticmethod
    def output_lengths(widths):
        return widths


class TinyV8(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = TinyVisual()
        self.sequence_head = TransformerHead(8, 8, 1, 2, 16, 0.0, 7)
        self.horizontal_stride = 1


def test_bengali_grapheme_segmentation_is_nfc_and_cluster_aware():
    for text in ("কি", "ক্র", "ক্ষ", "জ্ঞ", "কং", "ক্\u200dষ"):
        assert "".join(graphemes(text)) == normalize_text(text)
    assert graphemes("ক্ষ") == ["ক্ষ"]


def test_v9_preserves_v8_keys_and_adds_only_grapheme_head(tmp_path: Path):
    v8 = TinyV8()
    checkpoint = tmp_path / "v8.pt"
    torch.save({"epoch": 3, "model_state_dict": v8.state_dict()}, checkpoint)
    v9 = GraphemeAwareCTC(TinyV8(), 5)
    metadata = load_v8_weights_only(v9, checkpoint)
    assert metadata["unexpected_keys"] == []
    assert set(metadata["missing_keys"]) == {"grapheme_head.weight", "grapheme_head.bias"}
    char, graph, lengths = v9(torch.randn(2, 1, 1, 12), torch.tensor([12, 10]))
    assert char.shape == (2, 12, 7)
    assert graph.shape == (2, 12, 5)
    assert lengths.tolist() == [12, 10]


def test_multitask_ctc_is_finite_and_additive():
    char_logits = torch.randn(2, 8, 6, requires_grad=True)
    graph_logits = torch.randn(2, 8, 5, requires_grad=True)
    batch = {
        "targets": torch.tensor([1, 2, 3, 2, 1]),
        "target_lengths": torch.tensor([3, 2]),
        "grapheme_targets": torch.tensor([1, 2, 1, 3]),
        "grapheme_target_lengths": torch.tensor([2, 2]),
    }
    loss = V9MultiTaskCTCLoss(0, 0, 0.2, True, torch.ones(6), torch.ones(5))
    parts = loss(char_logits, graph_logits, torch.tensor([8, 8]), batch)
    assert torch.isfinite(parts["total"])
    assert torch.allclose(parts["total"], parts["char"] + parts["auxiliary"])
    parts["total"].backward()
    assert torch.isfinite(char_logits.grad).all()
    assert torch.isfinite(graph_logits.grad).all()
