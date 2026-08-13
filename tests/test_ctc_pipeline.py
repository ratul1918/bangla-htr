import unittest

import torch

from src.dataset import ctc_dynamic_collate_fn, required_ctc_timesteps
from src.decoder import greedy_ctc_decode
from src.vocabulary import BanglaVocabulary


class TestCTCPipeline(unittest.TestCase):
    def test_adjacent_repeats_require_extra_ctc_frame(self):
        self.assertEqual(required_ctc_timesteps([3, 3, 4, 4, 4]), 8)

    def test_collate_expands_image_for_ctc_alignment(self):
        batch = [{
            "image": torch.ones(1, 64, 3200),
            "encoded_text": [1, 1, 2],
            "text": "aab",
            "metadata": {"processed_width": 64, "writer_id": "w", "line_id": "1"},
        }]
        collated = ctc_dynamic_collate_fn(batch)
        self.assertEqual(collated["images"].shape[-1], 128)
        self.assertEqual(collated["input_lengths"].tolist(), [4])

    def test_decoder_honors_input_lengths(self):
        vocab = BanglaVocabulary()
        vocab.char2idx.update({"a": 1, "b": 2, "<UNK>": 3})
        vocab.idx2char.update({1: "a", 2: "b", 3: "<UNK>"})
        logits = torch.full((1, 3, 4), -10.0)
        logits[0, 0, 1] = 10.0
        logits[0, 1, 0] = 10.0
        logits[0, 2, 2] = 10.0
        self.assertEqual(greedy_ctc_decode(logits, vocab, torch.tensor([2])), ["a"])


if __name__ == "__main__":
    unittest.main()
