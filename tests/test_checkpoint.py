import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from src.train import load_checkpoint, save_checkpoint


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    def forward(self, x):
        return self.fc(x)


class DummyVocabularyModel(DummyModel):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size

class TestCheckpointing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_checkpoint_dict_signature(self):
        model = DummyModel()
        ckpt_path = self.dir_path / "model_dict.pt"
        state = {
            "epoch": 5,
            "model_state_dict": model.state_dict(),
            "val_loss": 0.25,
            "val_cer": 0.05
        }
        save_checkpoint(state, is_best=True, filepath=ckpt_path)
        self.assertTrue(ckpt_path.exists())

        loaded_model = DummyModel()
        loaded_ckpt = load_checkpoint(ckpt_path, loaded_model)
        self.assertEqual(loaded_ckpt["epoch"], 5)
        self.assertAlmostEqual(loaded_ckpt["val_loss"], 0.25)

    def test_save_checkpoint_positional_signature(self):
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        ckpt_path = self.dir_path / "model_pos.pt"
        save_checkpoint(model, optimizer, 10, 0.15, 0.02, ckpt_path)
        self.assertTrue(ckpt_path.exists())

        loaded_model = DummyModel()
        loaded_ckpt = load_checkpoint(ckpt_path, loaded_model)
        self.assertEqual(loaded_ckpt["epoch"], 10)

    def test_load_rejects_vocabulary_mismatch(self):
        model = DummyVocabularyModel(vocab_size=2)
        ckpt_path = self.dir_path / "model_vocab.pt"
        state = {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "vocab_size": 2,
        }
        save_checkpoint(state, filepath=ckpt_path)

        incompatible = DummyVocabularyModel(vocab_size=3)
        with self.assertRaisesRegex(ValueError, "Checkpoint vocabulary has 2 classes"):
            load_checkpoint(ckpt_path, incompatible)

if __name__ == "__main__":
    unittest.main()
