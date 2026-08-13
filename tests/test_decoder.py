"""
Unit tests for CTC greedy decoder and vocabulary encoding/decoding.
"""

import sys
import unittest
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vocabulary import BanglaVocabulary


class TestCTCDecoder(unittest.TestCase):
    """Tests for CTC greedy decoding in BanglaVocabulary.decode_ctc()."""

    def setUp(self):
        """Create a minimal vocabulary for testing."""
        self.vocab = BanglaVocabulary()
        # Manually add test characters (index 0 = BLANK, already set)
        self.vocab.char2idx['a'] = 1
        self.vocab.idx2char[1] = 'a'
        self.vocab.char2idx['b'] = 2
        self.vocab.idx2char[2] = 'b'
        self.vocab.char2idx['c'] = 3
        self.vocab.idx2char[3] = 'c'
        # UNK at index 4
        self.vocab.char2idx[self.vocab.unk_token] = 4
        self.vocab.idx2char[4] = self.vocab.unk_token

    def test_all_blanks(self):
        """[0,0,0] -> empty string."""
        result = self.vocab.decode_ctc([0, 0, 0])
        self.assertEqual(result, "")

    def test_single_repeated_token(self):
        """[1,1,1] -> 'a' (single token after CTC collapse)."""
        result = self.vocab.decode_ctc([1, 1, 1])
        self.assertEqual(result, "a")

    def test_repeated_with_blank_separator(self):
        """[1,0,1] -> 'aa' (blank separates two instances of same token)."""
        result = self.vocab.decode_ctc([1, 0, 1])
        self.assertEqual(result, "aa")

    def test_basic_sequence(self):
        """[0,1,1,0,2,2,2,0,3] -> 'abc'."""
        result = self.vocab.decode_ctc([0, 1, 1, 0, 2, 2, 2, 0, 3])
        self.assertEqual(result, "abc")

    def test_no_blanks(self):
        """[1,2,3] -> 'abc' (no blanks needed if tokens differ)."""
        result = self.vocab.decode_ctc([1, 2, 3])
        self.assertEqual(result, "abc")

    def test_alternating_blanks(self):
        """[0,1,0,2,0,3,0] -> 'abc'."""
        result = self.vocab.decode_ctc([0, 1, 0, 2, 0, 3, 0])
        self.assertEqual(result, "abc")

    def test_empty_sequence(self):
        """[] -> empty string."""
        result = self.vocab.decode_ctc([])
        self.assertEqual(result, "")

    def test_single_token(self):
        """[1] -> 'a'."""
        result = self.vocab.decode_ctc([1])
        self.assertEqual(result, "a")

    def test_unk_rendered_visibly(self):
        """UNK tokens should render as '□' not be silently dropped."""
        result = self.vocab.decode_ctc([1, 4, 2])  # a, UNK, b
        self.assertEqual(result, "a□b")

    def test_triple_repeat_with_blanks(self):
        """[1,0,1,0,1] -> 'aaa' (three instances separated by blanks)."""
        result = self.vocab.decode_ctc([1, 0, 1, 0, 1])
        self.assertEqual(result, "aaa")

    def test_complex_sequence(self):
        """Complex CTC sequence with repeats and blanks."""
        # [1,1,0,2,2,0,1,1,0,3,3,3] -> 'abac'
        result = self.vocab.decode_ctc([1, 1, 0, 2, 2, 0, 1, 1, 0, 3, 3, 3])
        self.assertEqual(result, "abac")


class TestVocabularyRoundtrip(unittest.TestCase):
    """Tests for vocabulary encoding/decoding roundtrips."""

    def setUp(self):
        """Try to load real vocabulary, fall back to minimal test vocab."""
        vocab_path = PROJECT_ROOT / "data" / "metadata" / "vocabulary.json"
        if vocab_path.exists():
            self.vocab = BanglaVocabulary.load(vocab_path)
            self.has_real_vocab = True
        else:
            self.vocab = BanglaVocabulary()
            self.has_real_vocab = False

    def test_blank_index_is_zero(self):
        """CTC blank must be at index 0."""
        self.assertEqual(self.vocab.blank_index, 0)

    def test_unk_index_exists(self):
        """UNK token must have a valid index."""
        self.assertIn(self.vocab.unk_token, self.vocab.char2idx)

    def test_char2idx_idx2char_consistency(self):
        """char2idx and idx2char must be inverse mappings."""
        for char, idx in self.vocab.char2idx.items():
            self.assertEqual(self.vocab.idx2char[idx], char)
        for idx, char in self.vocab.idx2char.items():
            self.assertEqual(self.vocab.char2idx[char], idx)

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "metadata" / "vocabulary.json").exists(),
        "Real vocabulary not available"
    )
    def test_bangla_roundtrip(self):
        """Bangla text encode -> decode roundtrip must preserve text."""
        test_text = "বাংলাদেশ"
        encoded = self.vocab.encode_text(test_text)
        decoded = self.vocab.decode_tokens(encoded)
        self.assertEqual(decoded, test_text)

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "metadata" / "vocabulary.json").exists(),
        "Real vocabulary not available"
    )
    def test_space_handling(self):
        """Space character must be properly encoded and decoded."""
        test_text = "বাংলা ভাষা"
        encoded = self.vocab.encode_text(test_text)
        decoded = self.vocab.decode_tokens(encoded)
        self.assertEqual(decoded, test_text)


if __name__ == "__main__":
    unittest.main()
