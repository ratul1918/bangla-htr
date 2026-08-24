"""
Bangla Character Vocabulary and CTC Text Encoding / Decoding System.

Builds vocabulary strictly from the TRAINING ground-truth text to prevent data leakage.
Reserves index 0 for the CTC <BLANK> token.

Saves artifacts:
- data/metadata/vocabulary.json
- data/metadata/character_frequency.csv

Functions:
- encode_text(text: str) -> List[int]
- decode_tokens(tokens: List[int]) -> str
- decode_ctc(sequence: List[int]) -> str
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BLANK_TOKEN, CTC_BLANK_INDEX, METADATA_DIR, UNK_TOKEN

# Modern Bangla alphabet plus the combining marks required to represent common
# conjuncts and vowel forms.  Keeping these classes in the vocabulary prevents
# an otherwise valid Bangla character from becoming <UNK> at inference time.
REQUIRED_BANGLA_CHARACTERS = set(
    "অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়"
    "ৎংঃঁািীুূৃেৈোৌ্"
)

class BanglaVocabulary:
    def __init__(self, blank_token: str = BLANK_TOKEN, unk_token: str = UNK_TOKEN):
        self.blank_token = blank_token
        self.blank_index = CTC_BLANK_INDEX
        self.unk_token = unk_token

        self.char2idx: dict[str, int] = {}
        self.idx2char: dict[int, str] = {}
        self.freq_counter: Counter = Counter()

        # Reserve Index 0 for CTC <BLANK> token
        self.char2idx[self.blank_token] = self.blank_index
        self.idx2char[self.blank_index] = self.blank_token
        # A newly constructed vocabulary must be safe to encode unknown input
        # even before training metadata is available (for example in a clean
        # clone or a unit test).
        self.char2idx[self.unk_token] = 1
        self.idx2char[1] = self.unk_token

    @property
    def blank_idx(self) -> int:
        return self.blank_index

    @property
    def unk_idx(self) -> int:
        return self.char2idx.get(self.unk_token, 1)

    def build_from_train_metadata(self, train_csv_path: Path = METADATA_DIR / "train.csv") -> dict:
        """
        Builds vocabulary strictly from TRAINING ground-truth text labels.
        Does NOT inspect validation or test text labels to prevent data leakage.
        """
        if not train_csv_path.exists():
            raise FileNotFoundError(f"Training metadata CSV not found at {train_csv_path}")

        train_df = pd.read_csv(train_csv_path, encoding='utf-8')
        train_texts = train_df['text'].dropna().astype(str).tolist()

        # Count character frequencies in training corpus
        self.freq_counter = Counter()
        for text in train_texts:
            self.freq_counter.update(text)

        # Sort unique characters deterministically
        sorted_chars = sorted(self.freq_counter.keys())

        # Assign token IDs starting from 1
        for char in sorted_chars:
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char

        # Include the complete standard Bangla inventory even if a rare symbol
        # is absent from this particular writer split. Its coverage is reported
        # before training so users know when more labelled samples are needed.
        for char in sorted(REQUIRED_BANGLA_CHARACTERS):
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char

        # Add <UNK> token for handling non-Bangla or unseen characters safely
        if self.unk_token not in self.char2idx:
            unk_idx = len(self.char2idx)
            self.char2idx[self.unk_token] = unk_idx
            self.idx2char[unk_idx] = self.unk_token

        print(f"Vocabulary successfully built from training set ({len(train_texts)} samples).")
        print(f"Total unique characters in training set: {len(sorted_chars)}")
        print(f"Total vocabulary size (including <BLANK> and <UNK>): {len(self.char2idx)}")

        return self.save_artifacts()

    def encode_text(self, text: str) -> list[int]:
        """
        Encodes string text into sequence of integer token IDs.
        Maps unknown/OOV characters to <UNK> token index.
        """
        unk_idx = self.char2idx[self.unk_token]
        return [self.char2idx.get(char, unk_idx) for char in text]

    def decode_tokens(self, tokens: list[int]) -> str:
        """
        Decodes list of token IDs directly to string (without CTC deduplication).
        """
        chars = []
        for token in tokens:
            if token == self.blank_index:
                continue
            char = self.idx2char.get(token, self.unk_token)
            if char not in [self.blank_token, self.unk_token]:
                chars.append(char)
        return "".join(chars)

    def decode_ctc(self, sequence: list[int]) -> str:
        """
        CTC Greedy Decoding Algorithm:
        1. Collapse consecutive repeated tokens.
        2. Remove CTC blank tokens (index 0).
        3. Convert token IDs back to Bangla Unicode characters.
        
        Note: UNK tokens are rendered as '□' (replacement char) rather than
        being silently dropped, so CER/WER calculations remain accurate.
        """
        collapsed_tokens = []
        prev_token = None

        for token in sequence:
            if token == prev_token:
                continue
            prev_token = token
            if token != self.blank_index:
                collapsed_tokens.append(token)

        chars = []
        for token in collapsed_tokens:
            char = self.idx2char.get(token, "")
            if char == self.blank_token:
                continue  # Skip blank token string
            elif char == self.unk_token:
                chars.append("□")  # Render UNK visibly instead of dropping
            elif char:
                chars.append(char)

        return "".join(chars)

    def to_dict(self) -> dict:
        """Returns vocabulary state dictionary for serialization."""
        return {
            "blank_token": self.blank_token,
            "blank_index": self.blank_index,
            "unk_token": self.unk_token,
            "unk_index": self.char2idx.get(self.unk_token, 1),
            "vocab_size": len(self.char2idx),
            "char2idx": self.char2idx,
            "idx2char": {str(k): v for k, v in self.idx2char.items()}
        }

    def save_artifacts(self) -> dict:
        """Saves vocabulary.json and character_frequency.csv in METADATA_DIR."""
        METADATA_DIR.mkdir(parents=True, exist_ok=True)

        vocab_json_path = METADATA_DIR / "vocabulary.json"
        freq_csv_path = METADATA_DIR / "character_frequency.csv"

        vocab_data = {
            "blank_token": self.blank_token,
            "blank_index": self.blank_index,
            "unk_token": self.unk_token,
            "unk_index": self.char2idx[self.unk_token],
            "vocab_size": len(self.char2idx),
            "char2idx": self.char2idx,
            "idx2char": {str(k): v for k, v in self.idx2char.items()}
        }

        with open(vocab_json_path, "w", encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)

        # Build Character Frequency & Unicode Report DataFrame
        freq_records = []
        for char, count in self.freq_counter.most_common():
            freq_records.append({
                "character": char,
                "token_id": self.char2idx.get(char, -1),
                "codepoint": f"U+{ord(char):04X}",
                "unicode_name": unicodedata.name(char, "UNKNOWN_UNICODE_NAME"),
                "frequency": count
            })

        freq_df = pd.DataFrame(freq_records)
        freq_df.to_csv(freq_csv_path, index=False, encoding='utf-8')

        print(f"Saved vocabulary artifacts:\n  - {vocab_json_path}\n  - {freq_csv_path}")
        return vocab_data

    @classmethod
    def load(cls, filepath: Path = METADATA_DIR / "vocabulary.json"):
        vocab = cls()
        with open(filepath, encoding='utf-8') as f:
            data = json.load(f)
        vocab.blank_token = data["blank_token"]
        vocab.blank_index = data["blank_index"]
        vocab.unk_token = data["unk_token"]
        vocab.char2idx = data["char2idx"]
        vocab.idx2char = {int(k): v for k, v in data["idx2char"].items()}
        return vocab

    def __len__(self):
        return len(self.char2idx)

    def required_character_coverage(self) -> set[str]:
        """Return standard Bangla characters absent from the labelled corpus."""
        return REQUIRED_BANGLA_CHARACTERS - set(self.freq_counter)

def normalize_text_for_evaluation(text: str) -> str:
    """
    Optional text normalization utility ONLY for evaluation metrics (CER/WER).
    Normalizes Unicode representation (NFC), strips redundant zero-width spaces/joiners,
    without silently altering the original ground-truth CSV labels.
    """
    if not isinstance(text, str):
        return ""
    # Normalize to Unicode Normalization Form C (NFC)
    normalized = unicodedata.normalize("NFC", text)
    # Strip zero-width space (\u200b) and zero-width non-joiner (\u200c)
    normalized = re.sub(r'[\u200b\u200c\u200d]', '', normalized)
    return normalized.strip()

def print_vocabulary_unicode_report(
    vocab: BanglaVocabulary,
    train_csv: Path = METADATA_DIR / "train.csv",
    val_csv: Path = METADATA_DIR / "val.csv",
    test_csv: Path = METADATA_DIR / "test.csv"
):
    """
    Prints detailed Unicode report, character frequency stats, and OOV character verification.
    """
    print("\n" + "="*80)
    print("               BANGLA CHARACTER VOCABULARY UNICODE REPORT               ")
    print("="*80)
    print(f"  CTC Blank Token : '{vocab.blank_token}' (Index: {vocab.blank_index})")
    print(f"  <UNK> Token     : '{vocab.unk_token}' (Index: {vocab.char2idx[vocab.unk_token]})")
    print(f"  Total Vocab Size: {len(vocab)} tokens")

    # Top 10 Most Frequent Characters
    print("\n[1] TOP 10 MOST FREQUENT CHARACTERS (TRAIN):")
    print(f"  {'Char':6s} | {'Token ID':8s} | {'Code Point':10s} | {'Unicode Name':35s} | {'Frequency':10s}")
    print("  " + "-"*75)
    for char, count in vocab.freq_counter.most_common(10):
        tid = vocab.char2idx.get(char, -1)
        cp = f"U+{ord(char):04X}"
        uname = unicodedata.name(char, "UNKNOWN")[:35]
        print(f"  {repr(char):6s} | {tid:8d} | {cp:10s} | {uname:35s} | {count:10,d}")

    # Bottom 10 Rarest Characters
    print("\n[2] BOTTOM 10 RAREST CHARACTERS (TRAIN):")
    print(f"  {'Char':6s} | {'Token ID':8s} | {'Code Point':10s} | {'Unicode Name':35s} | {'Frequency':10s}")
    print("  " + "-"*75)
    for char, count in vocab.freq_counter.most_common()[-10:]:
        tid = vocab.char2idx.get(char, -1)
        cp = f"U+{ord(char):04X}"
        uname = unicodedata.name(char, "UNKNOWN")[:35]
        print(f"  {repr(char):6s} | {tid:8d} | {cp:10s} | {uname:35s} | {count:10,d}")

    # Verify Character Coverage across Train, Val, and Test
    print("\n[3] CHARACTER COVERAGE & OOV VERIFICATION:")
    train_chars = set(vocab.freq_counter.keys())

    for split_name, csv_path in [("Validation", val_csv), ("Test", test_csv)]:
        if csv_path.exists():
            split_df = pd.read_csv(csv_path, encoding='utf-8')
            split_chars = set()
            split_char_freq = Counter()
            for t in split_df['text'].dropna().astype(str):
                split_chars.update(t)
                split_char_freq.update(t)

            oov_chars = split_chars - train_chars
            print(f"\n  --- {split_name} Split Verification ---")
            print(f"  - Total unique characters in {split_name}: {len(split_chars)}")
            print(f"  - Characters covered by Train Vocab : {len(split_chars & train_chars)} ({len(split_chars & train_chars)/len(split_chars)*100:.1f}%)")
            print(f"  - Out-of-Vocabulary (OOV) Characters: {len(oov_chars)}")

            if oov_chars:
                print(f"  - Detailed OOV Character Report ({split_name}):")
                for c in sorted(oov_chars):
                    cp = f"U+{ord(c):04X}"
                    uname = unicodedata.name(c, "UNKNOWN")
                    freq = split_char_freq[c]
                    print(f"      '{c}' ({repr(c)}) | Code Point: {cp} | Name: {uname} | Freq in {split_name}: {freq}")
            else:
                print(f"  - SUCCESS: 100% character coverage in {split_name} split!")

    print("="*80)

if __name__ == "__main__":
    vocab = BanglaVocabulary()
    vocab.build_from_train_metadata()
    print_vocabulary_unicode_report(vocab)

    # Test CTC Greedy Decoding
    sample_text = "বাংলা হস্তলিপি"
    encoded = vocab.encode_text(sample_text)
    # Simulate CTC repeated predictions with blanks: [t1, t1, 0, t2, t2, t3, 0]
    ctc_sequence = [encoded[0], encoded[0], 0, encoded[1], encoded[1], 0, encoded[2]]
    decoded = vocab.decode_ctc(ctc_sequence)
    print("\nSample CTC Encoding & Decoding Test:")
    print(f"  Original Text: '{sample_text}'")
    print(f"  Encoded IDs  : {encoded}")
    print(f"  CTC Sequence : {ctc_sequence}")
    print(f"  CTC Decoded  : '{decoded}'")
    assert decoded == sample_text[:3], f"CTC decoding mismatch! Expected '{sample_text[:3]}', got '{decoded}'"
    print("SUCCESS: CTC Greedy Decoding verification passed!")
