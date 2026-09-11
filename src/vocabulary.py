"""Compatibility character vocabulary for the legacy CTC utilities.

V10 uses :mod:`src.data.vocabulary` for training.  This module keeps the small
character-level API used by older evaluation scripts and saved notebooks.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class BanglaVocabulary:
    """Serializable character vocabulary with CTC blank index zero."""

    def __init__(self, blank_token: str = "<BLANK>", unk_token: str = "<UNK>"):
        self.blank_token = blank_token
        self.blank_index = 0
        self.unk_token = unk_token
        self.char2idx: dict[str, int] = {blank_token: 0, unk_token: 1}
        self.idx2char: dict[int, str] = {0: blank_token, 1: unk_token}
        self.freq_counter: Counter[str] = Counter()

    @property
    def blank_idx(self) -> int:
        return self.blank_index

    @property
    def unk_idx(self) -> int:
        return self.char2idx[self.unk_token]

    def encode_text(self, text: str) -> list[int]:
        unknown = self.unk_idx
        return [self.char2idx.get(character, unknown) for character in text]

    def decode_tokens(self, tokens: list[int]) -> str:
        characters: list[str] = []
        for token in tokens:
            character = self.idx2char.get(int(token), self.unk_token)
            if character == self.blank_token:
                continue
            characters.append("□" if character == self.unk_token else character)
        return "".join(characters)

    def decode_ctc(self, sequence: list[int]) -> str:
        characters: list[str] = []
        previous: int | None = None
        for raw_token in sequence:
            token = int(raw_token)
            if token == previous:
                continue
            previous = token
            if token == self.blank_index:
                continue
            character = self.idx2char.get(token, self.unk_token)
            characters.append("□" if character == self.unk_token else character)
        return "".join(characters)

    def to_dict(self) -> dict:
        return {
            "blank_token": self.blank_token,
            "blank_index": self.blank_index,
            "unk_token": self.unk_token,
            "unk_index": self.unk_idx,
            "vocab_size": len(self),
            "char2idx": self.char2idx,
            "idx2char": {str(index): character for index, character in self.idx2char.items()},
        }

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str | Path) -> "BanglaVocabulary":
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        vocabulary = cls(data.get("blank_token", "<BLANK>"), data.get("unk_token", "<UNK>"))
        vocabulary.blank_index = int(data.get("blank_index", 0))
        vocabulary.char2idx = {str(key): int(value) for key, value in data["char2idx"].items()}
        vocabulary.idx2char = {int(key): str(value) for key, value in data["idx2char"].items()}
        return vocabulary

    def __len__(self) -> int:
        return len(self.char2idx)
