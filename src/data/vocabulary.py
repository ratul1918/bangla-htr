"""Unicode-normalized, grapheme-cluster vocabulary for Bangla CTC models."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import regex

BLANK_TOKEN = "<BLANK>"
UNK_TOKEN = "<UNK>"


def normalize_text(text: str, form: str | None = "NFC") -> str:
    """Normalize text with an explicitly configured Unicode policy.

    ``None`` and ``"none"`` disable normalization.  V8 uses NFC by default,
    but storing the policy in the vocabulary keeps checkpoint evaluation and
    fresh label encoding consistent.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text string, received {type(text).__name__}")
    if form is None or str(form).lower() == "none":
        return text
    normalized_form = str(form).upper()
    if normalized_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
        raise ValueError(f"Unsupported Unicode normalization form: {form!r}")
    return unicodedata.normalize(normalized_form, text)


def graphemes(text: str, normalization: str | None = "NFC") -> list[str]:
    r"""Split extended Unicode grapheme clusters using Unicode ``\X`` semantics."""
    return regex.findall(r"\X", normalize_text(text, normalization))


class GraphemeVocabulary:
    """Deterministic vocabulary built only from training labels."""

    def __init__(
        self,
        tokens: Sequence[str] | None = None,
        add_unk: bool = True,
        strategy: str = "grapheme",
        normalization: str | None = "NFC",
    ) -> None:
        if strategy not in {"grapheme", "codepoint"}:
            raise ValueError("strategy must be 'grapheme' or 'codepoint'")
        self.strategy = strategy
        self.add_unk = add_unk
        self.normalization = normalization
        ordered = [BLANK_TOKEN]
        if add_unk:
            ordered.append(UNK_TOKEN)
        ordered.extend(token for token in (tokens or []) if token not in ordered)
        self.tokens = ordered
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.frequencies: Counter[str] = Counter()

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int | None:
        return self.token_to_id.get(UNK_TOKEN)

    def tokenize(self, text: str) -> list[str]:
        normalized = normalize_text(text, self.normalization)
        return (
            graphemes(normalized, normalization=None)
            if self.strategy == "grapheme"
            else list(normalized)
        )

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        add_unk: bool = True,
        strategy: str = "grapheme",
        normalization: str | None = "NFC",
    ) -> GraphemeVocabulary:
        vocabulary = cls(
            add_unk=add_unk, strategy=strategy, normalization=normalization
        )
        frequencies: Counter[str] = Counter()
        for text in texts:
            frequencies.update(vocabulary.tokenize(text))
        vocabulary.tokens.extend(sorted(frequencies))
        vocabulary.token_to_id = {
            token: index for index, token in enumerate(vocabulary.tokens)
        }
        vocabulary.frequencies = frequencies
        return vocabulary

    def encode(self, text: str, strict: bool = False) -> list[int]:
        encoded: list[int] = []
        for token in self.tokenize(text):
            if token in self.token_to_id:
                encoded.append(self.token_to_id[token])
            elif self.unk_id is not None and not strict:
                encoded.append(self.unk_id)
            else:
                raise KeyError(f"Unknown grapheme {token!r}")
        return encoded

    def decode(self, ids: Sequence[int], show_unknown: bool = True) -> str:
        output: list[str] = []
        for token_id in ids:
            if token_id == self.blank_id:
                continue
            token = self.tokens[int(token_id)] if 0 <= int(token_id) < len(self) else UNK_TOKEN
            if token == UNK_TOKEN:
                if show_unknown:
                    output.append("�")
            elif token != BLANK_TOKEN:
                output.append(token)
        return "".join(output)

    def decode_ctc(self, ids: Sequence[int]) -> str:
        collapsed: list[int] = []
        previous: int | None = None
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id != previous and token_id != self.blank_id:
                collapsed.append(token_id)
            previous = token_id
        return self.decode(collapsed)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "normalization": self.normalization,
            "strategy": self.strategy,
            "blank_token": BLANK_TOKEN,
            "blank_id": self.blank_id,
            "unk_token": UNK_TOKEN if self.add_unk else None,
            "tokens": self.tokens,
            "frequencies": dict(self.frequencies),
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> GraphemeVocabulary:
        with Path(path).open(encoding="utf-8") as handle:
            data = json.load(handle)
        vocabulary = cls(
            tokens=data["tokens"][2 if data.get("unk_token") else 1 :],
            add_unk=bool(data.get("unk_token")),
            strategy=data.get("strategy", "grapheme"),
            normalization=data.get("normalization", "NFC"),
        )
        vocabulary.frequencies = Counter(data.get("frequencies", {}))
        if vocabulary.tokens != data["tokens"]:
            raise ValueError("Vocabulary token ordering is inconsistent")
        return vocabulary

    def __len__(self) -> int:
        return len(self.tokens)
