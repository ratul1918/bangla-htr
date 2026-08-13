from pathlib import Path

from src.data.vocabulary import GraphemeVocabulary, graphemes, normalize_text


def test_bangla_conjuncts_and_marks_are_clusters():
    text = "বাংলাদেশ ক্ষুদ্র জ্ঞান"
    tokens = graphemes(text)
    assert "ক্ষু" in tokens
    assert "জ্ঞা" in tokens
    assert "ং" not in tokens  # anusvara is attached to the preceding grapheme


def test_nfc_roundtrip_and_persistence(tmp_path: Path):
    labels = ["বাংলা", "কৃষ্ণ", "দৃষ্টি", "শ্রদ্ধা"]
    vocabulary = GraphemeVocabulary.build(labels)
    path = tmp_path / "vocabulary.json"
    vocabulary.save(path)
    restored = GraphemeVocabulary.load(path)
    for label in labels:
        assert restored.decode(restored.encode(label)) == normalize_text(label)
    assert restored.tokens == vocabulary.tokens


def test_ctc_blank_separates_repeated_graphemes():
    vocabulary = GraphemeVocabulary.build(["কক"])
    token = vocabulary.encode("ক")[0]
    assert vocabulary.decode_ctc([token, token]) == "ক"
    assert vocabulary.decode_ctc([token, 0, token]) == "কক"
