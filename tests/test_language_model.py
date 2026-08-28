import torch

from src.data.vocabulary import GraphemeVocabulary
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.language_model import TokenNGramLanguageModel


def test_training_label_language_model_prefers_seen_transition():
    vocabulary = GraphemeVocabulary.build(["ab", "ac"], strategy="codepoint")
    language_model = TokenNGramLanguageModel.from_texts(
        ["ab"] * 20 + ["ac"], vocabulary, order=2
    )
    token_a = vocabulary.encode("a")[0]
    token_b = vocabulary.encode("b")[0]
    token_c = vocabulary.encode("c")[0]
    assert language_model.log_probability((token_a,), token_b) > language_model.log_probability(
        (token_a,), token_c
    )


def test_language_model_fusion_can_resolve_acoustic_ambiguity():
    vocabulary = GraphemeVocabulary.build(["ab", "ac"], strategy="codepoint")
    language_model = TokenNGramLanguageModel.from_texts(["ab"] * 50, vocabulary, order=2)
    token_a = vocabulary.encode("a")[0]
    token_b = vocabulary.encode("b")[0]
    token_c = vocabulary.encode("c")[0]
    logits = torch.full((1, 3, len(vocabulary)), -10.0)
    logits[0, 0, token_a] = 8.0
    logits[0, 1, vocabulary.blank_id] = 8.0
    logits[0, 2, token_b] = 4.8
    logits[0, 2, token_c] = 5.0
    lengths = torch.tensor([3])
    acoustic = beam_search_decode(logits, vocabulary, lengths, beam_width=5)[0]
    fused = beam_search_decode(
        logits,
        vocabulary,
        lengths,
        beam_width=5,
        language_model=language_model,
        lm_weight=1.0,
    )[0]
    assert acoustic == "ac"
    assert fused == "ab"
