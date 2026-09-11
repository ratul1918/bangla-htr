import torch

from src.data.vocabulary import GraphemeVocabulary
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.ngram_lm import CharacterNGramLM


def test_ngram_round_trip_and_backoff():
    model = CharacterNGramLM(order=3, smoothing=0.1).fit([[1, 2, 1], [1, 2, 2]])
    restored = CharacterNGramLM.from_dict(model.to_dict())
    assert restored.log_probability([1], 2) == model.log_probability([1], 2)
    assert restored.log_probability([99, 99], 1) == model.log_probability([], 1)


def test_train_only_language_model_can_resolve_acoustic_ambiguity():
    vocabulary = GraphemeVocabulary.build(["কখ"], strategy="codepoint", add_unk=False)
    ka = vocabulary.token_to_id["ক"]
    kha = vocabulary.token_to_id["খ"]
    language_model = CharacterNGramLM(order=2, smoothing=0.01).fit([[ka]] * 30 + [[kha]])
    logits = torch.full((1, 2, len(vocabulary)), -8.0)
    logits[0, 0, kha] = 3.0
    logits[0, 0, ka] = 2.9
    logits[0, 1, vocabulary.blank_id] = 4.0
    lengths = torch.tensor([2])
    assert beam_search_decode(logits, vocabulary, lengths, beam_width=3) == ["খ"]
    assert beam_search_decode(
        logits,
        vocabulary,
        lengths,
        beam_width=3,
        language_model=language_model,
        language_model_weight=0.5,
    ) == ["ক"]


def test_lm_decoder_rejects_invalid_search_parameters():
    vocabulary = GraphemeVocabulary.build(["ক"], strategy="codepoint")
    logits = torch.zeros(1, 1, len(vocabulary))
    lengths = torch.tensor([1])
    for kwargs in ({"language_model_weight": -0.1}, {"token_prune": 0}):
        try:
            beam_search_decode(logits, vocabulary, lengths, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {kwargs}")
