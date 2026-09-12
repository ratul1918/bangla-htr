import pytest
import torch
from PIL import Image

from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.data.vocabulary import GraphemeVocabulary
from src.decoding.beam_decoder import beam_search_decode
from src.decoding.greedy_decoder import greedy_decode


def test_validation_preprocessing_is_deterministic_and_unaugmented():
    config = ImageTransformConfig.from_dict(
        {"height": 48, "max_width": 256, "min_width": 96, "mean": 0.5, "std": 0.5},
        {"enabled": True, "probability": 1.0, "rotation_degrees": 3.0, "noise_probability": 1.0},
    )
    transform = HandwritingTransform(config, training=False)
    image = Image.new("L", (60, 30), 255)
    first, width = transform(image)
    second, second_width = transform(image)
    assert torch.equal(first, second)
    assert width == second_width == 96
    assert first.shape == (1, 48, 96)


def test_greedy_and_prefix_beam_ctc_decoders_are_exercised():
    vocabulary = GraphemeVocabulary.build(["ক"], strategy="codepoint")
    token = vocabulary.token_to_id["ক"]
    logits = torch.full((1, 4, len(vocabulary)), -20.0)
    logits[0, 0:2, token] = 20.0
    logits[0, 2, vocabulary.blank_id] = 20.0
    logits[0, 3, token] = 20.0
    lengths = torch.tensor([4])
    assert greedy_decode(logits, vocabulary, lengths) == ["কক"]
    assert beam_search_decode(logits, vocabulary, lengths, beam_width=5) == ["কক"]


def test_width_mask_is_training_only():
    config = ImageTransformConfig.from_dict(
        {"height": 32, "max_width": 128, "min_width": 64, "mean": 0.5, "std": 0.5},
        {
            "enabled": True,
            "probability": 0.0,
            "brightness_contrast_probability": 0.0,
            "noise_probability": 0.0,
            "width_mask_probability": 1.0,
            "width_mask_max_fraction": 0.10,
        },
    )
    image = Image.new("L", (64, 32), 0)
    train_tensor, _ = HandwritingTransform(config, training=True)(image)
    validation_tensor, _ = HandwritingTransform(config, training=False)(image)
    assert torch.any(train_tensor == 1.0)
    assert torch.all(validation_tensor == -1.0)


def test_augmentation_strength_presets_are_configurable_and_overridable():
    light = ImageTransformConfig.from_dict(
        {"height": 32, "max_width": 128, "min_width": 64},
        {"enabled": True, "strength": "light"},
    )
    strong_default = ImageTransformConfig.from_dict(
        {"height": 32, "max_width": 128, "min_width": 64},
        {"enabled": True, "strength": "strong"},
    )
    strong = ImageTransformConfig.from_dict(
        {"height": 32, "max_width": 128, "min_width": 64},
        {"enabled": True, "strength": "strong", "rotation_degrees": 1.0},
    )
    assert light.rotation_degrees < strong_default.rotation_degrees
    assert strong.rotation_degrees == 1.0
    with pytest.raises(ValueError, match="augmentation.strength"):
        ImageTransformConfig.from_dict({}, {"strength": "unsafe"})
