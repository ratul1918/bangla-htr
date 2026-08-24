import copy

import pytest

from src.configuration import load_config, validate_config


@pytest.fixture
def valid_config():
    return load_config("configs/transformer_ctc.yaml")


@pytest.mark.parametrize("key", ["epochs", "batch_size", "gradient_accumulation_steps"])
def test_training_counts_must_be_positive(valid_config, key):
    config = copy.deepcopy(valid_config)
    config["training"][key] = 0
    with pytest.raises(ValueError, match=f"training.{key}"):
        validate_config(config)


def test_learning_rate_must_be_positive(valid_config):
    config = copy.deepcopy(valid_config)
    config["training"]["learning_rate"] = 0
    with pytest.raises(ValueError, match="training.learning_rate"):
        validate_config(config)


def test_decoder_type_is_validated(valid_config):
    config = copy.deepcopy(valid_config)
    config["decoder"]["type"] = "unknown"
    with pytest.raises(ValueError, match="decoder.type"):
        validate_config(config)


def test_verified_colab_config_uses_safe_defaults():
    config = load_config("configs/colab_verified.yaml")

    assert config["data"]["tokenization"] == "codepoint"
    assert config["model"]["pretrained"] is True
    assert config["model"]["transformer_layers"] == 2
    assert config["training"]["encoder_learning_rate"] < config["training"][
        "learning_rate"
    ]
