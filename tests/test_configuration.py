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


def test_robust_finetune_configs_are_valid_and_reset_learning_rates():
    config = load_config("configs/robust_finetune_v2.yaml")
    height96 = load_config("configs/robust_finetune_v2_height96.yaml")
    assert config["preprocessing"]["enabled"] is True
    assert config["training"]["freeze_encoder_epochs"] == 1
    assert config["training"]["learning_rate"] == 0.0001
    assert config["training"]["encoder_learning_rate"] == 0.00002
    assert height96["image"]["height"] == 96


def test_v3_pilot_preserves_clean_validation_and_limits_cost():
    config = load_config("configs/robust_finetune_v3_pilot.yaml")

    assert config["preprocessing"]["enabled"] is False
    assert config["training"]["epochs"] == 3
    assert config["training"]["num_workers"] == 2
    assert config["training"]["pin_memory"] is True
    assert config["training"]["learning_rate"] == 0.00003
    assert config["training"]["encoder_learning_rate"] == 0.000005
    assert config["initialization_guard"]["max_val_cer"] == 0.17


def test_initialization_guard_requires_nonnegative_thresholds(valid_config):
    config = copy.deepcopy(valid_config)
    config["initialization_guard"] = {
        "enabled": True,
        "max_val_cer": -0.1,
        "max_val_wer": 0.4,
    }
    with pytest.raises(ValueError, match="max_val_cer"):
        validate_config(config)


def test_negative_encoder_freeze_is_rejected(valid_config):
    config = copy.deepcopy(valid_config)
    config["training"]["freeze_encoder_epochs"] = -1
    with pytest.raises(ValueError, match="freeze_encoder_epochs"):
        validate_config(config)
