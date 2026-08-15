import torch
from PIL import Image

from src.data.collate import CTCCollator, required_ctc_timesteps
from src.data.transforms import HandwritingTransform, ImageTransformConfig
from src.data.vocabulary import GraphemeVocabulary
from src.decoding.greedy_decoder import greedy_decode
from src.losses.ctc_loss import CTCLossWithChecks
from src.models.factory import build_model


def tiny_config():
    return {
        "type": "cnn_transformer_ctc",
        "in_channels": 1,
        "d_model": 32,
        "transformer_layers": 1,
        "attention_heads": 4,
        "feedforward_dim": 64,
        "dropout": 0.0,
    }


def test_variable_width_forward_ctc_backward_and_decode():
    vocabulary = GraphemeVocabulary.build(["কথা", "বাংলা"])
    model = build_model(tiny_config(), len(vocabulary))
    collator = CTCCollator(model.output_lengths, model.horizontal_stride, 1.0)
    samples = []
    for width, text in [(80, "কথা"), (112, "বাংলা")]:
        target = vocabulary.encode(text)
        samples.append(
            {
                "image": torch.randn(1, 32, width),
                "width": width,
                "target": target,
                "target_length": len(target),
                "text": text,
                "image_path": f"{text}.png",
                "writer_id": "writer",
                "sample_id": text,
            }
        )
    batch = collator(samples)
    logits, input_lengths = model(batch["images"], batch["widths"])
    loss = CTCLossWithChecks(vocabulary.blank_id)(
        logits,
        batch["targets"],
        input_lengths,
        batch["target_lengths"],
        batch["required_timesteps"],
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert len(greedy_decode(logits, vocabulary, input_lengths)) == 2


def test_adjacent_repeat_ctc_requirement():
    assert required_ctc_timesteps([2, 2, 3, 3, 3]) == 8


def test_scale_augmentation_preserves_ctc_width_budget():
    config = ImageTransformConfig(
        height=64,
        max_width=2048,
        augmentation_enabled=True,
        probability=1.0,
        rotation_degrees=0.0,
        scale_min=0.95,
        scale_max=0.95,
        brightness=0.0,
        contrast=0.0,
        blur_probability=0.0,
        noise_probability=0.0,
    )
    transform = HandwritingTransform(config, training=True)
    image = Image.new("L", (267, 64), color=255)

    _, transformed_width = transform(image)

    assert transformed_width == 267
