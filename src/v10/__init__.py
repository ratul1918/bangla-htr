"""V10 writer-generalized extensions for the proposed ResNet-Transformer-CTC model."""

from src.v10.model import V10GraphemeAwareCTC, load_v9_weights_only

__all__ = ["V10GraphemeAwareCTC", "load_v9_weights_only"]
