"""
Bangla Handwritten Text Recognition Model Architecture.

Architecture:
  Handwritten Bangla Line Image [B, 1, 64, W]
          ↓
  ResNet18 CNN Feature Extractor [B, 512, H', W']
          ↓
  Adaptive Height Pooling [B, 512, W']
          ↓
  Linear Projection & Positional Encoding [B, W', d_model]
          ↓
  Transformer Encoder [B, W', d_model]
          ↓
  Linear Prediction Layer [B, T, vocabulary_size]
          ↓
  CTC Loss

Supports Apple Silicon MPS, NVIDIA CUDA, and CPU fallback.
"""

import math
import sys
from pathlib import Path
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
import torchvision.models as models

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    IN_CHANNELS, RESNET_OUT_CHANNELS, D_MODEL, NHEAD,
    NUM_ENCODER_LAYERS, DIM_FEEDFORWARD, DROPOUT, DEVICE
)

class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding for Sequence Embeddings (batch_first=True)."""
    def __init__(self, d_model: int, max_len: int = 2000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class ResNet18CNNBackbone(nn.Module):
    """
    ResNet18 CNN Feature Extractor modified for 1-channel Grayscale Handwritten Images.
    Outputs feature map tensor of shape (B, 512, H', W').
    """
    def __init__(self, in_channels: int = IN_CHANNELS):
        super().__init__()
        resnet = models.resnet18(weights=None)

        # 1. Modify Conv1 for 1-channel grayscale input instead of 3-channel RGB
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        # ResNet Residual Blocks
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 64, W)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # Output feature map: (B, 512, H', W')
        return x

class BanglaHTR(nn.Module):
    """
    Main Proposed Bangla HTR Model Architecture.
    Combines ResNet18 CNN Backbone + Adaptive Height Reduction + Transformer Encoder + Linear CTC Classifier.
    """
    def __init__(
        self,
        vocab_size: int,
        in_channels: int = IN_CHANNELS,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        num_encoder_layers: int = 2,
        dim_feedforward: int = DIM_FEEDFORWARD,
        dropout: float = DROPOUT
    ):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be a positive integer, got {vocab_size}")

        self.vocab_size = vocab_size
        self.d_model = d_model

        # 1. ResNet18 CNN Feature Extractor
        self.cnn_backbone = ResNet18CNNBackbone(in_channels=in_channels)

        # 2. Height Reduction / Pooling
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))

        # 3. Linear Projection & Positional Encoding
        self.proj = nn.Linear(RESNET_OUT_CHANNELS, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, dropout=dropout)

        # 4. Transformer Encoder (batch_first=True)
        # Older MPS backends can lack Transformer dropout kernels. CUDA keeps
        # the configured regularisation; MPS uses the compatible zero-dropout
        # encoder path while positional dropout remains active.
        encoder_dropout = 0.0 if DEVICE.type == "mps" else dropout
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=encoder_dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)


        # 5. Linear Classification Layer for CTC (d_model -> vocab_size)
        self.fc_classifier = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        input_lengths: Optional[torch.Tensor] = None,
        debug: bool = False,
    ) -> torch.Tensor:
        """
        Forward Pass for BanglaHTR.
        Input:  x of shape (B, 1, 64, W)
        Output: logits of shape (B, T, vocab_size) where T = W'
        """
        # Shape Assertion 1: Input tensor shape (B, 1, 64, W)
        assert x.dim() == 4, f"Input tensor must be 4D (B, C, H, W), got shape {x.shape}"
        assert x.size(1) == 1, f"Expected 1 channel (grayscale), got {x.size(1)} channels"
        if debug:
            print(f"\n[DEBUG SHAPE 1] Input Image Tensor    : {x.shape} (B, C=1, H=64, W)")

        # 1. CNN Feature Extractor
        feat_map = self.cnn_backbone(x) # (B, 512, H', W')
        assert feat_map.size(1) == RESNET_OUT_CHANNELS, f"Expected {RESNET_OUT_CHANNELS} channels, got {feat_map.size(1)}"
        if debug:
            print(f"[DEBUG SHAPE 2] CNN Feature Map       : {feat_map.shape} (B, C=512, H', W')")

        # 2. Height Reduction / Pooling -> (B, 512, 1, W') -> (B, 512, W') -> (B, W', 512)
        pooled = self.height_pool(feat_map).squeeze(2) # (B, 512, W')
        seq = pooled.permute(0, 2, 1)                  # (B, W', 512)
        if debug:
            print(f"[DEBUG SHAPE 3] Sequence Feature Map  : {seq.shape} (B, T=W', C=512)")

        # 3. Linear Projection & Positional Encoding -> (B, W', d_model)
        proj_seq = self.proj(seq)                      # (B, W', d_model)
        proj_seq = self.pos_encoder(proj_seq)
        if debug:
            print(f"[DEBUG SHAPE 4] Transformer Input     : {proj_seq.shape} (B, T=W', d_model={self.d_model})")

        # 4. Transformer Encoder -> (B, W', d_model)
        src_key_padding_mask = None
        if input_lengths is not None:
            input_lengths = input_lengths.to(proj_seq.device).clamp(max=proj_seq.size(1))
            positions = torch.arange(proj_seq.size(1), device=proj_seq.device).unsqueeze(0)
            src_key_padding_mask = positions >= input_lengths.unsqueeze(1)
        enc_out = self.transformer_encoder(
            proj_seq, src_key_padding_mask=src_key_padding_mask
        )   # (B, W', d_model)
        if debug:
            print(f"[DEBUG SHAPE 5] Transformer Output    : {enc_out.shape} (B, T=W', d_model={self.d_model})")

        # 5. Linear Classifier -> (B, T, vocab_size)
        logits = self.fc_classifier(enc_out)           # (B, T, vocab_size)
        if debug:
            print(f"[DEBUG SHAPE 6] Classifier Logits    : {logits.shape} (B, T=W', vocab_size={self.vocab_size})")

        # Final Shape Assertion
        assert logits.size(0) == x.size(0), f"Batch dimension mismatch: {logits.size(0)} vs {x.size(0)}"
        assert logits.size(2) == self.vocab_size, f"Vocab dimension mismatch: {logits.size(2)} vs {self.vocab_size}"

        return logits

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (trainable_parameters, total_parameters) count for a PyTorch model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

def print_model_summary(model: BanglaHTR, input_shape: Tuple[int, int, int, int] = (1, 1, 64, 1024)):
    """Prints a detailed model summary, parameter breakdown, and hardware device info."""
    trainable_params, total_params = count_parameters(model)
    device = next(model.parameters()).device if list(model.parameters()) else "cpu"

    print("\n" + "="*80)
    print("               BANGLA-HTR MODEL ARCHITECTURE SUMMARY               ")
    print("="*80)
    print(f"  Architecture       : ResNet18 CNN + Transformer Encoder + Linear CTC")
    print(f"  Hardware Device    : {device} (Supported: Apple Silicon MPS, CUDA, CPU)")
    print(f"  Input Shape (B,C,H,W): {input_shape}")
    print(f"  Embedding d_model  : {model.d_model}")
    print(f"  Vocabulary Size    : {model.vocab_size} classes (including CTC <BLANK>)")
    print(f"  Trainable Params   : {trainable_params:,} ({trainable_params/1e6:.2f} M)")
    print(f"  Total Parameters   : {total_params:,} ({total_params/1e6:.2f} M)")
    print("="*80)

def build_model(vocab_size: int, device=DEVICE) -> BanglaHTR:
    """Instantiates BanglaHTR model and moves it to target hardware device (MPS, CUDA, CPU)."""
    model = BanglaHTR(vocab_size=vocab_size)
    if hasattr(model, "to") and device:
        model = model.to(device)
    return model

if __name__ == "__main__":
    device = DEVICE
    m = build_model(vocab_size=169, device=device)
    print_model_summary(m)
    dummy_input = torch.randn(2, 1, 64, 1024).to(device)
    out = m(dummy_input, debug=True)
    print(f"\nForward Pass Successful! Output Logits Shape: {out.shape}")
