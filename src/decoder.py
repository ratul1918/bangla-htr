"""
CTC Greedy Decoder Module for Bangla-HTR.
"""

import sys
from pathlib import Path
from typing import List, Optional

import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vocabulary import BanglaVocabulary

def greedy_ctc_decode(
    logits: torch.Tensor,
    vocab: BanglaVocabulary,
    input_lengths: Optional[torch.Tensor] = None,
) -> List[str]:
    """
    Performs CTC greedy decoding on model output logits of shape (B, T, C).
    """
    pred_tokens = torch.argmax(logits, dim=2)
    pred_texts = []

    for i in range(pred_tokens.size(0)):
        length = int(input_lengths[i]) if input_lengths is not None else pred_tokens.size(1)
        seq = pred_tokens[i, :length].tolist()
        decoded_text = vocab.decode_ctc(seq)
        pred_texts.append(decoded_text)

    return pred_texts
