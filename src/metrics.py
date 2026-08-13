"""
Pure Python Levenshtein Distance and Evaluation Metrics System for Bangla-HTR.
No external metric dependencies (pure Python standard library).

Functions:
- calculate_cer(gt, pred) -> float
- calculate_wer(gt, pred) -> float
- calculate_exact_match(gt, pred) -> Union[bool, float]
- get_edit_operations(gt_seq, pred_seq) -> Tuple[int, int, int, int]
"""

import unicodedata
from typing import List, Tuple, Union, Dict

__all__ = [
    "calculate_cer",
    "calculate_wer",
    "calculate_exact_match",
    "get_edit_operations",
    "calculate_batch_cer",
    "calculate_batch_wer",
    "compute_cer",
    "compute_wer",
    "levenshtein_distance",
    "normalize_text",
]

def normalize_text(text: str) -> str:
    """
    Normalizes text using Unicode Normalization Form C (NFC) and strips whitespace.
    Preserves all Bangla graphemes, vowels, diacritics, and symbols.
    """
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFC", text).strip()

def levenshtein_distance(seq1: Union[str, List[str]], seq2: Union[str, List[str]]) -> int:
    """
    Computes exact Levenshtein edit distance (insertions, deletions, substitutions)
    between two sequences (strings of characters or lists of word tokens).
    """
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = list(range(m + 1))
    for i in range(1, n + 1):
        new_dp = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            new_dp[j] = min(
                dp[j] + 1,      # deletion
                new_dp[j - 1] + 1,  # insertion
                dp[j - 1] + cost   # substitution
            )
        dp = new_dp
    return dp[m]

def get_edit_operations(gt_seq: Union[str, List[str]], pred_seq: Union[str, List[str]]) -> Tuple[int, int, int, int]:
    """
    Backtracks dynamic programming table to count exact:
    (substitutions, deletions, insertions, total_errors)
    between ground-truth and prediction sequences.
    """
    n, m = len(gt_seq), len(pred_seq)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt_seq[i - 1] == pred_seq[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    i, j = n, m
    substitutions = 0
    deletions = 0
    insertions = 0

    while i > 0 or j > 0:
        if i > 0 and j > 0 and gt_seq[i - 1] == pred_seq[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            insertions += 1
            j -= 1
        else:
            substitutions += 1
            i -= 1
            j -= 1

    total_errors = substitutions + deletions + insertions
    return substitutions, deletions, insertions, total_errors

def calculate_cer(gt: Union[str, List[str]], pred: Union[str, List[str]]) -> float:
    """
    Calculates Character Error Rate (CER).
    Accepts either single strings or lists of strings.
    CER = (Substitutions + Deletions + Insertions) / Ground Truth Characters.
    Handles empty strings without division-by-zero errors.
    """
    if isinstance(gt, str) and isinstance(pred, str):
        gt_norm = normalize_text(gt)
        pred_norm = normalize_text(pred)
        if len(gt_norm) == 0:
            return 0.0 if len(pred_norm) == 0 else 1.0
        dist = levenshtein_distance(gt_norm, pred_norm)
        return float(dist) / float(len(gt_norm))

    gt_list = gt if isinstance(gt, list) else [gt]
    pred_list = pred if isinstance(pred, list) else [pred]

    total_dist = 0
    total_chars = 0

    for g_item, p_item in zip(gt_list, pred_list):
        g_norm = normalize_text(g_item)
        p_norm = normalize_text(p_item)
        if len(g_norm) == 0:
            if len(p_norm) > 0:
                total_dist += len(p_norm)
                total_chars += 1
        else:
            dist = levenshtein_distance(g_norm, p_norm)
            total_dist += dist
            total_chars += len(g_norm)

    return float(total_dist) / float(total_chars) if total_chars > 0 else 0.0

def calculate_wer(gt: Union[str, List[str]], pred: Union[str, List[str]]) -> float:
    """
    Calculates Word Error Rate (WER) using whitespace-based word tokenization.
    Accepts either single strings or lists of strings.
    WER = Word Edit Distance / Ground Truth Word Count.
    Handles empty strings without division-by-zero errors.
    """
    if isinstance(gt, str) and isinstance(pred, str):
        g_words = normalize_text(gt).split()
        p_words = normalize_text(pred).split()
        if len(g_words) == 0:
            return 0.0 if len(p_words) == 0 else 1.0
        dist = levenshtein_distance(g_words, p_words)
        return float(dist) / float(len(g_words))

    gt_list = gt if isinstance(gt, list) else [gt]
    pred_list = pred if isinstance(pred, list) else [pred]

    total_dist = 0
    total_words = 0

    for g_item, p_item in zip(gt_list, pred_list):
        g_words = normalize_text(g_item).split()
        p_words = normalize_text(p_item).split()
        if len(g_words) == 0:
            if len(p_words) > 0:
                total_dist += len(p_words)
                total_words += 1
        else:
            dist = levenshtein_distance(g_words, p_words)
            total_dist += dist
            total_words += len(g_words)

    return float(total_dist) / float(total_words) if total_words > 0 else 0.0

def calculate_exact_match(gt: Union[str, List[str]], pred: Union[str, List[str]]) -> Union[bool, float]:
    """
    Computes Exact Match status.
    If single strings: returns True if normalized texts match, else False.
    If lists of strings: returns Exact Match accuracy percentage (0.0 to 100.0).
    """
    if isinstance(gt, str) and isinstance(pred, str):
        return normalize_text(gt) == normalize_text(pred)

    gt_list = gt if isinstance(gt, list) else [gt]
    pred_list = pred if isinstance(pred, list) else [pred]

    if len(gt_list) == 0:
        return 100.0

    matches = sum(1 for g_item, p_item in zip(gt_list, pred_list) if normalize_text(g_item) == normalize_text(p_item))
    return (matches / float(len(gt_list))) * 100.0

# Aliases for backward compatibility across project modules
calculate_batch_cer = calculate_cer
calculate_batch_wer = calculate_wer
compute_cer = calculate_cer
compute_wer = calculate_wer
