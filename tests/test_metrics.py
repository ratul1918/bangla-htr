"""
Unit Test Suite for Pure Python Metrics System in Bangla-HTR.
Verifies calculate_cer, calculate_wer, calculate_exact_match, get_edit_operations,
and Bangla Unicode preservation without any external metric package.
"""

import sys
import unittest
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    calculate_cer,
    calculate_exact_match,
    calculate_wer,
    get_edit_operations,
    levenshtein_distance,
)


class TestMetrics(unittest.TestCase):

    def test_identical_ascii(self):
        gt = "hello world"
        pred = "hello world"
        self.assertEqual(calculate_cer(gt, pred), 0.0)
        self.assertEqual(calculate_wer(gt, pred), 0.0)
        self.assertTrue(calculate_exact_match(gt, pred))

    def test_mismatched_ascii(self):
        gt = "hello world"
        pred = "hello word"
        cer = calculate_cer(gt, pred)
        wer = calculate_wer(gt, pred)
        exact = calculate_exact_match(gt, pred)
        self.assertGreater(cer, 0.0)
        self.assertGreater(wer, 0.0)
        self.assertFalse(exact)
        self.assertEqual(levenshtein_distance(gt, pred), 1)

    def test_empty_strings(self):
        self.assertEqual(calculate_cer("", ""), 0.0)
        self.assertEqual(calculate_wer("", ""), 0.0)
        self.assertTrue(calculate_exact_match("", ""))

        self.assertEqual(calculate_cer("hello", ""), 1.0)
        self.assertEqual(calculate_wer("hello", ""), 1.0)
        self.assertFalse(calculate_exact_match("hello", ""))

        self.assertEqual(calculate_cer("", "hello"), 1.0)
        self.assertEqual(calculate_wer("", "hello"), 1.0)
        self.assertFalse(calculate_exact_match("", "hello"))

    def test_single_char_and_punctuation(self):
        gt = "a!"
        pred = "a!"
        self.assertEqual(calculate_cer(gt, pred), 0.0)
        self.assertTrue(calculate_exact_match(gt, pred))

        gt_m = "a!"
        pred_m = "b?"
        self.assertEqual(calculate_cer(gt_m, pred_m), 1.0)

    def test_identical_bangla(self):
        gt = "আমি বাংলা লিখি"
        pred = "আমি বাংলা লিখি"
        self.assertEqual(calculate_cer(gt, pred), 0.0)
        self.assertEqual(calculate_wer(gt, pred), 0.0)
        self.assertTrue(calculate_exact_match(gt, pred))

    def test_mismatched_bangla(self):
        gt = "আমি বাংলা লিখি"
        pred = "আমি বাংলা পোড়ি"
        cer = calculate_cer(gt, pred)
        wer = calculate_wer(gt, pred)
        exact = calculate_exact_match(gt, pred)
        self.assertGreater(cer, 0.0)
        self.assertGreater(wer, 0.0)
        self.assertFalse(exact)

    def test_bangla_unicode_diacritics_preservation(self):
        gt = "বাংলা হস্তলিপি বিজ্ঞান"
        pred = "বাংলা হস্তলিপি বিজ্ঞান"
        self.assertEqual(calculate_cer(gt, pred), 0.0)
        self.assertEqual(calculate_wer(gt, pred), 0.0)
        self.assertTrue(calculate_exact_match(gt, pred))

        gt_d = "কুকুর"
        pred_d = "কোকোর"
        self.assertGreater(calculate_cer(gt_d, pred_d), 0.0)

    def test_detailed_edit_operations(self):
        gt = "cat"
        pred = "cars"
        subs, dels, ins, total_errs = get_edit_operations(gt, pred)
        self.assertEqual(subs, 1)
        self.assertEqual(ins, 1)
        self.assertEqual(dels, 0)
        self.assertEqual(total_errs, 2)

    def test_batch_evaluation(self):
        gt_list = ["hello world", "আমি বাংলা লিখি", "cat"]
        pred_list = ["hello world", "আমি বাংলা লিখি", "car"]
        batch_cer = calculate_cer(gt_list, pred_list)
        batch_wer = calculate_wer(gt_list, pred_list)
        exact_acc = calculate_exact_match(gt_list, pred_list)
        self.assertGreater(batch_cer, 0.0)
        self.assertGreater(batch_wer, 0.0)
        self.assertAlmostEqual(exact_acc, (2.0 / 3.0) * 100.0)

    def test_batch_metrics_reject_mismatched_lengths(self):
        ground_truth = ["বাংলা", "লেখা"]
        predictions = ["বাংলা"]
        with self.assertRaises(ValueError):
            calculate_cer(ground_truth, predictions)
        with self.assertRaises(ValueError):
            calculate_wer(ground_truth, predictions)
        with self.assertRaises(ValueError):
            calculate_exact_match(ground_truth, predictions)

if __name__ == "__main__":
    unittest.main()
