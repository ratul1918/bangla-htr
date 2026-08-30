"""
Import Test Suite for Bangla-HTR.
Verifies that every module under src. can be imported cleanly without errors.
"""

import subprocess
import sys
import traceback
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULES_TO_TEST = [
    "src.configuration",
    "src.data.collate",
    "src.data.dataset",
    "src.data.ground_truth",
    "src.data.split_validator",
    "src.data.transforms",
    "src.data.vocabulary",
    "src.decoding.beam_decoder",
    "src.decoding.greedy_decoder",
    "src.evaluation.evaluate",
    "src.image_processing",
    "src.losses.ctc_loss",
    "src.metrics.text_metrics",
    "src.models.factory",
    "src.recognition",
    "src.training.checkpoint",
    "src.training.trainer",
]

def run_import_tests():
    print("="*60)
    print("           BANGLA-HTR MODULE IMPORT TEST SUITE           ")
    print("="*60)

    passed_count = 0
    failed_count = 0

    for mod_name in MODULES_TO_TEST:
        try:
            __import__(mod_name)
            print(f"  [PASS] {mod_name}")
            passed_count += 1
        except Exception as e:
            print(f"  [FAIL] {mod_name} -> {e}")
            traceback.print_exc()
            failed_count += 1

    print("="*60)
    print(f"Summary: {passed_count}/{len(MODULES_TO_TEST)} modules passed import test.")
    print("="*60)

    assert failed_count == 0, f"{failed_count} module imports failed!"


def test_all_declared_modules_import():
    run_import_tests()


def test_training_cli_can_be_imported_first():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from scripts.train import select_run_directory; assert callable(select_run_directory)",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

if __name__ == "__main__":
    run_import_tests()
