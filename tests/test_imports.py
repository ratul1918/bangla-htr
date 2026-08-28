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
    "src.config",
    "src.device",
    "src.prepare_dataset",
    "src.preprocessing",
    "src.vocabulary",
    "src.dataset",
    "src.model",
    "src.losses",
    "src.decoder",
    "src.metrics",
    "src.train",
    "src.evaluate",
    "src.inference",
    "src.error_analysis",
    "src.image_processing",
    "src.recognition",
    "src.evaluation.diagnostics",
    "src.decoding.language_model",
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


def test_compatibility_config_can_be_imported_first():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from configs.config import IMAGE_HEIGHT; assert IMAGE_HEIGHT == 64",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

if __name__ == "__main__":
    run_import_tests()
