import subprocess
import sys

import torch


def test_evaluate_cli_rejects_legacy_checkpoint_with_clear_message(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": {}}, checkpoint)
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--checkpoint",
            str(checkpoint),
            "--smoke-test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Legacy or incomplete checkpoint" in result.stderr
