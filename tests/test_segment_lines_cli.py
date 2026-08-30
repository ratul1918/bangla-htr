import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def test_segment_lines_cli_writes_ordered_crops_and_manifest(tmp_path: Path):
    page = Image.new("L", (360, 220), color=255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((35, 40, 310, 52), fill=0)
    draw.rectangle((45, 125, 320, 139), fill=0)
    source = tmp_path / "page.png"
    page.save(source)
    output = tmp_path / "lines"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/segment_lines.py",
            "--page",
            str(source),
            "--output-dir",
            str(output),
            "--no-deskew",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output / "line_001.png").is_file()
    assert (output / "line_002.png").is_file()
    assert (output / "line_detection_preview.png").is_file()
    assert (output / "lines.csv").is_file()
