# Verified Google Colab workflow

This workflow deliberately separates data repair, CPU verification, a tiny GPU
smoke test, and a three-epoch pilot. Do not start the full 60-epoch experiment
until the pilot metrics have been reviewed.

The corrected labels and codepoint vocabulary are incompatible with every old
checkpoint. Start a new run; do not pass `--resume` from the earlier experiment.

## 1. Mount Drive and select a GPU runtime

```python
from google.colab import drive
drive.mount("/content/drive")
```

Use **Runtime → Change runtime type → T4 GPU**. Mounting Drive does not consume
GPU quota.

## 2. Locate the dataset and extract the updated code

Upload `bangla-htr-colab-code-v3.zip` to `MyDrive/bangla-htr/`, then run:

```python
from pathlib import Path
import shutil
import zipfile

DRIVE_PROJECT = Path("/content/drive/MyDrive/bangla-htr")
CODE_ZIP = DRIVE_PROJECT / "bangla-htr-colab-code-v3.zip"
PROJECT_DIR = Path("/content/bangla-htr-project-v3")

line_candidates = [
    path for path in (DRIVE_PROJECT / "Dataset").rglob("Lines")
    if path.parent.name == "Segmentation_Images"
    and path.parent.parent.name == "BN-HTR_Dataset"
]
if len(line_candidates) != 1:
    raise RuntimeError(f"Expected one Lines directory, found: {line_candidates}")
DATA_ROOT = line_candidates[0].parents[2]

for required in (
    DATA_ROOT / "BN-HTR_Dataset/Segmentation_Images/Words",
    DATA_ROOT / "BN-HTR_Dataset/Recognition_Ground_Truth_Texts",
):
    if not required.is_dir():
        raise FileNotFoundError(required)
if not CODE_ZIP.is_file():
    raise FileNotFoundError(CODE_ZIP)

if PROJECT_DIR.exists():
    shutil.rmtree(PROJECT_DIR)
PROJECT_DIR.mkdir(parents=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    archive.extractall(PROJECT_DIR)

assert (PROJECT_DIR / "scripts/train.py").is_file()
print("Project:", PROJECT_DIR)
print("Dataset root:", DATA_ROOT)
```

## 3. Install dependencies

```python
import subprocess, sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(PROJECT_DIR / "requirements.txt")],
    check=True,
)
```

## 4. Rebuild corrected metadata (CPU/file work)

```python
CORRECTED_METADATA = DRIVE_PROJECT / "metadata_corrected_v1"

subprocess.run(
    [
        sys.executable,
        "-u",
        str(PROJECT_DIR / "scripts/rebuild_metadata.py"),
        "--data-root", str(DATA_ROOT),
        "--metadata-dir", str(CORRECTED_METADATA),
    ],
    check=True,
)
```

The report must say `PASS`, `word_id_placeholders: 0`, and show 150 checked
workbooks. This step rejects missing and contradictory annotations instead of
guessing labels.

## 5. Create runtime configs with absolute paths

```python
import sys
sys.path.insert(0, str(PROJECT_DIR))

from src.configuration import load_config, save_config

def make_colab_config(source_name, destination, output_dir):
    config = load_config(PROJECT_DIR / "configs" / source_name)
    config["data"].update(
        root=str(DATA_ROOT),
        train_csv=str(CORRECTED_METADATA / "train.csv"),
        val_csv=str(CORRECTED_METADATA / "val.csv"),
        test_csv=str(CORRECTED_METADATA / "test.csv"),
    )
    config["experiment"]["output_dir"] = str(output_dir)
    config["training"].update(
        device="cuda",
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    save_config(config, destination)

SMOKE_CONFIG = Path("/content/bangla_htr_smoke.yaml")
PILOT_CONFIG = Path("/content/bangla_htr_pilot.yaml")
FULL_CONFIG = Path("/content/bangla_htr_full.yaml")

make_colab_config("colab_verified.yaml", SMOKE_CONFIG, "/content/bangla_htr_smoke")
make_colab_config("colab_verified_pilot.yaml", PILOT_CONFIG, "/content/bangla_htr_pilot")
make_colab_config(
    "colab_verified.yaml",
    FULL_CONFIG,
    DRIVE_PROJECT / "experiments",
)
```

## 6. Verify data without spending a training epoch

```python
subprocess.run(
    [
        sys.executable,
        "-u",
        str(PROJECT_DIR / "scripts/verify_dataset.py"),
        "--config", str(SMOKE_CONFIG),
        "--skip-hashes",
        "--skip-image-validation",
    ],
    cwd=PROJECT_DIR,
    check=True,
)
```

The final field must be `usable_with_documented_exclusions: true`.

## 7. Run the two-batch smoke test

```python
subprocess.run(
    [
        sys.executable,
        "-u",
        str(PROJECT_DIR / "scripts/train.py"),
        "--config", str(SMOKE_CONFIG),
        "--smoke-test",
    ],
    cwd=PROJECT_DIR,
    check=True,
)
```

The last line must include `SMOKE TEST PASS`.

## 8. Run only the three-epoch pilot

```python
subprocess.run(
    [
        sys.executable,
        "-u",
        str(PROJECT_DIR / "scripts/train.py"),
        "--config", str(PILOT_CONFIG),
    ],
    cwd=PROJECT_DIR,
    check=True,
)
```

Send the three printed epoch summaries for review. Check that training loss is
falling, predictions are not permanently blank, and the prediction/reference
length ratio is moving toward 1.0. Only then launch `FULL_CONFIG`.
