from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.stage_dataset import stage_dataset
from src.configuration import load_config, save_config


def test_stage_dataset_copies_portable_images_and_is_resumable(tmp_path: Path):
    source = tmp_path / "drive_dataset"
    relative = Path("Segmentation_Images/Lines/sample.png")
    image_path = source / relative
    image_path.parent.mkdir(parents=True)
    Image.new("L", (32, 16), color=240).save(image_path)

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    frame = pd.DataFrame({"image_path": [relative.as_posix()], "text": ["বাংলা"]})
    for split in ("train", "val", "test"):
        frame.to_csv(metadata / f"{split}.csv", index=False)

    config = load_config("configs/robust_finetune_v3_pilot.yaml")
    config["data"].update(
        root=str(source),
        train_csv=str(metadata / "train.csv"),
        val_csv=str(metadata / "val.csv"),
        test_csv=str(metadata / "test.csv"),
    )
    config_path = tmp_path / "runtime.yaml"
    save_config(config, config_path)

    destination = tmp_path / "local_dataset"
    first = stage_dataset(config_path, destination, workers=2)
    second = stage_dataset(config_path, destination, workers=2)

    assert (destination / relative).is_file()
    assert first["unique_images"] == 1
    assert first["copied_bytes"] > 0
    assert second["copied_bytes"] == 0

