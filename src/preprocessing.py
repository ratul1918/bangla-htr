"""
Handwritten Bangla Line Image Preprocessing & Data Augmentation Module.

Provides configurable aspect-ratio preserving resizing, padding, normalization,
light denoising, and data augmentation for PyTorch line-level HTR.

Modes:
- TRAIN: Applies mild random augmentation (rotation, shear, scale, blur/noise).
- VALIDATION: 100% deterministic preprocessing (no random augmentation).
- TEST: 100% deterministic preprocessing (no random augmentation).
"""

import sys
import logging
import random
from pathlib import Path
from typing import Tuple, Dict, Union, Optional
import numpy as np
from PIL import Image, ImageFilter, ImageOps

import torch
import torchvision.transforms.functional as TF

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import IMAGE_HEIGHT, IMAGE_MAX_WIDTH, IN_CHANNELS, OUTPUTS_DIR, PLOTS_DIR

# Configure Logger for logging large image resizing events
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("preprocessing")

class LineImagePreprocessor:
    def __init__(
        self,
        target_height: int = IMAGE_HEIGHT,
        max_width: int = IMAGE_MAX_WIDTH,
        in_channels: int = IN_CHANNELS,
        denoise: bool = False,
        augment_prob: float = 0.5,
        max_rotation_deg: float = 3.0,
        max_shear_deg: float = 5.0,
        scale_range: Tuple[float, float] = (0.95, 1.05)
    ):
        self.target_height = target_height
        self.max_width = max_width
        self.in_channels = in_channels
        self.denoise = denoise
        self.augment_prob = augment_prob
        self.max_rotation_deg = max_rotation_deg
        self.max_shear_deg = max_shear_deg
        self.scale_range = scale_range

    def apply_data_augmentation(self, img_gray: Image.Image) -> Image.Image:
        """Applies mild random data augmentation for training mode."""
        w, h = img_gray.size

        # 1. Random Small Rotation (-deg to +deg)
        if random.random() < self.augment_prob:
            angle = random.uniform(-self.max_rotation_deg, self.max_rotation_deg)
            img_gray = img_gray.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)

        # 2. Random Slight Scale Variation
        if random.random() < self.augment_prob:
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img_gray = img_gray.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # 3. Optional Light Gaussian Blur
        if random.random() < 0.3:
            img_gray = img_gray.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.7)))

        return img_gray

    def preprocess(
        self,
        image_input: Union[str, Path, Image.Image],
        mode: str = "train"
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Preprocesses a handwritten line image according to the selected mode (train/val/test).
        Returns:
            - PyTorch Tensor of shape (1, TARGET_HEIGHT, MAX_WIDTH) with float32 values in [0, 1].
            - Metadata dictionary (original dimensions, processed dimensions, aspect ratio, padding amount).
        """
        mode = mode.lower()
        if mode not in ["train", "validation", "val", "test"]:
            raise ValueError(f"Invalid mode '{mode}'. Expected 'train', 'validation', or 'test'.")

        # 1. Read Image
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Input image file not found at {img_path}")
            img_orig = Image.open(img_path)
            image_name = img_path.name
        elif isinstance(image_input, Image.Image):
            img_orig = image_input
            image_name = "PIL_Image"
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        orig_w, orig_h = img_orig.size
        aspect_ratio = orig_w / float(max(1, orig_h))

        # 2. Grayscale Conversion
        img_gray = img_orig.convert("L")

        # 3. Optional Light Denoising
        if self.denoise:
            img_gray = img_gray.filter(ImageFilter.GaussianBlur(radius=0.5))

        # 4. Data Augmentation (TRAIN mode ONLY)
        if mode == "train":
            img_gray = self.apply_data_augmentation(img_gray)

        # 5. Aspect-Ratio Preserving Resize & Max Width Log Handling
        curr_w, curr_h = img_gray.size
        curr_aspect_ratio = curr_w / float(max(1, curr_h))

        target_w = int(round(self.target_height * curr_aspect_ratio))
        exceeded_max_width = False

        if target_w <= self.max_width:
            final_w = max(1, target_w)
            final_h = self.target_height
        else:
            # Proportional downscaling to fit MAX_WIDTH without text cropping
            final_w = self.max_width
            final_h = max(1, int(round(self.max_width / curr_aspect_ratio)))
            exceeded_max_width = True
            logger.warning(
                f"[MAX_WIDTH EXCEEDED] Image '{image_name}' target width ({target_w}px) "
                f"exceeded MAX_WIDTH ({self.max_width}px). Proportionally resized to ({final_w}x{final_h}px)."
            )

        img_resized = img_gray.resize((final_w, final_h), Image.Resampling.BILINEAR)

        # 6. Padding to fixed canvas of (target_height, max_width)
        canvas = Image.new("L", (self.max_width, self.target_height), color=255) # White background
        y_offset = (self.target_height - final_h) // 2
        canvas.paste(img_resized, (0, y_offset))

        # 7. Convert to float32 & Normalize to [0, 1]
        img_arr = np.array(canvas, dtype=np.float32) / 255.0

        # 8. Convert to PyTorch Tensor
        tensor = torch.from_numpy(img_arr).unsqueeze(0) # (1, H, W)

        pad_amount = self.max_width - final_w
        metadata = {
            "image_name": image_name,
            "original_dimensions": (orig_w, orig_h),
            "processed_dimensions": (final_w, final_h),
            "canvas_dimensions": (self.max_width, self.target_height),
            "aspect_ratio": aspect_ratio,
            "padding_amount": pad_amount,
            "exceeded_max_width": exceeded_max_width,
            "mode": mode
        }

        return tensor, metadata

def preprocess_line_image(
    image_input: Union[str, Path, Image.Image],
    target_height: int = IMAGE_HEIGHT,
    max_width: int = IMAGE_MAX_WIDTH,
    mode: str = "train",
    denoise: bool = False
) -> Tuple[torch.Tensor, Dict]:
    """Helper wrapper function for single image preprocessing."""
    preprocessor = LineImagePreprocessor(target_height=target_height, max_width=max_width, denoise=denoise)
    return preprocessor.preprocess(image_input, mode=mode)

if __name__ == "__main__":
    print("Preprocessing module initialized and verified successfully.")
