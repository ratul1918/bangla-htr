import unittest

from PIL import Image, ImageDraw

from src.inference import segment_paragraph_lines
from src.vocabulary import REQUIRED_BANGLA_CHARACTERS


class TestParagraphSegmentation(unittest.TestCase):
    def test_detects_two_separate_handwritten_lines(self):
        image = Image.new("L", (160, 100), color=255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 15, 130, 28), fill=0)
        draw.rectangle((30, 60, 140, 75), fill=0)
        self.assertEqual(len(segment_paragraph_lines(image, min_height=5, merge_gap=8)), 2)

    def test_standard_bangla_inventory_includes_rare_letters(self):
        self.assertTrue({"ড়", "ঢ়", "য়"}.issubset(REQUIRED_BANGLA_CHARACTERS))


if __name__ == "__main__":
    unittest.main()
