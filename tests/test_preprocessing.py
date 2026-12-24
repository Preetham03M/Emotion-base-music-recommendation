import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emotion_music.preprocessing import (
    crop_roi,
    largest_face,
    preprocess_face,
    preprocess_roi,
    resize_gray,
)


class TestLargestFace(unittest.TestCase):
    def test_picks_largest_by_width_times_height(self):
        faces = [(0, 0, 30, 30), (10, 10, 100, 50), (5, 5, 40, 40)]
        self.assertEqual(largest_face(faces), (10, 10, 100, 50))

    def test_original_bug_case(self):
        # Original key (x2-x0)*(y2-y1) would wrongly prefer the first box
        # ((200-190)*(200-190)=100 vs (60-0)*(60-0)=3600 actually picks 2nd);
        # use a case where corner maths and area maths disagree:
        # box A at (100,100) size 50x50 -> corner key (50-100)*(50-100)=2500
        # box B at (0,0) size 40x40     -> corner key 1600, area 1600
        # Correct answer by area is A (2500 > 1600) -- same here, so also
        # check a far-away small face is not inflated:
        faces = [(500, 500, 30, 30), (0, 0, 40, 40)]
        self.assertEqual(largest_face(faces), (0, 0, 40, 40))

    def test_no_faces(self):
        self.assertIsNone(largest_face([]))


class TestPreprocess(unittest.TestCase):
    def test_output_shape_and_range(self):
        roi = np.full((100, 80), 255, dtype=np.uint8)
        batch = preprocess_roi(roi)
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)
        self.assertAlmostEqual(float(batch.max()), 1.0)
        self.assertAlmostEqual(float(batch.min()), 1.0)

    def test_black_image_is_zero(self):
        batch = preprocess_roi(np.zeros((48, 48), dtype=np.uint8))
        self.assertAlmostEqual(float(batch.max()), 0.0)

    def test_mid_grey_normalisation(self):
        batch = preprocess_roi(np.full((48, 48), 127, dtype=np.uint8))
        self.assertAlmostEqual(float(batch[0, 0, 0, 0]), 127 / 255.0, places=5)

    def test_resize_keeps_constant_image(self):
        resized = resize_gray(np.full((10, 200), 200, dtype=np.uint8), 48)
        self.assertEqual(resized.shape, (48, 48))
        self.assertTrue(np.allclose(resized, 200))

    def test_crop_and_preprocess_face(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        image[10:60, 20:70] = 255
        roi = crop_roi(image, (20, 10, 50, 50))
        self.assertEqual(roi.shape, (50, 50))
        batch = preprocess_face(image, (20, 10, 50, 50))
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertAlmostEqual(float(batch.mean()), 1.0)

    def test_crop_clips_to_image_bounds(self):
        image = np.zeros((50, 50), dtype=np.uint8)
        roi = crop_roi(image, (40, 40, 30, 30))
        self.assertEqual(roi.shape, (10, 10))

    def test_empty_roi_raises(self):
        with self.assertRaises(ValueError):
            preprocess_roi(np.zeros((0, 0), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
