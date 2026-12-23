import unittest

import cv2
import numpy as np

from processing.reference import ReferencePlate


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.size = (192, 128)
        noise = np.random.default_rng(42).integers(10, 205, (128, 192, 3), dtype=np.uint8)
        self.ref = cv2.GaussianBlur(noise, (3, 3), 0)
        self.plate = ReferencePlate(self.ref, self.size)
        self.mask = np.zeros((128, 192), bool)
        self.mask[46:78, 72:116] = True

    def test_movement_and_shadow(self):
        shift = np.float32([[1, 0, 2], [0, 1, -1]])
        clean = cv2.warpAffine(self.ref, shift, self.size, borderMode=cv2.BORDER_REFLECT)
        damaged = clean.copy()
        damaged[self.mask] //= 2
        output = self.plate.fill(damaged, self.mask)
        np.testing.assert_array_equal(output[~self.mask], clean[~self.mask])
        self.assertLess(np.abs(output[49:75, 75:113].astype(float) - clean[49:75, 75:113]).mean(), 2)

    def test_mismatched_reference(self):
        with self.assertRaises(ValueError):
            self.plate.fill(np.zeros_like(self.ref), self.mask)

    def test_empty_mask(self):
        output = self.plate.fill(self.ref, np.zeros_like(self.mask))
        np.testing.assert_array_equal(output, self.ref)
