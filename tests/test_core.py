import tempfile
import unittest
from pathlib import Path
import numpy as np
from evaluation.metrics import segmentation, reconstruction, temporal
from processing.masks import process, morph
from processing.restore import neighbor_fill
from processing.media import dump_image, image
from training.train import partitions


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.f = np.zeros((40, 64, 3), np.uint8)
        self.m = np.zeros((40, 64), bool)
        self.m[10:20, 18:28] = True

    def test_morphology(self):
        raw, _, _ = process(self.f, self.m, None, "raw")
        np.testing.assert_array_equal(raw, self.m)
        self.assertGreater(morph(self.m, 3).sum(), raw.sum())
        self.assertLess(morph(self.m, -1).sum(), raw.sum())

    def test_protection_caps_expansion(self):
        guard = morph(self.m, 6) & ~self.m
        out, _, stats = process(
            self.f,
            self.m,
            (self.f, self.m, self.m),
            "adaptive",
            max_radius=2,
            protect=guard,
        )
        self.assertFalse(out[guard].any())
        self.assertLessEqual(stats["radius"], 2)

    def test_empty_mask_discards_history(self):
        empty = np.zeros_like(self.m)
        out, _, _ = process(self.f, empty, (self.f, self.m, self.m))
        self.assertFalse(out.any())

    def test_scene_cut_resets_history(self):
        first, _, _ = process(self.f, self.m, None)
        after, _, _ = process(self.f, self.m, (255 - self.f, ~self.m, ~self.m))
        np.testing.assert_array_equal(first, after)

    def test_clean_donor_restores_texture(self):
        rng = np.random.default_rng(4)
        clean = np.uint8(rng.integers(0, 255, self.f.shape))
        corrupted = clean.copy()
        corrupted[self.m] = 0
        out = neighbor_fill([clean, corrupted], [np.zeros_like(self.m), self.m], 1, 1)
        self.assertLess(np.abs(out[self.m].astype(float) - clean[self.m]).mean(), 8)
        np.testing.assert_array_equal(out[~self.m], clean[~self.m])

    def test_pair_metrics(self):
        self.assertEqual(segmentation(self.m, self.m)["dice"], 1)
        self.assertEqual(segmentation(self.m, ~self.m)["iou"], 0)
        self.assertEqual(reconstruction(self.f, self.f, self.m)["ssim_roi"], 1)
        self.assertEqual(temporal(self.f, self.f, self.f, self.f, self.m), 0)
        with self.assertRaises(ValueError):
            reconstruction(self.f, self.f, np.zeros_like(self.m))

    def test_unicode_path(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "étagère.png"
            dump_image(path, self.f)
            np.testing.assert_array_equal(image(path), self.f)

    def test_sequence_leak_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ImageSets/2017"
            p.mkdir(parents=True)
            (p / "train.txt").write_text("a\nb\nc")
            (p / "val.txt").write_text("b")
            with self.assertRaises(ValueError):
                partitions(Path(td), 68)
