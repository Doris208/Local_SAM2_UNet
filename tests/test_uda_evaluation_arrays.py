"""Only numerical arrays, no images, checkpoints or network execution."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from uda.exports import assemble
    from utils.inference import TileAccumulator


@unittest.skipIf(np is None, 'NumPy required')
class FusionTests(unittest.TestCase):
    def setUp(self):
        self.tile = TileAccumulator('2', (1, 3), 5, 255)
        self.first = np.zeros((5, 1, 2), np.float32)
        self.first[0] = 2
        self.second = self.first*0
        self.second[1] = 6
        self.gt = np.array([[0, 1]], np.uint8)
        self.tile.add(self.first, self.gt, (0, 0, 2, 1))

    def test_shifted_grid_and_recut(self):
        origin_x, origin_y = 100, 17
        window = (101-origin_x, 17-origin_y, 103-origin_x, 18-origin_y)
        self.tile.add(self.second, np.array([[1, 255]], np.uint8), window)
        self.assertEqual(self.tile.count.tolist(), [[1, 2, 1]])
        logits, truth = self.tile.finish()
        self.assertEqual(logits[:2, 0, 1].tolist(), [1., 3.])
        pred = logits.argmax(0)
        self.assertEqual(pred[:, :2].tolist(), [[0, 1]])
        self.assertEqual(int((truth != 255).sum()), 2)
        with self.assertRaises(ValueError):
            self.tile.finish()

    def test_overlap_bounds_and_gap(self):
        for box in [(0, 0, 2, 1), (1, 0, 3, 1), (2, 0, 4, 1), (-1, 0, 1, 1)]:
            with self.assertRaises(ValueError):
                self.tile.add(self.first, self.gt, box)
        with self.assertRaises(ValueError):
            self.tile.finish()

    def test_nonfinite_and_input_overlap(self):
        self.second[0, 0, 0] = np.nan
        self.tile.add(self.second, np.array([[1, 1]], np.uint8), (1, 0, 3, 1))
        with self.assertRaises(FloatingPointError):
            self.tile.finish()
        canvas = np.zeros((1, 3), np.uint8)
        mask = np.zeros_like(canvas, dtype=bool)
        assemble(canvas, mask, self.gt, (0, 0, 2, 1))
        with self.assertRaises(ValueError):
            assemble(canvas, mask, self.gt, (1, 0, 3, 1))
