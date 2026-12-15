"""Small tensor contracts only. No model or autograd execution."""
import unittest

from uda.extensions import feature_levels, filter_pixels
from uda.ema import select_pixels

try:
    import torch
except ImportError:
    torch = None


class CallbackTests(unittest.TestCase):
    def test_disabled(self):
        levels = tuple(object() for _ in range(4))
        self.assertIs(feature_levels(levels), levels)
        self.assertIs(filter_pixels(None, None, None, levels), levels)

    @unittest.skipIf(torch is None, 'Tensor-only extension contract')
    def test_levels(self):
        levels = tuple(torch.ones(1, 1, 1, 1, requires_grad=True) for _ in range(4))
        self.assertIs(feature_levels(levels, lambda x, ctx: x, training=True), levels)
        with self.assertRaises(ValueError):
            feature_levels(levels, lambda x, ctx: tuple(v.detach() for v in x))
        with self.assertRaises(ValueError):
            feature_levels(levels, lambda x, ctx: x[:-1])

    @unittest.skipIf(torch is None, 'Tensor-only extension contract')
    def test_keep_before_ignore(self):
        confidence = torch.tensor([[[.75, .74, .99, .90]]])
        classes = torch.tensor([[[0, 1, 2, 4]]])
        valid = torch.tensor([[[True, True, False, True]]])
        kwargs = (confidence, classes, valid, .75)
        initial = select_pixels(*kwargs)
        self.assertEqual(initial[1].flatten().tolist(), [0, 255, 255, 4])
        def observe(c, y, mask, keep, counts):
            self.assertEqual(y.flatten().tolist(), [0, 1, 2, 4])
            self.assertEqual(counts, dict(n_valid=3, n_keep=2))
            return keep
        self.assertTrue(torch.equal(initial[1], select_pixels(*kwargs, mask_hook=observe)[1]))
        _, ids = select_pixels(*kwargs, mask_hook=lambda *args: torch.ones_like(valid))
        self.assertEqual(ids.flatten().tolist(), [0, 1, 255, 4])
        with self.assertRaises(ValueError):
            select_pixels(*kwargs, mask_hook=lambda *args: classes)
