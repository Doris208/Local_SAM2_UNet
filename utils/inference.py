"""Window logit averaging and overlap-aware stitching of prepared patches."""

import numpy as np


def slide_windows(shape, crop_size, stride):
    from tools.prepare_vaihingen import window_starts
    height, width = shape
    crop_h, crop_w = crop_size
    ys = window_starts(height, crop_h, stride[0])
    xs = window_starts(width, crop_w, stride[1])
    return [(x, y, x + crop_w, y + crop_h) for y in ys for x in xs]


def check_hiera_size(shape):
    if any(length < 1 or ((length + 3) // 4) % 8 for length in shape):
        raise ValueError(f'Hiera requires ceil(H/4) and ceil(W/4) divisible by 8, got {tuple(shape)}')


def infer_logits(model, image, num_classes, mode='whole', crop_size=None, stride=None):
    """Return three full-resolution logit tensors. The caller owns device and precision."""
    import torch
    batch, _, height, width = image.shape

    def forward(patch):
        outputs = model(patch)
        shape = (batch, num_classes, *patch.shape[-2:])
        if len(outputs) != 3 or any(out.shape != shape or not out.is_floating_point() for out in outputs):
            raise ValueError(f'Expected three floating-point logit outputs of shape {shape}')
        return outputs

    # Runtime validates actual Hiera inputs before calling this model-independent helper.
    if mode == 'whole':
        return tuple(out.float() for out in forward(image))
    if mode != 'slide':
        raise ValueError(f'Unknown inference mode: {mode}')
    windows = slide_windows((height, width), crop_size, stride)
    sums = [torch.zeros((batch, num_classes, height, width), dtype=torch.float32, device=image.device)
            for _ in range(3)]
    count = torch.zeros((height, width), dtype=torch.int32, device=image.device)
    for x1, y1, x2, y2 in windows:
        outputs = forward(image[..., y1:y2, x1:x2])
        for accumulator, out in zip(sums, outputs):
            accumulator[..., y1:y2, x1:x2].add_(out)
        count[y1:y2, x1:x2] += 1
    if (count == 0).any().item():
        raise ValueError('Sliding windows left uncovered patch pixels')
    return tuple(accumulator.div_(count) for accumulator in sums)


class TileAccumulator:
    """Hold one original tile on CPU and rebuild its logits and index GT."""

    def __init__(self, tile_id, shape, num_classes, ignore_index):
        self.tile_id = tile_id
        self.shape = tuple(shape)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError(f'{tile_id}: invalid tile dimensions {self.shape}')
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.logits = np.zeros((num_classes, *self.shape), dtype=np.float32)
        self.count = np.zeros(self.shape, dtype=np.int32)
        self.target = np.empty(self.shape, dtype=np.uint8)
        self.windows = set()
        self.finished = False

    def add(self, logits, target, window):
        window = tuple(window)
        x1, y1, x2, y2 = window
        height, width = self.shape
        hw = (y2 - y1, x2 - x1)
        if self.finished or window in self.windows or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f'{self.tile_id}: invalid or duplicate tile window {window}')
        logits, target = np.asarray(logits), np.asarray(target)
        if logits.shape != (self.num_classes, *hw) or target.shape != hw:
            raise ValueError(f'{self.tile_id}: patch shape disagrees with tile window {window}')
        if (target.dtype.kind not in 'iu' or np.any((target < 0) | ((target >= self.num_classes)
                                                                  & (target != self.ignore_index)))):
            raise ValueError(f'{self.tile_id}: invalid index GT in window {window}')
        counts = self.count[y1:y2, x1:x2]
        previous = self.target[y1:y2, x1:x2]
        covered = counts > 0
        if not np.array_equal(previous[covered], target[covered]):
            raise ValueError(f'{self.tile_id}: overlapping GT differs in window {window}')
        previous[:] = target
        self.logits[:, y1:y2, x1:x2] += logits
        counts += 1
        self.windows.add(window)

    def finish(self):
        if self.finished:
            raise ValueError(f'{self.tile_id}: tile was already finalized')
        missing = int(np.count_nonzero(self.count == 0))
        if missing:
            raise ValueError(f'{self.tile_id}: {missing} uncovered original pixels')
        np.divide(self.logits, self.count, out=self.logits, dtype=np.float32)
        if not np.isfinite(self.logits).all():
            raise FloatingPointError(f'{self.tile_id}: fused logits contain NaN or Inf')
        self.finished = True
        return self.logits, self.target
