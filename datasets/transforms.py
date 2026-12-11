"""Synchronized spatial transforms for uint8 imagery and integer class masks."""

import math
import random

import numpy as np
import torch
from PIL import Image


def validate_size(size, name):
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int or value < 1 for value in size)):
        raise ValueError(f'{name} must be a pair of positive integers')
    return tuple(size)


class SegmentationTransform:
    def __init__(self, settings, normalization, split, ignore_index):
        self.mode = settings['spatial_mode']
        if self.mode not in ('native', 'random_crop', 'resize'):
            raise ValueError(f'Unsupported spatial_mode: {self.mode}')
        self.size = None
        if self.mode == 'random_crop':
            self.size = validate_size(settings.get('crop_size'), 'crop_size [H, W]')
        elif self.mode == 'resize':
            self.size = validate_size(settings.get('resize_size'), 'resize_size [H, W]')
        self.horizontal_prob = settings.get('horizontal_flip_prob', 0.0)
        self.vertical_prob = settings.get('vertical_flip_prob', 0.0)
        if any(not 0 <= prob <= 1 for prob in (self.horizontal_prob, self.vertical_prob)):
            raise ValueError('Flip probabilities must be between 0 and 1')
        if split != 'train' and (self.mode == 'random_crop' or self.horizontal_prob or self.vertical_prob):
            raise ValueError(f'{split} transforms must be deterministic')
        self.keep_original_label = split != 'train' and self.mode == 'resize'
        self.ignore_index = ignore_index

        self.pixel_scale = float(normalization['pixel_scale'])
        self.mean = np.asarray(normalization['mean'], dtype=np.float32)
        self.std = np.asarray(normalization['std'], dtype=np.float32)
        if (not math.isfinite(self.pixel_scale) or self.pixel_scale <= 0
                or self.mean.shape != (3,) or self.std.shape != (3,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or (self.std <= 0).any()):
            raise ValueError('Normalization requires a positive finite pixel scale, three finite means and positive stds')
        self.mean = self.mean[:, None, None]
        self.std = self.std[:, None, None]

    def __call__(self, image, label, source):
        height, width = image.shape[:2]
        crop_bbox = (0, 0, width, height)
        original_label = label if self.keep_original_label else None
        if self.mode == 'random_crop':
            crop_h, crop_w = self.size
            if crop_h > height or crop_w > width:
                raise ValueError(f'{source}: crop {self.size} exceeds image shape {(height, width)}')
            x = random.randint(0, width - crop_w)
            y = random.randint(0, height - crop_h)
            crop_bbox = (x, y, x + crop_w, y + crop_h)
            window = np.s_[y:y + crop_h, x:x + crop_w]
            image = image[window]
            if label is not None:
                label = label[window]
        elif self.mode == 'resize':
            height_out, width_out = self.size
            image = np.asarray(Image.fromarray(image).resize((width_out, height_out), Image.Resampling.BILINEAR))
            if label is not None:
                label = np.asarray(Image.fromarray(label).resize((width_out, height_out), Image.Resampling.NEAREST))

        horizontal = self.horizontal_prob > 0 and random.random() < self.horizontal_prob
        vertical = self.vertical_prob > 0 and random.random() < self.vertical_prob
        if horizontal or vertical:
            window = np.s_[::(-1 if vertical else 1), ::(-1 if horizontal else 1)]
            image = image[window]
            if label is not None:
                label = label[window]

        pixels = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        pixels /= self.pixel_scale
        pixels -= self.mean
        pixels /= self.std
        meta = {'spatial_mode': self.mode, 'input_shape': torch.tensor(image.shape[:2], dtype=torch.long),
                'crop_bbox': torch.tensor(crop_bbox, dtype=torch.long),
                'horizontal_flip': horizontal, 'vertical_flip': vertical}
        sample = {'image': torch.from_numpy(pixels), 'meta': meta}
        if label is not None:
            ignored = int(np.count_nonzero(label == self.ignore_index))
            meta.update(ignore_pixels=ignored, all_ignore=ignored == label.size)
            sample['label'] = torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64))
        if original_label is not None:
            sample['original_label'] = torch.from_numpy(np.ascontiguousarray(original_label, dtype=np.int64))
        return sample
