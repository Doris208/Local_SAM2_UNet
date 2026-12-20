"""Synchronized spatial transforms and image-only photometry for uint8 rasters."""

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


def validate_unit_interval(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be between 0 and 1')
    return value


def resize_pair(image, label, shape):
    size = (shape[1], shape[0])
    image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))
    if label is not None:
        label = np.asarray(Image.fromarray(label).resize(size, Image.Resampling.NEAREST))
    return image, label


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
        self.horizontal_prob = validate_unit_interval(settings.get('horizontal_flip_prob', 0), 'horizontal_flip_prob')
        self.vertical_prob = validate_unit_interval(settings.get('vertical_flip_prob', 0), 'vertical_flip_prob')
        self.rotate_prob = validate_unit_interval(settings.get('rotate90_prob', 0), 'rotate90_prob')
        self.scale_factors = settings.get('scale_factors', ())
        if 'scale_factors' in settings and (
                not isinstance(self.scale_factors, (list, tuple)) or not self.scale_factors
                or any(type(scale) not in (float, int) or not 0 < scale <= np.finfo(np.float64).max
                       for scale in self.scale_factors)):
            raise ValueError('scale_factors must be a nonempty sequence of finite positive numbers')
        self.cat_max_ratio = validate_unit_interval(settings.get('cat_max_ratio', 1), 'cat_max_ratio')
        if self.cat_max_ratio == 0:
            raise ValueError('cat_max_ratio must be greater than 0')
        self.crop_max_attempts = settings.get('crop_max_attempts', 10)
        if type(self.crop_max_attempts) is not int or self.crop_max_attempts < 1:
            raise ValueError('crop_max_attempts must be a positive integer')
        photometric = settings.get('photometric', {})
        if not isinstance(photometric, dict) or photometric.keys() - {'prob', 'brightness_limit', 'contrast_limit'}:
            raise ValueError('photometric must be an object with prob, brightness_limit and contrast_limit')
        self.photo_prob = validate_unit_interval(photometric.get('prob', 0), 'photometric.prob')
        self.brightness_limit = validate_unit_interval(photometric.get('brightness_limit', 0), 'photometric.brightness_limit')
        self.contrast_limit = validate_unit_interval(photometric.get('contrast_limit', 0), 'photometric.contrast_limit')
        self.record_augmentation = bool(self.scale_factors or self.cat_max_ratio < 1 or self.rotate_prob or self.photo_prob)
        if split != 'train' and (self.mode == 'random_crop' or self.horizontal_prob or self.vertical_prob
                                 or self.record_augmentation):
            raise ValueError(f'{split} transforms must be deterministic')
        if self.mode != 'random_crop' and (self.scale_factors or self.cat_max_ratio < 1):
            raise ValueError('scale_factors and SmartCrop require spatial_mode=random_crop')
        if self.rotate_prob and self.size is not None and self.size[0] != self.size[1]:
            raise ValueError('rotate90_prob requires a square output size')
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

    def crop_window(self, shape, label):
        height, width = shape
        crop_h, crop_w = self.size
        smart = label is not None and self.cat_max_ratio < 1
        last_valid = None
        for _ in range(self.crop_max_attempts if smart else 1):
            x = random.randint(0, width - crop_w)
            y = random.randint(0, height - crop_h)
            bbox = (x, y, x + crop_w, y + crop_h)
            if not smart:
                return bbox
            counts = np.bincount(label[y:y + crop_h, x:x + crop_w].ravel(), minlength=256)
            counts[self.ignore_index] = 0
            valid_pixels = counts.sum()
            if valid_pixels:
                last_valid = bbox
                if np.count_nonzero(counts) >= 2 and counts.max() <= self.cat_max_ratio * valid_pixels:
                    return bbox
        return last_valid if last_valid is not None else bbox

    def __call__(self, image, label, source):
        height, width = image.shape[:2]
        crop_bbox = (0, 0, width, height)
        original_label = label if self.keep_original_label else None
        scale = 1.0
        scaled_shape = (height, width)
        pad_h = pad_w = 0
        if self.mode == 'random_crop':
            crop_h, crop_w = self.size
            if self.scale_factors:
                scale = float(random.choice(self.scale_factors))
                scaled_shape = (max(1, round(height * scale)), max(1, round(width * scale)))
                if scale != 1 and scaled_shape != (height, width):
                    image, label = resize_pair(image, label, scaled_shape)
                height, width = scaled_shape
                pad_h, pad_w = max(0, crop_h - height), max(0, crop_w - width)
                if pad_h or pad_w:
                    padded = np.empty((height + pad_h, width + pad_w, 3), dtype=np.uint8)
                    padded[:] = np.rint(np.clip(self.mean[:, 0, 0] * self.pixel_scale, 0, 255))
                    padded[:height, :width] = image
                    image = padded
                    if label is not None:
                        label = np.pad(label, ((0, pad_h), (0, pad_w)), constant_values=self.ignore_index)
                    height, width = image.shape[:2]
            if crop_h > height or crop_w > width:
                raise ValueError(f'{source}: crop {self.size} exceeds image shape {(height, width)}')
            crop_bbox = self.crop_window((height, width), label)
            x1, y1, x2, y2 = crop_bbox
            window = np.s_[y1:y2, x1:x2]
            image = image[window]
            if label is not None:
                label = label[window]
        elif self.mode == 'resize':
            image, label = resize_pair(image, label, self.size)

        horizontal = self.horizontal_prob > 0 and random.random() < self.horizontal_prob
        vertical = self.vertical_prob > 0 and random.random() < self.vertical_prob
        if horizontal or vertical:
            window = np.s_[::(-1 if vertical else 1), ::(-1 if horizontal else 1)]
            image = image[window]
            if label is not None:
                label = label[window]

        turns = 0
        if self.rotate_prob:
            if image.shape[0] != image.shape[1]:
                raise ValueError(f'{source}: rotate90_prob requires a square output size')
            if random.random() < self.rotate_prob:
                turns = random.randint(1, 3)
                image = np.rot90(image, turns)
                if label is not None:
                    label = np.rot90(label, turns)

        contrast, brightness = 1.0, 0.0
        photo_applied = self.photo_prob > 0 and random.random() < self.photo_prob
        if photo_applied:
            contrast = random.uniform(1 - self.contrast_limit, 1 + self.contrast_limit)
            brightness = random.uniform(-self.brightness_limit, self.brightness_limit)
            image = np.rint(np.clip(contrast * image.astype(np.float32) + 255 * brightness, 0, 255)).astype(np.uint8)

        pixels = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        pixels /= self.pixel_scale
        pixels -= self.mean
        pixels /= self.std
        meta = {'spatial_mode': self.mode, 'input_shape': torch.tensor(image.shape[:2], dtype=torch.long),
                'crop_bbox': torch.tensor(crop_bbox, dtype=torch.long),
                'horizontal_flip': horizontal, 'vertical_flip': vertical}
        if self.record_augmentation:
            meta['augmentation'] = dict(scale_factor=scale, scaled_shape=torch.tensor(scaled_shape),
                                        pad_bottom_right=torch.tensor((pad_h, pad_w)),
                                        crop_space='scaled_padded_patch' if self.scale_factors else 'original_patch',
                                        rotation_degrees=90 * turns, photometric_applied=photo_applied,
                                        contrast_factor=contrast, brightness_factor=brightness)
        sample = {'image': torch.from_numpy(pixels), 'meta': meta}
        if label is not None:
            ignored = int(np.count_nonzero(label == self.ignore_index))
            meta.update(ignore_pixels=ignored, all_ignore=ignored == label.size)
            sample['label'] = torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64))
        if original_label is not None:
            sample['original_label'] = torch.from_numpy(np.ascontiguousarray(original_label, dtype=np.int64))
        return sample

    def weak_view(self, image, source):
        """Carry only the footprint through the same geometry. No radiometric validity test."""
        if self.cat_max_ratio != 1:
            raise ValueError('Class-constrained target crops are forbidden')
        sample = self(image, np.ones(image.shape[:2], dtype=np.uint8), source)
        valid = sample.pop('label').eq(1)
        sample['valid_mask'] = valid
        sample['image'].masked_fill_(~valid[None], 0.)
        for key in ('ignore_pixels', 'all_ignore'):
            del sample['meta'][key]
        return sample
