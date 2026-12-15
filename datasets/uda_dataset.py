"""Unlabelled target Train samples, isolated from the supervised dataset and metadata."""

import json
from pathlib import Path
import random
import re
import stat

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.rs_dataset import read_raster
from datasets.rs_views import VIEWS, train_images
from datasets.transforms import SegmentationTransform, validate_size, validate_unit_interval
from uda.config import require
from utils.inference import check_hiera_size


FIELDS = {'dataset', 'domain', 'view', 'sample_id', 'image', 'tile_id', 'source_window', 'width', 'height'}


def checked_path(mount, path, *, directory=False):
    """Walk only the named components below the chosen mount. Never resolve a link first."""
    mount, path = Path(mount), Path(path)
    parts = path.relative_to(mount).parts
    require(parts and '..' not in parts, f'Invalid product path: {path}')
    current = mount
    for i, part in enumerate(parts):
        current = current / part
        info = current.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT, f'Linked product path: {current}')
        if directory or i < len(parts) - 1:
            require(stat.S_ISDIR(info.st_mode), f'Expected directory: {current}')
        else:
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f'Expected unlinked file: {current}')
    return path


def _unique_fields(pairs):
    require(len(dict(pairs)) == len(pairs), 'Duplicate JSON field')
    return dict(pairs)


def validate_record(record, spec):
    require(isinstance(record, dict) and set(record) == FIELDS, 'Unexpected image-only fields')
    require(all(record[k] == spec[k] for k in ('dataset', 'domain', 'view')), 'Wrong dataset/domain/view')
    stem = record['sample_id']
    prefix = {'vaihingen': r'area([0-9]+)', 'potsdam': r'area([0-9]+_[0-9]+)',
              'ngmseg': r'([0-9]+)'}[spec['dataset']]
    match = isinstance(stem, str) and re.fullmatch(prefix + r'_([0-9]+)_([0-9]+)_([0-9]+)_([0-9]+)', stem)
    require(match and record['tile_id'] == match[1], 'Invalid sample ID or tile')
    window = record['source_window']
    require(isinstance(window, list) and len(window) == 4 and all(type(n) is int for n in window)
            and window == list(map(int, match.groups()[1:])), 'Invalid source window')
    x, y, right, bottom = window
    require(all(type(record[k]) is int and record[k] > 0 for k in ('width', 'height'))
            and (right-x, bottom-y) == (record['width'], record['height']), 'Invalid window size')
    folder = VIEWS[spec['view']][0]
    suffixes = ('.tif', '.tiff') if spec['dataset'] == 'ngmseg' else ('.tif',)
    require(record['image'] in [f'{folder}/train/{stem}{ext}' for ext in suffixes],
            f'Invalid Train image path: {record["image"]}')


def image_records(mount, spec, task_id):
    root = Path(spec['root'])
    view, domain = spec['view'], spec['domain']
    context = f'{task_id}/{domain}/{view}'
    if domain == 'vaihingen':
        folder, channels = VIEWS[view]
        checked_path(mount, root / folder / 'train', directory=True)
        config = dict(dataset_name=spec['dataset'], domain=domain, view=view, img_dir=folder,
                      image_suffix='.tif', channel_order=channels)
        yield from train_images(config, root)
    else:
        index = checked_path(mount, root / 'metadata' / f'train_images_{view}.jsonl')
        with index.open(encoding='utf-8') as stream:
            for line, text in enumerate(stream, 1):
                try:
                    yield json.loads(text, object_pairs_hook=_unique_fields)
                except ValueError as error:
                    raise ValueError(f'{context} {index}:{line}: {error}') from error


class TargetTrainDataset(Dataset):
    def __init__(self, task, plan):
        self.spec = plan['target']
        require(self.spec['active'], 'Target data require ema mode')
        self.mount = Path(plan['datasets_root'])
        self.root = Path(self.spec['root'])
        self.context = f"{task['task_id']}/{self.spec['domain']}/{self.spec['view']}"
        geometry = task['target_geometry']
        self.crop = (validate_size(geometry['crop_size'], 'target crop') if
                     geometry['spatial_mode'] == 'random_crop' else None)
        self.photo = {k: validate_unit_interval(v, k) for k, v in task['target_photometric'].items()}
        self.normalize = SegmentationTransform({'spatial_mode': 'native'}, task['normalization'], 'train', 255)
        records = {}
        sample = 'index'
        native = None
        try:
            for row in image_records(self.mount, self.spec, task['task_id']):
                sample = row.get('sample_id', '?') if isinstance(row, dict) else '?'
                validate_record(row, self.spec)
                require(sample not in records, 'Duplicate sample ID')
                shape = (row['height'], row['width'])
                check_hiera_size(self.crop or shape)
                if not self.crop:
                    require(native is None or native == shape, f'Mixed native sizes: {native}, {shape}')
                    native = shape
                records[sample] = row
            require(records, 'Empty Train image index')
        except (ValueError, OSError) as error:
            raise ValueError(f'{self.context}/{sample}: {error}') from error
        self.records = [records[k] for k in sorted(records)]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        # The stream supplies a deterministic sample seed, independent of worker scheduling.
        if isinstance(index, tuple):
            index, seed = index
            rng = random.Random(seed)
        else:
            rng = random.Random()
        row = self.records[index]
        try:
            path = checked_path(self.mount, self.root / row['image'])
            image = read_raster(path, 'RGB', (row['height'], row['width']))
            return self.views(image, row, rng)
        except (OSError, ValueError) as error:
            raise ValueError(f"{self.context}/{row['sample_id']}: {error}") from error

    def views(self, image, row, rng):
        h, w = image.shape[:2]
        ch, cw = self.crop or (h, w)
        x = rng.randrange(max(0, w-cw) + 1) if self.crop else 0
        y = rng.randrange(max(0, h-ch) + 1) if self.crop else 0
        pixels = image[y:y+ch, x:x+cw]
        real_h, real_w = pixels.shape[:2]
        valid = torch.zeros((ch, cw), dtype=torch.bool)
        valid[:real_h, :real_w] = True
        weak = self.normalize(pixels, None, row['sample_id'])['image']
        prob = self.photo['prob']
        applied = prob > 0 and rng.random() < prob
        contrast, brightness = 1., 0.
        if applied:
            c, b = self.photo['contrast_limit'], self.photo['brightness_limit']
            contrast, brightness = rng.uniform(1-c, 1+c), rng.uniform(-b, b)
            adjusted = np.rint(np.clip(pixels.astype(np.float32)*contrast + 255*brightness, 0, 255))
            strong = self.normalize(adjusted.astype(np.uint8), None, row['sample_id'])['image']
        else:
            strong = weak.clone()
        if (real_h, real_w) != (ch, cw):
            padding = (0, cw-real_w, 0, ch-real_h)
            weak = torch.nn.functional.pad(weak, padding)
            strong = torch.nn.functional.pad(strong, padding)
        meta = {k: row[k] for k in ('dataset', 'domain', 'view', 'sample_id', 'tile_id')}
        meta.update(source_window=torch.tensor(row['source_window']), crop_bbox=torch.tensor((x, y, x+cw, y+ch)),
                    pad_bottom_right=torch.tensor((ch-real_h, cw-real_w)), photometric_applied=applied,
                    contrast_factor=contrast, brightness_factor=brightness)
        return dict(weak=weak, strong=strong, valid_mask=valid, meta=meta)
