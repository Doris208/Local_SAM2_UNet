"""Unlabelled target Train samples, isolated from the supervised dataset and metadata."""

import json
from pathlib import Path
import random
import re
import stat

import torch
from torch.utils.data import Dataset

from datasets.rs_dataset import read_raster
from datasets.rs_views import VIEWS, check_band_source, train_images
from datasets.transforms import SegmentationTransform, validate_size
from uda.config import DINO, require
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
        if spec['dataset'] == 'potsdam' and view == 'irrg':
            config = checked_path(mount, root / 'metadata' / 'irrg.json')
            info = json.loads(config.read_text(encoding='utf-8'))
            require(info['dataset_name'] == spec['dataset'] and info['view'] == view
                    and info['channel_order'] == spec['channel_order'], 'Potsdam target view mismatch')
            check_band_source(info, 'train')
        index = checked_path(mount, root / 'metadata' / f'train_images_{view}.jsonl')
        with index.open(encoding='utf-8') as stream:
            for line, text in enumerate(stream, 1):
                try:
                    yield json.loads(text, object_pairs_hook=_unique_fields)
                except ValueError as error:
                    raise ValueError(f'{context} {index}:{line}: {error}') from error


class TargetTrainDataset(Dataset):
    def __init__(self, task, plan, source_settings):
        self.spec = plan['target']
        require(self.spec['active'], 'Target data require uda mode')
        self.mount = Path(plan['datasets_root'])
        self.root = Path(self.spec['root'])
        self.context = f"{task['task_id']}/{self.spec['domain']}/{self.spec['view']}"
        geometry = task['target_geometry']
        self.crop = (validate_size(geometry['crop_size'], 'target crop') if
                     geometry['spatial_mode'] == 'random_crop' else None)
        self.geometry = dict(task['target_geometry'])
        if self.crop:
            for key in ('scale_factors', 'horizontal_flip_prob', 'vertical_flip_prob', 'rotate90_prob'):
                if key in source_settings:
                    self.geometry[key] = source_settings[key]
        self.photo = source_settings.get('photometric', {}) if self.crop else {}
        settings = dict(self.geometry, photometric=self.photo)
        self.transform = SegmentationTransform(settings, task['normalization'], 'train', 255)
        records = {}
        sample = 'index'
        native = None
        try:
            for row in image_records(self.mount, self.spec, task['task_id']):
                sample = row.get('sample_id', '?') if isinstance(row, dict) else '?'
                validate_record(row, self.spec)
                require(sample not in records, 'Duplicate sample ID')
                shape = (row['height'], row['width'])
                if plan.get('backbone') != DINO:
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
        state = random.getstate()
        try:
            random.setstate(rng.getstate())
            sample = self.transform.weak_view(image, row['sample_id'])
        finally:
            random.setstate(state)
        meta = sample['meta']
        meta.update({k: row[k] for k in ('dataset', 'domain', 'view', 'sample_id', 'tile_id')})
        meta['source_window'] = torch.tensor(row['source_window'])
        return sample
