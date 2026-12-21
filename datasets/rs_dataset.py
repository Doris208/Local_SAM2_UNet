"""Native PyTorch dataset for prepared remote-sensing segmentation patches."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .rs_views import check_band_source
from .transforms import SegmentationTransform, validate_size


SPLITS = ('train', 'val', 'test')
RASTER_FORMATS = {'.tif': 'TIFF', '.tiff': 'TIFF', '.png': 'PNG'}


def read_raster(path, mode, expected_shape=None):
    """Read an RGB storage array or an L-mode index mask without converting channels."""
    expected_format = RASTER_FORMATS[path.suffix.lower()]
    with path.open('rb') as stream, Image.open(stream) as raster:
        if (raster.format != expected_format or raster.mode != mode
                or getattr(raster, 'n_frames', 1) != 1):
            raise ValueError(f'{path}: expected single-frame {expected_format} {mode}, '
                             f'got {raster.format} {raster.mode}')
        shape = (raster.height, raster.width)
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f'{path}: expected H/W {expected_shape}, got {shape}')
        if raster.format == 'TIFF':
            bits = raster.tag_v2.get(258)
            samples = raster.tag_v2.get(339, (1,))
            if (bits != (8,) * len(raster.getbands()) or any(sample != 1 for sample in samples)
                    or raster.tag_v2.get(274, 1) != 1):
                raise ValueError(f'{path}: expected unsigned 8-bit TIFF in top-left orientation')
        array = np.array(raster)
        if raster.format == 'PNG':
            stream.seek(24)  # IHDR bit depth, which Pillow may expand or down-convert.
            if stream.read(1) != b'\x08':
                raise ValueError(f'{path}: expected an 8-bit PNG')
    if array.dtype != np.uint8 or array.shape != (shape + (3,) if mode == 'RGB' else shape):
        raise ValueError(f'{path}: unexpected raster array shape or dtype ({array.shape}, {array.dtype})')
    return array


def index_files(directory, suffix):
    suffix = suffix.lower()
    if suffix not in RASTER_FORMATS:
        raise ValueError(f'{directory}: unsupported configured suffix {suffix}')
    if not directory.is_dir():
        raise FileNotFoundError(f'Data directory not found: {directory}')
    indexed = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith('.'):
            continue
        key = path.stem.casefold()
        if key in indexed:
            raise ValueError(f'{directory}: duplicate stem for {indexed[key].name} and {path.name}')
        indexed[key] = path
    if not indexed:
        raise ValueError(f'No raster files in {directory}')
    unexpected = [path.name for path in indexed.values() if path.suffix.lower() != suffix]
    if unexpected:
        raise ValueError(f'{directory}: expected suffix {suffix}, got {unexpected[:5]}')
    return indexed


def read_patch_metadata(root, config, patch_shape):
    loader = config['loader']
    path = root / config['metadata_dir'] / loader['patch_metadata']
    template = loader.get('patch_stem_template')
    groups = {split: {} for split in SPLITS}
    tile_info = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            source = f'{path}:{line}'
            try:
                filename, tile_id, split = row['filename'], row['tile_id'], row['split']
                stem = Path(filename).stem
                x1, y1, x2, y2 = (int(row[key]) for key in ('x1', 'y1', 'x2', 'y2'))
                height, width = int(row['original_height']), int(row['original_width'])
                size = (int(row['patch_height']), int(row['patch_width']))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{source}: invalid patch metadata ({error})') from error
            if not tile_id or split not in groups or stem.casefold() in groups[split]:
                raise ValueError(f'{source}: invalid split or tile ID, or duplicate stem {stem}')
            prior_split, prior_height, prior_width = tile_info.setdefault(tile_id, (split, height, width))
            if prior_split != split:
                raise ValueError(f'{source}: tile {tile_id} is assigned to multiple splits')
            if (prior_height, prior_width) != (height, width):
                raise ValueError(f'{source}: tile {tile_id} is recorded with inconsistent dimensions')
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                    and (y2 - y1, x2 - x1) == size and (patch_shape is None or size == patch_shape)):
                raise ValueError(f'{source}: invalid patch window or dimensions')
            if template and stem != template.format(**row):
                raise ValueError(f'{source}: filename {filename} disagrees with its tile or window')
            groups[split][stem.casefold()] = {
                'filename': filename, 'label_filename': row.get('label_filename'), 'tile_id': tile_id,
                'tile_shape': (height, width), 'patch_shape': size, 'window': (x1, y1, x2, y2),
            }

    if 'split_manifest' in config:
        manifest = json.loads((root / config['split_manifest']).read_text(encoding='utf-8'))
        observed = {split: {row['tile_id'] for row in rows.values()} for split, rows in groups.items()}
        declared = manifest['splits']
        if (set(declared) != set(SPLITS)
                or any(sorted(map(str, declared[split])) != sorted(observed[split]) for split in SPLITS)):
            raise ValueError(f'{path}: recorded tiles differ from split_manifest')
        fixed = config.get('split_tile_ids')
        if fixed is not None and any(sorted(map(str, fixed[split])) != sorted(observed[split]) for split in SPLITS):
            raise ValueError(f'{path}: recorded tiles differ from the configured split_tile_ids')
    return groups


def build_label_lookup(source, remap, num_classes, ignore_index):
    if not isinstance(remap, dict):
        raise ValueError('loader.label_remap must be an object mapping source ID strings to target IDs')
    if source is None:
        if remap:
            raise ValueError('loader.label_remap requires an explicit source_labels protocol')
        return None
    if not isinstance(source, dict):
        raise ValueError('source_labels must be an object')
    classes, palette = source.get('classes'), source.get('palette')
    source_ignore, ignore_color = source.get('ignore_index'), source.get('ignore_color')
    if (not isinstance(classes, (list, tuple)) or type(source_ignore) is not int
            or not 0 < len(classes) <= source_ignore <= 255
            or not isinstance(palette, (list, tuple)) or len(palette) != len(classes)
            or any(not isinstance(color, (list, tuple)) or len(color) != 3
                   or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color)
                   for color in (*palette, ignore_color))):
        raise ValueError('source_labels requires uint8 IDs, a distinct ignore ID and matching RGB colors')

    source_ids = (*range(len(classes)), source_ignore)
    target_ids = set(range(num_classes)) | {ignore_index}
    if (remap.keys() - {str(index) for index in source_ids}
            or any(type(value) is not int or value not in target_ids for value in remap.values())):
        raise ValueError('loader.label_remap contains an invalid source or target class ID')
    mapped_ids = [remap.get(str(index), index) for index in source_ids]
    if set(mapped_ids) - target_ids or mapped_ids[-1] != ignore_index:
        raise ValueError('loader.label_remap must map all source IDs to valid targets and preserve ignore semantics')
    lookup = np.arange(256, dtype=np.uint8)
    lookup[list(source_ids)] = mapped_ids
    return lookup


class RemoteSensingDataset(Dataset):
    """Index-matched image and mask patches with metadata suitable for default collation."""

    def __init__(self, config, split='train', data_root=None, with_labels=True):
        if split not in SPLITS:
            raise ValueError(f'split must be one of {SPLITS}')
        if split == 'train' and not with_labels:
            raise ValueError('Train requires index labels')
        check_band_source(config, split)
        self.split = split
        self.data_root = Path(config['data_root'] if data_root is None else data_root).resolve()
        self.num_classes = config['num_classes']
        self.ignore_index = config['ignore_index']
        self.classes = tuple(config['classes'])
        self.palette = tuple(tuple(color) for color in config['palette'])
        self.channel_order = tuple(config['channel_order'])
        if (type(self.num_classes) is not int or type(self.ignore_index) is not int
                or not 0 < self.num_classes <= self.ignore_index <= 255
                or len(self.classes) != self.num_classes or len(self.palette) != self.num_classes):
            raise ValueError('Expected uint8 class IDs, a separate ignore ID, and matching class names and palette')
        if (config['input_channels'] != 3 or len(self.channel_order) != 3
                or config.get('image_dtype', 'uint8') != 'uint8' or config.get('label_dtype', 'uint8') != 'uint8'
                or config.get('reduce_zero_label', False)):
            raise ValueError('Expected three-channel uint8 images and final uint8 label IDs')
        self.patch_shape = None
        if 'clip_size' in config:
            width, height = validate_size(config['clip_size'], 'clip_size [W, H]')
            self.patch_shape = (height, width)

        loader = config['loader']
        self.source_labels = config.get('source_labels')
        self.label_lookup = build_label_lookup(self.source_labels, loader.get('label_remap', {}),
                                               self.num_classes, self.ignore_index)
        self.transform = SegmentationTransform(loader[split], loader['normalization'], split, self.ignore_index)
        self.images = index_files(self.data_root / config['img_dir'] / split, config['image_suffix'])
        self.labels = None
        if with_labels:
            self.labels = index_files(self.data_root / config['ann_dir'] / split, config['label_suffix'])
            if self.images.keys() != self.labels.keys():
                missing = sorted(self.images.keys() - self.labels.keys())
                extra = sorted(self.labels.keys() - self.images.keys())
                raise ValueError(f'{split}: missing labels={missing[:5]}, extra labels={extra[:5]}')
            for stem, path in self.images.items():
                if path.stem != self.labels[stem].stem:
                    raise ValueError(f'{split}: image and label case differ for {path.name}, {self.labels[stem].name}')

        self.stems = sorted(self.images)
        self.patch_metadata = {}
        if 'patch_metadata' in loader:
            self.patch_metadata = read_patch_metadata(self.data_root, config, self.patch_shape)[split]
            if self.images.keys() != self.patch_metadata.keys():
                missing = sorted(self.images.keys() - self.patch_metadata.keys())
                extra = sorted(self.patch_metadata.keys() - self.images.keys())
                raise ValueError(f'{split}: missing metadata={missing[:5]}, extra metadata={extra[:5]}')
            for stem, path in self.images.items():
                record = self.patch_metadata[stem]
                if (record['filename'] != path.name
                        or (self.labels is not None and record['label_filename'] != self.labels[stem].name)):
                    raise ValueError(f'{split}: patch metadata filenames differ for {path.name}')

    def __len__(self):
        return len(self.stems)

    def mapped_label(self, key, shape):
        """Decode once with the same validation for training and pre-augmentation SRCS."""
        label_path = self.labels[key]
        label = read_raster(label_path, 'L', shape)
        if self.label_lookup is not None:
            invalid = ((label >= len(self.source_labels['classes']))
                       & (label != self.source_labels['ignore_index']))
            if invalid.any():
                raise ValueError(f'{label_path}: illegal source class IDs {np.unique(label[invalid]).tolist()}')
            label = self.label_lookup[label]
        invalid = (label >= self.num_classes) & (label != self.ignore_index)
        if invalid.any():
            raise ValueError(f'{label_path}: illegal class IDs {np.unique(label[invalid]).tolist()}')
        return label

    def __getitem__(self, index):
        key = self.stems[index]
        image_path = self.images[key]
        record = self.patch_metadata.get(key, {})
        image = read_raster(image_path, 'RGB', record.get('patch_shape', self.patch_shape))
        label = None
        if self.labels is not None:
            label_path = self.labels[key]
            label = self.mapped_label(key, image.shape[:2])

        sample = self.transform(image, label, image_path)
        meta = sample['meta']
        meta.update(filename=image_path.name, stem=image_path.stem, split=self.split, image_path=str(image_path),
                    patch_shape=torch.tensor(image.shape[:2], dtype=torch.long))
        if self.labels is not None:
            meta['label_path'] = str(label_path)
        if record:
            meta['tile_id'] = record['tile_id']
            meta['tile_shape'] = torch.tensor(record['tile_shape'], dtype=torch.long)
            meta['window'] = torch.tensor(record['window'], dtype=torch.long)
        return sample


def build_dataset(config_path, split='train', data_root=None, with_labels=True):
    """Build a split from a JSON path or an already parsed configuration."""
    config = config_path if isinstance(config_path, dict) else json.loads(Path(config_path).read_text(encoding='utf-8'))
    return RemoteSensingDataset(config, split=split, data_root=data_root, with_labels=with_labels)
