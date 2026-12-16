"""Common product writer and read-only source replay for the two 03-A datasets."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import os
import sys
import random
import shutil
import stat

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from datasets.rs_dataset import build_label_lookup, read_raster
from datasets.rs_views import train_images
from tools.prepare_vaihingen import SPLITS, colorize_labels, label_colors, save_verified_patch


def check(ok, message):
    if not ok:
        raise ValueError(message)


def training_path(args, parent, *parts):
    mount = args.training_datasets_root
    base = parent if mount is None else mount / parent.name
    return base.joinpath('processed', *parts)


def check_space(parent, payload, mode):
    free = shutil.disk_usage(parent).free
    print(parent, 'estimated payload bytes:', payload, 'free bytes:', free, 'reserve GiB: 1', flush=True)
    if mode == 'prepare':
        check(free >= payload + 2**30, f'Insufficient space for {parent}')


def linked(path):
    return path.is_symlink() or bool(getattr(path.lstat(), 'st_file_attributes', 0)
                                     & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def regular(path):
    check(not path.is_symlink() and path.is_file(), f'Expected regular input file: {path}')
    return path


def digest(path):
    h = sha256()
    with regular(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    check(root.is_dir() and not linked(root), f'Expected product directory: {root}')
    files = set()
    for path in root.rglob('*'):
        check(not linked(path), f'Link in product: {path}')
        if not path.is_dir():
            check(path.stat().st_nlink == 1, f'Hard link in product: {path}')
            files.add(regular(path).relative_to(root).as_posix())
    return files


def histogram(label):
    return np.bincount(label.ravel(), minlength=256)


def geotags(image):
    tags = image.tag_v2
    # Pixel centre affine in world-file order A,D,B,E,C,F.
    geo = {str(k): tags[k] for k in (33550, 33922, 34264, 34735, 34736, 34737) if k in tags}
    if 34264 in tags:
        m = tags[34264]
        geo['affine'] = [m[0], m[4], m[1], m[5], m[3]+(m[0]+m[1])/2, m[7]+(m[4]+m[5])/2]
    elif 33550 in tags and 33922 in tags:
        dx, dy = tags[33550][:2]
        i, j, _, x, y, _ = tags[33922][:6]
        geo['affine'] = [dx, 0, 0, -dy, x + (0.5-i)*dx, y - (0.5-j)*dy]
    return geo


def check_geo(items, context):
    seen = {}
    for name, geo in items.items():
        for key, value in geo.items():
            if key not in seen:
                seen[key] = (name, value)
                continue
            other, prior = seen[key]
            same = (prior == value if isinstance(value, str) else
                    np.shape(prior) == np.shape(value) and np.allclose(prior, value, rtol=0, atol=1e-6))
            check(same, f'{context}: spatial metadata {key} differs between {other} and {name}')


def tiff_info(image, path, modes):
    tags = image.tag_v2
    check(image.format == 'TIFF' and image.n_frames == 1 and tags.get(274, 1) == 1,
          f'{path}: expected single top-left TIFF')
    if modes:
        check(image.mode in modes and tags.get(258) == (8,) * len(image.getbands())
              and all(x == 1 for x in tags.get(339, (1,))) and tags.get(262) == (2 if image.mode == 'RGB' else 1),
              f'{path}: expected unsigned 8-bit {modes}, got {image.mode}, bits={tags.get(258)}')
    return geotags(image)


def verify_views(root, configs):
    """Full file checks are handled during export/replay. Exercise the actual CPU interface too."""
    for view, cfg in configs.items():
        random.seed(2026)
        for split in SPLITS:
            data = build_dataset(cfg, split=split, data_root=root, with_labels=True)
            for i in sorted({0, len(data)//2, len(data)-1}):
                verify_sample(data[i], cfg, root)
            batch = verify_batch(data, 2, 0, 2026)
            print(cfg['domain'], view, cfg['channel_order'], split, len(data), batch, flush=True)


class Product:
    """Use the same expected contents for staged writes and independent read-only verification."""

    def __init__(self, root, mode, configs, splits, sources, duplicates):
        self.root, self.mode = root, mode
        self.configs, self.splits, self.sources = configs, splits, sources
        self.cfg = cfg = configs['irrg']
        self.domain = cfg['domain']
        self.colors = label_colors(cfg['source_labels'])
        self.lookup = build_label_lookup(cfg['source_labels'], cfg['loader']['label_remap'],
                                         cfg['num_classes'], cfg['ignore_index'])
        self.paths, self.hashes, self.files = set(), {}, []
        self.rows, self.tiles = [], []
        self.counts = {s: np.zeros((2, 256), np.int64) for s in SPLITS}
        self.all_ignore = Counter()
        self.previews = set()
        self.duplicates = duplicates
        self.review = []
        self.writing = mode == 'prepare'
        self.inspect = mode == 'inspect'
        if mode == 'verify':
            inventory(root)  # Refuse links before reading anything through the output tree.

    def destination(self, rel):
        check(rel not in self.paths and not Path(rel).anchor and '..' not in Path(rel).parts
              and '\\' not in rel and ':' not in rel and Path(rel).as_posix() == rel,
              f'{self.root}: duplicate or invalid path {rel}')
        self.paths.add(rel)
        path = self.root / rel
        if self.writing:
            path.parent.mkdir(exist_ok=True, parents=True)
            check(not path.exists() and not path.is_symlink(), f'Would overwrite {path}')
        else:
            regular(path)
        return path

    def metadata(self, rel, value):
        path = self.destination(rel)
        if rel.endswith('.csv'):
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=value[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(value)
            data = stream.getvalue()
        elif rel.endswith('.json'):
            data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        else:
            data = value
        raw = data.encode('utf-8')
        if self.writing:
            with path.open('xb') as f:
                f.write(raw)
        check(path.read_bytes() == raw, f'Metadata differs from inputs: {path}')
        self.hashes[rel] = sha256(raw).hexdigest()

    def raster(self, rel, pixels, source, *, copy=None, details=None):
        role, split, filename = rel.split('/')
        if role in ('img_dir', 'rgb_dir'):
            key = (role, sha256(np.ascontiguousarray(pixels)).hexdigest())
            prior = self.duplicates.setdefault(key, (self.domain, split, filename))
            if prior != (self.domain, split, filename):
                warning = f'Identical {role} pixels SHA256 {key[1]}: {prior} and {self.domain}/{rel}'
                if prior[1] != split and not np.all(pixels == pixels[0, 0]):
                    raise ValueError(f'Cross-split duplicate: {warning}')
                print('REVIEW:', warning)
                self.review.append(warning)
        if self.inspect:
            return
        path = self.destination(rel)
        if copy is not None:
            if self.writing:
                with regular(copy).open('rb') as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            checksum = digest(path)
            check(not path.samefile(copy) and checksum == digest(copy), f'{path}: differs or links to {copy}')
        else:
            mode = 'L' if pixels.ndim == 2 else 'RGB'
            if self.writing:
                save_verified_patch(path, pixels, mode, pixels.shape[1::-1])
            else:
                actual = read_raster(path, mode, pixels.shape[:2])
                check(np.array_equal(pixels, actual), f'{path}: pixels differ from {source}')
            checksum = digest(path)
        self.files.append(dict(path=rel, sha256=checksum, source=source,
                               dtype=str(pixels.dtype) if pixels is not None else '',
                               shape='x'.join(map(str, pixels.shape)) if pixels is not None else '',
                               details=json.dumps(details or {}, allow_nan=False)))

    def preview(self, split, stem, image, rgb, *, boundary=False):
        if self.inspect or split in self.previews:
            return
        h, w = rgb.shape[:2]
        y, x = h//2, w//2
        if boundary:
            edges = np.any(rgb[:, 1:] != rgb[:, :-1], axis=-1)
            if not edges.any():
                return
            y, x = np.unravel_index(edges.argmax(), edges.shape)
        x, y = max(0, min(x-128, w-256)), max(0, min(y-128, h-256))
        panel = np.concatenate([a[y:y+256, x:x+256] for a in (image, rgb)], axis=1)
        path = self.destination(f'metadata/previews/{split}_{stem}_{x}_{y}.png')
        if self.writing:
            Image.fromarray(panel).save(path)
        check(np.array_equal(read_raster(path, 'RGB'), panel), f'Preview changed: {path}')
        self.previews.add(split)

    def patch(self, row, labels, unique_counts):
        split = row['split']
        row.update(dataset=self.cfg['dataset_name'], domain=self.domain)
        self.rows.append(row)
        counts = histogram(labels)
        self.all_ignore[split] += int(not counts[self.lookup != self.cfg['ignore_index']].any())
        self.counts[split][0] += counts
        self.counts[split][1] += unique_counts

    def finish(self):
        cfg = self.cfg
        summary = dict(dataset=cfg['dataset_name'], domain=self.domain, sources=self.sources,
                       gt_variant=cfg['gt_variant'], gt_variant_source=cfg.get('gt_variant_source', 'input'),
                       has_gt=True, source_labels=cfg['source_labels'], classes=cfg['classes'], palette=cfg['palette'],
                       label_remap=cfg['loader']['label_remap'], ignore_index=cfg['ignore_index'],
                       views={v: c['channel_order'] for v, c in self.configs.items()},
                       review=self.review, splits={})
        stats = []
        for split in SPLITS:
            rows = [row for row in self.rows if row['split'] == split]
            stems = sorted(Path(row['filename']).stem for row in rows)
            tiles = self.splits[split]
            check(stems and len(stems) == len(set(stems)) and {r['tile_id'] for r in rows} == set(tiles),
                  f'{self.domain}/{split}: split or duplicate mismatch')
            patch, tile = self.counts[split]
            check(sum(t['width']*t['height'] for t in self.tiles if t['split'] == split) == tile.sum(),
                  f'{self.domain}/{split}: incomplete coverage')
            valid = self.lookup != cfg['ignore_index']
            check(tile[valid].sum() > 0, f'{self.domain}/{split}: all Ignore after mapping and deduplication')
            support = [int(tile[self.lookup == idx].sum()) for idx in range(cfg['num_classes'])]
            summary['splits'][split] = dict(tile_count=len(tiles), patch_count=len(rows),
                                            all_ignore_patches=self.all_ignore[split], class_pixels=support,
                                            patch_valid_pixels=int(patch[valid].sum()),
                                            tile_valid_pixels=int(tile[valid].sum()))
            for idx in self.colors:
                stats.append(dict(split=split, physical_id=idx, effective_id=int(self.lookup[idx]),
                                  patch_pixels=int(patch[idx]), tile_pixels=int(tile[idx])))
            if not self.inspect:
                self.metadata(f'{split}.txt', ''.join(s+'\n' for s in stems))
        print(self.domain, summary['splits'], 'review flags:', len(self.review), flush=True)
        if self.inspect:
            return
        self.metadata(cfg['split_manifest'], dict(dataset=cfg['dataset_name'], domain=self.domain,
                      seed=cfg.get('split_seed'), splits=self.splits))
        for name, rows in [('tile_manifest', self.tiles), ('patch_metadata', self.rows),
                           ('class_statistics', stats), ('files', self.files)]:
            self.metadata(f'metadata/{name}.csv', rows)
        for view, config in self.configs.items():
            self.metadata(f'metadata/{view}.json', config)
            images = list(train_images(config, self.root))
            expected = {Path(r['filename']).stem for r in self.rows if r['split'] == 'train'}
            check({i['sample_id'] for i in images} == expected, f'{self.domain}/{view}: train inventory differs')
            self.metadata(f'metadata/train_images_{view}.jsonl', ''.join(json.dumps(x)+'\n' for x in images))
        summary['manifest_sha256'] = dict(self.hashes)
        self.metadata('metadata/dataset_summary.json', summary)
        delta = inventory(self.root) ^ self.paths
        check(not delta, f'{self.root}: unexpected/missing files {sorted(delta)[:10]}')
        print(self.domain, 'verified files per modality/split:',
              dict(Counter('/'.join(f['path'].split('/')[:2]) for f in self.files)), flush=True)
        verify_views(self.root, {v: json.loads((self.root / 'metadata' / f'{v}.json').read_text(encoding='utf-8'))
                                 for v in self.configs})


def read_reference(path, mode):
    expected_format = 'PNG' if Path(path).suffix.lower() == '.png' else 'TIFF'
    with Image.open(path) as raster:
        check((raster.mode, raster.format) == (mode, expected_format), f'Unexpected format or mode: {path}')
        return np.array(raster)


def verify_sample(sample, config, root):
    meta = sample['meta']
    image = read_reference(meta['image_path'], 'RGB')
    label = read_reference(meta['label_path'], 'L')
    height, width = meta['patch_shape'].tolist()
    check(image.shape == (height, width, 3) and label.shape == (height, width), 'Invalid patch dimensions')
    check(image.dtype == label.dtype == np.uint8, 'Expected uint8 source patches')
    source_colors = label_colors(config.get('source_labels', config))
    source_rgb = colorize_labels(label, source_colors, meta['label_path'])
    if config.get('ann_dir_rgb') is not None:
        rgb_path = root / config['ann_dir_rgb'] / meta['split'] / Path(meta['label_path']).name
        if config.get('export_rgb_gt') or rgb_path.is_file():
            np.testing.assert_array_equal(read_reference(rgb_path, 'RGB'), source_rgb, err_msg=str(rgb_path))
    # Compare against the original labels for each substitution, including when IDs are swapped.
    supervision = label.copy()
    for source_id, target_id in config['loader'].get('label_remap', {}).items():
        supervision[label == int(source_id)] = target_id
    target_ids = set(range(config['num_classes'])) | {config['ignore_index']}
    check(set(np.unique(supervision).tolist()) <= target_ids, 'Invalid remapped label IDs')
    if 'window' in meta:
        x1, y1, x2, y2 = meta['window'].tolist()
        tile_h, tile_w = meta['tile_shape'].tolist()
        check(0 <= x1 < x2 <= tile_w and 0 <= y1 < y2 <= tile_h and (y2 - y1, x2 - x1) == (height, width),
                'Invalid original window coordinates')
    normalization = config['loader']['normalization']
    settings = config['loader'][meta['split']]
    photometric = settings.get('photometric', {})
    scales = settings.get('scale_factors', ())
    augmentation = meta.get('augmentation')
    uses_augmentation = bool(scales or settings.get('cat_max_ratio', 1) < 1
                             or settings.get('rotate90_prob', 0) or photometric.get('prob', 0))
    check((augmentation is not None) == uses_augmentation, 'Missing or unexpected augmentation parameters')
    reference_image, reference_label = image, supervision
    if augmentation is not None:
        check(meta['split'] == 'train', 'Evaluation used train-only augmentation')
        scale = augmentation['scale_factor']
        check(scale in (scales or (1.0,)), 'Unexpected scale factor')
        scaled_h, scaled_w = max(1, round(height * scale)), max(1, round(width * scale))
        check(augmentation['scaled_shape'].tolist() == [scaled_h, scaled_w], 'Invalid scaled dimensions')
        check(augmentation['crop_space'] == ('scaled_padded_patch' if scales else 'original_patch'),
                'Invalid crop coordinate space')
        if (scaled_h, scaled_w) != (height, width):
            size = (scaled_w, scaled_h)
            reference_image = np.array(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))
            reference_label = np.array(Image.fromarray(supervision).resize(size, Image.Resampling.NEAREST))
        pad_h, pad_w = augmentation['pad_bottom_right'].tolist()
        if scales:
            crop_h, crop_w = settings['crop_size']
            expected_padding = (max(0, crop_h - scaled_h), max(0, crop_w - scaled_w))
        else:
            expected_padding = (0, 0)
        check((pad_h, pad_w) == expected_padding, 'Invalid crop padding')
        if pad_h or pad_w:
            mean_pixels = np.asarray(normalization['mean'], dtype=np.float32) * normalization['pixel_scale']
            fill = np.rint(np.clip(mean_pixels, 0, 255)).astype(np.uint8)
            reference_image = np.stack([
                np.pad(band, ((0, pad_h), (0, pad_w)), constant_values=color)
                for band, color in zip(reference_image.transpose(2, 0, 1), fill)
            ], axis=-1)
            reference_label = np.pad(reference_label, ((0, pad_h), (0, pad_w)), constant_values=config['ignore_index'])
    x1, y1, x2, y2 = meta['crop_bbox'].tolist()
    crop_height, crop_width = reference_label.shape
    check(0 <= x1 < x2 <= crop_width and 0 <= y1 < y2 <= crop_height, 'Invalid online crop coordinates')
    if meta['spatial_mode'] == 'random_crop':
        check([y2 - y1, x2 - x1] == list(settings['crop_size']), 'Unexpected online crop dimensions')
    reference_image, reference_label = reference_image[y1:y2, x1:x2], reference_label[y1:y2, x1:x2]
    out_h, out_w = meta['input_shape'].tolist()
    if meta['spatial_mode'] == 'resize':
        reference_image = np.array(Image.fromarray(reference_image).resize((out_w, out_h), Image.Resampling.BILINEAR))
        reference_label = np.array(Image.fromarray(reference_label).resize((out_w, out_h), Image.Resampling.NEAREST))
        if meta['split'] != 'train':
            np.testing.assert_array_equal(sample['original_label'].numpy(), supervision)
    if meta['horizontal_flip']:
        reference_image, reference_label = np.flip(reference_image, axis=1), np.flip(reference_label, axis=1)
    if meta['vertical_flip']:
        reference_image, reference_label = np.flip(reference_image, axis=0), np.flip(reference_label, axis=0)

    if augmentation is not None:
        angle = augmentation['rotation_degrees']
        check(angle == 0 or (settings.get('rotate90_prob', 0) > 0 and angle in (90, 180, 270)),
                'Invalid rotation angle')
        if angle:
            check(reference_label.shape[0] == reference_label.shape[1], 'Rotation requires a square output')
            reference_image = np.rot90(reference_image, angle // 90)
            reference_label = np.rot90(reference_label, angle // 90)
        contrast, brightness = augmentation['contrast_factor'], augmentation['brightness_factor']
        if augmentation['photometric_applied']:
            limit = photometric.get('contrast_limit', 0)
            check(photometric.get('prob', 0) > 0 and 1 - limit <= contrast <= 1 + limit
                    and abs(brightness) <= photometric.get('brightness_limit', 0), 'Invalid photometric coefficients')
            pixels = reference_image.astype(np.float32) * contrast + brightness * 255.0
            pixels = np.minimum(np.maximum(pixels, 0), 255)
            reference_image = np.round(pixels).astype(np.uint8)
        else:
            check((contrast, brightness) == (1.0, 0.0), 'Unexpected inactive photometric coefficients')
    normalized = (reference_image.astype(np.float64) / normalization['pixel_scale']
                  - normalization['mean']) / normalization['std']
    np.testing.assert_allclose(sample['image'].numpy(), normalized.transpose(2, 0, 1), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(sample['label'].numpy(), reference_label)
    indices = set(np.unique(reference_label).tolist())
    check(indices <= target_ids, 'Invalid transformed label IDs')
    ignore_pixels = int(np.count_nonzero(reference_label == config['ignore_index']))
    check(meta['ignore_pixels'] == ignore_pixels and meta['all_ignore'] == (ignore_pixels == reference_label.size),
            'Ignore counts disagree with the transformed supervision')
    check(sample['image'].dtype == torch.float32 and sample['label'].dtype == torch.int64
            and sample['image'].shape == (3, out_h, out_w) and sample['label'].shape == (out_h, out_w)
            and torch.isfinite(sample['image']).all().item(), 'Invalid sample tensors')
    if meta['split'] != 'train':
        check(not meta['horizontal_flip'] and not meta['vertical_flip'] and meta['spatial_mode'] != 'random_crop',
                'Evaluation used a random transform')
    stats = {'filename': meta['filename'], 'image_shape': list(sample['image'].shape),
             'label_shape': list(sample['label'].shape), 'label_ids': sorted(indices), 'ignore_pixels': ignore_pixels,
             'patch_shape': meta['patch_shape'].tolist(), 'crop_bbox': meta['crop_bbox'].tolist(),
             'horizontal_flip': meta['horizontal_flip'],
             'vertical_flip': meta['vertical_flip']}
    if 'tile_id' in meta:
        stats.update(tile_id=meta['tile_id'], tile_shape=meta['tile_shape'].tolist(), window=meta['window'].tolist())
    if augmentation is not None:
        stats['augmentation'] = {key: value.tolist() if torch.is_tensor(value) else value
                                 for key, value in augmentation.items()}
    return stats, (image, source_rgb, reference_image, reference_label)


def save_preview(path, originals_and_transformed, config):
    image, original_rgb, transformed_image, transformed_label = originals_and_transformed
    transformed_rgb = colorize_labels(transformed_label, label_colors(config), 'preview transformed index mask')
    canvas = Image.new('RGB', (1024, 1072), '#181818')
    draw = ImageDraw.Draw(canvas)
    view = config.get('view', 'irrg').upper()
    for slot, (array, title) in enumerate(zip((image, original_rgb, transformed_image, transformed_rgb),
                                               (f'Original {view}', 'Original RGB GT', f'Model input {view}', 'Model input RGB GT'))):
        x, y = (slot % 2) * 512, (slot // 2) * 536
        panel = Image.fromarray(array)
        panel.thumbnail((512, 512), Image.Resampling.NEAREST)
        draw.text((x + 6, y + 5), title, fill='white')
        canvas.paste(panel, (x, y + 24))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        canvas.save(stream, format='PNG')


def verify_batch(dataset, batch_size, workers, seed):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=dataset.split == 'train', num_workers=workers,
                        generator=torch.Generator().manual_seed(seed))
    batch = next(iter(loader))
    image, meta = batch['image'], batch['meta']
    n, channels, height, width = image.shape
    check(channels == 3 and image.device.type == 'cpu' and image.dtype == torch.float32
            and torch.isfinite(image).all().item(), 'Invalid CPU image batch')
    check(len(meta['filename']) == n and meta['input_shape'].tolist() == [[height, width]] * n
            and meta['crop_bbox'].shape == (n, 4) and meta['patch_shape'].shape == (n, 2), 'Invalid collated metadata')
    if dataset.patch_metadata:
        check(meta['window'].shape == (n, 4) and meta['tile_shape'].shape == (n, 2)
                and len(meta['tile_id']) == n, 'Invalid collated tile metadata')
    if dataset.split != 'train':
        check(list(meta['filename']) == [dataset.images[key].name for key in dataset.stems[:n]],
                'Unexpected evaluation batch order')
    result = {'image_shape': list(image.shape), 'image_dtype': str(image.dtype)}
    if dataset.labels is None:
        check('label' not in batch and 'original_label' not in batch and 'label_path' not in meta,
                'Image-only batch includes supervision fields')
    else:
        label = batch['label']
        check(label.dtype == torch.int64 and label.device.type == 'cpu' and label.shape == (n, height, width),
                'Invalid CPU label batch')
        check((((label >= 0) & (label < dataset.num_classes)) | (label == dataset.ignore_index)).all().item(),
                'Unexpected label ID in batch')
        result.update(label_shape=list(label.shape), label_dtype=str(label.dtype))
    return result


def audit_product(root, mount):
    """Restrict dataset file access to one published domain in this standalone process."""
    check(mount in root.parents, 'Expected product under the audited datasets mount')
    counts = {}

    def audit(event, args):
        if event not in ('open', 'os.listdir', 'os.scandir') or not isinstance(args[0], str):
            return
        path = Path(args[0]).resolve()
        if path == mount or mount in path.parents:
            check(path == root or root in path.parents, f'Access outside product: {path}')
            if event == 'open':
                # pathlib on Python 3.8 also dispatches os.open with mode=None.
                writes = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC | os.O_CREAT
                check(not (args[2] & writes), f'Expected read-only access: {path}')
            role = path.relative_to(root).parts
            key = role[0] if role else '.'
            counts[key] = counts.get(key, 0) + 1
        elif path.suffix.lower() in ('.zip', '.tif', '.tiff', '.csv', '.jsonl'):
            raise ValueError(f'External dataset file: {path}')

    sys.addaudithook(audit)
    return counts
