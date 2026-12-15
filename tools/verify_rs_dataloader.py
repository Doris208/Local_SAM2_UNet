"""Validate the prepared segmentation dataset and native DataLoader on CPU."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import build_dataset
from datasets.rs_views import train_images
from tools.prepare_vaihingen import colorize_labels, label_colors


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_reference(path, mode):
    expected_format = 'PNG' if Path(path).suffix.lower() == '.png' else 'TIFF'
    with Image.open(path) as raster:
        require((raster.mode, raster.format) == (mode, expected_format), f'Unexpected format or mode: {path}')
        return np.array(raster)


def verify_sample(sample, config, root):
    meta = sample['meta']
    image = read_reference(meta['image_path'], 'RGB')
    label = read_reference(meta['label_path'], 'L')
    height, width = meta['patch_shape'].tolist()
    require(image.shape == (height, width, 3) and label.shape == (height, width), 'Invalid patch dimensions')
    require(image.dtype == label.dtype == np.uint8, 'Expected uint8 source patches')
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
    require(set(np.unique(supervision).tolist()) <= target_ids, 'Invalid remapped label IDs')
    if 'window' in meta:
        x1, y1, x2, y2 = meta['window'].tolist()
        tile_h, tile_w = meta['tile_shape'].tolist()
        require(0 <= x1 < x2 <= tile_w and 0 <= y1 < y2 <= tile_h and (y2 - y1, x2 - x1) == (height, width),
                'Invalid original window coordinates')
    normalization = config['loader']['normalization']
    settings = config['loader'][meta['split']]
    photometric = settings.get('photometric', {})
    scales = settings.get('scale_factors', ())
    augmentation = meta.get('augmentation')
    uses_augmentation = bool(scales or settings.get('cat_max_ratio', 1) < 1
                             or settings.get('rotate90_prob', 0) or photometric.get('prob', 0))
    require((augmentation is not None) == uses_augmentation, 'Missing or unexpected augmentation parameters')
    reference_image, reference_label = image, supervision
    if augmentation is not None:
        require(meta['split'] == 'train', 'Evaluation used train-only augmentation')
        scale = augmentation['scale_factor']
        require(scale in (scales or (1.0,)), 'Unexpected scale factor')
        scaled_h, scaled_w = max(1, round(height * scale)), max(1, round(width * scale))
        require(augmentation['scaled_shape'].tolist() == [scaled_h, scaled_w], 'Invalid scaled dimensions')
        require(augmentation['crop_space'] == ('scaled_padded_patch' if scales else 'original_patch'),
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
        require((pad_h, pad_w) == expected_padding, 'Invalid crop padding')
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
    require(0 <= x1 < x2 <= crop_width and 0 <= y1 < y2 <= crop_height, 'Invalid online crop coordinates')
    if meta['spatial_mode'] == 'random_crop':
        require([y2 - y1, x2 - x1] == list(settings['crop_size']), 'Unexpected online crop dimensions')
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
        require(angle == 0 or (settings.get('rotate90_prob', 0) > 0 and angle in (90, 180, 270)),
                'Invalid rotation angle')
        if angle:
            require(reference_label.shape[0] == reference_label.shape[1], 'Rotation requires a square output')
            reference_image = np.rot90(reference_image, angle // 90)
            reference_label = np.rot90(reference_label, angle // 90)
        contrast, brightness = augmentation['contrast_factor'], augmentation['brightness_factor']
        if augmentation['photometric_applied']:
            limit = photometric.get('contrast_limit', 0)
            require(photometric.get('prob', 0) > 0 and 1 - limit <= contrast <= 1 + limit
                    and abs(brightness) <= photometric.get('brightness_limit', 0), 'Invalid photometric coefficients')
            pixels = reference_image.astype(np.float32) * contrast + brightness * 255.0
            pixels = np.minimum(np.maximum(pixels, 0), 255)
            reference_image = np.round(pixels).astype(np.uint8)
        else:
            require((contrast, brightness) == (1.0, 0.0), 'Unexpected inactive photometric coefficients')
    normalized = (reference_image.astype(np.float64) / normalization['pixel_scale']
                  - normalization['mean']) / normalization['std']
    np.testing.assert_allclose(sample['image'].numpy(), normalized.transpose(2, 0, 1), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(sample['label'].numpy(), reference_label)
    indices = set(np.unique(reference_label).tolist())
    require(indices <= target_ids, 'Invalid transformed label IDs')
    ignore_pixels = int(np.count_nonzero(reference_label == config['ignore_index']))
    require(meta['ignore_pixels'] == ignore_pixels and meta['all_ignore'] == (ignore_pixels == reference_label.size),
            'Ignore counts disagree with the transformed supervision')
    require(sample['image'].dtype == torch.float32 and sample['label'].dtype == torch.int64
            and sample['image'].shape == (3, out_h, out_w) and sample['label'].shape == (out_h, out_w)
            and torch.isfinite(sample['image']).all().item(), 'Invalid sample tensors')
    if meta['split'] != 'train':
        require(not meta['horizontal_flip'] and not meta['vertical_flip'] and meta['spatial_mode'] != 'random_crop',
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
    require(channels == 3 and image.device.type == 'cpu' and image.dtype == torch.float32
            and torch.isfinite(image).all().item(), 'Invalid CPU image batch')
    require(len(meta['filename']) == n and meta['input_shape'].tolist() == [[height, width]] * n
            and meta['crop_bbox'].shape == (n, 4) and meta['patch_shape'].shape == (n, 2), 'Invalid collated metadata')
    if dataset.patch_metadata:
        require(meta['window'].shape == (n, 4) and meta['tile_shape'].shape == (n, 2)
                and len(meta['tile_id']) == n, 'Invalid collated tile metadata')
    if dataset.split != 'train':
        require(list(meta['filename']) == [dataset.images[key].name for key in dataset.stems[:n]],
                'Unexpected evaluation batch order')
    result = {'image_shape': list(image.shape), 'image_dtype': str(image.dtype)}
    if dataset.labels is None:
        require('label' not in batch and 'original_label' not in batch and 'label_path' not in meta,
                'Image-only batch includes supervision fields')
    else:
        label = batch['label']
        require(label.dtype == torch.int64 and label.device.type == 'cpu' and label.shape == (n, height, width),
                'Invalid CPU label batch')
        require((((label >= 0) & (label < dataset.num_classes)) | (label == dataset.ignore_index)).all().item(),
                'Unexpected label ID in batch')
        result.update(label_shape=list(label.shape), label_dtype=str(label.dtype))
    return result


def audit_product(root, mount):
    """Restrict dataset file access to one published domain in this standalone process."""
    require(mount in root.parents, 'Expected product under the audited datasets mount')
    counts = {}

    def audit(event, args):
        if event not in ('open', 'os.listdir', 'os.scandir') or not isinstance(args[0], str):
            return
        path = Path(args[0]).resolve()
        if path == mount or mount in path.parents:
            require(path == root or root in path.parents, f'Access outside product: {path}')
            if event == 'open':
                # pathlib on Python 3.8 also dispatches os.open with mode=None.
                writes = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC | os.O_CREAT
                require(not (args[2] & writes), f'Expected read-only access: {path}')
            role = path.relative_to(root).parts
            key = role[0] if role else '.'
            counts[key] = counts.get(key, 0) + 1
        elif path.suffix.lower() in ('.zip', '.tif', '.tiff', '.csv', '.jsonl'):
            raise ValueError(f'External dataset file: {path}')

    sys.addaudithook(audit)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-config', type=Path, default=PROJECT_ROOT / 'configs/datasets/vaihingen.json')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--audit-datasets-root', type=Path, help='audit a local product with zero workers')
    parser.add_argument('--check-train-images', action='store_true', help='derive a train inventory from images alone')
    parser.add_argument('--split', choices=('all', 'train', 'val', 'test'), default='all')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--report', type=Path, help='write a new JSON report')
    parser.add_argument('--preview', type=Path, help='write one representative PNG preview outside the data root')
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('batch size must be positive and num-workers must be nonnegative')

    if args.audit_datasets_root:
        require(args.data_root and not args.num_workers, 'Audit requires explicit data root and zero workers')
        audit = audit_product(args.data_root.resolve(), args.audit_datasets_root.resolve())
    config = json.loads(args.dataset_config.read_text(encoding='utf-8'))
    root = Path(config['data_root'] if args.data_root is None else args.data_root).resolve()
    for path in (args.report, args.preview):
        if path is not None:
            if path.exists():
                parser.error(f'output already exists: {path}')
            if root in path.resolve().parents:
                parser.error(f'output must be outside the prepared dataset: {path}')

    random.seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    selected = ('train', 'val', 'test') if args.split == 'all' else (args.split,)
    results = {}
    preview_written = False
    for split in selected:
        dataset = build_dataset(config, split=split, data_root=root)
        if split == 'train' and args.check_train_images:
            records = list(train_images(config, root))
            images = {r['sample_id'].casefold() for r in records}
            require(images == set(dataset.stems), 'Image-only train inventory differs from supervised samples')
            if args.audit_datasets_root:
                manifest = root / config['metadata_dir'] / f"train_images_{config['view']}.jsonl"
                require(records == [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()],
                        'Published image-only index differs from Train images')
        samples = []
        for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
            sample = dataset[index]
            stats, arrays = verify_sample(sample, config, root)
            samples.append(stats)
            if split != 'train':
                repeated = dataset[index]
                require(torch.equal(sample['image'], repeated['image']) and torch.equal(sample['label'], repeated['label']),
                        f'{split}: repeated sample changed')
            if args.preview and not preview_written:
                save_preview(args.preview, arrays, config)
                preview_written = True
        result = {'samples': len(dataset), 'tile_ids': sorted({r['tile_id'] for r in dataset.patch_metadata.values()}),
                  'representative_samples': samples,
                  'batch': verify_batch(dataset, args.batch_size, args.num_workers, args.seed)}
        if split != 'train':
            images_only = build_dataset(config, split=split, data_root=root, with_labels=False)
            result['image_only_batch'] = verify_batch(images_only, args.batch_size, args.num_workers, args.seed)
        results[split] = result

    report = {'device': 'cpu', 'torch_version': str(torch.__version__), 'data_root': str(root),
              'dataset_name': config['dataset_name'], 'num_classes': config['num_classes'],
              'ignore_index': config['ignore_index'], 'channel_order': config['channel_order'],
              'formats': {'image_suffix': config['image_suffix'], 'label_suffix': config['label_suffix']},
              'batch_size': args.batch_size, 'num_workers': args.num_workers, 'seed': args.seed,
              'total_samples': sum(result['samples'] for result in results.values()), 'splits': results}
    if args.audit_datasets_root:
        require(all(audit.get(k) for k in ('metadata', config['img_dir'], 'ann_dir', 'ann_dir_rgb')),
                'Incomplete product access audit')
        report.update(product_access=audit, train_images=len(records) if args.check_train_images and 'train' in selected else None)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(serialized + '\n')
    print(serialized)


if __name__ == '__main__':
    main()
