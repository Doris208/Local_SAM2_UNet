"""Prepare and verify the 33-tile Vaihingen COMPLETE dataset with Pillow and NumPy."""

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw


CONFIG_PATH = Path(__file__).resolve().parents[1] / 'configs' / 'datasets' / 'vaihingen.json'
SPLITS = ('train', 'val', 'test')
RASTER_FORMATS = {'.tif': 'TIFF', '.tiff': 'TIFF', '.png': 'PNG'}
AREA_PATTERN = re.compile(r'(?<![a-z0-9])area[-_ ]?([0-9]+)(?![a-z0-9])', re.IGNORECASE)


def parse_tile_id(filename):
    stem = PurePosixPath(filename.replace('\\', '/')).stem
    matches = AREA_PATTERN.findall(stem)
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one area ID in {filename!r}')
    return int(matches[0])


def raster_suffix(filename):
    return PurePosixPath(filename.replace('\\', '/')).suffix.lower()


def index_archive(archive, *, images):
    entries = [(info, PurePosixPath(info.filename.replace('\\', '/')))
               for info in archive.infolist() if not info.is_dir()]
    rasters = [(info, path) for info, path in entries if path.suffix.lower() in RASTER_FORMATS]
    selected = rasters
    if images:
        selected = [(info, path) for info, path in rasters if 'top' in (part.lower() for part in path.parent.parts)]
        if not selected:
            selected = [(info, path) for info, path in rasters
                        if re.match(r'^top[-_]', path.name, re.IGNORECASE)
                        and not any(part.lower().startswith(('gt', 'ground_truth', 'label', 'dsm', 'ndsm'))
                                    for part in path.parent.parts)]
    candidates = defaultdict(list)
    unparsed = []
    for info, _ in selected:
        try:
            candidates[parse_tile_id(info.filename)].append(info)
        except ValueError:
            unparsed.append(info.filename)
    inventory = {
        'filename': Path(archive.filename).name if archive.filename else '<in-memory ZIP>',
        'crc_verified': True,
        'raster_members_by_directory': dict(sorted(Counter(str(path.parent) for _, path in rasters).items())),
        'selected_raster_count': len(selected),
        'unparsed_candidates': unparsed,
        'duplicate_member_names': sorted(name for name, count in
                                         Counter(info.filename for info, _ in entries).items() if count > 1),
        'duplicate_tile_candidates': {
            tile_id: [info.filename for info in infos] for tile_id, infos in sorted(candidates.items())
            if len(infos) > 1
        },
    }
    return candidates, inventory


def match_archives(image_archive, label_archive, expected_count):
    for archive in (image_archive, label_archive):
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f'CRC check failed in {archive.filename}: {bad_member}')
    images, image_inventory = index_archive(image_archive, images=True)
    labels, label_inventory = index_archive(label_archive, images=False)
    diagnostics = {
        'image_zip': image_inventory,
        'label_zip': label_inventory,
        'matched_tile_count': sum(len(images[tile_id]) == len(labels[tile_id]) == 1
                                  for tile_id in images.keys() & labels.keys()),
        'missing_image_tile_ids': sorted(labels.keys() - images.keys()),
        'missing_label_tile_ids': sorted(images.keys() - labels.keys()),
    }
    if (diagnostics['matched_tile_count'] != expected_count or diagnostics['missing_image_tile_ids']
            or diagnostics['missing_label_tile_ids'] or any(
                inventory[key] for inventory in (image_inventory, label_inventory)
                for key in ('unparsed_candidates', 'duplicate_member_names', 'duplicate_tile_candidates'))):
        diagnostics['image_tile_ids'] = sorted(images)
        diagnostics['label_tile_ids'] = sorted(labels)
        raise ValueError(f'Expected {expected_count} unique image/COMPLETE GT pairs. '
                         f'Archive inventory:\n{json.dumps(diagnostics, indent=2)}')
    pairs = {tile_id: (images[tile_id][0], labels[tile_id][0]) for tile_id in sorted(images)}
    return pairs, diagnostics


def read_rgb_raster(archive, info):
    expected_format = RASTER_FORMATS[raster_suffix(info.filename)]
    with archive.open(info) as stream:
        if expected_format == 'PNG':
            # Pillow can decode 16-bit RGB PNGs to 8-bit. Check the IHDR before decoding.
            stream.seek(24)
            png_bit_depth = stream.read(1)
            stream.seek(0)
        with Image.open(stream) as image:
            if image.format != expected_format:
                raise ValueError(f'{info.filename}: expected {expected_format}, got {image.format}')
            if image.mode != 'RGB' or image.n_frames != 1:
                raise ValueError(f'{info.filename}: expected single-frame RGB, got {image.mode}/{image.n_frames}')
            if image.format == 'TIFF':
                bits = image.tag_v2.get(258)
                samples = image.tag_v2.get(339, (1,))
                orientation = image.tag_v2.get(274, 1)
                if bits != (8, 8, 8) or any(sample != 1 for sample in samples) or orientation != 1:
                    raise ValueError(f'{info.filename}: expected uint8 TIFF in top-left orientation, '
                                     f'BitsPerSample={bits}, SampleFormat={samples}, orientation={orientation}')
            elif png_bit_depth != b'\x08':
                raise ValueError(f'{info.filename}: expected 8-bit RGB PNG')
            return np.array(image)


def encode_labels(rgb, colors, source):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'{source}: expected HxWx3 uint8 labels, got {rgb.shape}/{rgb.dtype}')
    # Pack each byte into a separate field, so an exact RGB match cannot collide.
    packed = (np.left_shift(rgb[..., 0], 16, dtype=np.uint32)
              | np.left_shift(rgb[..., 1], 8, dtype=np.uint32) | rgb[..., 2])
    labels = np.full(rgb.shape[:2], 254, dtype=np.uint8)
    for class_id, (r, g, b) in colors.items():
        labels[packed == ((r << 16) | (g << 8) | b)] = class_id
    unknown = labels == 254
    if unknown.any():
        values, counts = np.unique(packed[unknown], return_counts=True)
        details = ', '.join(f'({value >> 16}, {(value >> 8) & 255}, {value & 255}): {count}'
                            for value, count in zip(values.tolist(), counts.tolist()))
        raise ValueError(f'{source}: unknown RGB colors (pixel counts): {details}')
    return labels


def label_colors(config):
    colors = dict(enumerate(config['palette']))
    colors[config['ignore_index']] = config['ignore_color']
    return colors


def colorize_labels(labels, colors, source):
    if labels.dtype != np.uint8 or labels.ndim != 2:
        raise ValueError(f'{source}: expected a single-channel uint8 class mask')
    valid = np.zeros(256, dtype=bool)
    palette = np.zeros((256, 3), dtype=np.uint8)
    valid[list(colors)] = True
    palette[list(colors)] = list(colors.values())
    unknown = ~valid[labels]
    if unknown.any():
        raise ValueError(f'{source}: unexpected class IDs {np.unique(labels[unknown]).tolist()}')
    return palette[labels]


def validate_split_manifest(manifest, tile_ids, counts, seed):
    if (not isinstance(manifest, dict) or manifest.get('dataset_name') != 'vaihingen'
            or manifest.get('split_seed') != seed):
        raise ValueError('Split manifest dataset or seed does not match the requested protocol')
    groups = manifest.get('splits')
    if not isinstance(groups, dict) or set(groups) != set(SPLITS):
        raise ValueError('Split manifest must define train, val and test')
    listed = []
    for name in SPLITS:
        group = groups[name]
        if not isinstance(group, list) or len(group) != counts[name] or any(type(tile) is not int for tile in group):
            raise ValueError(f'Split manifest {name} must contain exactly {counts[name]} integer IDs')
        listed.extend(group)
    if sorted(listed) != sorted(tile_ids):
        raise ValueError('Split manifest must contain each matched tile exactly once')
    return groups


def build_split_manifest(tile_ids, config, manifest_path):
    counts, seed = config['split_counts'], config['split_seed']
    manifest = {'dataset_name': config['dataset_name'], 'split_seed': seed,
                'target_ratios': config['split_ratios'], 'tile_counts': counts,
                'splits': config['split_tile_ids']}
    fixed_splits = validate_split_manifest(manifest, tile_ids, counts, seed)
    if manifest_path is not None:
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        saved_splits = validate_split_manifest(saved, tile_ids, counts, seed)
        if any(sorted(saved_splits[split]) != sorted(fixed_splits[split]) for split in SPLITS):
            raise ValueError('Saved manifest differs from the fixed Vaihingen tile assignments')
    return manifest


def window_starts(length, clip, stride):
    if not 0 < stride <= clip:
        raise ValueError(f'Stride must be between 1 and the clip size ({clip})')
    if length < clip:
        raise ValueError(f'Tile dimension {length} is smaller than clip size {clip}')
    end = length - clip
    starts = list(range(0, end + 1, stride))
    if starts[-1] != end:
        starts.append(end)
    return starts


def patch_rows(tile_id, split, width, height, clip_size, stride, image_suffix, label_suffix):
    patch_width, patch_height = clip_size
    xs = window_starts(width, patch_width, stride)
    ys = window_starts(height, patch_height, stride)
    for row, y1 in enumerate(ys):
        for col, x1 in enumerate(xs):
            x2, y2 = x1 + patch_width, y1 + patch_height
            row_edge = row in (0, len(ys) - 1)
            col_edge = col in (0, len(xs) - 1)
            position = 'corner' if row_edge and col_edge else 'edge' if row_edge or col_edge else 'middle'
            stem = f'area{tile_id}_{x1}_{y1}_{x2}_{y2}'
            yield dict(tile_id=tile_id, split=split, row=row, col=col, x1=x1, y1=y1, x2=x2, y2=y2,
                       original_width=width, original_height=height, patch_width=patch_width,
                       patch_height=patch_height, filename=stem + image_suffix, label_filename=stem + label_suffix,
                       position_type=position)


def read_patch(path, mode, size):
    output_format = RASTER_FORMATS[path.suffix.lower()]
    with path.open('rb') as stream, closing(Image.open(stream)) as image:
        frames = getattr(image, 'n_frames', 1)
        if (image.format, image.mode, image.size, frames) != (output_format, mode, size, 1):
            raise ValueError(f'{path}: expected {output_format} {mode} {size}; '
                             f'got {image.format} {image.mode} {image.size} ({frames} frames)')
        if output_format == 'TIFF':
            bits = image.tag_v2.get(258)
            samples = image.tag_v2.get(339, (1,))
            if bits != (8,) * len(image.getbands()) or any(sample != 1 for sample in samples):
                raise ValueError(f'{path}: expected uint8 TIFF, got BitsPerSample={bits}, SampleFormat={samples}')
        pixels = np.asarray(image)
        if output_format == 'PNG':
            stream.seek(24)  # IHDR bit depth, before any Pillow mode expansion or down-conversion.
            if stream.read(1) != b'\x08':
                raise ValueError(f'{path}: expected an 8-bit PNG patch')
        return pixels


def save_verified_patch(path, pixels, mode, size):
    output_format = RASTER_FORMATS[path.suffix.lower()]
    options = {'compression': 'raw'} if output_format == 'TIFF' else {'compress_level': 1}
    Image.fromarray(pixels).save(path, format=output_format, **options)
    saved = read_patch(path, mode, size)
    if saved.dtype != pixels.dtype or not np.array_equal(saved, pixels):
        raise ValueError(f'{path}: saved dtype or pixels differ from the source window')
    return saved


def write_preview(path, image, labels, colors, title):
    width, height = image.size
    preview = Image.new('RGB', (2 * width, height + 28), '#181818')
    preview.paste(image, (0, 28))
    preview.paste(Image.fromarray(colorize_labels(np.asarray(labels), colors, title)), (width, 28))
    draw = ImageDraw.Draw(preview)
    draw.text((8, 8), f'{title} | IRRG (NIR, Red, Green)', fill='white')
    draw.text((width + 8, 8), 'COMPLETE GT | official RGB palette', fill='white')
    preview.save(path)


def process_tile(image_zip, label_zip, pair, tile_id, split, config, args, colors, output, preview):
    image_info, label_info = pair
    image_suffix = raster_suffix(image_info.filename)
    label_suffix = raster_suffix(label_info.filename)
    image = read_rgb_raster(image_zip, image_info)
    label_rgb = read_rgb_raster(label_zip, label_info)
    if image.shape != label_rgb.shape:
        raise ValueError(f'area{tile_id}: image {image.shape} and GT {label_rgb.shape} differ')
    labels = encode_labels(label_rgb, colors, f'area{tile_id}: {label_info.filename}')
    del label_rgb
    height, width = labels.shape
    try:
        rows = list(patch_rows(tile_id, split, width, height, args.clip_size, args.stride_size,
                               image_suffix, label_suffix))
    except ValueError as error:
        raise ValueError(f'area{tile_id}: {error}') from error
    coverage = np.zeros(labels.shape, dtype=bool)
    patch_counts = np.zeros(256, dtype=np.int64)
    tile_counts = np.bincount(labels.ravel(), minlength=256)
    source_ignore = config.get('source_labels', config)['ignore_index']
    if tile_counts[source_ignore] == labels.size:
        raise ValueError(f'area{tile_id}: COMPLETE GT has no valid class pixels')
    stems = set()
    for row in rows:
        x1, y1, x2, y2 = (row[key] for key in ('x1', 'y1', 'x2', 'y2'))
        stem = Path(row['filename']).stem
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                and (x2 - x1, y2 - y1) == tuple(args.clip_size)
                and stem not in stems and stem == Path(row['label_filename']).stem):
            raise ValueError(f'area{tile_id}: invalid or duplicate patch window {row}')
        stems.add(stem)
        window = np.s_[y1:y2, x1:x2]
        coverage[window] = True
        label_patch = labels[window]
        patch_counts += np.bincount(label_patch.ravel(), minlength=256)
        if output is not None:
            save_verified_patch(output / config['img_dir'] / split / row['filename'], image[window], 'RGB',
                                tuple(args.clip_size))
            save_verified_patch(output / config['ann_dir'] / split / row['label_filename'], label_patch, 'L',
                                tuple(args.clip_size))
    if not coverage.all():
        raise ValueError(f'area{tile_id}: windows leave uncovered pixels')
    if output is not None and preview:
        center = rows[len(rows) // 2]
        image_path = output / config['img_dir'] / split / center['filename']
        label_path = output / config['ann_dir'] / split / center['label_filename']
        with closing(Image.open(image_path)) as saved_image, closing(Image.open(label_path)) as saved_label:
            write_preview(output / config['metadata_dir'] / 'previews' / f'{split}_{image_path.stem}.png',
                          saved_image, saved_label, colors, f'{split} | {image_path.stem}')
    tile = dict(tile_id=tile_id, split=split, image_member=image_info.filename, label_member=label_info.filename,
                width=width, height=height, image_channels=image.shape[2], image_dtype=str(image.dtype),
                label_channels=3, label_dtype=str(labels.dtype), patch_count=len(rows),
                image_suffix=image_suffix, label_suffix=label_suffix)
    return tile, rows, tile_counts, patch_counts


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verify_patch_filenames(output, config, split, rows):
    for key, column in (('img_dir', 'filename'), ('ann_dir', 'label_filename')):
        directory = output / config[key] / split
        expected = {row[column] for row in rows}
        actual = {path.name for path in directory.iterdir() if path.is_file()}
        if actual != expected:
            raise ValueError(f'{directory}: filenames differ from patch metadata, '
                             f'missing={sorted(expected - actual)}, extra={sorted(actual - expected)}')


def export_rgb_gt(output, patches, config, colors, size):
    groups = {split: [] for split in SPLITS}
    stems = set()
    for row in patches:
        coords = '_'.join(str(int(row[key])) for key in ('x1', 'y1', 'x2', 'y2'))
        stem = f"area{int(row['tile_id'])}_{coords}"
        split = row['split']
        if split not in groups or stem in stems:
            raise ValueError(f'{stem}: invalid split or duplicate patch stem ({split})')
        for filename in (row['filename'], row['label_filename']):
            suffix = raster_suffix(filename)
            if suffix not in RASTER_FORMATS or filename != stem + suffix:
                raise ValueError(f'{filename}: expected patch stem {stem} with a supported suffix')
        stems.add(stem)
        groups[split].append(row)

    rgb_root = output / config['ann_dir_rgb']
    if rgb_root.is_symlink() or (rgb_root.exists() and not rgb_root.is_dir()):
        raise ValueError(f'Expected a regular RGB GT directory: {rgb_root}')
    if rgb_root.exists():
        unexpected = {path.name for path in rgb_root.iterdir()} - set(SPLITS)
        if unexpected:
            raise ValueError(f'{rgb_root}: unexpected entries {sorted(unexpected)}')
    pending = []
    with TemporaryDirectory(prefix='.rgb-gt-', dir=output) as temp:
        for split, rows in groups.items():
            if not rows:
                raise ValueError(f'{split}: missing patch metadata')
            verify_patch_filenames(output, config, split, rows)
            rgb_dir = rgb_root / split
            if rgb_dir.is_symlink() or (rgb_dir.exists() and not rgb_dir.is_dir()):
                raise ValueError(f'Expected a regular RGB GT directory: {rgb_dir}')
            existing = {path.name for path in rgb_dir.iterdir()} if rgb_dir.exists() else set()
            unexpected = existing - {row['label_filename'] for row in rows}
            if unexpected:
                raise ValueError(f'{rgb_dir}: unexpected existing RGB GT entries {sorted(unexpected)}')
            for row in rows:
                name = row['label_filename']
                label_path = output / config['ann_dir'] / split / name
                target = rgb_dir / name
                labels = read_patch(label_path, 'L', size)
                rgb = colorize_labels(labels, colors, label_path)
                if name in existing:
                    if target.is_symlink() or not target.is_file():
                        raise ValueError(f'Expected a regular RGB GT file: {target}')
                    saved = read_patch(target, 'RGB', size)
                else:
                    staged = Path(temp) / name
                    saved = save_verified_patch(staged, rgb, 'RGB', size)
                    pending.append((staged, target))
                if not np.array_equal(encode_labels(saved, colors, target), labels):
                    raise ValueError(f'{target}: RGB GT round trip differs from the index GT')
            print(f'{split}: verified {len(rows)} RGB GT ({len(rows) - len(existing)} new, '
                  f'{len(existing)} existing)', flush=True)
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish complete files without overwriting targets created by a concurrent run.
            if os.name == 'nt':
                staged.rename(target)
            else:
                target.hardlink_to(staged)
    return {'directory': config['ann_dir_rgb'], 'format_policy': config['rgb_gt_format'],
            'split_counts': {split: len(rows) for split, rows in groups.items()},
            'all_round_trips_verified': True}


def export_existing_rgb_gt(output, config):
    metadata = output / config['metadata_dir']
    with (metadata / 'patch_metadata.csv').open(encoding='utf-8', newline='') as stream:
        patches = list(csv.DictReader(stream))
    tile_ids = {int(row['tile_id']) for row in patches}
    manifest = build_split_manifest(tile_ids, config, output / config['split_manifest'])
    split_by_tile = {tile: split for split, tiles in manifest['splits'].items() for tile in tiles}
    if any(row['split'] != split_by_tile[int(row['tile_id'])] for row in patches):
        raise ValueError('Patch metadata assigns a tile outside its fixed split')

    summary_path = metadata / 'dataset_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    size = tuple(summary['clip_size'])
    counts = Counter(row['split'] for row in patches)
    if counts != {split: summary['splits'][split]['patch_count'] for split in SPLITS}:
        raise ValueError('Patch metadata counts differ from the existing dataset summary')
    if any((int(row['x2']) - int(row['x1']), int(row['y2']) - int(row['y1'])) != size for row in patches):
        raise ValueError('Patch metadata coordinates differ from the existing clip size')

    rgb_summary = export_rgb_gt(output, patches, config, label_colors(config.get('source_labels', config)), size)
    if summary.get('rgb_gt') != rgb_summary:
        summary['rgb_gt'] = rgb_summary
        with TemporaryDirectory(prefix='.rgb-summary-', dir=metadata) as temp:
            staged_summary = Path(temp) / summary_path.name
            write_json(staged_summary, summary)
            staged_summary.replace(summary_path)
    return rgb_summary


def prepare(image_zip, label_zip, pairs, inventory, config, args, output, started):
    manifest = build_split_manifest(pairs, config, args.split_manifest)

    source_labels = config.get('source_labels', config)
    classes = dict(enumerate(source_labels['classes']))
    colors = label_colors(source_labels)
    ignore = source_labels['ignore_index']
    classes[ignore] = 'ignore'
    tiles, patches, statistics = [], [], []
    split_summary = {}
    warnings = []
    if output is not None:
        metadata = output / config['metadata_dir']
        (metadata / 'previews').mkdir(parents=True)
    for split, tile_ids in manifest['splits'].items():
        if output is not None:
            for key in ('img_dir', 'ann_dir'):
                (output / config[key] / split).mkdir(parents=True)
        tile_pixels = np.zeros(256, dtype=np.int64)
        patch_pixels = np.zeros(256, dtype=np.int64)
        split_rows = []
        for index, tile_id in enumerate(tile_ids):
            tile, rows, tile_hist, patch_hist = process_tile(
                image_zip, label_zip, pairs[tile_id], tile_id, split, config, args, colors, output, index == 0)
            tiles.append(tile)
            split_rows.extend(rows)
            tile_pixels += tile_hist
            patch_pixels += patch_hist
            if (index + 1) % 5 == 0 or index + 1 == len(tile_ids):
                print(f'{split}: checked {index + 1}/{len(tile_ids)} tiles, {len(split_rows)} windows', flush=True)
        patches.extend(split_rows)
        if output is not None and not config['export_rgb_gt']:
            verify_patch_filenames(output, config, split, split_rows)
        for class_id, name in classes.items():
            statistics.append(dict(split=split, class_id=class_id, class_name=name,
                                   tile_pixels=int(tile_pixels[class_id]), patch_pixels=int(patch_pixels[class_id])))
            if split in ('val', 'test') and class_id != ignore and not tile_pixels[class_id]:
                warnings.append(f'{split}: class {class_id} ({name}) is absent')
        split_summary[split] = dict(tile_ids=tile_ids, tile_count=len(tile_ids), patch_count=len(split_rows),
                                    valid_tile_pixels=int(tile_pixels.sum() - tile_pixels[ignore]),
                                    ignore_tile_pixels=int(tile_pixels[ignore]),
                                    valid_patch_pixels=int(patch_pixels.sum() - patch_pixels[ignore]),
                                    ignore_patch_pixels=int(patch_pixels[ignore]))
    if len({Path(row['filename']).stem for row in patches}) != len(patches):
        raise ValueError('Patch stems must be unique across all splits')
    for warning in warnings:
        print(f'Warning: {warning}', flush=True)

    summary = {
        'archive_inventory': inventory,
        'raw_image_count': inventory['image_zip']['selected_raster_count'],
        'raw_label_count': inventory['label_zip']['selected_raster_count'],
        'labeled_tile_count': len(tiles),
        'unlabeled_tile_count': len(inventory['missing_label_tile_ids']),
        'dataset_name': config['dataset_name'],
        'split_seed': args.seed,
        'clip_size': args.clip_size,
        'stride_size': args.stride_size,
        'format_policy': config['format_policy'],
        'image_suffixes': sorted({tile['image_suffix'] for tile in tiles}),
        'label_suffixes': sorted({tile['label_suffix'] for tile in tiles}),
        'channel_order': config['channel_order'],
        'num_classes': len(source_labels['classes']),
        'classes': source_labels['classes'],
        'palette': source_labels['palette'],
        'ignore_index': ignore,
        'ignore_color': source_labels['ignore_color'],
        'reduce_zero_label': config['reduce_zero_label'],
        'splits': split_summary,
        'total_patch_count': len(patches) if output is not None else 0,
        'total_window_count': len(patches),
        'unknown_rgb_color_count': 0,
        'all_saved_patch_pixels_verified': output is not None,
        'warnings': warnings,
    }
    if output is not None:
        if config['export_rgb_gt']:
            summary['rgb_gt'] = export_rgb_gt(output, patches, config, colors, tuple(args.clip_size))
        write_json(output / config['split_manifest'], manifest)
        write_csv(metadata / 'tile_manifest.csv', sorted(tiles, key=lambda tile: tile['tile_id']))
        write_csv(metadata / 'patch_metadata.csv', patches)
        write_csv(metadata / 'class_statistics.csv', statistics)
        summary['elapsed_seconds'] = round(perf_counter() - started, 2)
        write_json(metadata / 'dataset_summary.json', summary)
    else:
        summary['elapsed_seconds'] = round(perf_counter() - started, 2)
    return summary


def parse_args(config):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-zip', type=Path, default=config['image_zip'])
    parser.add_argument('--label-zip', type=Path, default=config['label_zip'])
    parser.add_argument('--output-dir', type=Path, default=config['data_root'])
    parser.add_argument('--clip-size', metavar='PIXELS', type=int, nargs='+', default=config['clip_size'],
                        help='one square size or two values (width height)')
    parser.add_argument('--stride-size', type=int, default=config['stride_size'])
    parser.add_argument('--seed', type=int, default=config['split_seed'], help='seed of the fixed tile split')
    parser.add_argument('--split-manifest', type=Path, help='verify a saved manifest against the fixed tile split')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--inspect-only', action='store_true', help='verify raw data without writing output')
    modes.add_argument('--rgb-only', action='store_true', help='export RGB GT from prepared index masks without ZIPs')
    args = parser.parse_args()
    if len(args.clip_size) == 1:
        args.clip_size *= 2
    if len(args.clip_size) != 2 or not 0 < args.stride_size <= min(args.clip_size):
        parser.error('provide positive width and height, with 0 < stride-size <= min(width, height)')
    if args.seed != config['split_seed']:
        parser.error(f"the fixed Vaihingen split requires --seed {config['split_seed']}")
    return args


def require_empty_output(output):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f'Output must be absent or an empty directory: {output}')


def main():
    started = perf_counter()
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    args = parse_args(config)
    output = args.output_dir.absolute()
    try:
        if args.rgb_only:
            print(json.dumps(export_existing_rgb_gt(output, config), indent=2))
            return
        if not args.inspect_only:
            require_empty_output(output)
        with ZipFile(args.image_zip) as image_zip, ZipFile(args.label_zip) as label_zip:
            pairs, inventory = match_archives(image_zip, label_zip, sum(config['split_counts'].values()))
            print(f'ZIP CRC checks passed; found {len(pairs)} unique IRRG/COMPLETE GT pairs', flush=True)
            if args.inspect_only:
                summary = prepare(image_zip, label_zip, pairs, inventory, config, args, None, started)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temp:
                    staging = Path(temp) / 'dataset'
                    summary = prepare(image_zip, label_zip, pairs, inventory, config, args, staging, started)
                    require_empty_output(output)
                    if output.is_dir():
                        output.rmdir()
                    staging.rename(output)
                print(f'Published verified dataset: {output}', flush=True)
        print(json.dumps(summary, indent=2))
    except (OSError, BadZipFile, ValueError) as error:
        raise SystemExit(f'Vaihingen preparation failed: {error}') from error


if __name__ == '__main__':
    main()
