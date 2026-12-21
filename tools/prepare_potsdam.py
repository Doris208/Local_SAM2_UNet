"""Potsdam ZIP adapter for prepare_rs_datasets. No extraction to the source tree."""

from contextlib import ExitStack
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import stat
from zipfile import ZipFile

import numpy as np
from PIL import Image

from datasets.rs_views import VIEWS, base_config, view_config
from tools.potsdam_bands import BAND_SOURCE, REFERENCE, aligned_irrg, provenance, read_rgbir, reference_member
from tools.prepare_vaihingen import SPLITS, colorize_labels, encode_labels, patch_rows
from tools.rs_preparation import Product, check, check_geo, check_space, histogram, regular, tiff_info, training_path


def tile_number(name):
    pairs = re.findall(r'(?<!\d)(\d+)_(\d+)(?!\d)', PurePosixPath(name).stem)
    check(len(pairs) == 1, f'Expected one Potsdam row_column ID in {name}')
    return tuple(map(int, pairs[0]))


def assign_tiles(ids, config, excluded=()):
    ids = sorted(ids)
    check(len(ids) == len(set(ids)) == sum(config['split_counts'].values()),
          f'Expected 38 unique Potsdam tiles, got {len(ids)}: {ids}')
    random.Random(config['split_seed']).shuffle(ids)
    check(len(excluded) == len(set(excluded)) and set(excluded) <= {f'{r}_{c}' for r, c in ids},
          f'Unknown or repeated excluded tiles: {excluded}')
    splits = {}
    for split in SPLITS:
        count = config['split_counts'][split]
        splits[split] = [f'{r}_{c}' for r, c in ids[:count] if f'{r}_{c}' not in excluded]
        check(splits[split], f'Exclusions empty {split}')
        ids = ids[count:]
    return splits


def index_zip(archive, role):
    rasters, worlds, seen, ignored = {}, {}, set(), []
    for info in archive.infolist():
        name = info.filename.replace('\\', '/')
        path = PurePosixPath(name)
        kind = stat.S_IFMT(info.external_attr >> 16)
        check(not path.is_absolute() and '..' not in path.parts and ':' not in name
              and not (info.external_attr & 0x400)
              and kind in (0, stat.S_IFREG, stat.S_IFDIR) and not info.flag_bits & 1
              and path.as_posix().casefold() not in seen and info.orig_filename == info.filename,
              f'{archive.filename}: unsafe, encrypted or duplicate member {name}')
        seen.add(path.as_posix().casefold())
        if info.is_dir():
            continue
        suffix = path.suffix.lower()
        if ('__MACOSX' in path.parts or path.name.startswith('._')
                or suffix not in ('.tif', '.tiff', '.tfw', '.tifw', '.wld')):
            check(path.name.startswith(('.', 'README')) or suffix in
                  ('.txt', '.xml', '.aux', '.prj', '.pdf', '.db', '.ovr', '.md', '.ini'),
                  f'Unidentified member in {archive.filename}: {name}')
            ignored.append(name)
            with archive.open(info) as stream:
                while stream.read(1024 * 1024):
                    pass  # Read to EOF for CRC, including auxiliary files.
            continue
        key = tile_number(name)
        table = rasters if suffix in ('.tif', '.tiff') else worlds
        check(key not in table, f'{role}: duplicate {key}: {name}, {table.get(key)}')
        check(0 < info.file_size <= (512 << 20 if table is rasters else 65536), f'Abnormal size: {name}')
        tokens = set(re.split('[^a-z]+', path.stem.lower()))
        check(not tokens.intersection({'rgbir', 'rgba', 'dsm', 'ndsm'})
              and (role == 'gt' or not tokens.intersection({'label', 'labels', 'gt'}))
              and (role in ('rgb', 'gt') or 'rgb' not in tokens)
              and (role == 'irrg' or 'irrg' not in tokens), f'{role}: conflicting raster role: {name}')
        table[key] = info
    check(set(worlds) <= set(rasters), f'{role}: unmatched world files: {set(worlds)-set(rasters)}')
    print(archive.filename, role, len(rasters), 'TIFF, world files:', len(worlds), 'auxiliary:', ignored)
    return rasters, worlds, ignored


def read_tile(archive, index, key, size):
    rasters, worlds, _ = index
    member = rasters[key]
    # One decompression per member. ZipFile.read checks CRC at EOF before Pillow seeks.
    with io.BytesIO(archive.read(member)) as stream, Image.open(stream) as image:
        geo = tiff_info(image, member.filename, ('RGB',))
        check(image.size == tuple(size), f'{member.filename}: expected {size}, got {image.size}')
        pixels = np.array(image)
    if key in worlds:
        world = worlds[key]
        affine = list(map(float, archive.read(world).decode('utf-8-sig').split()))
        check(len(affine) == 6 and np.isfinite(affine).all(), f'Invalid world file: {world.filename}')
        check_geo({'TIFF': geo, 'world': {'affine': affine}}, member.filename)
        geo['affine'] = affine
        geo['world_file'] = world.filename
    return pixels, geo


def encode_complete(rgb, colors, tile):
    try:
        return encode_labels(rgb, colors, tile)
    except ValueError as error:
        for y, line in enumerate(rgb):
            unknown = np.ones(len(line), bool)
            for color in colors.values():
                unknown &= np.any(line != color, axis=1)
            if unknown.any():
                x = int(unknown.argmax())
                raise ValueError(f'{error}; first xy=({x},{y}), RGB={line[x].tolist()}') from error
        raise


def source_band_stats(rgb, irrg):
    """Raw archive evidence only. Preserve the original tile manifest used by RGB selection."""
    result = {}
    if np.array_equal(rgb[..., 1:], irrg[..., 1:]) and not np.array_equal(rgb[..., 0], irrg[..., 0]):
        result['source_pairing'] = 'RGB[1:3] == IRRG[1:3] exactly; source bands preserved as supplied'
    for i, band in enumerate(('Red', 'Green')):
        diff = np.abs(np.subtract(rgb[..., i], irrg[..., i+1], dtype=np.int16))
        result[band] = dict(mae=float(diff.mean()), maximum=int(diff.max()), changed=int(np.count_nonzero(diff)))
    return result


def compare_bands(rgb, irrg, tile):
    """Only publish IRRG with the correct shared R and G, regardless of georeferencing."""
    check(np.array_equal(rgb[..., :2], irrg[..., 1:]),
          f'{tile}: IRRG R/G must match RGB R/G at every pixel')


def boundary_evidence(label):
    """Count short horizontal black gaps separating two different classes. Flag for human review only."""
    if not np.any(label == 255):
        return 0
    y, x = np.nonzero((label[:, :-1] != 255) & (label[:, 1:] == 255))
    count = 0
    for step in range(2, 14):
        keep = x + step < label.shape[1]
        y, x = y[keep], x[keep]
        end = label[y, x+step]
        count += int(np.count_nonzero((end != 255) & (label[y, x] != end)))
        y, x = y[end == 255], x[end == 255]
    return count


def process_tile(product, zips, indices, tile, split, reference):
    cfg = product.cfg
    key = tuple(map(int, tile.split('_')))
    members = {k: idx[0][key].filename.replace('\\', '/') for k, idx in indices.items()}
    images, geo = {}, {}
    for k in zips:
        images[k], geo[k] = read_tile(zips[k], indices[k], key, cfg['tile_size'])
    check_geo({k: {t: v for t, v in g.items() if t != 'world_file'} for k, g in geo.items()}, tile)
    bands = source_band_stats(images['rgb'], images['irrg'])
    rgbir = read_rgbir(reference, tile, geo, cfg['tile_size'])
    images['irrg'], original = aligned_irrg(rgbir, images['rgb'], images['irrg'], tile)
    del rgbir
    compare_bands(images['rgb'], images['irrg'], tile)
    labels = encode_complete(images['gt'], product.colors, members['gt'])
    h, w = labels.shape
    rows = list(patch_rows(tile, split, w, h, cfg['clip_size'], cfg['stride_size'], '.tif', '.tif'))
    check(len(rows) == 64 and len({r['filename'] for r in rows}) == 64, f'{tile}: unexpected window grid')
    seen = np.zeros((h, w), dtype=bool)
    evidence = {}
    for row in rows:
        y, x = row['y1'], row['x1']
        window = np.s_[y:row['y2'], x:row['x2']]
        gt = labels[window]
        rgb_gt = images['gt'][window]
        check(np.array_equal(colorize_labels(gt, product.colors, tile), rgb_gt),
              f'{tile}: GT round trip failed at {row["filename"]}')
        gaps = boundary_evidence(gt)
        if gaps >= 100:
            evidence[row['filename']] = gaps
        filename = row['filename']
        for folder, array, role in [('img_dir', images['irrg'][window], 'irrg'),
                                    ('rgb_dir', images['rgb'][window], 'rgb'),
                                    ('ann_dir', gt, 'gt'), ('ann_dir_rgb', rgb_gt, 'gt')]:
            source = reference_member(tile) if role == 'irrg' else members[role]
            details = provenance(tile, original) if role == 'irrg' else None
            product.raster(f'{folder}/{split}/{filename}', array, source, details=details)
        product.preview(split, Path(filename).stem, images['rgb'][window], rgb_gt, boundary=True)
        product.patch(row, gt, histogram(gt[~seen[window]]))
        seen[window] = True
    check(seen.all(), f'{tile}: gaps in coverage')
    if evidence:
        warning = dict(tile=tile, review='check boundary gaps; COMPLETE is user-confirmed only',
                       windows_short_black_gaps=evidence)
        product.review.append(warning)
        print('REVIEW', tile, 'source black gaps in windows:', len(evidence), 'example:', next(iter(evidence.items())))
    counts = histogram(labels)
    print(tile, split, 'RG:', bands, 'RGB histogram (all pixels):',
          {str(tuple(c)): int(counts[i]) for i, c in product.colors.items()}, 'black:', counts[255], flush=True)
    product.tiles.append(dict(tile_id=tile, split=split, width=w, height=h, patch_count=len(rows),
                              extent_source='source_raster', members=json.dumps(members),
                              georeferencing=json.dumps(geo, allow_nan=False), shared_bands=json.dumps(bands)))


def run(parent, root, mode, args, duplicates):
    cfg = base_config('potsdam')
    paths = {key: parent / name for key, name in cfg['archives'].items()}
    if args.potsdam_label_zip:
        paths['gt'] = parent / args.potsdam_label_zip
    if not paths['gt'].is_file():
        raise FileNotFoundError(f'{paths["gt"]}: set --potsdam-label-zip; candidates: '
                                f'{[p.name for p in parent.iterdir() if p.suffix.lower() == ".zip"]}')
    final = parent / 'processed'
    ref_path = parent / REFERENCE
    for path in (*paths.values(), ref_path):
        check(not any(p.is_symlink() for p in path.parents) and final not in regular(path).resolve().parents,
              f'Input in product or via linked directory: {path}')
    check(len({p.resolve() for p in paths.values()}) == 3, f'ZIP paths must differ: {paths}')
    with ExitStack() as stack:
        reference = stack.enter_context(ZipFile(ref_path))
        zips = {k: stack.enter_context(ZipFile(p)) for k, p in paths.items()}
        indices = {k: index_zip(z, k) for k, z in zips.items()}
        ids = {k: sorted(v[0]) for k, v in indices.items()}
        check(ids['rgb'] == ids['irrg'] == ids['gt'], f'Potsdam IDs differ: {ids}')
        excluded = sorted(args.potsdam_exclude_tiles)
        splits = assign_tiles(ids['gt'], cfg, excluded)
        cfg['split_counts'] = {s: len(tiles) for s, tiles in splits.items()}
        kept = sum(cfg['split_counts'].values())
        check_space(parent, kept * 64 * int(np.prod(cfg['clip_size'])) * 10, mode)
        sources = {k: dict(filename=path.name,
                           member_example=indices[k][0][ids[k][0]].filename.replace('\\', '/'),
                           auxiliary=indices[k][2])
                   for k, path in paths.items()}
        print('COMPLETE (user_confirmed); full CRC, bands, colors, dimensions and windows:', sources, splits)
        cfg['archives'] = {k: info['filename'] for k, info in sources.items()}
        if excluded:
            cfg['excluded_tiles'] = sources['excluded_tiles'] = excluded
            for tile in excluded:
                key = tuple(map(int, tile.split('_')))
                for role, archive in zips.items():
                    # Still read excluded members to EOF for archive-wide CRC verification.
                    read_tile(archive, indices[role], key, cfg['tile_size'])
                print('Excluded after assignment (all modalities):', tile, flush=True)
        views = {v: view_config(cfg, training_path(args, parent), v) for v in VIEWS}
        views['irrg']['band_source'] = dict(BAND_SOURCE, splits=list(SPLITS))
        sources['irrg_reconstruction'] = views['irrg']['band_source']
        product = Product(root, mode, views, splits, sources, duplicates)
        for split, tiles in splits.items():
            for tile in tiles:
                process_tile(product, zips, indices, tile, split, reference)
        counts = [sum(r['split'] == s for r in product.rows) for s in SPLITS]
        check(counts == [64 * len(splits[s]) for s in SPLITS], f'Unexpected window counts: {counts}')
        print('TIFF pixel estimate GiB:', len(product.rows)*int(np.prod(cfg['clip_size']))*10/2**30,
              '+ metadata and staging headroom. CRC verified.')
        product.sources['checks'] = f'All ZIP members CRC; 38 matched IDs; {kept} aligned RGB/IRRG/GT; exact GT colors'
        product.finish()
