"""Repartition existing NGMSeg windows without modifying, retiling or resampling inputs."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, UnidentifiedImageError

from datasets.rs_views import VIEWS, base_config, view_config
from tools.prepare_vaihingen import SPLITS, colorize_labels, label_colors
from tools.rs_preparation import (Product, check, check_geo, check_space, digest, histogram, linked,
                                  regular, tiff_info, training_path)


CORE = ('img_dir', 'rgb_dir', 'ann_dir', 'ndvi_dir', 'ndre_dir', 'cire_dir')
REFERENCE = {'26': ({'1', '5', '8', '9'}, {'3', '7'}, {'2'}), '30': ({'2', '11'}, {'3', '9'}, {'4'})}
TIFF = ('.tif', '.tiff')
WINDOW = re.compile(r'([0-9]+)_([0-9]+)_([0-9]+)_([0-9]+)_([0-9]+)')
VIS = re.compile(r'_(rgb|vis)$', re.I)
SIDECAR = re.compile(r'(?P<base>\d+_\d+_\d+_\d+_\d+(?:_(?:RGB|vis))?)(?P<ext>\.tiff?|\.png)?'
                      r'\.(?:tfw|tifw|wld|aux\.xml|xml|json|prj|ovr|txt|csv|vat\.(?:dbf|cpg))', re.I)


def coordinates(stem):
    m = WINDOW.fullmatch(stem)
    check(m, f'Cannot recover image_id_x1_y1_x2_y2: {stem}')
    tile, x, y, x2, y2 = map(int, m.groups())
    check(x2 > x and y2 > y and str(tile) == m[1], f'Invalid scene or window: {stem}')
    return m[1], (x, y, x2, y2)


def partition(train, val, prefix):
    moved = {s for s in train if s.startswith(prefix)}
    result = dict(train=set(train)-moved, val=set(val), test=moved)
    check(all(result.values()), f'Need retained train, val and migrated {prefix} samples')
    scenes = {s: {coordinates(k)[0] for k in keys} for s, keys in result.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        conflict = scenes[a] & scenes[b]
        check(not conflict, f'Original scene conflict {a}/{b}: {conflict}')
    check(result['train'] | result['test'] == set(train) and result['val'] == set(val),
          'NGMSeg conservation error')
    return result, {s: sorted(v, key=int) for s, v in scenes.items()}


def check_keys(role, table, primary):
    missing = sorted(primary - set(table))
    extra = sorted(set(table) - primary)
    check(not missing and not extra, f'{role}: missing={missing[:12]} ({len(missing)}), '
          f'extra={extra[:12]} ({len(extra)})')


def input_files(area):
    """Traverse only this area, never following a link or descending into raw imagery."""
    check(area.is_dir() and not linked(area), f'Invalid area: {area}')
    pending = [area]
    while pending:
        for p in sorted(pending.pop().iterdir()):
            check(not linked(p), f'Link in NGMSeg input: {p}')
            if p.is_dir():
                if (p.name.lower() in ('raw', 'processed', '26', '30') or p.name.startswith('.')
                        or re.match(r'^(?:26|30)_|^\d{4}(?:[_-]|$)', p.name)):
                    print('Out of scope:', p)
                else:
                    pending.append(p)
            elif (p.parent == area / 'label' and
                  re.fullmatch(r'S2_crop_label_\d+(?:_RGB)?\.tif(?:\.ovr)?', p.name, re.I)):
                print('Source scene label (not a patch):', p)
            else:
                yield regular(p)


def classify(relative):
    companion = SIDECAR.fullmatch(relative.name)
    if companion:
        raster = relative.with_name(companion['base'] + (companion['ext'] or '.tif'))
        split, role, stem, _ = classify(raster)
        return split, role, stem, True
    parts = list(relative.parts[:-1])
    hits = [(i, re.sub('_vis$', '', name.lower())) for i, name in enumerate(parts)
            if re.fullmatch('(train|val|test)(_vis)?', name, re.I)]
    check(len(hits) == 1, f'Unrecognized split layout: {relative}')
    i, split = hits[0]
    visual = parts.pop(i).lower().endswith('_vis')
    check(parts, f'Missing modality: {relative}')
    role = parts.pop(0)
    if role.lower() in ('ann_dir_rgb_gt', 'ann_dir_rgb'):
        role = 'ann_dir_rgb'
    if parts:
        check(len(parts) == 1 and parts[0].lower() in ('rgb', 'vis', 'visualization'),
              f'Unknown nested modality: {relative}')
        visual = True
    check(re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]*', role), f'Unexpected modality name: {relative}')
    check(role not in ('metadata', 'sidecars') and (role.lower() not in CORE or role in CORE),
          f'Unexpected modality or case: {relative}')
    stem = relative.stem
    if relative.suffix.lower() in TIFF + ('.png',):
        if VIS.search(stem):
            visual = True
            stem = VIS.sub('', stem)
        if role.endswith('_vis'):
            role = role[:-4]
            visual = True
        if role == 'ann_dir_rgb' or (role in ('ann_dir', 'ann_dir_rgb') and visual):
            role = 'ann_dir_rgb'
        elif visual:
            role += '_vis'
        check(relative.suffix.lower() in TIFF or role == 'ann_dir_rgb' or role.endswith('_vis'),
              f'Expected TIFF: {relative}')
        return split, role, stem, False
    raise ValueError(f'Unmatched sample sidecar: {relative}')


def check_companion(path, candidates):
    match = SIDECAR.fullmatch(path.name)
    matches = [p for p in candidates if p.parent.parts == path.parent.parts and p.stem == match['base']
               and (not match['ext'] or match['ext'] == p.suffix)]
    check(len(matches) == 1, f'No unique matching raster for sidecar: {path}')


def scan(area, prefix):
    tables = {s: defaultdict(dict) for s in SPLITS}
    visuals, sidecars, manifests, seen = defaultdict(list), defaultdict(list), [], set()
    for path in input_files(area):
        rel = path.relative_to(area)
        key = rel.as_posix().casefold()
        check(key not in seen, f'Case collision: {path}')
        seen.add(key)
        if path.name in ('.DS_Store', 'Thumbs.db'):
            print('Ignored system file:', path)
            continue
        if not any(re.fullmatch('(train|val|test)(_vis)?', p, re.I) for p in rel.parts[:-1]):
            check(path.suffix.lower() in ('.txt', '.csv', '.json', '.md'), f'Unidentified area file: {path}')
            manifests.append(path)
            continue
        # Old Test is inventoried only. Its files cannot add samples or affect label inference.
        if any(re.fullmatch('test(_vis)?', p, re.I) for p in rel.parts[:-1]):
            try:
                _, role, stem, _ = classify(rel)
            except ValueError:
                role, stem = 'unclassified', rel.as_posix()
            tables['test'][role].setdefault(stem, []).append(path)
            continue
        split, role, stem, sidecar = classify(rel)
        coordinates(stem)
        if sidecar:
            sidecars[(split, stem)].append((role, path))
        elif role == 'ann_dir_rgb':
            visuals[(split, stem)].append(path)
        else:
            check(stem not in tables[split][role], f'Duplicate {path}: {tables[split][role].get(stem)}')
            tables[split][role][stem] = path
    roles = sorted(set(CORE) | set(tables['train']) | set(tables['val']))
    check(len({r.lower() for r in roles}) == len(roles), f'{area}: case conflict {roles}')
    keys = {s: set(tables[s]['img_dir']) for s in SPLITS}
    for s in ('train', 'val'):
        for role in roles:
            check_keys(f'{area}/{role}/{s}', tables[s][role], keys[s])
        print(area, s, 'aligned:', {r: len(tables[s][r]) for r in roles})
    for split, stem in set(sidecars) | set(visuals):
        check(stem in keys[split], f'{area}: orphan visual/sidecar: {split}/{stem}')
        for role, path in sidecars.get((split, stem), []):
            check(role in roles or role == 'ann_dir_rgb', f'Unmatched sidecar: {path}')
            check_companion(path, visuals.get((split, stem), []) if role == 'ann_dir_rgb'
                            else [tables[split][role][stem]])
    for group in visuals.values():
        parents = [p.parent for p in group]
        check(len(set(parents)) == len(parents), f'Ambiguous GT visualizations: {group}')
    selected, scenes = partition(keys['train'], keys['val'], prefix)
    for role in roles:
        check(set(tables['train'][role]) == selected['train'] | selected['test']
              and set(tables['val'][role]) == selected['val'], f'{role}: partition mismatch')
    old = {role: dict(count=sum(map(len, stems.values())), unique_non_val=len(set(stems)-keys['val']),
                      excluded_non_val=sorted(set(stems)-keys['val']))
           for role, stems in tables['test'].items()}
    print(area, 'train -> test:', len(selected['test']), 'scenes:', scenes, 'old test excluded:', old)
    for s, expected in zip(SPLITS, REFERENCE[area.name]):
        if set(scenes[s]) != expected:
            print('REVIEW: differs from public split', area, s, sorted(expected), 'actual', scenes[s])
    return tables, visuals, sidecars, manifests, roles, selected, scenes, old


def source_records(files, tables):
    """Check available source stem lists, patch CSVs and declared original dimensions."""
    shapes, grid = {}, {}
    for path in files:
        print('Source manifest:', path)
        if path.stem.lower() in SPLITS and path.suffix.lower() == '.txt':
            s = path.stem.lower()
            if s != 'test':
                names = [Path(x.strip()).stem for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
                check(len(names) == len(set(names)), f'{path}: repeated samples')
                check_keys(path, names, set(tables[s]['img_dir']))
            continue
        if path.suffix.lower() == '.json' and path.name == 'split_manifest.json':
            saved = json.loads(path.read_text(encoding='utf-8-sig'))['splits']
            for s in ('train', 'val'):
                check(set(map(str, saved[s])) == {coordinates(k)[0] for k in tables[s]['img_dir']},
                      f'{path}: inconsistent {s} scenes')
            continue
        if path.suffix.lower() != '.csv' or path.stem.lower() == 'test':
            continue
        found = set()
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                split = (row.get('split') or '').strip().lower()
                if split == 'test':
                    continue
                name = row.get('filename') or row.get('stem')
                tile = row.get('image_id') or row.get('tile_id')
                if path.name == 'tile_manifest.csv' and tile:
                    name = None
                if name:
                    stem = Path(name).stem
                    actual, coords = coordinates(stem)
                    if not split:
                        split = next((s for s in ('train', 'val') if stem in tables[s]['img_dir']), '')
                    check(split in ('train', 'val') and stem in tables[split]['img_dir']
                          and (not tile or tile == actual) and stem not in found,
                          f'{path}:{reader.line_num}: conflicting or repeated {stem}')
                    found.add(stem)
                    tile = actual
                    for field, value in zip(('x1', 'y1', 'x2', 'y2'), coords):
                        check(field not in row or int(row[field]) == value, f'{path}: {field} differs for {stem}')
                    for field in ('row', 'col', 'position_type', 'patch_height', 'patch_width'):
                        if field in row:
                            value = row[field]
                            check(grid.setdefault((stem, field), value) == value, f'{path}: conflicting {stem}/{field}')
                if tile and ('original_width' in row or (not name and 'width' in row)):
                    prefix = 'original_' if 'original_width' in row else ''
                    size = (int(row[prefix+'width']), int(row[prefix+'height']))
                    check(shapes.setdefault(tile, size) == size, f'{path}: inconsistent size for {tile}')
        if path.name == 'patch_metadata.csv':
            check_keys(path, found, set(tables['train']['img_dir']) | set(tables['val']['img_dir']))
    return shapes, grid


def read_array(path, modes, size):
    """Scientific rasters stay in their original files. Never coerce an index to uint8."""
    try:
        with Image.open(path) as im:
            check(im.size == size, f'{path}: expected {size}, got {im.size}')
            if path.suffix.lower() == '.png':
                check(im.format == 'PNG' and im.mode in (modes or ('RGB', 'L')) and im.n_frames == 1,
                      f'{path}: unexpected visualization')
                with path.open('rb') as stream:
                    stream.seek(24)
                    check(stream.read(1) == b'\x08', f'{path}: expected uint8')
                return np.array(im), {}
            geo = tiff_info(im, path, modes)
            tags = im.tag_v2
            bits = tags.get(258)
            sample = tags.get(339, (1,))[0]
            if 42113 in tags:
                geo['nodata'] = str(tags[42113])
            arr = np.array(im)
            if (bits == (arr.itemsize*8,)*len(im.getbands()) and
                    {1: 'u', 2: 'i', 3: 'f'}.get(sample) == arr.dtype.kind):
                return arr, geo
    except UnidentifiedImageError:
        if modes:
            raise
    check(not modes, f'{path}: unexpected TIFF datatype')
    try:
        import tifffile
    except ImportError as error:
        raise ValueError(f'{path}: scientific TIFF outside Pillow support; tifffile unavailable') from error
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        check(len(tif.pages) == 1 and (page.imagewidth, page.imagelength) == size
              and (274 not in page.tags or page.tags[274].value == 1), f'{path}: unexpected scientific TIFF')
        tags = {k: page.tags[k].value for k in (33550, 33922, 34264, 34735, 34736, 34737) if k in page.tags}
        geo = {str(k): v for k, v in tags.items()}
        if 42113 in page.tags:
            geo['nodata'] = str(page.tags[42113].value)
        return page.asarray(), geo


def index_label(path, size):
    label, geo = read_array(path, ('L', 'RGB'), size)
    if label.ndim == 3:
        check(np.array_equal(label[..., 0], label[..., 1]) and np.array_equal(label[..., 0], label[..., 2]),
              f'{path}: label channels differ')
        return label[..., 0], geo, True
    return label, geo, False


def decide_encoding(counts, candidates, requested):
    ids = np.flatnonzero(counts).tolist()
    choices = set(candidates)
    if requested != 'auto':
        choices &= {requested}
    choices = {c for c in choices if set(ids) <= set(range(6 if c == 'raw' else 5)) | {255}}
    check(len(choices) == 1, f'Conflicting or ambiguous IDs {ids}, evidence={sorted(candidates)}. '
          'Check source labels and set --ngmseg-label-encoding raw or reduced explicitly.')
    return choices.pop()


def detect_labels(tables, visuals, size, base, area, requested):
    colors = {'raw': label_colors(base['source_labels']), 'reduced': label_colors(base)}
    candidates = set(colors)
    totals = np.zeros(256, np.int64)
    reasons = {}
    for s in ('train', 'val'):
        for stem, path in tables[s]['ann_dir'].items():
            label, _, _ = index_label(path, size)
            counts = histogram(label)
            totals += counts
            for encoding in list(candidates):
                if set(np.flatnonzero(counts)) - set(colors[encoding]):
                    reasons[encoding] = f'{path} IDs {np.flatnonzero(counts).tolist()}'
                    candidates.remove(encoding)
            for visual in visuals.get((s, stem), []):
                rgb, _ = read_array(visual, ('RGB',), size)
                for encoding in list(candidates):
                    if not np.array_equal(rgb, colorize_labels(label, colors[encoding], path)):
                        candidates.remove(encoding)
                        reasons[encoding] = f'GT color mismatch: {visual}'
    counts = {str(i): int(totals[i]) for i in np.flatnonzero(totals)}
    print(area, 'all train/val physical pixels including overlaps:', counts, 'visuals:', len(visuals),
          'excluded encodings:', reasons, flush=True)
    return decide_encoding(totals, candidates, requested), counts


class WindowBand:
    """Check overlapping pixels in y order with memory bounded by one patch-height strip."""

    def __init__(self, width, height, patch_height, tile):
        self.tile, self.y, self.height = tile, 0, height
        self.seen = np.zeros((patch_height, width), bool)
        self.data = {}
        self.specs = {}

    def add(self, x, y, arrays, stem, nodata=None):
        delta = y - self.y
        check(0 <= delta <= len(self.seen) and self.seen[:delta].all(),
              f'{self.tile}: coverage gap before {stem}, strip y={self.y}')
        if delta:
            for arr in (self.seen, *self.data.values()):
                arr[:-delta] = arr[delta:]
            self.seen[-delta:] = False
            self.y = y
        label = arrays['ann_dir']
        region = np.s_[:, x:x+label.shape[1]]
        overlap = self.seen[region]
        for key, pixels in arrays.items():
            spec = (pixels.dtype, pixels.shape, (nodata or {}).get(key))
            prior = self.specs.setdefault(key, spec)
            check(prior == spec, f'{self.tile}/{key} {stem} xy=({x},{y}): dtype/shape/NoData {prior} != {spec}')
            if key not in self.data:
                self.data[key] = np.empty(self.seen.shape + pixels.shape[2:], dtype=pixels.dtype)
            target = self.data[key][region]
            if overlap.any():
                different = target != pixels
                if pixels.dtype.kind == 'f':
                    different &= ~(np.isnan(target) & np.isnan(pixels))
                if different.ndim == 3:
                    different = different.any(axis=2)
                different &= overlap
                if different.any():
                    dy, dx = np.unravel_index(different.argmax(), different.shape)
                    raise ValueError(f'{self.tile}: overlapping {key} pixels conflict at {stem} '
                                     f'xy=({x+dx},{y+dy}): {target[dy, dx]} != {pixels[dy, dx]}')
            target[:] = pixels
        result = histogram(label[~overlap])
        overlap[:] = True
        return result

    def finish(self):
        check(self.y + len(self.seen) == self.height and self.seen.all(),
              f'{self.tile}: incomplete coverage at strip y={self.y}')


def scene_rows(stems, split, size, declared):
    windows = {stem: coordinates(stem)[1] for stem in stems}
    tile = coordinates(stems[0])[0]
    check(len(set(windows.values())) == len(windows), f'{tile}: duplicate window')
    xs, ys = [sorted({p[i] for p in windows.values()}) for i in (0, 1)]
    w, h = size
    width, height = xs[-1]+w-xs[0], ys[-1]+h-ys[0]
    check(width * height <= len(stems)*w*h, f'{tile}: gaps in extent {(xs[0], ys[0], width, height)}')
    check(not declared or (xs[0] == ys[0] == 0 and (width, height) == declared),
          f'{tile}: covered extent differs from declared {declared}')
    rows = []
    for stem, (x, y, x2, y2) in sorted(windows.items(), key=lambda p: (p[1][1], p[1][0])):
        edge_count = int(x in (xs[0], xs[-1])) + int(y in (ys[0], ys[-1]))
        check((x2-x, y2-y) == size, f'{stem}: inconsistent native window')
        row = dict(tile_id=tile, split=split, row=ys.index(y), col=xs.index(x),
                   position_type=('middle', 'edge', 'corner')[edge_count],
                   original_width=width, original_height=height, patch_width=w, patch_height=h,
                   x1=x-xs[0], y1=y-ys[0], x2=x2-xs[0], y2=y2-ys[0],
                   filename=stem+'.tif', label_filename=stem+'.tif',
                   source_split='val' if split == 'val' else 'train')
        for key, part in zip(('source_x1', 'source_y1', 'source_x2', 'source_y2'), stem.split('_')[1:]):
            row[key] = part
        rows.append(row)
    info = dict(tile_id=tile, split=split, width=width, height=height, patch_count=len(rows),
                origin_x=xs[0], origin_y=ys[0],
                extent_source='declared_csv' if declared else 'inferred_covered_rectangle')
    return rows, info


def anomaly_counts(array, geo):
    data = dict(nan=int(np.isnan(array).sum()), inf=int(np.isinf(array).sum()))
    if 'nodata' in geo:
        nodata = float(geo['nodata'])
        data.update(nodata=geo['nodata'], nodata_pixels=data['nan'] if np.isnan(nodata)
                    else int(np.count_nonzero(array == nodata)))
    return data


def process_sample(area, row, tables, visuals, sidecars, roles, product, band, types):
    src, split = row['source_split'], row['split']
    filename = row['filename']
    stem = Path(filename).stem
    size = (row['patch_width'], row['patch_height'])
    arrays, spatial, nodata, targets = {}, {}, {}, {}
    for role in roles:
        path = tables[src][role][stem]
        source = path.relative_to(area).as_posix()
        copy = path
        if role == 'ann_dir':
            pixels, geo, repeated = index_label(path, size)
            if repeated:
                copy = None
        else:
            pixels, geo = read_array(path, ('RGB',) if role in ('img_dir', 'rgb_dir') else None, size)
            if role in CORE[3:]:
                check(pixels.ndim == 2, f'{path}: expected a single-channel vegetation index')
        check(pixels.shape[:2] == size[::-1], f'{path}: shape differs from window')
        spatial[role] = {k: v for k, v in geo.items() if k != 'nodata'}
        arrays[role] = pixels
        nodata[role] = geo.get('nodata')
        details = anomaly_counts(pixels, geo) if role not in CORE[:3] else {}
        types[role].add((str(pixels.dtype), pixels.shape))
        target = (filename if role in CORE[:2] else row['label_filename'] if role == 'ann_dir'
                  else stem + path.suffix)
        targets[role] = f'{role}/{split}/{target}'
        product.raster(targets[role], pixels, source, copy=copy, details=details)
    check(np.array_equal(arrays['img_dir'][..., 1:], arrays['rgb_dir'][..., :2]),
          f'{area.name}/{stem}: RGB and IRRG shared Red/Green bands differ')
    label = arrays['ann_dir']
    rgb = colorize_labels(label, product.colors, stem)
    originals = visuals.get((src, stem), [])
    for path in originals:
        observed, geo = read_array(path, ('RGB',), size)
        check(np.array_equal(observed, rgb), f'{path}: visualization differs from physical labels')
        spatial[str(path)] = geo
    vis = next((p for p in originals if p.suffix.lower() in TIFF), None)
    source = ','.join(p.relative_to(area).as_posix() for p in originals) or f'ann_dir/{src}/{stem}'
    targets['ann_dir_rgb'] = f"ann_dir_rgb/{split}/{row['label_filename']}"
    product.raster(targets['ann_dir_rgb'], rgb, source, copy=vis)
    for role, path in sidecars.get((src, stem), []):
        if path.suffix.lower() in ('.tfw', '.tifw', '.wld'):
            values = list(map(float, path.read_text(encoding='utf-8-sig').split()))
            check(len(values) == 6 and np.isfinite(values).all(), f'Invalid world file: {path}')
            spatial[str(path)] = {'affine': values}
        # Keep sidecars outside raster directories so supervised indexing stays strict.
        rel = f'sidecars/{split}/{role}__{path.name}'
        product.raster(rel, None, path.relative_to(area).as_posix(), copy=path,
                       details={'companion_for': targets[role], 'stem': stem})
    check_geo(spatial, stem)
    product.preview(split, stem, arrays['img_dir'], rgb)
    product.patch(row, label, band.add(row['x1'], row['y1'], arrays, stem, nodata))


def prepare_area(area, root, mode, args, duplicates):
    base = base_config('ngmseg')
    tables, visuals, sidecars, manifests, roles, selected, scenes, old = scan(area, base['test_prefix'][area.name])
    shapes, grid = source_records(manifests, tables)
    groups = defaultdict(list)
    sizes = set()
    for split, stems in selected.items():
        for stem in sorted(stems):
            tile, (x, y, x2, y2) = coordinates(stem)
            sizes.add((x2-x, y2-y))
            groups[tile].append(stem)
    check(len(sizes) == 1, f'{area}: native sizes differ; no implicit padding or resizing: {sizes}')
    size = sizes.pop()
    requested = args.ngmseg_label_encoding
    if '=' in requested:
        requested = dict(part.split('=') for part in requested.split(','))[area.name]
    encoding, counts = detect_labels(tables, visuals, size, base, area, requested)
    # Both views share one filename column. Canonicalize mixed TIFF extensions without re-encoding.
    for key, folders in [('image_suffix', CORE[:2]), ('label_suffix', ('ann_dir',))]:
        suffixes = {p.suffix.lower() for s in ('train', 'val') for folder in folders
                    for p in tables[s][folder].values()}
        base[key] = next(iter(suffixes)) if len(suffixes) == 1 else '.tif'
    final = training_path(args, area.parent, area.name)
    configs = {v: view_config(base, final, v, area=area.name, encoding=encoding, size=size) for v in VIEWS}
    sources = dict(path=area.name, label_encoding=encoding, original_patch_pixels=counts,
                   excluded_old_test=old, moved=len(selected['test']),
                   original_manifests={p.relative_to(area).as_posix(): digest(p) for p in manifests})
    total = sum(p.stat().st_size for s in ('train', 'val') for table in tables[s].values() for p in table.values())
    total += sum(p.stat().st_size for items in sidecars.values() for _, p in items)
    total += sum(map(len, selected.values())) * size[0]*size[1]*3
    check_space(area, total, mode)
    print(area, 'native W,H:', size, 'encoding:', encoding, 'estimated GiB:', round(total/2**30, 3),
          '+ manifests and staging headroom', flush=True)
    product = Product(root, mode, configs, scenes, sources, duplicates)
    types = defaultdict(set)
    for split in SPLITS:
        for tile in scenes[split]:
            rows, info = scene_rows(groups[tile], split, size, shapes.get(tile))
            print(area.name, info, flush=True)
            band = WindowBand(info['width'], info['height'], size[1], f'{area.name}/{tile}')
            for row in rows:
                stem = Path(row['filename']).stem
                row['filename'] = stem + base['image_suffix']
                row['label_filename'] = stem + base['label_suffix']
                for field in ('row', 'col', 'position_type', 'patch_height', 'patch_width'):
                    if (stem, field) in grid:
                        check(grid[(stem, field)] == str(row[field]), f'{stem}: source CSV differs at {field}')
                process_sample(area, row, tables, visuals, sidecars, roles, product, band, types)
            band.finish()
            product.tiles.append(info)
    print(area.name, 'verified all original windows, TIFF dtypes/shapes:', dict(types))
    product.finish()


def run(parent, root, mode, args, duplicates):
    for area in ('26', '30'):
        prepare_area(parent / area, root / area, mode, args, duplicates)
