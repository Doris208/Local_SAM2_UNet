"""Common product writer and read-only source replay for the two 03-A datasets."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import shutil
import stat

import numpy as np
from PIL import Image

from datasets import build_dataset
from datasets.rs_dataset import build_label_lookup, read_raster
from datasets.rs_views import train_images
from tools.prepare_vaihingen import SPLITS, label_colors, save_verified_patch
from tools.verify_rs_dataloader import verify_batch, verify_sample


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
