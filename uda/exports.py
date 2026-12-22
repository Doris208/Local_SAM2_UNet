"""Single-tile CPU export. All crop coordinates are relative to the loader's canvas."""

import csv
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from uda.config import require
from uda.protocol import SCORES, digest, metrics, table
from utils.logging_utils import atomic_file, write_json


def read_extents(path, dataset):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] != dataset.split:
                continue
            tile = row['tile_id']
            require(tile not in rows and re.fullmatch(r'[0-9]+(?:_[0-9]+)?', tile), f'{path}: bad tile {tile}')
            rows[tile] = {k: int(row[k]) for k in ('height', 'width', 'patch_count', 'origin_x', 'origin_y') if k in row}
            rows[tile]['extent_source'] = row.get('extent_source', 'original_tile')
    require(set(rows) == {r['tile_id'] for r in dataset.patch_metadata.values()}, f'{path}: tile mismatch')
    return rows


def assemble(canvas, covered, patch, window):
    x1, y1, x2, y2 = window
    view, mask = canvas[y1:y2, x1:x2], covered[y1:y2, x1:x2]
    require(view.shape == patch.shape and np.array_equal(view[mask], patch[mask]), f'Input overlap differs at {window}')
    view[:] = patch
    mask[:] = True


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, 'wb') as stream:
        image.save(stream, format='TIFF' if path.suffix == '.tif' else 'PNG')


def preview(array):
    image = Image.fromarray(array)
    image.thumbnail((768, 768), resample=Image.Resampling.NEAREST)
    return image.convert('RGB')


def panel(path, images, titles, heading):
    w, h = images[0].size
    require(all(im.size == (w, h) for im in images), 'Different comparison extents')
    out = Image.new('RGB', (4*w, h+50), 'white')
    draw = ImageDraw.Draw(out)
    draw.text((8, 3), heading, fill='black')
    for i, (image, title) in enumerate(zip(images, titles)):
        draw.text((w*i+8, 25), title, fill='black')
        out.paste(image, (w*i, 50))
    save_image(path, out)


def verify_masks(root, name, expected, colors, index_dir, rgb_dir):
    from tools.prepare_vaihingen import colorize_labels

    with Image.open(root / index_dir / (name+'.tif')) as im:
        arr = np.asarray(im)
        require(arr.dtype == np.uint8 and arr.max() < 5 and np.array_equal(arr, expected), f'{name}: index mismatch')
    with Image.open(root / rgb_dir / (name+'.png')) as im:
        require(np.array_equal(np.asarray(im), colorize_labels(expected, colors, name)), f'{name}: palette mismatch')


class TileWriter:
    def __init__(self, output, data, cfg, info, export_patches, audit, event, *, color_patches_only=False):
        from tools.prepare_vaihingen import label_colors

        self.root, self.data, self.cfg, self.info = output, data, cfg, info
        self.patches, self.audit, self.event = export_patches, audit, event
        self.color_patches_only = color_patches_only
        self.colors = label_colors(cfg)
        self.extents = read_extents(data.data_root / 'metadata/tile_manifest.csv', data)
        self.canvas = self.covered = None
        self.tiles, self.index = [], []
        self.inputs, self.truth = sha256(), sha256()
        if export_patches:
            (output / 'target_prediction').mkdir()
            if not color_patches_only:
                (output / 'target_prediction_index').mkdir()

    def on_input(self, meta, image, label):
        tile, stem = meta['tile_id'][0], meta['stem'][0]
        window = meta['window'][0].tolist()
        shape = meta['tile_shape'][0].tolist()
        require(re.fullmatch(r'[A-Za-z0-9_-]+', stem), f'Unsafe stem: {stem}')
        if self.canvas is None:
            self.canvas = np.empty((*shape, 3), dtype=np.uint8)
            self.covered = np.zeros(shape, dtype=bool)
        norm = self.cfg['loader']['normalization']
        raw = (image.transpose(1, 2, 0)*np.asarray(norm['std'], np.float32) + np.asarray(norm['mean'], np.float32))
        raw = np.rint(raw * norm['pixel_scale']).clip(0, 255).astype(np.uint8)
        assemble(self.canvas, self.covered, raw, window)
        self.inputs.update(raw.tobytes())
        self.truth.update(label.astype(np.uint8).tobytes())
        self.index.append(dict(tile_id=tile, stem=stem, window=window, shape=shape,
                               image=meta['filename'][0], label=Path(meta['label_path'][0]).name))

    def on_fused(self, tile, shape, patches, prediction, counts, labels):
        from tools.prepare_vaihingen import colorize_labels

        ext = self.extents[tile]
        require(self.covered.all() and (ext['height'], ext['width']) == shape and ext['patch_count'] == len(patches),
                f'{tile}: incomplete canvas or wrong tile manifest')
        self.covered = None
        root = self.root
        spec = self.info
        values = metrics(counts['confusion_matrix'], spec['classes'], spec['group'], allow_empty=True)
        require(values['valid_pixels'] == int(np.count_nonzero(labels != 255)), f'{tile}: invalid support')
        self.tiles.append(dict(tile_id=tile, **ext, metrics=values))
        if not self.color_patches_only:
            self._save_tile_images(tile, prediction, labels)
        self.canvas = None
        if self.patches:
            for stem, (x1, y1, x2, y2) in patches:
                index = prediction[y1:y2, x1:x2]
                rgb = colorize_labels(index, self.colors, stem)
                if not self.color_patches_only:
                    save_image(root / 'target_prediction_index' / f'{stem}.tif', Image.fromarray(index))
                save_image(root / 'target_prediction' / f'{stem}.png', Image.fromarray(rgb))
                if self.audit:
                    verify_masks(root, stem, index, self.colors, 'target_prediction_index', 'target_prediction')
        self.event('tile', tile_id=tile, patches=len(patches), valid_pixels=values['valid_pixels'], mIoU=values['mIoU'])

    def _save_tile_images(self, tile, prediction, labels):
        from tools.prepare_vaihingen import colorize_labels

        root, spec, ext = self.root, self.info, self.extents[tile]
        save_image(root / 'tile_prediction_index' / (tile+'.tif'), Image.fromarray(prediction))
        images = [preview(self.canvas)]
        for directory, arr in [('tile_gt', labels), ('tile_prediction', prediction)]:
            rgb = colorize_labels(arr, self.colors, tile)
            save_image(root / directory / (tile+'.png'), Image.fromarray(rgb))
            images.append(preview(rgb))
            if self.audit and directory == 'tile_gt':
                with Image.open(root / directory / (tile+'.png')) as im:
                    require(np.array_equal(np.asarray(im), rgb), f'{tile}: GT color mismatch')
            del rgb
        for folder, im in zip(('input', 'gt', 'prediction'), images):
            save_image(root / 'previews' / folder / (tile+'.png'), im)
        truth, pred = np.asarray(preview(labels))[:, :, 0], np.asarray(preview(prediction))[:, :, 0]
        errors = np.full((*truth.shape, 3), 44, np.uint8)
        errors[truth != pred] = [235, 57, 65]
        errors[truth == 255] = [160, 160, 160]
        display = 'IRRG false color' if self.cfg['view'] == 'irrg' else 'RGB true color'
        panel(root / 'comparisons' / (tile+'.png'), images+[Image.fromarray(errors)],
              [display, 'GT', 'Student', 'Error red / Ignore gray'],
              f"{spec['name_dataset']} {spec['mode']} seed {spec['seed']} tile {tile} {ext['extent_source']}")
        if self.audit:
            verify_masks(root, tile, prediction, self.colors, 'tile_prediction_index', 'tile_prediction')

    def finish(self, global_metrics):
        from utils.confusion_plot import save_confusion_matrix

        root, classes = self.root, self.info['classes']
        total = np.sum([t['metrics']['confusion_matrix'] for t in self.tiles], axis=0).tolist()
        require(global_metrics['confusion_matrix'] == total and len(self.index) == len(self.data)
                and len(self.tiles) == len(self.extents), 'Global confusion or export length mismatch')
        m = metrics(total, classes, self.info['group'])
        identity = dict(domain=self.cfg['domain'], view=self.cfg['view'], input_sha256=self.inputs.hexdigest(),
                        gt_sha256=self.truth.hexdigest(), spatial_sha256=digest([self.extents, self.index]),
                        mapping=self.cfg['loader']['label_remap'], classes=classes, palette=self.cfg['palette'],
                        normalization=self.cfg['loader']['normalization'], ignore_index=255, valid_pixels=m['valid_pixels'])
        context = dict(direction=self.info['name_dataset'], mode=self.info['mode'], seed=self.info['seed'],
                       inference_role='student', view=self.cfg['view'],
                       split=self.data.split, unit='fraction')
        table(root / 'per_class_metrics.csv', [dict(context, class_name=c, **v) for c, v in zip(classes, m['per_class'])])
        table(root / 'per_tile_metrics.csv', [dict(context, tile_id=t['tile_id'], height=t['height'], width=t['width'],
              patches=t['patch_count'], **{k: t['metrics'][k] for k in (*SCORES, 'valid_pixels')}) for t in self.tiles])
        table(root / 'confusion_matrix.csv', [dict({'gt/pred': name}, **dict(zip(classes, row)))
                                              for name, row in zip(classes, total)])
        title = (f"{context['direction']} / {context['mode']} / seed {context['seed']}\n"
                 f"{self.data.split} / {self.cfg['domain']} {self.cfg['view']} / GT row (%)")
        save_confusion_matrix(root / 'confusion_matrix.png', classes, total, title=title)
        full = not self.color_patches_only
        write_json(root / 'prediction_index.json', dict(tiles=self.extents, patches=self.index,
                   tile_index='tile_prediction_index/<tile_id>.tif' if full else None,
                   tile_color='tile_prediction/<tile_id>.png' if full else None,
                   gt='tile_gt/<tile_id>.png' if full else None,
                   patch_index='target_prediction_index/<stem>.tif' if self.patches and full else None,
                   patch_color='target_prediction/<stem>.png' if self.patches else None))
        return m, identity
