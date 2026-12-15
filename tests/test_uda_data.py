"""In-memory raster, I/O boundary and delivered-batch tests. No model or prepared data."""

import builtins
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import random
import stat
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uda.config import PROJECT, list_configs, plan

try:
    import numpy as np
    from PIL import Image
    import torch
except ImportError:
    torch = None

if torch is not None:
    from datasets import build_dataset
    from datasets.rs_views import base_config, view_config
    from datasets.transforms import SegmentationTransform
    from datasets.uda_dataset import TargetTrainDataset, checked_path
    from uda.data import build_train_stream


MOUNT = PROJECT / 'in-memory-mount'


def records(spec, count=4, size=32):
    prefix = {'ngmseg': '11', 'potsdam': 'area2_10', 'vaihingen': 'area10'}[spec['dataset']]
    folder = 'img_dir' if spec['view'] == 'irrg' else 'rgb_dir'
    for i in range(count):
        stem = f'{prefix}_{i}_0_{i+size}_{size}'
        yield dict(dataset=spec['dataset'], domain=spec['domain'], view=spec['view'], sample_id=stem,
                   image=f'{folder}/train/{stem}.tif', tile_id=prefix.replace('area', ''),
                   width=size, height=size, source_window=[i, 0, i+size, size])


@contextmanager
def guard(info, rows, pixels=None):
    """Intercept actual filesystem calls under the target, serving permitted bytes only in memory."""
    spec = info['target']
    root = Path(spec['root'])
    allowed = {}
    dirs = set()
    seen = []
    legacy = spec['domain'] == 'vaihingen'
    if spec['active']:
        if not legacy:
            index = root / 'metadata' / ('train_images_' + spec['view'] + '.jsonl')
            allowed[index] = ''.join(json.dumps(r) + '\n' for r in rows)
        for row in rows:
            if pixels is not None:
                buf = io.BytesIO()
                Image.fromarray(pixels).save(buf, format='TIFF')
                allowed[root / row['image']] = buf.getvalue()
        for path in allowed:
            dirs.update(path.parents)
    scope = root.parent if spec['dataset'] != 'ngmseg' else root

    def intercept(original, action):
        def call(arg, *args, **kwargs):
            if isinstance(arg, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(arg))
                if path == scope or scope in path.parents or (path in dirs and MOUNT in path.parents):
                    seen.append((action, path))
                    if action == 'stat' and (path in allowed or path in dirs):
                        return SimpleNamespace(st_mode=stat.S_IFREG if path in allowed else stat.S_IFDIR, st_nlink=1)
                    if action == 'open' and path in allowed:
                        value = allowed[path]
                        return io.StringIO(value) if isinstance(value, str) else io.BytesIO(value)
                    if action == 'list' and legacy and spec['active'] and path == root / 'img_dir/train':
                        return iter(allowed)
                    raise AssertionError(f'Forbidden target {action}: {path}')
            return original(arg, *args, **kwargs)
        return call

    with ExitStack() as stack:
        for module, name, action in [(builtins, 'open', 'open'), (io, 'open', 'open'),
                                     (os, 'stat', 'stat'), (os, 'lstat', 'stat'),
                                     (os, 'scandir', 'enumerate'), (os, 'listdir', 'enumerate'),
                                     (Path, 'iterdir', 'list'), (Path, 'stat', 'stat'), (Path, 'lstat', 'stat')]:
            stack.enter_context(patch.object(module, name, intercept(getattr(module, name), action)))
        yield seen


class Samples:
    def __init__(self, split):
        self.stems = ['z', 'b', 'a', 'c', 'd'] if split == 'train' else ['z', 'a', 'c']
        self.patch_metadata = {s: dict(tile_id='1' if s == 'a' else '2') for s in self.stems}
        self.split = split
        cfg = base_config('vaihingen')['loader']
        settings = dict(cfg[split])
        if split == 'train':
            settings['crop_size'] = [32, 32]
        self.transform = SegmentationTransform(settings, cfg['normalization'], split, 255)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = np.arange(64*64*3, dtype=np.uint8).reshape(64, 64, 3)
        sample = self.transform(x, x[:, :, 0] % 5, self.stems[i])
        sample['meta'].update(stem=self.stems[i], tile_id=self.patch_metadata[self.stems[i]]['tile_id'])
        return sample


def source(cfg, split, data_root, with_labels):
    if not with_labels or split not in ('train', 'val') or Path(cfg['data_root']) != data_root:
        raise AssertionError('Unexpected supervised access')
    return Samples(split)


@unittest.skipIf(torch is None, 'Requires torch, numpy and Pillow')
class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {t['task_id']: t for t in list_configs()}

    def setUp(self):
        self.pixels = np.arange(64*64*3, dtype=np.uint8).reshape(64, 64, 3)
        self.pixels[:10] = 0
        self.task = deepcopy(self.tasks['A1'])
        self.task['target_geometry']['crop_size'] = [32, 32]
        self.info = plan(self.task, 'ema', datasets_root=MOUNT)
        self.rows = list(records(self.info['target'], size=64))
        mock_source = patch('uda.data.build_dataset', side_effect=source)
        mock_source.start()
        self.addCleanup(mock_source.stop)

    def stream(self, mode='ema', **kwargs):
        return build_train_stream(self.task, mode, datasets_root=MOUNT, source_batch_size=2,
                                  target_batch_size=3, **kwargs)

    def test_guard_negative_controls(self):
        root = Path(self.info['target']['root'])
        with guard(self.info, self.rows):
            for operation in (lambda: (root / 'ann_dir/train/x.tif').open('rb'),
                              lambda: (root / 'metadata/dataset_summary.json').stat(),
                              lambda: list((root / 'img_dir/val').iterdir()),
                              lambda: os.scandir(root / 'rgb_dir/train'),
                              lambda: open(root / 'metadata/irrg.json')):
                with self.assertRaises(AssertionError):
                    operation()
        with self.assertRaisesRegex(ValueError, 'Train requires'):
            build_dataset({}, split='train', with_labels=False)

    def test_source_only_isolation_and_equivalence(self):
        for first, second in [('A1', 'A3'), ('C2', 'C3')]:
            task = self.tasks[first]
            info = plan(task, datasets_root=MOUNT)
            with ExitStack() as stack:
                if first == 'C2':
                    cfg = view_config(base_config('ngmseg'), '.', 'irrg', area='26', size=(64, 64), encoding='raw')
                    stack.enter_context(patch('uda.data.checked_path', return_value=SimpleNamespace(
                        read_text=lambda **kw: json.dumps(cfg))))
                seen = stack.enter_context(guard(info, []))
                stack.enter_context(patch('uda.data.TargetTrainDataset', side_effect=AssertionError))
                streams = [build_train_stream(self.tasks[k], datasets_root=MOUNT) for k in (first, second)]
                self.assertEqual(streams[0].source_identity, streams[1].source_identity)
                for _ in range(3):
                    a, b = map(next, streams)
                    self.assertIsNone(a['target'])
                    self.assertTrue(torch.equal(a['source']['image'], b['source']['image']))
                self.assertNotIn('target', streams[0].state_dict()['identity'])
                self.assertEqual(seen, [])

    def test_allowed_io_and_legacy_headers(self):
        for key in ('A1', 'A2', 'A3', 'A4', 'C1', 'C2', 'C3', 'C4'):
            task = deepcopy(self.tasks[key])
            if task['group'] == 'isprs':
                task['target_geometry']['crop_size'] = [32, 32]
            info = plan(task, 'ema', datasets_root=MOUNT)
            rows = list(records(info['target'], count=2, size=64))
            with self.subTest(task=key), guard(info, rows, self.pixels) as seen:
                data = TargetTrainDataset(task, info)
                self.assertEqual(len(data), 2)
                opens = [p.suffix for event, p in seen if event == 'open']
                self.assertEqual(opens, ['.tif', '.tif'] if key in ('A2', 'A4') else ['.jsonl'])
                sample = data[0, 42]
                self.assertEqual(sum(a == 'open' and p.suffix == '.tif' for a, p in seen), opens.count('.tif') + 1)
                self.assertEqual(set(sample), {'weak', 'strong', 'valid_mask', 'meta'})
                self.assertEqual(sample['meta']['view'], info['target']['view'])
                self.assertFalse({'label', 'gt', 'label_path', 'ignore_pixels'} & sample['meta'].keys())
                self.assertTrue(sample['valid_mask'].all())
                self.assertEqual(sample['weak'].shape[-1], 32 if key.startswith('A') else 64)

    def test_reject_records_before_image_access(self):
        row = self.rows[0]
        variants = [dict(label='bad'), dict(view='rgb'), dict(dataset='vaihingen'), dict(domain='ZN_26'),
                    dict(tile_id='9'), dict(source_window=[0, 1, 64, 65]), dict(width=63)]
        for path in ('/tmp/a.tif', 'D:/bad.tif', '../train/file.tif', row['image'] + '.aux.xml',
                     row['image'].replace('img_dir', 'ann_dir'), row['image'].replace('train', 'val'),
                     row['image'].replace('/', '\\'), row['image'].replace('train', 'train/../train')):
            variants.append(dict(image=path))
        for rows in [[], [row, row]] + [[dict(row, **change)] for change in variants]:
            with self.subTest(rows=rows), guard(self.info, rows), self.assertRaisesRegex(ValueError, 'A1/potsdam'):
                TargetTrainDataset(self.task, self.info)
        with patch.object(Path, 'lstat', return_value=SimpleNamespace(st_mode=stat.S_IFLNK)), \
                self.assertRaisesRegex(ValueError, 'Linked'):
            checked_path(MOUNT, MOUNT / 'folder' / 'x.tif')

    def test_native_hiera_size(self):
        task = self.tasks['C2']
        info = plan(task, 'ema', datasets_root=MOUNT)
        with guard(info, list(records(info['target'], size=35))), self.assertRaisesRegex(ValueError, 'Hiera.*35'):
            TargetTrainDataset(task, info)

    def test_shared_crop_and_photometry_reference(self):
        for prob in (0., 1.):
            self.task['target_photometric']['prob'] = prob
            with guard(self.info, self.rows, self.pixels):
                data = TargetTrainDataset(self.task, self.info)
                sample = data[0, 17]
            meta = sample['meta']
            x, y, right, bottom = meta['crop_bbox'].tolist()
            crop = self.pixels[y:bottom, x:right]
            adjusted = np.round(np.clip(crop.astype(np.float32)*meta['contrast_factor']
                                        + 255*meta['brightness_factor'], 0, 255))
            for key, array in [('weak', crop), ('strong', adjusted)]:
                expected = (array.astype(float)/255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                np.testing.assert_allclose(sample[key].numpy(), expected.transpose(2, 0, 1), atol=1e-6)
            self.assertEqual(torch.equal(sample['weak'], sample['strong']), not prob)
            self.assertNotEqual(sample['weak'].data_ptr(), sample['strong'].data_ptr())
            self.assertEqual(sample['valid_mask'].dtype, torch.bool)

    def test_geometry_only_padding(self):
        self.task['target_geometry']['crop_size'] = [96, 96]
        with guard(self.info, self.rows, self.pixels):
            sample = TargetTrainDataset(self.task, self.info)[0, 17]
        valid = sample['valid_mask']
        self.assertTrue(valid[:64, :64].all())
        self.assertEqual(valid.sum().item(), 64**2)
        for key in ('weak', 'strong'):
            self.assertEqual(sample[key][:, ~valid].count_nonzero().item(), 0)

    def test_independent_epochs_validation_and_resume(self):
        self.task['target_geometry']['crop_size'] = [64, 64]
        self.task['target_photometric']['prob'] = 1.
        with guard(self.info, self.rows, self.pixels):
            initial = random.getstate(), np.random.get_state(), torch.get_rng_state()
            only, ema = self.stream('source_only'), self.stream()
            val = list(ema.source_val_loader)
            self.assertEqual([b['meta']['tile_id'] for b in val], [['1'], ['2'], ['2']])
            self.assertEqual(only.source_identity, ema.source_identity)
            for i in range(8):
                source_batch = next(only)['source']
                pair = next(ema)
                s, t = pair['source'], pair['target']
                self.assertTrue(torch.equal(s['image'], source_batch['image']))
                for k in ('stem', 'crop_bbox'):
                    self.assertEqual(str(s['meta'][k]), str(source_batch['meta'][k]))
                self.assertEqual(s['image'].shape, ((2, 2, 1)[i % 3], 3, 32, 32))
                self.assertEqual(t['weak'].shape, ((3, 1)[i % 2], 3, 64, 64))
                if i == 2:
                    state = json.loads(json.dumps(ema.state_dict()))
                    resumed = self.stream()
                    resumed.load_state_dict(state)
                elif i > 2:
                    again = next(resumed)
                    self.assertTrue(torch.equal(s['image'], again['source']['image']))
                    self.assertTrue(torch.equal(t['strong'], again['target']['strong']))
                    self.assertEqual(t['meta']['sample_id'], again['target']['meta']['sample_id'])
            self.assertEqual(initial[0], random.getstate())
            np.testing.assert_equal(initial[1], np.random.get_state())
            self.assertTrue(torch.equal(initial[2], torch.get_rng_state()))
            self.assertNotIn('SAM2UNet', sys.modules)

    def test_state_identity_and_rejection(self):
        with guard(self.info, self.rows, self.pixels):
            stream = self.stream()
            next(stream)
            state = stream.state_dict()
            for field, value in [('delivered', -1), ('delivered', True), ('positions', {})]:
                with self.assertRaises(ValueError):
                    stream.load_state_dict(dict(state, **{field: value}))
            for key in ('task_id', 'direction', 'target', 'source'):
                bad = deepcopy(state)
                bad['identity'][key] = 'different'
                with self.assertRaises(ValueError):
                    stream.load_state_dict(bad)
            self.task['target_photometric']['prob'] = 0
            changed = self.stream()
            with self.assertRaises(ValueError):
                changed.load_state_dict(state)
            self.assertEqual(stream.source_identity, changed.source_identity)
            self.assertNotIn(str(MOUNT), str(state))
        self.task['target_photometric']['prob'] = 0.25
        with guard(self.info, self.rows[::-1], self.pixels):
            self.stream().load_state_dict(state)
        with guard(self.info, self.rows[:-1], self.pixels), self.assertRaises(ValueError):
            self.stream().load_state_dict(state)

    def test_worker_prefetch_does_not_advance_resume(self):
        stream = self.stream('source_only', num_workers=1)
        next(stream)
        state = stream.state_dict()
        expected = next(stream)['source']
        del stream
        self.assertEqual(state['positions']['source'], {'epoch': 0, 'batch': 1})
        resumed = self.stream('source_only', num_workers=1)
        resumed.load_state_dict(state)
        actual = next(resumed)['source']
        self.assertEqual(expected['meta']['stem'], actual['meta']['stem'])
        self.assertTrue(torch.equal(expected['image'], actual['image']))
