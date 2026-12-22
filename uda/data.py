"""Resumable independent Train streams and supervised view resolution."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from datasets import build_dataset
from datasets.rs_views import VIEWS
from datasets.uda_dataset import TargetTrainDataset, checked_path
from uda import srcs
from uda.config import DINO, HIERA, PROJECT, plan, require
from utils.inference import check_hiera_size


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def _seed(*parts):
    return int(_digest(parts)[:15], 16)


def _seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def labeled_config(task, info, role):
    """Resolve one supervised view, without constructing any split."""
    spec = info[role]
    root = Path(spec['root'])
    domain, view = spec['domain'], spec['view']
    if domain == 'vaihingen':
        path = PROJECT / 'configs/datasets/vaihingen.json'
    else:
        path = checked_path(info['datasets_root'], root / 'metadata' / (view + '.json'))
    cfg = json.loads(path.read_text(encoding='utf-8'))
    if domain == 'vaihingen':
        cfg.setdefault('domain', 'vaihingen')
        cfg.setdefault('view', 'irrg')
    require((cfg['dataset_name'], cfg['domain'], cfg['view']) == (spec['dataset'], domain, view)
            and (cfg['img_dir'], cfg['channel_order']) == VIEWS[view], f'{path}: labeled domain/view mismatch')
    loader = cfg['loader']
    require(cfg['ann_dir'] == 'ann_dir' and cfg['metadata_dir'] == 'metadata'
            and cfg['split_manifest'] == 'metadata/split_manifest.json'
            and loader['patch_metadata'] == 'patch_metadata.csv', f'{path}: unexpected labeled paths')
    require(cfg['classes'] == info['classes'] and cfg['num_classes'] == 5 and cfg['ignore_index'] == 255
            and loader['normalization'] == task['normalization'], f'{path}: incompatible labeled semantics')
    if task['group'] == 'isprs':
        require(loader['label_remap'] == {'5': 255} and cfg['source_labels']['classes'] == cfg['classes'] + ['clutter'],
                f'{path}: incompatible ISPRS labels')
    else:
        mapping = {'0': 255, '1': 0, '2': 1, '3': 2, '4': 3, '5': 4, '255': 255}
        raw = cfg['label_encoding'] == 'raw'
        require(cfg['label_encoding'] in ('raw', 'reduced') and loader['label_remap'] == (mapping if raw else {})
                and cfg['source_labels']['classes'] == (['void'] if raw else []) + cfg['classes'],
                f'{path}: incompatible NGMSeg labels')
    require(loader['val']['spatial_mode'] == 'native' and loader['train']['spatial_mode'] ==
            ('native' if task['group'] == 'ngmseg' else 'random_crop'), f'{path}: invalid labeled geometry')
    if info.get('backbone') != DINO:
        check_hiera_size(cfg['clip_size'][::-1])
        check_hiera_size(loader['train'].get('crop_size', cfg['clip_size'][::-1]))
    cfg['data_root'] = str(root)
    return cfg


def _source(task, info):
    cfg = labeled_config(task, info, 'source')
    root = Path(cfg['data_root'])
    train = build_dataset(cfg, split='train', data_root=root, with_labels=True)
    require(train.patch_metadata, 'Source Train requires tile metadata')
    splits = json.loads((root/cfg['split_manifest']).read_text(encoding='utf-8'))['splits']
    tiles = set(map(str, splits['train']))
    require(tiles.isdisjoint(map(str, splits['val'])) and tiles ==
            {str(p['tile_id']) for p in train.patch_metadata.values()}, 'Source Train/Val inventory mismatch')
    return cfg, train


class _SourceSamples(Dataset):
    """Scope the Python RNG used by the existing 02H transform to one sample."""

    def __init__(self, dataset, attempts=1):
        self.dataset, self.attempts = dataset, attempts

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        index, seed, *selected = key
        state = random.getstate()
        try:
            if selected:
                return srcs.crop(self.dataset, index, seed, selected[0], self.attempts, _seed)
            random.seed(seed)
            return self.dataset[index]
        finally:
            random.setstate(state)


class _Batches:
    def __init__(self, dataset, role, size, seed, options, index=None):
        self.index = index
        require(type(size) is int and size > 0 and len(dataset), f'{role}: invalid batch size or empty split')
        self.dataset, self.size = dataset, size
        self.seed = _seed(seed, role)
        self.options = options
        self.length = (len(dataset) + size - 1) // size
        self.iterator = None

    def position(self, delivered):
        epoch, batch = divmod(delivered, self.length)
        return dict(epoch=epoch, batch=batch)

    def take(self, delivered):
        epoch, offset = divmod(delivered, self.length)
        if self.iterator is None or not offset:
            generator = torch.Generator().manual_seed(_seed(self.seed, epoch))
            if self.index is None:
                order = torch.randperm(len(self.dataset), generator=generator).tolist()
                keys = [(i, _seed(self.seed, epoch, pos)) for pos, i in enumerate(order) if pos >= offset*self.size]
            else:
                keys = []
                for pos in range(offset*self.size, len(self.dataset)):
                    seed = _seed(self.seed, epoch, pos)
                    index, selected = self.index.draw(_seed(seed, 'draw'))
                    keys.append((index, seed, selected))
            self.iterator = iter(DataLoader(self.dataset, batch_size=self.size, sampler=keys, drop_last=False,
                                            generator=generator, **self.options))
        return next(self.iterator)


class TargetBatches(_Batches):
    """One source epoch per iterator, continuous target sample cursor across all tails."""

    def __init__(self, dataset, size, seed, options, source_size):
        super().__init__(dataset, 'target', size, seed, options)
        self.source_size = source_size
        self.length = (source_size + size - 1) // size

    def position(self, delivered):
        epoch, batch = divmod(delivered, self.length)
        cursor = epoch*self.source_size + batch*self.size
        cycle, offset = divmod(cursor, len(self.dataset))
        return dict(epoch=cycle, offset=offset, cursor=cursor)

    def batches(self, delivered):
        cursor = self.position(delivered)['cursor']
        remaining = self.source_size - (delivered % self.length)*self.size
        order = None
        while remaining:
            keys = []
            for _ in range(min(self.size, remaining)):
                cycle, offset = divmod(cursor, len(self.dataset))
                if order is None or offset == 0:
                    order = list(range(len(self.dataset)))
                    random.Random(_seed(self.seed, 'shuffle', cycle)).shuffle(order)
                keys.append((order[offset], _seed(self.seed, 'weak', cursor)))
                cursor += 1
            remaining -= len(keys)
            yield keys

    def take(self, delivered):
        if self.iterator is None or delivered % self.length == 0:
            generator = torch.Generator().manual_seed(_seed(self.seed, delivered))
            self.iterator = iter(DataLoader(self.dataset, batch_sampler=self.batches(delivered),
                                            generator=generator, **self.options))
        return next(self.iterator)


class TrainStream:
    def __init__(self, task, info, source_batch_size, target_batch_size, num_workers, pin_memory, recipe):
        require(type(num_workers) is int and num_workers >= 0, 'Invalid num_workers')
        options = dict(num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=_seed_worker)
        seed = info['seed']
        self.source_config, self.source_train = _source(task, info)
        train = self.source_train
        self._streams = {'source': _Batches(_SourceSamples(train), 'source', source_batch_size, seed, options)}
        cfg = self.source_config
        policy = {key: cfg[key] for key in ('domain', 'view', 'channel_order', 'classes', 'source_labels',
                                            'ignore_index', 'image_suffix', 'label_suffix', 'clip_size',
                                            'reduce_zero_label', 'loader')}
        self.source_identity = dict(policy=deepcopy(policy), seed=seed, batch_size=source_batch_size,
                                    workers=num_workers, spatial_sha256=_digest(train.patch_metadata))
        self._identity = dict(version=1, mode=info['mode'], task_id=info['task_id'], direction=info['name_dataset'],
                              source=self.source_identity)
        if info['mode'] == 'uda':
            require(source_batch_size == target_batch_size and recipe, 'UDA requires paired streams')
            index = srcs.SourceIndex(train, _digest(self.source_identity), recipe['srcs'], info['task_id'])
            self.srcs_identity = index.identity
            self._identity.update(version=2, srcs_sha256=_digest(index.identity))
            attempts = recipe['srcs']['attempts'] if task['group'] == 'isprs' else 1
            self._streams['source'] = _Batches(_SourceSamples(train, attempts), 'source', source_batch_size,
                                               seed, options, index)
            target = TargetTrainDataset(task, info, cfg['loader']['train'])
            self._streams['target'] = TargetBatches(target, target_batch_size, seed, options, len(train))
            self._identity['target'] = dict(domain=target.spec['domain'], view=target.spec['view'],
                                            batch_size=target_batch_size, records_sha256=_digest(target.records),
                                            geometry=target.geometry, photo=target.photo,
                                            normalization=deepcopy(task['normalization']))
        self.delivered = 0

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = {role: stream.take(self.delivered) for role, stream in self._streams.items()}
        except Exception:
            # A failed second read must not advance the first stream on retry.
            for stream in self._streams.values():
                stream.iterator = None
            raise
        self.delivered += 1
        batch.setdefault('target', None)
        return batch

    @property
    def target_size(self):
        return len(self._streams['target'].dataset)

    @property
    def target_records(self):
        return self._streams['target'].dataset.records

    def _state(self, delivered):
        positions = {role: stream.position(delivered) for role, stream in self._streams.items()}
        return dict(identity=deepcopy(self._identity), delivered=delivered, positions=positions)

    def state_dict(self):
        return self._state(self.delivered)

    def load_state_dict(self, state):
        n = state.get('delivered') if isinstance(state, dict) else None
        require(type(n) is int and n >= 0 and _digest(state) == _digest(self._state(n)),
                'Incompatible direction, input policy, manifest or delivered batch position')
        self.delivered = n
        for stream in self._streams.values():
            stream.iterator = None


def build_train_stream(task, mode='source_only', seed=2026, source_batch_size=1, target_batch_size=1,
                       num_workers=0, pin_memory=False, datasets_root=None, recipe=None, backbone=HIERA):
    info = plan(task, mode, seed, datasets_root, backbone=backbone)
    return TrainStream(task, info, source_batch_size, target_batch_size, num_workers, pin_memory, recipe)


def guard_target_train(root):
    """Smoke-only file audit. Linux forked loader workers inherit the same guard."""
    import os
    import sys

    root = os.path.abspath(root)
    forbidden = tuple(os.path.join(root, name, 'train') for name in ('ann_dir', 'ann_dir_rgb'))

    def guard(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'os.walk') and args and isinstance(args[0], (str, bytes)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if any(path == p or path.startswith(p+os.sep) for p in forbidden):
                raise RuntimeError(f'Target Train label access forbidden: {path}')
    sys.addaudithook(guard)


def audit_tail(stream):
    """Read the actual last source and paired target batch without advancing delivery."""
    source, target = (stream._streams[k] for k in ('source', 'target'))
    delivered = source.length - 1
    before = stream.state_dict()
    for stream_part in (source, target):
        require(stream_part.iterator is None, 'Tail audit must precede iteration')
    try:
        src, tgt = source.take(delivered), target.take(delivered)
        size = len(source.dataset) - delivered*source.size
        require(len(src['image']) == len(tgt['image']) == size and src['image'].shape == tgt['image'].shape
                and set(tgt) == {'image', 'valid_mask', 'meta'}, 'Tail pairing or target access violation')
        require(before == stream.state_dict(), 'Tail audit changed delivery')
        return dict(size=size, source=src['meta']['stem'], target=tgt['meta']['sample_id'])
    finally:
        source.iterator = target.iterator = None
