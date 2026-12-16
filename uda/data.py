"""Resumable independent Train streams and ordered, native source validation."""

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
from uda.config import PROJECT, plan, require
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
            and (cfg['img_dir'], cfg['channel_order']) == VIEWS[view], f'{path}: source domain/view mismatch')
    loader = cfg['loader']
    require(cfg['ann_dir'] == 'ann_dir' and cfg['metadata_dir'] == 'metadata'
            and cfg['split_manifest'] == 'metadata/split_manifest.json'
            and loader['patch_metadata'] == 'patch_metadata.csv', f'{path}: unexpected source paths')
    require(cfg['classes'] == info['classes'] and cfg['num_classes'] == 5 and cfg['ignore_index'] == 255
            and loader['normalization'] == task['normalization'], f'{path}: incompatible source semantics')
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
            ('native' if task['group'] == 'ngmseg' else 'random_crop'), f'{path}: invalid source geometry')
    check_hiera_size(cfg['clip_size'][::-1])
    check_hiera_size(loader['train'].get('crop_size', cfg['clip_size'][::-1]))
    cfg['data_root'] = str(root)
    return cfg


def _source(task, info):
    cfg = labeled_config(task, info, 'source')
    root = Path(cfg['data_root'])
    train, val = [build_dataset(cfg, split=s, data_root=root, with_labels=True) for s in ('train', 'val')]
    require(train.patch_metadata and val.patch_metadata, 'Source Train and Val require tile metadata')
    return cfg, train, val


class _SourceSamples(Dataset):
    """Scope the Python RNG used by the existing 02H transform to one sample."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        index, seed = key
        state = random.getstate()
        try:
            random.seed(seed)
            return self.dataset[index]
        finally:
            random.setstate(state)


class _Batches:
    def __init__(self, dataset, role, size, seed, options):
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
            order = torch.randperm(len(self.dataset), generator=generator).tolist()
            keys = [(i, _seed(self.seed, epoch, pos)) for pos, i in enumerate(order) if pos >= offset*self.size]
            self.iterator = iter(DataLoader(self.dataset, batch_size=self.size, sampler=keys, drop_last=False,
                                            generator=generator, **self.options))
        return next(self.iterator)


class TrainStream:
    def __init__(self, task, info, source_batch_size, target_batch_size, num_workers, pin_memory):
        require(type(num_workers) is int and num_workers >= 0, 'Invalid num_workers')
        options = dict(num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=_seed_worker)
        seed = info['seed']
        self.source_config, self.source_train, self.source_val = _source(task, info)
        train, val = self.source_train, self.source_val
        ordered = sorted(range(len(val)), key=lambda i: (val.patch_metadata[val.stems[i]]['tile_id'], val.stems[i]))
        self.source_val_loader = DataLoader(val, batch_size=1, sampler=ordered,
                                            generator=torch.Generator().manual_seed(_seed(seed, 'val')), **options)
        self._streams = {'source': _Batches(_SourceSamples(train), 'source', source_batch_size, seed, options)}
        cfg = self.source_config
        policy = {key: cfg[key] for key in ('domain', 'view', 'channel_order', 'classes', 'source_labels',
                                            'ignore_index', 'image_suffix', 'label_suffix', 'clip_size',
                                            'reduce_zero_label', 'loader')}
        self.source_identity = dict(policy=deepcopy(policy), seed=seed, batch_size=source_batch_size,
                                    workers=num_workers, spatial_sha256=_digest([train.patch_metadata, val.patch_metadata]))
        self._identity = dict(version=1, mode=info['mode'], task_id=info['task_id'], direction=info['name_dataset'],
                              source=self.source_identity)
        if info['mode'] == 'ema':
            target = TargetTrainDataset(task, info)
            self._streams['target'] = _Batches(target, 'target', target_batch_size, seed, options)
            self._identity['target'] = dict(domain=target.spec['domain'], view=target.spec['view'],
                                            batch_size=target_batch_size, records_sha256=_digest(target.records),
                                            geometry=deepcopy(task['target_geometry']), photo=target.photo,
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
                       num_workers=0, pin_memory=False, datasets_root=None):
    info = plan(task, mode, seed, datasets_root)
    return TrainStream(task, info, source_batch_size, target_batch_size, num_workers, pin_memory)
