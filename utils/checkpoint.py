"""Atomic checkpoint writes and RNG state for cross-domain training."""

import math
import random
import shutil

import numpy as np
import torch

from .logging_utils import atomic_file


def capture_rng(generators, device):
    algorithm, keys, offset, has_gauss, gaussian = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (algorithm, keys.tolist(), offset, has_gauss, gaussian),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device) if device is not None else None,
            'loaders': {name: generator.get_state() for name, generator in generators.items()}}


def restore_rng(state, generators, device):
    if state['loaders'].keys() != generators.keys() or (state['cuda'] is None) != (device is None):
        raise ValueError('Checkpoint random state does not match the current loaders or device type')
    algorithm, keys, offset, has_gauss, gaussian = state['numpy']
    random.setstate(state['python'])
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), offset, has_gauss, gaussian))
    torch.set_rng_state(state['torch'])
    if device is not None:
        torch.cuda.set_rng_state(state['cuda'], device=device)
    for name, generator in generators.items():
        generator.set_state(state['loaders'][name])


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free
    # The existing checkpoint remains in place until its temporary replacement is complete.
    required = math.ceil(tensor_bytes(payload) * 1.1) + 64 * 1024**2
    if free < required:
        raise OSError(f'{path}: checkpoint needs approximately {required} free bytes, only {free} available')
    with atomic_file(path, 'wb') as stream:
        torch.save(payload, stream)


def _file_identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def remove_previous_best(previous):
    """Remove only the exact file this run published at the previous best path."""
    path, identity = previous
    try:
        if _file_identity(path) != identity:
            return False
        path.unlink()
    except FileNotFoundError:
        pass
    return True
