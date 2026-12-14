"""Atomic weights and complete-epoch checkpoints for supervised SAM2-UNet runs."""

import math
import random
import shutil

import numpy as np
import torch

from .logging_utils import atomic_file


FORMAT_VERSION = 1
LATEST_CHECKPOINT = 'latest.pth'
LEGACY_BEST_CHECKPOINT = 'best_mIoU.pth'


def best_checkpoint_name(epoch):
    return f'best_mIoU_epoch_{epoch}.pth'


def checkpoint_work_dir(source):
    if source.name in ('last.pth', 'best.pth') and source.parent.name == 'checkpoints':
        return source.parent.parent
    return source.parent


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


def load_checkpoint(path, kind):
    # Use only trusted checkpoints from this project. RNG state uses primitives and tensors.
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(payload, dict) or payload.get('format_version') != FORMAT_VERSION
            or payload.get('kind') != kind):
        raise ValueError(f'{path}: expected a project {kind} checkpoint (format {FORMAT_VERSION})')
    required = {'model_state_dict', 'identity', 'metadata', 'progress', 'run_id'}
    if kind == 'last':
        required |= {'optimizer', 'scheduler', 'scaler', 'rng', 'experiment_config'}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f'{path}: checkpoint is missing {sorted(missing)}')
    return payload


def validate_resume(payload, identity, max_epochs, iterations_per_epoch, precision):
    old = payload['identity']
    mismatches = [key for key in sorted(old.keys() | identity.keys()) if old.get(key) != identity.get(key)]
    if mismatches:
        raise ValueError(f'Checkpoint protocol differs for: {", ".join(mismatches)}')
    progress = payload['progress']
    epoch = progress['epoch']
    if type(epoch) is not int or not 0 < epoch < max_epochs:
        raise ValueError(f'Checkpoint epoch {epoch} has no remaining epochs in the original {max_epochs}-epoch schedule')
    if (progress['global_iter'] != epoch * iterations_per_epoch
            or not 0 < progress['optimizer_updates'] <= progress['global_iter']):
        raise ValueError('Checkpoint iteration counts do not describe a completed training epoch')
    if payload['scheduler']['last_epoch'] != epoch or payload['scheduler']['T_max'] != max_epochs:
        raise ValueError('Checkpoint scheduler does not match the completed epoch and cosine schedule')
    if (payload['scaler'] is not None) != (precision == 'fp16'):
        raise ValueError('Checkpoint GradScaler does not match the requested precision')
    best_epoch, score, origin = (progress[key] for key in ('best_epoch', 'best_val_miou', 'best_run_id'))
    if best_epoch is None:
        if score is not None or origin is not None:
            raise ValueError('Checkpoint best state is inconsistent')
    elif (type(best_epoch) is not int or not 0 < best_epoch <= epoch
          or type(score) not in (int, float) or not 0 <= score <= 1 or not origin):
        raise ValueError('Checkpoint best state is invalid')
    elif best_epoch == epoch and origin != payload['run_id']:
        raise ValueError('The newest best must belong to the run that completed its epoch')


def is_better(score, best):
    return score is not None and (best is None or score > best)


def best_payload(checkpoint):
    fields = ('format_version', 'model_state_dict', 'identity', 'metadata', 'progress', 'run_id')
    return {**{key: checkpoint[key] for key in fields}, 'kind': 'best'}


def _file_identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def save_best_checkpoint(path, checkpoint):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to replace an existing best checkpoint: {path}')
    save_checkpoint(path, best_payload(checkpoint))
    return path, _file_identity(path)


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


def inherit_best(last, source, destination):
    """Copy the historical best or recover it from the newest complete epoch."""
    progress = last['progress']
    if progress['best_epoch'] is None:
        return
    if progress['best_epoch'] == progress['epoch']:
        # last is published first. Its model is authoritative if a best write was interrupted.
        best = last
    else:
        legacy_names = ('best.pth', LEGACY_BEST_CHECKPOINT)
        if source.name != 'last.pth':
            legacy_names = legacy_names[::-1]
        names = (best_checkpoint_name(progress['best_epoch']), *legacy_names)
        candidates = [source.with_name(name) for name in names]
        best_path = next((path for path in candidates if path.is_file()), candidates[0])
        best = load_checkpoint(best_path, 'best')
        fields = ('best_epoch', 'best_val_miou', 'best_run_id')
        if (best['identity'] != last['identity']
                or best['run_id'] != progress['best_run_id']
                or best['progress']['epoch'] != progress['best_epoch']
                or any(best['progress'][key] != progress[key] for key in fields)):
            raise ValueError(f'{best_path}: historical best does not match the resume checkpoint')
    return save_best_checkpoint(destination, best)
