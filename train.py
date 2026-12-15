"""CUDA training and independent tile-level validation for supervised SAM2-UNet."""

import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from datasets.rs_dataset import read_raster
from datasets.transforms import SegmentationTransform, validate_size
from tools.prepare_vaihingen import colorize_labels, label_colors
from utils.checkpoint import (FORMAT_VERSION, LATEST_CHECKPOINT, LEGACY_BEST_CHECKPOINT, best_checkpoint_name, capture_rng,
                              checkpoint_work_dir, inherit_best, is_better, load_checkpoint, remove_previous_best,
                              restore_rng, save_best_checkpoint, save_checkpoint, validate_resume)
from utils.inference import TileAccumulator, check_hiera_size, infer_logits, slide_windows
from utils.logging_utils import (atomic_file, claim_output_dirs, environment_info, format_log_value, format_log_values,
                                 log_configuration, peak_memory_mib, run_logger, timestamp, write_json)
from utils.losses import HEADS, LOSS_FIELDS, DeepSupervisionCE, PixelLossTotals
from utils.metrics import MulticlassConfusion


PROJECT_ROOT = Path(__file__).resolve().parent
AMP_DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16}
METRICS = ('mIoU', 'mF1', 'OA', 'mAcc', 'mPrecision')
DISPLAY_LOSS_FIELDS = (*LOSS_FIELDS[1:], 'loss')
DISPLAY_VAL_METRICS = ('mIoU', 'mF1', 'mAcc', 'OA', 'mPrecision')
EPOCH_FIELDS = (
    'epoch', 'lr', 'next_lr', *(f'train_{name}' for name in LOSS_FIELDS),
    *(f'train_crop_{name}' for name in METRICS), 'train_samples', 'train_valid_pixels',
    'train_time_s', 'epoch_optimizer_updates', 'optimizer_updates', 'global_iter', 'all_ignore_batches',
    'fp16_overflow_batches', *(f'val_patch_{name}' for name in LOSS_FIELDS),
    *(f'val_tile_{name}' for name in METRICS), 'val_samples', 'val_tiles', 'val_patch_valid_pixels',
    'val_tile_valid_pixels', 'val_time_s', 'val_peak_allocated_mib', 'val_peak_reserved_mib',
    'peak_allocated_mib', 'peak_reserved_mib',
    'is_best', 'best_epoch', 'best_val_miou',
)
CLASS_FIELDS = ('epoch', 'split', 'class_id', 'class_name', 'support_pixels', 'iou', 'f1', 'precision', 'recall')
SECTION_KEYS = {
    'runner': {'type', 'max_epochs'},
    'data': {'train_batch_size', 'val_batch_size', 'num_workers', 'pin_memory', 'drop_last'},
    'optimizer': {'type', 'lr', 'weight_decay', 'betas'},
    'lr_scheduler': {'type', 'eta_min', 'by_epoch'},
    'loss': {'type', 'head_weights'},
    'evaluation': {'interval', 'metric', 'save_best', 'inference_mode', 'crop_size', 'stride', 'tile_fusion'},
    'checkpoint': {'save_best', 'save_last'},
    'logging': {'interval', 'vis_num_samples'},
}


def project_path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('Configured paths must be nonempty')
    return (PROJECT_ROOT / value).resolve()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate_keys(value, required, optional, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a JSON object')
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing or unknown:
        raise ValueError(f'{name} has missing keys {sorted(missing)} or unknown keys {sorted(unknown)}')


def validate_config(cfg):
    if (not isinstance(cfg['name'], str) or not cfg['name'].strip() or cfg['name'] in ('.', '..')
            or Path(cfg['name']).name != cfg['name']):
        raise ValueError('name must be a nonempty experiment directory name')
    if cfg['device'] != 'cuda' or cfg['precision'] not in ('fp32', *AMP_DTYPES):
        raise ValueError('Training requires device=cuda and precision fp32, bf16 or fp16')
    if (type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2**32
            or any(type(cfg[name]) is not bool for name in ('deterministic', 'cudnn_benchmark'))
            or (cfg['deterministic'] and cfg['cudnn_benchmark'])):
        raise ValueError('Expected a 32-bit unsigned seed and compatible boolean determinism flags')
    runner, data, optimizer = (cfg[key] for key in ('runner', 'data', 'optimizer'))
    scheduler, loss, evaluation = (cfg[key] for key in ('lr_scheduler', 'loss', 'evaluation'))
    logging, checkpoint = cfg['logging'], cfg['checkpoint']
    integers = (runner['max_epochs'], data['train_batch_size'], data['val_batch_size'], data['num_workers'],
                evaluation['interval'], logging['interval'], logging['vis_num_samples'])
    if any(type(value) is not int for value in integers):
        raise ValueError('Epoch, batch, worker, interval and visualization counts must be integers')
    if (min(runner['max_epochs'], data['train_batch_size'], evaluation['interval'], logging['interval']) < 1
            or data['num_workers'] < 0 or logging['vis_num_samples'] < 0 or data['val_batch_size'] != 1):
        raise ValueError('Invalid counts; original-tile validation requires val_batch_size=1')
    if any(type(value) is not bool for value in (data['pin_memory'], data['drop_last'], *checkpoint.values())):
        raise ValueError('Data and checkpoint switches must be booleans')
    if (runner['type'], optimizer['type'], scheduler['type'], loss['type']) != (
            'EpochBased', 'AdamW', 'CosineAnnealingLR', 'CrossEntropyLoss') or scheduler['by_epoch'] is not True:
        raise ValueError('Expected EpochBased AdamW, epoch-based CosineAnnealingLR and CrossEntropyLoss')
    numeric = (optimizer['lr'], optimizer['weight_decay'], scheduler['eta_min'])
    if (any(type(value) not in (float, int) or not math.isfinite(value) for value in numeric)
            or optimizer['lr'] <= 0 or optimizer['weight_decay'] < 0 or not 0 <= scheduler['eta_min'] <= optimizer['lr']):
        raise ValueError('Invalid AdamW learning rate, weight decay or cosine minimum learning rate')
    betas, weights = optimizer['betas'], loss['head_weights']
    if not isinstance(betas, list) or len(betas) != 2 or any(type(b) not in (int, float) or not 0 <= b < 1 for b in betas):
        raise ValueError('AdamW requires two betas in [0, 1)')
    if (not isinstance(weights, list) or len(weights) != 3
            or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights) or weights[0] <= 0):
        raise ValueError('Expected three finite nonnegative head weights with a positive main weight')
    if (evaluation['tile_fusion'] is not True or evaluation['metric'] != 'mIoU'
            or evaluation['save_best'] != 'mIoU' or evaluation['inference_mode'] not in ('whole', 'slide')):
        raise ValueError('Validation requires tile mIoU and either whole or slide inference')
    for key in ('crop_size', 'stride'):
        validate_size(evaluation[key], f'evaluation.{key} [H, W]')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--work-dir')
    parser.add_argument('--data-root')
    parser.add_argument('--hiera-checkpoint')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, help='override the training batch size')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--precision', choices=('fp32', *AMP_DTYPES))
    parser.add_argument('--resume-from')
    args = parser.parse_args(argv)
    if args.resume_from is not None and args.work_dir is None:
        parser.error('--resume-from requires an explicit new --work-dir')
    return args


def legacy_snapshot_dir(config_path, cfg):
    root = config_path.parent
    effective_paths = ('work_dir', 'data_root', 'hiera_checkpoint')
    if config_path.name.startswith('source_') or any(cfg.get(key) is None for key in effective_paths):
        return None
    run_artifacts = (f'source_{config_path.name}', '.sam2unet-run', 'checkpoint_meta.json',
                     'logs/summary.json', 'logs/run_config.json', 'configs/split_manifest.json')
    if any((root / artifact).is_file() for artifact in run_artifacts):
        return root / 'configs'
    recorded_dir = cfg['work_dir']
    if not isinstance(recorded_dir, str) or not recorded_dir.strip() or project_path(recorded_dir) != root:
        return None
    # Older effective configs recorded absolute runtime paths even when only the JSON survives.
    if all(isinstance(cfg[key], str) and Path(cfg[key]).is_absolute() for key in effective_paths):
        return root / 'configs'
    if any((root / 'configs' / name).is_file() for name in ('dataset_config.json', 'model_config.json')):
        return root / 'configs'
    return None


def resolve_subconfigs(config_path, cfg):
    keys = ('dataset_config', 'model_config')
    if all(isinstance(cfg[key], dict) for key in keys):
        return cfg['dataset_config'], cfg['model_config']
    snapshot_dir = legacy_snapshot_dir(config_path, cfg)
    resolved = []
    for key in keys:
        value = cfg[key]
        if isinstance(value, dict):
            resolved.append(value)
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a JSON object or a nonempty JSON path')
        path = project_path(value) if snapshot_dir is None else snapshot_dir / f'{key}.json'
        if snapshot_dir is not None and not path.is_file():
            raise FileNotFoundError(f'{config_path}: missing historical configuration snapshot {path}')
        contents = read_json(path)
        if not isinstance(contents, dict):
            raise ValueError(f'{path}: {key} must be a JSON object')
        resolved.append(contents)
    return tuple(resolved)


def resolve_config(args, source_bytes=None):
    config_path = project_path(args.config)
    cfg = read_json(config_path) if source_bytes is None else json.loads(source_bytes)
    top = {'dataset_config', 'model_config', 'work_dir_root', 'seed', 'device', 'precision',
           'deterministic', 'cudnn_benchmark', *SECTION_KEYS}
    validate_keys(cfg, top, {'name', 'work_dir', 'data_root', 'hiera_checkpoint'}, 'experiment')
    if cfg.get('name') is None:
        cfg['name'] = args.config.stem
    for name, keys in SECTION_KEYS.items():
        validate_keys(cfg[name], keys, set(), name)
    for option, section, key in (
        ('epochs', cfg['runner'], 'max_epochs'), ('batch_size', cfg['data'], 'train_batch_size'),
        ('num_workers', cfg['data'], 'num_workers'), ('lr', cfg['optimizer'], 'lr'),
        ('seed', cfg, 'seed'), ('precision', cfg, 'precision'),
    ):
        value = getattr(args, option, None)
        if value is not None:
            section[key] = value
    validate_config(cfg)
    dataset_config, model_config = resolve_subconfigs(config_path, cfg)
    cfg['work_dir_root'] = str(project_path(cfg['work_dir_root']))
    work_dir = getattr(args, 'work_dir', None)
    if work_dir is None:
        work_dir = cfg.get('work_dir')
    if work_dir is None:
        work_dir = Path(cfg['work_dir_root']) / cfg['name']
    cfg['work_dir'] = str(project_path(work_dir))
    for key, child, child_key in (
        ('data_root', dataset_config, 'data_root'),
        ('hiera_checkpoint', model_config, 'pretrained_checkpoint'),
    ):
        override = getattr(args, key, None)
        effective_path = cfg[key] if key in cfg else child[child_key]
        cfg[key] = child[child_key] = str(project_path(effective_path if override is None else override))
    cfg.update(dataset_config=dataset_config, model_config=model_config)
    width, height = validate_size(dataset_config['clip_size'], 'clip_size [W, H]')
    loader_config = dataset_config['loader']
    if loader_config['val']['spatial_mode'] != 'native':
        raise ValueError('Tile validation requires native patches and their original index GT')
    transform = SegmentationTransform(loader_config['train'], loader_config['normalization'],
                                      'train', dataset_config['ignore_index'])
    train_shape = transform.size or (height, width)
    if (transform.mode == 'random_crop' and not transform.scale_factors
            and (train_shape[0] > height or train_shape[1] > width)):
        raise ValueError('Training crop exceeds the prepared patch dimensions')
    check_hiera_size(train_shape)
    evaluation = cfg['evaluation']
    if evaluation['inference_mode'] == 'slide':
        check_hiera_size(evaluation['crop_size'])
        slide_windows((height, width), evaluation['crop_size'], evaluation['stride'])
    else:
        check_hiera_size((height, width))
    if (model_config['model_name'] != 'SAM2UNet' or model_config['sam2_model_config'] != 'sam2_hiera_l.yaml'
            or dataset_config['input_channels'] != model_config['input_channels']
            or model_config['output_heads'] != ['main', 'side1', 'side2']
            or model_config['deep_supervision'] is not True or model_config['output_activation'] is not None
            or model_config['output_resolution'] != 'same_as_input'):
        raise ValueError('Model and dataset configurations do not describe three full-resolution SAM2-UNet logit heads')
    return cfg, dataset_config, model_config


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def prepare_tile_loader(cfg, dataset, generator):
    if not dataset.patch_metadata:
        raise ValueError('Tile evaluation requires prepared patch metadata')
    data = cfg['data']
    ordered = sorted(range(len(dataset)), key=lambda i: (dataset.patch_metadata[dataset.stems[i]]['tile_id'],
                                                        dataset.stems[i]))
    return DataLoader(dataset, batch_size=data['val_batch_size'], sampler=ordered, shuffle=False, drop_last=False,
                      generator=generator, num_workers=data['num_workers'], pin_memory=data['pin_memory'],
                      worker_init_fn=seed_worker)


def prepare_loaders(cfg, train_set, val_set):
    if not train_set.patch_metadata or not val_set.patch_metadata:
        raise ValueError('Training and tile validation require prepared patch metadata')
    data = cfg['data']
    generators = {name: torch.Generator().manual_seed(cfg['seed'] + i) for i, name in enumerate(('train', 'val'))}
    shared = dict(num_workers=data['num_workers'], pin_memory=data['pin_memory'], worker_init_fn=seed_worker)
    train_loader = DataLoader(train_set, batch_size=data['train_batch_size'], shuffle=True,
                              drop_last=data['drop_last'], generator=generators['train'], **shared)
    val_loader = prepare_tile_loader(cfg, val_set, generators['val'])
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Train and Val each require at least one batch')
    return train_loader, val_loader, generators


def set_train_mode(model, pretrained_eval):
    model.train()
    for module in pretrained_eval:
        module.training = False


def autocast(precision):
    return torch.autocast('cuda', dtype=AMP_DTYPES.get(precision), enabled=precision != 'fp32')


def batch_valid_pixels(batch):
    # The Dataset counted ignore pixels after the crop and flips, before CUDA transfer.
    valid = batch['label'].numel() - int(batch['meta']['ignore_pixels'].sum())
    if not 0 <= valid <= batch['label'].numel():
        raise ValueError('Invalid ignore-pixel count in batch metadata')
    return valid


def train_step(model, batch, optimizer, scaler, criterion, device, precision, non_blocking):
    valid = batch_valid_pixels(batch)
    if not valid:
        return valid, None, None, None, 'all_ignore'
    x = batch['image'].to(device, non_blocking=non_blocking)
    target = batch['label'].to(device, non_blocking=non_blocking)
    optimizer.zero_grad(set_to_none=True)
    with autocast(precision):
        outputs = model(x)
    sums = criterion.sums(outputs, target)
    loss = criterion.objective(sums, valid)
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Non-finite train loss')
    skipped = None
    if scaler is None:
        loss.backward()
        optimizer.step()
    else:
        prior_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < prior_scale:
            skipped = 'fp16_overflow'
    return valid, sums.detach(), outputs[0].detach().argmax(dim=1), target, skipped


def cuda_memory(device):
    return {'peak_allocated_mib': peak_memory_mib(torch, device),
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / (1024 ** 2)}


def write_jsonl(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + '\n')
    stream.flush()


def train_epoch(model, loader, optimizer, scaler, criterion, device, epoch, cfg, logger, steps, progress):
    start = perf_counter()
    window_wait = 0.0
    samples = updates = window_iters = 0
    window_valid_batches = window_valid_pixels = 0
    skips = {'all_ignore': 0, 'fp16_overflow': 0}
    window_skips = dict(skips)
    totals = PixelLossTotals(criterion, device)
    confusion = MulticlassConfusion(criterion.num_classes, criterion.ignore_index, device)
    lr = optimizer.param_groups[0]['lr']
    max_epochs = cfg['runner']['max_epochs']
    interval, iters_per_epoch = cfg['logging']['interval'], len(loader)
    # Stage detached FP32 CE sums for CPU reduction after the existing logging sync.
    window_sums = torch.empty((min(interval, iters_per_epoch), len(HEADS)), dtype=torch.float32,
                              device='cpu', pin_memory=torch.device(device).type == 'cuda')
    previous = window_start = perf_counter()
    for i, batch in enumerate(loader, start=1):
        window_wait += perf_counter() - previous
        global_iter = progress['global_iter'] + i
        try:
            valid, sums, prediction, target, skipped = train_step(
                model, batch, optimizer, scaler, criterion, device, cfg['precision'], cfg['data']['pin_memory'])
        except FloatingPointError as error:
            raise FloatingPointError(f'{error} at epoch {epoch}, iteration {i}') from error
        if skipped is None:
            updates += 1
        else:
            skips[skipped] += 1
            window_skips[skipped] += 1
            logger.warning('Epoch(train) [%d/%d][%d/%d] optimizer update skipped: %s',
                           epoch, max_epochs, i, iters_per_epoch, skipped)
        if valid:
            totals.update(sums, valid)
            window_sums[window_valid_batches].copy_(sums, non_blocking=True)
            window_valid_batches += 1
            window_valid_pixels += valid
            # Dataset validated the targets; argmax supplies legal predictions.
            confusion.update(prediction, target, check_ids=False)
        batch_size = batch['image'].shape[0]
        samples += batch_size
        window_iters += 1
        if i % interval == 0 or i == iters_per_epoch:
            torch.cuda.synchronize(device)
            now = perf_counter()
            losses = criterion.means(window_sums[window_valid_batches - 1] if valid else None, valid)
            window_losses = criterion.means(window_sums[:window_valid_batches].sum(dim=0, dtype=torch.float64),
                                            window_valid_pixels)
            eta = ((progress['train_time_s'] + now - start) / global_iter
                   * (max_epochs * iters_per_epoch - global_iter))
            record = dict(timestamp=timestamp(), epoch=epoch, max_epochs=max_epochs, iteration=i, global_iter=global_iter,
                          lr=lr, batch_size=batch_size, valid_pixels=valid, skip_reason=skipped,
                          window_skips=dict(window_skips), optimizer_updates=progress['optimizer_updates'] + updates,
                          mean_iter_time_s=(now - window_start) / window_iters,
                          mean_data_time_s=window_wait / window_iters, train_eta_s=eta, **losses,
                          **{f'window_{key}': value for key, value in window_losses.items()}, **cuda_memory(device))
            write_jsonl(steps, record)
            logger.info('Epoch(train) [%d/%d][%d/%d] lr: %.3e, eta: %s, time: %.3f, data_time: %.3f, memory: %.0f, %s',
                        epoch, max_epochs, i, iters_per_epoch, lr, timedelta(seconds=int(eta)),
                        record['mean_iter_time_s'], record['mean_data_time_s'], record['peak_allocated_mib'],
                        format_log_values(window_losses, DISPLAY_LOSS_FIELDS), extra={'global_iter': global_iter})
            window_iters, window_wait = 0, 0.0
            window_valid_batches = window_valid_pixels = 0
            window_skips = dict.fromkeys(skips, 0)
            window_start = perf_counter()
        previous = perf_counter()
    if not updates:
        raise RuntimeError(f'Epoch {epoch} completed without optimizer updates (skips={skips})')
    metrics = confusion.compute()
    return {**{f'train_{k}': v for k, v in totals.compute().items()},
            **{f'train_crop_{k}': metrics[k] for k in METRICS},
            'train_samples': samples, 'train_valid_pixels': totals.valid_pixels, 'train_time_s': perf_counter() - start,
            'epoch_optimizer_updates': updates, 'optimizer_updates': progress['optimizer_updates'] + updates,
            'global_iter': progress['global_iter'] + iters_per_epoch, 'all_ignore_batches': skips['all_ignore'],
            'fp16_overflow_batches': skips['fp16_overflow']}


def save_visualization(root, meta, label, logits, colors):
    directory = root / meta['stem'][0]
    directory.mkdir(parents=True, exist_ok=False)
    image = read_raster(Path(meta['image_path'][0]), 'RGB', tuple(label.shape))
    prediction = logits.argmax(axis=0).astype(np.uint8)
    gt = colorize_labels(label.astype(np.uint8), colors, meta['label_path'][0])
    rgb = colorize_labels(prediction, colors, meta['stem'][0])
    for name, pixels in (('input', image), ('gt', gt), ('prediction', rgb)):
        Image.fromarray(pixels).save(directory / f'{name}.png')


@torch.inference_mode()
def evaluate_tiles(model, loader, criterion, device, cfg, *, on_patch=None, on_tile=None, on_progress=None,
                   on_input=None, on_fused=None):
    """Evaluate ordered native patches with at most one fused tile in memory."""
    model.eval()
    evaluation = cfg['evaluation']
    totals = PixelLossTotals(criterion, device)
    confusion = MulticlassConfusion(criterion.num_classes, criterion.ignore_index)
    tile = None
    patches = []
    finished_tiles = set()
    if on_progress is not None:
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        previous = perf_counter()

    def finish(current):
        logits, labels = current.finish()
        prediction = logits.argmax(axis=0)
        if on_tile is None and on_fused is None:
            confusion.update(prediction, labels)
        else:
            prediction = prediction.astype(np.uint8)
            tile_confusion = MulticlassConfusion(criterion.num_classes, criterion.ignore_index)
            tile_confusion.update(prediction, labels)
            confusion.matrix += tile_confusion.matrix
            metrics = tile_confusion.compute()
            if on_fused is not None:
                on_fused(current.tile_id, current.shape, patches, prediction, metrics, labels)
            if on_tile is not None:
                on_tile(current.tile_id, current.shape, patches, prediction, metrics)
        finished_tiles.add(current.tile_id)

    for i, batch in enumerate(loader):
        if on_progress is not None:
            data_time = perf_counter() - previous
        meta = batch['meta']
        tile_id = meta['tile_id'][0]
        tile_shape = tuple(meta['tile_shape'][0].tolist())
        if tile is None or tile.tile_id != tile_id:
            if tile is not None:
                finish(tile)
                del tile
                patches.clear()
            if tile_id in finished_tiles:
                raise ValueError(f'Evaluation reordered already-finished tile {tile_id}')
            tile = TileAccumulator(tile_id, tile_shape, criterion.num_classes, criterion.ignore_index)
        if tile.shape != tile_shape or meta['spatial_mode'] != ['native']:
            raise ValueError(f'{tile_id}: inconsistent tile shape or non-native evaluation window')
        x = batch['image'].to(device, non_blocking=cfg['data']['pin_memory'])
        target = batch['label'].to(device, non_blocking=cfg['data']['pin_memory'])
        valid = batch_valid_pixels(batch)
        with autocast(cfg['precision']):
            if on_progress is not None:
                forward_start.record()
            outputs = infer_logits(model, x, criterion.num_classes, mode=evaluation['inference_mode'],
                                   crop_size=evaluation['crop_size'], stride=evaluation['stride'])
            if on_progress is not None:
                forward_end.record()
        sums = criterion.sums(outputs, target)
        if not torch.stack([torch.isfinite(out).all() for out in outputs] + [torch.isfinite(sums).all()]).all().item():
            raise FloatingPointError(f'Non-finite evaluation logits or loss for {meta["filename"][0]}')
        totals.update(sums, valid)
        label = batch['label'][0].numpy()
        logits = outputs[0][0].cpu().numpy()
        window = tuple(meta['window'][0].tolist())
        tile.add(logits, label, window)
        if on_input is not None:
            on_input(meta, batch['image'][0].numpy(), label)
        if on_tile is not None or on_fused is not None:
            patches.append((meta['stem'][0], window))
        if on_patch is not None:
            on_patch(i, meta, label, logits)
        del outputs, x, target, label, logits
        if on_progress is not None:
            # The finite-value check and blocking main-logit copy have completed both events.
            on_progress(i + 1, data_time, forward_start.elapsed_time(forward_end) / 1000)
            previous = perf_counter()
    if tile is None:
        raise ValueError('Tile evaluation requires at least one patch')
    finish(tile)
    del tile
    return totals.compute(), totals.valid_pixels, confusion.compute(), len(finished_tiles)


def validate(model, loader, criterion, device, cfg, vis_dir, colors):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()

    def visualize(i, meta, label, logits):
        if i < cfg['logging']['vis_num_samples']:
            save_visualization(vis_dir, meta, label, logits, colors)

    val_losses, valid_pixels, metrics, tile_count = evaluate_tiles(model, loader, criterion, device, cfg, on_patch=visualize)
    torch.cuda.synchronize(device)
    val_memory = {f'val_{key}': value for key, value in cuda_memory(device).items()}
    return ({**{f'val_patch_{k}': v for k, v in val_losses.items()},
             **{f'val_tile_{k}': metrics[k] for k in METRICS}, 'val_samples': len(loader.dataset),
             'val_tiles': tile_count, 'val_patch_valid_pixels': valid_pixels,
             'val_tile_valid_pixels': metrics['valid_pixels'], 'val_time_s': perf_counter() - start,
             **val_memory}, metrics)


def model_data_protocol(dataset_config, model_config, dataset, *other_splits):
    root = dataset.data_root
    manifest_path = root / dataset_config['split_manifest']
    metadata_path = root / dataset_config['metadata_dir'] / dataset_config['loader']['patch_metadata']
    manifest = read_json(manifest_path)
    counts = {split.split: {'patches': len(split), 'tiles': len({r['tile_id'] for r in split.patch_metadata.values()})}
              for split in (dataset, *other_splits)}
    summary_path = metadata_path.with_name('dataset_summary.json')
    if summary_path.is_file():
        documented = read_json(summary_path)['splits']
        for split, count in counts.items():
            if (count['patches'], count['tiles']) != (documented[split]['patch_count'], documented[split]['tile_count']):
                raise ValueError(f'{split}: indexed patches or tiles disagree with the prepared dataset summary')
    metadata = dict(model_name=model_config['model_name'], backbone=model_config['backbone'],
                    sam2_model_config=model_config['sam2_model_config'], num_classes=dataset.num_classes,
                    classes=list(dataset.classes), palette=[list(color) for color in dataset.palette],
                    ignore_index=dataset.ignore_index, ignore_color=dataset_config['ignore_color'],
                    channel_order=list(dataset.channel_order), image_suffix=dataset_config['image_suffix'],
                    label_suffix=dataset_config['label_suffix'], reduce_zero_label=dataset_config['reduce_zero_label'],
                    split_manifest=manifest, split_counts=counts, patch_metadata_sha256=sha256(metadata_path.read_bytes()).hexdigest(),
                    split_manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                    loader=dataset_config['loader'], clip_size=dataset_config['clip_size'], stride_size=dataset_config['stride_size'],
                    output_heads=model_config['output_heads'], trainable_policy=model_config['trainable_policy'])
    # Preserve the identity of historical runs with the implicit, unchanged label protocol.
    if metadata['loader'].get('label_remap') == {}:
        metadata['loader'] = {key: value for key, value in metadata['loader'].items() if key != 'label_remap'}
    source_labels = dataset_config.get('source_labels')
    default_source = {key: metadata[key] for key in ('classes', 'palette', 'ignore_index', 'ignore_color')}
    if source_labels is not None and (metadata['loader'].get('label_remap') or source_labels != default_source):
        metadata['source_labels'] = source_labels
    return metadata


def data_protocol(cfg, dataset_config, model_config, train_set, val_set):
    metadata = model_data_protocol(dataset_config, model_config, train_set, val_set)
    identity = {key: cfg[key] for key in ('runner', 'data', 'optimizer', 'lr_scheduler', 'loss', 'evaluation',
                                          'precision', 'seed', 'deterministic', 'cudnn_benchmark', 'checkpoint')}
    identity['model_data'] = metadata
    return metadata, identity


def append_epoch_metrics(epoch, metrics, classes, class_writer, confusion_stream, logger):
    if metrics is None:
        return
    write_jsonl(confusion_stream, {'epoch': epoch, 'split': 'val_tile', 'matrix': metrics['confusion_matrix']})
    for name, values in zip(classes, metrics['per_class']):
        class_writer.writerow(dict(epoch=epoch, split='val_tile', class_name=name, **values))
    log_class_metrics(logger, classes, metrics)


def log_class_metrics(logger, classes, metrics):
    logger.info('Class                 support       IoU        F1 Precision    Recall')
    for name, values in zip(classes, metrics['per_class']):
        printable = [format_log_value(values[key]) for key in ('iou', 'f1', 'precision', 'recall')]
        logger.info('%-20s %9d %9s %9s %9s %9s', name, values['support_pixels'], *printable)


def write_checkpoint_state(work_dir, state_path, summary):
    fields = ('run_id', 'last_checkpoint', 'best_checkpoint', 'best_checkpoint_epoch', 'best_checkpoint_miou', 'progress')
    write_json(work_dir / 'checkpoint_meta.json', {key: summary[key] for key in fields})
    write_json(state_path, summary)


def record_best_checkpoint(work_dir, state_path, summary, path):
    progress = summary['progress']
    summary.update(best_checkpoint=str(path), best_checkpoint_epoch=progress['best_epoch'],
                   best_checkpoint_miou=progress['best_val_miou'])
    write_checkpoint_state(work_dir, state_path, summary)


def publish_best_checkpoint(work_dir, state_path, summary, checkpoint, previous, logger):
    path = work_dir / best_checkpoint_name(checkpoint['progress']['best_epoch'])
    managed_best = save_best_checkpoint(path, checkpoint)
    record_best_checkpoint(work_dir, state_path, summary, path)
    if previous is not None and not remove_previous_best(previous):
        logger.warning('Retained a file that replaced the previous best checkpoint: %s', previous[0])
    return managed_best


def train(cfg, dataset_config, model_config, work_dir, resume_source, logger, summary, state_path):
    from SAM2UNet import SAM2UNet

    device = torch.device('cuda', torch.cuda.current_device())
    if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('CUDA device lacks native BF16 support. Choose --precision fp32 or fp16 explicitly.')
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.use_deterministic_algorithms(cfg['deterministic'])
    torch.backends.cudnn.deterministic = cfg['deterministic']
    torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']

    train_set = build_dataset(dataset_config, 'train')
    val_set = build_dataset(dataset_config, 'val')
    train_loader, val_loader, generators = prepare_loaders(cfg, train_set, val_set)
    metadata, identity = data_protocol(cfg, dataset_config, model_config, train_set, val_set)
    root_cfg, log_dir = work_dir / 'configs', work_dir / 'logs'
    max_epochs = cfg['runner']['max_epochs']
    checkpoint_options = cfg['checkpoint']
    progress = summary['progress']
    resume = None
    if resume_source is None:
        if not Path(cfg['hiera_checkpoint']).is_file():
            raise FileNotFoundError(f'Hiera Large checkpoint not found: {cfg["hiera_checkpoint"]}')
    else:
        resume = load_checkpoint(resume_source, 'last')
        validate_resume(resume, identity, max_epochs, len(train_loader), cfg['precision'])
        progress = dict(resume['progress'])
        summary.update(progress=progress, parent_experiment=str(checkpoint_work_dir(resume_source)),
                       parent_run_id=resume['run_id'], resumed_after_epoch=progress['epoch'], last_checkpoint=str(resume_source))

    model = SAM2UNet(checkpoint_path=cfg['hiera_checkpoint'] if resume is None else None,
                     num_classes=train_set.num_classes).to(device)
    pretrained_eval = [module for module in model.modules() if not module.training]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg['optimizer']['lr'], weight_decay=cfg['optimizer']['weight_decay'],
                                  betas=tuple(cfg['optimizer']['betas']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=cfg['lr_scheduler']['eta_min'])
    scaler = torch.amp.GradScaler('cuda') if cfg['precision'] == 'fp16' else None
    criterion = DeepSupervisionCE(train_set.num_classes, train_set.ignore_index, cfg['loss']['head_weights'])
    latest_path = work_dir / LATEST_CHECKPOINT
    managed_best = None
    if resume is not None:
        model.load_state_dict(resume['model_state_dict'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        scheduler.load_state_dict(resume['scheduler'])
        if scaler is not None:
            scaler.load_state_dict(resume['scaler'])
        if checkpoint_options['save_best'] and progress['best_epoch'] is not None:
            best_path = work_dir / best_checkpoint_name(progress['best_epoch'])
            managed_best = inherit_best(resume, resume_source, best_path)
            record_best_checkpoint(work_dir, state_path, summary, best_path)
            logger.info('Inherited best mIoU: %s, best_epoch: %d, best_checkpoint: %s',
                        format_log_value(progress['best_val_miou']), progress['best_epoch'], best_path)
        restore_rng(resume['rng'], generators, device)
        del resume

    total_params = sum(p.numel() for p in model.parameters())
    trained_params = sum(p.numel() for p in trainable)
    params = dict(total=total_params, trainable=trained_params, frozen=total_params - trained_params,
                  unused_modules={'up4': sum(p.numel() for p in model.up4.parameters())})
    environment = environment_info(torch, device)
    environment.update(gpu_total_memory_mib=torch.cuda.get_device_properties(device).total_memory / 1024**2,
                       cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                       deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    environment['source_sha256'] = {
        name: sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in ('train.py', 'SAM2UNet.py', 'utils/inference.py', 'utils/checkpoint.py',
                     'datasets/transforms.py', 'datasets/rs_dataset.py')
    }
    root_cfg.mkdir(parents=True, exist_ok=True)
    for name, contents in (('dataset_config', dataset_config), ('model_config', model_config),
                           ('split_manifest', metadata['split_manifest'])):
        write_json(root_cfg / f'{name}.json', contents)
    validation_protocol = dict(inference_mode=cfg['evaluation']['inference_mode'],
                               input_size=list(val_set.patch_shape), batch_size=val_loader.batch_size,
                               precision=cfg['precision'], tile_fusion=cfg['evaluation']['tile_fusion'])
    run_config = dict(**cfg, resume_from=summary['resume_from'],
                      data_protocol=metadata, parameters=params, steps_per_epoch=len(train_loader),
                      planned_train_batches=max_epochs * len(train_loader),
                      validation_protocol=validation_protocol,
                      timing='window wall time with CUDA synchronization at logging boundaries; data time is host batch wait')
    write_json(log_dir / 'environment.json', environment)
    write_json(log_dir / 'run_config.json', run_config)
    log_configuration(logger, 'Training experiment', run_config, environment)
    write_json(state_path, summary)
    colors = label_colors(dataset_config)

    with (log_dir / 'train_steps.jsonl').open('x', encoding='utf-8') as steps, \
         (log_dir / 'train_epochs.csv').open('x', newline='', encoding='utf-8') as epochs, \
         (log_dir / 'per_class_metrics.csv').open('x', newline='', encoding='utf-8') as per_class, \
         (log_dir / 'val_confusion.jsonl').open('x', encoding='utf-8') as matrices:
        epoch_writer = csv.DictWriter(epochs, EPOCH_FIELDS)
        class_writer = csv.DictWriter(per_class, CLASS_FIELDS)
        epoch_writer.writeheader()
        class_writer.writeheader()
        for epoch in range(progress['epoch'] + 1, max_epochs + 1):
            set_train_mode(model, pretrained_eval)
            torch.cuda.reset_peak_memory_stats(device)
            lr = optimizer.param_groups[0]['lr']
            training = train_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch, cfg, logger, steps, progress)
            scheduler.step()
            train_memory = cuda_memory(device)
            logger.info('Epoch(train) [%d/%d] %s, train_crop_OA: %s, time: %.3f, memory: %.0f',
                        epoch, max_epochs, format_log_values(training, DISPLAY_LOSS_FIELDS, 'train_'),
                        format_log_value(training['train_crop_OA']), training['train_time_s'],
                        train_memory['peak_allocated_mib'])
            epoch_memory = train_memory
            validation, metrics = {}, None
            if epoch % cfg['evaluation']['interval'] == 0 or epoch == max_epochs:
                validation, metrics = validate(model, val_loader, criterion, device, cfg,
                                               work_dir / 'visualizations' / f'epoch_{epoch:03d}', colors)
                epoch_memory = {key: max(value, validation[f'val_{key}']) for key, value in train_memory.items()}
                logger.info('Epoch(val) [%d/%d] loss: %s, %s, time: %.3f, memory: %.0f',
                            epoch, max_epochs, format_log_value(validation['val_patch_loss']),
                            format_log_values(validation, DISPLAY_VAL_METRICS, 'val_tile_'),
                            validation['val_time_s'], validation['val_peak_allocated_mib'])
            score = validation.get('val_tile_mIoU')
            improved = is_better(score, progress['best_val_miou'])
            next_progress = dict(progress, epoch=epoch, global_iter=training['global_iter'],
                                 optimizer_updates=training['optimizer_updates'],
                                 train_time_s=progress['train_time_s'] + training['train_time_s'])
            if improved:
                next_progress.update(best_epoch=epoch, best_val_miou=score, best_run_id=summary['run_id'])
            checkpoint = dict(format_version=FORMAT_VERSION, model_state_dict=model.state_dict(),
                              identity=identity, metadata=metadata, progress=next_progress, run_id=summary['run_id'])
            if checkpoint_options['save_last']:
                save_checkpoint(latest_path, dict(checkpoint, kind='last', optimizer=optimizer.state_dict(),
                                                scheduler=scheduler.state_dict(), scaler=scaler.state_dict() if scaler else None,
                                                rng=capture_rng(generators, device), experiment_config=run_config))
                summary.update(last_checkpoint=str(latest_path), progress=next_progress)
                logger.info('Saved latest checkpoint for epoch %d to %s', epoch, latest_path)
            progress = next_progress
            summary['progress'] = progress
            record = dict(epoch=epoch, lr=lr, next_lr=optimizer.param_groups[0]['lr'], is_best=improved,
                          best_epoch=progress['best_epoch'], best_val_miou=progress['best_val_miou'],
                          **training, **validation, **epoch_memory)
            epoch_writer.writerow(record)
            append_epoch_metrics(epoch, metrics, metadata['classes'], class_writer, matrices, logger)
            epochs.flush()
            per_class.flush()
            summary['last_epoch_metrics'] = record
            if improved and checkpoint_options['save_best']:
                managed_best = publish_best_checkpoint(work_dir, state_path, summary, checkpoint, managed_best, logger)
            else:
                write_checkpoint_state(work_dir, state_path, summary)
            if improved:
                logger.info('Best mIoU: %s, best_epoch: %d, best_checkpoint: %s',
                            format_log_value(score), epoch, summary['best_checkpoint'] or 'N/A')


def main(args):
    source_bytes = project_path(args.config).read_bytes()
    cfg, dataset_config, model_config = resolve_config(args, source_bytes)
    if not torch.cuda.is_available():
        raise RuntimeError('Supervised SAM2-UNet training requires CUDA')
    resume_source = None if args.resume_from is None else project_path(args.resume_from)
    work_dir = Path(cfg['work_dir'])
    if work_dir == Path(cfg['data_root']) or Path(cfg['data_root']) in work_dir.parents:
        raise ValueError('Choose an experiment output directory outside the prepared dataset')
    log_path = work_dir / datetime.now().strftime('%Y%m%d_%H%M%S.log')
    reserved = {log_path.name, 'configs', 'logs', 'visualizations', '.sam2unet-run',
                LATEST_CHECKPOINT, LEGACY_BEST_CHECKPOINT, 'checkpoint_meta.json'}
    config_name = args.config.name.casefold()
    if (config_name in {name.casefold() for name in reserved}
            or re.fullmatch(r'best_miou_epoch_[0-9]+\.pth', config_name)):
        raise ValueError(f'Experiment config name conflicts with an output name: {args.config.name}')
    claim_output_dirs(work_dir)
    start = perf_counter()
    state_path = work_dir / 'logs' / 'summary.json'
    progress = dict(epoch=0, global_iter=0, optimizer_updates=0, train_time_s=0.0,
                    best_epoch=None, best_val_miou=None, best_run_id=None)
    summary = dict(status='running', started_at=timestamp(), experiment=cfg['name'], run_id=uuid4().hex,
                   work_dir=str(work_dir), resume_from=str(resume_source) if resume_source else None,
                   progress=progress, last_checkpoint=None, best_checkpoint=None, best_checkpoint_epoch=None,
                   best_checkpoint_miou=None)
    with run_logger(log_path) as logger:
        state_path.parent.mkdir(exist_ok=True)
        write_json(state_path, summary)
        try:
            with atomic_file(work_dir / f'source_{args.config.name}', 'wb') as stream:
                stream.write(source_bytes)
            write_json(work_dir / args.config.name, cfg)
            train(cfg, dataset_config, model_config, work_dir, resume_source, logger, summary, state_path)
            summary['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as error:
            summary.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                           error_type=type(error).__name__, error=str(error))
            logger.exception('Training stopped before completion')
            raise
        finally:
            summary.update(finished_at=timestamp(), elapsed_s=perf_counter() - start)
            try:
                write_json(state_path, summary)
            except OSError:
                logger.exception('Could not publish %s', state_path)
                if summary['status'] == 'completed':
                    raise
            logger.info('Training status: %s, time: %.3f', summary['status'], summary['elapsed_s'])


if __name__ == '__main__':
    main(parse_args())
