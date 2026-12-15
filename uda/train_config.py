"""Resolve one direction and the common iteration recipe without importing the runtime."""

import argparse
import json
import math
from pathlib import PurePosixPath, PureWindowsPath

from uda.config import PROJECT, _fields, _read, load_config, plan, require


RECIPE = PROJECT / 'configs/_base_/schedules/adamw_cosine_iter.py'
MODEL = PROJECT / 'configs/models/sam2_unet_hiera_large.json'
SECTIONS = {
    'runner': 'max_iters max_consecutive_skips',
    'data': 'train_batch_size val_batch_size num_workers pin_memory drop_last',
    'optimizer': 'type lr weight_decay betas',
    'lr_scheduler': 'type eta_min',
    'loss': 'type head_weights',
    'evaluation': 'interval save_best inference_mode tile_fusion crop_size stride',
    'checkpoint': 'interval',
    'logging': 'interval vis_num_samples',
}
OVERRIDES = {
    'source_batch_size': ('data', 'train_batch_size'), 'num_workers': ('data', 'num_workers'),
    'max_iters': ('runner', 'max_iters'), 'val_interval': ('evaluation', 'interval'),
    'checkpoint_interval': ('checkpoint', 'interval'), 'log_interval': ('logging', 'interval'),
}


def parser():
    cli = argparse.ArgumentParser(description='Train one student on the selected source only.', allow_abbrev=False)
    cli.add_argument('config')
    cli.add_argument('--mode', choices=('source_only', 'ema'), default='source_only')
    cli.add_argument('--plan', action='store_true')
    cli.add_argument('--trace-batches', action='store_true')
    cli.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'))
    for key in ('datasets-root', 'work-dir', 'hiera-checkpoint', 'resume-from'):
        cli.add_argument('--' + key)
    for key in ('seed', 'stop_after_iters', *OVERRIDES):
        cli.add_argument('--' + key.replace('_', '-'), type=int)
    return cli


def _validate(cfg):
    data, opt, ev = cfg['data'], cfg['optimizer'], cfg['evaluation']
    for name, fields in SECTIONS.items():
        _fields(cfg[name], fields, name)
    counts = [*cfg['runner'].values(), data['train_batch_size'], data['val_batch_size'],
              ev['interval'], cfg['logging']['interval'], cfg['checkpoint']['interval']]
    require(all(type(n) is int and n > 0 for n in counts), 'Batch sizes, budgets and intervals must be positive')
    for n in (cfg['seed'], data['num_workers'], cfg['logging']['vis_num_samples']):
        require(type(n) is int and n >= 0, 'Expected nonnegative seed, workers and visualization count')
    require(cfg['seed'] < 2**32 and cfg['device'] == 'cuda' and cfg['precision'] in ('bf16', 'fp16', 'fp32'),
            'Expected unsigned 32-bit seed, CUDA and a supported precision')
    require(all(type(b) is bool for b in (cfg['deterministic'], cfg['cudnn_benchmark'], data['pin_memory']))
            and not (cfg['deterministic'] and cfg['cudnn_benchmark']), 'Invalid runtime flags')
    require(data['drop_last'] is False and data['val_batch_size'] == 1 and ev['tile_fusion'] is True
            and ev['inference_mode'] == 'whole' and ev['save_best'] == 'val_tile_mIoU',
            'Requires tail batches and whole source tile mIoU')
    for field in ('crop_size', 'stride'):
        require(isinstance(ev[field], list) and len(ev[field]) == 2 and
                all(type(n) is int and n > 0 for n in ev[field]), f'Invalid evaluation.{field}')
    sched = cfg['lr_scheduler']
    require(opt['type'] == 'AdamW' and sched['type'] == 'CosineAnnealingLR'
            and cfg['loss'] == dict(type='CrossEntropyLoss', head_weights=[1., .4, .4]), 'Unsupported training recipe')
    require(all(type(v) in (int, float) and math.isfinite(v) for v in (opt['lr'], opt['weight_decay'], sched['eta_min']))
            and opt['lr'] > 0 and opt['weight_decay'] >= 0 and 0 <= sched['eta_min'] <= opt['lr']
            and isinstance(opt['betas'], list) and len(opt['betas']) == 2
            and all(type(b) in (int, float) and 0 <= b < 1 for b in opt['betas']), 'Invalid AdamW or cosine settings')


def _path(value):
    require(value.strip() and '\0' not in value, 'Empty or invalid path')
    path = PureWindowsPath(value) if PureWindowsPath(value).drive else PurePosixPath(value)
    require('..' not in path.parts, f'Parent traversal is not allowed: {value}')
    return path


def resolve(args):
    require(args.mode == 'source_only', '03-D 尚未实现，训练仅支持 source_only')
    task = load_config(args.config)
    cfg = _read(RECIPE, 'seed device precision deterministic cudnn_benchmark ' + ' '.join(SECTIONS))
    for key in ('seed', 'precision'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    for arg, (section, field) in OVERRIDES.items():
        if getattr(args, arg) is not None:
            cfg[section][field] = getattr(args, arg)
    _validate(cfg)
    budget = cfg['runner']['max_iters']
    require(args.stop_after_iters is None or 0 < args.stop_after_iters < budget,
            '--stop-after-iters requires 0 < K < max_iters')
    info = plan(task, args.mode, cfg['seed'], args.datasets_root)
    model = json.loads(MODEL.read_text(encoding='utf-8'))
    source = info['source']
    model['num_classes_source'] = f"{source['domain']}/{source['view']}:num_classes"
    default_weights = model.pop('pretrained_checkpoint')
    work = _path(info['work_dir'] if args.work_dir is None else args.work_dir)
    mount = _path(info['datasets_root'])
    require(args.resume_from is None or args.work_dir is not None, 'Resume requires an explicit new --work-dir')
    resume = _path(args.resume_from) if args.resume_from is not None else None
    if resume:
        require(resume.name == 'latest.pth' and resume.parent != work and resume.parent not in work.parents,
                'Resume requires latest.pth and a work directory outside the parent run')
    weights = _path(default_weights if args.hiera_checkpoint is None else args.hiera_checkpoint)
    for path in (work, resume if resume else weights):
        require(mount != path and mount not in path.parents, 'Training artifacts cannot be inside the data mount')
    cfg.update(info)
    cfg.update(work_dir=work.as_posix(), resume_from=resume.as_posix() if resume else None,
               hiera_checkpoint=None if resume else weights.as_posix(), model=model,
               stop_after_iters=args.stop_after_iters, trace_batches=args.trace_batches,
               schedule=RECIPE.relative_to(PROJECT).as_posix(), selection='source_val/global_tile_mIoU/strict_max')
    cfg['lr_scheduler']['T_max'] = budget
    return task, cfg


def check_shared_source(first, second, *overrides):
    """The group shortcut is valid only for identical static source plans."""
    plans = []
    for file in (first, second):
        task, cfg = resolve(parser().parse_args([file, *overrides]))
        for key in ('task_id', 'name', 'name_dataset', 'config', 'target', 'work_dir'):
            del cfg[key]
        plans.append((cfg, task['normalization']))
    require(plans[0] == plans[1], 'Source plans differ. Use --all-directions instead of skipping a direction.')
