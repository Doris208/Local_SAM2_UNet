"""Resolve one direction and the common iteration recipe without importing the runtime."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import PurePosixPath, PureWindowsPath

from uda.config import (BACKBONES, CHANNELS, DINO, FORMAL_ITERS, HIERA, PROJECT, SELECTION,
                        _fields, _read, check_run_path, load_config, plan, require)
from uda.variants import definition, options, VERSION
from uda.schedule import lr_at, schedule_for


RECIPE = PROJECT / 'configs/_base_/schedules/adamw_cosine_iter.py'
UDA_RECIPE = PROJECT / 'configs/_base_/uda/uda.py'
UDA_VERSION = 'uda-classmix-targetbn-warm-v1'
INCOMPATIBLE = f'Incompatible UDA artifact. Start {UDA_VERSION} from the selected backbone pretraining.'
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


class _MethodOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        seen = vars(namespace).setdefault('_method_options', set())
        if self.dest in seen and getattr(namespace, self.dest) != values:
            parser.error(f'Conflicting values for {option_string}')
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


def parser():
    cli = argparse.ArgumentParser(description='Train one student and select by independent Target Val global tile mIoU.', allow_abbrev=False)
    cli.add_argument('config')
    cli.add_argument('--mode', choices=('source_only', 'uda'), default='source_only', action=_MethodOption)
    cli.add_argument('--run-purpose', choices=('train', 'smoke'), action=_MethodOption)
    cli.add_argument('--deterministic-smoke', action='store_true',
                     help='Use deterministic algorithms for the DINOv2 4-step UDA resume comparison')
    cli.add_argument('--target-batch-size', type=int, action=_MethodOption)
    cli.add_argument('--warm-source', action='store_true', help='Explicitly match the UDA LR schedule for Source Only')
    cli.add_argument('--plan', action='store_true')
    cli.add_argument('--trace-batches', action='store_true')
    cli.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'))
    cli.add_argument('--backbone', choices=BACKBONES, default=HIERA, action=_MethodOption)
    init = cli.add_mutually_exclusive_group()
    for key in ('hiera-checkpoint', 'dinov2-checkpoint', 'resume-from'):
        init.add_argument('--' + key)
    for key in ('datasets-root', 'work-dir'):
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
            and ev['inference_mode'] == 'whole' and ev['save_best'] == 'val_tile_mIoU' and cfg['selection'] == SELECTION,
            'Requires tail batches and whole Target Val tile mIoU')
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


def uda_recipe(size, variant='baseline'):
    method = _read(UDA_RECIPE, 'teacher_decay_cap pseudo_threshold target_batch_size buffer_policy srcs '
                   'teacher_pseudo_bn student_bn mix_coefficient '
                   'jitter_probability factors blur_probability kernel sigma')
    if method['target_batch_size'] is None:
        method['target_batch_size'] = size
    require(type(method['target_batch_size']) is int and method['target_batch_size'] == size, 'Require Bs = Bt')
    srcs = method['srcs']
    _fields(srcs, 't r temperature attempts', 'srcs')
    require(0 < srcs['t'] <= 1 and 0 <= srcs['r'] < 1 and math.isfinite(srcs['temperature'])
            and srcs['temperature'] > 0 and type(srcs['attempts']) is int and 1 <= srcs['attempts'] <= 10,
            'Invalid SRCS settings')
    require(method['teacher_decay_cap'] == .999 and method['buffer_policy'] == 'copy_student'
            and method['teacher_pseudo_bn'] == 'target_batch_no_tracking'
            and method['student_bn'] == 'standard_train' and method['mix_coefficient'] == 1.
            and method['kernel'] == 5 and method['pseudo_threshold'] == .968
            and all(0 <= method[k] <= 1 for k in ('jitter_probability', 'blur_probability')), 'Invalid UDA policy')
    for k in ('sigma', 'factors'):
        lo, hi = method[k]
        require(0 < lo <= hi and math.isfinite(hi), 'Invalid augmentation range')
    method.update(version=UDA_VERSION, teacher_mode='eval',
                  teacher_update='min(teacher_decay_cap, 1 - 1/(successful_updates + 1))',
                  reliability='fraction(conf >= pseudo_threshold) over valid weak target pixels of eligible pairs before ClassMix',
                  mix_loss='sum(main_ce * (valid_source + q_B * valid_target)) / count(valid_mix)',
                  classmix='per_image_ceil_half', mix_input='strong_mix', weak='source_without_smartcrop')
    if variant != 'baseline':
        method.update(ablation=variant, variant_version=VERSION, options=options(variant))
        if 'M2' in method['options']:
            method.update(mix_loss=method['mix_loss'].replace('q_B *', 'q_B * r *'))
    return method


def check_recipe(recipe, size, variant='baseline'):
    require(recipe == uda_recipe(size, variant), INCOMPATIBLE)


def _method(args, cfg, variant):
    if args.mode == 'source_only':
        require(args.run_purpose is None and args.target_batch_size is None, 'UDA options require --mode uda')
        return
    require(not args.warm_source, '--warm-source is exclusive to Source Only')
    size = cfg['data']['train_batch_size']
    require(args.target_batch_size in (None, size), 'Require Bs = Bt')
    method = uda_recipe(size, variant)
    purpose = args.run_purpose or 'train'
    if purpose == 'smoke':
        args.trace_batches = True
    cfg.update(uda=method, run_purpose=purpose, uda_recipe=UDA_RECIPE.relative_to(PROJECT).as_posix())


def common_recipe(cfg):
    # Freeze both view policies, independently of the selected direction or mount.
    policies = {}
    for dataset in ('vaihingen', 'potsdam', 'ngmseg'):
        raw = json.loads((PROJECT / f'configs/datasets/{dataset}.json').read_text(encoding='utf-8'))
        fields = ('loader', 'classes', 'ignore_index', 'clip_size', 'stride_size', 'source_labels')
        policies[dataset] = {k: raw[k] for k in fields if k in raw}
    fields = ('runner', 'optimizer', 'lr_scheduler', 'loss', 'data', 'precision', 'seed', 'evaluation',
              'selection', 'checkpoint', 'logging', 'deterministic', 'cudnn_benchmark')
    return dict({k: cfg[k] for k in fields}, datasets=policies, channels=CHANNELS,
                model={k: v for k, v in cfg['model'].items() if k != 'num_classes_source'},
                target_geometry={group: _read(PROJECT / f'configs/_base_/datasets/uda_{group}.py',
                    'exp group datasets_root domains target_geometry normalization')['target_geometry']
                    for group in ('isprs', 'goji')}, uda=cfg.get('uda'))


def recipe_digest(cfg):
    raw = json.dumps(common_recipe(cfg), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def check_common(cfg):
    variant = cfg['ablation']
    if variant != 'baseline':
        model = definition(HIERA, cfg['source'], variant, cfg['seed'])[0]
        task = load_config(cfg['config'])
        info = plan(task, 'uda', cfg['seed'], cfg['datasets_root'], max_iters=cfg['runner']['max_iters'])
        require(cfg['mode'] == 'uda' and cfg.get('backbone', HIERA) == HIERA and cfg['model'] == model
                and all(cfg[k] == v for k, v in info.items() if k != 'work_dir')
                and info.get('ablation') == variant, INCOMPATIBLE)
        check_recipe(cfg['uda'], cfg['data']['train_batch_size'], variant)
        check_run_path(_path(cfg['work_dir']), info)
    require(cfg['lr_scheduler'] == schedule_for(cfg['runner']['max_iters'], True)
            and cfg['optimizer']['lr'] == .0006 and cfg['model'].get('ablation', 'baseline') == variant
            and cfg['initial_update_lr'] == lr_at(0, cfg['optimizer']['lr'], cfg['lr_scheduler'])
            and cfg['recipe_sha256'] == recipe_digest(cfg), 'Incompatible baseline or LR schedule')


def resolve(args):
    task = load_config(args.config)
    cfg = _read(RECIPE, 'seed device precision deterministic cudnn_benchmark selection ' + ' '.join(SECTIONS))
    require(cfg['runner']['max_iters'] == FORMAL_ITERS, 'Schedule differs from the registered comparison budget')
    for key in ('seed', 'precision'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    for arg, (section, field) in OVERRIDES.items():
        if getattr(args, arg) is not None:
            cfg[section][field] = getattr(args, arg)
    if args.deterministic_smoke:
        require(args.backbone == DINO and args.mode == 'uda' and args.run_purpose == 'smoke'
                and cfg['runner']['max_iters'] == 4,
                '--deterministic-smoke requires a DINOv2 4-step UDA smoke run')
        cfg['deterministic'] = True
    _validate(cfg)
    variant = task.get('ablation', 'baseline')
    _method(args, cfg, variant)
    budget = cfg['runner']['max_iters']
    require(args.stop_after_iters is None or 0 < args.stop_after_iters < budget,
            '--stop-after-iters requires 0 < K < max_iters')
    info = plan(task, args.mode, cfg['seed'], args.datasets_root, max_iters=budget,
                warm_source=args.warm_source, backbone=args.backbone)
    model, default_weights = definition(args.backbone, info['source'], variant, cfg['seed'])
    dino = args.backbone == DINO
    require((args.hiera_checkpoint if dino else args.dinov2_checkpoint) is None,
            f'Wrong initialization option for {args.backbone}')
    require(not dino or args.mode == 'uda' or args.warm_source, 'DINOv2 Source Only requires --warm-source')
    init_key = 'dinov2_checkpoint' if dino else 'hiera_checkpoint'
    supplied = getattr(args, init_key)
    work = _path(info['work_dir'] if args.work_dir is None else args.work_dir)
    check_run_path(work, info)
    if variant != 'baseline':
        smoke = cfg['run_purpose'] == 'smoke'
        expected = _path(info['work_dir']).parent
        if smoke:
            cfg['deterministic'] = True
            expected = expected.parent.parent / 'smoke'
        require((work.parent == expected or smoke and expected in work.parents)
                and budget == (4 if smoke else FORMAL_ITERS)
                and cfg['evaluation']['interval'] == cfg['checkpoint']['interval'] == (2 if smoke else 500)
                and cfg['data']['train_batch_size'] == 4 and cfg['precision'] == 'bf16'
                and cfg['logging']['interval'] == 10, 'Wrong ablation directory or training protocol')
    mount = _path(info['datasets_root'])
    require(args.resume_from is None or args.work_dir is not None, 'Resume requires an explicit new --work-dir')
    resume = _path(args.resume_from) if args.resume_from is not None else None
    if resume:
        check_run_path(resume.parent, info)
        require(resume.name == 'latest.pth' and resume.parent != work and resume.parent not in work.parents,
                'Resume requires latest.pth and a work directory outside the parent run')
    weights = _path(default_weights if supplied is None else supplied)
    if dino or args.mode == 'uda':
        require(weights.as_posix() == default_weights, f'{args.backbone} requires {default_weights} or its own latest')
    if args.mode == 'uda':
        formal_root = _path(info['work_dir']).parent.parent
        require(cfg['run_purpose'] != 'smoke' or not (
                work == formal_root or formal_root in work.parents),
                'Smoke needs an isolated --work-dir')
    for path in (work, resume if resume else weights):
        require(mount != path and mount not in path.parents, 'Training artifacts cannot be inside the data mount')
    cfg.update(info)
    cfg.update(work_dir=work.as_posix(), resume_from=resume.as_posix() if resume else None,
               **{init_key: None if resume else weights.as_posix()}, model=model,
               stop_after_iters=args.stop_after_iters, trace_batches=args.trace_batches,
               schedule=RECIPE.relative_to(PROJECT).as_posix())
    cfg['lr_scheduler']['T_max'] = budget
    if args.mode == 'uda' or args.warm_source:
        require(cfg['lr_scheduler'] == schedule_for(budget, False) and cfg['optimizer']['lr'] == .0006,
                'Unexpected baseline cosine or AdamW learning rate')
        cfg['lr_scheduler'] = schedule_for(budget, True)
        cfg.update(ablation=variant, recipe_sha256=recipe_digest(cfg),
                   initial_update_lr=lr_at(0, cfg['optimizer']['lr'], cfg['lr_scheduler']))
        if resume:
            require(resume.parent.parent == work.parent, 'Resume into a new sibling directory without initialization')
    return task, cfg
