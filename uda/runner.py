"""Successful-update training. Heavy imports are confined to the CUDA runtime."""

import json
import math
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

from uda import checkpoint as ck
from uda.config import PROJECT, BASES, require
from uda.train_config import RECIPE
from utils.logging_utils import claim_output_dirs, environment_info, run_logger, timestamp, write_json


def source_stream(task, cfg, factory=None):
    if factory is None:
        from uda.data import build_train_stream as factory
    require(cfg['mode'] == 'source_only' and not cfg['target']['active'], 'Unexpected target activation')
    data = cfg['data']
    return factory(task, mode='source_only', seed=cfg['seed'], source_batch_size=data['train_batch_size'],
                   num_workers=data['num_workers'], pin_memory=data['pin_memory'], datasets_root=cfg['datasets_root'])


def advance(p, delivered, samples, skipped, cfg):
    """Count one delivered pair and decide events only at successful update boundaries."""
    require(samples > 0 and skipped in (None, 'all_ignore', 'fp16_overflow'), 'Invalid batch event')
    p['attempted_batches'] += 1
    p['source_samples'] += samples
    if skipped:
        p[skipped + '_batches'] += 1
        p['consecutive_skips'] += 1
    else:
        p['iter'] += 1
        p['consecutive_skips'] = 0
    ck.check_counts(p, delivered)
    if skipped:
        return set()
    n = p['iter']
    final = n == cfg['runner']['max_iters']
    events = set()
    if final or n % cfg['logging']['interval'] == 0:
        events.add('log')
    if final or n % cfg['evaluation']['interval'] == 0:
        events.add('val')
    if n == cfg['stop_after_iters']:
        events.add('pause')
    if events & {'val', 'pause'} or n % cfg['checkpoint']['interval'] == 0:
        events.add('save')
    return events


def run_updates(cfg, stream, p, session):
    while p['iter'] < cfg['runner']['max_iters']:
        start = perf_counter()
        pair = next(stream)
        if pair['target'] is not None:
            raise RuntimeError('Source Only must not receive target data')
        source = pair['source']
        size = len(source['meta']['stem'])
        lr = session.lr
        valid, skipped, losses = session.update(source)
        events = advance(p, stream.delivered, size, skipped, cfg)
        if not skipped:
            session.after_update()
            p.update(lr=lr, next_lr=session.lr)
        elapsed = perf_counter() - start
        session.record_batch(source, size, valid, skipped, losses, lr, elapsed)
        if skipped:
            if p['consecutive_skips'] >= cfg['runner']['max_consecutive_skips']:
                raise RuntimeError(f"Too many consecutive skips at batch {stream.delivered}: {skipped}")
            continue
        if 'log' in events:
            session.log_window()
        improved = False
        if 'val' in events:
            validation, metrics = session.validate(stream.source_val_loader)
            improved = ck.select_best(p, validation, session.run_id)
            session.event('source_val', **validation, metrics=metrics, improved=improved, best=p['best'])
        if 'save' in events:
            session.save(improved)
        if 'pause' in events:
            return 'paused'
    return 'completed'


def source_loss(model, source, valid, criterion, device, cfg):
    """Return a differentiable scalar and detached monitoring values from one forward."""
    from train import autocast

    transfer = dict(device=device, non_blocking=cfg['data']['pin_memory'])
    image = source['image'].to(**transfer)
    labels = source['label'].to(**transfer)
    with autocast(cfg['precision']):
        outputs = model(image)
    sums = criterion.sums(outputs, labels)
    return criterion.objective(sums, valid), sums.detach(), outputs[0].detach().argmax(dim=1), labels


def optimize(loss, optimizer, scaler):
    if scaler is None:
        loss.backward()
        optimizer.step()
        return None
    scale = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return 'fp16_overflow' if scaler.get_scale() < scale else None


class Session:
    def __init__(self, cfg, stream, device, work, state, logger, events):
        import torch
        import train as baseline
        from utils.losses import DeepSupervisionCE, PixelLossTotals
        from utils.metrics import MulticlassConfusion

        require(Path(baseline.__file__).resolve() == PROJECT / 'train.py', 'Incorrect 02H train module')
        self.torch, self.baseline = torch, baseline
        self.cfg, self.stream, self.device = cfg, stream, device
        self.work, self.state, self.logger, self.events = work, state, logger, events
        self.run_id, self.p = state['run_id'], state['progress']
        self.managed_best = None
        self.generators = {'source_val': stream.source_val_loader.generator}
        dataset = stream.source_train
        self.criterion = DeepSupervisionCE(dataset.num_classes, dataset.ignore_index, cfg['loss']['head_weights'])
        self.totals = PixelLossTotals(self.criterion, device)
        self.confusion = MulticlassConfusion(dataset.num_classes, dataset.ignore_index, device)
        self.updates, self.seconds = 0, 0.
        self.colors = baseline.label_colors(stream.source_config)

    @property
    def lr(self):
        return self.optimizer.param_groups[0]['lr']

    def event(self, event, **values):
        record = dict(timestamp=timestamp(), event=event, run_id=self.run_id, **self.p)
        record.update(values)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.events.write(line + '\n')
        self.events.flush()
        if event != 'batch':
            self.logger.info('%s', line)

    def prepare(self, task):
        from SAM2UNet import SAM2UNet
        from utils.checkpoint import restore_rng

        torch, cfg = self.torch, self.cfg
        resume = None
        if cfg['resume_from']:
            resume = ck.load_file(cfg['resume_from'], 'latest')
            self.initialization = resume['initialization']
        else:
            path = cfg['hiera_checkpoint']
            self.initialization = dict(path=path, sha256=ck.file_digest(path))
        self.source_id, self.resume_id = ck.identities(cfg, self.stream, self.initialization['sha256'])
        if resume is not None:
            ck.validate_latest(resume, cfg, self.resume_id)
            self.stream.load_state_dict(resume['stream'])
            self.p.update(resume['progress'])
            self.state['parent'] = dict(run_id=resume['run_id'], path=cfg['resume_from'], iter=self.p['iter'],
                                        attempted_batches=self.p['attempted_batches'])
        self.model = SAM2UNet(checkpoint_path=None if resume else cfg['hiera_checkpoint'],
                              num_classes=self.stream.source_train.num_classes).to(self.device)
        self.pretrained_eval = [m for m in self.model.modules() if not m.training]
        trainable = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        params = list(trainable.values())
        opt = cfg['optimizer']
        group = dict(params=params, param_names=list(trainable))
        self.optimizer = torch.optim.AdamW([group], lr=opt['lr'], weight_decay=opt['weight_decay'], betas=tuple(opt['betas']))
        schedule = cfg['lr_scheduler']
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=schedule['T_max'], eta_min=schedule['eta_min'])
        self.scaler = torch.amp.GradScaler('cuda') if cfg['precision'] == 'fp16' else None
        if resume is not None:
            self.restore(resume)
        self.baseline.set_train_mode(self.model, self.pretrained_eval)
        self.snapshot(task, params)
        torch.cuda.reset_peak_memory_stats(self.device)
        if resume is not None:
            restore_rng(resume['rng'], self.generators, self.device)
            self.event('resume', parent=self.state['parent'], inherited_best=self.p['best'], next_lr=self.lr)
        else:
            self.event('start', source=cfg['source'], max_iters=cfg['runner']['max_iters'], next_lr=self.lr)
        write_json(self.work / 'run_state.json', self.state)

    def restore(self, resume):
        ck.check_parameters(self.model.state_dict(), resume['model_state_dict'])
        saved = resume['optimizer']['param_groups'][0]
        current = self.optimizer.state_dict()['param_groups'][0]
        require({k: v for k, v in saved.items() if k != 'lr'} ==
                {k: v for k, v in current.items() if k != 'lr'}, 'AdamW parameter order or options differ')
        # The unchanged 02H decoder registers up4 but never invokes it.
        active = {i for i, name in zip(saved['params'], saved['param_names']) if not name.startswith('up4.')}
        moments = resume['optimizer']['state']
        require(set(moments) == active and all(v['step'].item() == self.p['iter'] for v in moments.values()),
                'Missing AdamW state or incorrect successful-step count')
        self.model.load_state_dict(resume['model_state_dict'], strict=True)
        self.optimizer.load_state_dict(resume['optimizer'])
        self.scheduler.load_state_dict(resume['scheduler'])
        require(self.scheduler.get_last_lr() == [self.lr] and self.lr == self.p['next_lr'], 'Restored lr mismatch')
        for parameter, values in self.optimizer.state.items():
            require('step' in values and all(values[key].shape == parameter.shape for key in ('exp_avg', 'exp_avg_sq')),
                    'Invalid AdamW accumulator')
        if self.scaler is not None:
            self.scaler.load_state_dict(resume['scaler'])
        window = resume['window']
        self.totals.sums.copy_(self.torch.tensor(window['sums'], dtype=self.torch.float64))
        self.totals.valid_pixels = window['valid_pixels']
        self.confusion.matrix.copy_(self.torch.tensor(window['matrix'], dtype=self.torch.int64))
        self.updates, self.seconds = window['updates'], window['seconds']
        best = ck.referenced_best(resume, Path(self.cfg['resume_from']).parent)
        if best is not None:
            ck.check_parameters(self.model.state_dict(), best['model_state_dict'])
            self.managed_best = ck.write_best(self.work / best['best']['path'], best)
            self.state['best'] = best['best']

    def snapshot(self, task, params):
        root = self.work / 'configs'
        base = BASES / ('uda_isprs.py' if task['group'] == 'isprs' else 'uda_goji.py')
        for path in (PROJECT / task['config'], base, RECIPE):
            (root / path.name).write_bytes(path.read_bytes())
        env = environment_info(self.torch, self.device)
        env.update(trainable_parameters=sum(p.numel() for p in params),
                   total_parameters=sum(p.numel() for p in self.model.parameters()),
                   pretrained_eval_modules=len(self.pretrained_eval))
        for name, data in [('environment', env), ('effective_config', self.cfg), ('source', self.stream.source_config),
                           ('initialization', self.initialization), ('source_identity', self.source_id),
                           ('resume_identity', self.resume_id)]:
            write_json(root / (name + '.json'), data)

    def update(self, source):
        valid = self.baseline.batch_valid_pixels(source)
        if not valid:
            return 0, 'all_ignore', None
        self.optimizer.zero_grad(set_to_none=True)
        supervised, sums, prediction, labels = source_loss(
            self.model, source, valid, self.criterion, self.device, self.cfg)
        total_loss = supervised
        if not self.torch.isfinite(total_loss).item():
            raise FloatingPointError(f'Non-finite source loss at delivered batch {self.stream.delivered}')
        skipped = optimize(total_loss, self.optimizer, self.scaler)
        self.totals.update(sums, valid)
        self.confusion.update(prediction, labels, check_ids=False)
        losses = self.criterion.means(sums, valid) if self.cfg['trace_batches'] or skipped else None
        return valid, skipped, losses

    def after_update(self):
        self.scheduler.step()
        self.updates += 1

    def record_batch(self, source, size, valid, skipped, losses, lr, elapsed):
        self.seconds += elapsed
        if skipped or self.cfg['trace_batches']:
            meta = source['meta']
            details = dict(batch_size=size, valid_pixels=valid, status=skipped or 'updated', losses=losses,
                           lr=lr, next_lr=self.lr, scheduler_step=self.scheduler.last_epoch, seconds=elapsed)
            if skipped:
                self.event('skip', **details)
            if self.cfg['trace_batches']:
                self.event('batch', **details, stems=meta['stem'], tile_ids=meta['tile_id'],
                           windows=meta['window'].tolist(), crops=meta['crop_bbox'].tolist())

    def log_window(self):
        self.torch.cuda.synchronize(self.device)
        self.event('source_train', **self.totals.compute(), valid_pixels=self.totals.valid_pixels,
                   train_crop=self.confusion.compute(), window_updates=self.updates, seconds=self.seconds,
                   max_iters=self.cfg['runner']['max_iters'],
                   **self.baseline.cuda_memory(self.device))
        self.totals.sums.zero_()
        self.totals.valid_pixels = 0
        self.confusion.matrix.zero_()
        self.updates, self.seconds = 0, 0.
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def validate(self, loader):
        try:
            result, metrics = self.baseline.validate(self.model, loader, self.criterion, self.device, self.cfg,
                                                     self.work / 'vis' / f"iter_{self.p['iter']}", self.colors)
            if any(not math.isfinite(value) for key, value in result.items()
                   if key.startswith('val_patch_loss') and value is not None):
                raise FloatingPointError('Non-finite source Val patch loss')
            return result, metrics
        finally:
            self.baseline.set_train_mode(self.model, self.pretrained_eval)
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def save(self, improved):
        from utils.checkpoint import capture_rng

        window = dict(sums=self.totals.sums.tolist(), valid_pixels=self.totals.valid_pixels,
                      matrix=self.confusion.matrix.tolist(), updates=self.updates, seconds=self.seconds)
        payload = dict(format=ck.FORMAT, version=ck.VERSION, kind='latest', run_id=self.run_id,
                       parent=self.state['parent'], effective_config=self.cfg, initialization=self.initialization,
                       source_identity=self.source_id, resume_identity=self.resume_id, progress=self.p,
                       best=self.p['best'], model_state_dict=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                       scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict() if self.scaler else None,
                       stream=self.stream.state_dict(), window=window, rng=capture_rng(self.generators, self.device))
        ck.validate_latest(payload, self.cfg, self.resume_id, resume=False)
        self.managed_best = ck.publish(self.work, payload, improved, self.managed_best)
        self.state.update(latest=dict(path='latest.pth', iter=self.p['iter']), best=self.p['best'])
        write_json(self.work / 'run_state.json', self.state)
        self.event('checkpoint', latest=self.state['latest'])


def claim_work(cfg):
    work = Path(cfg['work_dir']).absolute()
    mount = Path(cfg['datasets_root']).absolute()
    require(work != mount and mount not in work.parents, 'Output overlaps the data mount')
    work = work.resolve()
    if cfg['resume_from']:
        parent = Path(cfg['resume_from']).resolve().parent
        require(parent != work and parent not in work.parents, 'Parent run must remain read-only')
    claim_output_dirs(work)
    return work


def run(task, cfg):
    work = claim_work(cfg)
    state = dict(run_id=uuid4().hex, parent=None, resume_from=cfg['resume_from'], status='running',
                 task_id=cfg['task_id'], progress=ck.initial_progress(), latest=None, best=None, failure=None)
    state_path = work / 'run_state.json'
    write_json(state_path, state)
    with run_logger(work / 'logs/train.log') as logger:
        try:
            import numpy as np
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError('Source Only requires CUDA. No CPU fallback.')
            device = torch.device('cuda', torch.cuda.current_device())
            if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError('Native CUDA BF16 unsupported. Select fp16 or fp32 explicitly.')
            seed = cfg['seed']
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.use_deterministic_algorithms(cfg['deterministic'])
            torch.backends.cudnn.deterministic = cfg['deterministic']
            torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
            (work / 'configs').mkdir()
            (work / 'vis').mkdir()
            stream = source_stream(task, cfg)
            with (work / 'logs/events.jsonl').open('x', encoding='utf-8') as events:
                session = Session(cfg, stream, device, work, state, logger, events)
                session.prepare(task)
                status = run_updates(cfg, stream, state['progress'], session)
                state['status'] = status
                session.event(status)
        except BaseException as error:
            state.update(status='failed', failure=f'{type(error).__name__}: {error}')
            logger.exception('Source Only failed')
            raise
        finally:
            write_json(state_path, state)
