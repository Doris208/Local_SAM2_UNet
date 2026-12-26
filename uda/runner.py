"""Successful-update training. Heavy imports are confined to the CUDA runtime."""

import json
import math
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

from uda import checkpoint as ck, teacher, mecm, run_io
from uda.config import DINO, PROJECT, BASES, require
from uda.schedule import WarmCosine
from uda.train_config import UDA_RECIPE, RECIPE, common_recipe
from utils.logging_utils import claim_output_dirs, environment_info, run_logger, timestamp, write_json


def source_stream(task, cfg, factory=None):
    if factory is None:
        from uda.data import build_train_stream as factory
    dual = cfg['mode'] == 'uda'
    require(cfg['mode'] in ck.FORMATS and cfg['target']['active'] is dual, 'Unexpected target activation')
    extra = dict(target_batch_size=cfg['uda']['target_batch_size'], recipe=cfg['uda']) if dual else {}
    if cfg.get('backbone') == DINO:
        extra['backbone'] = DINO
    data = cfg['data']
    return factory(task, mode=cfg['mode'], seed=cfg['seed'], source_batch_size=data['train_batch_size'],
                   num_workers=data['num_workers'], pin_memory=data['pin_memory'], datasets_root=cfg['datasets_root'],
                   **extra)


def advance(p, delivered, samples, skipped, cfg):
    """Count one delivered pair and decide events only at successful update boundaries."""
    require(samples > 0 and skipped in (None, 'all_ignore', 'no_mix', 'fp16_overflow'), 'Invalid batch event')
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
    dual = cfg['mode'] == 'uda'
    while p['iter'] < cfg['runner']['max_iters']:
        start = perf_counter()
        try:
            pair = next(stream)
        except Exception as exc:
            raise RuntimeError(f"{cfg['task_id']} step={p['iter']+1} data: {exc}") from exc
        wait_s = perf_counter() - start
        target = pair.get('target')
        if not dual and ('target' not in pair or target is not None):
            raise RuntimeError('Source Only must not receive target data')
        session.batch_wait_s = wait_s
        source = pair['source']
        size = len(source['meta']['stem'])
        lr = session.lr
        if dual:
            try:
                target_size = teacher.check_target(target, cfg['target'])
                require(target_size == size, 'Unpaired source and target tail')
                valid, skipped, losses = session.update(source, target)
            except (ValueError, RuntimeError, FloatingPointError, TypeError, AttributeError) as error:
                meta = target.get('meta') if isinstance(target, dict) else None
                ids = meta.get('sample_id') if isinstance(meta, dict) else None
                raise RuntimeError(f"{cfg['task_id']}/{cfg['name_dataset']} step={p['iter']+1} delivered={stream.delivered} "
                                   f"source={source['meta']['stem']} target={ids}: {error}") from error
            p['target_samples'] += target_size
        else:
            valid, skipped, losses = session.update(source)
        events = advance(p, stream.delivered, size, skipped, cfg)
        if not skipped:
            session.after_update()
        elapsed = perf_counter() - start
        session.record_batch(source, size, valid, skipped, losses, lr, elapsed)
        del pair, source, target
        if skipped:
            if p['consecutive_skips'] >= cfg['runner']['max_consecutive_skips']:
                raise RuntimeError(f"Too many consecutive skips at batch {stream.delivered}: {skipped}")
            continue
        if 'log' in events:
            session.log_window()
        improved = False
        if 'val' in events:
            validation, metrics = session.validate(session.target_val_loader)
            improved = ck.select_best(p, validation, session.run_id, session.selection_identity)
            session.event(**validation, metrics=metrics, improved=improved, best=p['best'])
        if 'save' in events:
            session.save(improved)
        if 'pause' in events:
            return 'paused'
    return 'completed'


def source_loss(model, source, valid, criterion, device, cfg, stats=None):
    """Return a differentiable scalar and detached monitoring values from one forward."""
    from uda.runtime import autocast

    transfer = dict(device=device, non_blocking=cfg['data']['pin_memory'])
    image = source['image'].to(**transfer)
    labels = source['label'].to(**transfer)
    if cfg['mode'] == 'uda':
        import torch
        require(labels.ndim == 3 and labels.dtype == torch.long and labels.device == device
                and labels.shape[0] == len(source['meta']['stem']), 'Invalid source labels')
        teacher.check_tensor(image, (labels.shape[0], 3, *labels.shape[1:]), device, 'source image')
    with autocast(cfg['precision']):
        if 'modules' in cfg:
            from uda.structure import source_footprint
            result = model(image, valid=source_footprint(source['meta'], image), details=True,
                           evidence=cfg['modules']['M2'])
            outputs = result.heads
        else:
            outputs = model(image)
    if cfg['mode'] == 'uda':
        for i, out in enumerate(outputs):
            teacher.check_tensor(out, (labels.shape[0], 5, *labels.shape[1:]), device, f'source logits {i}')
    sums = criterion.sums(outputs, labels)
    objective = criterion.objective(sums, valid)
    if cfg.get('modules', {}).get('M2'):
        from uda.reliability import evidence_loss
        raw = evidence_loss(result.evidence, labels)
        weighted = raw * cfg['uda']['options']['M2']['evidence_loss']
        stats.update(source_seg_sum=objective.detach().item(), evidence_raw_sum=raw.detach().item(),
                     evidence_weighted_sum=weighted.detach().item())
        objective = objective + weighted
    return objective, sums.detach(), outputs[0].detach().argmax(dim=1), labels


def commit_step(optimizer, scaler):
    if scaler is None:
        optimizer.step()
        return None
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return 'fp16_overflow' if scaler.get_scale() < scale else None


def optimize(loss, optimizer, scaler):
    teacher.backward(loss, scaler)
    return commit_step(optimizer, scaler)


class Session:
    def __init__(self, cfg, stream, device, work, state, logger, events):
        import torch
        from uda import runtime as baseline
        from utils.losses import DeepSupervisionCE, PixelLossTotals
        from utils.metrics import MulticlassConfusion

        self.torch, self.baseline = torch, baseline
        self.cfg, self.stream, self.device = cfg, stream, device
        self.work, self.state, self.logger, self.events = work, state, logger, events
        self.run_id, self.p = state['run_id'], state['progress']
        self.managed_best = None
        self.validations = []
        self.pending_val = None
        self.history_status = 'pending'
        self.first_batch = True
        self.source_sum = 0.
        self.audit_model = cfg['trace_batches'] and cfg['runner']['max_iters'] <= 4
        self.generators = {'target_val': torch.Generator().manual_seed(cfg['seed'])}
        dataset = stream.source_train
        self.criterion = DeepSupervisionCE(dataset.num_classes, dataset.ignore_index, cfg['loss']['head_weights'])
        self.totals = PixelLossTotals(self.criterion, device)
        self.confusion = MulticlassConfusion(dataset.num_classes, dataset.ignore_index, device)
        self.updates, self.seconds = 0, 0.
        self.data_wait_s = 0.
        if cfg['mode'] == 'uda':
            self.mix_totals, self.mix_window = mecm.empty_stats(cfg['ablation']), mecm.empty_stats(cfg['ablation'])
            self.batch_window = []
            self.audit = cfg['run_purpose'] == 'smoke'
            self.audit_model = self.audit or self.audit_model
            self.norm = stream.source_config['loader']['normalization']

    @property
    def lr(self):
        return self.optimizer.param_groups[0]['lr']

    def event(self, event, **values):
        record = dict(timestamp=timestamp(), event=event, seed=self.cfg['seed'], run_id=self.run_id, mode=self.cfg['mode'],
                      experiment_id=self.cfg['experiment_id'],
                      task_id=self.cfg['task_id'], direction=self.cfg['name_dataset'], **self.p)
        if self.cfg['mode'] == 'uda':
            record.update(run_purpose=self.cfg['run_purpose'], uda_version=self.cfg['uda']['version'])
        if 'recipe_sha256' in self.cfg:
            record.update(recipe_sha256=self.cfg['recipe_sha256'], ablation=self.cfg['ablation'])
        record.update(values)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.events.write(line + '\n')
        self.events.flush()
        if event == 'source_train':
            if self.cfg['mode'] == 'uda':
                self.source_record = record
            else:
                self.logger.info(run_io.window_line(record))
        elif event == 'mix_train':
            self.logger.info(run_io.window_line(self.source_record, record['window']))
            if 'modules' in self.cfg:
                keys = ('transitions', 'source_seg', 'evidence_raw', 'evidence_weighted', 'source_total',
                        'E_mean', 'D_mean', 'structure_fraction', 'support_mean', 'r_mean', 'conflict_mean')
                self.logger.info('%s %s', self.cfg['ablation'], {k: record['window'][k] for k in keys
                                                                 if k in record['window']})
        elif event == 'skip':
            self.logger.warning('Skipped batch %d (%s)', record['attempted_batches'], record['status'])
        elif event == 'target_val':
            self.pending_val = record
        elif event == 'checkpoint':
            if self.pending_val is None:
                self.logger.info('Checkpoint [%d]  latest.pth updated', record['iter'])
                return
            matches = run_io.committed_vals([self.pending_val, record], mode=self.cfg['mode'])
            require(len(matches) == 1, 'Checkpoint does not match pending Target Val')
            val = matches[0]
            self.pending_val = None
            if self.cfg['mode'] == 'uda' and val['iter'] >= 5000:
                classes = self.cfg['classes']
                if 'tree' in classes:
                    tree = val['metrics']['per_class'][classes.index('tree')]['iou']
                    if tree is not None and tree <= .01:
                        self.logger.warning('Target Val Tree IoU <= 1%% at %d', val['iter'])
                if self.validations and (val['mix_cumulative']['positive_target_updates'] ==
                                         self.validations[-1]['mix_cumulative']['positive_target_updates']):
                    self.logger.warning('No positive target weight since last validation at %d', val['iter'])
            self.validations.append(val)
            self.export_history()
            status = [f"{self.work / 'latest.pth'} updated", 'val_history.csv '+self.history_status]
            if self.cfg['logging']['vis_num_samples']:
                vis = self.work / 'vis' / 'target_val' / f"iter_{val['iter']}"
                status.append(f'vis {vis}' if vis.is_dir() else f'vis missing: {vis}')
            self.logger.info('%s  |  %s', run_io.validation_block(val, self.cfg), '  |  '.join(status))
        elif event in ('completed', 'paused'):
            best = record['best']
            last = self.validations[-1] if self.validations else None
            summary = f"{100*last['metrics']['mIoU']:.2f}% @ {last['iter']}" if last else 'unavailable'
            self.logger.info('%s at %d  last Target Val mIoU %s  |  Target Test not run  |  %s',
                             event, record['iter'], summary, self.artifacts())

    def artifacts(self):
        best = self.p['best']
        chosen = (f"{100*best['score']:.2f}% @ {best['iter']} {self.work / best['path']} from {best['run_id']}"
                  if best else 'pending')
        latest = self.work / 'latest.pth' if self.state['latest'] else 'pending'
        return (f"output {self.work}\n  log {self.work / self.state['log']}\n"
                f"  validation {self.work / 'val_history.csv'} ({self.history_status})\n"
                f"  latest {latest}\n  best Target Val mIoU {chosen}")

    def export_history(self):
        if not self.validations:
            return
        try:
            run_io.write_history(self.work / 'val_history.csv', self.validations, self.cfg, compact=True)
            self.history_status = 'updated'
        except OSError as error:
            self.history_status = 'update failed'
            self.logger.warning('Cannot update val_history.csv (%s). Close Excel for next Val or export with '
                                'python -B tools/run_uda_baselines.py val-history --run-dir "%s" --out-dir NEW_DIR',
                                error, self.work)

    def inherit_history(self):
        from uda.diagnostics import committed, history, selection

        parent = self.state['parent']
        rows, _, _, identity, _ = history(Path(parent['path']).parent, until=parent['iter'])
        require(identity == self.resume_id, 'Parent identity differs')
        rows = committed(rows, parent)
        require(all(rows[-1][k] == v for k, v in self.p.items())
                and rows[-1]['best_sha256'] == self.state['best_sha256'], 'Parent progress or student digest differs')
        if self.cfg['mode'] == 'uda':
            from uda.diagnostics import aggregate
            aggregate(rows, self.cfg, identity)
            require(rows[-1]['mix_totals'] == self.mix_totals and rows[-1]['pending_mix'] == self.mix_window
                    and rows[-1]['pending_target_batches'] == self.batch_window,
                    'Parent windows differ from restored state')
        self.validations = run_io.committed_vals(rows, mode=self.cfg['mode'])
        expected = list(range(self.cfg['evaluation']['interval'], parent['iter']+1, self.cfg['evaluation']['interval']))
        require([r['iter'] for r in self.validations] == expected, 'Incomplete parent Target Val commits')
        if self.p['best']:
            chosen = selection(rows, self.p['best'], self.selection_identity)
            require(chosen['best_sha256'] == self.state['best_sha256'], 'Parent best is not the selected student')
        self.export_history()

    def prepare(self, task):
        from uda.variants import build_student
        from utils.checkpoint import restore_rng

        from uda.evaluation import selected_data, selection_identity

        torch, cfg = self.torch, self.cfg
        val_cfg, val = selected_data(task, cfg, 'target_val')
        self.selection_identity = selection_identity(task, cfg, val_cfg, val)
        if cfg['mode'] == 'uda':
            require({r['tile_id'] for r in self.stream.target_records} == set(self.selection_identity['splits']['train']),
                    f"{cfg['task_id']}: target Train index differs from split manifest at {val.data_root}")
        self.state.update(selection=cfg['selection'], selection_sha256=self.selection_identity['sha256'])
        self.target_val_loader = self.baseline.prepare_tile_loader(cfg, val, self.generators['target_val'])
        self.colors = self.baseline.label_colors(val_cfg)
        first = val.stems[0]
        self.logger.info('%s %s | supervised Train %s/%s | unlabeled target Train %s | Target Test disabled\n'
                         'Target Val %s/%s split=val root=%s | %d tiles | %d patches\n  image %s\n  GT %s',
                         cfg['task_id'], cfg['mode'], cfg['source']['domain'], cfg['source']['view'],
                         cfg['target']['active'], val_cfg['domain'], val_cfg['view'], val.data_root,
                         self.selection_identity['tiles'], len(val), val.images[first], val.labels[first])
        resume = None
        if cfg['resume_from']:
            resume = ck.load_file(cfg['resume_from'], 'latest', cfg['mode'])
            self.initialization = resume['initialization']
        else:
            path = cfg['dinov2_checkpoint' if cfg.get('backbone') == DINO else 'hiera_checkpoint']
            self.initialization = dict(path=path, sha256=ck.file_digest(path))
        self.source_id, self.resume_id = ck.identities(cfg, self.stream, self.initialization['sha256'],
                                                       self.selection_identity)
        if resume is not None:
            ck.validate_latest(resume, cfg, self.resume_id)
            self.stream.load_state_dict(resume['stream'])
            self.p.update(resume['progress'])
            self.state['parent'] = dict(run_id=resume['run_id'], path=cfg['resume_from'], iter=self.p['iter'],
                                        attempted_batches=self.p['attempted_batches'])
        self.model = build_student(cfg['model'], cfg['source'], self.stream.source_train.num_classes,
                                   None if resume else self.initialization['path']).to(self.device)
        self.pretrained_eval = [m for m in self.model.modules() if not m.training]
        if 'modules' in cfg:
            self.baseline.parameter_groups(self.model)
        if cfg['mode'] == 'uda':
            self.teacher = teacher.clone_teacher(self.model, torch.equal if self.audit else None)
        trainable = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        params = list(trainable.values())
        opt = cfg['optimizer']
        group = dict(params=params, param_names=list(trainable))
        self.optimizer = torch.optim.AdamW([group], lr=opt['lr'], weight_decay=opt['weight_decay'], betas=tuple(opt['betas']))
        if cfg['mode'] == 'uda' and self.audit:
            self.pair_check = self.baseline.audit_pair(self.model, self.teacher, self.optimizer)
            self.calls = []
            for network, name in ((self.model, 'student'), (self.teacher, 'teacher')):
                network.register_forward_hook(lambda module, inputs, outputs, role=name: self.calls.append(role))
        schedule = cfg['lr_scheduler']
        if schedule['type'] == 'CosineAnnealingLR':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=schedule['T_max'], eta_min=schedule['eta_min'])
        else:
            self.scheduler = WarmCosine(self.optimizer, schedule)
        self.scaler = torch.amp.GradScaler('cuda') if cfg['precision'] == 'fp16' else None
        if resume is not None:
            self.restore(resume)
        self.baseline.set_train_mode(self.model, self.pretrained_eval)
        if cfg['mode'] == 'uda':
            self.bn_pairs = teacher.paired_bn(self.model, self.teacher)
            if self.audit:
                self.student_hits = []
                for name, (layer, _) in self.bn_pairs.items():
                    layer.register_forward_hook(lambda m, x, y, key=name:
                                                self.student_hits.append(key) if m.training else None)
        self.snapshot(task, params)
        if cfg.get('backbone') == DINO and cfg['trace_batches']:
            observed = set()

            def log_geometry(module, inputs, outputs):
                size = tuple(inputs[0].shape)
                if size in observed:
                    return
                observed.add(size)
                b, _, h, w = size
                grid = ((h + 13) // 14, (w + 13) // 14)
                levels = [(b, p.out_channels, (h+s-1)//s, (w+s-1)//s)
                          for p, s in zip(module.projections, module.strides)]
                self.logger.info('%s input=%s checked grid=%s levels=%s logits=%s',
                                 DINO, size, grid, levels, [tuple(t.shape) for t in outputs])

            self.model.register_forward_hook(log_geometry)
        self.logger.info('Selection SHA256 %s | schedule %s | next_lr %.10g | recipe %s',
                         self.selection_identity['sha256'], schedule, self.lr, cfg.get('recipe_sha256', 'default'))
        self.logger.info('Train samples source=%d target=%d | normalization %s | declared channels %s | '
                         'decode=stored order (no BGR swap); physical identity uses dataset provenance',
                         len(self.stream.source_train), self.stream.target_size if cfg['mode'] == 'uda' else 0,
                         task['normalization'], {r: cfg[r]['channel_order'] for r in ('source', 'target')})
        self.logger.info('%s  %s  seed %d  batch %d  updates %d  Target Val every %d  %s %s',
                         cfg['name_dataset'], cfg['experiment_id'], cfg['seed'], cfg['data']['train_batch_size'],
                         cfg['runner']['max_iters'], cfg['evaluation']['interval'], self.device, cfg['precision'])
        if cfg['mode'] == 'uda':
            self.logger.info('UDA settings %s  SRCS %s', cfg['uda'], self.stream.srcs_identity['classes'])
        if resume is not None:
            self.logger.info('Resume %s at %d', cfg['resume_from'], self.p['iter'])
            self.inherit_history()
        self.logger.info('Init %s  %s', self.initialization['path'], self.artifacts())
        torch.cuda.reset_peak_memory_stats(self.device)
        if resume is not None:
            restore_rng(resume['rng'], self.generators, self.device)
            self.event('resume', parent=self.state['parent'], inherited_best=self.p['best'], next_lr=self.lr)
        else:
            self.event('start', source=cfg['source'], max_iters=cfg['runner']['max_iters'], next_lr=self.lr)
        if cfg['mode'] == 'uda' and self.audit:
            self.event('teacher_check', independent=True, resting_eval=True, no_grad=True,
                       pseudo_bn=cfg['uda']['teacher_pseudo_bn'], bn_names=sorted(self.bn_pairs), **self.pair_check)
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
        if self.cfg['mode'] == 'uda':
            ck.check_parameters(self.teacher.state_dict(), resume['teacher_state_dict'])
            self.teacher.load_state_dict(resume['teacher_state_dict'], strict=True)
            teacher.check_teacher(self.teacher)
            self.mix_totals = resume['mix_totals']
            self.mix_window = resume['window']['mix']
            self.batch_window = resume['window']['target_batches']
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
        self.source_sum = window.get('source_sum', None if self.updates else 0.)
        self.data_wait_s = window.get('data_wait_s', None if self.updates else 0.)
        best = ck.referenced_best(resume, Path(self.cfg['resume_from']).parent)
        if best is not None:
            ck.check_parameters(self.model.state_dict(), best['model_state_dict'])
            self.state['best_sha256'] = resume['best_sha256']
            name = best['best']['path']
            self.managed_best = ck.inherit_best(self.work/name, Path(self.cfg['resume_from']).parent/name,
                                                resume['best_sha256'])
            self.state['best'] = best['best']

    def snapshot(self, task, params):
        base = BASES / ('uda_isprs.py' if task['group'] == 'isprs' else 'uda_goji.py')
        paths = [PROJECT / task['config'], base, RECIPE]
        details = {}
        if 'recipe_sha256' in self.cfg:
            details['common_recipe'] = common_recipe(self.cfg)
        if self.cfg['mode'] == 'uda':
            from uda.comparison import spatial_evidence
            paths.append(UDA_RECIPE)
            details['implementation_sha256'] = {
                name: ck.file_digest(PROJECT / name) for name in (
                    'SAM2UNet.py', 'uda/train_config.py', 'uda/data.py', 'uda/teacher.py', 'uda/mecm.py',
                    'uda/runner.py', 'uda/runtime.py', 'uda/schedule.py', 'uda/srcs.py', 'uda/checkpoint.py', 'utils/losses.py')}
            details['srcs_index'] = self.stream.srcs_identity
            details['comparison_identity'] = spatial_evidence(
                self.stream.target_records, self.resume_id['adaptation'], self.run_id)
        env = environment_info(self.torch, self.device)
        env.update(trainable_parameters=sum(p.numel() for p in params),
                   total_parameters=sum(p.numel() for p in self.model.parameters()),
                   pretrained_eval_modules=len(self.pretrained_eval))
        if self.cfg.get('backbone') == DINO:
            details.setdefault('implementation_sha256', {}).update(self.cfg['model']['implementation_sha256'])
            counts = {k: sum(p.numel() for p in group)
                      for k, group in self.baseline.parameter_groups(self.model).items()}
            env.update(backbone=DINO, attention=self.cfg['model']['attention'], parameter_groups=counts,
                       active_trainable_parameters=env['trainable_parameters'] - counts['up4_unused'])
            self.logger.info('%s | attention=%s | total=%d active=%d | groups=%s | initialization=%s',
                             DINO, env['attention'], env['total_parameters'], env['active_trainable_parameters'],
                             counts, self.initialization)
        if 'modules' in self.cfg:
            from uda.variants import SETTINGS
            paths.append(SETTINGS)
            details['implementation_sha256'].update(self.cfg['model']['implementation_sha256'])
            counts = {k: sum(p.numel() for p in group)
                      for k, group in self.baseline.parameter_groups(self.model).items()}
            env.update(parameter_groups=counts, additional_parameters=sum(
                n for k, n in counts.items() if k.startswith('dynamic_') or k == 'evidence_head'))
            self.logger.info('%s | groups=%s | additional=%d', self.cfg['ablation'], counts, env['additional_parameters'])
        files = {p.relative_to(PROJECT).as_posix(): p.read_text(encoding='utf-8') for p in paths}
        write_json(self.work / 'config.json', run_io.snapshot(
            self.cfg, self.resume_id, source=self.stream.source_config, recipes=files, environment=env,
            initialization=self.initialization, **details))

    def update(self, source, target=None):
        if self.first_batch:
            for role, batch in (('source', source), ('target', target)):
                if batch is not None:
                    image = batch['image']
                    self.logger.info('First %s batch shape=%s normalized range=[%.5g, %.5g]',
                                     role, tuple(image.shape), image.min().item(), image.max().item())
            self.first_batch = False
        if target is not None:
            if self.audit:
                self.calls.clear()
                self.student_hits.clear()
                if 'modules' in self.cfg:
                    counters = {name: layer.num_batches_tracked.clone()
                                for name, (layer, _) in self.bn_pairs.items()}
            self.batch_stats = None
            self.trace = dict(target_batch_size=len(target['image']), teacher_attempted=False, mix_backward=False, mix_committed=False)
            meta = source['meta']
            self.trace.update({k: v.tolist() for k, v in meta.items() if k.startswith('srcs_')})
            if self.cfg['trace_batches']:
                self.trace.update(target_meta=teacher.trace_meta(target['meta']),
                                  positions=self.stream.state_dict()['positions'])
        valid = self.baseline.batch_valid_pixels(source)
        if not valid:
            return 0, 'all_ignore', None
        if target is not None:
            prepared = mecm.prepare(source, target, self.teacher, self.cfg, self.device, self.stream.delivered,
                                    self.norm, self.trace, visualize=self.p['iter'] < 2, bn_pairs=self.bn_pairs)
            if prepared is None:
                return valid, 'no_mix', None
        self.optimizer.zero_grad(set_to_none=True)
        supervised, sums, prediction, labels = source_loss(
            self.model, source, valid, self.criterion, self.device, self.cfg, prepared.stats if target is not None else None)
        source_value = supervised.detach().item()
        if not math.isfinite(source_value):
            raise FloatingPointError(f'Non-finite source loss at delivered batch {self.stream.delivered}')
        if target is None:
            skipped = optimize(supervised, self.optimizer, self.scaler)
            if not skipped and self.source_sum is not None:
                self.source_sum += source_value
        else:
            teacher.backward(supervised, self.scaler)
            del supervised
            stats = mecm.mix_backward(self.model, prepared, self.cfg, self.scaler, source_value,
                                      (sums/valid).tolist(), self.trace)
            self.batch_stats = stats
            if self.audit:
                require(self.calls == ['teacher', 'student', 'student'], 'Invalid forward count or order')
                require(self.student_hits == self.trace['target_bn_hits'] * 2,
                        'Student source/mix BN paths differ from teacher')
                if 'modules' in self.cfg:
                    require(self.torch.stack([layer.num_batches_tracked == counters[name]+2
                                              for name, (layer, _) in self.bn_pairs.items()]).all(),
                            'Student BN must track source and mixed batches exactly once each')
                    self.trace['student_bn_increments'] = 2
                self.trace.update(forwards=list(self.calls), student_bn_hits=self.student_hits.copy())
            skipped = commit_step(self.optimizer, self.scaler)
            if not skipped:
                self.trace['mix_committed'] = True
                self.p['mix_updates'] += 1
                self.p['mixed_target_pixels'] += stats['mix_tgt_pixels']
                mecm.accumulate(self.mix_totals, stats)
                mecm.accumulate(self.mix_window, stats)
                self.batch_window.append(mecm.batch_observation(stats))
                if prepared.panels is not None:
                    self.baseline.save_mix(self.work/'vis'/f"mix_{self.p['iter']+1}", prepared.panels,
                                           self.norm, self.colors)
                    if self.p['iter'] == 0 and prepared.maps:
                        self.baseline.save_support(self.work/'vis'/'weak_support', prepared.maps)
        if target is None or not skipped:
            self.totals.update(sums, valid)
            self.confusion.update(prediction, labels, check_ids=False)
        losses = self.criterion.means(sums, valid) if self.cfg['trace_batches'] or skipped else None
        return valid, skipped, losses

    def after_update(self):
        if self.cfg['mode'] == 'uda':
            decay = teacher.decay(self.p['iter'], self.cfg['uda']['teacher_decay_cap'])
            evidence = teacher.update_teacher(self.model, self.teacher, decay, self.torch, self.audit)
            self.p['teacher_decay'] = decay
            self.p['teacher_updates'] += 1
            if self.audit:
                self.trace['teacher_check'] = evidence
        used_lr = self.lr
        self.scheduler.step()
        self.p.update(lr=used_lr, next_lr=self.lr)
        require(self.scheduler.last_epoch == self.p['iter'], 'Scheduler step mismatch')
        if self.cfg['mode'] == 'uda':
            require(self.scheduler.last_epoch == self.p['teacher_updates'] == self.p['iter'], 'UDA scheduling mismatch')
        self.updates += 1
        if getattr(self, 'audit_model', False):
            from uda.runtime import check_gradients
            if self.cfg['mode'] == 'uda':
                teacher.check_teacher(self.teacher)
            self.event('model_check', gradients=check_gradients(self.model))
            self.audit_model = getattr(self, 'audit', False)

    def record_batch(self, source, size, valid, skipped, losses, lr, elapsed):
        if not skipped or self.cfg['mode'] == 'source_only':
            self.seconds += elapsed
            if self.data_wait_s is not None:
                self.data_wait_s += self.batch_wait_s
        if skipped or self.cfg['trace_batches']:
            meta = source['meta']
            details = dict(batch_size=size, valid_pixels=valid, status=skipped or 'updated', losses=losses,
                           lr=lr, next_lr=self.lr, scheduler_step=self.scheduler.last_epoch, seconds=elapsed)
            if self.cfg.get('backbone') == DINO or 'modules' in self.cfg:
                details.update(self.baseline.cuda_memory(self.device))
                if 'modules' in self.cfg:
                    details['live_mib'] = self.torch.cuda.memory_allocated(self.device)/(1024**2)
            if self.cfg['mode'] == 'uda':
                stats = self.batch_stats
                details.update(self.trace, mix_attempt=mecm.summarize(stats, self.cfg['ablation']) if stats else None)
                if skipped:
                    details.update(source_ids=meta['stem'])
            if skipped:
                self.event('skip', **details)
            if self.cfg['trace_batches']:
                if self.cfg.get('backbone') == DINO:
                    self.logger.info('%s step=%d status=%s seconds=%.3f peak=%.1f MiB q_B=%s',
                                     DINO, self.p['iter'], details['status'], elapsed, details['peak_allocated_mib'],
                                     details.get('batch_q', 'N/A'))
                self.event('batch', **details, stems=meta['stem'], tile_ids=meta['tile_id'],
                           windows=meta['window'].tolist(), crops=meta['crop_bbox'].tolist())

    def log_window(self):
        self.torch.cuda.synchronize(self.device)
        source = self.totals.compute()
        if self.cfg['mode'] == 'source_only':
            source['mean_step_source'] = self.source_sum/self.updates if self.source_sum is not None else None
            self.source_sum = 0.
        self.event('source_train', **source, valid_pixels=self.totals.valid_pixels,
                   train_crop=self.confusion.compute(), window_updates=self.updates, seconds=self.seconds,
                   max_iters=self.cfg['runner']['max_iters'], data_wait_s=getattr(self, 'data_wait_s', None),
                   **self.baseline.cuda_memory(self.device))
        if self.cfg['mode'] == 'uda':
            stats = mecm.summarize(self.mix_window, self.cfg['ablation'])
            self.event('mix_train', window=stats, target_batches=self.batch_window, loss_src=stats['loss_src'], loss_mix=stats['loss_mix'],
                       loss_mix_source=stats['loss_mix_source'], loss_mix_target=stats['loss_mix_target'],
                       loss_total=stats['loss_total'], seconds=self.seconds, **self.baseline.cuda_memory(self.device))
            self.mix_window = mecm.empty_stats(self.cfg['ablation'])
            self.batch_window = []
        self.totals.sums.zero_()
        self.totals.valid_pixels = 0
        self.confusion.matrix.zero_()
        self.data_wait_s = 0.
        self.updates, self.seconds = 0, 0.
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def validate(self, loader):
        from utils.checkpoint import capture_rng, restore_rng

        require(loader is self.target_val_loader and loader.dataset.split == 'val', 'Expected Target Val loader')
        rng = capture_rng(self.generators, self.device)
        audit = getattr(self, 'audit', False)
        if audit:
            teacher_before = self.baseline.state_digest(self.teacher.state_dict())
        try:
            result, metrics = self.baseline.validate(self.model, loader, self.criterion, self.device, self.cfg,
                                                     self.work / 'vis' / 'target_val' / f"iter_{self.p['iter']}", self.colors)
            if any(not math.isfinite(value) for key, value in result.items()
                   if key.startswith('val_patch_loss') and value is not None):
                raise FloatingPointError('Non-finite Target Val patch loss')
            result.update(ck.selection_fields(self.selection_identity))
            if self.cfg.get('backbone') == DINO and self.cfg['trace_batches']:
                self.logger.info('%s native Target Val seconds=%.3f peak=%.1f MiB', DINO,
                                 result['val_time_s'], result['val_peak_allocated_mib'])
            result['tree_errors'] = run_io.tree_errors(metrics, self.cfg['classes'])
            return result, metrics
        finally:
            restore_rng(rng, self.generators, self.device)
            if audit:
                current = capture_rng(self.generators, self.device)
                require(all(current[k] == rng[k] for k in ('python', 'numpy'))
                        and all(self.torch.equal(current[k], rng[k]) for k in ('torch', 'cuda'))
                        and self.torch.equal(current['loaders']['target_val'], rng['loaders']['target_val'])
                        and teacher_before == self.baseline.state_digest(self.teacher.state_dict()),
                        'Validation mutated training RNG or teacher')
            self.baseline.set_train_mode(self.model, self.pretrained_eval)
            if self.cfg['mode'] == 'uda':
                teacher.check_teacher(self.teacher)
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def save(self, improved):
        from utils.checkpoint import capture_rng

        window = dict(sums=self.totals.sums.tolist(), valid_pixels=self.totals.valid_pixels,
                      matrix=self.confusion.matrix.tolist(), updates=self.updates, seconds=self.seconds,
                      data_wait_s=self.data_wait_s)
        if self.cfg['mode'] == 'source_only':
            window['source_sum'] = self.source_sum
        payload = dict(format=ck.FORMATS[self.cfg['mode']], version=ck.VERSIONS[self.cfg['mode']], kind='latest', run_id=self.run_id,
                       parent=self.state['parent'], effective_config=self.cfg, initialization=self.initialization,
                       selection_identity=self.selection_identity, best_sha256=self.state['best_sha256'],
                       source_identity=self.source_id, resume_identity=self.resume_id, progress=self.p,
                       best=self.p['best'], model_state_dict=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                       scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict() if self.scaler else None,
                       stream=self.stream.state_dict(), window=window, rng=capture_rng(self.generators, self.device))
        if self.cfg['mode'] == 'uda':
            window.update(mix=self.mix_window, target_batches=self.batch_window)
            payload.update(mode='uda', adaptation_identity=self.resume_id['adaptation'], inference_role='student',
                           run_purpose=self.cfg['run_purpose'], teacher_state_dict=self.teacher.state_dict(),
                           mix_totals=self.mix_totals)
        ck.validate_latest(payload, self.cfg, self.resume_id, resume=False)
        self.managed_best = ck.publish(self.work, payload, improved, self.managed_best)
        self.state.update(best_sha256=payload['best_sha256'], best=self.p['best'],
                          latest=dict(path='latest.pth', iter=self.p['iter']))
        write_json(self.work / 'run_state.json', self.state)
        evidence = {}
        if self.cfg['mode'] == 'uda':
            from uda.protocol import digest
            evidence.update(mix_totals=self.mix_totals, pending_mix=self.mix_window,
                            pending_target_batches=self.batch_window,
                            checkpoint_version=ck.VERSIONS['uda'],
                            positions=payload['stream']['positions'], stream_sha256=digest(payload['stream']['identity']))
            if self.audit:
                if 'modules' in self.cfg:
                    evidence.update(scheduler_state=payload['scheduler'], amp_state=payload['scaler'],
                                    host_rng_sha256=digest([payload['rng']['python'], payload['rng']['numpy']]),
                                    rng_sha256=self.baseline.state_digest({
                                        'cpu': payload['rng']['torch'], 'cuda': payload['rng']['cuda'],
                                        'loader': payload['rng']['loaders']['target_val']}))
                moments = {f'{i}/{k}': v for i, state in payload['optimizer']['state'].items()
                           for k, v in state.items()}
                evidence.update(optimizer_sha256=self.baseline.state_digest(moments),
                                teacher_sha256=self.baseline.state_digest(payload['teacher_state_dict']),
                                student_sha256=self.baseline.state_digest(payload['model_state_dict']))
        self.event('checkpoint', latest=self.state['latest'], best_sha256=payload['best_sha256'],
                   selection_sha256=self.selection_identity['sha256'], **evidence)


def claim_work(cfg):
    work = Path(cfg['work_dir']).absolute()
    mount = Path(cfg['datasets_root']).absolute()
    require(work != mount and mount not in work.parents, 'Output overlaps the data mount')
    if 'recipe_sha256' in cfg:
        from uda.protocol import check_output
        check_output(work)
        if 'modules' in cfg:
            require(not work.exists(), f'Variant directory already exists: {work}')
    work = work.resolve()
    if cfg['resume_from']:
        path = Path(cfg['resume_from']).absolute()
        require(path.is_file() and all(not p.is_symlink() for p in (path, *path.parents)),
                'Missing or linked resume checkpoint')
        parent = path.resolve().parent
        require(parent != work and parent not in work.parents, 'Parent run must remain read-only')
    claim_output_dirs(work)
    return work


def run(task, cfg):
    if 'modules' in cfg and cfg['run_purpose'] == 'smoke':
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    work = claim_work(cfg)
    state = dict(run_id=uuid4().hex, parent=None, resume_from=cfg['resume_from'], status='running',
                 mode=cfg['mode'], task_id=cfg['task_id'], experiment_id=cfg['experiment_id'],
                 progress=ck.initial_progress(cfg['mode']),
                 latest=None, best=None, best_sha256=None, failure=None, **run_io.new_logs())
    if cfg['mode'] == 'uda':
        state.update(run_purpose=cfg['run_purpose'], direction=cfg['name_dataset'], uda_version=cfg['uda']['version'])
    state_path = work / 'run_state.json'
    write_json(state_path, state)
    with run_logger(work / state['log']) as logger:
        try:
            import numpy as np
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError('Training requires CUDA. No CPU fallback.')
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
            (work / 'vis').mkdir()
            smoke = cfg.get('run_purpose') == 'smoke'
            if smoke:
                from uda.data import guard_target_train, audit_tail
                guard_target_train(cfg['target']['root'])
            stream = source_stream(task, cfg)
            with (work / state['events']).open('x', encoding='utf-8') as events:
                session = Session(cfg, stream, device, work, state, logger, events)
                session.prepare(task)
                if smoke:
                    session.event('tail_check', target_label_guard=True, **audit_tail(stream))
                status = run_updates(cfg, stream, state['progress'], session)
                state['status'] = status
                session.event(status)
        except BaseException as error:
            state.update(status='failed', failure=f'{type(error).__name__}: {error}')
            if 'out of memory' in str(error).lower():
                if cfg.get('backbone') == DINO:
                    logger.warning('DINOv2 OOM. Check the failing stage, native resolution and SDPA backend.')
                else:
                    logger.warning('Out of memory. Check GPU usage and batch sizes before restarting.')
            logger.exception('%s failed', cfg['mode'])
            raise
        finally:
            write_json(state_path, state)
