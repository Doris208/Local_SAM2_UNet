"""Versioned Source Only and EMA checkpoints. State checks also run without PyTorch."""

from hashlib import sha256
import math
from pathlib import Path

from uda import ema
from uda.config import ALIASES, CLASSES, SELECTION, require


FORMAT = 'sam2_unet.source_only'
FORMATS = {'source_only': FORMAT, 'ema': 'sam2_unet.ema'}
EMA_FIELDS = ('mode', 'adaptation_identity', 'inference_role', 'run_purpose')
VERSION = 2
METRIC = 'val_tile_mIoU'


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def identities(cfg, stream, init_sha256, selection_identity):
    require(isinstance(init_sha256, str) and len(init_sha256) == 64
            and all(c in '0123456789abcdef' for c in init_sha256), 'Invalid initial weight digest')
    settings = ('group', 'model', 'seed', 'precision', 'deterministic', 'cudnn_benchmark', 'data',
                'runner', 'optimizer', 'lr_scheduler', 'loss', 'evaluation', 'selection')
    source = {k: cfg[k] for k in settings}
    ds = stream.source_config
    source.update(input=stream.source_identity, initialization_sha256=init_sha256,
                  protocol={k: ds[k] for k in ('dataset_name', 'domain', 'view', 'channel_order', 'classes',
                                                'palette', 'num_classes', 'ignore_index', 'ignore_color',
                                                'source_labels', 'loader', 'clip_size', 'stride_size')},
                  train_samples=len(stream.source_train))
    resume = dict(source=source, selection_identity=selection_identity, mode=cfg['mode'], task_id=cfg['task_id'], direction=cfg['name_dataset'],
                  stream=stream.state_dict()['identity'], log_interval=cfg['logging']['interval'])
    if cfg['mode'] == 'ema':
        adaptation = dict(method='ema', task_id=cfg['task_id'], direction=cfg['name_dataset'], group=cfg['group'],
                          source={k: cfg['source'][k] for k in ('domain', 'view')},
                          target=resume['stream']['target'], target_size=stream.target_size, recipe=cfg['ema'],
                          inference_role='student', classes=cfg['classes'])
        resume.update(adaptation=adaptation, run_purpose=cfg['run_purpose'])
    return source, resume


def initial_progress(mode='source_only'):
    p = dict(iter=0, attempted_batches=0, source_samples=0, all_ignore_batches=0, fp16_overflow_batches=0,
             consecutive_skips=0, last_val_iter=0, best=None, lr=None, next_lr=None)
    if mode == 'ema':
        p.update(target_samples=0, ema_updates=0, target_updates=0, alpha=None)
    return p


def check_counts(progress, delivered):
    p = progress
    require(delivered == p['attempted_batches'] == p['iter'] + p['all_ignore_batches'] + p['fp16_overflow_batches'],
            'Delivered batches disagree with updates and skips')


def valid_score(score):
    return type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def best_record(step, score, run_id, selection_sha256):
    require(valid_score(score) and valid_digest(selection_sha256), 'Invalid Target Val score or identity')
    return dict(iter=step, score=score, run_id=run_id, metric=METRIC, path=f'best_mIoU_iter_{step}.pth',
                eval_split='target_val', selection_sha256=selection_sha256, student=True)


def selection_fields(identity):
    return dict(event='target_val', eval_split='target_val', role='target', split='val',
                domain=identity['domain'], view=identity['view'], selection_sha256=identity['sha256'])


def select_best(progress, validation, run_id, identity):
    require(identity['selection'] == SELECTION and identity['split'] == 'val' and identity['role'] == 'target'
            and all(validation.get(k) == v for k, v in selection_fields(identity).items())
            and validation['val_tiles'] == identity['tiles'] and validation['val_samples'] == identity['patches'],
            'Expected the registered target domain, view and Val split')
    score = validation[METRIC]
    require(type(validation['val_tile_valid_pixels']) is int and validation['val_tile_valid_pixels'] > 0
            and valid_score(score),
            'Target Val requires valid pixels and a finite global tile mIoU in [0, 1]')
    step, prior = progress['iter'], progress['best']
    require(type(step) is int and step > 0 and (prior is None or
            (prior['iter'] < step and prior == best_record(prior['iter'], prior['score'], prior['run_id'],
                                                          identity['sha256']))), 'Incompatible previous best')
    progress['last_val_iter'] = step
    if prior is None or score > prior['score']:
        progress['best'] = best_record(step, score, run_id, identity['sha256'])
        return True
    return False


def position(size, batch, delivered):
    require(type(size) is int and size > 0 and type(batch) is int and batch > 0, 'Invalid stream size')
    epoch, offset = divmod(delivered, (size + batch - 1) // batch)
    return dict(epoch=epoch, batch=offset), epoch * size + offset * batch


def validate_progress(cfg, progress, stream_state, source_size, *, resume, target_size=None):
    p = progress
    require(set(p) == set(initial_progress(cfg['mode'])), 'Incomplete progress state')
    for k in ('iter', 'attempted_batches', 'source_samples', 'all_ignore_batches', 'fp16_overflow_batches',
              'consecutive_skips', 'last_val_iter'):
        require(type(p[k]) is int and p[k] >= 0, f'Invalid progress.{k}')
    n, total = p['iter'], cfg['runner']['max_iters']
    require(0 < n <= total and not p['consecutive_skips'], 'Expected a complete successful step')
    if resume:
        stop = cfg['stop_after_iters']
        require(n < total and (stop is None or n < stop < total), 'Completed budget or invalid restart stop step')
    require(not p['fp16_overflow_batches'] or cfg['precision'] == 'fp16', 'Unexpected overflow counter')
    check_counts(p, stream_state['delivered'])
    roles = {'source': (source_size, cfg['data']['train_batch_size'])}
    if cfg['mode'] == 'ema':
        roles['target'] = (target_size, cfg['ema']['target_batch_size'])
        require(type(p['ema_updates']) is int and p['ema_updates'] == n
                and type(p['target_updates']) is int and 0 <= p['target_updates'] <= n
                and p['alpha'] == ema.alpha(n, cfg['ema']['alpha_max']), 'EMA progress mismatch')
    require(type(stream_state['delivered']) is int and stream_state['positions'].keys() == roles.keys(),
            'Unexpected stream roles or delivery count')
    for role, (size, batch) in roles.items():
        expected, count = position(size, batch, p['attempted_batches'])
        actual = stream_state['positions'][role]
        samples = p[role + '_samples']
        require(type(samples) is int and count == samples and actual == expected
                and all(type(v) is int for v in actual.values()), f'Unexpected {role} position or tail-batch count')
    interval = cfg['evaluation']['interval']
    last = n if n == total else n - n % interval
    best = p['best']
    require(p['last_val_iter'] == last and (best is None) == (last == 0), 'Invalid validation or best position')
    if best is not None:
        k = best['iter']
        require(type(k) is int and 0 < k <= last and (k == total or k % interval == 0)
                and isinstance(best['run_id'], str) and best['run_id']
                and best == best_record(k, best['score'], best['run_id'], best['selection_sha256']), 'Bad best reference')
    minimum, start = cfg['lr_scheduler']['eta_min'], cfg['optimizer']['lr']
    for key, step in [('lr', n - 1), ('next_lr', n)]:
        expected = minimum + (start - minimum) * (1 + math.cos(math.pi*step/total)) / 2
        require(math.isclose(p[key], expected, rel_tol=1e-8, abs_tol=1e-14), f'Invalid cosine {key} at {step}')


def validate_header(payload, kind, mode='source_only'):
    require(mode in FORMATS and isinstance(payload, dict) and payload.get('format') == FORMATS[mode]
            and type(payload.get('version')) is int and payload['version'] == VERSION and payload.get('kind') == kind
            and kind in ('best', 'latest'), f'Expected {mode} v{VERSION} {kind}')
    required = {'run_id', 'model_state_dict', 'source_identity', 'selection_identity', 'initialization', 'best'}
    if kind == 'latest':
        required.update(('best_sha256', 'resume_identity', 'effective_config', 'parent', 'progress', 'optimizer', 'scheduler',
                         'scaler', 'stream', 'window', 'rng'))
    if mode == 'ema':
        required.update(EMA_FIELDS)
        if kind == 'latest':
            required.update(('teacher_state_dict', 'target_totals', 'diagnostics'))
    require(required <= payload.keys() and isinstance(payload['run_id'], str) and payload['run_id']
            and isinstance(payload['model_state_dict'], dict) and payload['model_state_dict'],
            f'Incomplete {kind} checkpoint')
    require(payload['initialization']['sha256'] == payload['source_identity']['initialization_sha256']
            and payload['initialization']['path'], 'Missing or inconsistent initialization provenance')
    selection = payload['selection_identity']
    source = payload['source_identity']
    require(selection['selection'] == source['selection'] == SELECTION and selection['split'] == 'val'
            and selection['role'] == 'target' and selection['classes'] == source['protocol']['classes']
            and selection['direction'] == '2'.join(ALIASES[s['domain']] + s['view'].upper()
                                                    for s in (source['protocol'], selection))
            and (payload['best'] is None or payload['best']['selection_sha256'] == selection['sha256']),
            'Invalid Target Val checkpoint identity')
    if mode == 'ema':
        a, src = payload['adaptation_identity'], payload['source_identity']
        protocol = src['protocol']
        target = a['target']
        direction = '2'.join(ALIASES[spec['domain']] + spec['view'].upper() for spec in (a['source'], target))
        require(payload['mode'] == a['method'] == 'ema' and payload['run_purpose'] in ('train', 'smoke', 'probe')
                and payload['inference_role'] == a['inference_role'] == 'student'
                and a['group'] == src['group'] and a['classes'] == protocol['classes'] == CLASSES[a['group']]
                and protocol['num_classes'] == 5 and a['source'] == {k: protocol[k] for k in ('domain', 'view')}
                and a['direction'] == direction == selection['direction'] and a['task_id'] == selection['task_id']
                and target['batch_size'] == a['recipe']['target_batch_size']
                and {'geometry', 'photo', 'normalization'} <= target.keys()
                and len(target['records_sha256']) == 64, 'Invalid EMA provenance')
        if kind == 'latest':
            teacher = payload['teacher_state_dict']
            require(isinstance(teacher, dict) and teacher and teacher is not payload['model_state_dict'],
                    'Missing independent teacher')
            check_parameters(payload['model_state_dict'], teacher)
            require(all(value is not teacher[k] for k, value in payload['model_state_dict'].items()),
                    'Shared student/teacher checkpoint tensors')
        else:
            require(payload.keys() == required | {'format', 'version', 'kind'}, 'Unexpected EMA best contents')
    if kind == 'best':
        ref = payload['best']
        require(isinstance(ref, dict) and type(ref['iter']) is int and ref['iter'] > 0
                and ref == best_record(ref['iter'], ref['score'], payload['run_id'], selection['sha256']), 'Invalid best provenance')


def load_file(path, kind, mode='source_only'):
    import torch

    payload = torch.load(path, map_location='cpu', weights_only=True)
    validate_header(payload, kind, mode)
    return payload


def check_parameters(expected, actual):
    require(expected.keys() == actual.keys() and all(
        actual[k].shape == v.shape and actual[k].dtype == v.dtype for k, v in expected.items()
    ), 'Invalid model parameters or buffers')


def validate_latest(payload, cfg, identity, *, resume=True):
    validate_header(payload, 'latest', cfg['mode'])
    source = identity['source']
    p, stream = payload['progress'], payload['stream']
    require(payload['resume_identity'] == identity and payload['source_identity'] == source
            and payload['selection_identity'] == identity['selection_identity']
            and (not resume or (valid_digest(payload['best_sha256']) if p['best'] else payload['best_sha256'] is None))
            and stream['identity'] == identity['stream'] and payload['best'] == p['best'],
            'Direction, data or source training identity mismatch')
    parent = payload['parent']
    if parent is not None:
        require(isinstance(parent, dict) and parent['run_id'] != payload['run_id']
                and 0 < parent['iter'] < p['iter'] and parent['iter'] <= parent['attempted_batches'] < p['attempted_batches'],
                'Invalid parent run or restart position')
    original = payload['effective_config']
    for field in ('mode', 'task_id', 'name_dataset', 'runner', 'optimizer', 'lr_scheduler', 'seed',
                  'data', 'precision', 'loss', 'evaluation', 'model', 'selection', 'checkpoint', 'logging'):
        require(original[field] == cfg[field], f'Changed training field: {field}')
    adaptation = identity.get('adaptation', {})
    if cfg['mode'] == 'ema':
        require(payload['adaptation_identity'] == adaptation and adaptation['recipe'] == original['ema'] == cfg['ema']
                and adaptation['target'] == stream['identity']['target']
                and adaptation['task_id'] == cfg['task_id'] and adaptation['direction'] == cfg['name_dataset']
                and all(adaptation['target'][k] == cfg['target'][k] for k in ('domain', 'view'))
                and identity['run_purpose'] == payload['run_purpose'] == cfg['run_purpose'] == original['run_purpose']
                and identity['log_interval'] == original['logging']['interval'] == cfg['logging']['interval'],
                'EMA direction, purpose or recipe mismatch')
    validate_progress(cfg, p, stream, source['train_samples'], resume=resume, target_size=adaptation.get('target_size'))
    if p['best'] and (parent is None or p['best']['iter'] > parent['iter']):
        require(p['best']['run_id'] == payload['run_id'], 'Invalid best owner')
    sched = payload['scheduler']
    opt, schedule = cfg['optimizer'], cfg['lr_scheduler']
    groups = payload['optimizer']['param_groups']
    require(len(groups) == 1 and groups[0]['lr'] == p['next_lr'] and groups[0]['initial_lr'] == opt['lr']
            and list(groups[0]['betas']) == opt['betas'] and groups[0]['weight_decay'] == opt['weight_decay']
            and payload['optimizer']['state'], 'Invalid optimizer state')
    require(sched['last_epoch'] == p['iter'] and sched['_step_count'] == p['iter'] + 1
            and sched['_last_lr'] == [p['next_lr']] and sched['base_lrs'] == [opt['lr']]
            and sched['T_max'] == schedule['T_max'] and sched['eta_min'] == schedule['eta_min'],
            'Invalid scheduler progress')
    scaler = payload['scaler']
    require((isinstance(scaler, dict) and scaler) if cfg['precision'] == 'fp16' else scaler is None,
            'Incompatible scaler state')
    rng = payload['rng']
    require({'python', 'numpy', 'torch', 'cuda', 'loaders'} <= rng.keys() and rng['cuda'] is not None
            and set(rng['loaders']) == {'target_val'}, 'Incomplete RNG state')
    window = payload['window']
    pending = 0 if p['iter'] == cfg['runner']['max_iters'] else p['iter'] % cfg['logging']['interval']
    require(type(window['updates']) is int and window['updates'] == pending
            and type(window['valid_pixels']) is int and window['valid_pixels'] >= 0
            and bool(pending) == bool(window['valid_pixels']) and len(window['sums']) == 3
            and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in window['sums'])
            and (pending or not any(window['sums']))
            and len(window['matrix']) == 5 and all(len(row) == 5 for row in window['matrix'])
            and all(type(v) is int and v >= 0 for row in window['matrix'] for v in row)
            and sum(map(sum, window['matrix'])) == window['valid_pixels']
            and math.isfinite(window['seconds']) and window['seconds'] >= 0, 'Invalid unfinished logging window')
    if cfg['mode'] == 'ema':
        weight = cfg['ema']['lambda_target']
        total, part = payload['target_totals'], window.get('target')
        ema.validate_stats(total, p['iter'], weight)
        ema.validate_stats(part, pending, weight)
        diag = payload['diagnostics']
        require(total['target_updates'] == p['target_updates']
                and all(part[k] <= total[k] for k in part if k != 'class_counts')
                and all(a <= b for a, b in zip(part['class_counts'], total['class_counts']))
                and set(diag) == {'no_gradient', 'concentrated'}
                and all(type(v) is int and 0 <= v <= p['iter'] for v in diag.values()),
                'Inconsistent EMA totals or logging window')


def referenced_best(latest, parent, load=load_file):
    ref = latest['best']
    if ref is None:
        return None
    require(type(ref['iter']) is int and ref['iter'] > 0
            and ref == best_record(ref['iter'], ref['score'], ref['run_id'], latest['selection_identity']['sha256']), 'Unsafe best path')
    path = parent / ref['path']
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f'Missing or linked best: {path}')
    require(file_digest(path) == latest['best_sha256'], f'Best digest mismatch: {path}')
    mode = latest['effective_config']['mode']
    payload = load(path, 'best', mode) if mode == 'ema' else load(path, 'best')
    validate_header(payload, 'best', mode)
    if mode == 'ema':
        require(all(payload[k] == latest[k] for k in EMA_FIELDS), 'Incompatible EMA best identity')
    require(payload['run_id'] == ref['run_id'] and payload['best'] == ref
            and payload['source_identity'] == latest['source_identity']
            and payload['selection_identity'] == latest['selection_identity']
            and payload['initialization'] == latest['initialization'], f'Incompatible best: {path}')
    return payload


def inherit_best(path, source, expected):
    # Preserve the exact serialized student bytes referenced by the parent event.
    from shutil import copyfileobj
    from utils.checkpoint import _file_identity
    from utils.logging_utils import atomic_file

    require(not path.exists() and not path.is_symlink(), f'Refusing to replace best: {path}')
    with source.open('rb') as stream, atomic_file(path, 'wb') as output:
        copyfileobj(stream, output)
    require(file_digest(path) == expected, 'Parent best changed while copying')
    return path, _file_identity(path)


def write_best(path, payload):
    from utils.checkpoint import _file_identity, save_checkpoint

    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to replace best: {path}')
    save_checkpoint(path, payload)
    return path, _file_identity(path)


def publish(work, payload, improved, previous):
    """Keep the previous best available until latest has been atomically replaced."""
    from utils.checkpoint import remove_previous_best, save_checkpoint

    current = previous
    if improved:
        best = {k: payload[k] for k in ('format', 'version', 'run_id', 'source_identity',
                                        'model_state_dict', 'best', 'initialization', 'selection_identity')}
        mode = payload['effective_config']['mode']
        if mode == 'ema':
            best.update({k: payload[k] for k in EMA_FIELDS})
        best['kind'] = 'best'
        validate_header(best, 'best', mode)
        current = write_best(work / best['best']['path'], best)
        payload['best_sha256'] = file_digest(current[0])
    require(valid_digest(payload['best_sha256']) if payload['best'] else payload['best_sha256'] is None,
            'Missing committed best digest')
    save_checkpoint(work / 'latest.pth', payload)
    if improved and previous is not None:
        remove_previous_best(previous)
    return current
