"""Versioned, source-only student checkpoints. State checks also run without PyTorch."""

from hashlib import sha256
import math
from pathlib import Path

from uda.config import require


FORMAT = 'sam2_unet.source_only'
VERSION = 1
METRIC = 'val_tile_mIoU'


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def identities(cfg, stream, init_sha256):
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
                  train_samples=len(stream.source_train), val_samples=len(stream.source_val))
    resume = dict(source=source, mode=cfg['mode'], task_id=cfg['task_id'], direction=cfg['name_dataset'],
                  stream=stream.state_dict()['identity'], log_interval=cfg['logging']['interval'])
    return source, resume


def initial_progress():
    return dict(iter=0, attempted_batches=0, source_samples=0, all_ignore_batches=0, fp16_overflow_batches=0,
                consecutive_skips=0, last_val_iter=0, best=None, lr=None, next_lr=None)


def check_counts(progress, delivered):
    p = progress
    require(delivered == p['attempted_batches'] == p['iter'] + p['all_ignore_batches'] + p['fp16_overflow_batches'],
            'Delivered batches disagree with updates and skips')


def valid_score(score):
    return type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1


def best_record(step, score, run_id):
    require(valid_score(score), 'Invalid source Val tile mIoU')
    return dict(iter=step, score=score, run_id=run_id, metric=METRIC, path=f'best_mIoU_iter_{step}.pth')


def select_best(progress, validation, run_id):
    score = validation[METRIC]
    require(validation['val_tile_valid_pixels'] > 0 and valid_score(score),
            'Source Val requires valid pixels and a finite global tile mIoU in [0, 1]')
    step, prior = progress['iter'], progress['best']
    progress['last_val_iter'] = step
    if prior is None or score > prior['score']:
        progress['best'] = best_record(step, score, run_id)
        return True
    return False


def validate_progress(cfg, progress, stream_state, source_size, *, resume):
    p = progress
    require(set(p) == set(initial_progress()), 'Incomplete progress state')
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
    batch = cfg['data']['train_batch_size']
    epoch, offset = divmod(p['attempted_batches'], (source_size + batch - 1) // batch)
    require(p['source_samples'] == epoch*source_size + offset*batch
            and stream_state['positions'] == {'source': dict(epoch=epoch, batch=offset)},
            'Unexpected source position or tail-batch count')
    interval = cfg['evaluation']['interval']
    last = n if n == total else n - n % interval
    best = p['best']
    require(p['last_val_iter'] == last and (best is None) == (last == 0), 'Invalid validation or best position')
    if best is not None:
        k = best['iter']
        require(type(k) is int and 0 < k <= last and (k == total or k % interval == 0)
                and isinstance(best['run_id'], str) and best['run_id']
                and best == best_record(k, best['score'], best['run_id']), 'Bad best reference')
    minimum, start = cfg['lr_scheduler']['eta_min'], cfg['optimizer']['lr']
    for key, step in [('lr', n - 1), ('next_lr', n)]:
        expected = minimum + (start - minimum) * (1 + math.cos(math.pi*step/total)) / 2
        require(math.isclose(p[key], expected, rel_tol=1e-8, abs_tol=1e-14), f'Invalid cosine {key} at {step}')


def validate_header(payload, kind):
    require(isinstance(payload, dict) and payload.get('format') == FORMAT
            and payload.get('version') == VERSION and payload.get('kind') == kind
            and kind in ('best', 'latest'), f'Expected {FORMAT} v{VERSION} {kind}')
    required = {'run_id', 'model_state_dict', 'source_identity', 'initialization', 'best'}
    if kind == 'latest':
        required.update(('resume_identity', 'effective_config', 'parent', 'progress', 'optimizer', 'scheduler',
                         'scaler', 'stream', 'window', 'rng'))
    require(required <= payload.keys() and isinstance(payload['run_id'], str) and payload['run_id']
            and isinstance(payload['model_state_dict'], dict) and payload['model_state_dict'],
            f'Incomplete {kind} checkpoint')
    require(payload['initialization']['sha256'] == payload['source_identity']['initialization_sha256']
            and payload['initialization']['path'], 'Missing or inconsistent initialization provenance')


def load_file(path, kind):
    import torch

    payload = torch.load(path, map_location='cpu', weights_only=True)
    validate_header(payload, kind)
    return payload


def check_parameters(expected, actual):
    require(expected.keys() == actual.keys() and all(
        actual[k].shape == v.shape and actual[k].dtype == v.dtype for k, v in expected.items()
    ), 'Invalid student parameters or buffers')


def validate_latest(payload, cfg, identity, *, resume=True):
    validate_header(payload, 'latest')
    source = identity['source']
    p, stream = payload['progress'], payload['stream']
    require(payload['resume_identity'] == identity and payload['source_identity'] == source
            and stream['identity'] == identity['stream'] and payload['best'] == p['best'],
            'Direction, data or source training identity mismatch')
    parent = payload['parent']
    if parent is not None:
        require(isinstance(parent, dict) and parent['run_id'] != payload['run_id']
                and 0 < parent['iter'] < p['iter'] and parent['iter'] <= parent['attempted_batches'] < p['attempted_batches'],
                'Invalid parent run or restart position')
    original = payload['effective_config']
    for field in ('mode', 'task_id', 'name_dataset', 'runner', 'optimizer', 'lr_scheduler', 'seed',
                  'data', 'precision', 'loss', 'evaluation', 'model'):
        require(original[field] == cfg[field], f'Changed training field: {field}')
    validate_progress(cfg, p, stream, source['train_samples'], resume=resume)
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
            and set(rng['loaders']) == {'source_val'}, 'Incomplete RNG state')
    window = payload['window']
    pending = 0 if p['iter'] == cfg['runner']['max_iters'] else p['iter'] % cfg['logging']['interval']
    require(window['updates'] == pending and type(window['valid_pixels']) is int and window['valid_pixels'] >= 0
            and bool(pending) == bool(window['valid_pixels']) and len(window['sums']) == 3
            and all(math.isfinite(v) and v >= 0 for v in window['sums'])
            and len(window['matrix']) == 5 and all(len(row) == 5 for row in window['matrix'])
            and all(type(v) is int and v >= 0 for row in window['matrix'] for v in row)
            and sum(map(sum, window['matrix'])) == window['valid_pixels']
            and math.isfinite(window['seconds']) and window['seconds'] >= 0, 'Invalid unfinished logging window')


def referenced_best(latest, parent, load=load_file):
    ref = latest['best']
    if ref is None:
        return None
    require(type(ref['iter']) is int and ref['iter'] > 0
            and ref == best_record(ref['iter'], ref['score'], ref['run_id']), 'Unsafe best path')
    path = parent / ref['path']
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f'Missing or linked best: {path}')
    payload = load(path, 'best')
    validate_header(payload, 'best')
    require(payload['run_id'] == ref['run_id'] and payload['best'] == ref
            and payload['source_identity'] == latest['source_identity']
            and payload['initialization'] == latest['initialization'], f'Incompatible best: {path}')
    return payload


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
                                        'model_state_dict', 'best', 'initialization')}
        current = write_best(work / best['best']['path'], dict(best, kind='best'))
    save_checkpoint(work / 'latest.pth', payload)
    if improved and previous is not None:
        remove_previous_best(previous)
    return current
