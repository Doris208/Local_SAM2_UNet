"""Versioned Source Only and UDA checkpoints. State checks also run without PyTorch."""

from hashlib import sha256
import math
from pathlib import Path

from uda import mecm
from uda.config import ALIASES, CLASSES, DINO, SELECTION, require
from uda.models import identify, model_config
from uda.teacher import decay
from uda.schedule import check_rates, lr_at, schedule_for
from uda.train_config import INCOMPATIBLE, check_common, check_recipe


FORMAT = 'sam2_unet.source_only'
FORMATS = {'source_only': FORMAT, 'uda': 'sam2_unet.uda'}
UDA_FIELDS = ('mode', 'adaptation_identity', 'inference_role', 'run_purpose')
VERSIONS = {'source_only': 2, 'uda': 5}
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
    if 'recipe_sha256' in cfg:
        check_common(cfg)
        resume.update(recipe_sha256=cfg['recipe_sha256'], ablation=cfg['ablation'])
    if cfg['mode'] == 'uda':
        adaptation = dict(recipe_sha256=cfg['recipe_sha256'], ablation=cfg['ablation'],
                          method='uda', task_id=cfg['task_id'], direction=cfg['name_dataset'], group=cfg['group'],
                          source={k: cfg['source'][k] for k in ('domain', 'view')},
                          target=resume['stream']['target'], target_size=stream.target_size, recipe=cfg['uda'],
                          srcs_sha256=resume['stream']['srcs_sha256'], inference_role='student', classes=cfg['classes'])
        if 'modules' in cfg:
            adaptation.update(name=cfg['name'], experiment_id=cfg['experiment_id'],
                              structure_source=cfg['structure_source'], variant_version=cfg['model']['variant_version'])
        resume.update(adaptation=adaptation, run_purpose=cfg['run_purpose'])
    return source, resume


def initial_progress(mode='source_only'):
    p = dict(iter=0, attempted_batches=0, source_samples=0, all_ignore_batches=0, fp16_overflow_batches=0,
             consecutive_skips=0, last_val_iter=0, best=None, lr=None, next_lr=None)
    if mode == 'uda':
        p.update(target_samples=0, teacher_updates=0, mix_updates=0, mixed_target_pixels=0,
                 no_mix_batches=0, teacher_decay=None)
    return p


def check_counts(progress, delivered):
    p = progress
    require(delivered == p['attempted_batches'] == p['iter'] + p['all_ignore_batches']
            + p.get('no_mix_batches', 0) + p['fp16_overflow_batches'],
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
    if cfg['mode'] == 'uda':
        roles['target'] = (target_size, cfg['uda']['target_batch_size'])
        require(all(type(p[k]) is int and p[k] >= 0 for k in
                    ('teacher_updates', 'mix_updates', 'mixed_target_pixels', 'no_mix_batches'))
                and p['teacher_updates'] == p['mix_updates'] == n <= p['mixed_target_pixels']
                and p['teacher_decay'] == decay(n, cfg['uda']['teacher_decay_cap']), 'UDA progress mismatch')
    require(type(stream_state['delivered']) is int and stream_state['positions'].keys() == roles.keys(),
            'Unexpected stream roles or delivery count')
    for role, (size, batch) in roles.items():
        expected, count = position(source_size, batch, p['attempted_batches'])
        if role == 'target':
            require(batch == cfg['data']['train_batch_size'] and size > 0, 'Incompatible target stream')
            cycle, offset = divmod(count, size)
            expected = dict(epoch=cycle, offset=offset, cursor=count)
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
    check_rates(p, cfg)


def validate_header(payload, kind, mode='source_only'):
    require(mode in FORMATS and isinstance(payload, dict) and payload.get('format') == FORMATS[mode]
            and type(payload.get('version')) is int and payload['version'] == VERSIONS[mode]
            and payload.get('kind') == kind and kind in ('best', 'latest'),
            INCOMPATIBLE if mode == 'uda' else f'Expected current {mode} {kind}')
    if mode == 'uda':
        recipe = payload.get('adaptation_identity', {}).get('recipe')
        require(isinstance(recipe, dict), INCOMPATIBLE)
        variant = payload['adaptation_identity']['ablation']
        check_recipe(recipe, payload.get('source_identity', {}).get('data', {}).get('train_batch_size'), variant)
        if kind == 'latest':
            require(payload.get('effective_config', {}).get('uda') == recipe
                    and payload.get('resume_identity', {}).get('adaptation') == payload['adaptation_identity']
                    and payload.get('mix_totals', {}).keys() == mecm.empty_stats(variant).keys()
                    and payload.get('window', {}).get('mix', {}).keys() == mecm.empty_stats(variant).keys(), INCOMPATIBLE)
    required = {'run_id', 'model_state_dict', 'source_identity', 'selection_identity', 'initialization', 'best'}
    if kind == 'latest':
        required.update(('best_sha256', 'resume_identity', 'effective_config', 'parent', 'progress', 'optimizer', 'scheduler',
                         'scaler', 'stream', 'window', 'rng'))
    if mode == 'uda':
        required.update(UDA_FIELDS)
        if kind == 'latest':
            required.update(('teacher_state_dict', 'mix_totals'))
    require(required <= payload.keys() and isinstance(payload['run_id'], str) and payload['run_id']
            and isinstance(payload['model_state_dict'], dict) and payload['model_state_dict'],
            f'Incomplete {kind} checkpoint')
    require(payload['initialization']['sha256'] == payload['source_identity']['initialization_sha256']
            and payload['initialization']['path'], 'Missing or inconsistent initialization provenance')
    selection = payload['selection_identity']
    source = payload['source_identity']
    if source['model'].get('backbone') == DINO:
        identify(source['model'], source['protocol'], DINO)
        require(payload['initialization']['path'] == model_config(DINO)['pretrained_checkpoint']
                and valid_digest(payload['initialization']['sha256']), 'Invalid DINOv2 initialization provenance')
    require(selection['selection'] == source['selection'] == SELECTION and selection['split'] == 'val'
            and selection['role'] == 'target' and selection['classes'] == source['protocol']['classes']
            and selection['direction'] == '2'.join(ALIASES[s['domain']] + s['view'].upper()
                                                    for s in (source['protocol'], selection))
            and (payload['best'] is None or payload['best']['selection_sha256'] == selection['sha256']),
            'Invalid Target Val checkpoint identity')
    if mode == 'uda':
        a, src = payload['adaptation_identity'], payload['source_identity']
        if variant != 'baseline':
            from uda.variants import identify as identify_variant
            from uda.config import HIERA, load_config, plan
            identify_variant(src['model'], src['protocol'], HIERA)
            task = load_config('configs/sam2_unet/'+a['name']+'.py')
            info = plan(task, 'uda', src['seed'], max_iters=src['runner']['max_iters'])
            require(info.get('ablation') == variant and a['task_id'] == info['task_id']
                    and all(a[k] == info[k] for k in ('name', 'experiment_id', 'structure_source'))
                    and a['variant_version'] == src['model']['variant_version']
                    and src['seed'] == src['model']['module_seed'], 'Wrong ablation checkpoint metadata')
            require(payload['initialization']['path'] == model_config(HIERA)['pretrained_checkpoint']
                    and valid_digest(payload['initialization']['sha256']), INCOMPATIBLE)
        require(valid_digest(a.get('recipe_sha256')) and variant == src['model'].get('ablation', 'baseline')
                and src['lr_scheduler'] == schedule_for(src['runner']['max_iters'], True)
                and src['optimizer']['lr'] == .0006, INCOMPATIBLE)
        protocol = src['protocol']
        target = a['target']
        direction = '2'.join(ALIASES[spec['domain']] + spec['view'].upper() for spec in (a['source'], target))
        require(payload['mode'] == a['method'] == 'uda' and payload['run_purpose'] in ('train', 'smoke')
                and valid_digest(a['srcs_sha256'])
                and payload['inference_role'] == a['inference_role'] == 'student'
                and a['group'] == src['group'] and a['classes'] == protocol['classes'] == CLASSES[a['group']]
                and protocol['num_classes'] == 5 and a['source'] == {k: protocol[k] for k in ('domain', 'view')}
                and a['direction'] == direction == selection['direction'] and a['task_id'] == selection['task_id']
                and target['batch_size'] == a['recipe']['target_batch_size']
                and {'geometry', 'photo', 'normalization'} <= target.keys()
                and valid_digest(target['records_sha256']), 'Invalid UDA provenance')
        if kind == 'latest':
            teacher = payload['teacher_state_dict']
            require(isinstance(teacher, dict) and teacher and teacher is not payload['model_state_dict'],
                    'Missing independent teacher')
            check_parameters(payload['model_state_dict'], teacher)
            require(all(value is not teacher[k] for k, value in payload['model_state_dict'].items()),
                    'Shared student/teacher checkpoint tensors')
        else:
            require(payload.keys() == required | {'format', 'version', 'kind'}, 'Unexpected UDA best contents')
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
    original = payload['effective_config']
    require(original['runner']['max_iters'] == cfg['runner']['max_iters']
            and original['lr_scheduler']['T_max'] == cfg['lr_scheduler']['T_max'],
            'Training budget changed. Start a fresh run from the selected backbone pretraining.')
    if 'experiment_id' in original:
        require(original['experiment_id'] == cfg['experiment_id'], 'Changed experiment ID')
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
    for field in ('mode', 'task_id', 'name_dataset', 'runner', 'optimizer', 'lr_scheduler', 'seed',
                  'data', 'precision', 'loss', 'evaluation', 'model', 'selection', 'checkpoint', 'logging'):
        require(original[field] == cfg[field], f'Changed training field: {field}')
    if 'recipe_sha256' in cfg:
        check_common(original)
        require(original['recipe_sha256'] == cfg['recipe_sha256'] == identity['recipe_sha256']
                and original['ablation'] == cfg['ablation'] == identity['ablation'], INCOMPATIBLE)
    adaptation = identity.get('adaptation', {})
    if cfg['mode'] == 'uda':
        require(adaptation['recipe_sha256'] == cfg['recipe_sha256'] and adaptation['ablation'] == cfg['ablation']
                and payload['adaptation_identity'] == adaptation and adaptation['recipe'] == original['uda'] == cfg['uda']
                and adaptation['srcs_sha256'] == stream['identity']['srcs_sha256']
                and adaptation['target'] == stream['identity']['target']
                and adaptation['task_id'] == cfg['task_id'] and adaptation['direction'] == cfg['name_dataset']
                and all(adaptation['target'][k] == cfg['target'][k] for k in ('domain', 'view'))
                and identity['run_purpose'] == payload['run_purpose'] == cfg['run_purpose'] == original['run_purpose']
                and identity['log_interval'] == original['logging']['interval'] == cfg['logging']['interval'],
                'UDA direction, purpose or recipe mismatch')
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
    if schedule['type'] != 'CosineAnnealingLR':
        require(p['lr'] == lr_at(p['iter']-1, opt['lr'], schedule)
                and p['next_lr'] == lr_at(p['iter'], opt['lr'], schedule)
                and sched == dict(schedule, base_lrs=[opt['lr']], last_epoch=p['iter'],
                                  _step_count=p['iter']+1, _last_lr=[p['next_lr']]), 'Warmup state mismatch')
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
    if cfg['mode'] == 'uda':
        total, part = payload['mix_totals'], window['mix']
        mecm.validate_stats(total, p['iter'], cfg['ablation'])
        mecm.validate_stats(part, pending, cfg['ablation'])
        mecm.check_observations(window['target_batches'], part)
        require(total['mix_tgt_pixels'] == p['mixed_target_pixels']
                and (pending != p['iter'] or part == total)
                and all(all(a <= b for a, b in zip(v, total[k])) if isinstance(v, list)
                        else v <= total[k] for k, v in part.items()), 'Inconsistent UDA logging window')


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
    payload = load(path, 'best', mode) if mode == 'uda' else load(path, 'best')
    validate_header(payload, 'best', mode)
    if mode == 'uda':
        require(all(payload[k] == latest[k] for k in UDA_FIELDS), 'Incompatible UDA best identity')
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
        if mode == 'uda':
            best.update({k: payload[k] for k in UDA_FIELDS})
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
