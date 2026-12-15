"""Audit committed event intervals and aggregate successful windows, without torch."""

from datetime import datetime
import math
from pathlib import Path

from uda import checkpoint as ck, ema
from uda.config import load_config, require
from uda.protocol import SOURCE_FIELDS, best_path, check_best, check_source, decode, metrics, read


def log_rows(path):
    rows = []
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = decode(line)
                require(line.endswith('\n') and isinstance(row, dict), 'Uncommitted or invalid event')
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f'{path}:{i}: {exc}') from exc
    return rows


def committed(rows, parent):
    for i, e in enumerate(rows):
        if e['event'] == 'checkpoint' and e['iter'] == parent['iter']:
            require(e['run_id'] == parent['run_id'] and e['attempted_batches'] == parent['attempted_batches']
                    and e['latest'] == dict(path='latest.pth', iter=e['iter']), 'Parent checkpoint differs')
            return rows[:i+1]
    raise ValueError('Missing committed parent checkpoint')


def history(root, seen=()):
    root = Path(root).resolve()
    state = read(root/'run_state.json')
    cfg = read(root/'configs/effective_config.json')
    identity = read(root/'configs/resume_identity.json')
    owner = state['run_id']
    require(owner and owner not in seen and state['task_id'] == cfg['task_id']
            and state.get('mode', cfg['mode']) == cfg['mode']
            and Path(cfg['work_dir']).resolve() == root, f'{root}: cyclic or incorrect training directory')
    rows = log_rows(root/'logs/events.jsonl')
    require(rows and all(e['run_id'] == owner and e.get('mode', cfg['mode']) == cfg['mode']
                         and e.get('task_id', cfg['task_id']) == cfg['task_id'] for e in rows),
            f'{root}: incorrect event ownership')
    files = ['run_state.json', 'logs/events.jsonl', 'logs/train.log', 'configs/effective_config.json',
             'configs/source_identity.json', 'configs/initialization.json', 'configs/resume_identity.json']
    if cfg['mode'] == 'ema':
        files.append('configs/adaptation_identity.json')
    if (root/'configs/environment.json').exists():
        files.append('configs/environment.json')
    chain = [dict(run_id=owner, root=str(root), parent=state['parent'],
                  evidence={f: ck.file_digest(root/f) for f in files})]
    parent = state['parent']
    resumes = [e for e in rows if e['event'] == 'resume']
    if parent is None:
        require(not resumes and sum(e['event'] == 'start' for e in rows) == 1 and not cfg['resume_from'],
                f'{root}: missing start or undeclared resume')
    else:
        path = Path(parent['path'])
        require(path.name == 'latest.pth' and cfg['resume_from'] == state['resume_from'] == str(path)
                and len(resumes) == 1 and resumes[0]['parent'] == parent, 'Broken parent path or resume event')
        earlier, previous, _, prior_identity, ancestors = history(path.parent, (*seen, owner))
        require(prior_identity == identity and previous['run_id'] == parent['run_id'], 'Wrong parent run or identity')
        earlier = committed(earlier, parent)
        resume, checkpoint = resumes[0], earlier[-1]
        require(resume['inherited_best'] == checkpoint['best'] and
                all(resume[k] == checkpoint[k] for k in ck.initial_progress(cfg['mode'])), 'Bad inherited progress')
        rows = earlier + rows
        chain = ancestors + chain
    return rows, state, cfg, identity, chain


def selection(rows, ref):
    chosen = None
    progress = dict(best=None)
    last = 0
    for row in rows:
        if row['event'] != 'source_val':
            continue
        require(row['iter'] > last, 'Duplicate or unordered validation')
        progress['iter'] = last = row['iter']
        improved = ck.select_best(progress, row, row['run_id'])
        require(row['improved'] == improved and row['best'] == progress['best'], 'Wrong strict source best')
        if improved:
            chosen = row
    require(chosen and progress['best'] == ref, 'No matching strict source Val maximum')
    return chosen


def aggregate(windows, weight):
    total = ema.empty_stats()
    for w in windows:
        raw = {k: w[k] for k in total}
        ema.validate_stats(raw, raw['updates'], weight)
        ema.accumulate(total, raw)
    report = ema.summarize(total, weight)
    n = total['updates']
    report.update(zero_rate=total['zero_accept_batches']/n if n else None,
                  contribution_rate=total['target_updates']/n if n else None)
    return report


def check_events(rows, state, cfg, src, adaptation):
    p = state['progress']
    limit = cfg['runner']['max_iters']
    require(state['status'] == rows[-1]['event'] == 'completed' and p['iter'] == limit
            and rows[-2]['event'] == 'checkpoint' and state['latest'] == rows[-2]['latest']
            == dict(path='latest.pth', iter=limit) and p['best'] == state['best']
            and all(rows[-1][k] == rows[-2][k] == v for k, v in p.items()), 'Incomplete final training state')
    ck.check_counts(p, p['attempted_batches'])
    def schedule(step):
        return list(range(step, limit, step)) + [limit]
    for kind, step in [('source_val', cfg['evaluation']['interval']), ('source_train', cfg['logging']['interval'])]:
        require([r['iter'] for r in rows if r['event'] == kind] == schedule(step), f'Missing or repeated {kind}')
    if adaptation:
        require([r['iter'] for r in rows if r['event'] == 'target_unlabeled'] == schedule(cfg['logging']['interval']),
                'Incomplete EMA windows')
    positions = dict(source=(src['train_samples'], cfg['data']['train_batch_size']))
    if adaptation:
        positions['target'] = (adaptation['target_size'], cfg['ema']['target_batch_size'])
    skips = dict(all_ignore=0, fp16_overflow=0)
    prev = delivered = contributions = window_updates = 0
    for r in rows:
        event, step = r['event'], r['iter']
        ck.check_counts(r, r['attempted_batches'])
        require(delivered <= r['attempted_batches'] and 0 <= step <= limit, 'Event position moved backwards')
        delivered = r['attempted_batches']
        if event == 'skip':
            skips[r['status']] += 1
        require(all(r[k+'_batches'] == n for k, n in skips.items()), 'Skipped batches disagree with log')
        for role, (size, batch) in positions.items():
            require(ck.position(size, batch, delivered)[1] == r[role+'_samples'], f'{role} tail count mismatch')
        if adaptation:
            require(r['ema_updates'] == step and r['run_purpose'] == 'train', 'Wrong EMA step or purpose')
        if event == 'source_train':
            require(r['window_updates'] == step-prev and r['valid_pixels'] > 0 and
                    all(math.isfinite(r[k]) and r[k] >= 0 for k in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2',
                                                                    'lr', 'next_lr', 'seconds')), 'Bad training window')
            prev, window_updates = step, r['window_updates']
        elif event == 'target_unlabeled':
            w = r['window']
            contributions += w['target_updates']
            require(r['target_updates'] == contributions and w['updates'] == window_updates and step == prev,
                'Bad target update totals')
        elif event == 'source_val':
            m = metrics(r['metrics']['confusion_matrix'], cfg['classes'], cfg['group'])
            require(m['mIoU'] == r[ck.METRIC] and m['valid_pixels'] == r['val_tile_valid_pixels']
                    and r['val_samples'] == src['val_samples'] and r['val_tiles'] > 0, 'Invalid source Val evidence')
    selection(rows, state['best'])


def summarize_log(rows, cfg, state, env):
    train = [r for r in rows if r['event'] == 'source_train']
    val = [r for r in rows if r['event'] == 'source_val']
    target = [r for r in rows if r['event'] == 'target_unlabeled']
    warnings = {v for r in target for v in r.get('warnings', [])}
    p = state['progress']
    if p['fp16_overflow_batches']:
        warnings.add('overflow')
    if val and val[-1][ck.METRIC] < max(r[ck.METRIC] for r in val):
        warnings.add('source_val_below_peak')
    seconds = sum(r['seconds'] for r in train)
    valid = sum(r['valid_pixels'] for r in train)
    def peak(events, field):
        return max((r[field] for r in events if field in r), default=None)
    report = {k: p.get(k) for k in ('iter', 'attempted_batches', 'source_samples', 'target_samples',
                                   'all_ignore_batches', 'fp16_overflow_batches', 'lr', 'next_lr')}
    report.update({k: sum(r[k]*r['valid_pixels'] for r in train)/valid if valid else None
                   for k in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2')})
    report.update(train_window_s=seconds, source_samples_per_s=train[-1]['source_samples']/seconds if seconds else None,
                  data_wait_s=sum(r['data_wait_s'] for r in train) if train and all(
                      r.get('data_wait_s') is not None for r in train) else None,
                  val_s=sum(r['val_time_s'] for r in val) if all('val_time_s' in r for r in val) else None,
                  peak_allocated_mib=peak(train, 'peak_allocated_mib'), peak_reserved_mib=peak(train, 'peak_reserved_mib'),
                  val_peak_allocated_mib=peak(val, 'val_peak_allocated_mib'),
                  val_peak_reserved_mib=peak(val, 'val_peak_reserved_mib'),
                  best_iter=(state['best'] or {}).get('iter'), source_best_mIoU=(state['best'] or {}).get('score'))
    for k in ('total_parameters', 'trainable_parameters', 'gpu_name'):
        report[k] = env.get(k)
    report['wall_span_s'] = (datetime.fromisoformat(rows[-1]['timestamp']) -
                             datetime.fromisoformat(rows[0]['timestamp'])).total_seconds()
    if cfg['mode'] == 'ema':
        weight = cfg['ema']['lambda_target']
        t = aggregate([r['window'] for r in target], weight)
        report.update({k: t[k] for k in ('n_keep', 'n_valid', 'coverage', 'zero_rate', 'class_counts', 'class_ratios',
                      'zero_accept_batches', 'confidence_valid', 'confidence_keep', 'target_updates',
                      'contribution_rate', 'loss_target', 'loss_target_weighted', 'loss_total')})
        report['hook_confirmed_steps'] = sum(1 for r in rows if r['event'] == 'batch' and r['status'] == 'updated'
                                             and r.get('target_contributed') and r.get('target_grad_finite_nonzero'))
        report['effective_ema'] = bool(weight and t['target_updates'])
        if not report['effective_ema']:
            warnings.add('ineffective_ema')
    report.update(warnings=sorted(warnings), unknown=[k for k, v in report.items() if v is None])
    curves = {kind: [{k: r.get(k) for k in fields} for r in rows if r['event'] == kind]
              for kind, fields in [('source_train', ('iter', 'loss', 'loss_main', 'loss_aux1', 'loss_aux2', 'lr')),
                                   ('source_val', ('iter', ck.METRIC)), ('target_unlabeled', ('iter', 'window'))]}
    return report, curves


def inspect(root, expected, *, formal=False):
    root = Path(root).resolve()
    rows, state, cfg, identity, chain = history(root)
    src = read(root/'configs/source_identity.json')
    init = read(root/'configs/initialization.json')
    env_file = root/'configs/environment.json'
    env = read(env_file) if env_file.exists() else {}
    task = load_config(expected['config'])
    mode = cfg['mode']
    fields = (*SOURCE_FIELDS, 'mode', 'task_id', 'name_dataset', 'logging', 'checkpoint')
    require(all(cfg[k] == expected[k] for k in fields) and all(src[k] == cfg[k] for k in SOURCE_FIELDS),
            f'{root}: training recipe differs from registered plan')
    check_source(src, expected, task)
    require(identity['source'] == src and identity['task_id'] == cfg['task_id'] and identity['mode'] == mode
            and identity['direction'] == cfg['name_dataset'] and identity['stream']['source'] == src['input']
            and identity['log_interval'] == cfg['logging']['interval'] and init['sha256'] == src['initialization_sha256'],
            f'{root}: inconsistent source or resume identity')
    adaptation = None
    if mode == 'ema':
        adaptation = read(root/'configs/adaptation_identity.json')
        require(adaptation == identity['adaptation'] and adaptation['target'] == identity['stream']['target']
                and cfg['ema'] == expected['ema'] == adaptation['recipe']
                and state['run_purpose'] == cfg['run_purpose'] == identity['run_purpose'] == 'train',
                f'{root}: incompatible EMA or non-training run')
    report, curves = summarize_log(rows, cfg, state, env)
    if not formal:
        return report, curves, state['status']
    require(cfg['runner']['max_iters'] > 4 and cfg.get('run_purpose', 'train') == 'train'
            and 'smoke' not in root.parts and 'probe' not in root.parts, f'{root}: short run or diagnostic')
    check_events(rows, state, cfg, src, adaptation)
    path = best_path(root, state['best'])
    record = dict(mode=mode, train_task_id=cfg['task_id'], run_dir=str(root), status='completed', purpose='train',
                  purpose_evidence='registered schedule and complete event chain', seed=cfg['seed'],
                  final_run_id=state['run_id'], best=state['best'], sha256=ck.file_digest(path), chain=chain,
                  source_identity=src, adaptation_identity=adaptation, initialization=init, environment=env,
                  diagnostic=report)
    check_best(ck.load_file(path, 'best', mode), expected, task, record)
    return record
