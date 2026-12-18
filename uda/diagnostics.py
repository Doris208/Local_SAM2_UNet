"""Audit committed event intervals and aggregate successful windows, without torch."""

from datetime import datetime
import math
from pathlib import Path

from uda import checkpoint as ck, ema, run_io
from uda.config import SELECTION, load_config, require
from uda.protocol import (SCORES, SOURCE_FIELDS, best_path, check_best, check_selection, check_source, decode,
                          metrics, read)


def log_rows(path, until=None, *, live_notes=None):
    rows = []
    # Frame bytes first: an active writer can be halfway through a UTF-8 character.
    with path.open('rb') as stream:
        for i, line in enumerate(stream, 1):
            if live_notes is not None and not line.endswith(b'\n'):
                live_notes.append(f'{path}:{i}: ignored incomplete last line, retry for a newer snapshot')
                break
            try:
                row = decode(line.decode('utf-8'))
                require(line.endswith(b'\n') and isinstance(row, dict), 'Uncommitted or invalid event')
                rows.append(row)
                if until is not None and row.get('event') == 'checkpoint' and row.get('iter') == until:
                    break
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


def history(root, seen=(), *, until=None, snapshot_notes=None):
    root = Path(root).resolve()
    state = read(root/'run_state.json')
    log, events = run_io.logs(state)
    data = run_io.configuration(root, state, 'effective_config', 'resume_identity', reader=read)
    cfg, identity = data['effective_config'], data['resume_identity']
    if cfg['selection'] == SELECTION:
        selected = identity['selection_identity']
        check_selection(selected, cfg, load_config(cfg['config']))
        require(state['selection'] == SELECTION and state['selection_sha256'] == selected['sha256'],
                f'{root}: Target Val state differs from configuration')
    else:
        require(snapshot_notes is not None and cfg['selection'] == 'source_val/global_tile_mIoU/strict_max',
                f'{root}: legacy source-selected run, only historical val-history is allowed')
    owner = state['run_id']
    require(owner and owner not in seen and state['task_id'] == cfg['task_id']
            and state.get('mode', cfg['mode']) == cfg['mode']
            and Path(cfg['work_dir']).resolve() == root, f'{root}: cyclic or incorrect training directory')
    live = snapshot_notes if state['status'] == 'running' and until is None else None
    rows = log_rows(root/events, until, live_notes=live)
    if live is not None and not rows:
        raise ValueError(f'{root/events}: no complete events or committed validation yet, retry later')
    require(rows and all(e['run_id'] == owner and e.get('mode', cfg['mode']) == cfg['mode']
                         and e.get('task_id', cfg['task_id']) == cfg['task_id']
                         and e.get('direction', cfg['name_dataset']) == cfg['name_dataset'] for e in rows),
            f'{root}: incorrect event ownership')
    files = ['run_state.json', log, events]
    if 'layout' in state:
        files.append('config.json')
    else:
        files.extend(['configs/effective_config.json', 'configs/source_identity.json',
                      'configs/initialization.json', 'configs/resume_identity.json'])
        if cfg['mode'] == 'ema':
            files.append('configs/adaptation_identity.json')
            if (root/'configs/comparison_identity.json').is_file():
                files.append('configs/comparison_identity.json')
        if (root/'configs/environment.json').exists():
            files.append('configs/environment.json')
    chain = [dict(run_id=owner, root=str(root), parent=state['parent'])]
    # A read-only live snapshot is not lock evidence. Never hash a moving stream as a snapshot.
    if snapshot_notes is None:
        chain[0]['evidence'] = {f: ck.file_digest(root/f) for f in files}
    if 'layout' in state:
        chain[0]['events_path'] = events
    parent = state['parent']
    resumes = [e for e in rows if e['event'] == 'resume']
    if parent is None:
        require(not resumes and sum(e['event'] == 'start' for e in rows) == 1 and not cfg['resume_from'],
                f'{root}: missing start or undeclared resume')
    else:
        path = Path(parent['path'])
        require(path.name == 'latest.pth' and cfg['resume_from'] == state['resume_from'] == str(path)
                and len(resumes) == 1 and resumes[0]['parent'] == parent, 'Broken parent path or resume event')
        earlier, previous, _, prior_identity, ancestors = history(
            path.parent, (*seen, owner), until=parent['iter'], snapshot_notes=snapshot_notes)
        require(prior_identity == identity and previous['run_id'] == parent['run_id'], 'Wrong parent run or identity')
        earlier = committed(earlier, parent)
        resume, checkpoint = resumes[0], earlier[-1]
        require(resume['inherited_best'] == checkpoint['best'] and
                all(resume[k] == checkpoint[k] for k in ck.initial_progress(cfg['mode'])), 'Bad inherited progress')
        rows = earlier + rows
        chain = ancestors + chain
    return rows, state, cfg, identity, chain


def selection(rows, ref, identity):
    """Replay only committed student validations, with the original strict comparison."""
    chosen = None
    progress = dict(best=None)
    for row in run_io.committed_vals(rows):
        progress['iter'] = row['iter']
        improved = ck.select_best(progress, row, row['run_id'], identity)
        require(row['improved'] is improved and row['best'] == progress['best'], 'Wrong strict Target Val best')
        m = metrics(row['metrics']['confusion_matrix'], identity['classes'], identity['group'])
        require(all(row['metrics'][k] == m[k] for k in (*SCORES, 'valid_pixels', 'per_class'))
                and m['mIoU'] == row[ck.METRIC] and m['valid_pixels'] == row['val_tile_valid_pixels'],
                'Target Val score or confusion matrix differs')
        if improved:
            chosen = row
        require(row['best_sha256'] == chosen['best_sha256'], 'Selected student digest changed without improvement')
    require(chosen and progress['best'] == ref, 'No matching committed Target Val maximum')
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


def contribution_at_best(rows, state, cfg, identity):
    """Check the committed cumulative counter, including steps between log windows."""
    weight = cfg['ema']['lambda_target']
    require(type(weight) in (int, float) and math.isfinite(weight) and weight >= 0, 'Invalid lambda_target')
    step = total = window_step = window_total = 0
    for row in rows:
        i, n = row.get('iter'), row.get('target_updates')
        where = f"{row.get('run_id')} {row['event']} iter={i}"
        require(type(i) is int and type(n) is int and 0 <= n-total <= i-step and (weight or not n),
                f'{where}: missing or inconsistent target_updates={n}, previous={step}/{total}')
        require(type(row.get('ema_updates')) is int and row['ema_updates'] == i,
                f'{where}: inconsistent ema_updates')
        require(type(row.get('lambda_target')) in (int, float) and row['lambda_target'] == weight,
                f'{where}: inconsistent lambda_target')
        if row['event'] == 'target_unlabeled':
            w = row['window']
            require(isinstance(w, dict) and type(w.get('updates')) is int and type(w.get('target_updates')) is int
                    and w['updates'] == i-window_step > 0 and w['target_updates'] == n-window_total,
                    f'{where}: target_updates disagree with window')
            window_step, window_total = i, n
        step, total = i, n
    if state['status'] == 'completed':
        p = state['progress']
        require(type(p.get('target_updates')) is int and type(p.get('iter')) is int
                and total == p['target_updates'] == window_total and step == p['iter'] == window_step,
                'Final progress disagrees with target_updates')
    ref = state.get('best')
    require(ref, 'No committed Target Val best')
    chosen = selection(rows, ref, identity)
    if state['status'] == 'completed':
        best_checkpoint(rows, chosen)
    return chosen


def best_checkpoint(rows, chosen):
    # The runner commits a checkpoint after every validation, including off-window best steps.
    commits = [r for r in rows if r['event'] == 'checkpoint' and r['iter'] == chosen['iter']]
    require(len(commits) == 1 and all(commits[0].get(k) == chosen[k] for k in ('run_id', 'best', 'target_updates')),
            f"Missing or inconsistent best checkpoint at {chosen['run_id']}/{chosen['iter']}")
    return commits[0]


def best_evidence(rows, record):
    identity = record['selection_identity']
    val = selection(rows, record['best'], identity)
    require(val['best_sha256'] == record['sha256'], 'Selected student differs from original checkpoint commit')
    owner = next(s for s in record['chain'] if s['run_id'] == val['run_id'])
    event = {k: val[k] for k in (*ck.selection_fields(identity), 'run_id', 'iter', 'best', ck.METRIC,
                                  'val_tiles', 'val_samples', 'val_tile_valid_pixels')}
    proof = dict(target_val=event, events_sha256=owner['evidence'][owner['events_path']],
                 student_sha256=val['best_sha256'])
    if record['mode'] == 'ema':
        event.update(target_updates=val['target_updates'], lambda_target=val['lambda_target'])
        proof.update(checkpoint_target_updates=best_checkpoint(rows, val)['target_updates'],
                     final_target_updates=rows[-1]['target_updates'])
    return proof


def check_events(rows, state, cfg, src, adaptation, identity):
    p = state['progress']
    limit = cfg['runner']['max_iters']
    require(state['status'] == rows[-1]['event'] == 'completed' and p['iter'] == limit
            and rows[-2]['event'] == 'checkpoint' and state['latest'] == rows[-2]['latest']
            == dict(path='latest.pth', iter=limit) and p['best'] == state['best']
            and all(rows[-1][k] == rows[-2][k] == v for k, v in p.items()), 'Incomplete final training state')
    ck.check_counts(p, p['attempted_batches'])
    def schedule(step):
        return list(range(step, limit, step)) + [limit]
    for kind, step in [('target_val', cfg['evaluation']['interval']), ('source_train', cfg['logging']['interval'])]:
        require([r['iter'] for r in rows if r['event'] == kind] == schedule(step), f'Missing or repeated {kind}')
    require(not any(r['event'] == 'source_val' for r in rows)
            and [r['iter'] for r in run_io.committed_vals(rows, mode=cfg['mode'])] == schedule(cfg['evaluation']['interval'])
            and rows[-2]['best_sha256'] == state['best_sha256'], 'Incomplete Target Val checkpoint history')
    if adaptation:
        contribution_at_best(rows, state, cfg, identity)
        require([r['iter'] for r in rows if r['event'] == 'target_unlabeled'] == schedule(cfg['logging']['interval']),
                'Incomplete EMA windows')
    positions = dict(source=(src['train_samples'], cfg['data']['train_batch_size']))
    if adaptation:
        positions['target'] = (adaptation['target_size'], cfg['ema']['target_batch_size'])
    skips = dict(all_ignore=0, fp16_overflow=0)
    prev = delivered = window_updates = 0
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
            require(r['run_purpose'] == 'train', 'Wrong EMA purpose')
        if event == 'source_train':
            require(r['window_updates'] == step-prev and r['valid_pixels'] > 0 and
                    all(math.isfinite(r[k]) and r[k] >= 0 for k in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2',
                                                                    'lr', 'next_lr', 'seconds')), 'Bad training window')
            prev, window_updates = step, r['window_updates']
        elif event == 'target_unlabeled':
            w = r['window']
            require(w['updates'] == window_updates and step == prev, 'Bad target window position')
    if not adaptation:
        selection(rows, state['best'], identity)


def summarize_log(rows, cfg, state, env, identity):
    train = [r for r in rows if r['event'] == 'source_train']
    val = run_io.committed_vals(rows, mode=cfg['mode'])
    best = val[-1]['best'] if val else None
    target = [r for r in rows if r['event'] == 'target_unlabeled']
    warnings = {v for r in target for v in r.get('warnings', [])}
    p = state['progress']
    if val:
        selection(rows, best, identity)
    if p['fp16_overflow_batches']:
        warnings.add('overflow')
    if val and val[-1][ck.METRIC] < max(r[ck.METRIC] for r in val):
        warnings.add('target_val_below_peak')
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
                  best_iter=(best or {}).get('iter'), target_val_best_mIoU=(best or {}).get('score'),
                  best_run_id=(best or {}).get('run_id'), best_target_updates=None,
                  best_effective_ema=None, best_ema_reason='not_applicable')
    for k in ('total_parameters', 'trainable_parameters', 'gpu_name'):
        report[k] = env.get(k)
    report['wall_span_s'] = (datetime.fromisoformat(rows[-1]['timestamp']) -
                             datetime.fromisoformat(rows[0]['timestamp'])).total_seconds()
    if cfg['mode'] == 'ema':
        weight = cfg['ema']['lambda_target']
        error = None
        try:
            t = aggregate([r['window'] for r in target], weight)
        except (KeyError, TypeError, ValueError) as exc:
            error = f'Invalid EMA window: {exc}'
            t = dict.fromkeys(aggregate([], weight))
        report.update({k: t[k] for k in ('n_keep', 'n_valid', 'coverage', 'zero_rate', 'class_counts', 'class_ratios',
                      'zero_accept_batches', 'confidence_valid', 'confidence_keep', 'target_updates',
                      'contribution_rate', 'loss_target', 'loss_target_weighted', 'loss_total')})
        report['hook_confirmed_steps'] = sum(1 for r in rows if r['event'] == 'batch' and r['status'] == 'updated'
                                             and r.get('target_contributed') and r.get('target_grad_finite_nonzero'))
        report['effective_ema'] = None if error else bool(weight and t['target_updates'])
        if not report['effective_ema']:
            warnings.add('ineffective_ema')
        try:
            require(not error, error)
            chosen = contribution_at_best(rows, state, cfg, identity)
            n = chosen['target_updates']
            report.update(best_target_updates=n, best_effective_ema=weight > 0 and n > 0,
                          best_ema_reason='lambda_target=0' if not weight else
                          ('contributed_by_best' if n else 'no_target_update_by_best'))
        except (KeyError, TypeError, ValueError) as exc:
            report['best_ema_reason'] = str(exc)
        if report['best_effective_ema'] is not True:
            warnings.add('best_ema_ineligible')
    report.update(warnings=sorted(warnings), unknown=[k for k, v in report.items() if v is None])
    curves = {kind: [{k: r.get(k) for k in fields} for r in (val if kind == 'target_val' else rows) if r['event'] == kind]
              for kind, fields in [('source_train', ('iter', 'loss', 'loss_main', 'loss_aux1', 'loss_aux2', 'lr')),
                                   ('target_val', ('iter', ck.METRIC)), ('target_unlabeled', ('iter', 'window'))]}
    if cfg['mode'] == 'ema' and error:
        curves['target_unlabeled'] = []
    return report, curves


def inspect(root, expected, *, formal=False, export_csv=None):
    root = Path(root).resolve()
    rows, state, cfg, identity, chain = history(root)
    names = ['source_identity', 'initialization']
    if 'layout' in state or (root/'configs/environment.json').exists():
        names.append('environment')
    if cfg['mode'] == 'ema':
        names.append('adaptation_identity')
        if 'layout' in state or 'configs/comparison_identity.json' in chain[-1]['evidence']:
            names.append('comparison_identity')
    data = run_io.configuration(root, state, *names, reader=read)
    src, init, env = data['source_identity'], data['initialization'], data.get('environment', {})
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
        adaptation = data['adaptation_identity']
        require(adaptation == identity['adaptation'] and adaptation['target'] == identity['stream']['target']
                and cfg['ema'] == expected['ema'] == adaptation['recipe']
                and state['run_purpose'] == cfg['run_purpose'] == identity['run_purpose'] == 'train',
                f'{root}: incompatible EMA or non-training run')
    selected = identity['selection_identity']
    check_selection(selected, expected, task)
    report, curves = summarize_log(rows, cfg, state, env, selected)
    if not formal:
        if export_csv is not None:
            run_io.write_history(export_csv, run_io.committed_vals(rows), cfg)
        return report, curves, state['status']
    require(cfg['runner']['max_iters'] > 4 and cfg.get('run_purpose', 'train') == 'train'
            and 'smoke' not in root.parts and 'probe' not in root.parts, f'{root}: short run or diagnostic')
    try:
        check_events(rows, state, cfg, src, adaptation, selected)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{cfg['task_id']}/{mode}/seed_{cfg['seed']} best={state.get('best')} "
                         f"target_updates={report['best_target_updates']}/{report.get('target_updates')}. "
                         f"Check original logs and resume chain: {exc}") from exc
    path = best_path(root, state['best'])
    record = dict(mode=mode, train_task_id=cfg['task_id'], run_dir=str(root), status='completed', purpose='train',
                  purpose_evidence='registered schedule and complete event chain', seed=cfg['seed'],
                  final_run_id=state['run_id'], best=state['best'], sha256=ck.file_digest(path), chain=chain,
                  source_identity=src, adaptation_identity=adaptation, initialization=init, environment=env,
                  selection_identity=selected, diagnostic=report)
    check_best(ck.load_file(path, 'best', mode), expected, task, record)
    record['best_evidence'] = best_evidence(rows, record)
    if adaptation and 'comparison_identity' in data:
        record['comparison_identity'] = data['comparison_identity']
    return record
