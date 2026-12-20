"""Audit committed intervals and successful windows. Formal admission also loads the student."""

from datetime import datetime
import math
from pathlib import Path

from uda import checkpoint as ck, mecm, run_io
from uda.config import SELECTION, load_config, require
from uda.protocol import (SCORES, SOURCE_FIELDS, best_path, check_best, check_selection, check_source, decode,
                          digest, metrics, read)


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
    require(cfg['mode'] in ck.FORMATS, f'{root}: unsupported method')
    if cfg['mode'] == 'uda':
        require(cfg['uda']['version'] == 'li-fig2-v1' and 'layout' in state, 'Expected Li-UDA run')
        index = read(root/'config.json')['srcs_index']
        require(digest(index) == identity['adaptation']['srcs_sha256'] == identity['stream']['srcs_sha256']
                and index['source_sha256'] == digest(identity['source']['input'])
                and index['settings'] == cfg['uda']['srcs'], 'Inconsistent SRCS identity')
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
            and (cfg['mode'] == 'source_only' or Path(cfg['work_dir']).resolve() == root),
            f'{root}: cyclic or incorrect training directory')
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
        if (root/'configs/environment.json').exists():
            files.append('configs/environment.json')
    chain = [dict(run_id=owner, root=str(root), parent=state['parent'])]
    # A read-only live snapshot is not lock evidence. Never hash a moving stream as a snapshot.
    if snapshot_notes is None:
        chain[0]['evidence'] = {f: ck.file_digest(root/f) for f in files}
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


def aggregate(rows, cfg, identity):
    """Reconcile committed windows with every partial checkpoint, across resumes."""
    total = mecm.empty_stats()
    previous = pixels = 0
    for row in rows:
        step = row['iter']
        require(type(step) is int and previous <= step == row['teacher_updates'] == row['mix_updates']
                and row['mixed_target_pixels'] >= pixels + step-previous
                and (step != previous or row['mixed_target_pixels'] == pixels)
                and row['teacher_decay'] == (.999 if step else None), 'Invalid teacher or Mix progress')
        previous, pixels = step, row['mixed_target_pixels']
        if row['event'] == 'mix_train':
            w = row['window']
            raw = {k: w[k] for k in total}
            mecm.validate_stats(raw, step-total['updates'])
            require(w == mecm.summarize(raw) and all(row[k] == w[k] for k in ('loss_src', 'loss_mix', 'loss_total')),
                    'Corrupt Mix window')
            mecm.accumulate(total, raw)
            require(pixels == total['mix_tgt_pixels'], 'Window target pixels differ')
        if row['event'] == 'checkpoint':
            partial = row['pending_mix']
            mecm.validate_stats(partial, step-total['updates'])
            check = {**total}
            mecm.accumulate(check, partial)
            saved = row['mix_totals']
            mecm.validate_stats(saved, step)
            for key, value in check.items():
                left, right = (value, saved[key]) if isinstance(value, list) else ([value], [saved[key]])
                require(all(a == b if type(a) is int else math.isclose(a, b, rel_tol=1e-9)
                            for a, b in zip(left, right)), f'Checkpoint differs from windows: {key}')
            require(pixels == saved['mix_tgt_pixels'] and row['stream_sha256'] == digest(identity['stream']),
                    'Checkpoint input stream or Mix pixels differ')
            ck.validate_progress(cfg, {k: row[k] for k in ck.initial_progress('uda')},
                                 dict(delivered=row['attempted_batches'], positions=row['positions']),
                                 identity['source']['train_samples'], resume=False,
                                 target_size=identity['adaptation']['target_size'])
    return mecm.summarize(total)


def best_checkpoint(rows, chosen):
    # The runner commits a checkpoint after every validation, including off-window best steps.
    commits = [r for r in rows if r['event'] == 'checkpoint' and r['iter'] == chosen['iter']]
    require(len(commits) == 1 and all(commits[0].get(k) == chosen[k] for k in
                                      ('run_id', 'best', 'mix_updates', 'teacher_updates', 'mixed_target_pixels')),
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
    if record['mode'] == 'uda':
        event.update({k: val[k] for k in ('mix_updates', 'mixed_target_pixels', 'teacher_updates')})
        proof.update(checkpoint_mix_updates=best_checkpoint(rows, val)['mix_updates'],
                     final_mix_updates=rows[-1]['mix_updates'])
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
        require([r['iter'] for r in rows if r['event'] == 'mix_train'] == schedule(cfg['logging']['interval']),
                'Incomplete Mix windows')
    positions = dict(source=(src['train_samples'], cfg['data']['train_batch_size']))
    skips = dict(all_ignore=0, fp16_overflow=0)
    if adaptation:
        positions['target'] = positions['source']
        skips['no_mix'] = 0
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
            require(r['run_purpose'] == 'train', 'Wrong UDA purpose')
        if event == 'source_train':
            require(r['window_updates'] == step-prev and r['valid_pixels'] > 0 and
                    all(math.isfinite(r[k]) and r[k] >= 0 for k in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2',
                                                                    'lr', 'next_lr', 'seconds')), 'Bad training window')
            prev, window_updates = step, r['window_updates']
        elif event == 'mix_train':
            w = r['window']
            require(w['updates'] == window_updates and step == prev, 'Bad target window position')
    if not adaptation:
        selection(rows, state['best'], identity)


def summarize_log(rows, cfg, state, env, resume):
    identity = resume['selection_identity']
    train = [r for r in rows if r['event'] == 'source_train']
    val = run_io.committed_vals(rows, mode=cfg['mode'])
    best = val[-1]['best'] if val else None
    warnings = set()
    p = state['progress']
    selected = selection(rows, best, identity) if val else None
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
                  best_run_id=(best or {}).get('run_id'),
                  best_class_iou=[c['iou'] for c in selected['metrics']['per_class']] if best else None)
    for k in ('total_parameters', 'trainable_parameters', 'gpu_name'):
        report[k] = env.get(k)
    report['wall_span_s'] = (datetime.fromisoformat(rows[-1]['timestamp']) -
                             datetime.fromisoformat(rows[0]['timestamp'])).total_seconds()
    if cfg['mode'] == 'uda':
        stats = aggregate(rows, cfg, resume)
        report.update(stats, no_mix_batches=p['no_mix_batches'], teacher_updates=p['teacher_updates'])
        if state['status'] == 'completed':
            require(stats['updates'] == p['iter'] == p['teacher_updates'] == p['mix_updates']
                    and stats['mix_tgt_pixels'] == p['mixed_target_pixels'], 'Uncommitted Mix totals')
        if best:
            best_checkpoint(rows, selected)
            report.update(best_mix_updates=selected['mix_updates'],
                          best_mixed_target_pixels=selected['mixed_target_pixels'])
    report.update(warnings=sorted(warnings), unknown=[k for k, v in report.items() if v is None])
    curves = {kind: [{k: r.get(k) for k in fields} for r in (val if kind == 'target_val' else rows) if r['event'] == kind]
              for kind, fields in [('source_train', ('iter', 'loss', 'loss_main', 'loss_aux1', 'loss_aux2', 'lr')),
                                   ('target_val', ('iter', ck.METRIC)), ('mix_train', ('iter', 'window'))]}
    return report, curves


def inspect(root, expected, *, formal=False, export_csv=None):
    root = Path(root).resolve()
    rows, state, cfg, identity, chain = history(root)
    names = ['source_identity', 'initialization']
    if ('layout' in state and 'environment' in read(root/'config.json')) or (root/'configs/environment.json').exists():
        names.append('environment')
    if cfg['mode'] == 'uda':
        names.append('adaptation_identity')
        names.append('comparison_identity')
    data = run_io.configuration(root, state, *names, reader=read)
    src, init, env = data['source_identity'], data['initialization'], data.get('environment', {})
    task = load_config(expected['config'])
    mode = cfg['mode']
    fields = (*SOURCE_FIELDS, 'mode', 'task_id', 'name_dataset', 'checkpoint', 'config', 'classes')
    require(cfg['logging']['interval'] == expected['logging']['interval'], 'Changed logging schedule')
    require(all(cfg[role][k] == expected[role][k] for role in ('source', 'target')
                for k in ('domain', 'view', 'channel_order', 'dataset', 'active')), 'Wrong domain or target view')
    require(all(cfg[k] == expected[k] for k in fields) and all(src[k] == cfg[k] for k in SOURCE_FIELDS),
            f'{root}: training recipe differs from registered plan')
    check_source(src, expected, task)
    require(identity['source'] == src and identity['task_id'] == cfg['task_id'] and identity['mode'] == mode
            and identity['direction'] == cfg['name_dataset'] and identity['stream']['source'] == src['input']
            and identity['log_interval'] == cfg['logging']['interval'] and init['sha256'] == src['initialization_sha256'],
            f'{root}: inconsistent source or resume identity')
    adaptation = None
    if mode == 'uda':
        adaptation = data['adaptation_identity']
        require(cfg['logging'] == expected['logging'] and adaptation == identity['adaptation'] and adaptation['target'] == identity['stream']['target']
                and cfg['uda'] == expected['uda'] == adaptation['recipe']
                and state['run_purpose'] == cfg['run_purpose'] == identity['run_purpose'] == 'train',
                f'{root}: incompatible UDA or non-training run')
    selected = identity['selection_identity']
    check_selection(selected, expected, task)
    report, curves = summarize_log(rows, cfg, state, env, identity)
    if not formal:
        if export_csv is not None:
            run_io.write_history(export_csv, run_io.committed_vals(rows), cfg)
        return report, curves, state['status']
    require(cfg['runner']['max_iters'] > 4 and cfg.get('run_purpose', 'train') == 'train'
            and 'smoke' not in root.parts, f'{root}: short run or diagnostic')
    try:
        check_events(rows, state, cfg, src, adaptation, selected)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{cfg['task_id']}/{mode}/seed_{cfg['seed']} best={state.get('best')} "
                         f"Check original logs and resume chain: {exc}") from exc
    path = best_path(root, state['best'])
    record = dict(mode=mode, train_task_id=cfg['task_id'], run_dir=str(root), status='completed', purpose='train',
                  purpose_evidence='registered schedule and complete event chain', seed=cfg['seed'],
                  final_run_id=state['run_id'], best=state['best'], sha256=ck.file_digest(path), chain=chain,
                  source_identity=src, adaptation_identity=adaptation, initialization=init, environment=env,
                  selection_identity=selected, diagnostic=report)
    require(record['sha256'] == state['best_sha256'], f'{path}: file SHA-256 differs from committed best')
    best = ck.load_file(path, 'best', mode)
    check_best(best, expected, task, record)
    from uda.evaluation import student_from_best
    student_from_best(best, 'cpu')
    del best
    if adaptation:
        latest = ck.load_file(root/'latest.pth', 'latest', mode)
        ck.validate_latest(latest, cfg, identity, resume=False)
        require(latest['progress'] == state['progress'] and latest['best_sha256'] == record['sha256']
                and latest['run_id'] == state['run_id'] and latest['parent'] == state['parent']
                and latest['mix_totals'] == rows[-2]['mix_totals']
                and latest['window']['mix'] == rows[-2]['pending_mix'], 'Uncommitted latest state')
    record['best_evidence'] = best_evidence(rows, record)
    if adaptation and 'comparison_identity' in data:
        record['comparison_identity'] = data['comparison_identity']
    return record


def verify_resume(direct, resumed):
    """Compare observed events and tensor digests. No model, data or optimizer is run here."""
    def collect(root, segments):
        rows, state, cfg, identity, chain = history(root)
        require(cfg['mode'] == 'uda' and cfg['task_id'] == 'A1' and cfg['run_purpose'] == 'smoke'
                and cfg['runner']['max_iters'] == 4 and cfg['evaluation']['interval'] == 2
                and state['status'] == 'completed' and state['progress']['iter'] == 4
                and len(chain) == segments and (segments == 1 or chain[-1]['parent']['iter'] == 2),
                f'{root}: expected A1 direct or 2+2 smoke')
        selection(rows, state['best'], identity['selection_identity'])
        aggregate(rows, cfg, identity)
        fields = {
            'batch': ('attempted_batches', 'iter', 'status', 'stems', 'target_meta', 'positions', 'crops',
                      'srcs_class', 'mixed_indices', 'masks_sha256', 'lr', 'next_lr', 'scheduler_step',
                      'teacher_updates', 'mix_updates', 'mixed_target_pixels', 'mix_committed'),
            'checkpoint': ('iter', 'teacher_sha256', 'student_sha256', 'optimizer_sha256', 'positions', 'next_lr'),
            'target_val': ('iter', 'selection_sha256', ck.METRIC, 'metrics', 'improved'),
        }
        evidence = {name: [{k: row.get(k) for k in keys} for row in rows if row['event'] == name]
                    for name, keys in fields.items()}
        require(len(evidence['batch']) == state['progress']['attempted_batches']
                and sum(r['mix_committed'] for r in evidence['batch']) == 4
                and all(ck.valid_digest(r['masks_sha256']) for r in evidence['batch'] if r['mix_committed'])
                and all([r['iter'] for r in evidence[event]] == [2, 4] for event in ('target_val', 'checkpoint'))
                and all(ck.valid_digest(row[k]) for row in evidence['checkpoint']
                        for k in ('teacher_sha256', 'student_sha256', 'optimizer_sha256')), 'Incomplete smoke trace')
        return identity, evidence

    first, a = collect(direct, 1)
    second, b = collect(resumed, 2)
    require(first == second, 'Smoke run identities differ')
    for kind, rows in a.items():
        require(len(rows) == len(b[kind]), f'{kind} length mismatch')
        for i, (x, y) in enumerate(zip(rows, b[kind])):
            changed = [k for k in x if x[k] != y[k]]
            require(not changed, f'{kind} #{i+1} differs: {changed}')
    print('A1 direct and resumed smoke agree on batches, masks, states, LR and Target Val.')
