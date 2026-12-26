"""Audit committed intervals and successful windows. Formal admission also loads the student."""

from datetime import datetime
from itertools import zip_longest
import math
from pathlib import Path
import re

from uda import checkpoint as ck, mecm, run_io
from uda.config import DINO, HIERA, SELECTION, load_config, require
from uda.teacher import decay
from uda.train_config import INCOMPATIBLE, UDA_VERSION, check_common, check_recipe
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
    if cfg.get('backbone') == DINO:
        from uda.models import identify
        identify(cfg['model'], cfg['source'], DINO)
        require(Path(cfg['work_dir']).resolve() == root, f'{root}: wrong DINOv2 run directory')
    require(cfg['mode'] in ck.FORMATS, f'{root}: unsupported method')
    warm = 'warmup_iters' in cfg['lr_scheduler']
    if warm:
        check_common(cfg)
        require(identity['recipe_sha256'] == cfg['recipe_sha256'] == digest(read(root/'config.json')['common_recipe'])
                and identity['ablation'] == cfg['ablation'], 'Snapshot recipe mismatch')
    if cfg['mode'] == 'uda':
        require(warm and identity['adaptation']['recipe_sha256'] == cfg['recipe_sha256']
                and identity['adaptation']['ablation'] == cfg['ablation'], INCOMPATIBLE)
        check_recipe(cfg.get('uda'), cfg['data']['train_batch_size'], cfg['ablation'])
        require('layout' in state and state.get('uda_version') == UDA_VERSION
                and identity['adaptation']['recipe'] == cfg['uda']
                and state['run_purpose'] == identity['run_purpose'] == cfg['run_purpose']
                and state['direction'] == identity['direction'] == cfg['name_dataset'], INCOMPATIBLE)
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
    if warm:
        for row in rows:
            require(row.get('recipe_sha256') == cfg['recipe_sha256'] and row['ablation'] == cfg['ablation']
                    and row['seed'] == cfg['seed'], 'Inconsistent recipe evidence')
            if row['event'] in ('source_train', 'mix_train', 'target_val', 'checkpoint', 'resume'):
                ck.check_rates(row, cfg)
            if row['event'] == 'start':
                require(row['next_lr'] == cfg['initial_update_lr'], 'Wrong first optimizer LR')
            if row['event'] == 'target_val':
                require(row['tree_errors'] == run_io.tree_errors(row['metrics'], cfg['classes']), 'Tree rates differ')
    if 'experiment_id' in cfg:
        require(state.get('experiment_id') == cfg['experiment_id']
                and all(r.get('experiment_id') == cfg['experiment_id'] for r in rows),
                f'{root}: experiment ID differs across configuration, state and events')
    if cfg['mode'] == 'uda':
        require(all(r.get('uda_version') == UDA_VERSION and r.get('run_purpose') == cfg['run_purpose']
                    and r.get('mode') == 'uda' and r.get('direction') == cfg['name_dataset']
                    and r.get('task_id') == cfg['task_id']
                    and r['teacher_decay'] == decay(r['iter'], cfg['uda']['teacher_decay_cap'])
                    and (r['event'] != 'checkpoint' or r.get('checkpoint_version') == ck.VERSIONS['uda'])
                    for r in rows), INCOMPATIBLE)
        for row in rows:
            if row['event'] == 'batch' and row['status'] == 'updated':
                require(row['mix_committed'] and ck.valid_digest(row.get('classmix_sha256'))
                        and row.get('batch_q') == row['mix_attempt']['batch_q_mean'],
                        f"{root}: invalid committed ClassMix trace at step {row['iter']}")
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
    total = mecm.empty_stats(cfg['ablation'])
    latest = None
    previous = pixels = 0
    for row in rows:
        step = row['iter']
        require(type(step) is int and previous <= step == row['teacher_updates'] == row['mix_updates']
                and row['mixed_target_pixels'] >= pixels + step-previous
                and (step != previous or row['mixed_target_pixels'] == pixels)
                and row['teacher_decay'] == decay(step, cfg['uda']['teacher_decay_cap']),
                'Invalid teacher or Mix progress')
        previous, pixels = step, row['mixed_target_pixels']
        if row['event'] == 'mix_train':
            w = row['window']
            raw = {k: w[k] for k in total}
            mecm.validate_stats(raw, step-total['updates'], cfg['ablation'])
            mecm.check_observations(row['target_batches'], raw)
            require(w == mecm.summarize(raw, cfg['ablation']) and all(row[k] == w[k] for k in
                    ('loss_src', 'loss_mix', 'loss_mix_source', 'loss_mix_target', 'loss_total')),
                    'Corrupt Mix window')
            mecm.accumulate(total, raw)
            require(pixels == total['mix_tgt_pixels'], 'Window target pixels differ')
        if row['event'] == 'checkpoint':
            partial = row['pending_mix']
            pending = 0 if step == cfg['runner']['max_iters'] else step % cfg['logging']['interval']
            require(step - total['updates'] == pending, 'Incomplete or duplicated Mix window')
            mecm.validate_stats(partial, step-total['updates'], cfg['ablation'])
            mecm.check_observations(row['pending_target_batches'], partial)
            check = {**total}
            mecm.accumulate(check, partial)
            saved = row['mix_totals']
            mecm.validate_stats(saved, step, cfg['ablation'])
            if latest is not None:
                require(all(saved[k] >= latest[k] for k in ('positive_target_updates', 'effective_target_pixels')),
                        'Target contribution decreased across checkpoints')
            latest = saved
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
    # A pause can precede the first log. Never add a pending window to its later full window.
    return mecm.summarize(latest if latest and latest['updates'] >= total['updates'] else total, cfg['ablation'])


def best_checkpoint(rows, chosen):
    # The runner commits a checkpoint after every validation, including off-window best steps.
    commits = [r for r in rows if r['event'] == 'checkpoint' and r['iter'] == chosen['iter']]
    require(len(commits) == 1 and all(commits[0].get(k) == chosen[k] for k in
                                      ('run_id', 'best', 'best_sha256', 'mix_updates', 'teacher_updates', 'mixed_target_pixels')),
            f"Missing or inconsistent best checkpoint at {chosen['run_id']}/{chosen['iter']}")
    mecm.validate_stats(commits[0]['mix_totals'], chosen['iter'], chosen['ablation'])
    require(commits[0]['mix_totals']['mix_tgt_pixels'] == chosen['mixed_target_pixels'],
            'Selected Mix pixels differ from committed totals')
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
        commit = best_checkpoint(rows, val)
        proof.update(checkpoint_mix_updates=commit['mix_updates'],
                     positive_target_updates=commit['mix_totals']['positive_target_updates'],
                     effective_target_pixels=commit['mix_totals']['effective_target_pixels'],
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
    report.update(experiment_id=cfg.get('experiment_id'), max_iters=cfg['runner']['max_iters'])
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
    if 'modules' in cfg:
        report.update(structure_source=cfg['structure_source'], additional_parameters=env['additional_parameters'])
    if cfg.get('backbone') == DINO:
        report.update(backbone=DINO, active_trainable_parameters=env['active_trainable_parameters'],
                      attention=env['attention'])
    for k in ('total_parameters', 'trainable_parameters', 'gpu_name'):
        report[k] = env.get(k)
    report['wall_span_s'] = (datetime.fromisoformat(rows[-1]['timestamp']) -
                             datetime.fromisoformat(rows[0]['timestamp'])).total_seconds()
    if cfg['mode'] == 'uda':
        stats = aggregate(rows, cfg, resume)
        report.update(stats, recipe_sha256=cfg['recipe_sha256'], ablation=cfg['ablation'], no_mix_batches=p['no_mix_batches'], teacher_updates=p['teacher_updates'],
                      teacher_decay=p['teacher_decay'], uda_version=cfg['uda']['version'])
        if state['status'] == 'completed':
            require(stats['updates'] == p['iter'] == p['teacher_updates'] == p['mix_updates']
                    and stats['mix_tgt_pixels'] == p['mixed_target_pixels'], 'Uncommitted Mix totals')
        if best:
            totals = best_checkpoint(rows, selected)['mix_totals']
            report.update(best_mix_updates=selected['mix_updates'],
                          best_positive_target_updates=totals['positive_target_updates'],
                          best_effective_target_pixels=totals['effective_target_pixels'],
                          best_mixed_target_pixels=selected['mixed_target_pixels'])
            if not totals['positive_target_updates'] or not totals['effective_target_pixels']:
                warnings.add('best_without_positive_target_weight_cannot_lock')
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
    if 'recipe_sha256' in expected:
        require(cfg['lr_scheduler'] == expected['lr_scheduler'], '训练日程不匹配，只作整体方案参照')
        require(cfg.get('recipe_sha256') == expected['recipe_sha256'], 'Unexpected common recipe')
    if 'experiment_id' in expected:
        require(cfg.get('experiment_id') == expected['experiment_id'],
                f"{root}: expected {expected['experiment_id']} with {expected['runner']['max_iters']} updates")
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


_SMOKE_FLOAT = re.compile(
    r'(?:mix_attempt|mix_totals|pending_mix)\.(?:'
    r'confidence_sum|confidence_mean|source_sum|mix_sum|total_sum|mix_source_loss_sum|target_loss_sum|'
    r'head_sums\[\d+\]|loss_src|loss_src_main|loss_src_aux[12]|loss_mix|loss_mix_source|loss_mix_target|loss_total)'
    r'|pending_target_batches\[\d+\]\.confidence|losses\.loss(?:_main|_aux[12])?'
)
_MISSING = object()


def _smoke_diff(left, right, path=''):
    """Yield (within tolerance, detail) for each unequal leaf of two JSON records."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in dict.fromkeys((*left, *right)):
            name = f'{path}.{key}' if path else key
            yield from _smoke_diff(left.get(key, _MISSING), right.get(key, _MISSING), name)
        return
    if isinstance(left, list) and isinstance(right, list):
        for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=_MISSING)):
            yield from _smoke_diff(a, b, f'{path}[{i}]')
        return
    # Python treats True == 1 == 1.0. Evidence types are part of the contract.
    if type(left) is type(right) and left == right:
        return
    close = (type(left) is type(right) is float and _SMOKE_FLOAT.fullmatch(path) is not None
             and math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-7))
    errors = 'abs_diff=N/A rel_diff=N/A'
    if type(left) in (int, float) and type(right) in (int, float):
        delta, scale = abs(left-right), max(abs(left), abs(right))
        errors = f'abs_diff={delta:.9g} rel_diff={delta/scale if scale else 0:.9g}'
    a = '<missing>' if left is _MISSING else repr(left)
    b = '<missing>' if right is _MISSING else repr(right)
    yield close, f'{path} Direct={a} Resumed={b} {errors}'


def _compare_dino_smoke(direct, resumed):
    """Compare only across runs, after each run's exact internal checks."""
    boundary = resumed['checkpoint'][0]['attempted_batches']
    failures, tolerated = [], []
    for kind, rows in direct.items():
        for i, (left, right) in enumerate(zip_longest(rows, resumed[kind]), 1):
            row = right if right is not None else left
            batch = row['attempted_batches']
            # The first post-resume attempt can still have iter=2 if it was skipped.
            phase = 'pre-resume' if batch <= boundary else 'post-resume'
            tag = f"{kind} #{i} batch={batch} iter={row['iter']} {phase}"
            if left is None or right is None:
                failures.append(f"{tag} missing {'Direct' if left is None else 'Resumed'} event")
                continue
            for close, detail in _smoke_diff(left, right):
                (tolerated if close else failures).append(f'{tag} {detail}')
            if kind == 'checkpoint':
                keys = ('student_sha256', 'teacher_sha256', 'optimizer_sha256', 'stream_sha256')
                print(tag, *(f"{k}={'same' if left[k] == right[k] else 'DIFF'}" for k in keys))
    print(f'DINOv2 resume comparison: {len(failures)} mismatches, {len(tolerated)} within tolerance '
          '(rtol=1e-5, atol=1e-7, whitelisted floating statistics only).')
    for line in tolerated:
        print('Within tolerance:', line)
    if failures:
        raise ValueError('DINOv2 resume comparison failed:\n' + '\n'.join(failures))


def verify_resume(direct, resumed, backbone=HIERA):
    """Compare observed events and tensor digests. No model, data or optimizer is run here."""
    def collect(root, segments):
        rows, state, cfg, identity, chain = history(root)
        require(cfg.get('backbone', HIERA) == backbone, f'{root}: expected {backbone} smoke run')
        require(cfg['mode'] == 'uda' and cfg['run_purpose'] == 'smoke'
                and cfg['runner']['max_iters'] == 4 and cfg['evaluation']['interval'] == 2
                and cfg['checkpoint']['interval'] == 2 and cfg['logging']['interval'] == 10
                and state['status'] == 'completed' and state['progress']['iter'] == 4
                and len(chain) == segments and (segments == 1 or chain[-1]['parent']['iter'] == 2),
                f'{root}: expected direct or 2+2 smoke')
        chosen = selection(rows, state['best'], identity['selection_identity'])
        if backbone == DINO:
            print(f"{root} seed={cfg['seed']} precision={cfg['precision']} "
                  f"deterministic={cfg['deterministic']} cudnn_benchmark={cfg['cudnn_benchmark']}")
            require(chosen['best_sha256'] == state['best_sha256']
                    and rows[-1]['event'] == 'completed' and rows[-2]['event'] == 'checkpoint'
                    and rows[-2]['best'] == state['best'] and rows[-2]['best_sha256'] == state['best_sha256'],
                    f'{root}: incomplete final checkpoint or inconsistent best student')
        stats = aggregate(rows, cfg, identity)
        require(stats['updates'] == 4 and all(r['independent'] and r['resting_eval'] and r['no_grad']
                and r['pseudo_bn'] == 'target_batch_no_tracking' and r['bn_names'] and not r['teacher_in_optimizer']
                for r in rows if r['event'] == 'teacher_check')
                and sum(r['event'] == 'teacher_check' for r in rows) == segments
                and sum(r['event'] == 'tail_check' and r['target_label_guard'] for r in rows) == segments,
                'Incomplete smoke audits')
        for step in (1, 2):
            folder = Path(chain[0]['root'])/'vis'/f'mix_{step}'
            require({p.stem for p in folder.glob('*.png')} == set(run_io.MIX_PANELS),
                    f'Incomplete ClassMix panels at {folder}')
        fields = {
            'batch': ('attempted_batches', 'iter', 'status', 'stems', 'target_meta', 'positions', 'crops',
                      'srcs_class', 'mixed_indices', 'classmix_sha256', 'lr', 'next_lr', 'scheduler_step',
                      'target_bn_hits', 'student_bn_hits', 'pseudo_no_grad', 'teacher_unchanged', 'bn_restored',
                      'batch_q', 'q', 'mix_attempt', 'teacher_decay', 'strong_input_verified', 'forwards', 'mix_backward',
                      'teacher_updates', 'mix_updates', 'mixed_target_pixels', 'mix_committed'),
            'checkpoint': ('iter', 'teacher_sha256', 'student_sha256', 'optimizer_sha256', 'positions', 'lr',
                           'next_lr', 'teacher_decay', 'mix_totals', 'pending_mix', 'pending_target_batches', 'stream_sha256'),
            'target_val': ('iter', 'selection_sha256', ck.METRIC, 'metrics', 'improved'),
        }
        if backbone == DINO:
            fields['batch'] += ('tile_ids', 'windows', 'srcs_hit', 'srcs_single', 'srcs_attempts', 'excluded',
                                'batch_size', 'target_batch_size', 'valid_pixels', 'losses')
            fields['checkpoint'] += ('attempted_batches', 'teacher_updates', 'mix_updates', 'selection_sha256')
            fields['target_val'] += ('attempted_batches', 'val_tiles', 'val_samples', 'val_tile_valid_pixels',
                                     'val_patch_valid_pixels', 'best')
        if 'modules' in cfg:
            fields['checkpoint'] += ('scheduler_state', 'amp_state', 'rng_sha256', 'host_rng_sha256')
            fields['batch'] += ('windows', 'tile_ids', 'student_bn_increments', 'weights_sha256', 'shared_affinity', 'support_delta_max',
                                'weight_delta_max', 'fallback_fraction', 'srcs_attempts', 'excluded', 'losses',
                                'dynamic_mix_gradient', 'evidence_mix_gradient')
            if cfg['modules']['M2']:
                require(all(ck.valid_digest(r.get('weights_sha256')) for r in rows
                            if r['event'] == 'batch' and r['mix_committed']), 'Missing mixed weights')
        evidence = {name: [{k: row.get(k) for k in keys} for row in rows if row['event'] == name]
                    for name, keys in fields.items()}
        if backbone == DINO:
            for batch in evidence['batch']:
                require(all(batch[k] is not None for k in ('stems', 'tile_ids', 'windows', 'crops', 'srcs_class',
                            'positions', 'target_meta', 'valid_pixels', 'scheduler_step'))
                        and batch['target_meta'].get('sample_id'),
                        f"{root}: missing sample or stream evidence at batch {batch['attempted_batches']}")
            # selection() validates the owner and committed file digest within each run.
            # Independent runs have different UUIDs even when the selected tensors match.
            for val in evidence['target_val']:
                val['best'] = {k: v for k, v in val['best'].items() if k != 'run_id'}
        require(len(evidence['batch']) == state['progress']['attempted_batches']
                and sum(r['mix_committed'] for r in evidence['batch']) == 4
                and all(r['mix_committed'] == (r['status'] == 'updated') for r in evidence['batch'])
                and all([r['iter'] for r in evidence[event]] == [2, 4] for event in ('target_val', 'checkpoint'))
                and all(ck.valid_digest(row[k]) for row in evidence['checkpoint']
                        for k in ('teacher_sha256', 'student_sha256', 'optimizer_sha256')), 'Incomplete smoke trace')
        totals = mecm.empty_stats(cfg['ablation'])
        commits = {r['iter']: r for r in evidence['checkpoint']}
        for r in evidence['batch']:
            if not r['mix_committed']:
                continue
            raw = {k: r['mix_attempt'][k] for k in totals}
            mecm.validate_stats(raw, 1, cfg['ablation'])
            ck.check_rates(r, cfg)
            require(r['teacher_unchanged'] and r['pseudo_no_grad'] and r['bn_restored']
                    and r['target_bn_hits'] and r['student_bn_hits'] == r['target_bn_hits'] * 2
                    and all(sorted(r['target_bn_hits']) == e['bn_names'] for e in rows if e['event'] == 'teacher_check'),
                    'Missing target BN evidence')
            require(ck.valid_digest(r['classmix_sha256']) and r['batch_q'] == raw['batch_q_sum']
                    and r['mix_attempt'] == mecm.summarize(raw, cfg['ablation']) and r['strong_input_verified']
                    and r['forwards'] == ['teacher', 'student', 'student'] and r['mix_backward']
                    and r['iter'] == totals['updates'] + 1 == r['scheduler_step'], 'Invalid ClassMix smoke step')
            mecm.accumulate(totals, raw)
            if r['iter'] in commits:
                saved = commits[r['iter']]
                require(saved['mix_totals'] == totals
                        and saved['pending_mix'] == (totals if r['iter'] == 2 else mecm.empty_stats(cfg['ablation'])),
                        f"Smoke totals or unfinished window differ at step {r['iter']}")
        return identity, evidence

    first, a = collect(direct, 1)
    second, b = collect(resumed, 2)
    if backbone == DINO:
        differences = [detail for _, detail in _smoke_diff(first, second, 'resume_identity')]
        if differences:
            raise ValueError('Smoke run identities differ:\n' + '\n'.join(differences))
        _compare_dino_smoke(a, b)
        print('DINOv2 resume verified. State digests, data order, ClassMix masks and Target Val agree.')
        return
    if first['ablation'] != 'baseline':
        for name, left, right in (('identity', first, second), ('events', a, b)):
            diff = next(_smoke_diff(left, right, name), None)
            if diff:
                raise ValueError('First resume difference: '+diff[1])
    require(first == second, 'Smoke run identities differ')
    for kind, rows in a.items():
        require(len(rows) == len(b[kind]), f'{kind} length mismatch')
        for i, (x, y) in enumerate(zip(rows, b[kind])):
            changed = [k for k in x if x[k] != y[k]]
            require(not changed, f'{kind} #{i+1} differs: {changed}')
    print('Direct and resumed smoke agree on ClassMix, batch weights, windows, states, LR and Target Val.')
