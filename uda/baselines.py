"""Explicit baseline actions. Only train launches jobs, only test opens target Test."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from uda import checkpoint as ck, diagnostics, evaluation, run_io, train_config
from uda.schedule import schedule_for
from uda.protocol import HISTORICAL_SOURCE_ITERS, REFERENCE, LOCK_VERSION, check_reference, check_output
from uda.config import (BACKBONES, COMPARISON_TASKS, DINO, DINO_NAME, FORMAL_ITERS, HIERA, MODES,
                        PROJECT, SELECTION, check_run_path, list_configs, require)
from uda.models import DINO_FILES, model_config
from uda.protocol import (batch_dir, fresh_dir, GROUPS, best_path, check_matrix, child, digest, key,
                          load_lock, read, result_dir, safe_output, table, validate_registration, write_text)
from utils.logging_utils import timestamp, write_json


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                  epilog='15K pairs in order A1, A3, A4, C1, C2, C3. '
                                         'Hiera runs pairs, DINOv2 runs all UDA then all Source Only. '
                                         'Use train --plan to preview commands.')
    cli.add_argument('action', choices=('plan', 'train', 'diagnose', 'verify-source', 'verify-resume',
                                        'val-history', 'lock', 'test', 'summarize', 'freeze'))
    cli.add_argument('--from', dest='start', type=int, default=1, help='first job (1–12, subgroup 1–6)')
    cli.add_argument('--to', dest='end', type=int, help='last job (1–12, subgroup 1–6)')
    cli.add_argument('--historical', action='store_true', help='verify-source only, audit the original 10K archive')
    cli.add_argument('--direct-run')
    cli.add_argument('--resumed-run')
    view = cli.add_argument_group('val-history (read one training run without a protocol or GPU)')
    view.add_argument('--run-dir', help='required for val-history, exact training work_dir')
    view.add_argument('--out-dir', help='optional new or empty directory outside the run and its parents')
    view.add_argument('--full', action='store_true', help='also export high-precision details with --out-dir')
    cli.add_argument('--group', choices=tuple(GROUPS), default='comparison', help='default: comparison')
    cli.add_argument('--seed', type=int, default=2026)
    cli.add_argument('--backbone', choices=BACKBONES, default=HIERA, action=train_config._MethodOption)
    for opt in ('protocol-dir', 'datasets-root', 'run-map', 'write-run-map', 'revision-note'):
        cli.add_argument('--'+opt)
    cli.add_argument('--num-workers', type=int, help='locked test only')
    cli.add_argument('--preds-in-run', action='store_true',
                     help='Plan or lock Target Test outputs under each training run in preds/')
    for flag in ('plan', 'export-patches', 'plots', 'export-val-history', 'test-informed-design'):
        cli.add_argument('--'+flag, action='store_true')
    return cli


def arguments(args, task, mode, seed):
    cmd = [task['config'], '--mode', mode, '--seed', str(seed), '--max-iters', str(FORMAL_ITERS)]
    if mode == 'source_only':
        cmd.append('--warm-source')
    if args.backbone == DINO:
        weights = model_config(DINO)['pretrained_checkpoint']
        cmd.extend(['--backbone', DINO, '--dinov2-checkpoint', weights,
                    '--datasets-root', args.datasets_root or task['datasets_root']])
    elif args.datasets_root:
        cmd.extend(['--datasets-root', args.datasets_root])
    return cmd


def make_matrix(args, seeds):
    training, evaluations, paths = {}, {}, {}
    available = {t['task_id']: t for t in list_configs()}
    require(set(COMPARISON_TASKS) <= available.keys(), 'Missing comparison direction')
    for seed in seeds:
        for tid in COMPARISON_TASKS:
            task = available[tid]
            if task['group'] not in GROUPS[args.group]:
                continue
            for mode in MODES:
                cmd = arguments(args, task, mode, seed)
                _, cfg = train_config.resolve(train_config.parser().parse_args(cmd))
                name = key(tid, mode, seed)
                evaluations[name] = name
                paths[name] = str(result_dir(args.protocol_dir, cfg).as_posix())
                training[name] = dict(config=task['config'], settings=cfg, run_dir=cfg['work_dir'],
                                      action='train', command=cmd)
    extra = {}
    if args.backbone == DINO:
        extra['backbone'] = DINO
        # Keep the historical Python order for Hiera. DINOv2 matches the numbered shell jobs.
        training = dict(sorted(training.items(), key=lambda item: item[1]['settings']['mode'] != 'uda'))
    return dict(**extra, group=args.group, seeds=seeds, result_layout='flat', protocol=train_config.UDA_VERSION, training=training,
                datasets_root=cfg['datasets_root'], evaluations=evaluations, result_paths=paths,
                max_iters=FORMAL_ITERS, train_count=len(training), reuse_count=0,
                evaluation_count=len(evaluations), pairs=len(evaluations)//2)


def historical_sources(matrix):
    """Build read-only audit inputs, isolated from training and registration."""
    require(matrix.get('backbone', HIERA) == HIERA, 'Historical runs are Hiera only')
    jobs = {}
    for name, job in matrix['training'].items():
        cfg = job['settings']
        if cfg['mode'] != 'source_only':
            continue
        path = Path(cfg['work_dir']).parent / (cfg['name'] + '_source_only')
        legacy = dict(cfg, work_dir=path.as_posix(), runner=dict(cfg['runner'], max_iters=HISTORICAL_SOURCE_ITERS),
                      lr_scheduler=schedule_for(HISTORICAL_SOURCE_ITERS, False))
        for field in ('recipe_sha256', 'ablation', 'initial_update_lr'):
            legacy.pop(field)
        legacy.pop('experiment_id')
        jobs[name] = dict(settings=legacy, run_dir=legacy['work_dir'], action='audit',
                          candidates=[legacy['work_dir'], (path.parent.parent / path.name).as_posix()])
    return dict(training=jobs, datasets_root=matrix['datasets_root'], pairs=matrix['pairs'])


def apply_map(matrix, mapping, *, preview=False):
    require(isinstance(mapping, dict) and set(mapping) <= matrix['training'].keys(), 'Unknown run-map keys')
    for name, path in mapping.items():
        require(isinstance(path, str) and train_config._path(path).is_absolute()
                and (preview or Path(path).is_absolute()),
                f'{name}: expected an absolute run directory')
        job = matrix['training'][name]
        check_run_path(train_config._path(path), job['settings'])
        job['run_dir'] = path
        if job['action'] == 'audit':
            job['candidates'] = [path]
    paths = [train_config._path(path) if preview else Path(path).resolve() for t in matrix['training'].values()
             for path in t.get('candidates', [t['run_dir']])]
    require(len(paths) == len(set(paths)) and not any(parent in paths for p in paths for parent in p.parents),
            f'Duplicate or nested training directories: {paths}')


def hashes(backbone=HIERA):
    paths = ['SAM2UNet.py', 'tools/train.py', 'tools/test.py', 'tools/run_uda_baselines.py',
             'tools/prepare_vaihingen.py', 'utils/logging_utils.py',
             'datasets/rs_dataset.py', 'datasets/rs_views.py', 'datasets/transforms.py', 'datasets/uda_dataset.py',
             'utils/metrics.py', 'utils/inference.py', 'utils/losses.py', 'utils/checkpoint.py', 'utils/confusion_plot.py',
             'configs/models/sam2_unet_hiera_large.json', 'configs/_base_/uda/uda.py',
             'configs/_base_/schedules/adamw_cosine_iter.py']
    for pattern in ('uda/*.py', 'configs/sam2_unet/*_sam2_unet.py', 'configs/_base_/datasets/uda_*.py',
                    'configs/datasets/*.json'):
        paths.extend(p.relative_to(PROJECT).as_posix() for p in sorted(PROJECT.glob(pattern)))
    if backbone == DINO:
        paths.remove('configs/models/sam2_unet_hiera_large.json')
        paths.extend((*DINO_FILES, 'sam2/__init__.py', 'sam2/build_sam.py', 'sam2_configs/__init__.py',
                      'scripts/train_baselines_dinov2.sh', 'scripts/smoke_baselines_dinov2.sh'))
    return {name: ck.file_digest(PROJECT/name) for name in paths}


def check_evidence(lock):
    check_matrix(lock)
    for name, record in lock['runs'].items():
        for segment in record['chain']:
            for rel, expected in segment['evidence'].items():
                path = child(segment['root'], rel)
                require(ck.file_digest(path) == expected, f'{name}: training evidence changed: {path}')
        root = Path(record['run_dir'])
        require(ck.file_digest(best_path(root, record['best'])) == record['sha256'], f'{name}: changed best')
        state = read(root/'run_state.json')
        require(state['status'] == 'completed' and state['best'] == record['best']
                and state['run_id'] == record['final_run_id'], f'{name}: wrong final run')


def jobs(matrix, start=1, end=None):
    entries = [v for v in matrix['training'].values() if v['action'] == 'train']
    end = len(entries) if end is None else end
    require(1 <= start <= end <= len(entries), f'Expected 1 <= from <= to <= {len(entries)}')
    selected = []
    for i, job in enumerate(entries, 1):
        if not start <= i <= end:
            continue
        cfg = job['settings']
        require(cfg['mode'] in MODES and cfg['task_id'] in COMPARISON_TASKS
                and cfg['runner']['max_iters'] == FORMAL_ITERS, 'Expected a 15K comparison job')
        cmd = ['python', '-u', 'tools/train.py', *job['command'], '--work-dir', job['run_dir']]
        _, actual = train_config.resolve(train_config.parser().parse_args(cmd[3:]))
        require(actual == dict(cfg, work_dir=Path(job['run_dir']).as_posix()), 'Command differs from plan')
        tag = f"[{i}/{len(entries)}] {cfg['experiment_id']} {cfg['name_dataset']}"
        selected.append((tag, cmd, job['run_dir']))
    return selected


def training(matrix, start=1, end=None, *, preview=False):
    selected = jobs(matrix, start, end)
    if not preview:
        apply_map(matrix, {})
        if matrix.get('backbone') == DINO:
            weights = Path(next(iter(matrix['training'].values()))['settings']['dinov2_checkpoint'])
            require(weights.is_file() and not weights.is_symlink() and weights.stat().st_size > 0,
                    f'Missing, linked or empty DINOv2 weights: {weights}')
            with weights.open('rb') as stream:
                require(stream.read(1), f'Unreadable DINOv2 weights: {weights}')
        for tag, _, path in selected:
            try:
                check_output(path)
                safe_output(path, matrix['datasets_root'])
                if matrix.get('backbone') == DINO:
                    for parent in Path(path).parents:
                        require(not parent.exists() or parent.is_dir(), f'Not a directory: {parent}')
            except (ValueError, OSError) as exc:
                raise ValueError(f'{tag} {path}: {exc}') from exc
    for tag, cmd, path in selected:
        print(tag, shlex.join(cmd), flush=True)
        if not preview:
            try:
                subprocess.run(cmd, cwd=PROJECT, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(f'{tag} failed in {path}: {exc}') from exc


def source_path(job):
    paths = [Path(p) for p in job['candidates']]
    found = [p for p in paths if p.exists() or p.is_symlink()]
    require(len(found) == 1 and found[0].is_dir() and not found[0].is_symlink(),
            f"Expected exactly one historical directory, candidates={paths}, found={found}. "
            "Use --run-map FILE.json to specify the original run.")
    return found[0]


def verified(job):
    historical = job['action'] == 'audit'
    path = source_path(job) if historical else Path(job['run_dir'])
    job['run_dir'] = str(path)
    require(path.is_dir(), f'Missing run: {path}')
    state = read(path/'run_state.json')
    require(state.get('mode', 'source_only') == job['settings']['mode'], f'{path}: method mismatch')
    if historical:
        expected = read(REFERENCE)[job['settings']['task_id']]
        require(state['run_id'] == expected['run_id'], f'{path}: unexpected historical run_id')
        log, events = run_io.logs(state)
        files = [log, events, expected['best_file']]
        if 'layout' in state:
            files.append('config.json')
        missing = [str(path/f) for f in files if not (path/f).is_file()]
        require(not missing, f'Missing evidence: {missing}')
    record = diagnostics.inspect(path, job['settings'], formal=True)
    if historical:
        check_reference(record)
    return record


def historical_log(job):
    """An exact original log can support display only, never registration or testing."""
    try:
        ref = read(REFERENCE)[job['settings']['task_id']]
        path = child(source_path(job), ref['log'])
        rows = diagnostics.log_rows(path)
        require(rows and all(row['mode'] == 'source_only' and row['run_id'] == ref['run_id']
                             and row['direction'] == ref['direction'] for row in rows), 'Unexpected log owner')
        vals = run_io.committed_vals(rows, mode='source_only')
        chosen = max(vals, key=lambda row: row[ck.METRIC])
        require(chosen['iter'] == ref['best_iter'] and chosen[ck.METRIC] == ref['val_tile_mIoU']
                and chosen['selection_sha256'] == ref['selection_sha256'], 'Unexpected historical validation')
        return dict(source=str(path), status='log_only', split='target_val', best_iter=chosen['iter'],
                    mIoU=chosen[ck.METRIC], eligible=False)
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        return None


def verify_source(root, matrix):
    historical = all(job['action'] == 'audit' for job in matrix['training'].values())
    out = fresh_dir(root, 'historical_source_audit' if historical else 'source_audit')
    records, errors = {}, {}
    for name, job in matrix['training'].items():
        if job['settings']['mode'] != 'source_only':
            continue
        try:
            records[name] = verified(job)
            print(name, 'verified', job['run_dir'], flush=True)
        except Exception as exc:
            errors[name] = dict(candidates=job.get('candidates', [job['run_dir']]), reason=str(exc))
            if historical:
                errors[name]['history'] = historical_log(job)
            print(name, errors[name], file=sys.stderr)
    out.mkdir(parents=True)
    write_json(out/'source_audit.json', dict(verified=records, errors=errors, split='target_val'))
    if historical:
        print('训练日程不匹配，只作整体方案参照')
    print('Source audit', out)
    require(not errors and len(records) == matrix['pairs'],
            'Source audit incomplete. Check the listed paths or supply --run-map FILE.json.')


def val_pairs(out, matrix, records):
    pairs = []
    for name, job in matrix['training'].items():
        if job['settings']['mode'] != 'source_only':
            continue
        cfg = job['settings']
        tid = cfg['task_id']
        row = dict(task=tid, direction=cfg['name_dataset'], seed=cfg['seed'], max_iters=FORMAL_ITERS, split='target_val',
                   selection='Target Val labels select the student')
        for mode in MODES:
            run = records.get(key(tid, mode, cfg['seed']))
            if run:
                row[mode+'_mIoU'] = run['best']['score']
                row[mode+'_best_iter'] = run['best']['iter']
                row[mode+'_path'] = run['run_dir']
                row[mode+'_run_id'] = run['best']['run_id']
                for label, iou in zip(cfg['classes'], run['diagnostic']['best_class_iou']):
                    row[mode+'_'+label+'_IoU'] = iou
        if all(m+'_mIoU' in row for m in MODES):
            a, b = (records[key(tid, m, cfg['seed'])] for m in MODES)
            require(a['source_identity'] == b['source_identity'] and a['selection_identity'] == b['selection_identity'],
                    f'{tid}: incompatible training or validation identities')
            row['delta_mIoU_pp'] = 100*(row['uda_mIoU']-row['source_only_mIoU'])
        pairs.append(row)
    table(out/'target_val_pairs.csv', pairs)


def diagnose(root, matrix, *, plots=False, export_val_history=False):
    from uda.reports import diagnostic_plots

    out = fresh_dir(root, 'diagnostics')
    out.mkdir(parents=True)
    reports, curves, records = [], {}, {}
    for name, job in matrix['training'].items():
        run = Path(job['run_dir'])
        row = dict(name=name, action=job['action'], run_dir=str(run))
        try:
            record = verified(job)
            records[name] = record
            run = Path(record['run_dir'])
            csv = out/(name.replace('/', '_')+'_val_history.csv') if export_val_history else None
            if plots or csv:
                _, curves[name], _ = diagnostics.inspect(run, job['settings'], export_csv=csv)
            row.update(record['diagnostic'], status='verified', run_dir=str(run))
        except Exception as error:
            row.update(status='incomplete', error=str(error))
        reports.append(row)
        print(name, row['status'], row.get('error', ''), *row.get('warnings', []))
    write_json(out/'diagnostics.json', dict(runs=reports, curves=curves, sources=matrix['evaluations'],
               unknown_reason='Unavailable in original log, no valid denominator, or not applicable to this method'))
    table(out/'training_diagnostics.csv', reports)
    resources(out, reports)
    if plots:
        diagnostic_plots(out, curves, matrix)
    print('Diagnostics:', out)
    val_pairs(out, matrix, records)
    require(len(records) == matrix['evaluation_count'], 'Incomplete evidence, see diagnostics')
    if matrix['group'] == 'comparison':
        check_matrix(dict(version=LOCK_VERSION, rules=dict(selection=SELECTION, split='target_test'),
                          matrix=matrix, runs=records), require_positive=False)


def resources(out, reports):
    fields = ('name', 'experiment_id', 'max_iters', 'status', 'total_parameters', 'trainable_parameters', 'gpu_name', 'source_samples',
              'target_samples', 'iter', 'attempted_batches', 'train_window_s', 'wall_span_s', 'data_wait_s',
              'source_samples_per_s', 'val_s', 'peak_allocated_mib', 'peak_reserved_mib',
              'val_peak_allocated_mib', 'val_peak_reserved_mib')
    if any(r.get('backbone') == DINO for r in reports):
        fields += ('backbone', 'attention', 'active_trainable_parameters')
    table(out/'training_resources.csv', [{k: row.get(k) for k in fields} for row in reports])


def lock_runs(root, matrix, args):
    records = {}
    for name, job in matrix['training'].items():
        try:
            record = verified(job)
        except Exception as exc:
            raise ValueError(f"{name} {job['run_dir']}: {exc}") from exc
        records[name] = record
        print('Checked', name, record['best']['path'], flush=True)
    require(len({r['final_run_id'] for r in records.values()}) == len(records), 'Duplicate training run')
    rule = dict(split='target_test', labels='Target Val for student selection, Target Test for final evaluation only', ignore=255, undefined='null, omit in mean',
                merge='whole / FP32 main logits / coverage mean / argmax', selection=SELECTION,
                relocation='Only dataset mount prefix may change. Preserve relative paths and byte identity.')
    rule['uda'] = 'Teacher uses target-batch BN for pseudo labels. Positive target weight required by best step.'
    rule['lr_scheduler'] = schedule_for(FORMAL_ITERS, True)
    data = dict(version=LOCK_VERSION, status='locked', created=timestamp(), matrix=matrix, runs=records, rules=rule,
                test_informed_design=args.test_informed_design, revision_note=args.revision_note,
                code_sha256=hashes(args.backbone))
    data['not_verified'] = validate_registration(data)
    data['protocol_id'] = digest(data)
    lock = child(root, 'protocol.lock.json')
    require(not any((root/p).exists() for p in ('protocol.lock.json', 'protocol.sha256.json', 'protocol.md', 'target_val_pairs.csv')),
            'Protocol exists. Use a new --protocol-dir and --revision-note.')
    val_pairs(root, matrix, records)
    write_text(root/'protocol.md', describe(data))
    write_json(lock, data)
    write_json(root/'protocol.sha256.json', dict(sha256=ck.file_digest(lock)))
    print('Locked', lock)


def describe(lock):
    m = lock['matrix']
    lines = ['# UDA 基线协议', '', f"协议 {lock['protocol_id']}，组别 {m['group']}，种子 {m['seeds']}。",
             f"独立训练 {m['train_count']} 项，每项 {m['max_iters']} 次成功更新，共 {m['pairs']} 对。", '',
             '只按独立目标 Val 全图 mIoU 严格提升选学生。目标 Test 独立报告。主头 FP32 logits 按覆盖均值融合，忽略 255，缺类不计均值。',
             '只允许重定位数据挂载前缀。实际配置、类别和摘要见 protocol.lock.json。',
             '两组共享线性预热与全局余弦日程，教师伪标签分支采用目标批次 BN。',
             'UDA 最佳步及以前须有正权重目标监督。表中记录截至最佳步及全程的正权重更新次数。',
             f"尚未核实的光谱对照 {lock['not_verified']}。",
             '已披露目标测试参与设计。' if lock.get('test_informed_design') else '',
             lock.get('revision_note') or '', '', '|评价|训练来源|最佳步|最佳来源|目标贡献步|Target Val mIoU|SHA-256|',
             '|---|---|---:|---|---|---:|---|']
    for name, origin in m['evaluations'].items():
        r = lock['runs'][origin]
        d = r['diagnostic']
        counts = (f"{d['best_positive_target_updates']}/{d['positive_target_updates']}"
                  if r['mode'] == 'uda' else '—')
        lines.append(f"|{name}|{origin}|{r['best']['iter']}|{r['best']['run_id']}|{counts}|{r['best']['score']}|{r['sha256']}|")
    return '\n'.join(lines)+'\n'


def evaluate_all(path, lock, args):
    check_evidence(lock)
    for name in lock['matrix']['evaluations']:
        tid, mode, seed = name.split('/')
        if args.group != 'comparison' and lock['matrix']['training'][name]['settings']['group'] not in GROUPS[args.group]:
            continue
        config = lock['matrix']['training'][name]['config']
        cli = [config, '--mode', mode, '--seed', seed[5:], '--manifest', str(path), '--split', 'target_test']
        if args.backbone == DINO:
            cli.extend(['--backbone', DINO])
        for k in ('datasets_root', 'num_workers'):
            if getattr(args, k) is not None:
                cli.extend(['--'+k.replace('_', '-'), getattr(args, k)])
        if args.export_patches:
            cli.append('--export-patches')
        evaluation.run(evaluation.parser().parse_args(cli), restart=True)


def val_history(root, out_dir=None, full=False):
    notes = []
    rows, state, cfg, identity, chain = diagnostics.history(root, snapshot_notes=notes)
    legacy = cfg['selection'] != SELECTION
    kind = 'source_val' if legacy else 'target_val'
    if legacy:
        notes.append('Legacy Source Val only. Ineligible for Target Val selection, resume or lock.')
    records = run_io.committed_vals(rows, mode=cfg['mode'], legacy=legacy)
    if records and not legacy:
        diagnostics.selection(rows, records[-1]['best'], identity['selection_identity'])
    steps = {v['iter'] for v in records}
    for row in rows:
        if row['event'] == kind and row['iter'] not in steps:
            notes.append(f"Uncommitted {kind} at {row['iter']} excluded (no matching checkpoint)")
    limit = cfg['runner']['max_iters']
    end = limit if state['status'] == 'completed' else rows[-1]['iter']
    interval = cfg['evaluation']['interval']
    expected = set(range(interval, end+1, interval))
    if end == limit:
        expected.add(limit)
    missing = expected - steps
    if missing:
        notes.append(f'Missing committed {kind} steps: {sorted(missing)}')
    for note in notes:
        print('Warning:', note, file=sys.stderr)
    if not records:
        print(f'No committed {kind} records. No files written.')
        return

    table_text = run_io.history_table(records, cfg)
    print(table_text, run_io.validation_block(records[-1], cfg), sep='\n\n')
    if out_dir is None:
        return
    out = safe_output(out_dir, *(segment['root'] for segment in chain))
    require(not out.exists() or out.is_dir() and not any(out.iterdir()), f'Expected an empty export directory: {out}')
    blocks = [run_io.validation_block(v, cfg) for v in records]
    out.mkdir(parents=True, exist_ok=True)
    with (out/'val_history.log').open('x', encoding='utf-8') as stream:
        for note in notes:
            print('Warning:', note, file=stream)
        print(table_text, *blocks, sep='\n\n', file=stream)
    run_io.write_history(out/'val_history.csv', records, cfg, compact=True)
    if full:
        run_io.write_history(out/'val_history_full.csv', records, cfg)
    print('Exported', kind, 'history to', out)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    require(not args.historical or args.backbone == HIERA, 'No historical DINOv2 reuse')
    require(not args.historical or (args.action == 'verify-source' and not args.plan),
            '--historical is only for read-only verify-source audits')
    if args.action == 'val-history':
        if not args.run_dir or args.full and args.out_dir is None:
            cli.error('val-history requires --run-dir and --full requires --out-dir')
        if any(v != cli.get_default(k) for k, v in vars(args).items()
               if k not in ('action', 'run_dir', 'out_dir', 'full')):
            cli.error('val-history only accepts --run-dir, --out-dir and --full')
        try:
            return val_history(args.run_dir, args.out_dir, args.full)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            cli.error(f'Cannot read or export validation history: {exc}')
    if args.action == 'verify-resume':
        require(args.direct_run and args.resumed_run, 'Specify --direct-run and --resumed-run')
        return diagnostics.verify_resume(args.direct_run, args.resumed_run, args.backbone)
    require(not (args.direct_run or args.resumed_run or args.run_dir or args.out_dir or args.full),
            'Inapplicable run options')
    seeds = [args.seed]
    action = 'plan' if args.plan else args.action
    require(args.action == 'train' or (args.start == 1 and args.end is None), 'Ranges apply to train only')
    require(args.seed == 2026 or args.action == 'train', 'The registered comparison requires seed 2026')
    group = 'comparison' if args.action == 'test' else args.group
    args.protocol_dir = args.protocol_dir or batch_dir(group, seeds, args.backbone).as_posix()
    require((DINO_NAME in train_config._path(args.protocol_dir).parts) == (args.backbone == DINO),
            f'Protocol directory must match {args.backbone}')
    require(not (args.plots or args.export_val_history) or action in ('diagnose', 'plan'), 'Diagnostic options only')
    require(not args.write_run_map or action == 'plan' and not args.plan and not args.run_map,
            'Use plan --write-run-map FILE explicitly, without --plan or --run-map')
    require(not args.export_patches or action in ('test', 'plan'), 'Patch export is a test option')
    require(not args.preds_in_run or action in ('lock', 'plan'), 'Set --preds-in-run when locking the comparison')
    if action in ('plan', 'train', 'diagnose', 'verify-source', 'lock'):
        require(args.num_workers is None or args.action == 'test', 'Comparison uses the fixed student recipe')
        matrix = make_matrix(args, seeds)
        if args.historical:
            matrix = historical_sources(matrix)
        if args.run_map:
            apply_map(matrix, read(args.run_map), preview=action == 'plan')
        if args.preds_in_run:
            matrix['result_layout'] = 'run_preds'
            matrix['result_paths'] = {
                name: result_dir(args.protocol_dir, job['settings'], matrix=matrix).as_posix()
                for name, job in matrix['training'].items()
            }
        if args.action == 'train':
            require(not args.write_run_map and not args.export_patches and not args.plots
                    and not args.export_val_history, 'Training options only')
            return training(matrix, args.start, args.end, preview=args.plan)
        if action == 'plan':
            if args.write_run_map:
                path = safe_output(args.write_run_map, matrix['datasets_root'], list_configs()[0]['datasets_root'])
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('x', encoding='utf-8') as stream:
                    json.dump({k: t['run_dir'] for k, t in matrix['training'].items()}, stream, indent=2)
            print(json.dumps(dict(status='planned', runtime_checked=False, **matrix), allow_nan=False))
            return
        mounts = {Path(v).resolve() for v in (matrix['datasets_root'], list_configs()[0]['datasets_root'])}
        root = safe_output(args.protocol_dir, *mounts)
        require(not (root/'frozen').exists(), 'Frozen protocol is read-only')
        require(action != 'lock' or args.group == 'comparison', 'Only the complete comparison can be locked')
        require(not (root/'training_plan.json').exists() and not (root/'registered').exists(),
                f'Old registration directory: {root}. {train_config.INCOMPATIBLE}')
        apply_map(matrix, {})
        for job in matrix['training'].values():
            for candidate in job.get('candidates', [job['run_dir']]):
                safe_output(root, candidate)
            run = Path(job['run_dir']).resolve()
            require(not mounts.intersection((run, *run.parents)), f'Run overlaps data: {run}')
        root.mkdir(parents=True, exist_ok=True)
        if action == 'verify-source':
            return verify_source(root, matrix)
        if action == 'diagnose':
            return diagnose(root, matrix, plots=args.plots, export_val_history=args.export_val_history)
        require(not (root/'protocol.lock.json').exists(), 'Protocol already locked')
        return lock_runs(root, matrix, args)
    require(not args.run_map and (action == 'test' or args.num_workers is None),
            'Locked actions use the registered configuration')
    root = safe_output(args.protocol_dir, list_configs()[0]['datasets_root'], args.datasets_root)
    path = child(root, 'protocol.lock.json')
    lock = load_lock(path)
    require(lock['matrix'].get('backbone', HIERA) == args.backbone, 'Wrong locked backbone')
    require(lock['matrix']['group'] == group and lock['matrix']['seeds'] == seeds, 'Wrong group or seeds')
    require(not (root/'frozen').exists(), 'Frozen protocol is read-only')
    if action == 'test':
        return evaluate_all(path, lock, args)
    from uda.reports import summarize
    summarize(root, lock, freeze=action == 'freeze', disclosed=args.test_informed_design)


if __name__ == '__main__':
    main()
