"""Explicit baseline actions. Only train launches jobs, only test opens target Test."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from uda import checkpoint as ck, diagnostics, evaluation, run_io, train_config
from uda.comparison import recover_space
from uda.config import MODES, PROJECT, SELECTION, list_configs, require
from uda.protocol import (batch_dir, fresh_dir, GROUPS, best_path, check_matrix, child, digest, key,
                          load_lock, read, result_dir, safe_output, table, validate_registration, write_text)
from utils.logging_utils import timestamp, write_json


COMMON = ('precision', 'source_batch_size', 'num_workers', 'max_iters', 'val_interval',
          'checkpoint_interval', 'log_interval', 'hiera_checkpoint')
METHOD = ('target_batch_size', 'ema_alpha_max', 'pseudo_threshold', 'lambda_target')


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('action', choices=('plan', 'train', 'diagnose', 'val-history', 'lock', 'test', 'summarize', 'freeze'))
    view = cli.add_argument_group('val-history (read one training run without a protocol or GPU)')
    view.add_argument('--run-dir', help='required for val-history, exact training work_dir')
    view.add_argument('--out-dir', help='optional new or empty directory outside the run and its parents')
    view.add_argument('--full', action='store_true', help='also export high-precision details with --out-dir')
    cli.add_argument('--group', choices=tuple(GROUPS), default='all')
    cli.add_argument('--seed', type=int, nargs='+', action='append')
    for opt in ('protocol-dir', 'datasets-root', 'run-map', 'write-run-map', 'revision-note'):
        cli.add_argument('--'+opt)
    for opt in (*COMMON, *METHOD):
        cli.add_argument('--'+opt.replace('_', '-'))
    for flag in ('plan', 'all-directions', 'export-patches', 'plots', 'export-val-history', 'test-informed-design'):
        cli.add_argument('--'+flag, action='store_true')
    return cli


def arguments(args, task, mode, seed):
    cmd = [task['config'], '--mode', mode, '--seed', str(seed)]
    for field in ('datasets_root', *COMMON, *(METHOD if mode == 'ema' else ())):
        value = getattr(args, field)
        if value is not None:
            cmd.extend(['--'+field.replace('_', '-'), value])
    return cmd


def make_matrix(args, seeds):
    training, evaluations, paths = {}, {}, {}
    tasks = list_configs()
    require({t['task_id'] for t in tasks} == {c+str(i) for c in 'AC' for i in range(1, 5)}, 'Unexpected tasks')
    for seed in seeds:
        for task in tasks:
            if task['group'] not in GROUPS[args.group]:
                continue
            for mode in MODES:
                cmd = arguments(args, task, mode, seed)
                _, cfg = train_config.resolve(train_config.parser().parse_args(cmd))
                tid = task['task_id']
                name = key(tid, mode, seed)
                evaluations[name] = name
                paths[name] = str(result_dir(args.protocol_dir, cfg).as_posix())
                training[name] = dict(config=task['config'], command=cmd, settings=cfg, run_dir=cfg['work_dir'])
    return dict(group=args.group, seeds=seeds, result_layout="flat", all_directions=True, training=training,
                datasets_root=cfg['datasets_root'], evaluations=evaluations, result_paths=paths,
                train_count=len(training), evaluation_count=len(evaluations), pairs=len(evaluations)//2)


def apply_map(matrix, mapping):
    require(isinstance(mapping, dict) and set(mapping) <= matrix['training'].keys(), 'Unknown run-map keys')
    for name, path in mapping.items():
        require(isinstance(path, str) and Path(path).is_absolute() and '..' not in Path(path).parts,
                f'{name}: expected an absolute run directory')
        matrix['training'][name]['run_dir'] = path
    paths = [Path(t['run_dir']).resolve() for t in matrix['training'].values()]
    require(len(paths) == len(set(paths)) and not any(parent in paths for p in paths for parent in p.parents),
            'Duplicate or nested training directories')


def hashes():
    paths = ['SAM2UNet.py', 'tools/train.py', 'tools/test.py', 'tools/run_uda_baselines.py',
             'tools/prepare_vaihingen.py', 'utils/logging_utils.py',
             'datasets/rs_dataset.py', 'datasets/rs_views.py', 'datasets/transforms.py', 'datasets/uda_dataset.py',
             'utils/metrics.py', 'utils/inference.py', 'utils/losses.py', 'utils/checkpoint.py', 'utils/confusion_plot.py',
             'configs/models/sam2_unet_hiera_large.json', 'configs/_base_/uda/ema.py',
             'configs/_base_/schedules/adamw_cosine_iter.py']
    for pattern in ('uda/*.py', 'configs/sam2_unet/*_sam2_unet.py', 'configs/_base_/datasets/uda_*.py',
                    'configs/datasets/*.json'):
        paths.extend(p.relative_to(PROJECT).as_posix() for p in sorted(PROJECT.glob(pattern)))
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


def training(root, matrix):
    registry = child(root, 'training_plan.json')
    if not registry.exists():
        write_json(registry, matrix)
    for name, job in matrix['training'].items():
        run = Path(job['run_dir'])
        location = child(root, 'registered/'+name+'.json')
        if location.exists():
            require(run.is_dir() and run.resolve() == Path(read(location)['run_dir']),
                    f'{name}: registered run missing or redirected. Use a new protocol directory.')
        if run.exists():
            require((run/'run_state.json').is_file() and read(run/'run_state.json')['status'] == 'completed',
                    f'{run} is occupied. Resume tools/train.py with --resume-from {run}/latest.pth '
                    f'--work-dir NEW, then set {name} in --run-map.')
        else:
            safe_output(run, matrix['datasets_root'], root)
            cmd = [sys.executable, 'tools/train.py', *job['command'], '--work-dir', str(run)]
            print('Training', name, run, flush=True)
            subprocess.run(cmd, cwd=PROJECT, check=True)
        evidence = diagnostics.inspect(run, job['settings'], formal=True)
        location.parent.mkdir(parents=True, exist_ok=True)
        if location.exists():
            require(read(location) == evidence, f'{name}: conflicting completed registration')
        else:
            write_json(location, evidence)
        print('Registered', name, run)


def diagnose(root, matrix, *, plots=False, export_val_history=False):
    from uda.reports import diagnostic_plots

    out = fresh_dir(root, 'diagnostics')
    out.mkdir(parents=True)
    reports, curves = [], {}
    for name, job in matrix['training'].items():
        run = Path(job['run_dir'])
        row = dict(name=name, run_dir=str(run))
        try:
            if not run.exists():
                row.update(status='missing')
            else:
                csv = out/(name.replace('/', '_')+'_val_history.csv') if export_val_history else None
                data, lines, status = diagnostics.inspect(run, job['settings'], export_csv=csv)
                row.update(data, status=status)
                curves[name] = lines
        except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
            row.update(status='incomplete', error=str(error))
        reports.append(row)
        print(name, row['status'], row.get('error', ''))
        if job['settings']['mode'] == 'ema' and row.get('best_effective_ema') is not True:
            print(f"  best={row.get('best_run_id')} iter={row.get('best_iter')} "
                  f"target_updates(best/final)={row.get('best_target_updates')}/{row.get('target_updates')} "
                  f"{row.get('best_ema_reason', 'unknown')}. Check original events and parent chain before lock.")
    write_json(out/'diagnostics.json', dict(runs=reports, curves=curves, sources=matrix['evaluations'],
               unknown_reason='Unavailable in original log, no valid denominator, or not applicable to this method'))
    table(out/'training_diagnostics.csv', reports)
    resources(out, reports)
    if plots:
        diagnostic_plots(out, curves, matrix)
    print('Diagnostics:', out)


def resources(out, reports):
    fields = ('name', 'status', 'total_parameters', 'trainable_parameters', 'gpu_name', 'source_samples',
              'target_samples', 'iter', 'attempted_batches', 'train_window_s', 'wall_span_s', 'data_wait_s',
              'source_samples_per_s', 'val_s', 'peak_allocated_mib', 'peak_reserved_mib',
              'val_peak_allocated_mib', 'val_peak_reserved_mib')
    table(out/'training_resources.csv', [{k: row.get(k) for k in fields} for row in reports])


def lock_runs(root, matrix, args):
    records = {}
    for name, job in matrix['training'].items():
        record = diagnostics.inspect(job['run_dir'], job['settings'], formal=True)
        registration = child(root, 'registered/'+name+'.json')
        if registration.exists():
            require(record == read(registration), f'{name}: registration mismatch')
        recover_space(record, job['settings'])
        records[name] = record
        print('Checked', name, record['best']['path'], flush=True)
    require(len({r['final_run_id'] for r in records.values()}) == len(records), 'Duplicate training run')
    rule = dict(split='target_test', labels='Target Val for student selection, Target Test for final evaluation only', ignore=255, undefined='null, omit in mean',
                merge='whole / FP32 main logits / coverage mean / argmax', selection=SELECTION,
                relocation='Only dataset mount prefix may change. Preserve relative paths and byte identity.')
    rule['ema'] = 'lambda_target > 0 and committed target_updates > 0 at strict Target Val best'
    data = dict(version=3, status='locked', created=timestamp(), matrix=matrix, runs=records, rules=rule,
                test_informed_design=args.test_informed_design, revision_note=args.revision_note, code_sha256=hashes())
    data['not_verified'] = validate_registration(data)
    if data['not_verified']:
        print('Incomplete spectral evidence. Freeze blocked:', data['not_verified'])
    data['protocol_id'] = digest(data)
    lock = child(root, 'protocol.lock.json')
    require(not any((root/p).exists() for p in ('protocol.lock.json', 'protocol.sha256.json', 'protocol.md')),
            'Protocol exists. Use a new --protocol-dir and --revision-note.')
    write_text(root/'protocol.md', describe(data))
    write_json(lock, data)
    write_json(root/'protocol.sha256.json', dict(sha256=ck.file_digest(lock)))
    print('Locked', lock)


def describe(lock):
    m = lock['matrix']
    lines = ['# UDA 基线协议', '', f"协议 {lock['protocol_id']}，组别 {m['group']}，种子 {m['seeds']}。",
             f"登记 {len(lock['runs'])} 次训练，{len(m['evaluations'])} 项目标 Test。", '',
             '只按独立目标 Val 全图 mIoU 严格提升选学生。目标 Test 独立报告。主头 FP32 logits 按覆盖均值融合，忽略 255，缺类不计均值。',
             '只允许重定位数据挂载前缀。实际配置、类别和摘要见 protocol.lock.json。',
             'EMA 要求最佳步及以前已提交目标反传且目标系数为正。计数依次为最佳步和全程。',
             f"尚未核实的光谱对照 {lock['not_verified']}。",
             '已披露目标测试参与设计。' if lock.get('test_informed_design') else '',
             lock.get('revision_note') or '', '', '|评价|训练来源|最佳步|最佳来源|目标贡献步|Target Val mIoU|SHA-256|',
             '|---|---|---:|---|---|---:|---|']
    for name, origin in m['evaluations'].items():
        r = lock['runs'][origin]
        d = r['diagnostic']
        counts = f"{d['best_target_updates']}/{d['target_updates']}" if r['mode'] == 'ema' else '—'
        lines.append(f"|{name}|{origin}|{r['best']['iter']}|{r['best']['run_id']}|{counts}|{r['best']['score']}|{r['sha256']}|")
    return '\n'.join(lines)+'\n'


def evaluate_all(path, lock, args):
    check_matrix(lock)
    for name in lock['matrix']['evaluations']:
        tid, mode, seed = name.split('/')
        config = lock['matrix']['training'][name]['config']
        cli = [config, '--mode', mode, '--seed', seed[5:], '--manifest', str(path), '--split', 'target_test']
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
    if args.run_dir is not None or args.out_dir is not None or args.full:
        cli.error('--run-dir, --out-dir and --full are only for val-history')
    seeds = [s for group in args.seed for s in group] if args.seed else [2026]
    require(len(set(seeds)) == len(seeds), 'Duplicate seed')
    args.protocol_dir = args.protocol_dir or batch_dir(args.group, seeds).as_posix()
    action = 'plan' if args.plan else args.action
    require(not (args.plots or args.export_val_history) or action in ('diagnose', 'plan'), 'Diagnostic options only')
    require(not args.write_run_map or action == 'plan' and not args.plan and not args.run_map,
            'Use plan --write-run-map FILE explicitly, without --plan or --run-map')
    require(not args.export_patches or action in ('test', 'plan'), 'Patch export is a test option')
    if action in ('plan', 'train', 'diagnose', 'lock'):
        matrix = make_matrix(args, seeds)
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
        mapping = {}
        registry = child(root, 'training_plan.json')
        if registry.exists():
            saved = read(registry)
            require(saved['evaluations'] == matrix['evaluations'] and all(
                    t['settings'] == saved['training'][name]['settings'] for name, t in matrix['training'].items()),
                    'Training plan changed. Pass the original settings or use a new protocol directory.')
            mapping = {k: v['run_dir'] for k, v in saved['training'].items()}
        for name in matrix['training']:
            registration = child(root, 'registered/'+name+'.json')
            if registration.exists():
                mapping[name] = read(registration)['run_dir']
        if args.run_map:
            mapping.update(read(args.run_map))
        apply_map(matrix, mapping)
        for job in matrix['training'].values():
            safe_output(root, job['run_dir'])
            run = Path(job['run_dir']).resolve()
            require(not mounts.intersection((run, *run.parents)), f'Run overlaps data: {run}')
        root.mkdir(parents=True, exist_ok=True)
        if action == 'diagnose':
            return diagnose(root, matrix, plots=args.plots, export_val_history=args.export_val_history)
        require(not (root/'protocol.lock.json').exists(), 'Protocol already locked')
        if action == 'train':
            return training(root, matrix)
        return lock_runs(root, matrix, args)
    require(not args.run_map and not args.all_directions
            and all(getattr(args, k) is None for k in (*COMMON, *METHOD) if k != 'num_workers' or action != 'test'),
            'Locked actions use the registered configuration')
    root = safe_output(args.protocol_dir, list_configs()[0]['datasets_root'], args.datasets_root)
    path = child(root, 'protocol.lock.json')
    lock = load_lock(path)
    require(lock['matrix']['group'] == args.group and lock['matrix']['seeds'] == seeds, 'Wrong group or seeds')
    require(not (root/'frozen').exists(), 'Frozen protocol is read-only')
    if action == 'test':
        return evaluate_all(path, lock, args)
    from uda.reports import summarize
    summarize(root, lock, freeze=action == 'freeze', disclosed=args.test_informed_design)


if __name__ == '__main__':
    main()
