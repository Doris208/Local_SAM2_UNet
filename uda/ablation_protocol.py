"""Separate six-direction x four-UDA registration, read-only diagnosis and explicit Test."""
from pathlib import Path, PurePosixPath
import re

from uda import baselines, checkpoint as ck, diagnostics, evaluation, protocol as pr, train_config
from uda.config import (COMPARISON_TASKS, EXPERIMENTS, FORMAL_ITERS, PROJECT, VARIANTS,
                        check_run_path, list_configs, list_variants, load_config, plan, require)
from uda.variants import FILES, SETTINGS, VERSION
from utils.logging_utils import format_log_value, timestamp, write_json

ROOT = Path(EXPERIMENTS)/'results'/'sam2_ablation'
GROUPS = ('baseline', *VARIANTS)


def catalog():
    return {(t['task_id'], t.get('ablation', 'baseline')): t for t in list_configs()+list_variants()
            if t['task_id'] in COMPARISON_TASKS}


def job(task, smoke=None, suffix='', resume=None, stop=None):
    cmd = [task['config'], '--mode', 'uda']
    if smoke:
        require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', smoke), 'Invalid smoke tag')
        base = Path(plan(task, 'uda', max_iters=4)['work_dir']).name
        work = Path(EXPERIMENTS)/'smoke'/smoke/(base+suffix)
        cmd += ['--run-purpose', 'smoke', '--max-iters', '4', '--val-interval', '2',
                '--checkpoint-interval', '2', '--trace-batches', '--work-dir', work.as_posix()]
    if stop:
        cmd += ['--stop-after-iters', str(stop)]
    if resume:
        cmd += ['--resume-from', (Path(resume)/'latest.pth').as_posix()]
    _, cfg = train_config.resolve(train_config.parser().parse_args(cmd))
    return dict(config=task['config'], settings=cfg, run_dir=cfg['work_dir'], command=cmd,
                action='reference' if 'modules' not in task else 'train')


def register(mapping):
    tasks = catalog()
    require(isinstance(mapping, dict), 'Expected a JSON run map')
    jobs = {}
    for tid in COMPARISON_TASKS:
        for v in GROUPS:
            item = job(tasks[tid, v])
            cfg = item['settings']
            name = pr.key(tid, 'uda', cfg['seed'], v)
            path = PurePosixPath(mapping.pop(tid+'/'+v, item['run_dir']))
            check_run_path(path, cfg)
            require(path.parent == PurePosixPath(cfg['work_dir']).parent and path.is_absolute()
                    and not any(Path(p).is_symlink() for p in (path, *path.parents)), f'Invalid sibling: {path}')
            item['run_dir'] = str(path)
            jobs[name] = item
    require(not mapping and len({j['run_dir'] for j in jobs.values()}) == 24, 'Unknown map key or duplicate run')
    return dict(training=jobs, evaluations={k: k for k in jobs}, protocol=train_config.UDA_VERSION,
                datasets_root=cfg['datasets_root'], max_iters=FORMAL_ITERS, result_layout='ablation',
                train_count=18, reuse_count=6, evaluation_count=24)


def code_hashes(matrix):
    paths = [*FILES, 'tools/sam2_ablation.py', SETTINGS.relative_to(PROJECT).as_posix(),
             *(j['config'] for j in matrix['training'].values())]
    return {**baselines.hashes(), **{p: ck.file_digest(PROJECT/p) for p in paths}}


def validate(data):
    matrix, runs = data['matrix'], data['runs']
    mapping = {j['settings']['task_id']+'/'+j['settings']['ablation']: j['run_dir']
               for j in matrix['training'].values()}
    require(matrix == register(mapping) and runs.keys() == matrix['training'].keys()
            and len({r['final_run_id'] for r in runs.values()}) == 24
            and len({r['initialization']['sha256'] for r in runs.values()}) == 1,
            'Missing, duplicate or incompatible ablation training evidence')
    for name, record in runs.items():
        item = matrix['training'][name]
        cfg = item['settings']
        task = load_config(item['config'])
        baseline = runs[pr.key(cfg['task_id'], 'uda', cfg['seed'])]
        src, adaptation = record['source_identity'], record['adaptation_identity']
        d = record['diagnostic']
        require(record['run_dir'] == item['run_dir'] == record['chain'][-1]['root']
                and record['final_run_id'] == record['chain'][-1]['run_id']
                and record['mode'] == 'uda' and record['seed'] == cfg['seed']
                and record['purpose'] == 'train' and record['status'] == 'completed'
                and record['train_task_id'] == cfg['task_id'] and d['iter'] == FORMAL_ITERS
                and d['ablation'] == cfg['ablation'] == adaptation['ablation']
                and d['experiment_id'] == cfg['experiment_id']
                and d['recipe_sha256'] == adaptation['recipe_sha256'] == cfg['recipe_sha256']
                and record['initialization']['path'] == cfg['hiera_checkpoint']
                and record['initialization']['sha256'] == src['initialization_sha256']
                and all(src[k] == cfg[k] for k in pr.SOURCE_FIELDS)
                and record['selection_identity'] == baseline['selection_identity']
                and src['input'] == baseline['source_identity']['input']
                and src['protocol'] == baseline['source_identity']['protocol']
                and all(adaptation[k] == baseline['adaptation_identity'][k]
                        for k in ('target', 'target_size', 'srcs_sha256')), f'{name}: mismatched protocol')
        pr.check_source(src, cfg, task)
        pr.check_selection(record['selection_identity'], cfg, task)
        pr.check_adaptation(adaptation, cfg, task, src)
        pr.check_mix_best(name, record)
    require(data['code_sha256'] == code_hashes(matrix), 'Ablation code/config digest changed')


def check_files(name, record):
    for segment in record['chain']:
        for rel, expected in segment['evidence'].items():
            path = pr.child(segment['root'], rel)
            require(ck.file_digest(path) == expected, f'{name}: changed training evidence {path}')
    root = Path(record['run_dir'])
    state = pr.read(root/'run_state.json')
    require(state['status'] == 'completed' and state['best'] == record['best']
            and state['run_id'] == record['final_run_id']
            and ck.file_digest(pr.best_path(root, record['best'])) == record['sha256'], f'{name}: changed student')


def load(path):
    path = Path(path)
    data = pr.read(path)
    identity = data.pop('protocol_id')
    require(path.name == 'ablation.lock.json' and path.parent.parent.resolve() == ROOT.resolve()
            and data['version'] == VERSION and data['status'] == 'locked' and pr.digest(data) == identity
            and pr.read(path.with_name('ablation.sha256.json')) == {'sha256': ck.file_digest(path)},
            'Invalid ablation lock')
    validate(data)
    data['protocol_id'] = identity
    return data


def pair_rates(matrix, group):
    a, b = (0, 1) if group == 'ngmseg' else (3, 2)
    return [matrix[i][j]/sum(matrix[i]) if sum(matrix[i]) else None for i, j in ((a, b), (b, a))]


def report(rows, split):
    out = pr.safe_output(pr.fresh_dir(ROOT, split+'_summary'), Path(EXPERIMENTS)/'work_dirs')
    out.mkdir(parents=True, exist_ok=False)
    pr.table(out/'details.csv', rows)
    matrix = []
    for tid in COMPARISON_TASKS:
        items = {row['variant']: row.get('mIoU_pct') for row in rows if row['task'] == tid}
        joint = items['M1_M2']
        values = {f'joint_minus_{k}_pp': joint-v if joint is not None and v is not None else None
                  for k, v in items.items() if k != 'M1_M2'}
        matrix.append(dict(task=tid, **items, **values))
        print(format_log_value(matrix[-1]))
    pr.table(out/'comparison.csv', matrix)
    print(out)
    return out


def run(args):
    if args.action in ('test', 'summary'):
        path = Path(args.manifest)
        lock = load(path)
        for name, record in lock['runs'].items():
            check_files(name, record)
        rows = []
        for name, item in lock['matrix']['training'].items():
            cfg = item['settings']
            if args.action == 'test':
                cmd = [item['config'], '--mode', 'uda', '--manifest', str(path), '--split', 'target_test']
                evaluation.run(evaluation.parser().parse_args(cmd), restart=True)
            out = pr.result_dir(path.parent, cfg, matrix=lock['matrix'])
            metrics = evaluation.verify_result(out, lock, name)['metrics']
            rows.append(dict(task=cfg['task_id'], variant=cfg['ablation'], experiment_id=cfg['experiment_id'],
                             mIoU_pct=100*metrics['mIoU'], IoU=[c['iou'] for c in metrics['per_class']],
                             pair_rates=pair_rates(metrics['confusion_matrix'], cfg['group'])))
        return report(rows, 'target_test')
    matrix = register(pr.read(args.run_map) if args.run_map else {})
    jobs = matrix['training']
    if args.action == 'teacher':
        from uda.teacher_diagnostic import analyze
        return analyze(jobs[pr.key(args.task, 'uda', 2026, args.variant)], args.student_proxy)
    if args.action == 'diagnose':
        rows, curves = [], {}
        for name, item in jobs.items():
            cfg, root = item['settings'], Path(item['run_dir'])
            row = dict(task=cfg['task_id'], variant=cfg['ablation'], experiment_id=cfg['experiment_id'],
                       run_dir=str(root))
            try:
                d, series, status = diagnostics.inspect(root, cfg)
                row.update(status=status, step=d['iter'], best_iter=d['best_iter'])
                if status == 'completed' and d['iter'] == FORMAL_ITERS:
                    events, state, _, identity, _ = diagnostics.history(root)
                    best = diagnostics.selection(events, state['best'], identity['selection_identity'])
                    require(ck.file_digest(pr.best_path(root, state['best'])) == best['best_sha256'],
                            'Changed best checkpoint')
                    if args.plots:
                        curves[name] = series
                    row.update(mIoU_pct=100*d['target_val_best_mIoU'], IoU=d['best_class_iou'],
                               pair_rates=pair_rates(best['metrics']['confusion_matrix'], cfg['group']),
                               positive=d['best_positive_target_updates'], effective=d['best_effective_target_pixels'],
                               warnings=d['warnings'], peak_mib=d['peak_allocated_mib'],
                               source_samples_per_s=d['source_samples_per_s'], extra_params=d.get('additional_parameters', 0),
                               structure_source=d.get('structure_source'), structure_fraction=d.get('structure_fraction'),
                               target_weight_mean=d['effective_target_fraction'], r_mean=d.get('r_mean'))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(status='missing_or_invalid', reason=str(exc))
                print(name, exc)
            rows.append(row)
        out = report(rows, 'target_val')
        if args.plots:
            from uda.reports import diagnostic_plots
            diagnostic_plots(out, curves, matrix)
        return
    require(args.action == 'lock' and re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', args.tag), 'Bad lock tag')
    out = pr.safe_output(ROOT/args.tag, matrix['datasets_root'], Path(EXPERIMENTS)/'work_dirs')
    require(not out.exists(), 'Use an unused protocol tag')
    missing = [name for name, j in jobs.items() if not (Path(j['run_dir'])/'run_state.json').is_file()]
    require(not missing, f'Missing formal runs: {missing}')
    records = {}
    for name, j in jobs.items():
        print('Verifying', name, flush=True)
        records[name] = baselines.verified(j)
    data = dict(version=VERSION, created=timestamp(), status='locked', matrix=matrix, runs=records,
                code_sha256=code_hashes(matrix))
    validate(data)
    data['protocol_id'] = pr.digest(data)
    out.mkdir(parents=True, exist_ok=False)
    path = out/'ablation.lock.json'
    write_json(path, data)
    write_json(out/'ablation.sha256.json', dict(sha256=ck.file_digest(path)))
    print(path)
