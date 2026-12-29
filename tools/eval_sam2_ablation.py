"""Run selected Target Val students directly. Pass --manifest for the optional locked protocol."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda import ablation_protocol as protocol, evaluation, reports, variants
from uda.config import COMPARISON_TASKS, EXPERIMENTS, HIERA, VARIANTS, list_variants, plan, require
from uda.protocol import child, fresh_dir, key, read, safe_output, table
from uda.run_io import SCORES, UDA_VERSION, score_line
from utils.logging_utils import claim_output_dirs, run_logger, timestamp, write_json


DEFAULT_ROOT = protocol.ROOT / 'target_test_15k_seed_2026'


def arguments(argv=None):
    cli = argparse.ArgumentParser(prog='bash scripts/test_sam2_ablation.sh', allow_abbrev=False)
    group = cli.add_mutually_exclusive_group()
    for action in ('plan', 'check', 'run', 'summary'):
        group.add_argument('--'+action, dest='action', action='store_const', const=action)
    cli.set_defaults(action='plan')
    cli.add_argument('--variant', nargs='+', choices=(*VARIANTS, 'all'), help='M1, M2, M1_M2 or all')
    cli.add_argument('--task', nargs='+', choices=(*COMPARISON_TASKS, 'all'), default=['all'])
    cli.add_argument('--manifest', type=Path, help='Optional strict audit using an existing ablation.lock.json')
    args = cli.parse_args(argv)
    if args.action == 'run' and not args.variant:
        cli.error('--run requires --variant M1, M2, M1_M2 or all')
    args.variant = args.variant or ['all']
    for values in (args.variant, args.task):
        if len(set(values)) != len(values) or ('all' in values and len(values) != 1):
            cli.error('Do not repeat selections or combine all with individual names')
    return args


def selected(args):
    tasks = {(t['task_id'], t['ablation']): t for t in list_variants()}
    jobs = {}
    for variant in VARIANTS:
        if 'all' not in args.variant and variant not in args.variant:
            continue
        for tid in COMPARISON_TASKS:
            if 'all' not in args.task and tid not in args.task:
                continue
            task = tasks[tid, variant]
            info = plan(task, 'uda')
            info['uda_version'] = UDA_VERSION
            jobs[key(tid, 'uda', info['seed'], variant)] = (task, info, Path(info['work_dir']))
    return jobs


def best_student(run):
    candidates = [p for p in run.glob('best_mIoU_iter_*.pth')
                  if re.fullmatch(r'best_mIoU_iter_[0-9]+[.]pth', p.name) and p.is_file()]
    require(candidates, f'No best_mIoU_iter_*.pth in {run}')
    if len(candidates) == 1:
        path = candidates[0]
    else:
        state = run/'run_state.json'
        message = f'Multiple best checkpoints in {run}. Need run_state.json with a matching best.path.'
        require(state.is_file(), message)
        chosen = (read(state).get('best') or {}).get('path')
        require(chosen in {p.name for p in candidates}, message)
        path = run/chosen
    require(path.stat().st_size > 0, f'Empty checkpoint: {path}')
    return path


def direct_student(path, info):
    """Load only the selected student. The shared evaluator still checks the model and Test split."""
    import torch

    best = torch.load(path, map_location='cpu', weights_only=True)
    ref, target, src = best['best'], best['selection_identity'], best['source_identity']
    require(best['kind'] == 'best' and best['mode'] == 'uda' and best['inference_role'] == 'student'
            and best['run_purpose'] == 'train' and src['seed'] == info['seed']
            and ref['student'] is True and ref['eval_split'] == 'target_val' and ref['path'] == path.name
            and target['task_id'] == info['task_id'] and target['direction'] == info['name_dataset']
            and target['classes'] == info['classes'] and src['model']['ablation'] == info['ablation'],
            f'Expected a Target Val best student for {info["task_id"]}/{info["ablation"]}: {path}')
    # Reconstruct from the installed model definition, comparing architecture and options
    # independently of training source file hashes. Never rewrite the checkpoint.
    model, _ = variants.definition(HIERA, src['protocol'], info['ablation'], info['seed'])
    require(all(src['model'].get(k) == v for k, v in model.items() if k != 'implementation_sha256'),
            f'Incompatible model settings: {path}')
    student = dict(best, source_identity=dict(src, model=model))
    return path, None, student, None, None, None


def saved_result(run, info, path=None):
    dest = child(run, 'preds')
    metrics = dest/'metrics.json'
    require(metrics.is_file(), f'No completed metrics in {dest}. Move incomplete preds aside before retrying.')
    result = read(metrics)
    require(result['split'] == 'target_test' and result['eval_task_id'] == info['task_id']
            and result['direction'] == info['name_dataset'] and result['ablation'] == info['ablation'],
            f'Wrong experiment: {metrics}')
    if path is not None:
        require(Path(result['checkpoint']).name == path.name and path.stat().st_mtime_ns <= metrics.stat().st_mtime_ns,
                f'Checkpoint changed. Move {dest} aside before rerunning.')
    return result


def evaluate_one(manifest, lock, name, task, info, run, path):
    cmd = [info['config'], '--mode', 'uda', '--split', 'target_test', '--color-patches-only', '--export-patches']
    if lock:
        cmd += ['--manifest', str(manifest)]
    else:
        cmd.insert(1, str(path))
    args = evaluation.parser().parse_args(cmd)
    output = child(run, 'preds')
    if lock:
        task, info = evaluation.options(args)
        evidence = evaluation.evidence(args, task, info)
        require(evidence[3]['protocol_id'] == lock['protocol_id'] and evidence[0] == path, f'Lock changed: {name}')
        protected = [r['run_dir'] for k, r in lock['runs'].items() if k != name]
        safe_output(output, info['datasets_root'], manifest.parent, *protected, preds_run=run)
    else:
        evidence = direct_student(path, info)
    claim_output_dirs(output)
    state = dict(status='running', protocol_id=lock['protocol_id'] if lock else None, task=name, tiles=0, patches=0)
    write_json(output/'run_state.json', state)
    try:
        (output/'configs').mkdir()
        with run_logger(output/'logs/test.log') as logger, (output/'logs/events.jsonl').open('x', encoding='utf-8') as log:
            def event(kind, **values):
                log.write(json.dumps(dict(timestamp=timestamp(), event=kind, task=name, **values),
                                     allow_nan=False)+'\n')
                log.flush()
                if kind == 'tile':
                    state['tiles'] += 1
                    state['patches'] += values['patches']
                    logger.info('Tile [%d] %s patches %d', state['tiles'], values['tile_id'], values['patches'])
                    write_json(output/'run_state.json', state)

            logger.info('%s target_test %s', name, path)
            event('start', checkpoint=str(path), split=args.split)
            result = evaluation._evaluate(args, task, info, output, evidence, event)
            scores = result['metrics']
            event('completed', **{k: scores[k] for k in SCORES}, **result['resources'])
            logger.info('Completed %s', score_line(scores))
        if lock:
            state['artifacts'] = evaluation.artifacts(output)
        state['status'] = 'completed'
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(output/'run_state.json', state)
    return evaluation.verify_result(output, lock, name) if lock else result


def summarize(out, records):
    overall, per_class, resources = reports.rows_for(records)
    by_experiment = {r['experiment_id']: r for r in records.values()}
    for filename, rows in [('ablation_results', overall), ('per_class_results', per_class),
                           ('inference_resources', resources)]:
        for row in rows:
            result = by_experiment[row['experiment_id']]
            if not result['protocol_id']:
                for field in ('protocol_id', 'sha256', 'selection_sha256', 'best_run_id'):
                    row.pop(field, None)
            row.update(variant=result['ablation'], checkpoint=result['checkpoint'],
                       preds_dir=str(Path(result['checkpoint']).parent/'preds'))
        table(out/(filename+'.csv'), rows)
    for variant in VARIANTS:
        subset = [row for row in overall if row['variant'] == variant]
        if subset:
            table(out/(variant+'_results.csv'), subset)
    comparison = {}
    for row in overall:
        item = comparison.setdefault(row['task'], dict(task=row['task'], direction=row['direction']))
        item[row['variant']+'_mIoU_pct'] = 100*row['target_test_mIoU']
    table(out/'comparison.csv', list(comparison.values()))


def main(argv=None):
    args = arguments(argv)
    jobs = selected(args)
    manifest = args.manifest
    root = manifest.parent if manifest else DEFAULT_ROOT
    print('Protocol:', manifest or 'direct Target Val best students')
    print('Batch summaries:', (root/'summary*').as_posix())
    lock = protocol.load(manifest) if manifest and args.action != 'plan' else None
    if lock:
        require(not (root/'frozen').exists(), 'Frozen protocol is read-only')
    paths, existing = {}, {}
    for i, (name, (task, info, run)) in enumerate(jobs.items(), 1):
        dest = run/'preds'
        if args.action == 'plan':
            print(f'[{i:02}/{len(jobs)}] {name}  {run.as_posix()}/best_mIoU_iter_*.pth -> {dest.as_posix()}')
            continue
        dest = child(run, 'preds')
        if lock:
            record = lock['runs'][name]
            require(Path(record['run_dir']) == run, f'Wrong run: {name}')
            paths[name] = child(run, record['best']['path'])
            if args.action != 'run' or dest.exists():
                protocol.check_files(name, record)
            if args.action == 'summary' or dest.exists():
                existing[name] = evaluation.verify_result(dest, lock, name)
                require(existing[name]['color_patches_only'] and existing[name]['checkpoint'] == str(paths[name]),
                        f'Unexpected prediction layout or checkpoint: {dest}')
                if args.action == 'run':
                    cfg, ds = evaluation.selected_data(task, info, 'target_test')
                    require(evaluation.fingerprint(ds, cfg) == existing[name]['files_sha256'], f'Changed Test: {name}')
        elif args.action == 'summary':
            existing[name] = saved_result(run, info)
        else:
            paths[name] = best_student(run)
            if args.action == 'run' and dest.exists() and any(dest.iterdir()):
                existing[name] = saved_result(run, info, paths[name])
        print(f'[{i:02}/{len(jobs)}] {name}', paths.get(name, dest/'metrics.json'), '->', dest)
    if args.action in ('plan', 'check'):
        return
    root = safe_output(root, Path(EXPERIMENTS)/'work_dirs', *(t['datasets_root'] for t, _, _ in jobs.values()))
    out = fresh_dir(root, 'summary')
    out.mkdir(parents=True)
    results = {}
    with run_logger(out/datetime.now().strftime('test_%Y%m%d_%H%M%S.log')) as logger:
        for i, (name, (task, info, run)) in enumerate(jobs.items(), 1):
            if name in existing:
                logger.info('[%02d/%d] %s Reusing %s', i, len(jobs), name, run/'preds/metrics.json')
                result = existing[name]
            else:
                logger.info('[%02d/%d] %s %s', i, len(jobs), name, paths[name])
                result = evaluate_one(manifest, lock, name, task, info, run, paths[name])
            results[name] = result
            scores = result['metrics']
            logger.info('%s %s', name, score_line(scores))
            logger.info('%s IoU %s', name, '  '.join(
                f"{c} {v['iou']:.2%}" if v['iou'] is not None else f'{c} N/A'
                for c, v in zip(info['classes'], scores['per_class'])))
            summarize(out, results)
    print(f'Target Test {len(results)}/{len(jobs)}. Summary: {out}')


if __name__ == '__main__':
    main()
