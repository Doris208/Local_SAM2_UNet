"""Independent Target Test for the six DINOv2 UDA / warm Source Only pairs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda import checkpoint as ck, evaluation, models, reports, run_io
from uda.config import COMPARISON_TASKS, DINO, MODES, list_configs, plan, require
from uda.protocol import SCORES, batch_dir, child, fresh_dir, key, read, table
from utils.logging_utils import claim_output_dirs, run_logger, timestamp, write_json


ROOT = batch_dir('comparison', [2026], DINO)


def arguments(argv=None):
    cli = argparse.ArgumentParser(prog='bash scripts/test_baselines_dinov2.sh', allow_abbrev=False)
    actions = cli.add_mutually_exclusive_group()
    for action in ('plan', 'check', 'run', 'summary'):
        actions.add_argument('--'+action, dest='action', action='store_const', const=action)
    cli.set_defaults(action='plan')
    cli.add_argument('--mode', nargs='+', choices=(*MODES, 'all'), default=['all'])
    cli.add_argument('--task', nargs='+', choices=(*COMPARISON_TASKS, 'all'), default=['all'])
    return cli.parse_args(argv)


def selected(args):
    tasks = {t['task_id']: t for t in list_configs()}
    jobs = {}
    for mode in ('uda', 'source_only'):
        if 'all' not in args.mode and mode not in args.mode:
            continue
        for tid in COMPARISON_TASKS:
            if 'all' not in args.task and tid not in args.task:
                continue
            task = tasks[tid]
            info = plan(task, mode, warm_source=True, backbone=DINO)
            if mode == 'uda':
                info['uda_version'] = run_io.UDA_VERSION
            run = Path(info['work_dir'])
            jobs[key(tid, mode, info['seed'])] = (task, info, run)
    return jobs


def best_student(run):
    paths = [p for p in run.glob('best_mIoU_iter_*.pth')
             if p.is_file() and re.fullmatch(r'best_mIoU_iter_[0-9]+[.]pth', p.name)]
    require(paths, f'Missing best_mIoU_iter_*.pth in {run}')
    if len(paths) > 1:
        state = run/'run_state.json'
        ref = read(state).get('best') if state.is_file() else None
        paths = [p for p in paths if p.name == (ref or {}).get('path')]
        require(paths, f'Multiple best files in {run}. Need a matching run_state.json best.path.')
    require(paths[0].stat().st_size, f'Empty checkpoint: {paths[0]}')
    return paths[0]


def student_evidence(path, info):
    import torch

    best = torch.load(path, map_location='cpu', weights_only=True)
    ref, src, target = best['best'], best['source_identity'], best['selection_identity']
    mode = info['mode']
    # Source Only stores the method in format, without the UDA-specific fields.
    require(best['format'] == ck.FORMATS[mode] and best['kind'] == 'best'
            and (mode == 'source_only' or (best['mode'] == 'uda' and best['inference_role'] == 'student'))
            and ref['student'] is True and ref['eval_split'] == 'target_val' and ref['path'] == path.name
            and target['task_id'] == info['task_id'] and target['direction'] == info['name_dataset']
            and target['classes'] == info['classes'] and src['seed'] == info['seed'],
            f'Expected {info["task_id"]} {mode} Target Val best student: {path}')
    # Match the architecture, without pinning the training checkout or editing the saved weights.
    model, _ = models.definition(DINO, info['source'])
    require(all(src['model'].get(k) == v for k, v in model.items() if k != 'implementation_sha256'),
            f'Incompatible DINOv2 ViT-L/14 model: {path}')
    student = dict(best, source_identity=dict(src, model=model))
    return path, None, student, None, None, None


def evaluate(name, task, info, path, dest):
    args = evaluation.parser().parse_args([info['config'], str(path), '--backbone', DINO,
                                           '--mode', info['mode'], '--split', 'target_test',
                                           '--color-patches-only', '--export-patches'])
    evidence = student_evidence(path, info)
    claim_output_dirs(dest)
    (dest/'configs').mkdir()
    state = dict(status='running', task=name, tiles=0, patches=0)
    write_json(dest/'run_state.json', state)
    try:
        with run_logger(dest/'logs/test.log') as logger, (dest/'logs/events.jsonl').open('x', encoding='utf-8') as log:
            def event(kind, **values):
                log.write(json.dumps(dict(timestamp=timestamp(), event=kind, task=name, **values),
                                     allow_nan=False)+'\n')
                log.flush()
                if kind == 'tile':
                    state['tiles'] += 1
                    state['patches'] += values['patches']
                    logger.info('Tile [%d] %s patches %d', state['tiles'], values['tile_id'], values['patches'])
                    write_json(dest/'run_state.json', state)

            logger.info('%s target_test %s', name, path)
            event('start', checkpoint=str(path), split=args.split)
            result = evaluation._evaluate(args, task, info, dest, evidence, event)
            event('completed', **{k: result['metrics'][k] for k in SCORES}, **result['resources'])
            logger.info('Completed %s', run_io.score_line(result['metrics']))
        state['status'] = 'completed'
        return result
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(dest/'run_state.json', state)


def saved_result(dest, info, path):
    metrics = dest/'metrics.json'
    require(metrics.is_file(), f'Missing {metrics}. Move incomplete preds aside before retrying.')
    r = read(metrics)
    require(r['split'] == 'target_test' and r['mode'] == info['mode']
            and r['experiment_id'] == info['experiment_id'] and r['direction'] == info['name_dataset'],
            f'Wrong experiment: {metrics}')
    if path is not None:
        require(Path(r['checkpoint']).name == path.name and path.stat().st_mtime_ns <= metrics.stat().st_mtime_ns,
                f'Checkpoint changed. Move {dest} aside before rerunning.')
    return r


def summarize(out, records):
    overall, per_class, resources = reports.rows_for(records)
    for filename, rows in [('baseline_results', overall), ('per_class_results', per_class),
                           ('inference_resources', resources)]:
        for row in rows:
            for field in ('protocol_id', 'sha256', 'selection_sha256', 'best_run_id'):
                row.pop(field, None)
            result = records[key(row['task'], row['mode'], row['seed'])]
            row.update(checkpoint=result['checkpoint'], preds_dir=str(Path(result['checkpoint']).parent/'preds'))
        table(out/(filename+'.csv'), rows)
    for mode in MODES:
        subset = [row for row in overall if row['mode'] == mode]
        if subset:
            table(out/(mode+'_results.csv'), subset)
    comparison = {}
    for row in overall:
        item = comparison.setdefault(row['task'], dict(task=row['task'], direction=row['direction']))
        for metric in SCORES:
            value = row['target_test_mIoU' if metric == 'mIoU' else metric]
            item[row['mode']+'_'+metric+'_pct'] = 100*value if value is not None else None
    for item in comparison.values():
        for metric in SCORES:
            a, b = (item.get(mode+'_'+metric+'_pct') for mode in ('uda', 'source_only'))
            if a is not None and b is not None:
                item[metric+'_gain_pp'] = a-b
    table(out/'comparison.csv', list(comparison.values()))


def main(argv=None):
    args = arguments(argv)
    jobs = selected(args)
    paths, existing = {}, {}
    for i, (name, (_, info, run)) in enumerate(jobs.items(), 1):
        dest = run/'preds'
        if args.action == 'plan':
            source = run/'best_mIoU_iter_*.pth'
        else:
            dest = child(run, 'preds')
            if args.action == 'summary':
                source = dest/'metrics.json'
                existing[name] = saved_result(dest, info, None)
            else:
                source = paths[name] = best_student(run)
                if args.action == 'run' and dest.exists() and any(dest.iterdir()):
                    existing[name] = saved_result(dest, info, source)
        print(f'[{i:02}/{len(jobs)}] {name}  {source.as_posix()} -> {dest.as_posix()}')
    print('Batch summaries:', (ROOT/'summary*').as_posix())
    if args.action in ('plan', 'check'):
        return
    out = fresh_dir(ROOT, 'summary')
    out.mkdir(parents=True)
    results = {}
    with run_logger(out/datetime.now().strftime('test_%Y%m%d_%H%M%S.log')) as logger:
        for i, (name, (task, info, run)) in enumerate(jobs.items(), 1):
            logger.info('[%02d/%d] %s %s', i, len(jobs), name, 'reuse' if name in existing else paths[name])
            result = existing[name] if name in existing else evaluate(name, task, info, paths[name], child(run, 'preds'))
            results[name] = result
            logger.info('%s best_iter=%d %s', name, result['best']['iter'], run_io.score_line(result['metrics']))
            summarize(out, results)
    print(f'Target Test {len(results)}/{len(jobs)}. Summary: {out}')


if __name__ == '__main__':
    main()
