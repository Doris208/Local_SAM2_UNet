"""SAM2 UDA ablations. Only queue --run, accept --run and test invoke GPU jobs besides teacher."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda.ablation_protocol import GROUPS, catalog, job, run
from uda.config import PROJECT, VARIANTS, require
from uda.protocol import check_output, read

ORDER = ('C2', 'C3', 'A3', 'A1', 'A4', 'C1')


def execute(cmd):
    print(shlex.join(['python', '-B', *cmd]), flush=True)
    subprocess.run([sys.executable, '-B', *cmd], cwd=PROJECT, check=True)


def preview(jobs, run):
    paths = [Path(j['run_dir']) for j in jobs]
    require(len(paths) == len(set(paths)),
            'Duplicate run directory')
    for j, path in zip(jobs, paths):
        cfg = j['settings']
        require(j['action'] == 'train', 'Cannot launch baseline via ablation queue')
        if run:
            check_output(path)
            require(not path.exists(), f'Already exists: {path}')
        print(cfg['experiment_id'], cfg['modules'], cfg['model']['backbone'], cfg['structure_source'],
              'init', cfg['hiera_checkpoint'] or cfg['resume_from'], 'steps', cfg['runner']['max_iters'],
              'recipe', cfg['recipe_sha256'], 'work', cfg['work_dir'])
        print(shlex.join(['python', '-B', 'tools/train.py', *j['command']]))


def queue(args):
    require(not args.run or (args.task and args.variant), '--run requires explicit --task and --variant')
    require(not args.tag or args.smoke, '--tag requires --smoke')
    tasks = catalog()
    selected = [(t, v) for t in ORDER for v in VARIANTS if args.task in (None, 'all', t)
                and args.variant in (None, 'all', v)]
    end = args.to if args.to is not None else len(selected)
    require(1 <= args.start <= end <= len(selected), 'Invalid inclusive range within filtered queue')
    jobs = [job(tasks[key], (args.tag or 'preview') if args.smoke else None) for key in selected[args.start-1:end]]
    print('18 new + 6 read-only UDA = 24. Selected:', len(jobs))
    preview(jobs, args.run)
    if args.run:
        for j in jobs:
            execute(['tools/train.py', *j['command']])


def tensor_difference(direct, resumed):
    """On a failed comparison only, quantify the first final-state tensor mismatch."""
    import torch
    from uda import checkpoint as ck

    left, right = [ck.load_file(Path(root)/'latest.pth', 'latest', 'uda') for root in (direct, resumed)]
    for section in ('model_state_dict', 'teacher_state_dict', 'optimizer'):
        a, b = left[section], right[section]
        if section == 'optimizer':
            a, b = ({f'{i}/{k}': t for i, state in obj['state'].items() for k, t in state.items()}
                    for obj in (a, b))
        for name in a:
            if name not in b or a[name].shape != b[name].shape:
                print('Different final state layout:', section, name)
                return
            if not torch.equal(a[name], b[name]):
                print('First final tensor difference:', section, name,
                      'max_abs', (a[name].double()-b[name].double()).abs().max().item())
                return


def accept(args):
    from uda import diagnostics
    tasks = catalog()
    runs = [job(tasks['C2', v], args.tag) for v in VARIANTS]
    joint = tasks['C2', 'M1_M2']
    pause = job(joint, args.tag, '_pause', stop=2)
    resumed = job(joint, args.tag, '_resume', resume=pause['run_dir'])
    urban = job(tasks['A3', 'M1_M2'], args.tag)
    preview([*runs, pause, resumed, urban], args.run)
    if not args.run:
        return
    execute(['tools/check_sam2_structure.py', '--gpu'])
    for j in (*runs, pause, resumed):
        execute(['tools/train.py', *j['command']])
    try:
        diagnostics.verify_resume(runs[-1]['run_dir'], resumed['run_dir'])
    except ValueError:
        tensor_difference(runs[-1]['run_dir'], resumed['run_dir'])
        raise
    execute(['tools/test.py', joint['config'], '--mode', 'uda', '--split', 'target_val',
             '--run-dir', resumed['run_dir']])
    execute(['tools/train.py', *urban['command']])
    for j in (*runs, resumed, urban):
        root = Path(j['run_dir'])
        rows, state, cfg, identity, _ = diagnostics.history(root)
        require(cfg['run_purpose'] == 'smoke' and state['status'] == 'completed'
                and state['progress']['iter'] == 4 and cfg['model'] == j['settings']['model'], 'Incomplete smoke')
        diagnostics.selection(rows, state['best'], identity['selection_identity'])
        stats = diagnostics.aggregate(rows, cfg, identity)
        updates = [r for r in rows if r['event'] == 'batch' and r['mix_committed']]
        require(len(updates) == 4 and all(r['student_bn_increments'] == 2 and r['forwards'] == ['teacher', 'student', 'student']
                and r['teacher_check']['no_grad'] and r['strong_input_verified'] and r['bn_restored']
                for r in updates) and sum(r['event'] == 'model_check' for r in rows) == 4, 'Missing audit')
        environment = read(root/'config.json')['environment']
        print('additional params', environment['additional_parameters'], 'peak MiB',
              max(r['peak_allocated_mib'] for r in updates), 'seconds/update', sum(r['seconds'] for r in updates)/4)
        live = [r['live_mib'] for r in updates]
        print('post-step live MiB', live)
        if all(a < b for a, b in zip(live, live[1:])):
            print('CHECK: persistent allocation grew at every step. Inspect before formal training.')
        print(root, 'positive updates', stats['positive_target_updates'], 'effective', stats['effective_target_pixels'])
        if not stats['positive_target_updates']:
            print('UNVERIFIED: zero target contribution. Check later positive updates without changing q.')
        if cfg['ablation'] == 'M1_M2':
            require(all(r['shared_affinity'] for r in updates), 'Missing A1 sharing audit')
            print('fallback', [r['fallback_fraction'] for r in updates],
                  'max support/weight changes', [(r['support_delta_max'], r['weight_delta_max']) for r in updates])
            if not stats['structure_pixels'] or not any(r['weight_delta_max'] for r in updates):
                print('UNVERIFIED: no observed structural contribution to target weights.')


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = cli.add_subparsers(dest='action', required=True)
    for name in ('queue', 'accept', 'diagnose', 'teacher', 'lock', 'test', 'summary'):
        p = subs.add_parser(name, allow_abbrev=False)
        if name in ('queue', 'accept'):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument('--plan', action='store_true')
            mode.add_argument('--run', action='store_true')
            p.add_argument('--tag', required=name == 'accept')
        if name == 'queue':
            p.add_argument('--task', choices=(*ORDER, 'all'))
            p.add_argument('--variant', choices=(*VARIANTS, 'all'))
            p.add_argument('--smoke', action='store_true')
            p.add_argument('--from', dest='start', type=int, default=1)
            p.add_argument('--to', type=int)
        if name in ('diagnose', 'lock', 'teacher'):
            p.add_argument('--run-map', help='JSON object, e.g. {"C2/M1": "/absolute/sibling"}')
        if name == 'diagnose':
            p.add_argument('--plots', action='store_true')
        if name == 'teacher':
            p.add_argument('--task', choices=ORDER, default='C2')
            p.add_argument('--variant', choices=GROUPS, default='baseline')
            p.add_argument('--student-proxy', action='store_true')
        if name in ('test', 'summary'):
            p.add_argument('--manifest', required=True)
        if name == 'lock':
            p.add_argument('--tag', required=True)
    args = cli.parse_args()
    if args.action == 'queue':
        return queue(args)
    if args.action == 'accept':
        return accept(args)
    run(args)


if __name__ == '__main__':
    main()
