"""A4 only. python -B tools/a4_m1_v2.py {plan,replay,smoke,run}"""
import argparse
from contextlib import contextmanager
from datetime import datetime
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import re
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import a4_m1_replay as val
from uda import checkpoint as ck, diagnostics, evaluation, mecm, protocol, run_io, runner, train_config as tc, variants
from uda.config import EXPERIMENTS, HIERA, PROJECT, load_config, plan, require
from utils.logging_utils import write_json

VERSION = 'a4-m1-pool-first-pure-classmix-v2'
FILES = ('tools/a4_m1_v2.py', 'tools/a4_m1_model.py', 'tools/a4_m1_replay.py', 'tools/check_a4_m1_v2.py')
PRETRAIN = '/root/shared-nvme/weights/sam2_hiera_large.pt'


def mapping(blocks):
    return [dict(block=b, module=j, channels=144 << val.BLOCKS.index(b), scale=1 << val.BLOCKS.index(b),
                 grid=4 << val.BLOCKS.index(b)) for j, b in enumerate(blocks)]


def check_task(cfg):
    require(cfg['task_id'] == 'A4' and cfg['name_dataset'] == val.DIRECTION and cfg['config'] == val.CONFIG
            and cfg['mode'] == 'uda' and cfg.get('backbone', HIERA) == HIERA and cfg['ablation'] == 'M1'
            and cfg['modules'] == {'M1': True, 'M2': False} and cfg['seed'] == 2026
            and [(cfg[r]['domain'], cfg[r]['view']) for r in ('source', 'target')]
            == [('potsdam', 'rgb'), ('vaihingen', 'irrg')] and cfg['target_test_enabled'] is False,
            'Expected only A4 Potsdam RGB -> Vaihingen IRRG Hiera Large UDA M1')
    require(cfg['precision'] == 'bf16' and cfg['data']['train_batch_size'] == cfg['uda']['target_batch_size'] == 4
            and cfg['optimizer'] == dict(type='AdamW', lr=.0006, weight_decay=.01, betas=[.9, .999])
            and cfg['model']['options'] == cfg['uda']['options'] == dict(
                relation=dict(tau=.2, eps=1e-6, mass_scale=4.), M1=dict(width=16, groups=4, lambda_init=.1))
            and cfg['hiera_checkpoint'] == (None if cfg['resume_from'] else PRETRAIN),
            'Changed A4 recipe or initialization')


def arguments(tag, smoke, resume=None):
    require(re.fullmatch(r'v2_\d{8}_\d{6}_\d{6}', tag), 'Invalid V2 run tag')
    base = plan(load_config(val.CONFIG), 'uda', max_iters=4 if smoke else 15000)
    args = [val.CONFIG, '--mode', 'uda', '--backbone', HIERA]
    if smoke:
        work = PurePosixPath(EXPERIMENTS)/'smoke'/tag/PurePosixPath(base['work_dir']).name
        args += ['--run-purpose', 'smoke', '--max-iters', '4', '--val-interval', '2',
                 '--checkpoint-interval', '2', '--trace-batches']
    else:
        work = base['work_dir']+'_'+tag
    if resume:
        require(not smoke and re.fullmatch(re.escape(base['work_dir'])+r'_v2_\d{8}_\d{6}_\d{6}/latest\.pth',
                                           str(resume)), 'Resume requires explicit A4 V2 formal latest.pth')
        args += ['--resume-from', str(resume)]
    return tc.parser().parse_args(args+['--work-dir', str(work)])


@contextmanager
def configured(blocks, tag, smoke, resume=None):
    """Scope the factory and its imported aliases to this single resolved A4 task."""
    blocks = tuple(blocks)
    require(blocks in val.LAYOUTS, 'Invalid physical block layout')
    args = arguments(tag, smoke, resume)
    task, original = tc.resolve(args)
    check_task(original)
    tc.check_common(original)
    define, method = variants.definition, tc.uda_recipe
    summarize, validate = mecm.summarize, mecm.validate_stats
    sha = {name: ck.file_digest(PROJECT/name) for name in FILES}

    def definition(backbone, source, variant='baseline', seed=2026):
        require((backbone, variant, seed, source['domain'], source['view']) ==
                (HIERA, 'M1', 2026, 'potsdam', 'rgb'), 'Wrong V2 factory request')
        spec, weights = define(backbone, source, variant, seed)
        spec.update(model_name='A4M1V2', variant_version=VERSION, active_blocks=list(blocks),
                    direction=val.DIRECTION, task_id='A4', mode='uda', transition_slots=list(val.BLOCKS))
        spec['implementation_sha256'].update(sha)
        return spec, weights

    def recipe(size, variant='baseline'):
        require(size == 4 and variant == 'M1', 'Wrong A4 V2 recipe')
        return dict(method(size, variant), variant_version=VERSION, active_blocks=list(blocks))

    def build_student(model, source, num_classes, checkpoint_path=None):
        require(model == cfg['model'] and num_classes == 5 and checkpoint_path in (None, PRETRAIN),
                'Wrong V2 Student identity or initialization')
        variants.identify(model, source, HIERA)
        from tools.a4_m1_model import A4M1V2
        return A4M1V2(checkpoint_path, num_classes, model)

    def validate_slots(stats, steps, variant='baseline'):
        validate(stats, steps, variant)
        for s, block in enumerate(val.BLOCKS):
            slot = stats['transition_sums'][8*s:8*s+8]
            if block not in blocks:
                require(not any(slot), f'Nonzero inactive Block {block} statistics')

    def summary(stats, variant='baseline'):
        out = summarize(stats, variant)
        if 'transitions' in out:
            out['transitions'] = [dict(record, block=b) for b, record in zip(val.BLOCKS, out['transitions'])
                                  if b in blocks]
        return out

    bindings = [(variants, 'definition', definition), (tc, 'definition', definition),
                (tc, 'uda_recipe', recipe), (variants, 'build_student', build_student),
                (evaluation, 'build_student', build_student), (mecm, 'validate_stats', validate_slots),
                (mecm, 'summarize', summary)]
    previous = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, fn in bindings:
            setattr(module, name, fn)
        _, cfg = tc.resolve(args)
        check_task(cfg)
        tc.check_common(cfg)
        variants.identify(cfg['model'], cfg['source'], HIERA)
        require(all(cfg[k] == v for k, v in original.items() if k not in ('model', 'uda', 'recipe_sha256'))
                and cfg['recipe_sha256'] != original['recipe_sha256'], 'Unexpected V2 plan difference')
        yield task, cfg
    finally:
        for module, name, fn in previous:
            setattr(module, name, fn)


def describe(cfg):
    return dict(version=VERSION, experiment=cfg['experiment_id'], purpose=cfg['run_purpose'],
                mapping=mapping(cfg['model']['active_blocks']), recipe_sha256=cfg['recipe_sha256'],
                model_sha256=protocol.digest(cfg['model']), steps=cfg['runner']['max_iters'],
                schedule=cfg['lr_scheduler'], selection=cfg['selection'], work_dir=cfg['work_dir'],
                target_test_enabled=cfg['target_test_enabled'], initialization=cfg['hiera_checkpoint'],
                resume_from=cfg['resume_from'])


def train(report, decision, smoke, resume):
    if smoke:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    from tools.a4_m1_model import A4M1V2, mixed_backward
    blocks = tuple(decision['active_blocks'])
    with configured(blocks, report.name, smoke, resume) as (task, cfg):
        work = Path(cfg['work_dir'])
        if not smoke:
            proof = protocol.read(report/'smoke.json')
            require(proof['model_sha256'] == protocol.digest(cfg['model']) and proof['strict_reload']
                    and proof['latest_verified'] and proof['validation_steps'] == [2, 4],
                    'Formal model differs from the verified smoke model')
        print('A4 V2', describe(cfg), flush=True)
        original_session, backward = runner.Session, mecm.mix_backward

        class Session(original_session):
            def prepare(self, task):
                super().prepare(task)
                require(self.selection_identity['sha256'] == decision['selection_sha256']
                        and self.initialization == decision['sources']['M1']['initialization'],
                        'V2 data or initialization differs from replay')
                require(all(isinstance(m, A4M1V2) and m.active_blocks == blocks for m in (self.model, self.teacher)),
                        'V2 factory did not reach both networks')
                self.logger.info('A4 M1 V2 Student + EMA Teacher %s', describe(cfg))
                self.event('a4_m1_v2', layout=mapping(blocks), replay_sha256=decision['replay_sha256'],
                           variant_version=VERSION, student='A4M1V2', teacher='A4M1V2')
                if self.audit:
                    def verify_role(module, inputs, kwargs, output):
                        mixed = module is self.model and module.training and not kwargs.get('details', False)
                        require((kwargs.get('mix_source') is not None) == mixed,
                                'Only the strong Student may receive the ClassMix origin')
                    for net in (self.model, self.teacher):
                        net.register_forward_hook(verify_role, with_kwargs=True)

        try:
            runner.Session = Session
            mecm.mix_backward = partial(mixed_backward, backward)
            runner.run(task, cfg)
        finally:
            runner.Session, mecm.mix_backward = original_session, backward
        rows, state, _, identity, _ = diagnostics.history(work)
        steps = [2, 4] if smoke else list(val.STEPS)
        actual = [r['iter'] for r in run_io.committed_vals(rows)]
        require(actual == steps, f'{work}: missing steps {sorted(set(steps)-set(actual))}, actual {actual}')
        require((work/'val_history.csv').is_file() and (work/'latest.pth').is_file(), 'Missing training outputs')
        details = describe(cfg)
        if smoke:
            batches = [r for r in rows if r['event'] == 'batch' and r['status'] == 'updated']
            require(len(batches) == 4 and all(r['teacher_check']['no_grad'] and r['teacher_unchanged']
                    and r['strong_input_verified'] and r['forwards'] == ['teacher', 'student', 'student']
                    and [m['block'] for m in r['v2_mix']] == list(blocks) and r['scheduler_step'] == r['iter']
                    and all(m['retained_cross_edges'] == 0 for m in r['v2_mix']) for r in batches)
                    and sum(r['event'] == 'model_check' for r in rows) == 4, 'Incomplete V2 smoke trace')
            latest = ck.load_file(work/'latest.pth', 'latest', 'uda')
            ck.validate_latest(latest, cfg, identity, resume=False)
            require(latest['progress'] == state['progress'], 'Smoke latest differs from run state')
            from tools.check_a4_m1_v2 import reject
            for other in val.LAYOUTS:
                if other != blocks:
                    wrong = dict(latest['source_identity']['model'], active_blocks=list(other))
                    reject(ck.validate_header, dict(latest, source_identity=dict(latest['source_identity'],
                                                                              model=wrong)), 'latest', 'uda')
            del latest
            details.update(mix=[r['v2_mix'] for r in batches], latest_verified=True)
        _, _, path, sha, best, _ = val.evidence(val.CONFIG, work, cfg)
        student = evaluation.student_from_best(best, 'cuda')
        require(isinstance(student, A4M1V2) and student.active_blocks == blocks, 'Wrong reloaded Student')
        details.update(best_path=str(path), best_sha256=sha, strict_reload=True, validation_steps=actual)
        write_json(report/('smoke.json' if smoke else 'formal.json'), details)


def _run_stage(fn, args, error_log):
    try:
        fn(*args)
    except Exception:
        # Keep the full chain, including the historical run path from replay().
        details = traceback.format_exc()
        try:
            protocol.write_text(error_log, details)
        except OSError:
            print(details, file=sys.stderr, flush=True)
            raise
        raise SystemExit(1) from None


def isolated(fn, report, *args):
    # The Linux coordinator never initializes CUDA. Preserve the runner's forked
    # DataLoader workers, including the smoke guard on target-train label paths.
    require('torch' not in sys.modules, 'CUDA stages must start in a clean process')
    error_log = report / f'{fn.__name__}_error.log'
    process = multiprocessing.get_context('fork').Process(
        target=_run_stage, args=(fn, (report, *args), error_log))
    process.start()
    process.join()
    if process.exitcode != 0:
        message = f'{fn.__name__} failed (exit {process.exitcode}), stopping A4 pipeline'
        if error_log.is_file():
            message += f'\n{error_log}\n{error_log.read_text(encoding="utf-8")}'
        elif process.exitcode < 0:
            message += f'\nChild terminated by signal {-process.exitcode}'
        raise RuntimeError(message)


def preflight(report, decision):
    from tools.check_a4_m1_v2 import gpu_checks
    gpu_checks(configured, mapping, report, decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('action', choices=['plan', 'replay', 'smoke', 'run'])
    parser.add_argument('--decision', type=Path, help='Revalidate this decision.json and adjacent replay.json')
    parser.add_argument('--resume-from', type=Path, help='Explicit V2 formal latest.pth, requires --decision')
    args = parser.parse_args()
    require(not args.decision or (args.action in ('run', 'smoke') and args.decision.name == 'decision.json'),
            '--decision requires smoke/run and an explicit decision.json')
    require(not args.resume_from or (args.action == 'run' and args.decision), 'Resume requires run --decision')
    tag = datetime.now().strftime('v2_%Y%m%d_%H%M%S_%f')
    if args.action == 'plan':
        for blocks in val.LAYOUTS:
            for smoke in (True, False):
                with configured(blocks, tag, smoke) as (_, cfg):
                    print(json.dumps(describe(cfg), allow_nan=False))
        return
    require(os.name == 'posix', 'Run CUDA stages on the Linux server')
    report = Path(EXPERIMENTS)/'results'/'A4_M1_v2'/tag
    protocol.check_output(report)
    report.mkdir(parents=True, exist_ok=False)
    print('A4 M1 V2 report', report, flush=True)
    isolated(val.replay, report, args.decision)
    if args.action == 'replay':
        return
    decision = protocol.read(report/'decision.json')
    isolated(preflight, report, decision)
    isolated(train, report, decision, True, None)
    if args.action == 'smoke':
        return
    isolated(train, report, decision, False, args.resume_from)
    runs, curves = {}, {}
    for name, source in decision['sources'].items():
        runs[name] = source['run_dir']
        curves[name] = val.curve(Path(runs[name]), decision['selection_sha256'], source['recipe_sha256'],
                                 source['sha256'])
    with configured(decision['active_blocks'], tag, False, args.resume_from) as (_, cfg):
        runs['V2'] = cfg['work_dir']
        curves['V2'] = val.curve(Path(runs['V2']), decision['selection_sha256'], cfg['recipe_sha256'],
                                 protocol.read(report/'formal.json')['best_sha256'])
    val.compare(report, curves, runs, decision)
    print('A4 M1 V2 report', report)


if __name__ == '__main__':
    main()
