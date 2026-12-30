"""Train the original M1 V2 on selected transfer directions, one process per direction."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.a4_m1_v2 import SPEC as A4_SPEC
from uda import checkpoint as ck, config, evaluation, mecm, run_io, runner, train_config as tc, variants
from uda.config import HIERA, PROJECT, require
from uda.protocol import mean
from utils import logging_utils


# Fixed queue order. The two views of a target must stay separate even with the same source.
TASKS = {
    'A1': ('vaihingenIRRG2potsdamIRRG', ('vaihingen', 'irrg'), ('potsdam', 'irrg')),
    'A3': ('vaihingenIRRG2potsdamRGB', ('vaihingen', 'irrg'), ('potsdam', 'rgb')),
    'C1': ('goji30IRRG2goji26IRRG', ('HN_30', 'irrg'), ('ZN_26', 'irrg')),
    'C2': ('goji26IRRG2goji30IRRG', ('ZN_26', 'irrg'), ('HN_30', 'irrg')),
    'C3': ('goji26IRRG2goji30RGB', ('ZN_26', 'irrg'), ('HN_30', 'rgb')),
}
FILES = ('tools/a4_m1_model.py', 'tools/a4_m1_v2.py', 'tools/m1_v2_transfer.py')


def validation_summary(commits, cfg):
    # Committed rows are chronological, so max retains the first strict best.
    best = max(commits, key=lambda row: row[ck.METRIC])
    metrics = best['metrics']
    scores = dict(run_io.class_rows(metrics, cfg))
    late = commits[-10:]
    classes = cfg['classes']

    def pct(value):
        return None if value is None else 100*value

    result = dict(task_id=cfg['task_id'], direction=cfg['name_dataset'],
                  variant_version=cfg['model']['variant_version'], split='target_val',
                  best_iter=best['iter'], best_mIoU_pct=pct(best[ck.METRIC]),
                  last_mIoU_pct=pct(commits[-1][ck.METRIC]),
                  last10_mean_mIoU_pct=pct(mean(row[ck.METRIC] for row in late)),
                  best_OA_pct=pct(metrics['OA']), best_mF1_pct=pct(metrics['mF1']),
                  best_IoU_pct={name: pct(row['iou']) for name, row in scores.items()},
                  last10_mean_IoU_pct={
                      name: pct(mean(row['metrics']['per_class'][i]['iou'] for row in late))
                      for i, name in enumerate(classes)})
    if cfg['group'] == 'ngmseg':
        result.update({f'best_{key}_pct': pct(value) for key, value in run_io.grouped_scores(metrics, cfg).items()})
    elif cfg['group'] == 'isprs':
        low = metrics['confusion_matrix'][classes.index('low_vegetation')]
        result.update(car_precision_pct=pct(scores['car']['precision']), car_recall_pct=pct(scores['car']['recall']),
                      low_to_impervious_pct=pct(low[classes.index('impervious_surface')]/sum(low)) if sum(low) else None)
    return result


class V2Session(runner.Session):
    def prepare(self, task):
        self.logger.info('%s M1 V2 | %s | active_blocks=%s | %s', self.cfg['task_id'], self.cfg['name_dataset'],
                         self.cfg['model']['active_blocks'], self.work)
        super().prepare(task)

    def event(self, event, **values):
        super().event(event, **values)
        if event == 'completed' and self.validations:
            summary = validation_summary(self.validations, self.cfg)
            try:
                logging_utils.write_json(self.work/'summary.json', summary)
            except OSError as exc:
                self.logger.warning('Training completed, could not write summary.json: %s', exc)


@contextmanager
def configured(task_id):
    direction, src, tgt = TASKS[task_id]
    path = f'configs/sam2_unet/{direction}_sam2_unet_M1.py'
    base = config.plan(config.load_config(path), 'uda')['work_dir']
    work = base + datetime.now().strftime(f'_{task_id}_M1_v2_%Y%m%d_%H%M%S_%f')
    args = tc.parser().parse_args([path, '--mode', 'uda', '--backbone', HIERA,
                                   '--run-purpose', 'train', '--work-dir', work])
    spec = deepcopy(A4_SPEC)
    files = {name: ck.file_digest(PROJECT/name) for name in FILES}
    define, method = variants.definition, tc.uda_recipe
    backward, summarize = mecm.mix_backward, mecm.summarize
    render = logging_utils.module_lines

    def domain_view(data):
        return data['domain'], data['view']

    def definition(backbone, source, variant='baseline', seed=2026):
        require((backbone, variant, domain_view(source)) == (HIERA, 'M1', src),
                f'Expected {task_id} M1 V2 Hiera Large Student')
        model, weights = define(backbone, source, variant, seed)
        model.update(deepcopy(spec), model_name='A4M1V2', task_id=task_id, direction=direction, mode='uda',
                     transition_slots=list(spec['active_blocks']))
        model['implementation_sha256'].update(files)
        return model, weights

    def recipe(size, variant='baseline'):
        return dict(method(size, variant), **deepcopy(spec))

    def build_student(model, source, num_classes, checkpoint_path=None):
        from tools.a4_m1_model import A4M1V2
        variants.identify(model, source, HIERA)
        return A4M1V2(checkpoint_path, num_classes, model)

    def mix(*args, **kwargs):
        from tools.a4_m1_model import mixed_backward
        return mixed_backward(backward, *args, **kwargs)

    def summary(stats, variant='baseline'):
        out = summarize(stats, variant)
        for block, row in zip(spec['active_blocks'], out.get('transitions', ())):
            row['block'] = block
        return out

    def module_lines(name, stats):
        return render('M1 V2' if name == 'M1' else name, stats)

    bindings = [(variants, 'definition', definition), (tc, 'definition', definition),
                (tc, 'uda_recipe', recipe), (variants, 'build_student', build_student),
                (evaluation, 'build_student', build_student), (mecm, 'mix_backward', mix),
                (mecm, 'summarize', summary), (logging_utils, 'module_lines', module_lines),
                (runner, 'Session', V2Session)]
    saved = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, value in bindings:
            setattr(module, name, value)
        task, cfg = tc.resolve(args)
        require(cfg['task_id'] == task_id and cfg['name_dataset'] == direction
                and domain_view(cfg['source']) == src and domain_view(cfg['target']) == tgt
                and domain_view(cfg['target_val']) == tgt and cfg['modules'] == {'M1': True, 'M2': False}
                and not cfg['target_test_enabled'], f'Unexpected {task_id} M1 V2 configuration for {direction}')
        yield task, cfg
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('action', choices=['run'])
    cli.add_argument('--tasks', nargs='+', action='extend', choices=tuple(TASKS))
    args = cli.parse_args()
    selected = args.tasks or list(TASKS)
    if len(selected) != len(set(selected)):
        cli.error('Duplicate task IDs are not allowed')
    if len(selected) == 1:
        with configured(selected[0]) as (task, cfg):
            print(cfg['task_id'], cfg['name_dataset'], cfg['work_dir'], flush=True)
            runner.run(task, cfg)
        return

    queue = [task_id for task_id in TASKS if task_id in selected]
    for i, task_id in enumerate(queue, 1):
        print(f'[{i}/{len(queue)}] {task_id} M1 V2 | {TASKS[task_id][0]}', flush=True)
        subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'run', '--tasks', task_id],
                       check=True)


if __name__ == '__main__':
    main()
