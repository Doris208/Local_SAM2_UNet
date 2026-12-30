"""Train A4 M1 V2 directly from SAM2 pretraining at Blocks 2, 8 and 44."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda import checkpoint as ck, config, evaluation, mecm, runner, train_config as tc, variants
from uda.config import HIERA, PROJECT, require
from utils import logging_utils

DIRECTION = 'potsdamRGB2vaihingenIRRG'
CONFIG = f'configs/sam2_unet/{DIRECTION}_sam2_unet_M1.py'
SPEC = dict(variant_version='a4-m1-pool-first-pure-classmix-v2', active_blocks=[2, 8, 44])


def validation_summary(commits, classes):
    best = max(commits, key=lambda row: row[ck.METRIC])
    metrics = best['metrics']
    scores = dict(zip(classes, metrics['per_class']))
    low = metrics['confusion_matrix'][classes.index('low_vegetation')]
    late = commits[-10:]

    def pct(value):
        return None if value is None else 100*value

    return dict(split='A4 Target Val', best_iter=best['iter'], best_mIoU_pct=pct(best[ck.METRIC]),
                last_mIoU_pct=pct(commits[-1][ck.METRIC]),
                last10_mean_mIoU_pct=pct(math.fsum(row[ck.METRIC] for row in late)/len(late)),
                best_IoU_pct={name: pct(row['iou']) for name, row in scores.items()},
                car_precision_pct=pct(scores['car']['precision']), car_recall_pct=pct(scores['car']['recall']),
                low_to_impervious_pct=100*low[classes.index('impervious_surface')]/sum(low) if sum(low) else None)


class V2Session(runner.Session):
    def prepare(self, task):
        model = self.cfg['model']
        self.logger.info('A4 M1 V2 | active_blocks=%s | %s', model['active_blocks'], self.work)
        super().prepare(task)

    def event(self, event, **values):
        super().event(event, **values)
        if event == 'completed' and self.validations:
            summary = validation_summary(self.validations, self.cfg['classes'])
            try:
                logging_utils.write_json(self.work/'summary.json', summary)
            except OSError as exc:
                self.logger.warning('Training completed, could not write summary.json: %s', exc)


@contextmanager
def configured():
    """Bind the shared V2 network and ClassMix forward for this one formal run."""
    base = config.plan(config.load_config(CONFIG), 'uda')['work_dir']
    work = base + datetime.now().strftime('_A4_M1_v2_%Y%m%d_%H%M%S_%f')
    args = tc.parser().parse_args([CONFIG, '--mode', 'uda', '--backbone', HIERA,
                                   '--run-purpose', 'train', '--work-dir', work])
    define, method = variants.definition, tc.uda_recipe
    backward, summarize = mecm.mix_backward, mecm.summarize
    render = logging_utils.module_lines
    files = {path: ck.file_digest(PROJECT/path) for path in ('tools/a4_m1_model.py', 'tools/a4_m1_v2.py')}

    def definition(backbone, source, variant='baseline', seed=2026):
        require((backbone, variant, source['domain'], source['view']) == (HIERA, 'M1', 'potsdam', 'rgb'),
                'Expected A4 M1 V2 Hiera Large Student')
        model, weights = define(backbone, source, variant, seed)
        model.update(deepcopy(SPEC), model_name='A4M1V2', task_id='A4', direction=DIRECTION, mode='uda',
                     transition_slots=list(SPEC['active_blocks']))
        model['implementation_sha256'].update(files)
        return model, weights

    def recipe(size, variant='baseline'):
        return dict(method(size, variant), **deepcopy(SPEC))

    def build_student(model, source, num_classes, checkpoint_path=None):
        from tools.a4_m1_model import A4M1V2
        variants.identify(model, source, HIERA)
        return A4M1V2(checkpoint_path, num_classes, model)

    def mix(*args, **kwargs):
        from tools.a4_m1_model import mixed_backward
        return mixed_backward(backward, *args, **kwargs)

    def summary(stats, variant='baseline'):
        out = summarize(stats, variant)
        for block, row in zip(SPEC['active_blocks'], out.get('transitions', ())):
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
        require(cfg['task_id'] == 'A4' and cfg['name_dataset'] == DIRECTION
                and cfg['modules'] == {'M1': True, 'M2': False} and not cfg['target_test_enabled'],
                'Expected A4 Potsdam RGB to Vaihingen IRRG with M1 only')
        yield task, cfg
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('action', choices=['run'])
    cli.parse_args()
    with configured() as (task, cfg):
        runner.run(task, cfg)
