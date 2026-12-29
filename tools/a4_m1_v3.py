"""Train one A4 Hiera Large UDA student with M1 V3."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from functools import partial
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda import checkpoint as ck, config, evaluation, mecm, runner, train_config as tc, variants
from uda.config import HIERA, require
from utils.logging_utils import module_lines, write_json

DIRECTION = 'potsdamRGB2vaihingenIRRG'
CONFIG = f'configs/sam2_unet/{DIRECTION}_sam2_unet_M1.py'
SPEC = dict(model_name='A4M1V3', variant_version='a4-m1-v3-stage-structure-v1',
            task_id='A4', direction=DIRECTION, mode='uda', ablation='M1', modules=dict(M1=True, M2=False),
            structure_source='input_directional_pyramid', injection='after_block_before_cache',
            after_blocks=[1, 7, 43], options=dict(M1=dict(
                channels=[144, 288, 576], strides=[4, 8, 16], directions_yx=[[0, 1], [1, 0], [1, 1], [1, -1]],
                radii=[1, 3], pool=['mean', 'max'], prior_dim=16, hidden_dim=64, local_kernel=3,
                tokens=[0, 16, 16], heads=1, gate_paths=[2, 3, 3], alpha_init=[.03, .05, .05],
                alpha_max=.2, layer_norm_eps=1e-5, gate_init_std=.01, mix_policy='per_image_same_origin_pure_cells',
                stats_schema='a4_m1_v3_stage_v1')))


def stage_summary(original, stats, variant='baseline', *, after_blocks=SPEC['after_blocks']):
    out = original(stats, variant)
    if variant != 'M1' or not stats['updates']:
        return out
    del out['transitions']
    out['v3_stages'] = []
    for i, block in enumerate(after_blocks):
        change, base, keep, active, detail, total, region, alpha = stats['transition_sums'][8*i:8*i+8]
        out['v3_stages'].append(dict(after_block=block, residual_ratio=change/base if base else None,
                                     keep_mean=keep/active if active else None,
                                     detail_mean=detail/active if active else None,
                                     region_mean=region/active if active else None,
                                     active_fraction=active/total if total else None,
                                     alpha_mean=alpha/stats['updates']))
    return out


def summarize_validation(commits):
    # The runner appends only committed validations, including inherited history.
    chosen = max(commits, key=lambda r: r[ck.METRIC])
    metrics = chosen['metrics']
    classes = metrics['per_class']
    low = metrics['confusion_matrix'][2]
    best = 100*chosen[ck.METRIC]
    late = 100*math.fsum(r[ck.METRIC] for r in commits[-10:])/10

    def pct(value):
        return None if value is None else 100*value

    return dict(split='A4 Target Val', best_iter=chosen['iter'], best_mIoU_pct=best,
                best_IoU_pct={k: pct(row['iou']) for k, row in zip(config.CLASSES['isprs'], classes)},
                best_OA_pct=pct(metrics['OA']), best_mF1_pct=pct(metrics['mF1']),
                car_precision_pct=pct(classes[4]['precision']), car_recall_pct=pct(classes[4]['recall']),
                low_to_impervious_pixels=low[0], low_to_impervious_pct=100*low[0]/sum(low) if sum(low) else None,
                last_mIoU_pct=100*commits[-1][ck.METRIC], last10_mean_mIoU_pct=late,
                curve=[dict(iter=r['iter'], mIoU_pct=100*r[ck.METRIC]) for r in commits],
                historical_reference_pct=dict(baseline_best=64.7854, v2_best=64.9500,
                                              baseline_last10=63.9335, v2_last10=64.4034),
                best_delta_pp=dict(baseline=best-64.7854, v2=best-64.9500),
                last10_delta_pp=dict(baseline=late-63.9335, v2=late-64.4034),
                scope='Single seed, A4 development validation only')


class V3Session(runner.Session):
    def event(self, event, **values):
        super().event(event, **values)
        version = self.cfg['model'].get('display_version', 'V3')
        if event == 'mix_train':
            self.logger.info(module_lines(f'M1 {version}', {'v3_stages': values['window']['v3_stages']}))
        elif event == 'completed' and self.validations:
            summary = summarize_validation(self.validations)
            if version == 'V3.1':
                summary['historical_reference_pct'].update(v3_best=64.7309, v3_last10=63.9282)
                summary['best_delta_pp']['v3'] = summary['best_mIoU_pct'] - 64.7309
                summary['last10_delta_pp']['v3'] = summary['last10_mean_mIoU_pct'] - 63.9282
            summary.update(work_dir=str(self.work), best_path=str(self.work/self.p['best']['path']))
            try:
                write_json(self.work/'summary.json', summary)
            except OSError as exc:
                self.logger.warning('Training completed, could not write summary.json: %s', exc)


@contextmanager
def configured_v3(resume=None, *, spec=SPEC):
    """Bind the V3 model and ClassMix forward only for this A4 training call."""
    task = config.load_config(CONFIG)
    base = config.plan(task, 'uda')['work_dir']
    version = spec.get('display_version', 'V3')
    prefix = base + '_A4_M1_' + version.lower().replace('.', '_') + '_'
    work = prefix + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    args = [CONFIG, '--mode', 'uda', '--backbone', HIERA, '--work-dir', work]
    if resume is not None:
        require(re.fullmatch(re.escape(prefix)+r'\d{8}_\d{6}_\d{6}/latest\.pth', resume),
                f'Expected an A4 {version} formal latest.pth')
        args += ['--resume-from', resume]

    plan, define, build = config.plan, variants.definition, variants.build_student
    method, backward, summarize = tc.uda_recipe, mecm.mix_backward, mecm.summarize

    def task_plan(task, *args, **kwargs):
        info = plan(task, *args, **kwargs)
        if info['config'] == CONFIG:
            info['structure_source'] = spec['structure_source']
        return info

    def definition(backbone, source, variant='baseline', seed=2026):
        model, weights = define(backbone, source, variant, seed)
        if (backbone, variant, source['domain'], source['view']) == (HIERA, 'M1', 'potsdam', 'rgb'):
            model.update(deepcopy(spec))
        return model, weights

    def recipe(size, variant='baseline'):
        result = method(size, variant)
        if variant == 'M1':
            result.update(variant_version=spec['variant_version'], options=deepcopy(spec['options']))
        return result

    def student(model, source, num_classes, checkpoint_path=None):
        if model['model_name'] != spec['model_name']:
            return build(model, source, num_classes, checkpoint_path)
        from tools.a4_m1_v3_model import network_type
        return network_type()(checkpoint_path, num_classes, model)

    def mix(*args, **kwargs):
        from tools.a4_m1_v3_model import mixed_backward
        return mixed_backward(backward, *args, **kwargs)

    bindings = [(config, 'plan', task_plan), (tc, 'plan', task_plan), (evaluation, 'plan', task_plan),
                (variants, 'definition', definition), (tc, 'definition', definition), (tc, 'uda_recipe', recipe),
                (variants, 'build_student', student), (evaluation, 'build_student', student),
                (mecm, 'mix_backward', mix),
                (mecm, 'summarize', partial(stage_summary, summarize, after_blocks=spec['after_blocks'])),
                (runner, 'Session', V3Session)]
    saved = [(module, key, getattr(module, key)) for module, key, _ in bindings]
    try:
        for module, key, value in bindings:
            setattr(module, key, value)
        task, cfg = tc.resolve(tc.parser().parse_args(args))
        require(cfg['task_id'] == 'A4' and cfg['name_dataset'] == DIRECTION and cfg['modules'] == spec['modules']
                and cfg['model']['model_name'] == spec['model_name'] and not cfg['target_test_enabled'],
                'Expected A4 Potsdam RGB to Vaihingen IRRG with M1 only')
        yield task, cfg
    finally:
        for module, key, value in saved:
            setattr(module, key, value)
        # The training stream imports plan lazily during runner.run.
        data = sys.modules.get('uda.data')
        if getattr(data, 'plan', None) is task_plan:
            data.plan = plan


def main(spec=SPEC):
    version = spec.get('display_version', 'V3')
    cli = argparse.ArgumentParser(description=f'Train one A4 Hiera Large UDA student with M1 {version}.',
                                  allow_abbrev=False)
    cli.add_argument('action', choices=['run'])
    cli.add_argument('--resume-from', help=f'Explicit A4 {version} formal latest.pth')
    args = cli.parse_args()
    with configured_v3(args.resume_from, spec=spec) as (task, cfg):
        print(f'A4 M1 {version}', cfg['name_dataset'], cfg['work_dir'], flush=True)
        runner.run(task, cfg)


if __name__ == '__main__':
    main()
