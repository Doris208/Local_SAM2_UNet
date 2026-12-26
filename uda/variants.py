"""Strict variant identity and factory. Keep the trusted baseline and DINO files intact."""
from hashlib import sha256
import math

from uda import models
from uda.config import HIERA, PROJECT, _fields, _read, require, switches

SETTINGS = PROJECT / 'configs/_base_/uda/structure.py'
VERSION = 'hiera-transition-evidence-v1'
FILES = ('SAM2UNet.py', 'sam2_configs/sam2_hiera_l.yaml', 'sam2/modeling/backbones/hieradet.py',
         'sam2/build_sam.py', 'uda/models.py', 'uda/variants.py', 'uda/structure.py', 'uda/reliability.py',
         'uda/runner.py', 'uda/runtime.py', 'uda/mecm.py', 'uda/teacher.py', 'uda/data.py', 'uda/srcs.py',
         'uda/schedule.py', 'uda/train_config.py', 'uda/checkpoint.py', 'utils/losses.py', 'uda/config.py',
         'datasets/transforms.py', 'datasets/uda_dataset.py', 'datasets/rs_dataset.py', 'datasets/rs_views.py',
         'utils/inference.py', 'utils/metrics.py')


def options(variant):
    flags = switches(variant)
    raw = _read(SETTINGS, 'relation M1 M2')
    _fields(raw['relation'], 'tau eps mass_scale', 'relation')
    _fields(raw['M1'], 'width groups lambda_init', 'M1')
    _fields(raw['M2'], 'evidence_loss min_neighbors affinity dominance structure_mix discount', 'M2')
    a, b, r = raw['M1'], raw['M2'], raw['relation']
    for section in raw.values():
        for key, value in section.items():
            expected = int if key in ('width', 'groups', 'min_neighbors') else float
            require(type(value) is expected and math.isfinite(value) and value > 0, f'Invalid {key}')
    require(a['width'] == 16 and not a['width'] % a['groups'] and a['lambda_init'] < 1
            and b['min_neighbors'] <= 8 and b['discount'] <= .5 and r['eps'] < 1
            and all(b[k] <= 1 for k in ('affinity', 'dominance', 'structure_mix', 'evidence_loss')),
            'Invalid structure or evidence bounds')
    return {k: v for k, v in raw.items() if k == 'relation' or flags[k]}


def definition(backbone, source, variant='baseline', seed=2026):
    spec, weights = models.definition(backbone, source)
    if variant != 'baseline':
        require(backbone == HIERA and seed == 2026, 'Expected Hiera Large, seed 2026')
        spec.update(model_name='StructuralSAM2UNet', ablation=variant, variant_version=VERSION,
                    modules=switches(variant), options=options(variant), module_seed=seed,
                    structure_source={'M1': 'adapter_only', 'M2': 'raw_hiera', 'M1_M2': 'm1_shared'}[variant],
                    implementation_sha256={p: sha256((PROJECT/p).read_bytes()).hexdigest() for p in FILES})
    return spec, weights


def identify(model, source, requested=None):
    if 'ablation' not in model:
        return models.identify(model, source, requested)
    require(requested in (None, HIERA) and model == definition(HIERA, source, model['ablation'])[0],
            'Wrong or changed structural model identity')
    return HIERA


def build_student(model, source, num_classes, checkpoint_path=None):
    if 'ablation' not in model:
        return models.build_student(model, source, num_classes, checkpoint_path)
    identify(model, source)
    from uda.structure import StructuralSAM2UNet
    return StructuralSAM2UNet(checkpoint_path, num_classes, model)
