"""Shared, standard-library UDA identity, manifest and result contracts."""

import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from uda import checkpoint as ck
from uda.config import (BACKBONES, COMPARISON_TASKS, DINO, DINO_NAME, EXPERIMENTS, FORMAL_ITERS, HIERA,
                        PROJECT, MODES, SELECTION, budget_tag, check_run_path, list_configs, plan, require)
from uda.models import DINO_FILES, definition
from uda.train_config import UDA_VERSION, INCOMPATIBLE, check_common, check_recipe
from utils.logging_utils import atomic_file
from utils.metrics import MulticlassConfusion


GROUPS = {'isprs': ('isprs',), 'goji': ('ngmseg',), 'comparison': ('isprs', 'ngmseg')}
REFERENCE = PROJECT / 'configs/source_only_comparison.json'
HISTORICAL_SOURCE_ITERS = 10_000  # Read-only audit of the original Source Only manifest.
RESULTS_BASE = Path(EXPERIMENTS) / 'results'
RESULTS_SUFFIX = Path('uda_targetbn_warm') / budget_tag(FORMAL_ITERS)
RESULTS = RESULTS_BASE / RESULTS_SUFFIX
LOCK_VERSION = 7
SCORES = ('mIoU', 'mF1', 'OA', 'mAcc', 'mPrecision')
SOURCE_FIELDS = ('group', 'model', 'seed', 'precision', 'deterministic', 'cudnn_benchmark', 'data',
                 'runner', 'optimizer', 'lr_scheduler', 'loss', 'evaluation', 'selection')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def decode(text):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), 'Duplicate JSON key')
        return dict(pairs)
    value = json.loads(text, object_pairs_hook=unique)
    json.dumps(value, allow_nan=False)
    return value


def read(path):
    try:
        return decode(Path(path).read_text(encoding='utf-8'))
    except ValueError as error:
        raise ValueError(f'{path}: {error}') from error


def write_text(path, text):
    with atomic_file(path, 'w') as stream:
        stream.write(text)


def table(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with atomic_file(path, 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def check_output(path):
    p = Path(path).absolute()
    require('..' not in p.parts and all(not a.is_symlink() for a in (p, *p.parents)), f'Linked output: {p}')
    require(not p.exists() or p.is_dir() and not any(p.iterdir()), f'Occupied output: {p}')
    require(not any(re.search(r'_(source_only|ema)(?:_seed_\d+)?$', a.name) or (a/'run_state.json').exists()
                    for a in (p, *p.parents)), f'Historical run path: {p}')
    return safe_output(p)


def check_reference(record):
    tid = record['train_task_id']
    expected = read(REFERENCE)[tid]
    ref = record['best']
    require(record['mode'] == 'source_only' and record['seed'] == 2026
            and record['selection_identity']['direction'] == expected['direction']
            and record['final_run_id'] == ref['run_id'] == expected['run_id']
            and ref['iter'] == expected['best_iter'] and ref['path'] == expected['best_file']
            and ref['score'] == expected['val_tile_mIoU']
            and record['selection_identity']['sha256'] == ref['selection_sha256'] == expected['selection_sha256']
            and record['sha256'] == record['best_evidence']['student_sha256'] == expected['best_sha256']
            and record['diagnostic']['iter'] == HISTORICAL_SOURCE_ITERS and record['status'] == 'completed'
            and record['chain'][-1]['events_path'] in (expected['log'], 'logs/events.jsonl'),
            f"{tid}: historical identity, budget, event log, selection or student SHA-256 mismatch")


def safe_output(path, *protected, preds_run=None):
    p = Path(path)
    require(str(path).strip() and '..' not in p.parts and not any(a.is_symlink() for a in (p, *p.parents)),
            f'Unsafe output: {p}')
    resolved = p.resolve()
    require(resolved != Path(resolved.anchor), 'Refusing filesystem root')
    if preds_run is not None:
        require(resolved == preds_run / 'preds' and (preds_run / 'run_state.json').is_file(),
                f'Expected preds/ directly under the registered training run: {preds_run}')
    for root in protected:
        if root:
            root = Path(root).resolve()
            require(resolved != root and root not in resolved.parents and resolved not in root.parents,
                    f'Output {p} overlaps protected path {root}')
    for ancestor in (resolved, *resolved.parents):
        require(not (ancestor / 'baseline_snapshot.json').exists()
                and (ancestor == preds_run or (not (ancestor / '.sam2unet-run').exists()
                                              and not (ancestor / 'run_state.json').exists())),
                f'Output inside existing run or frozen archive: {ancestor}')
    return resolved


def child(root, relative):
    root = Path(root).resolve()
    p = root / relative
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts and p != root
            and p.resolve() == p and root in p.parents, f'Unsafe relative path: {relative}')
    return p


def key(task, mode, seed, variant='baseline'):
    suffix = '' if variant == 'baseline' else '/'+variant
    return f'{task}/{mode}/seed_{seed}'+suffix


def results_root(backbone):
    require(backbone in BACKBONES, 'Unknown results backbone')
    return RESULTS if backbone == HIERA else RESULTS_BASE / DINO_NAME / RESULTS_SUFFIX


def batch_dir(group, seeds, backbone=HIERA):
    return results_root(backbone)/group/('seed_'+'_'.join(map(str, seeds)))


def fresh_dir(root, name):
    path = child(root, name)
    if path.exists():
        path = child(root, name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    return path


def result_dir(root, info, split='target_test', matrix=None, replay_id=None):
    direction, mode, seed = info['name_dataset'], info['mode'], info['seed']
    if info.get('ablation', 'baseline') != 'baseline':
        mode += '_'+info['ablation']
    if split in ('source_val', 'target_val'):
        return Path(root)/split/direction/(mode+'_'+(replay_id or '<run_id>'))
    if matrix is not None and matrix.get('result_layout') == 'run_preds':
        job = matrix['training'][key(info['task_id'], mode, seed)]
        return Path(job['run_dir']) / 'preds'
    if matrix is not None and 'result_layout' not in matrix:
        return Path(root)/'evaluations'/info['group']/direction/mode/f'seed_{seed}'/split
    return Path(root)/direction/f'{mode}_seed_{seed}'


def best_path(root, ref):
    require(isinstance(ref, dict) and type(ref['iter']) is int and ref['iter'] > 0
            and ref['run_id'] and ref == ck.best_record(ref['iter'], ref['score'], ref['run_id'], ref['selection_sha256']),
            'Invalid best record')
    p = child(root, ref['path'])
    require(p.is_file(), f'Missing best: {p}')
    return p


def check_source(src, info, task):
    p, spec = src['protocol'], info['source']
    base = read(PROJECT / 'configs/datasets' / (spec['dataset'] + '.json'))
    loader = p['loader']
    reduced = spec['dataset'] == 'ngmseg' and p['source_labels']['classes'] == base['classes']
    labels = {k: base[k] for k in ('classes', 'palette', 'ignore_index', 'ignore_color')} if reduced else base['source_labels']
    from uda.variants import definition as model_definition
    expected_model, _ = model_definition(info.get('backbone', HIERA), spec, task.get('ablation', 'baseline'))
    require(src['model'] == expected_model and src['group'] == info['group'] and src['seed'] == info['seed']
            and p['dataset_name'] == spec['dataset'] and all(p[k] == spec[k] for k in ('domain', 'view', 'channel_order'))
            and p['classes'] == info['classes'] and p['num_classes'] == 5 and p['ignore_index'] == 255
            and p['palette'] == base['palette'] and p['ignore_color'] == base['ignore_color']
            and p['source_labels'] == labels and loader['normalization'] == task['normalization']
            and loader['label_remap'] == ({} if reduced else base['loader']['label_remap'])
            and loader['val']['spatial_mode'] == 'native', 'Wrong source model, group, view or label protocol')
    policy = src['input']['policy']
    require(all(policy[k] == p[k] for k in ('domain', 'view', 'classes', 'source_labels', 'ignore_index',
                                              'channel_order', 'loader', 'clip_size'))
            and not policy['reduce_zero_label'] and src['input']['seed'] == src['seed']
            and src['input']['batch_size'] == src['data']['train_batch_size']
            and src['input']['workers'] == src['data']['num_workers']
            and src['precision'] in ('bf16', 'fp16', 'fp32') and src['data']['val_batch_size'] == 1
            and src['evaluation']['inference_mode'] == 'whole' and src['evaluation']['tile_fusion']
            and src['evaluation']['save_best'] == ck.METRIC and src['loss']['head_weights'] == [1., .4, .4]
            and src['train_samples'] > 0 and src['selection'] == SELECTION
            and all(re.fullmatch('[0-9a-f]{64}', h) for h in (src['initialization_sha256'], src['input']['spatial_sha256'])),
            'Invalid source identity or initialization')


def check_selection(identity, info, task):
    name = f"{info['task_id']}/target_val/{info['target']['root']}"
    spec = info['target']
    base = read(PROJECT / 'configs/datasets' / (spec['dataset']+'.json'))
    reduced = task['group'] == 'ngmseg' and identity['source_labels']['classes'] == base['classes']
    labels = {k: base[k] for k in ('classes', 'palette', 'ignore_index', 'ignore_color')} if reduced else base['source_labels']
    require(identity['version'] == 1 and identity['selection'] == info['selection'] == SELECTION
            and identity['group'] == info['group'] and identity['task_id'] == info['task_id'] and identity['direction'] == info['name_dataset']
            and identity['role'] == 'target' and identity['split'] == 'val'
            and all(identity[k] == spec[k] for k in ('domain', 'view', 'channel_order'))
            and identity['normalization'] == task['normalization'] and identity['source_labels'] == labels
            and identity['label_remap'] == ({} if reduced else base['loader']['label_remap'])
            and all(identity[k] == base[k] for k in ('classes', 'palette', 'ignore_index'))
            and identity['classes'] == info['classes'], f'{name}: wrong selection protocol, view or labels')
    splits = identity['splits']
    tiles = [x for values in splits.values() for x in values]
    extents = identity['extents']
    require(set(splits) == {'train', 'val', 'test'} and all(splits.values()) and len(tiles) == len(set(tiles))
            and set(splits['val']) == set(extents) and len(extents) == identity['tiles']
            and identity['patches'] == sum(t['patch_count'] for t in extents.values()) > 0
            and all(ck.valid_digest(identity[k+'_sha256']) for k in ('input', 'gt', 'manifest', 'spatial'))
            and identity['sha256'] == digest({k: v for k, v in identity.items() if k != 'sha256'}),
            f'{name}: overlapping splits or invalid selection inventory')
    if spec['dataset'] == 'potsdam':
        require(not {'6_7', '4_12'}.intersection(tiles), f'{name}: excluded Potsdam tile')
    elif task['group'] == 'ngmseg':
        require(splits['test'] == [base['test_prefix'][spec['domain'][-2:]].rstrip('_')],
                f'{name}: NGMSeg Test scene mismatch')


def check_adaptation(a, info, task, src):
    require(a['ablation'] == task.get('ablation', 'baseline'), INCOMPATIBLE)
    check_recipe(a.get('recipe'), src['data']['train_batch_size'], a['ablation'])
    target = a['target']
    settings = src['protocol']['loader']['train']
    geometry, photo = dict(task['target_geometry']), {}
    if task['group'] == 'isprs':
        geometry.update({k: settings[k] for k in ('scale_factors', 'horizontal_flip_prob',
                                                  'vertical_flip_prob', 'rotate90_prob') if k in settings})
        photo = settings.get('photometric', {})
    require(a['method'] == 'uda' and a['inference_role'] == 'student'
            and a['group'] == info['group'] and a['classes'] == info['classes']
            and a['task_id'] == info['task_id'] and a['direction'] == info['name_dataset']
            and a['source'] == task['data']['train']['source']
            and all(target[k] == info['target'][k] for k in ('domain', 'view'))
            and target['normalization'] == task['normalization'] and target['geometry'] == geometry
            and target['photo'] == photo and type(a['target_size']) is int and a['target_size'] > 0
            and ck.valid_digest(a['srcs_sha256']) and target['batch_size'] == src['data']['train_batch_size']
            and target['batch_size'] == a['recipe']['target_batch_size']
            and re.fullmatch('[0-9a-f]{64}', target['records_sha256']),
            f"{info['task_id']}: incompatible UDA direction or recipe")


def check_best(best, info, task, record=None):
    mode = info['mode']
    ck.validate_header(best, 'best', mode)
    src = best['source_identity']
    check_source(src, info, task)
    check_selection(best['selection_identity'], info, task)
    step = best['best']['iter']
    require(step <= src['runner']['max_iters'] and
            (step == src['runner']['max_iters'] or step % src['evaluation']['interval'] == 0),
            'Best outside validation schedule')
    if mode == 'uda':
        require(best['run_purpose'] in (('train',) if record else ('train', 'smoke')), 'Incompatible UDA purpose')
        check_adaptation(best['adaptation_identity'], info, task, src)
    else:
        require(not set(ck.UDA_FIELDS).intersection(best) and 'teacher_state_dict' not in best, 'Unexpected UDA fields')
    if record:
        require(best['selection_identity'] == record['selection_identity'] and src == record['source_identity']
                and best['best'] == record['best']
                and best['initialization'] == record['initialization']
                and best.get('adaptation_identity') == record['adaptation_identity'], 'Best differs from locked evidence')


def mean(values):
    values = [x for x in values if x is not None]
    return sum(values) / len(values) if values else None


def metrics(matrix, classes, group, *, allow_empty=False):
    require(len(matrix) == len(classes) == 5 and all(len(row) == 5 and all(type(x) is int and x >= 0 for x in row)
                                                        for row in matrix), 'Invalid 5x5 confusion counts')
    m = MulticlassConfusion.from_counts(matrix)
    require(allow_empty or (m['valid_pixels'] > 0 and all(ck.valid_score(m[k]) for k in SCORES)),
            'No valid tile pixels or non-finite metrics')
    fields = dict(mIoU='iou', mF1='f1', mAcc='recall', mPrecision='precision')
    included = {k: [name for name, row in zip(classes, m['per_class']) if row[f] is not None]
                for k, f in fields.items()}
    if group == 'ngmseg':
        for name, indices in [('Goji_IoU', [0]), ('Veg_mIoU', [0, 1]), ('NonVeg_mIoU', [2, 3, 4])]:
            included[name] = [classes[i] for i in indices if m['per_class'][i]['iou'] is not None]
            m[name] = mean(m['per_class'][i]['iou'] for i in indices)
    return dict(m, included_classes=included, included_count={k: len(v) for k, v in included.items()})


def check_target_contribution(name, proof, diagnostic, step, *, require_positive):
    positive, pixels = proof.get('positive_target_updates'), proof.get('effective_target_pixels')
    require(type(positive) is int and type(pixels) in (int, float)
            and 0 <= positive == diagnostic['best_positive_target_updates'] <= min(step, diagnostic['positive_target_updates'])
            and 0 <= pixels == diagnostic['best_effective_target_pixels'] <= min(
                diagnostic['best_mixed_target_pixels'], diagnostic['effective_target_pixels'])
            and bool(positive) == bool(pixels), f'{name}: inconsistent selected target evidence')
    if require_positive:
        require(positive > 0 and pixels > 0,
                f'{name}: no positive target weight through selected step {step}. Cannot lock this student.')


def check_mix_best(name, run, *, require_positive=True):
    d, ref = run['diagnostic'], run['best']
    why = f'{name}: missing committed Mix or teacher evidence at selected student'
    proof = run.get('best_evidence') or {}
    val = proof.get('target_val') or {}
    step, last = ref.get('iter'), d.get('iter')
    n, total = val.get('mix_updates'), proof.get('final_mix_updates')
    chain = run['chain']
    owners = [s['run_id'] for s in chain]
    require(ref['run_id'] in owners and len(owners) == len(set(owners)) and chain[0]['parent'] is None, why)
    previous = 0
    for prior, segment in zip(chain, chain[1:]):
        parent = segment.get('parent') or {}
        require(parent.get('run_id') == prior['run_id'] and type(parent.get('iter')) is int
                and type(last) is int and previous < parent['iter'] < last, why)
        previous = parent['iter']
    idx = owners.index(ref['run_id'])
    owner = chain[idx]
    require(all(type(v) is int for v in (step, last, n, total, val.get('iter'), d.get('best_iter'),
                                         d.get('best_mix_updates'), d.get('mix_updates')))
            and proof.get('checkpoint_mix_updates') == n == step == val['teacher_updates']
            and 0 < step <= last == total == d['teacher_updates']
            and 0 < val['mixed_target_pixels'] == d['best_mixed_target_pixels'] <= d['mix_tgt_pixels']
            and val.get('event') == 'target_val' and val.get('best') == ref
            and val.get(ck.METRIC) == ref['score'] == d.get('target_val_best_mIoU')
            and val.get('run_id') == ref['run_id'] == d.get('best_run_id')
            and val['iter'] == step == d['best_iter'] and n == d['best_mix_updates']
            and total == d['mix_updates']
            and proof.get('student_sha256') == run['sha256'] and re.fullmatch('[0-9a-f]{64}', run['sha256'])
            and proof.get('events_sha256') == owner['evidence'].get(owner.get('events_path', 'logs/events.jsonl'))
            and re.fullmatch('[0-9a-f]{64}', proof.get('events_sha256') or '')
            and (not idx or step > owner['parent']['iter'])
            and (idx+1 == len(chain) or step <= chain[idx+1]['parent']['iter']), why)
    check_target_contribution(name, proof, d, step, require_positive=require_positive)


def check_matrix(manifest, *, require_positive=True):
    from uda.comparison import compare_training, same

    matrix, runs = manifest['matrix'], manifest['runs']
    backbone = matrix.get('backbone', HIERA)
    require(backbone in BACKBONES, 'Unsupported matrix backbone')
    seeds, group = matrix['seeds'], matrix['group']
    require(group == 'comparison' and seeds == [2026], 'Only the six seed-2026 pairs can be locked')
    expected = {}
    tasks = {t['task_id']: t for t in list_configs()}
    for t in tasks.values():
        if t['task_id'] in COMPARISON_TASKS:
            for seed in seeds:
                for mode in MODES:
                    tid = t['task_id']
                    expected[key(tid, mode, seed)] = key(tid, mode, seed)
    require(manifest.get('version') == LOCK_VERSION, 'Expected a complete 15K comparison lock')
    require(matrix.get('protocol') == UDA_VERSION, INCOMPATIBLE)
    require(manifest['rules']['selection'] == SELECTION and manifest['rules']['split'] == 'target_test'
            and len({r['final_run_id'] for r in runs.values()}) == len(expected)
            and matrix['evaluations'] == expected and set(runs) == set(matrix['training']) == set(expected.values())
            and matrix['train_count'] == 12 and matrix['reuse_count'] == 0 and matrix['pairs'] == 6
            and matrix['max_iters'] == FORMAL_ITERS
            and matrix['evaluation_count'] == len(expected) == 12
            and matrix['pairs']*2 == len(expected),
            'Missing, duplicate or substituted tasks')
    for name, origin in expected.items():
        tid, mode, seed = name.split('/')
        r = runs[origin]
        require(r['purpose'] == 'train' and r['mode'] == mode and r['train_task_id'] == origin.split('/')[0]
                and r['seed'] == int(seed[5:]) and r['status'] == 'completed', f'{name}: invalid training record')
        job = matrix['training'][origin]
        cfg = job['settings']
        info = plan(tasks[tid], mode, int(seed[5:]), matrix['datasets_root'], warm_source=True, backbone=backbone)
        require(cfg.get('backbone', HIERA) == backbone and cfg['model'] == r['source_identity']['model']
                == definition(backbone, info['source'])[0], f'{name}: mixed or changed {backbone} model')
        check_run_path(Path(job['run_dir']), info)
        if backbone == DINO:
            from uda.train_config import parser, resolve
            _, planned = resolve(parser().parse_args(job['command']))
            require(planned == cfg and cfg['work_dir'] == info['work_dir']
                    and r['initialization']['path'] == cfg['dinov2_checkpoint'], f'{name}: changed DINOv2 plan')
        check_common(cfg)
        require(('--warm-source' in job['command']) == (mode == 'source_only')
                and cfg['lr_scheduler'] == r['source_identity']['lr_scheduler'],
                '训练日程不匹配，只作整体方案参照')
        require(job['action'] == 'train' and job.get('command')
                and cfg['runner']['max_iters'] == cfg['lr_scheduler']['T_max'] == FORMAL_ITERS
                and r['diagnostic']['iter'] == r['source_identity']['runner']['max_iters'] == FORMAL_ITERS
                and r['source_identity']['lr_scheduler']['T_max'] == FORMAL_ITERS
                and r['diagnostic']['experiment_id'] == cfg['experiment_id'] == info['experiment_id'],
                f'{name}: expected an independent full {budget_tag(FORMAL_ITERS)} training run')
        if mode == 'source_only':
            paired = f'{tid}/uda/{seed}'
            same(origin, paired, r['selection_identity'], runs[paired]['selection_identity'], 'selection_identity')
            same(origin, paired, r['source_identity'], runs[paired]['source_identity'], 'source_identity')
            for field in ('logging', 'checkpoint'):
                same(origin, paired, matrix['training'][origin]['settings'][field],
                     matrix['training'][paired]['settings'][field], field)
    for name, run in runs.items():
        if run['mode'] == 'uda':
            cfg = matrix['training'][name]['settings']
            check_recipe(cfg.get('uda'), cfg['data']['train_batch_size'])
            require(run['adaptation_identity']['recipe_sha256'] == cfg['recipe_sha256']
                    and run['adaptation_identity']['ablation'] == cfg['ablation']
                    and run['adaptation_identity']['recipe'] == cfg['uda'] and cfg['run_purpose'] == 'train'
                    and run['diagnostic'].get('uda_version') == UDA_VERSION
                    and run['diagnostic']['recipe_sha256'] == cfg['recipe_sha256']
                    and run['diagnostic']['ablation'] == cfg['ablation'], INCOMPATIBLE)
            check_mix_best(name, run, require_positive=require_positive)
    return compare_training(matrix, runs)


def validate_registration(data):
    missing = check_matrix(data)
    tasks = {t['task_id']: t for t in list_configs()}
    for name, run in data['runs'].items():
        job = data['matrix']['training'][name]
        cfg = job['settings']
        task = tasks[run['train_task_id']]
        info = plan(task, run['mode'], run['seed'], warm_source=True, backbone=data['matrix'].get('backbone', HIERA))
        check_source(run['source_identity'], info, task)
        identity = run['selection_identity']
        check_selection(identity, info, task)
        require(cfg['selection'] == SELECTION and cfg['name_dataset'] == info['name_dataset']
                and all(cfg['target'][k] == info['target'][k] for k in ('view', 'domain', 'channel_order', 'active'))
                and run['run_dir'] == str(Path(job['run_dir']).resolve()), f'{name}: wrong registration direction')
        if run['mode'] == 'uda':
            check_adaptation(run['adaptation_identity'], info, task, run['source_identity'])
        ref = run['best']
        proof = run['best_evidence']
        val = proof['target_val']
        owner = next((s for s in run['chain'] if s['run_id'] == ref['run_id']), None)
        require(owner and all(val[k] == v for k, v in ck.selection_fields(identity).items())
                and val['run_id'] == ref['run_id'] == run['diagnostic']['best_run_id']
                and val['iter'] == ref['iter'] and val['best'] == ref and val[ck.METRIC] == ref['score']
                and val['val_tiles'] == identity['tiles'] and val['val_samples'] == identity['patches']
                and val['val_tile_valid_pixels'] > 0 and ref['selection_sha256'] == identity['sha256']
                and proof['student_sha256'] == run['sha256'] and ck.valid_digest(run['sha256'])
                and proof['events_sha256'] == owner['evidence'][owner['events_path']]
                and ck.valid_digest(proof['events_sha256']), f'{name}: invalid Target Val best evidence')
        require(ref == ck.best_record(ref['iter'], ref['score'], ref['run_id'], ref['selection_sha256'])
                and type(ref['iter']) is int and 0 < ref['iter'] <= cfg['runner']['max_iters']
                and (ref['iter'] == cfg['runner']['max_iters'] or ref['iter'] % cfg['evaluation']['interval'] == 0)
                and cfg['config'] == task['config']
                and cfg['task_id'] == run['train_task_id'] and cfg['mode'] == run['mode']
                and cfg['seed'] == run['seed'] and cfg['config'] == job['config']
                and all(cfg[k] == run['source_identity'][k] for k in SOURCE_FIELDS)
                and run['source_identity']['initialization_sha256'] == run['initialization']['sha256']
                and run['chain'][-1]['run_id'] == run['final_run_id']
                and run['best']['run_id'] in {s['run_id'] for s in run['chain']}
                and run['diagnostic']['iter'] == cfg['runner']['max_iters'] > 4
                and run['diagnostic']['target_val_best_mIoU'] == run['best']['score']
                and run['diagnostic']['best_iter'] == run['best']['iter']
                and (cfg['mode'] != 'uda' or run['adaptation_identity']['recipe'] == cfg['uda']),
                f'{name}: inconsistent registration')
    return missing


def load_lock(path):
    path = Path(path)
    data = read(path)
    require(data.get('version') == LOCK_VERSION, 'Expected a complete 15K comparison lock')
    identity = data.pop('protocol_id')
    require(path.name == 'protocol.lock.json' and data['status'] == 'locked'
            and digest(data) == identity and read(path.with_name('protocol.sha256.json')) == {'sha256': ck.file_digest(path)},
            f'Not a valid locked protocol: {path}')
    require(validate_registration(data) == data.get('not_verified'), 'Training comparison status changed')
    if data['matrix'].get('backbone') == DINO:
        require(set(DINO_FILES) <= data['code_sha256'].keys(), 'Incomplete DINOv2 code manifest')
    locked_files = ((child(PROJECT, k), v) for k, v in data['code_sha256'].items())
    require(data['code_sha256'] and all(p.is_file() and ck.file_digest(p) == v for p, v in locked_files),
            'Locked code/config changed. Use the matching project version.')
    data['protocol_id'] = identity
    return data
