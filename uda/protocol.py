"""Shared, standard-library UDA identity, manifest and result contracts."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from uda import checkpoint as ck
from uda.config import PROJECT, MODES, list_configs, require
from utils.logging_utils import atomic_file
from utils.metrics import MulticlassConfusion


REUSE = {'A3': 'A1', 'C3': 'C2'}
GROUPS = {'isprs': ('isprs',), 'goji': ('ngmseg',), 'all': ('isprs', 'ngmseg')}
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


def safe_output(path, *protected):
    p = Path(path)
    require(str(path).strip() and '..' not in p.parts and not p.is_symlink(), f'Unsafe output: {p}')
    resolved = p.resolve()
    require(resolved != Path(resolved.anchor), 'Refusing filesystem root')
    for root in protected:
        if root:
            root = Path(root).resolve()
            require(resolved != root and root not in resolved.parents and resolved not in root.parents,
                    f'Output {p} overlaps protected path {root}')
    for ancestor in (resolved, *resolved.parents):
        require(not (ancestor / '.sam2unet-run').exists() and not (ancestor / 'baseline_snapshot.json').exists(),
                f'Output inside existing run or frozen archive: {ancestor}')
    return resolved


def child(root, relative):
    root = Path(root).resolve()
    p = root / relative
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts and p != root
            and p.resolve() == p and root in p.parents, f'Unsafe relative path: {relative}')
    return p


def key(task, mode, seed):
    return f'{task}/{mode}/seed_{seed}'


def result_dir(root, info, split='target_test'):
    rel = f"evaluations/{info['group']}/{info['name_dataset']}/{info['mode']}/seed_{info['seed']}/{split}"
    return Path(root) / rel


def best_path(root, ref):
    require(isinstance(ref, dict) and type(ref['iter']) is int and ref['iter'] > 0
            and ref['run_id'] and ref == ck.best_record(ref['iter'], ref['score'], ref['run_id']), 'Invalid best record')
    p = child(root, ref['path'])
    require(p.is_file(), f'Missing best: {p}')
    return p


def check_source(src, info, task):
    p, spec = src['protocol'], info['source']
    base = read(PROJECT / 'configs/datasets' / (spec['dataset'] + '.json'))
    loader = p['loader']
    reduced = spec['dataset'] == 'ngmseg' and p['source_labels']['classes'] == base['classes']
    labels = {k: base[k] for k in ('classes', 'palette', 'ignore_index', 'ignore_color')} if reduced else base['source_labels']
    expected_model = read(PROJECT / 'configs/models/sam2_unet_hiera_large.json')
    expected_model.pop('pretrained_checkpoint')
    expected_model['num_classes_source'] = f"{spec['domain']}/{spec['view']}:num_classes"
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
            and src['train_samples'] > 0 and src['val_samples'] > 0
            and all(re.fullmatch('[0-9a-f]{64}', h) for h in (src['initialization_sha256'], src['input']['spatial_sha256'])),
            'Invalid source identity or initialization')


def check_best(best, info, task, record=None):
    mode = info['mode']
    ck.validate_header(best, 'best', mode)
    src = best['source_identity']
    check_source(src, info, task)
    step = best['best']['iter']
    require(step <= src['runner']['max_iters'] and
            (step == src['runner']['max_iters'] or step % src['evaluation']['interval'] == 0),
            'Best outside validation schedule')
    if mode == 'ema':
        a = best['adaptation_identity']
        target = a['target']
        require(best['run_purpose'] in (('train',) if record else ('train', 'smoke'))
                and a['task_id'] == info['task_id'] and a['direction'] == info['name_dataset']
                and all(target[k] == info['target'][k] for k in ('domain', 'view'))
                and target['normalization'] == task['normalization'] and target['geometry'] == task['target_geometry']
                and target['photo'] == task['target_photometric'] and a['target_size'] > 0
                and re.fullmatch('[0-9a-f]{64}', target['records_sha256'])
                and a['recipe']['teacher_mode'] == 'eval' and a['recipe']['buffer_policy'] == 'copy_student'
                and a['recipe']['target_loss'] == 'main_ce_sum/batch_n_keep'
                and 0 < a['recipe']['pseudo_threshold'] <= 1 and 0 <= a['recipe']['alpha_max'] < 1
                and a['recipe']['lambda_target'] >= 0, 'Incompatible EMA direction, recipe or purpose')
    else:
        require(not set(ck.EMA_FIELDS).intersection(best) and 'teacher_state_dict' not in best, 'Unexpected EMA fields')
    if record:
        require(src == record['source_identity'] and best['best'] == record['best']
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


def check_matrix(manifest):
    matrix, runs = manifest['matrix'], manifest['runs']
    seeds, group = matrix['seeds'], matrix['group']
    require(seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and 0 <= s < 2**32 for s in seeds),
            'Invalid seed list')
    expected = {}
    for t in list_configs():
        if t['group'] in GROUPS[group]:
            for seed in seeds:
                for mode in MODES:
                    tid = t['task_id']
                    origin = tid if mode == 'ema' or matrix['all_directions'] else REUSE.get(tid, tid)
                    expected[key(tid, mode, seed)] = key(origin, mode, seed)
    require(matrix['evaluations'] == expected and set(runs) == set(matrix['training']) == set(expected.values())
            and matrix['train_count'] == len(runs) and matrix['evaluation_count'] == len(expected)
            and matrix['pairs']*2 == len(expected),
            'Missing, duplicate or substituted tasks')
    for name, origin in expected.items():
        tid, mode, seed = name.split('/')
        r = runs[origin]
        require(r['purpose'] == 'train' and r['mode'] == mode and r['train_task_id'] == origin.split('/')[0]
                and r['seed'] == int(seed[5:]) and r['status'] == 'completed'
                and r['source_identity'] == runs[f'{tid}/ema/{seed}']['source_identity'],
                f'{name}: invalid reuse or unequal source protocols')


def load_lock(path):
    path = Path(path)
    data = read(path)
    identity = data.pop('protocol_id')
    require(path.name == 'protocol.lock.json' and data['version'] == 1 and data['status'] == 'locked'
            and digest(data) == identity and read(path.with_name('protocol.sha256.json')) == {'sha256': ck.file_digest(path)},
            f'Not a valid locked protocol: {path}')
    check_matrix(data)
    for name, run in data['runs'].items():
        job = data['matrix']['training'][name]
        cfg = job['settings']
        require(cfg['task_id'] == run['train_task_id'] and cfg['mode'] == run['mode']
                and cfg['seed'] == run['seed'] and cfg['config'] == job['config']
                and all(cfg[k] == run['source_identity'][k] for k in SOURCE_FIELDS)
                and run['source_identity']['initialization_sha256'] == run['initialization']['sha256']
                and run['chain'][-1]['run_id'] == run['final_run_id']
                and run['best']['run_id'] in {s['run_id'] for s in run['chain']}
                and run['diagnostic']['iter'] == cfg['runner']['max_iters'] > 4
                and run['diagnostic']['source_best_mIoU'] == run['best']['score']
                and run['diagnostic']['best_iter'] == run['best']['iter']
                and (cfg['mode'] != 'ema' or run['adaptation_identity']['recipe'] == cfg['ema']),
                f'{name}: inconsistent registration')
    require(data['code_sha256'] and all(ck.file_digest(child(PROJECT, k)) == v
            for k, v in data['code_sha256'].items()), 'Locked code/config changed. Use the matching project version.')
    data['protocol_id'] = identity
    return data
