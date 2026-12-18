"""Shared, standard-library UDA identity, manifest and result contracts."""

import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from uda import checkpoint as ck
from uda.config import EXPERIMENTS, PROJECT, MODES, SELECTION, list_configs, plan, require
from utils.logging_utils import atomic_file
from utils.metrics import MulticlassConfusion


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


def batch_dir(group, seeds):
    return Path(EXPERIMENTS)/'results'/group/('seed_'+'_'.join(map(str, seeds)))


def fresh_dir(root, name):
    path = child(root, name)
    if path.exists():
        path = child(root, name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    return path


def result_dir(root, info, split='target_test', matrix=None, replay_id=None):
    direction, mode, seed = info['name_dataset'], info['mode'], info['seed']
    if split in ('source_val', 'target_val'):
        return Path(root)/split/direction/(mode+'_'+(replay_id or '<run_id>'))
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


def check_adaptation(a, info, task):
    target = a['target']
    require(a['method'] == 'ema' and a['inference_role'] == 'student'
            and a['group'] == info['group'] and a['classes'] == info['classes']
            and a['task_id'] == info['task_id'] and a['direction'] == info['name_dataset']
            and a['source'] == task['data']['train']['source']
            and all(target[k] == info['target'][k] for k in ('domain', 'view'))
            and target['normalization'] == task['normalization'] and target['geometry'] == task['target_geometry']
            and target['photo'] == task['target_photometric'] and type(a['target_size']) is int and a['target_size'] > 0
            and target['batch_size'] == a['recipe']['target_batch_size']
            and re.fullmatch('[0-9a-f]{64}', target['records_sha256'])
            and a['recipe']['teacher_mode'] == 'eval' and a['recipe']['buffer_policy'] == 'copy_student'
            and a['recipe']['target_loss'] == 'main_ce_sum/batch_n_keep'
            and 0 < a['recipe']['pseudo_threshold'] <= 1 and 0 <= a['recipe']['alpha_max'] < 1
            and a['recipe']['lambda_target'] >= 0, f"{info['task_id']}: incompatible EMA direction or recipe")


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
    if mode == 'ema':
        require(best['run_purpose'] in (('train',) if record else ('train', 'smoke')), 'Incompatible EMA purpose')
        check_adaptation(best['adaptation_identity'], info, task)
    else:
        require(not set(ck.EMA_FIELDS).intersection(best) and 'teacher_state_dict' not in best, 'Unexpected EMA fields')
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


def check_ema_best(name, run):
    """Require a selected student with a committed target update, without opening parent runs."""
    d, ref = run['diagnostic'], run['best']
    why = (f"{name} best={ref.get('run_id')} iter={ref.get('iter')} "
           f"target_updates(best/final)={d.get('best_target_updates')}/{d.get('target_updates')} "
           f"reason={d.get('best_ema_reason')}. Check original events and parent chain with diagnose. "
           "Do not substitute another checkpoint.")
    proof = run.get('best_evidence') or {}
    val = proof.get('target_val') or {}
    step, last = ref.get('iter'), d.get('iter')
    n, total = val.get('target_updates'), proof.get('final_target_updates')
    weight = run['adaptation_identity']['recipe']['lambda_target']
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
                                         d.get('best_target_updates'), d.get('target_updates')))
            and type(proof.get('checkpoint_target_updates')) is int and proof['checkpoint_target_updates'] == n
            and 0 < n <= step <= last and 0 <= total-n <= last-step
            and type(weight) in (int, float) and weight > 0
            and type(val.get('lambda_target')) in (int, float) and val['lambda_target'] == weight
            and val.get('event') == 'target_val' and val.get('best') == ref
            and val.get(ck.METRIC) == ref['score'] == d.get('target_val_best_mIoU')
            and val.get('run_id') == ref['run_id'] == d.get('best_run_id')
            and val['iter'] == step == d['best_iter'] and n == d['best_target_updates']
            and total == d['target_updates'] and d.get('effective_ema') is True
            and d.get('best_effective_ema') is True and d.get('best_ema_reason') == 'contributed_by_best'
            and proof.get('student_sha256') == run['sha256'] and re.fullmatch('[0-9a-f]{64}', run['sha256'])
            and proof.get('events_sha256') == owner['evidence'].get(owner.get('events_path', 'logs/events.jsonl'))
            and re.fullmatch('[0-9a-f]{64}', proof.get('events_sha256') or '')
            and (not idx or step > owner['parent']['iter'])
            and (idx+1 == len(chain) or step <= chain[idx+1]['parent']['iter']), why)


def check_matrix(manifest):
    from uda.comparison import compare_training, same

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
                    expected[key(tid, mode, seed)] = key(tid, mode, seed)
    require(manifest.get('version') == 3 and manifest['rules']['selection'] == SELECTION
            and manifest['rules']['split'] == 'target_test' and matrix['all_directions']
            and len({r['final_run_id'] for r in runs.values()}) == len(expected)
            and matrix['evaluations'] == expected and set(runs) == set(matrix['training']) == set(expected.values())
            and matrix['train_count'] == len(runs) and matrix['evaluation_count'] == len(expected)
            and matrix['pairs']*2 == len(expected),
            'Missing, duplicate or substituted tasks')
    for name, origin in expected.items():
        tid, mode, seed = name.split('/')
        r = runs[origin]
        require(r['purpose'] == 'train' and r['mode'] == mode and r['train_task_id'] == origin.split('/')[0]
                and r['seed'] == int(seed[5:]) and r['status'] == 'completed', f'{name}: invalid reuse')
        if mode == 'source_only':
            paired = f'{tid}/ema/{seed}'
            same(origin, paired, r['selection_identity'], runs[paired]['selection_identity'], 'selection_identity')
            same(origin, paired, r['source_identity'], runs[paired]['source_identity'], 'source_identity')
            for field in ('logging', 'checkpoint'):
                same(origin, paired, matrix['training'][origin]['settings'][field],
                     matrix['training'][paired]['settings'][field], field)
    for name, run in runs.items():
        if run['mode'] == 'ema':
            check_ema_best(name, run)
    return compare_training(matrix, runs)


def validate_registration(data):
    missing = check_matrix(data)
    tasks = {t['task_id']: t for t in list_configs()}
    for name, run in data['runs'].items():
        job = data['matrix']['training'][name]
        cfg = job['settings']
        task = tasks[run['train_task_id']]
        info = plan(task, run['mode'], run['seed'])
        check_source(run['source_identity'], info, task)
        identity = run['selection_identity']
        check_selection(identity, info, task)
        require(cfg['selection'] == SELECTION and cfg['name_dataset'] == info['name_dataset']
                and all(cfg['target'][k] == info['target'][k] for k in ('view', 'domain', 'channel_order', 'active'))
                and run['run_dir'] == str(Path(job['run_dir']).resolve()), f'{name}: wrong registration direction')
        if run['mode'] == 'ema':
            check_adaptation(run['adaptation_identity'], info, task)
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
                and (cfg['mode'] != 'ema' or run['adaptation_identity']['recipe'] == cfg['ema']),
                f'{name}: inconsistent registration')
    return missing


def load_lock(path):
    path = Path(path)
    data = read(path)
    require(data.get('version') == 3, 'Expected a Target Val v3 lock. Keep legacy locks with their original code.')
    identity = data.pop('protocol_id')
    require(path.name == 'protocol.lock.json' and data['status'] == 'locked'
            and digest(data) == identity and read(path.with_name('protocol.sha256.json')) == {'sha256': ck.file_digest(path)},
            f'Not a valid locked protocol: {path}')
    require(validate_registration(data) == data.get('not_verified'), 'Training comparison status changed')
    locked_files = ((child(PROJECT, k), v) for k, v in data['code_sha256'].items())
    require(data['code_sha256'] and all(p.is_file() and ck.file_digest(p) == v for p, v in locked_files),
            'Locked code/config changed. Use the matching project version.')
    data['protocol_id'] = identity
    return data
