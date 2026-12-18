"""Training-side comparison evidence. Never open raster files or annotations here."""

from copy import deepcopy
from pathlib import Path
import re

from uda.config import require
from uda.protocol import child, decode, digest, key


SPECTRAL = (('A3', 'A1', 'target'), ('A4', 'A2', 'source'), ('C3', 'C2', 'target'), ('C4', 'C3', 'source'))
SPACE_VERSION = 'target_train_space_v1'


def spatial_evidence(rows, adaptation, run_id):
    """Match the legacy sorted Train inventory first. Project only view and image away."""
    target = adaptation['target']
    ordered = sorted(rows, key=lambda r: r['sample_id'])
    require(len(ordered) == adaptation['target_size'] > 0 and digest(ordered) == target['records_sha256'],
            f"{run_id}: target_size or records_sha256 differs from original Train index")
    samples, windows, space = set(), set(), []
    for r in ordered:
        tile, box = r['tile_id'], r['source_window']
        sample = r['sample_id'].casefold()
        require(r['domain'] == target['domain'] and r['view'] == target['view']
                and Path(r['image']).parent.name == 'train' and Path(r['image']).stem == r['sample_id']
                and isinstance(box, list) and len(box) == 4 and all(type(v) is int and v >= 0 for v in box)
                and type(r['width']) is int and type(r['height']) is int
                and box[2]-box[0] == r['width'] > 0 and box[3]-box[1] == r['height'] > 0,
                f'{run_id}: invalid Train window {sample}')
        match = re.fullmatch(r'(?:area)?([0-9]+(?:_[0-9]+)?)_([0-9]+)_([0-9]+)_([0-9]+)_([0-9]+)', sample)
        window = (tile, *box)
        require(match and match[1] == tile and list(map(int, match.groups()[1:])) == box
                and sample not in samples and window not in windows, f'{run_id}: duplicate or misaligned {sample}')
        samples.add(sample)
        windows.add(window)
        space.append([r['dataset'], r['domain'], 'train', sample, tile, box, r['width'], r['height']])
    return dict(version=SPACE_VERSION, run_id=run_id, task_id=adaptation['task_id'],
                domain=target['domain'], view=target['view'], records_sha256=target['records_sha256'],
                target_size=len(ordered), spatial_sha256=digest([SPACE_VERSION, space]))


def recover_space(record, cfg):
    """Only the two target-view comparisons need old image-only JSONL evidence."""
    if record['mode'] != 'ema' or 'comparison_identity' in record or not any(
            role == 'target' and cfg['task_id'] in (a, b) for a, b, role in SPECTRAL):
        return
    spec = cfg['target']
    mount = Path(cfg['datasets_root'])
    path = child(mount, Path(spec['root']).relative_to(mount)/'metadata'/f"train_images_{spec['view']}.jsonl")
    try:
        with path.open(encoding='utf-8') as stream:
            rows = [decode(line) for line in stream]
    except FileNotFoundError:
        print(f'{path} missing. Target spectral comparison not_verified. Restore index and re-lock.')
        return
    record['comparison_identity'] = spatial_evidence(rows, record['adaptation_identity'], record['final_run_id'])


def same(a, b, left, right, field):
    if isinstance(left, dict) and isinstance(right, dict):
        for k in sorted(set(left) | set(right)):
            require(k in left and k in right, f'{a} vs {b}: missing {field}.{k}')
            same(a, b, left[k], right[k], field+'.'+k)
    else:
        require(type(left) is type(right) and left == right, f'{a} vs {b}: different {field}')


def comparable_source(src, change):
    # patch_metadata contains basenames, tile shapes and windows, never img_dir/rgb_dir.
    # spatial_sha256 already binds the ordered [Train, Val] pair.
    out = deepcopy(src)
    if change == 'seed':
        del out['seed'], out['input']['seed']
    elif change == 'source':
        for spec in (out['protocol'], out['input']['policy']):
            del spec['view'], spec['channel_order']
        del out['model']['num_classes_source']  # derived domain/view string, checked by check_source
    return out


def compare_training(matrix, runs):
    first = next(iter(runs))
    initial = runs[first]['source_identity']['initialization_sha256']
    spaces = {}
    for name, run in runs.items():
        sha = run['source_identity']['initialization_sha256']
        same(first, name, initial, sha, 'initialization_sha256')
        require(re.fullmatch('[0-9a-f]{64}', sha) and sha == run['initialization']['sha256'],
                f'{name}: initialization_sha256 does not match initialization')
        if run['mode'] != 'ema':
            continue
        adaptation = run['adaptation_identity']
        t = adaptation['target']
        proof = run.get('comparison_identity')
        if proof is not None:
            require(proof['version'] == SPACE_VERSION and proof['run_id'] == run['final_run_id']
                    and proof['task_id'] == run['train_task_id'] and type(proof['target_size']) is int
                    and proof['target_size'] == adaptation['target_size']
                    and all(proof[k] == t[k] for k in ('domain', 'view', 'records_sha256'))
                    and re.fullmatch('[0-9a-f]{64}', proof['spatial_sha256']),
                    f'{name}: comparison_identity does not match records_sha256 or training run')
            spaces[name] = proof['spatial_sha256']

    def compare(a, b, change):
        left, right = runs[a], runs[b]
        same(a, b, comparable_source(left['source_identity'], change),
             comparable_source(right['source_identity'], change), 'source_identity')
        # Across spectral directions, task names change but scene geometry and labels must agree.
        omit = {'sha256', 'task_id', 'direction'}
        if change == 'target':
            omit.update(('view', 'channel_order', 'input_sha256'))
        left_val, right_val = ({k: v for k, v in r['selection_identity'].items() if k not in omit}
                               for r in (left, right))
        same(a, b, left_val, right_val, 'selection_identity')
        cfg, other = (matrix['training'][k]['settings'] for k in (a, b))
        for k in ('logging', 'checkpoint'):
            same(a, b, cfg[k], other[k], k)
        x, y = left['adaptation_identity'], right['adaptation_identity']
        for k in ('recipe', 'target_size'):
            same(a, b, x[k], y[k], k)
        t, u = dict(x['target']), dict(y['target'])
        if change == 'target':
            require(t.pop('view') != u.pop('view'), f'{a} vs {b}: expected different target views')
            del t['records_sha256'], u['records_sha256']
        same(a, b, t, u, 'target')
        if a in spaces and b in spaces:
            same(a, b, spaces[a], spaces[b], 'target.spatial_sha256')

    # Source Only and EMA have already been paired within each direction.
    seeds = matrix['seeds']
    for name, run in runs.items():
        if run['mode'] == 'ema' and run['seed'] != seeds[0]:
            compare(name, key(run['train_task_id'], 'ema', seeds[0]), 'seed')
    missing = []
    for task, reference, change in SPECTRAL:
        for seed in seeds:
            a, b = key(task, 'ema', seed), key(reference, 'ema', seed)
            if a not in runs:
                continue
            compare(a, b, change)
            if change == 'target' and (a not in spaces or b not in spaces):
                missing.append(dict(task=task, reference=reference, seed=seed, status='not_verified',
                                    reason='Restore matching metadata/train_images_{irrg,rgb}.jsonl and re-lock'))
    return missing
