"""Remote-only comparison for the four-update continuous and resumed CUDA runs."""

import json
import math
from pathlib import Path
import sys

from uda import checkpoint as ck
from uda.config import require


LOSS_ATOL = 1e-4
MIOU_ATOL = 1e-5
COUNTS = ('iter', 'attempted_batches', 'source_samples', 'all_ignore_batches',
          'fp16_overflow_batches', 'consecutive_skips')
EXACT = (*COUNTS, 'batch_size', 'stems', 'tile_ids', 'windows', 'crops', 'valid_pixels',
         'status', 'lr', 'next_lr', 'scheduler_step')


def inspect_run(root, status, step):
    summary = json.loads((root / 'run_state.json').read_text(encoding='utf-8'))
    events = [json.loads(line) for line in (root / 'logs/events.jsonl').read_text(encoding='utf-8').splitlines()]
    last = ck.load_file(root / 'latest.pth', 'latest')
    config = last['effective_config']
    ck.validate_latest(last, config, last['resume_identity'], resume=False)
    progress = last['progress']
    require(summary['status'] == status and events[-1]['event'] == status and summary['progress'] == progress
            and progress['iter'] == step and config['runner']['max_iters'] == 4 and config['trace_batches']
            and last['run_id'] == summary['run_id'] and last['best'] == summary['best']
            and last['parent'] == summary['parent'], f'{root}: incomplete run')
    batches = [e for e in events if e['event'] == 'batch']
    vals = [e for e in events if e['event'] == 'source_val']
    resumes = [e for e in events if e['event'] == 'resume']
    require(batches and all(batches[-1][k] == progress[k] for k in COUNTS)
            and all(e['run_id'] == last['run_id'] for e in events), f'{root}: log/progress mismatch')
    best = ck.referenced_best(last, root)
    require(best is not None, f'{root}: missing best')
    ck.check_parameters(last['model_state_dict'], best['model_state_dict'])
    return dict(batches=batches, vals=vals, resumes=resumes, best=last['best'], run_id=last['run_id'],
                stream=last['stream'], identity=last['resume_identity'], parent=last['parent'])


def check_selection(vals, expected):
    best = None
    require([row['iter'] for row in vals] == [2, 4], 'Expected exactly two validations at steps 2 and 4')
    for row in vals:
        p = dict(iter=row['iter'], best=best)
        improved = ck.select_best(p, row, row['run_id'])
        best = p['best']
        require(row['improved'] == improved and row['best'] == best, 'Incorrect source selection or tie policy')
    require(best == expected, 'Final best disagrees with validation history')


def compare(continuous, first, second):
    require(continuous['identity'] == first['identity'] == second['identity']
            and continuous['stream'] == second['stream'], 'Training or final data position mismatch')
    require(not continuous['resumes'] and not first['resumes'] and len(second['resumes']) == 1,
            'Unexpected resume history')
    resume = second['resumes'][0]
    require(second['parent'] == resume['parent'] and second['parent']['run_id'] == first['run_id']
            and resume['iter'] == 2 and resume['attempted_batches'] == first['stream']['delivered']
            and resume['inherited_best'] == first['best'] and resume['next_lr'] == first['batches'][-1]['next_lr']
            and [v['iter'] for v in first['vals']] == [2] and first['vals'][0]['best'] == first['best'],
            'Incorrect parent state or inherited best')
    require([r['iter'] for r in second['batches'] if r['status'] == 'updated'] == [3, 4],
            'Expected resumed updates 3 and 4')
    joined = first['batches'] + second['batches']
    vals = first['vals'] + second['vals']
    check_selection(continuous['vals'], continuous['best'])
    check_selection(vals, second['best'])
    require(len(joined) == len(continuous['batches']) == second['stream']['delivered'], 'Trace length mismatch')
    require([row['iter'] for row in joined if row['status'] == 'updated'] == [1, 2, 3, 4],
            'Incomplete successful update sequence')
    print('Absolute tolerances: loss', LOSS_ATOL, 'source tile mIoU', MIOU_ATOL)
    within = True
    for i, (left, right) in enumerate(zip(continuous['batches'], joined), 1):
        ck.check_counts(left, i)
        mismatch = [k for k in EXACT if left[k] != right[k]]
        require(not mismatch and left['scheduler_step'] == left['iter'], f'Batch {i}: mismatch {mismatch}')
        if left['status'] == 'all_ignore':
            require(left['losses'] is None and right['losses'] is None, 'Unexpected all-Ignore loss')
            print('Batch', i, 'all Ignore, no forward')
            continue
        diffs = {k: abs(left['losses'][k] - right['losses'][k])
                 for k in ('loss', 'loss_main', 'loss_aux1', 'loss_aux2')}
        print('Batch', i, 'iter', left['iter'], left['status'], 'absolute errors', diffs)
        within &= all(math.isfinite(d) and d <= LOSS_ATOL for d in diffs.values())
    for left, right in zip(continuous['vals'], vals):
        diff = abs(left[ck.METRIC] - right[ck.METRIC])
        print('Val', left['iter'], 'absolute mIoU error', diff)
        within &= math.isfinite(diff) and diff <= MIOU_ATOL
    print('Exact trace matched:', len(joined), 'batches, 4 updates, Val [2, 4], inherited', first['best'],
          'final position', second['stream']['positions'])
    return within


def strict_best(root, ref):
    from SAM2UNet import SAM2UNet

    best = ck.load_file(root / ref['path'], 'best')
    student = SAM2UNet(checkpoint_path=None, num_classes=best['source_identity']['protocol']['num_classes'])
    student.load_state_dict(best['model_state_dict'], strict=True)
    print('Standalone strict student load:', root / ref['path'])


def main(root):
    continuous = inspect_run(root / 'continuous', 'completed', 4)
    first = inspect_run(root / 'part1', 'paused', 2)
    second = inspect_run(root / 'part2', 'completed', 4)
    within = compare(continuous, first, second)
    strict_best(root / 'continuous', continuous['best'])
    strict_best(root / 'part2', second['best'])
    if not within:
        raise SystemExit('REVIEW: numerical tolerance exceeded. Inspect the three event logs.')
    print('PASS: source-only smoke, resume and independent student loading')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
