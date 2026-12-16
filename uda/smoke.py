"""Remote-only comparison for the four-update continuous and resumed CUDA runs."""

import csv
from hashlib import sha256
import math
from pathlib import Path
import sys

from uda import checkpoint as ck, ema, run_io
from uda.diagnostics import history, log_rows
from uda.protocol import read
from uda.config import require


LOSS_ATOL = 1e-4
MIOU_ATOL = 1e-5
STATE_ATOL = 1e-5
COUNTS = ('iter', 'attempted_batches', 'source_samples', 'all_ignore_batches',
          'fp16_overflow_batches', 'consecutive_skips')
EXACT = (*COUNTS, 'batch_size', 'stems', 'tile_ids', 'windows', 'crops', 'valid_pixels',
         'status', 'lr', 'next_lr', 'scheduler_step')


def parameter_groups(model):
    groups = {
        'adapter_prompt_learn': [p for wrapper in model.encoder.blocks for p in wrapper.prompt_learn.parameters()],
        'rfb': [p for module in (model.rfb1, model.rfb2, model.rfb3, model.rfb4) for p in module.parameters()],
        'decoder': [p for module in (model.up1, model.up2, model.up3) for p in module.parameters()],
        'main_head': list(model.head.parameters()),
        'side1': list(model.side1.parameters()),
        'side2': list(model.side2.parameters()),
        'up4_unused': list(model.up4.parameters()),
    }
    adapter_parameters = {id(p) for p in groups['adapter_prompt_learn']}
    groups['hiera_original'] = [p for p in model.encoder.parameters() if id(p) not in adapter_parameters]
    grouped_ids = [id(p) for params in groups.values() for p in params]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError('Parameter groups must cover each model parameter exactly once')
    for name, params in groups.items():
        expected_trainable = name != 'hiera_original'
        if not params or any(p.requires_grad != expected_trainable for p in params):
            raise RuntimeError(f'Parameter freeze policy failed for {name}')
    if any(p.requires_grad for wrapper in model.encoder.blocks for p in wrapper.block.parameters()):
        raise RuntimeError('An original Hiera block inside an Adapter is trainable')
    return groups


def check_gradients(model):
    import torch

    require(not model.encoder.training and all(not b.block.training and b.prompt_learn.training
                                               for b in model.encoder.blocks), 'Unexpected Hiera/Adapter mode')
    groups = parameter_groups(model)
    results = {}
    for name, params in groups.items():
        gradients = [p.grad for p in params if p.grad is not None]
        if name in ('hiera_original', 'up4_unused'):
            if gradients:
                raise RuntimeError(f'{name}: unexpected gradients')
            results[name] = {'tensors_with_gradient': 0}
            continue

        if len(gradients) != len(params):
            raise RuntimeError(f'{name}: {len(gradients)}/{len(params)} parameter tensors received gradients')
        finite = torch.stack([torch.isfinite(grad).all() for grad in gradients]).all().item()
        nonzero = torch.stack([torch.count_nonzero(grad) for grad in gradients]).any().item()
        if not finite or not nonzero:
            raise RuntimeError(f'{name}: expected finite gradients with at least one nonzero value')
        results[name] = {'tensors_with_gradient': len(gradients), 'finite': finite, 'nonzero': nonzero}
    return results


def state_digest(state):
    """Only at smoke boundaries. Include scalar integer buffers in the byte comparison."""
    import torch

    digest = sha256()
    for key, value in sorted(state.items()):
        digest.update(str((key, tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def inspect_run(root, status, step, purpose=None):
    summary = read(root / 'run_state.json')
    events = log_rows(root / run_io.logs(summary)[1])
    if 'layout' in summary:
        require(sum(e['event'] == 'model_check' for e in events) == 1, 'Missing gradient audit')
        rows, _, cfg, _, _ = history(root)
        expected = [run_io.val_row(v, cfg) for v in run_io.committed_vals(rows)]
        with (root/'val_history.csv').open(encoding='utf-8-sig', newline='') as stream:
            require(list(csv.DictReader(stream)) == [
                {k: str(v) if v is not None else '' for k, v in row.items()} for row in expected
            ], 'Validation CSV differs from committed log chain')
    last = ck.load_file(root / 'latest.pth', 'latest', 'ema' if purpose else 'source_only')
    config = last['effective_config']
    ck.validate_latest(last, config, last['resume_identity'], resume=False)
    progress = last['progress']
    require(summary['status'] == status and events[-1]['event'] == status and summary['progress'] == progress
            and progress['iter'] == step and config['runner']['max_iters'] == (1 if purpose == 'probe' else 4)
            and config['trace_batches']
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
    result = dict(batches=batches, vals=vals, resumes=resumes, best=last['best'], run_id=last['run_id'],
                  stream=last['stream'], identity=last['resume_identity'], parent=last['parent'])
    if purpose:
        require(summary['run_purpose'] == config['run_purpose'] == purpose and summary['mode'] == 'ema'
                and all(e['run_purpose'] == purpose and e['mode'] == 'ema' for e in events),
                'Unexpected smoke identity')
        copies = [e for e in events if e['event'] == 'teacher_copy']
        starts = [e for e in events if e['event'] == 'teacher_before_prediction']
        require(len(copies) == len(starts) == 1 and all(copies[0][k] for k in ('equal', 'independent', 'eval_no_grad'))
                and starts[0]['ema_updates'] == starts[0]['iter'] == (2 if resumes else 0),
                'Teacher initialization or first prediction evidence missing')
        require(vals and all(v['val_samples'] == last['source_identity']['val_samples'] and v['val_tiles'] > 0
                             for v in vals), 'Incomplete source validation')
        if status == 'paused':
            result['saved_digest'] = state_digest(last['teacher_state_dict'])
        result['initial_digest'] = starts[0]['digest']
        result['grad_steps'] = check_ema_trace(batches, config, last)
    return result


def check_ema_trace(batches, cfg, last):
    method = cfg['ema']
    probe = cfg['run_purpose'] == 'probe'
    require(method['pseudo_threshold'] == (0 if probe else .968) and method['lambda_target'] == 1
            and method['alpha_max'] == .999, 'Unexpected smoke recipe')
    gradients = []
    inherited = last['parent']
    delivered = inherited['attempted_batches'] if inherited else 0
    step = inherited['iter'] if inherited else 0
    contributions = last['progress']['target_updates'] - sum(b['target_contributed'] for b in batches)
    require(0 <= contributions <= step, 'Invalid inherited target update count')
    for b in batches:
        delivered += 1
        ck.check_counts(b, delivered)
        success = b['status'] == 'updated'
        step += int(success)
        contributions += int(b['target_contributed'])
        require(b['ema_updates'] == b['iter'] == b['scheduler_step'] == step
                and b['target_updates'] == contributions
                and b['alpha'] == (ema.alpha(step, method['alpha_max']) if step else None)
                and set(b['target_meta']) == set(ema.META), 'Incorrect EMA step, alpha or target trace')
        for role, size, batch in [('source', last['source_identity']['train_samples'], cfg['data']['train_batch_size']),
                                  ('target', last['adaptation_identity']['target_size'], method['target_batch_size'])]:
            pos, samples = ck.position(size, batch, delivered)
            require(b['positions'][role] == pos and b[role+'_samples'] == samples, f'Bad {role} position')
        stats = b['target_unlabeled']
        if not b['teacher_attempted']:
            require(b['status'] == 'all_ignore' and stats is None and not b['target_backward']
                    and not b['target_contributed'], 'Unexpected all-Ignore target activity')
            continue
        require(success and b['teacher_check']['bn_counters'] > 0 and b['teacher_check']['buffers_equal']
                and b['teacher_check']['eval_no_grad'] and b['teacher_check']['head_max_error'] <= 1e-6,
                'Missing EMA update evidence')
        ema.validate_stats({k: stats[k] for k in ema.empty_stats()}, 1, method['lambda_target'])
        expected = ema.summarize({k: stats[k] for k in ema.empty_stats()}, method['lambda_target'])
        require(stats == expected and math.isclose(stats['loss_total'], stats['loss_source'] +
                stats['loss_target_weighted'], rel_tol=1e-7, abs_tol=1e-7), 'Incorrect target log normalization')
        require(b['target_backward'] == b['target_contributed'] == bool(stats['n_keep']),
                'Inconsistent target contribution')
        if b['target_contributed']:
            require(b.get('target_grad_finite_nonzero') and math.isfinite(b['target_grad_norm'])
                    and b['target_grad_norm'] > 0 and stats['loss_target_weighted'] > 0,
                    'Missing finite nonzero target gradient')
            gradients.append(step)
        if probe:
            require(stats['n_keep'] == stats['n_valid'] > 0 and gradients, 'Probe has no valid gradient')
        print('EMA', step, 'alpha', b['alpha'], 'accepted', stats['n_keep'], '/', stats['n_valid'],
              'head gradient norm', b.get('target_grad_norm'), 'EMA error', b['teacher_check']['head_max_error'])
    require(step == last['progress']['iter'] and delivered == last['stream']['delivered']
            and batches[-1]['target_updates'] == last['progress']['target_updates'], 'Missing EMA batches')
    return gradients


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
        print('Batch', i, 'iter', left['iter'], left['status'], 'max loss error', max(diffs.values()))
        within &= all(math.isfinite(d) and d <= LOSS_ATOL for d in diffs.values())
    for left, right in zip(continuous['vals'], vals):
        diff = abs(left[ck.METRIC] - right[ck.METRIC])
        print('Val', left['iter'], 'absolute mIoU error', diff)
        within &= math.isfinite(diff) and diff <= MIOU_ATOL
    print('Exact trace matched:', len(joined), 'batches, 4 updates, Val [2, 4], inherited', first['best']['iter'])
    return within


def strict_best(root, ref, mode='source_only'):
    from SAM2UNet import SAM2UNet

    best = ck.load_file(root / ref['path'], 'best', mode)
    student = SAM2UNet(checkpoint_path=None, num_classes=best['source_identity']['protocol']['num_classes'])
    ck.check_parameters(student.state_dict(), best['model_state_dict'])
    student.load_state_dict(best['model_state_dict'], strict=True)
    print('Standalone strict student load:', root / ref['path'])


def compare_tensors(root):
    import torch

    pair = [torch.load(root / run / 'latest.pth', weights_only=True, map_location='cpu', mmap=True)
            for run in ('continuous', 'part2')]
    for role in ('model_state_dict', 'teacher_state_dict'):
        left, right = [p[role] for p in pair]
        ck.check_parameters(left, right)
        maximum = 0.
        for name, value in left.items():
            if value.is_floating_point():
                diff = (value.float() - right[name].float()).abs().max().item()
                require(math.isfinite(diff), f'Non-finite tensor difference: {role}/{name}')
                maximum = max(maximum, diff)
            else:
                require(torch.equal(value, right[name]), f'Integer state mismatch: {role}/{name}')
        print(role, 'max absolute error', maximum, 'tolerance', STATE_ATOL, 'integer buffers exact')
        require(maximum <= STATE_ATOL, f'{role} outside tolerance')


def compare_ema(continuous, first, second):
    require(continuous['initial_digest'] == first['initial_digest']
            and first['saved_digest'] == second['initial_digest'], 'First teacher prediction state mismatch')
    require(second['resumes'][0]['ema_updates'] == 2 and all(
        second['resumes'][0][k] == first['batches'][-1][k]
        for k in ('target_samples', 'target_updates', 'source_samples', 'alpha')), 'Resume EMA counters differ')
    exact = ('target_meta', 'positions', 'teacher_attempted', 'target_backward', 'target_contributed',
             'target_samples', 'target_updates', 'ema_updates', 'alpha')
    for a, b in zip(continuous['batches'], first['batches'] + second['batches']):
        i = a['attempted_batches']
        x, y = a['target_unlabeled'], b['target_unlabeled']
        if x is not None and y is not None:
            require(x['n_keep'] == y['n_keep'], f"Batch {i}: threshold acceptance drift {x['n_keep']} vs {y['n_keep']}")
            require(all(x[k] == y[k] for k in ('n_valid', 'coverage', 'class_counts')), f'Batch {i}: mask drift')
            for key in ('loss_source', 'loss_target', 'loss_target_weighted', 'loss_total'):
                require(x[key] == y[key] or (None not in (x[key], y[key]) and abs(x[key]-y[key]) <= LOSS_ATOL),
                        f'Batch {i}: {key} drift')
        require((x is None) == (y is None) and all(a[k] == b[k] for k in exact), f'Batch {i}: EMA trace mismatch')
    require(continuous['best']['iter'] == second['best']['iter'], 'Different best student steps')
    require(continuous['grad_steps'] == first['grad_steps'] + second['grad_steps'], 'Gradient trace mismatch')
    print('Teacher initial and restored SHA-256 matched, best step', second['best']['iter'])


def main(root, purpose=None):
    if purpose == 'probe':
        run = inspect_run(root / 'probe', 'completed', 1, purpose)
        require(run['grad_steps'] == [1] and [v['iter'] for v in run['vals']] == [1], 'Probe failed')
        print('PASS: probe target gradient path only. Exclude from evaluation.')
        return
    mode = 'ema' if purpose else 'source_only'
    continuous = inspect_run(root / 'continuous', 'completed', 4, purpose)
    first = inspect_run(root / 'part1', 'paused', 2, purpose)
    second = inspect_run(root / 'part2', 'completed', 4, purpose)
    within = compare(continuous, first, second)
    if purpose:
        compare_ema(continuous, first, second)
        compare_tensors(root)
    strict_best(root / 'continuous', continuous['best'], mode)
    strict_best(root / 'part2', second['best'], mode)
    if not within:
        raise SystemExit('REVIEW: numerical tolerance exceeded. Inspect the three event logs.')
    print('PASS:', mode, 'smoke, resume and independent student loading')
    if purpose:
        if continuous['grad_steps']:
            print('PASS: target gradient at updates', continuous['grad_steps'])
        else:
            print('PENDING: no target gradient at 0.968. Run train_ema_smoke.sh --probe-target separately.')


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
