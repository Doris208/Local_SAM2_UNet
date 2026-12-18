"""EMA teacher, pixel selection and detached monitoring. No torch import at plan time."""

from copy import deepcopy
import math

from uda.config import require


META = ('dataset', 'domain', 'view', 'sample_id', 'tile_id', 'source_window', 'crop_bbox',
        'pad_bottom_right', 'photometric_applied', 'contrast_factor', 'brightness_factor')


def check_target(target, spec):
    require(isinstance(target, dict) and set(target) == {'weak', 'strong', 'valid_mask', 'meta'},
            'Expected an unlabeled weak/strong target batch')
    weak, strong, valid, meta = (target[k] for k in ('weak', 'strong', 'valid_mask', 'meta'))
    shape = weak.shape
    require(len(shape) == 4 and shape[1] == 3 and min(shape) > 0 and strong.shape == shape
            and weak.is_floating_point() and strong.is_floating_point()
            and valid.shape == (shape[0], *shape[2:]) and str(valid.dtype) == 'torch.bool'
            and weak.device == strong.device == valid.device, 'Invalid target geometry, type or device')
    require(isinstance(meta, dict) and set(meta) == set(META) and all(len(v) == shape[0] for v in meta.values())
            and all(all(v == spec[k] for v in meta[k]) for k in ('dataset', 'domain', 'view')),
            'Unexpected target metadata or direction')
    return shape[0]


def trace_meta(meta):
    return {k: v.tolist() if hasattr(v, 'tolist') else list(v) for k, v in meta.items()}


def alpha(step, maximum):
    require(step >= 1, 'EMA needs a successful student step')
    return min(maximum, 1 - 1 / (step + 1))


def aligned(student, teacher, method):
    left, right = (dict(getattr(model, method)()) for model in (student, teacher))
    require(left.keys() == right.keys(), f'EMA {method} names differ')
    for key, src in left.items():
        dst = right[key]
        require(src.shape == dst.shape and src.dtype == dst.dtype and src.device == dst.device,
                f'Incompatible EMA tensor {key}')
        yield key, src, dst


def check_teacher(teacher):
    require(all(not m.training for m in teacher.modules()) and
            all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
            'Teacher must stay in eval mode without gradients')


def clone_teacher(student, equal=None):
    teacher = deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    check_teacher(teacher)
    for method in ('named_parameters', 'named_buffers'):
        for name, src, dst in aligned(student, teacher, method):
            require(src.untyped_storage().data_ptr() != dst.untyped_storage().data_ptr()
                    and (equal is None or equal(src, dst)), f'Invalid teacher copy: {name}')
    return teacher


def update_teacher(student, teacher, decay, torch, audit=False):
    check_teacher(teacher)
    with torch.no_grad():
        if audit:
            expected = teacher.head.weight * decay + student.head.weight * (1 - decay)
        for _, src, dst in aligned(student, teacher, 'named_parameters'):
            if src.requires_grad:
                dst.mul_(decay).add_(src, alpha=1-decay)
        counts = 0
        for key, src, dst in aligned(student, teacher, 'named_buffers'):
            dst.copy_(src)
            if audit:
                require(torch.equal(src, dst), f'Teacher buffer mismatch: {key}')
                counts += int(key.endswith('num_batches_tracked'))
        if audit:
            error = (teacher.head.weight - expected).abs().max().item()
            require(counts > 0 and error <= 1e-6, 'EMA head formula or BN check failed')
            return dict(head_max_error=error, bn_counters=counts, buffers_equal=True, eval_no_grad=True)


def check_tensor(x, shape, device, name):
    import torch

    require(x.shape == shape and x.device == device and x.is_floating_point(), f'Invalid {name} tensor')
    if not torch.isfinite(x).all().item():
        raise FloatingPointError(f'Non-finite {name}')


def select_pixels(confidence, classes, valid, threshold, *, mask_hook=None):
    keep = valid & (confidence >= threshold)
    if mask_hook is not None:
        from uda.extensions import filter_pixels
        keep = filter_pixels(confidence, classes, valid, keep, mask_hook)
    return keep, classes.masked_fill(~keep, 255)


def predict(teacher, weak, valid, threshold, precision, *, mask_hook=None, feature_hook=None):
    import torch
    from uda.runtime import autocast

    check_teacher(teacher)
    shape = (weak.shape[0], 5, *weak.shape[2:])
    with torch.no_grad():
        with autocast(precision):
            logits = (teacher(weak) if feature_hook is None else
                      teacher(weak, feature_hook=feature_hook, role='teacher'))[0]
        check_tensor(logits, shape, weak.device, 'teacher logits')
        probs = torch.softmax(logits.float(), dim=1)
        del logits
        check_tensor(probs, shape, weak.device, 'teacher probabilities')
        confidence, classes = probs.max(dim=1)
        del probs
        keep, pseudo = select_pixels(confidence, classes, valid, threshold, mask_hook=mask_hook)
        stats = empty_stats()
        stats.update(updates=1, n_valid=int(valid.sum().item()), n_keep=int(keep.sum().item()),
                     valid_confidence=confidence[valid].sum(dtype=torch.float64).item(),
                     kept_confidence=confidence[keep].sum(dtype=torch.float64).item(),
                     class_counts=torch.bincount(classes[keep], minlength=5).tolist())
        stats['zero_accept_batches'] = int(not stats['n_keep'])
        return pseudo, stats


def target_loss(student, strong, pseudo, count, precision):
    import torch.nn.functional as F
    from uda.runtime import autocast

    with autocast(precision):
        logits = student(strong)[0]
    check_tensor(logits, (strong.shape[0], 5, *strong.shape[2:]), strong.device, 'student target logits')
    ce = F.cross_entropy(logits.float(), pseudo.long(), ignore_index=255, reduction='sum')
    check_tensor(ce, (), strong.device, 'target CE')
    return ce / count, ce.detach().item()


def target_backward(student, weighted, scaler, trace):
    """Hook sees only this backward's incoming gradient, before leaf accumulation."""
    evidence = {}
    handle = None
    if trace:
        def measure(grad):
            norm = grad.detach().float().norm().item()
            evidence['target_grad_finite_nonzero'] = math.isfinite(norm) and norm > 0
            evidence['target_grad_norm'] = norm if math.isfinite(norm) else None
        handle = student.head.weight.register_hook(measure)
    try:
        backward(weighted, scaler)
    finally:
        if handle is not None:
            handle.remove()
    return evidence


def backward(loss, scaler):
    (loss if scaler is None else scaler.scale(loss)).backward()


def target_step(student, teacher, target, cfg, device, scaler, source_value):
    method = cfg['ema']
    weight = method['lambda_target']
    transfer = dict(device=device, non_blocking=cfg['data']['pin_memory'])
    weak, strong, valid = (target[k].to(**transfer) for k in ('weak', 'strong', 'valid_mask'))
    check_tensor(weak, target['weak'].shape, device, 'weak')
    check_tensor(strong, weak.shape, device, 'strong')
    require(valid.device == device, 'Invalid mask device')
    pseudo, stats = predict(teacher, weak, valid, method['pseudo_threshold'], cfg['precision'])
    evidence = {}
    if stats['n_keep'] and weight:
        loss, ce = target_loss(student, strong, pseudo, stats['n_keep'], cfg['precision'])
        weighted = loss * weight
        check_tensor(weighted, (), device, 'weighted target loss')
        evidence = target_backward(student, weighted, scaler, cfg['trace_batches'] or cfg['run_purpose'] != 'train')
        stats.update(ce_sum=ce, loss_pixels=stats['n_keep'], target_updates=1)
    stats['source_sum'] = source_value
    stats['total_sum'] = source_value + weight * (stats['ce_sum'] / max(1, stats['loss_pixels']))
    require(math.isfinite(stats['total_sum']), 'Non-finite joint loss')
    return stats, evidence


def empty_stats():
    return dict(updates=0, target_updates=0, zero_accept_batches=0, n_valid=0, n_keep=0, loss_pixels=0,
                valid_confidence=0., kept_confidence=0., class_counts=[0]*5, ce_sum=0., source_sum=0., total_sum=0.)


def accumulate(total, batch):
    for key, value in batch.items():
        if key == 'class_counts':
            total[key] = [x + y for x, y in zip(total[key], value)]
        else:
            total[key] += value


def summarize(s, weight):
    n, keep, valid = s['updates'], s['n_keep'], s['n_valid']
    require(sum(s['class_counts']) == keep, 'Invalid accepted class counts')
    loss = s['ce_sum'] / s['loss_pixels'] if s['loss_pixels'] else None
    return dict(s, coverage=keep / valid if valid else None,
                confidence_valid=s['valid_confidence'] / valid if valid else None,
                confidence_keep=s['kept_confidence'] / keep if keep else None,
                class_ratios=[v / keep if keep else None for v in s['class_counts']],
                loss_source=s['source_sum'] / n if n else None, loss_target=loss,
                loss_target_weighted=weight * (loss or 0.), loss_total=s['total_sum'] / n if n else None)


def validate_stats(s, steps, weight):
    template = empty_stats()
    require(isinstance(s, dict) and s.keys() == template.keys(), 'Incomplete target statistics')
    counts = s['class_counts']
    require(isinstance(counts, list) and len(counts) == 5 and
            all(type(v) is int and v >= 0 for v in counts), 'Invalid pseudo counts')
    for key, default in template.items():
        if type(default) is int:
            require(type(s[key]) is int and s[key] >= 0, f'Invalid count {key}')
        if type(default) is float:
            require(type(s[key]) in (float, int) and math.isfinite(s[key]) and s[key] >= 0, f'Invalid sum {key}')
    kept, valid, zero = s['n_keep'], s['n_valid'], s['zero_accept_batches']
    require(s['updates'] == steps and (steps or s == template) and zero <= steps
            and sum(counts) == kept <= valid and kept >= steps-zero and bool(kept) == (steps > zero)
            and s['target_updates'] == (steps-zero if weight else 0)
            and s['loss_pixels'] == (kept if weight else 0) and (s['loss_pixels'] or not s['ce_sum'])
            and s['kept_confidence'] <= kept and s['kept_confidence'] <= s['valid_confidence'] <= valid
            and s['total_sum'] >= s['source_sum'] and (s['target_updates'] or s['total_sum'] == s['source_sum']),
            'Inconsistent target statistics')
