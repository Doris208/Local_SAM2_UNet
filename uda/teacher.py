"""Independent teacher with a successful-update EMA and batch reliability."""

from copy import deepcopy

from uda.config import require


def check_target(target, spec):
    require(isinstance(target, dict) and set(target) == {'image', 'valid_mask', 'meta'},
            'Expected one unlabeled weak view')
    weak, valid, meta = (target[k] for k in ('image', 'valid_mask', 'meta'))
    shape = weak.shape
    require(len(shape) == 4 and shape[1] == 3 and min(shape) > 0 and weak.is_floating_point()
            and valid.shape == (shape[0], *shape[2:]) and str(valid.dtype) == 'torch.bool'
            and weak.device == valid.device, 'Invalid target geometry, type or device')
    require(isinstance(meta, dict) and len(meta['sample_id']) == shape[0]
            and not {'label', 'label_path', 'gt'}.intersection(meta)
            and all(all(v == spec[k] for v in meta[k]) for k in ('dataset', 'domain', 'view')),
            'Unexpected target metadata or direction')
    return shape[0]


def trace_meta(meta):
    return {k: trace_meta(v) if isinstance(v, dict) else v.tolist() if hasattr(v, 'tolist') else list(v)
            for k, v in meta.items()}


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


def decay(n, cap):
    require(type(n) is int and n >= 0 and 0 < cap < 1, 'Invalid teacher step or decay cap')
    return min(cap, 1. - 1. / (n + 1)) if n else None


def average(dst, src, decay):
    return dst.mul_(decay).add_(src, alpha=1-decay)


def update_teacher(student, teacher, decay, torch, audit=False):
    check_teacher(teacher)
    with torch.no_grad():
        errors = []
        for key, src, dst in aligned(student, teacher, 'named_parameters'):
            if src.requires_grad:
                if audit:
                    expected = dst * decay + src * (1 - decay)
                average(dst, src, decay)
                if audit:
                    errors.append((dst - expected).abs().max())
            elif audit:
                require(torch.equal(src, dst), f'Frozen teacher mismatch: {key}')
        counts = 0
        for key, src, dst in aligned(student, teacher, 'named_buffers'):
            dst.copy_(src)
            if audit:
                require(torch.equal(src, dst), f'Teacher buffer mismatch: {key}')
                counts += int(key.endswith('num_batches_tracked'))
        if audit:
            error = torch.stack(errors).max().item()
            require(counts > 0 and error <= 1e-6, 'Teacher formula or BN check failed')
            return dict(max_error=error, bn_counters=counts, buffers_equal=True, eval_no_grad=True)


def check_tensor(x, shape, device, name):
    import torch

    require(x.shape == shape and x.device == device and x.is_floating_point(), f'Invalid {name} tensor')
    if not torch.isfinite(x).all().item():
        raise FloatingPointError(f'Non-finite {name}')


def pseudo(logits, valid):
    confidence, labels = logits.detach().float().softmax(dim=1).max(dim=1)
    return labels.masked_fill(~valid, 255), confidence


def reliability(confidence, valid, ok, threshold):
    """Per-image diagnostics include all images. The batch scalar pools only eligible pairs."""
    high = (confidence >= threshold) & valid
    q = high.sum((1, 2)).float() / valid.sum((1, 2)).clamp_min(1)
    pool = valid.bool() & ok[:, None, None]
    num, den = int((high & pool).sum()), int(pool.sum())
    return q, num, den, num / den if den else None


def predict(teacher, image, valid, cfg):
    import torch
    from uda.runtime import autocast

    teacher.eval()
    check_teacher(teacher)
    with torch.no_grad():
        with autocast(cfg['precision']):
            outputs = teacher(image, role='teacher')
        check_heads(outputs, image, 'teacher')
        return pseudo(outputs[0], valid)


def check_heads(outputs, image, role):
    require(len(outputs) == 3, f'{role}: expected three heads')
    for i, out in enumerate(outputs):
        check_tensor(out, (image.shape[0], 5, *image.shape[2:]), image.device, f'{role} logits {i}')


def backward(loss, scaler):
    (loss if scaler is None else scaler.scale(loss)).backward()
