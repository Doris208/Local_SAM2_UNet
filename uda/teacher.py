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
    from torch.nn import BatchNorm2d

    require(all(not m.training and (not isinstance(m, BatchNorm2d) or m.track_running_stats)
                for m in teacher.modules()) and
            all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
            'Expected resting teacher in eval mode with BN tracking restored and no gradients')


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
            return dict(max_error=error, bn_counters=counts, buffers_equal=True, restored_eval=True, no_grad=True)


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


ACTIVE_HEADS = {'rfb1', 'rfb2', 'rfb3', 'rfb4', 'up1', 'up2', 'up3'}


def paired_bn(student, teacher):
    from torch.nn import BatchNorm2d

    check_teacher(teacher)
    modules = dict(teacher.named_modules())
    pairs = {}
    for name, layer in student.named_modules():
        # up4 is registered but absent from SAM2UNet.forward.
        if name.partition('.')[0] not in ACTIVE_HEADS or not isinstance(layer, BatchNorm2d):
            continue
        peer = modules[name]
        require(layer.training and layer.track_running_stats and isinstance(peer, BatchNorm2d)
                and peer.track_running_stats and peer.num_features == layer.num_features,
                f'Unmatched active student BN: {name}')
        pairs[name] = (layer, peer)
    require({k.partition('.')[0] for k in pairs} == ACTIVE_HEADS, 'Incomplete RFB/decoder BN coverage')
    return pairs


def predict(teacher, image, valid, cfg, pairs, trace):
    import torch
    from uda.runtime import autocast, state_digest

    check_teacher(teacher)
    audit = cfg['run_purpose'] == 'smoke'
    keep = valid.flatten(1).any(1)
    # A valid image can contribute to batch statistics even if ClassMix excluded its pair.
    weak = image[keep]
    require(len(weak) > 0 and pairs, 'Empty target BN batch or selection')
    flags = {bn: (bn.training, bn.track_running_stats) for _, bn in pairs.values()}
    hits, handles = [], []

    def observe(layer, inputs, name):
        x = inputs[0]
        require(x.numel() > x.size(1), f'{name}: target BN needs B*H*W > 1')
        require(layer.training and not layer.track_running_stats and not torch.is_grad_enabled(),
                f'{name}: expected target batch statistics without gradients')
        hits.append(name)

    if audit:
        before = state_digest(teacher.state_dict())
    try:
        with torch.no_grad():
            for name, (_, bn) in pairs.items():
                bn.training, bn.track_running_stats = True, False
                handles.append(bn.register_forward_pre_hook(
                    lambda layer, inputs, key=name: observe(layer, inputs, key)))
            require(all(m.training == (m in flags) for m in teacher.modules()), 'Unexpected teacher mode')
            with autocast(cfg['precision']):
                if 'modules' in cfg:
                    probe = {} if audit and all(cfg['modules'].values()) else None
                    prediction = teacher(weak, role='teacher', valid=valid[keep], details=True,
                                         evidence=cfg['modules']['M2'], monitor=cfg['modules']['M1'], probe=probe)
                    outputs = prediction.heads
                else:
                    outputs = teacher(weak, role='teacher')
            require(len(hits) == len(pairs) and set(hits) == pairs.keys(), 'Incomplete target BN forward')
            check_heads(outputs, weak, 'teacher')
            if 'modules' in cfg:
                probabilities = outputs[0].float().softmax(1)
                confidence, y = probabilities.max(1)
                labels = y.masked_fill(~valid[keep], 255)
            else:
                labels, confidence = pseudo(outputs[0], valid[keep])
            full_labels = labels.new_full(valid.shape, 255)
            full_conf = confidence.new_zeros(valid.shape)
            full_labels[keep], full_conf[keep] = labels, confidence
            if 'modules' in cfg:
                from uda.reliability import observe as observe_reliability
                extra, maps = observe_reliability(prediction, probabilities, y, valid, keep, cfg, trace, probe)
                if audit:
                    require(torch.equal(full_labels[valid], outputs[0].float().softmax(1).argmax(1)[valid[keep]]),
                            'Teacher hard labels changed')
                return full_labels, full_conf, extra, maps
            return full_labels, full_conf
    finally:
        for handle in handles:
            handle.remove()
        for bn, original in flags.items():
            bn.training, bn.track_running_stats = original
        check_teacher(teacher)
        if audit:
            require(before == state_digest(teacher.state_dict()), 'Teacher mutated during pseudo prediction')
            trace.update(target_bn_hits=hits, teacher_unchanged=True, pseudo_no_grad=True,
                         bn_restored=all(bn.track_running_stats for bn in flags))


def check_heads(outputs, image, role):
    require(len(outputs) == 3, f'{role}: expected three heads')
    for i, out in enumerate(outputs):
        check_tensor(out, (image.shape[0], 5, *image.shape[2:]), image.device, f'{role} logits {i}')


def backward(loss, scaler):
    (loss if scaler is None else scaler.scale(loss)).backward()
