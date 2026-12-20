"""Li et al. (2025), equations 6–11. Source classes and visible blocks use independent draws."""
import math
import random
from hashlib import sha256

from uda.config import require
from uda import teacher


def seed_for(seed, delivered, role):
    return int.from_bytes(sha256(f'{seed}/{delivered}/{role}'.encode()).digest()[:8], 'big')


def class_mask(labels, chosen):
    import torch
    return torch.isin(labels, labels.new_tensor(chosen)) & labels.ne(255)


def class_selection(labels, rng):
    import torch
    masks, sizes = [], []
    for label in labels:
        classes = label.unique().tolist()
        if 255 in classes:
            classes.remove(255)
        k = len(classes)
        masks.append(class_mask(label, rng.sample(classes, (k+1)//2)))
        sizes.append(k)
    return torch.stack(masks), labels.new_tensor(sizes)


def mix(xs, ys, xt, yt, vt, c):
    import torch
    valid = torch.where(c, ys.ne(255), vt)
    return torch.where(c[:, None], xs, xt), torch.where(c, ys, yt).masked_fill(~valid, 255), valid


def visible(shape, recipe, seed, device):
    import torch
    import torch.nn.functional as F
    b, h, w = shape
    grid, p = recipe['grid'], recipe['mask_probability']
    values = torch.rand((b, 1, grid, grid), generator=torch.Generator().manual_seed(seed))
    blocks = values > p if p else torch.ones_like(values, dtype=torch.bool)
    return F.interpolate(blocks.float(), size=(h, w), mode='nearest')[:, 0].bool().to(device)


def strong(images, norm, recipe, rng):
    import torch
    import torch.nn.functional as F
    mean, std = (images.new_tensor(norm[k])[:, None, None] for k in ('mean', 'std'))
    out = []
    for x in (images * std + mean).clamp(0, 1):
        if rng.random() < recipe['jitter_probability']:
            x = x * rng.uniform(*recipe['factors'])
            center = x.mean((1, 2), keepdim=True)
            x = (x-center) * rng.uniform(*recipe['factors']) + center
        if rng.random() < recipe['blur_probability']:
            sigma = rng.uniform(*recipe['sigma'])
            radius = recipe['kernel']//2
            v = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
            g = (-v.square() / (2*sigma*sigma)).softmax(0)
            kernel = torch.outer(g, g).expand(3, 1, -1, -1)
            x = F.conv2d(F.pad(x[None], [radius]*4, mode='reflect'), kernel, groups=3)[0]
        out.append((x.clamp(0, 1)-mean)/std)
    return torch.stack(out)


def histogram(labels):
    import torch
    return torch.bincount(labels, minlength=5).tolist()


def prepare(source, target, model, cfg, device, delivered, norm, trace):
    import torch
    recipe = cfg['uda']
    xs, ys = source['image'].to(device), source['label'].to(device)
    xt, vt = target['image'].to(device), target['valid_mask'].to(device)
    require(xs.shape == xt.shape and ys.shape == vt.shape == (len(xs), *xs.shape[2:]) and ys.dtype == torch.long,
            'Pairing requires equal BCHW images and matching BHW labels/masks')
    require(((ys == 255) | ((ys >= 0) & (ys < 5))).all().item(), 'Illegal mapped source labels')
    teacher.check_tensor(xt, xs.shape, device, 'target image')
    c, sizes = class_selection(ys, random.Random(seed_for(cfg['seed'], delivered, 'class')))
    has_target = vt.flatten(1).any(1)
    remains = (vt & ~c).flatten(1).any(1)
    ok = (sizes >= 2) & (c & ys.ne(255)).flatten(1).any(1) & remains
    reasons = dict(no_source=int((sizes == 0).sum()), single_class=int((sizes == 1).sum()),
                   invalid_target=int(((sizes >= 2) & ~has_target).sum()),
                   covered_target=int(((sizes >= 2) & has_target & ~remains).sum()))
    indices = ok.nonzero().flatten().tolist()
    trace.update(excluded=reasons, mixed_indices=indices)
    if not indices:
        return None
    yt, conf, q = teacher.predict(model, xt, vt, cfg)
    trace['teacher_attempted'] = True
    xm, ym, valid = mix(xs, ys, xt, yt, vt, c)
    aug = strong(xm, norm, recipe, random.Random(seed_for(cfg['seed'], delivered, 'photo')))
    k = visible(ym.shape, recipe, seed_for(cfg['seed'], delivered, 'block'), device)
    xin = aug.masked_fill(~(k & valid)[:, None], 0.)
    xin, ym, valid, c, k = (x[ok] for x in (xin, ym, valid, c, k))
    stats = empty_stats()
    stats.update(reasons, updates=1, mix_updates=1, images=len(xs), pairs=len(indices), q_sum=q.sum().item(),
                 confidence_sum=conf[vt].sum().item(), target_valid_pixels=int(vt.sum()),
                 pseudo_hist=histogram(yt[vt]), mix_tgt_hist=histogram(ym[valid & ~c]),
                 mix_src_pixels=int((valid & c).sum()), mix_tgt_pixels=int((valid & ~c).sum()))
    meta = source['meta']
    stats.update(srcs_draws=histogram(meta['srcs_class']), crop_hits=int(meta['srcs_hit'].sum()),
                 crop_misses=int((~meta['srcs_hit']).sum()), single_fallbacks=int(meta['srcs_single'].sum()),
                 crop_attempts=int(meta['srcs_attempts'].sum()))
    panels = None
    if cfg['trace_batches']:
        from uda.runtime import state_digest
        trace.update(q=q.tolist(), masks_sha256=state_digest({'C': c, 'K': k}))
        i = indices[0]
        panels = [xs[i], ys[i], xt[i], yt[i], c[0], xm[i], k[0], xin[0], ym[0]]
    return xin, ym, valid, k, stats, panels


def reduce_ce(ce, valid, k):
    masked, visible_pixels = valid & ~k, valid & k
    n = int(valid.sum())
    require(n > 0, 'No valid Mix supervision')
    return ce.masked_fill(~valid, 0.).sum()/n, dict(
        mix_valid_pixels=n, mix_masked_valid_pixels=int(masked.sum()),
        mix_visible_valid_pixels=int(visible_pixels.sum()),
        masked_ce_sum=ce.detach()[masked].sum().item(), visible_ce_sum=ce.detach()[visible_pixels].sum().item())


def mix_backward(student, prepared, cfg, scaler, src_loss, heads, trace):
    import torch
    import torch.nn.functional as F
    from uda.runtime import autocast
    image, labels, valid, k, stats, panels = prepared
    teacher.check_tensor(image, image.shape, image.device, 'masked mix')
    with autocast(cfg['precision']):
        outputs = student(image)
    teacher.check_heads(outputs, image, 'mix')
    ce = F.cross_entropy(outputs[0].float(), labels, ignore_index=255, reduction='none')
    loss, parts = reduce_ce(ce, valid, k)
    value = loss.detach().item()
    require(math.isfinite(value), 'Non-finite Mix loss')
    stats.update(parts, source_sum=src_loss, mix_sum=value, total_sum=src_loss+value, head_sums=heads)
    validate_stats(stats, 1)
    if panels is not None:
        panels.append(outputs[0][0].detach().argmax(0))
    audit = cfg['run_purpose'] == 'smoke' and scaler is None
    if audit:
        before = student.head.weight.grad.clone()
    teacher.backward(loss, scaler)
    trace['mix_backward'] = True
    if audit:
        require(not torch.equal(before, student.head.weight.grad), 'Mix did not contribute to accumulated gradients')
    return stats


def empty_stats():
    return dict(updates=0, mix_updates=0, images=0, pairs=0, q_sum=0., confidence_sum=0., target_valid_pixels=0,
                pseudo_hist=[0]*5, mix_tgt_hist=[0]*5, mix_src_pixels=0, mix_tgt_pixels=0, mix_valid_pixels=0,
                mix_masked_valid_pixels=0, mix_visible_valid_pixels=0, masked_ce_sum=0., visible_ce_sum=0.,
                source_sum=0., mix_sum=0., total_sum=0., head_sums=[0.]*3, srcs_draws=[0]*5, crop_hits=0,
                crop_misses=0, single_fallbacks=0, crop_attempts=0, no_source=0, single_class=0, invalid_target=0,
                covered_target=0)


def accumulate(total, stats):
    for key, value in stats.items():
        if isinstance(value, list):
            total[key] = [x+y for x, y in zip(total[key], value)]
        else:
            total[key] += value


def validate_stats(s, steps):
    require(s.keys() == empty_stats().keys(), 'Incomplete Mix evidence')
    for key, default in empty_stats().items():
        values = s[key] if isinstance(default, list) else [s[key]]
        if isinstance(default, list):
            require(len(values) == len(default), f'Bad histogram length: {key}')
            default = default[0]
        require(all((type(v) is int if type(default) is int else type(v) in (float, int))
                    and math.isfinite(v) and v >= 0 for v in values), f'Invalid Mix statistic: {key}')
    require(s['updates'] == s['mix_updates'] == steps <= s['pairs'] <= min(s['mix_src_pixels'], s['mix_tgt_pixels'])
            and s['mix_src_pixels'] + s['mix_tgt_pixels'] == s['mix_valid_pixels']
            == s['mix_masked_valid_pixels'] + s['mix_visible_valid_pixels']
            and sum(s['mix_tgt_hist']) == s['mix_tgt_pixels'] <= s['target_valid_pixels'] == sum(s['pseudo_hist'])
            and sum(s['srcs_draws']) == s['images'] == s['crop_hits'] + s['crop_misses']
            == s['pairs'] + s['single_class'] + s['no_source'] + s['invalid_target'] + s['covered_target']
            and s['q_sum'] <= s['images'] and s['confidence_sum'] <= s['target_valid_pixels']
            and math.isclose(s['source_sum'], s['head_sums'][0]+.4*sum(s['head_sums'][1:]), rel_tol=1e-6)
            and math.isclose(s['source_sum'] + s['mix_sum'], s['total_sum'], rel_tol=1e-7)
            and (steps or s == empty_stats()), 'Inconsistent Mix updates, pixels or losses')


def summarize(s):
    n = s['updates']
    validate_stats(s, n)
    if not n:
        return dict(s)
    return dict(s, loss_src=s['source_sum']/n, loss_mix=s['mix_sum']/n, loss_total=s['total_sum']/n,
                loss_src_main=s['head_sums'][0]/n, loss_src_aux1=s['head_sums'][1]/n,
                loss_src_aux2=s['head_sums'][2]/n, q_mean=s['q_sum']/s['images'],
                confidence_mean=s['confidence_sum']/s['target_valid_pixels'],
                crop_hit_rate=s['crop_hits']/s['images'], mask_rate=s['mix_masked_valid_pixels']/s['mix_valid_pixels'],
                masked_ce=s['masked_ce_sum']/s['mix_masked_valid_pixels'] if s['mix_masked_valid_pixels'] else None,
                visible_ce=s['visible_ce_sum']/s['mix_visible_valid_pixels'] if s['mix_visible_valid_pixels'] else None)
