"""Per-image ClassMix, full strong views and batch-weighted main-head supervision."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from hashlib import sha256
from typing import TYPE_CHECKING

from uda.config import require
from uda import teacher

if TYPE_CHECKING:
    from torch import Tensor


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


@dataclass
class Prepared:
    image: Tensor
    labels: Tensor
    valid: Tensor
    classes: Tensor
    batch_q: float
    stats: dict
    panels: list[Tensor] | None
    expected: Tensor | None = None
    weights: Tensor | None = None
    maps: dict | None = None


def strong_input(aug, valid):
    return aug.masked_fill(~valid[:, None], 0.)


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


def prepare(source, target, model, cfg, device, delivered, norm, trace, visualize, bn_pairs):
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
    result = teacher.predict(model, xt, vt, cfg, bn_pairs, trace)
    yt, conf = result[:2]
    extra, maps = result[2:] if 'modules' in cfg else ({}, {})
    trace['teacher_attempted'] = True
    q, num, den, batch_q = teacher.reliability(conf, vt, ok, recipe['pseudo_threshold'])
    if batch_q is None:
        return None
    xm, ym, valid = mix(xs, ys, xt, yt, vt, c)
    aug = strong(xm, norm, recipe, random.Random(seed_for(cfg['seed'], delivered, 'photo')))
    aug, ym, valid, c = (x[ok] for x in (aug, ym, valid, c))
    expected = None
    if cfg['run_purpose'] == 'smoke':
        expected = aug.detach().clone().masked_fill(~valid[:, None], 0.)
        require(torch.equal(valid, torch.where(c, ys[ok].ne(255), vt[ok]))
                and torch.equal(ym, torch.where(c, ys[ok], yt[ok]).masked_fill(~valid, 255))
                and torch.equal(xm[ok], torch.where(c[:, None], xs[ok], xt[ok])),
                'ClassMix image, labels or validity differ')
    xin = strong_input(aug, valid)
    src, tgt = valid & c, valid & ~c
    hist = histogram(ym[tgt])
    target_count = sum(hist)
    stats = empty_stats(cfg['ablation'])
    stats.update(extra)
    high = vt & (conf >= recipe['pseudo_threshold'])
    stats.update(teacher_images=int(has_target.sum()), target_pixels=vt.numel(),
                 high_hist=histogram(yt[high]), source_hist=histogram(ys[ys != 255]),
                 mix_src_hist=histogram(ym[src]))
    stats.update(reasons, updates=1, mix_updates=1, images=len(xs), pairs=len(indices), q_sum=q.sum().item(),
                 confidence_sum=conf[vt].sum().item(), target_valid_pixels=int(vt.sum()),
                 pseudo_hist=histogram(yt[vt]), mix_tgt_hist=hist,
                 mix_src_pixels=int(src.sum()), mix_tgt_pixels=target_count,
                 high_conf_pixels=num, reliability_pixels=den, batch_q_sum=batch_q,
                 positive_target_updates=int(batch_q > 0 and target_count > 0),
                 effective_target_pixels=batch_q * target_count, effective_tgt_hist=[batch_q*v for v in hist])
    weights = None
    if maps:
        from uda.reliability import target_weights
        weights = target_weights(maps, ok, src, tgt, ym, batch_q, stats, trace, cfg['run_purpose'] == 'smoke')
    meta = source['meta']
    stats.update(srcs_draws=histogram(meta['srcs_class']), crop_hits=int(meta['srcs_hit'].sum()),
                 crop_misses=int((~meta['srcs_hit']).sum()), single_fallbacks=int(meta['srcs_single'].sum()),
                 crop_attempts=int(meta['srcs_attempts'].sum()))
    panels = None
    if cfg['trace_batches']:
        from uda.runtime import state_digest
        if weights is not None:
            trace['weights_sha256'] = state_digest({'weight': weights})
        trace.update(q=q.tolist(), batch_q=batch_q, classmix_sha256=state_digest({'C': c, 'valid': valid}))
    if visualize:
        i = indices[0]
        panels = [xs[i], ys[i], xt[i], yt[i], c[0], xm[i], xin[0], ym[0]]
    images = None
    if maps and visualize:
        images = dict(structure_support=maps['support'][i], gate_valid=maps['gate'][i].gt(0).float(),
                      target_weight=maps['r'][i]*batch_q)
    return Prepared(xin, ym, valid, c, batch_q, stats, panels, expected, weights, images)


def reduce_ce(ce, valid, c, batch_q, *, audit=False):
    import torch
    src, tgt = valid & c, valid & ~c
    weight = src.float() + tgt.float() * batch_q
    n = int(valid.sum())
    require(n > 0 and 0 <= batch_q <= 1, 'Invalid Mix supervision or batch weight')
    loss = (ce * weight).sum() / n
    target = (ce.detach() * tgt.float() * batch_q).sum() / n
    if audit:
        require(torch.equal(src | tgt, valid) and not (src & tgt).any()
                and src.flatten(1).any(1).all() and tgt.flatten(1).any(1).all()
                and (weight[src] == 1).all() and (weight[tgt] == batch_q).all() and not weight[~valid].any(),
                'Bad ClassMix partition or weight')
        source_sum, target_sum = ce.detach()[src].sum(), ce.detach()[tgt].sum()
        torch.testing.assert_close(loss.detach(), (source_sum + batch_q * target_sum) / n)
        torch.testing.assert_close(target, batch_q * target_sum / n)
    return loss, dict(mix_valid_pixels=n, target_loss_sum=target.item(),
                      mix_source_loss_sum=((ce.detach() * src.float()).sum() / n).item())


def mix_backward(student, prepared, cfg, scaler, src_loss, heads, trace):
    import torch
    import torch.nn.functional as F
    from uda.runtime import autocast
    image, labels, valid = prepared.image, prepared.labels, prepared.valid
    stats, panels = prepared.stats, prepared.panels
    teacher.check_tensor(image, (len(labels), 3, *labels.shape[1:]), labels.device, 'strong mix')
    audit = cfg['run_purpose'] == 'smoke'
    if audit:
        def verify_input(module, inputs):
            require(torch.equal(inputs[0], prepared.expected), 'Student input differs from full strong mix')
            trace['strong_input_verified'] = True
        hook = student.register_forward_pre_hook(verify_input)
    try:
        with autocast(cfg['precision']):
            outputs = student(image, valid=valid) if 'modules' in cfg else student(image)
    finally:
        if audit:
            hook.remove()
            prepared.expected = None
    if audit:
        require(trace.get('strong_input_verified') and torch.equal(labels.ne(255), valid),
                'Missing strong input check or misaligned supervision')
    teacher.check_heads(outputs, image, 'mix')
    ce = F.cross_entropy(outputs[0].float(), labels, ignore_index=255, reduction='none')
    if prepared.weights is None:
        require(not cfg.get('modules', {}).get('M2'), 'Missing M2 weights')
        loss, parts = reduce_ce(ce, valid, prepared.classes, prepared.batch_q, audit=audit)
    else:
        from uda.reliability import weighted_ce
        loss, parts = weighted_ce(ce, valid, prepared.classes, prepared.weights, audit)
    value = loss.detach().item()
    require(math.isfinite(value), 'Non-finite Mix loss')
    stats.update(parts, source_sum=src_loss, mix_sum=value, total_sum=src_loss+value, head_sums=heads)
    validate_stats(stats, 1, cfg['ablation'])
    if panels is not None:
        panels.append(outputs[0][0].detach().argmax(0))
    if audit and scaler is None:
        before = student.head.weight.grad.clone()
        if 'modules' in cfg:
            dynamic = [layer.value.weight for layer in getattr(student, 'dynamic', ())]
            evidence = list(student.evidence_head.parameters()) if cfg['modules']['M2'] else []
            checked = dynamic + evidence
            require(all(p.grad is not None for p in checked), 'Source did not reach enabled modules')
            prior = [p.grad.clone() for p in checked]
    teacher.backward(loss, scaler)
    trace['mix_backward'] = True
    if audit and scaler is None:
        require(not torch.equal(before, student.head.weight.grad), 'Mix did not contribute to accumulated gradients')
        if 'modules' in cfg:
            changes = [float((p.grad-old).abs().max()) for p, old in zip(checked, prior)]
            require(all(math.isfinite(v) and v > 0 for v in changes[:len(dynamic)])
                    and not any(changes[len(dynamic):]), 'Unexpected dynamic/evidence gradient after mixed CE')
            trace.update(dynamic_mix_gradient=changes[:len(dynamic)], evidence_mix_gradient=changes[len(dynamic):])
    return stats


def empty_stats(variant='baseline'):
    extra = {}
    if variant in ('M1', 'M1_M2'):
        extra['transition_sums'] = [0.]*24
    if variant in ('M2', 'M1_M2'):
        extra.update(source_seg_sum=0., evidence_raw_sum=0., evidence_weighted_sum=0.,
                     E_sum=0., D_sum=0., conflict_sum=0., structure_pixels=0, support_sum=0., r_sum=0.,
                     E_hist=[0]*10, D_hist=[0]*10, undiscounted_hist=[0.]*5)
    return dict(**extra, updates=0, mix_updates=0, images=0, pairs=0, q_sum=0., confidence_sum=0., target_valid_pixels=0,
                teacher_images=0, target_pixels=0, high_hist=[0]*5, source_hist=[0]*5,
                mix_src_hist=[0]*5, mix_source_loss_sum=0., pseudo_hist=[0]*5, mix_tgt_hist=[0]*5, mix_src_pixels=0, mix_tgt_pixels=0, mix_valid_pixels=0,
                high_conf_pixels=0, reliability_pixels=0, batch_q_sum=0., positive_target_updates=0,
                effective_target_pixels=0., effective_tgt_hist=[0.]*5, target_loss_sum=0.,
                source_sum=0., mix_sum=0., total_sum=0., head_sums=[0.]*3, srcs_draws=[0]*5, crop_hits=0,
                crop_misses=0, single_fallbacks=0, crop_attempts=0, no_source=0, single_class=0, invalid_target=0,
                covered_target=0)


def accumulate(total, stats):
    require(total.keys() == stats.keys(), 'Mix statistic schema differs')
    for key, value in stats.items():
        if isinstance(value, list):
            require(len(total[key]) == len(value), f'Bad histogram length: {key}')
            total[key] = [x+y for x, y in zip(total[key], value)]
        else:
            total[key] += value


def validate_stats(s, steps, variant='baseline'):
    schema = empty_stats(variant)
    require(s.keys() == schema.keys(), 'Incomplete Mix evidence')
    for key, default in schema.items():
        values = s[key] if isinstance(default, list) else [s[key]]
        if isinstance(default, list):
            require(len(values) == len(default), f'Bad histogram length: {key}')
            default = default[0]
        require(all((type(v) is int if type(default) is int else type(v) in (float, int))
                    and math.isfinite(v) and v >= 0 for v in values), f'Invalid Mix statistic: {key}')
    m2 = 'evidence_raw_sum' in schema
    if m2:
        from uda.variants import options
        coeff = options(variant)['M2']['evidence_loss']
        n = s['target_valid_pixels']
        require(all(sum(s[k+'_hist']) == n for k in ('E', 'D'))
                and all(s[k+'_sum'] <= n for k in ('E', 'D', 'r', 'conflict'))
                and s['r_sum'] >= n*.5 and s['support_sum'] <= s['structure_pixels'] <= n
                and math.isclose(s['evidence_raw_sum']*coeff, s['evidence_weighted_sum'], rel_tol=1e-6)
                and math.isclose(s['source_seg_sum']+s['evidence_weighted_sum'], s['source_sum'], rel_tol=1e-6)
                and all(.5*q-1e-6*v <= w <= q+1e-6*v and q <= v
                        for q, w, v in zip(s['undiscounted_hist'], s['effective_tgt_hist'], s['mix_tgt_hist'])),
                'Invalid evidence supervision or effective M2 weights')
    require(s['pairs'] <= s['teacher_images'] <= s['images']
            and s['teacher_images'] <= s['target_valid_pixels'] <= s['target_pixels']
            and sum(s['mix_src_hist']) == s['mix_src_pixels']
            and s['high_conf_pixels'] <= sum(s['high_hist'])
            and all(x <= y for x, y in zip(s['high_hist'], s['pseudo_hist']))
            and all(x <= y for x, y in zip(s['mix_src_hist'], s['source_hist']))
            and math.isclose(s['mix_source_loss_sum'] + s['target_loss_sum'], s['mix_sum'], rel_tol=2e-6),
            'Invalid target BN, class histogram or mix CE evidence')
    positive, effective = s['positive_target_updates'], s['effective_target_pixels']
    require(s['high_conf_pixels'] <= s['reliability_pixels'] <= s['target_valid_pixels']
            and s['mix_tgt_pixels'] <= s['reliability_pixels']
            and s['batch_q_sum'] <= positive <= steps and effective <= s['mix_tgt_pixels']
            and bool(positive) == bool(effective) == bool(s['batch_q_sum']) == bool(s['high_conf_pixels'])
            and (positive or not s['target_loss_sum'])
            and s['target_loss_sum'] <= s['mix_sum'] + 1e-6 * s['mix_sum']
            and math.isclose(sum(s['effective_tgt_hist']), effective, rel_tol=1e-9)
            and all(e <= v <= t for e, v, t in zip(s['effective_tgt_hist'], s['mix_tgt_hist'], s['pseudo_hist'])),
            'Inconsistent batch reliability or target contribution')
    require(s['updates'] == s['mix_updates'] == steps <= s['pairs'] <= min(s['mix_src_pixels'], s['mix_tgt_pixels'])
            and s['mix_src_pixels'] + s['mix_tgt_pixels'] == s['mix_valid_pixels']
            and sum(s['mix_tgt_hist']) == s['mix_tgt_pixels'] <= s['target_valid_pixels'] == sum(s['pseudo_hist'])
            and sum(s['srcs_draws']) == s['images'] == s['crop_hits'] + s['crop_misses']
            == s['pairs'] + s['single_class'] + s['no_source'] + s['invalid_target'] + s['covered_target']
            and s['q_sum'] <= s['images'] and s['confidence_sum'] <= s['target_valid_pixels']
            and math.isclose(s.get('source_seg_sum', s['source_sum']), s['head_sums'][0]+.4*sum(s['head_sums'][1:]), rel_tol=1e-6)
            and math.isclose(s['source_sum'] + s['mix_sum'], s['total_sum'], rel_tol=1e-7)
            and (steps or s == schema), 'Inconsistent Mix updates, pixels or losses')
    if steps == 1:
        q = s['high_conf_pixels'] / s['reliability_pixels']
        require(s['batch_q_sum'] == q, 'Wrong batch q')
        if m2:
            require(s['undiscounted_hist'] == [q*v for v in s['mix_tgt_hist']], 'Wrong pre-discount histogram')
        else:
            require(effective == q * s['mix_tgt_pixels']
                    and s['effective_tgt_hist'] == [q*v for v in s['mix_tgt_hist']], 'Wrong batch weight')


def batch_observation(s):
    return dict(size=s['images'], bn_size=s['teacher_images'], q_B=s['batch_q_sum'],
                valid_fraction=s['target_valid_pixels']/s['target_pixels'],
                confidence=s['confidence_sum']/s['target_valid_pixels'])


def check_observations(batches, stats):
    require(len(batches) == stats['updates'] and all(
        type(b['size']) is int and type(b['bn_size']) is int and 0 < b['bn_size'] <= b['size']
        and 0 < b['valid_fraction'] <= 1 and 0 <= b['confidence'] <= 1 and 0 <= b['q_B'] <= 1
        for b in batches) and sum(b['size'] for b in batches) == stats['images']
        and sum(b['bn_size'] for b in batches) == stats['teacher_images']
        and math.isclose(sum(b['q_B'] for b in batches), stats['batch_q_sum']),
        'Invalid target batch observations')


def summarize(s, variant='baseline'):
    n = s['updates']
    validate_stats(s, n, variant)
    if not n:
        return dict(s)
    def shares(hist):
        total = sum(hist)
        return [v / total if total else None for v in hist]

    extra = {}
    if 'transition_sums' in s:
        values = s['transition_sums']
        stages = []
        for i in range(0, 24, 8):
            change, base, gates, cells, edges, possible, kernel, strength = values[i:i+8]
            stages.append(dict(residual_ratio=change/base if base else None, gate=gates/cells if cells else None,
                               valid_ratio=edges/possible if possible else None,
                               concentration=kernel/cells if cells else None, strength=strength/n))
        extra['transitions'] = stages
    if 'evidence_raw_sum' in s:
        total, count = s['target_valid_pixels'], s['structure_pixels']
        extra.update({k+'_mean': s[k+'_sum']/total for k in ('E', 'D', 'conflict', 'r')})
        extra.update(structure_fraction=count/total, support_mean=s['support_sum']/count if count else None,
                     source_seg=s['source_seg_sum']/n, evidence_raw=s['evidence_raw_sum']/n,
                     evidence_weighted=s['evidence_weighted_sum']/n, source_total=s['source_sum']/n)
    return dict(s, **extra, teacher_batch_mean=s['teacher_images']/n, target_batch_mean=s['images']/n,
                target_valid_fraction=s['target_valid_pixels']/s['target_pixels'],
                teacher_class_fraction=shares(s['pseudo_hist']), source_class_fraction=shares(s['source_hist']),
                high_fraction_by_class=[h/v if v else None for h, v in zip(s['high_hist'], s['pseudo_hist'])],
                effective_target_class_fraction=shares(s['effective_tgt_hist']),
                effective_mix_hist=[a+b for a, b in zip(s['mix_src_hist'], s['effective_tgt_hist'])],
                loss_mix_source=s['mix_source_loss_sum']/n,
                loss_src=s['source_sum']/n, loss_mix=s['mix_sum']/n, loss_total=s['total_sum']/n,
                loss_src_main=s['head_sums'][0]/n, loss_src_aux1=s['head_sums'][1]/n,
                loss_src_aux2=s['head_sums'][2]/n, q_mean=s['q_sum']/s['images'],
                confidence_mean=s['confidence_sum']/s['target_valid_pixels'],
                crop_hit_rate=s['crop_hits']/s['images'], batch_q_mean=s['batch_q_sum']/n,
                effective_target_fraction=s['effective_target_pixels']/s['mix_tgt_pixels'],
                loss_mix_target=s['target_loss_sum']/n)
