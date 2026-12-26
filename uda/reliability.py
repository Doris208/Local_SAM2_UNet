"""Evidence supervision and label-preserving, pre-ClassMix reliability."""
import torch
import torch.nn.functional as F

from uda.config import require
from uda.structure import aggregate, finite, raw_affinity


def evidence_loss(e, labels):
    mask = labels.ne(255)
    alpha = 1 + e.float().permute(0, 2, 3, 1)[mask]
    y = labels[mask].unsqueeze(1)
    return finite((torch.digamma(alpha.sum(1)) - torch.digamma(alpha.gather(1, y)[:, 0])).mean(),
                  'source evidential loss')


def semantic(e, y, eps):
    e = finite(e.float(), 'teacher evidence')
    total = finite(e.sum(1), 'evidence mass')
    strength = 1 - e.size(1) / (total + e.size(1))
    chosen = e.gather(1, y[:, None])[:, 0]
    top, indices = e.topk(2, dim=1)
    rival = torch.where(indices[:, 0] == y, top[:, 1], top[:, 0])
    margin = (chosen-rival).relu() / (total+eps)
    return strength, margin, rival.gt(chosen)


def cells(x, valid, size):
    # Keep the same stride-four footprint for area reduction and nearest lookup.
    h, w = valid.shape[-2:]
    pad = (0, 4*size[1]-w, 0, 4*size[0]-h)
    count = F.avg_pool2d(F.pad(valid[:, None].float(), pad), 4, divisor_override=1)
    sums = F.avg_pool2d(F.pad(x.float()*valid[:, None], pad), 4, divisor_override=1)
    return sums / count.clamp_min(1)


@torch.no_grad()
def reliability(p, y, e, graph, valid, options):
    cfg, rel = options['M2'], options['relation']
    require(not graph.weights.requires_grad and y.shape == valid.shape and p.shape == e.shape,
            'M2 needs detached teacher outputs and aligned geometry')
    a = finite(graph.weights.float(), 'M2 affinity')
    grid = a.shape[-2:]
    labels = F.one_hot(y, p.size(1)).permute(0, 3, 1, 2)
    dominance, majority = cells(labels, valid, grid).max(1, keepdim=True)
    mass = a.sum(1, keepdim=True)
    neighbors = aggregate(cells(p, valid, grid), graph) / mass.clamp_min(rel['eps'])
    allow = (graph.cells & (a.ge(cfg['affinity']) & graph.valid).sum(1, keepdim=True).ge(cfg['min_neighbors'])
             & dominance.ge(cfg['dominance']))
    h, w = valid.shape[-2:]

    def expand(t):
        return F.interpolate(t.float(), scale_factor=4, mode='nearest')[..., :h, :w]

    use = valid & expand(allow)[:, 0].bool() & expand(majority)[:, 0].eq(y)
    gate = expand((mass/rel['mass_scale']).clamp_max(1))[:, 0] * use
    support = expand(finite(neighbors, 'M2 neighborhood')).gather(1, y[:, None])[:, 0].clamp(0, 1)
    strength, margin, conflict = semantic(e, y, rel['eps'])
    mix = cfg['structure_mix'] * gate
    score = finite((1-mix)*strength*margin + mix*support, 'M2 R').clamp(0, 1)
    r = 1 - cfg['discount']*(1-score)
    return dict(E=strength, D=margin, conflict=conflict, gate=gate, support=support, R=score, r=r)


def observe(prediction, p, y, valid, keep, cfg, trace, probe):
    """Map weak-batch outputs back by keep. Eligible pair filtering happens later."""
    extra = {}
    if prediction.statistics:
        extra['transition_sums'] = torch.stack(prediction.statistics).flatten().double().tolist()
    if not cfg['modules']['M2']:
        return extra, {}
    graph = prediction.affinity_s1
    opts = cfg['uda']['options']
    mask = valid[keep]
    maps = reliability(p, y, prediction.evidence, graph, mask, opts)
    if probe is not None:
        original = probe['aggregate_input']
        for key in ('weights', 'valid', 'cells'):
            a, b = getattr(original, key), getattr(graph, key)
            require(a.data_ptr() == b.data_ptr() and torch.equal(a, b), 'Teacher affinity not shared: '+key)
        raw = raw_affinity(prediction.levels[0], mask, opts['relation'])
        require(torch.equal(raw.valid, graph.valid), 'Reference edges changed')
        other = reliability(p, y, prediction.evidence, raw, mask, opts)
        trace.update(shared_affinity=True, fallback_fraction=float((maps['gate'][mask] == 0).float().mean()),
                     no_neighbor_fraction=float((~graph.valid.any(1))[graph.cells[:, 0]].float().mean())
                     if graph.cells.any() else None,
                     support_delta_max=float((maps['support']-other['support'])[mask].abs().max()))
        maps['raw_r'] = other['r']
    active = maps['gate'].gt(0)
    for name in ('E', 'D', 'conflict', 'support', 'r'):
        selected = maps[name][active if name == 'support' else mask]
        extra[name+'_sum'] = selected.double().sum().item()
        if name in ('E', 'D'):
            extra[name+'_hist'] = torch.bincount((selected*10).long().clamp_max(9), minlength=10).tolist()
    extra['structure_pixels'] = int(active.sum())
    full = {}
    for name in ('support', 'gate', 'r', 'raw_r'):
        if name in maps:
            full[name] = maps[name].new_zeros(valid.shape)
            full[name][keep] = maps[name].masked_fill(~mask, 0)
    return extra, full


def target_weights(maps, ok, src, tgt, labels, q, stats, trace, audit):
    r = maps['r'][ok]
    weights = src.float() + (r*q)*tgt
    effective = weights.double()*tgt
    hist = torch.stack([(effective*(labels == i)).sum() for i in range(5)]).tolist()
    stats.update(effective_tgt_hist=hist, effective_target_pixels=sum(hist),
                 positive_target_updates=int(sum(hist) > 0),
                 undiscounted_hist=[q*v for v in stats['mix_tgt_hist']])
    if audit:
        expected = torch.zeros_like(weights)
        expected[src] = 1
        expected[tgt] = q*maps['r'][ok.nonzero().flatten()][tgt]
        require(not weights.requires_grad and torch.equal(expected, weights)
                and (weights[tgt] >= .5*q).all() and (weights[tgt] <= q).all()
                and (weights[~(src | tgt)] == 0).all(), 'M2 ClassMix alignment or bounds')
        torch.testing.assert_close(effective.sum(), weights[tgt].double().sum())
        torch.testing.assert_close(torch.tensor(hist, dtype=torch.double, device=weights.device),
                                   torch.bincount(labels[tgt].cpu(), weights=weights[tgt].double().cpu(), minlength=5).to(weights.device))
        if 'raw_r' in maps:
            trace['weight_delta_max'] = float((weights[tgt]-q*maps['raw_r'][ok][tgt]).abs().max())
    return weights


def weighted_ce(ce, valid, c, weights, audit):
    src, tgt = valid & c, valid & ~c
    n = int(valid.sum())
    require(n > 0 and not weights.requires_grad, 'Invalid M2 supervision')
    loss = (ce*weights).sum()/n
    source = (ce.detach()*src).sum()/n
    target = (ce.detach()*weights*tgt).sum()/n
    if audit:
        independent = ce.detach().double()
        actual = (independent[tgt]*weights[tgt]).sum()/n
        torch.testing.assert_close(target, actual.float())
        torch.testing.assert_close(loss.detach(), (independent[src].sum()/n + actual).float())
    return loss, dict(mix_valid_pixels=n, mix_source_loss_sum=source.item(), target_loss_sum=target.item())
