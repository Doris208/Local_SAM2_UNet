"""Optional CPU tensor checks for the A4 M1 V3 operators. Not imported by training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import a4_m1_v3 as app
from uda import mecm, teacher
from uda.config import require


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f'Unexpected acceptance by {fn.__name__}')


def tensor_checks():
    import torch
    from tools import a4_m1_v3_model as m

    opts = app.SPEC['options']['M1']
    close = torch.testing.assert_close
    torch.manual_seed(2026)

    def edges(image, origin=None, valid=None):
        return m.directional(image, m.geometry(image, valid, origin), opts)

    ramp = torch.arange(32.).view(1, 1, 1, 32).expand(1, 3, 32, 32).clone()
    require(not edges(torch.ones_like(ramp)).any(), 'C02 constant')
    e = edges(ramp)
    require((e[:, 0] == 1).all() and (e[:, 4] == 3).all() and not e[:, [1, 5]].any(), 'C02 ramp/wrap')
    ramp[:, 1:] = 0
    e = edges(ramp)
    close(e[:, 0], torch.full_like(e[:, 0], 1/3))
    close(e[:, 4], torch.ones_like(e[:, 4]))
    close(e, edges(ramp.flip(1)))
    valid = torch.ones(1, 32, 32, dtype=torch.bool)
    seam = valid.clone()
    seam[:, :, 1:3] = False
    gap = valid.clone()
    gap[:, :, 2] = False
    require(not edges(ramp, seam)[:, 4, :, 0].any() and not edges(ramp, valid, gap)[:, 4, :, 0].any(),
            'C03 crossed intermediate position')
    close(edges(ramp, seam)*seam[:, None], edges(ramp.masked_fill(~seam[:, None], 1e5), seam)*seam[:, None])

    for stride in opts['strides']:
        impulse = torch.zeros(1, 1, stride, stride)
        impulse[0, 0, 0, 0] = 8
        mask = torch.ones_like(impulse[:, 0], dtype=torch.bool)
        values, _, active = m.pool_prior(impulse, (mask,), stride)
        require(active.item() and values.flatten().tolist() == [8/(stride**2), 8.], 'C04 mean/max')
        mask[:, -1, -1] = False
        for masks in ((mask,), (mask, ~mask)):
            require(not m.pool_prior(impulse, masks, stride)[2].any(), 'C04 impure cell')
    z = torch.tensor([[[1., 2., 1000.], [3., 4., 1000.]]])[..., None]
    left = z < 1000
    mean = m.local_mean(z, (left, ~left))
    require((mean[left] == 2.5).all() and (mean[~left] == 1000).all(), 'C05 local mean')
    isolated = z == 3
    require(m.local_mean(z, (isolated,))[isolated].item() == 3, 'C05 isolated')

    # Two-source and single-source samples share parameters, never activations.
    image = torch.randn(2, 3, 64, 64)
    src = torch.ones(2, 64, 64, dtype=torch.bool)
    src[0, :, 32:] = False
    priors = m.make_priors(image, None, src, opts)
    changed = image.clone().masked_fill(~src[:, None], 999.)
    changed[1] *= 100
    other_priors = m.make_priors(changed, None, src, opts)
    units = torch.nn.ModuleList(m.Stage(opts, i) for i in range(3))
    counts = [sum(p.numel() for p in unit.parameters()) for unit in units]
    require(counts == [32675, 100100, 155972] and sum(counts) == 288747 and not hasattr(units[0], 'region')
            and units[1].region.query is not units[2].region.query, 'C09 stage parameter count/sharing')
    for i, (unit, prior, alt) in enumerate(zip(units, priors, other_priors)):
        values, groups, active = prior
        x = torch.randn(*values.shape[:3], opts['channels'][i], requires_grad=True)
        probe = {}
        y = unit(x, prior, probe=probe)
        require(torch.isfinite(y).all() and torch.equal(x, unit(x, prior, zero=True)), 'C08 zero')
        close(y[1:], unit(x[1:], m.make_priors(image[1:], None, None, opts)[i]), atol=1e-6, rtol=1e-5)
        require(abs(probe['alpha'].item()-opts['alpha_init'][i]) < 1e-7, 'C08 alpha')
        altered = x.detach().masked_fill(~groups[0], 500.)
        altered[1] *= 100
        same = groups[0][0, ..., 0]
        with torch.no_grad():
            for features, pyramid in ((altered, prior), (x, alt)):
                other = {}
                second = unit(features, pyramid, probe=other)
                for key in ('p', 'mean'):
                    close(probe[key][0][same], other[key][0][same])
                close(y[0][same], second[0][same])
                if i:
                    close(probe['regions'][0][1][0], other['regions'][0][1][0])
        content = {}
        unit(x, (values+1, groups, active), probe=content)
        require(not torch.allclose(content['detail'], probe['detail']), 'C05 prior not in detail content')
        if i:
            for a, t, b, mask in probe['regions']:
                for j in range(len(image)):
                    take = mask[j, :, 0]
                    read, write = a[j][:, take], b[j][take]
                    n = int(take.sum())
                    require(read.shape == (16, n) and write.shape == (n, 16) and not a[j][:, ~take].any(),
                            'C06 attention geometry or masked weights')
                    if n:
                        close(read.sum(-1), torch.ones(16))
                        close(write.sum(-1), torch.ones(n))
                    else:
                        require(not t[j].any(), 'C06 empty group')
            single = torch.zeros_like(active)
            single[:, 0, 0] = True
            one = {}
            unit(x, (values, (single,), single), probe=one)
            require((one['regions'][0][0][:, :, 0] == 1).all(), 'C06 singleton')
        blank = torch.zeros_like(active)
        require(torch.equal(x, unit(x, (values, (blank,), blank))), 'C06 invalid passthrough')
        mixed = src.clone()
        mixed[:, 1, 1] = False
        impure = m.make_priors(image, None, mixed, opts)[i]
        invalid = ~impure[2][..., 0]
        require(invalid.any() and torch.equal(x[invalid], unit(x, impure)[invalid]), 'C08 mixed cell')
        (y*torch.randn_like(y)).mean().backward()
        for name, p in [('input', x), *unit.named_parameters()]:
            require(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0,
                    f'C09 missing/zero/nonfinite gradient: stage {i+1} {name}')
        with torch.no_grad():
            unit.gate.weight.zero_()
            unit.gate.bias.zero_()
            stats, uniform = [], {}
            unit(x, prior, monitor=stats, probe=uniform)
            g = uniform['gate']
            close(g, torch.full_like(g, 1/g.shape[-1]))
            require(stats[0].shape == (8,) and not stats[0].requires_grad, 'C08 statistics')
            unit.gate.bias[0] = 1000.
            require(torch.equal(x, unit(x, prior)), 'C08 keep is not identity')

    for h, w in ((512, 512), (256, 320), (255, 319)):
        image = torch.zeros(1, 3, h, w)
        grids = m.make_priors(image, None, None, opts)
        for s, (data, _, active) in zip(opts['strides'], grids):
            require(data.shape == (1, (h+s-1)//s, (w+s-1)//s, 16)
                    and int(active.sum()) == (h//s)*(w//s), 'C10 padded geometry')
            require(m.align(data.permute(0, 3, 1, 2), (h, w)).shape[-2:] == (h, w), 'C10 restore')
    reject(m.geometry, torch.zeros(1, 3, 257, 320), None, None)

    logits = torch.zeros(2, 5, 1, 5)
    logits[0, 1, 0, :2] = 10
    logits[1, 1] = 10
    valid = torch.ones(2, 1, 5, dtype=torch.bool)
    valid[:, :, -1] = False
    labels, conf = teacher.pseudo(logits, valid)
    ok = torch.tensor([True, False])
    _, num, den, q = teacher.reliability(conf, valid, ok, .968)
    require((num, den, q) == (2, 4, .5) and labels[0].tolist() == [[1, 1, 0, 0, 255]], 'C11 pseudo/q')
    c = torch.tensor([[[True, True, False, False, False]]])
    ce = torch.tensor([[[1., 2., 3., 4., 999.]]], requires_grad=True)
    loss, parts = mecm.reduce_ce(ce, valid[:1], c, q, audit=True)
    require(loss.item() == 1.625 and parts['mix_valid_pixels'] == 4, 'C11 denominator')
    strong = torch.randn_like(logits[:1], requires_grad=True)
    raw = torch.nn.functional.cross_entropy(strong, labels[:1], ignore_index=255, reduction='none')
    actual, _ = mecm.reduce_ce(raw, valid[:1], c, q, audit=True)
    expected = (raw*torch.tensor([1., 1., .5, .5, 0.])).sum()/4
    close(actual, expected)
    close(torch.autograd.grad(actual, strong, retain_graph=True)[0], torch.autograd.grad(expected, strong)[0])
    print('C02-C11 CPU PASS', counts, sum(counts), flush=True)
    return counts


def offline():
    try:
        import torch
    except (ImportError, OSError) as exc:
        print('C02-C11 NOT RUN: torch unavailable:', exc)
        return
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    tensor_checks()


if __name__ == '__main__':
    offline()
