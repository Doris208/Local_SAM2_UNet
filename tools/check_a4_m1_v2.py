"""python -B tools/check_a4_m1_v2.py runs only the standard-library checks."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import a4_m1_replay as val
from uda import evaluation, mecm, train_config as tc, variants
from uda.config import HIERA, require
from utils.logging_utils import write_json


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f'{fn.__name__} accepted an incompatible input')


def selection_checks():
    def item(gain=0., wins=0, error=.1, **changes):
        scores = dict.fromkeys(val.FIELDS, .5)
        scores.update(mIoU=.5+gain, E=error, **changes)
        return dict(scores=scores, tile_mIoU={str(i): .6 if i < wins else .5 for i in range(7)})

    baseline = item()
    good = item(.01, 4, .09)

    def trial(expected, a=baseline, b=baseline, c=baseline):
        runs = dict(normal=baseline, off_2=a, off_8=b, off_44=c, off_all=item(.4, 7, 0))
        decision = val.choose(runs)
        require(decision['removed'] == expected and decision['active_blocks'] ==
                [i for i in val.BLOCKS if i != expected], f'Bad selection: {decision}')
        return decision

    trial(None)
    trial(2, good)
    trial(8, good, item(.03, 5, .08), good)
    trial(44, good, good, good)
    trial(None, item(.03, 3, .08), item(.01, 4, .1), item(0., 7, .01))
    trial(None, item(.01, 4, .09, impervious_surface=.49), item(.01, 4, .09, low_vegetation=.49))
    decision = trial(44, item(.02, 3, .05), item(.04, 5, .11), good)
    require(decision['candidates']['44']['wins'] == 4, 'Expected exactly four wins')
    mismatch = item()
    mismatch['tile_mIoU']['other'] = mismatch['tile_mIoU'].pop('0')
    reject(trial, None, mismatch)
    reject(trial, None, item(float('nan')))
    reject(val.scores, [[0]*5]+[[1]*5 for _ in range(4)])
    m = val.scores([[3, 0, 1, 0, 0]]+[[1]*5 for _ in range(4)])
    require(m['E'] == .25 and m['errors_0_2'] == 1, 'Wrong orientation or denominator')


def identities(configured, tag):
    def default():
        return tc.resolve(tc.parser().parse_args([val.CONFIG, '--mode', 'uda']))[1]

    legacy = default()
    models, recipes = [], set()
    for blocks in val.LAYOUTS:
        for smoke in (True, False):
            with configured(blocks, tag, smoke) as (_, cfg):
                require(cfg['model']['active_blocks'] == list(blocks), 'Plan lost physical layout')
                src = cfg['source']
                reject(variants.identify, legacy['model'], src)
                reject(tc.check_common, legacy)
                reject(tc.check_recipe, legacy['uda'], 4, 'M1')
                for other in models:
                    if other['active_blocks'] != list(blocks):
                        reject(variants.identify, other, src)
                models.append(cfg['model'])
                recipes.add(cfg['recipe_sha256'])
                stats = mecm.empty_stats('M1')
                mecm.validate_stats(stats, 0, 'M1')
            reject(variants.identify, cfg['model'], src)
            reject(tc.check_common, cfg)
    require(len(recipes) == 8 and legacy == default(), 'Plan collision or leaked factory')
    variants.identify(legacy['model'], legacy['source'], HIERA)
    return legacy


def spatial_checks(layer):
    import torch
    from tools.a4_m1_model import adapt, local_projection, scale_reference
    from uda.structure import OFFSETS, reference

    def oracle(f, s):
        pooled = f.unfold(2, s, s).unfold(3, s, s).mean((-1, -2))
        h, w = pooled.shape[-2:]
        out = torch.empty_like(pooled)
        for y in range(h):
            for x in range(w):
                patch = pooled[..., max(0, y-1):y+2, max(0, x-1):x+2]
                out[..., y, x] = pooled[..., y, x]-patch.mean((-1, -2))
        return out

    idx = torch.arange(64, device='cuda')
    valid = torch.ones((1, 64, 64), device='cuda', dtype=torch.bool)
    origin = (idx < 32).expand_as(valid)
    f = torch.arange(256, device='cuda').reshape(1, 1, 16, 16).float().square().remainder(37)
    strips = torch.where(origin[:, None, ::4, ::4], 1., 7.)
    for s in (1, 2, 4):
        (diff, _, _), _ = scale_reference(f, valid, None, s, 1e-6)
        torch.testing.assert_close(diff, oracle(f, s), atol=1e-5, rtol=1e-5)
        if s > 1:
            previous = reference(f, valid)[0].unfold(2, s, s).unfold(3, s, s).mean((-1, -2))
            require(not torch.allclose(previous, diff), 'Sample does not distinguish pooling order')
        (delta, _, cells), _ = scale_reference(strips, valid, origin, s, 1e-6)
        require(cells.all() and not delta.any(), 'Mean crossed a source seam')
        (_, _, cells), _ = scale_reference(f, valid, (idx < 33).expand_as(valid), s, 1e-6)
        expected = torch.ones_like(cells)
        expected[..., 8//s] = False
        require(torch.equal(cells, expected), 'Mixed grid not removed')
        (_, _, cells), _ = scale_reference(f, valid[:, :-1, :-1], origin[:, :-1, :-1], s, 1e-6)
        require(not cells[..., -1, :].any() and not cells[..., -1].any()
                and cells[..., :-1, :-1].all(), 'Padding leaked into V2 cells')

    src = origin[:, None, ::4, ::4]
    cells = torch.ones_like(src)
    p = torch.randn(1, 32, 16, 16, device='cuda')
    a = local_projection(layer.local, p, cells, src)
    b = local_projection(layer.local, p+10*(~src), cells, src)
    torch.testing.assert_close(a*src, b*src, rtol=0, atol=0)
    x = torch.randn(1, 16, 16, 144, device='cuda', requires_grad=True)
    h = torch.randn(1, 16, 16, 32, device='cuda', requires_grad=True)
    f1 = torch.randn(1, 144, 16, 16, device='cuda', requires_grad=True)

    def apply(mask, source, audit=None):
        return adapt(layer, x, h, f1, mask, source, 1, audit=audit)

    with torch.no_grad():
        plain, plain_graph = apply(valid, None)
        for k, (dy, dx) in enumerate(OFFSETS):
            edge = plain_graph.valid[:, k]
            require(int(edge.sum()) == (16-abs(dy))*(16-abs(dx))
                    and (not dy or not edge[:, -1 if dy > 0 else 0, :].any())
                    and (not dx or not edge[..., -1 if dx > 0 else 0].any()), 'Wraparound edge')
        for single in (valid, ~valid):
            out, graph = apply(valid, single)
            torch.testing.assert_close(out, plain)
            torch.testing.assert_close(graph.weights, plain_graph.weights)
        isolated = torch.zeros_like(valid)
        isolated[:, 4:8, 4:8] = True
        for mask, source in ((isolated, origin), (~valid, origin), (valid, (idx[:, None]+idx).remainder(2)[None].bool())):
            out, graph = apply(mask, source)
            require(not graph.valid.any() and not graph.weights.any() and torch.equal(h, out)
                    and torch.isfinite(out).all(), 'Mass-zero regression')
        mask = valid[:, :-1, :-1]
        crossed = origin[:, :-1, :-1].clone()
        crossed[:, 5, 5] = False
        complete = torch.ones_like(src)
        complete[..., -1, :] = complete[..., -1] = False
        complete[..., 1, 1] = False
        audit = []
        _, graph = apply(mask, crossed, audit)
        require(audit[0]['rejected_cross_edges'] > 0 and not audit[0]['retained_cross_edges']
                and torch.equal(graph.cells, complete), 'Missing cross-source candidates or invalid cells')
        for k, (dy, dx) in enumerate(OFFSETS):
            def shift(t):
                return torch.roll(t, (-dy, -dx), (-2, -1))
            expected = complete & shift(complete) & (src == shift(src))
            if dy:
                expected[..., -1 if dy > 0 else 0, :] = False
            if dx:
                expected[..., -1 if dx > 0 else 0] = False
            w = graph.weights[:, k:k+1]
            opposite = (k+4) % 8
            require(torch.equal(graph.valid[:, k:k+1], expected) and torch.equal(w > 0, expected)
                    and not w[~expected].any() and torch.equal(w, shift(graph.weights[:, opposite:opposite+1])),
                    f'Invalid directed edge {dy, dx}')
    out, _ = apply(valid, origin)
    out.square().mean().backward()
    require(all(t.grad is not None and torch.isfinite(t.grad).all() for t in (x, h, f1, *layer.parameters()))
            and layer.value.weight.grad.abs().max() > 0, 'Broken prompt gradients')
    return audit[0]


def gpu_checks(configured, mapping, report, decision):
    import torch
    from uda import runtime
    selection_checks()
    original = identities(configured, report.name)
    task, info = evaluation.options(evaluation.parser().parse_args(
        [val.CONFIG, '--mode', 'uda', '--split', 'target_val', '--plan']))
    ds_cfg, ds = evaluation.selected_data(task, info, 'target_val')
    require(evaluation.selection_identity(task, info, ds_cfg, ds)['sha256'] == decision['selection_sha256'],
            'Preflight data differs from replay')
    image = ds[0]['image'][None].cuda()

    def initialize(cfg):
        torch.manual_seed(2026)
        net = variants.build_student(cfg['model'], cfg['source'], 5, cfg['hiera_checkpoint']).cuda()
        runtime.parameter_groups(net)
        shared = runtime.state_digest({k: v for k, v in net.state_dict().items() if not k.startswith('dynamic.')})
        return net.eval(), shared, torch.get_rng_state()

    def count(net):
        return sum(p.numel() for p in net.parameters() if p.requires_grad)

    old, shared, rng = initialize(original)
    params = count(old)
    prompts = {b: (count(m), runtime.state_digest(m.state_dict())) for b, m in zip(val.BLOCKS, old.dynamic)}
    del old
    checks = dict(original_trainable=params, layouts=[], active_blocks=decision['active_blocks'])
    for blocks in val.LAYOUTS:
        with configured(blocks, report.name, True) as (_, cfg):
            net, common, generator = initialize(cfg)
            require(common == shared and torch.equal(rng, generator) and net.transitions == val.BLOCKS
                    and net.active_blocks == blocks and len(net.dynamic) == len(blocks)
                    and count(net) == params-sum(n for b, (n, _) in prompts.items() if b not in blocks)
                    and all((count(m), runtime.state_digest(m.state_dict())) == prompts[b]
                            for b, m in zip(blocks, net.dynamic)), 'Changed initialization, layout or parameter count')
            errors = val.zero_check(net, image, 'bf16')
            probe = {}
            with torch.inference_mode(), runtime.autocast('bf16'):
                pred = net(image, role='teacher', monitor=True, details=True, probe=probe)
            expected = [(r['block'], r['channels'], r['scale'], tuple(n//r['grid'] for n in image.shape[-2:]))
                        for r in mapping(blocks)]
            require(probe['mapping'] == expected and (pred.affinity_s1 is None) == (2 not in blocks)
                    and len(pred.statistics) == 3 and all(bool(stat.any()) == (b in blocks)
                    for stat, b in zip(pred.statistics, val.BLOCKS)), 'Wrong physical transition mapping')
            checks['layouts'].append(dict(mapping=probe['mapping'], trainable=count(net), zero_errors=errors))
            if blocks == val.BLOCKS:
                checks['spatial'] = spatial_checks(net.dynamic[0])
            del pred, net
    write_json(report/'checks.json', checks)
    print('A4 V2 preflight', checks, flush=True)


if __name__ == '__main__':
    from tools.a4_m1_v2 import configured
    selection_checks()
    identities(configured, 'v2_20000101_000000_000000')
    require('torch' not in sys.modules, 'Unexpected runtime import')
    print('OK: A4 selection boundaries, 8 distinct plans, legacy/layout rejection, factory restoration, no torch')
