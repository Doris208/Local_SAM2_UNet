"""Standard-library contracts by default. --gpu adds real C2 initialization and gradient checks."""
import argparse
import ast
from copy import deepcopy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda.ablation_protocol import catalog, job, register
from uda import baselines, evaluation, mecm, protocol, train_config
from uda.config import (BACKBONES, CHANNELS, COMPARISON_TASKS, DINO, EXPERIMENTS, PROJECT, VARIANTS,
                        list_configs, plan, require)
from uda.variants import FILES, build_student, identify, options


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError(f'Unexpected acceptance: {fn.__name__}')


def formulas():
    cfg = options('M2')
    eps = cfg['relation']['eps']

    def semantic(e, y):
        return 1-5/(5+sum(e)), max(0, e[y]-max(e[:y]+e[y+1:]))/(sum(e)+eps)

    for e, y, E, D in (([95, 0, 0, 0, 0], 0, .95, 1), ([48, 47, 0, 0, 0], 0, .95, 1/95),
                       ([95, 0, 0, 0, 0], 1, .95, 0), ([5, 5, 0, 0, 0], 0, 2/3, 0), ([0]*5, 0, 0, 0)):
        a, b = semantic(e, y)
        assert math.isclose(a, E) and math.isclose(b, D, abs_tol=1e-7)
    for mass, count, pure in ((0, 0, True), (1, 1, True), (4, 4, False), (4, 4, True)):
        g = min(1, mass/4) if count >= 2 and pure else 0
        for sem in (0., .3, 1.):
            R = (1-.5*g)*sem+.5*g
            assert g or R == sem
            r = 1-.5*(1-R)
            for q in (0., .4, 1.):
                assert .5*q <= q*r <= q
                loss = (2+3*q*r)/2
                assert q or loss == 1
                assert r != 1 or loss == (2+3*q)/2
    from uda.runner import advance
    from uda.checkpoint import initial_progress
    for variant in ('baseline', *VARIANTS):
        zero = mecm.empty_stats(variant)
        mecm.validate_stats(zero, 0, variant)
        reject(mecm.validate_stats, zero, 0, 'M2' if variant != 'M2' else 'baseline')
    for skip in ('all_ignore', 'no_mix', 'fp16_overflow'):
        p = initial_progress('uda')
        assert not advance(p, 1, 1, skip, {'runner': {'max_iters': 4}})
        assert not p['iter'] and not p['teacher_updates'] and p[skip+'_batches'] == 1


def local():
    for f in (*FILES, 'uda/config.py', 'uda/run_io.py', 'uda/protocol.py', 'uda/diagnostics.py',
              'uda/evaluation.py', 'uda/ablation_protocol.py', 'uda/teacher_diagnostic.py',
              'tools/sam2_ablation.py', 'tools/check_sam2_structure.py'):
        if f.endswith('.py'):
            ast.parse((PROJECT/f).read_text('utf-8'), filename=f)
    assert len(list_configs()) == 8
    for b in BACKBONES:
        args = baselines.parser().parse_args(['plan', '--protocol-dir', EXPERIMENTS+'/compare', '--backbone', b])
        matrix = baselines.make_matrix(args, [2026])
        assert len(matrix['training']) == 12
        print(b, protocol.digest(matrix))
    tasks = catalog()
    configs, paths, keys, ids = set(), set(), set(), set()
    for (tid, variant), t in tasks.items():
        base = tasks[tid, 'baseline']
        cfg = job(t)['settings']
        train_config.check_common(cfg)
        assert t['data'] == base['data'] and cfg['runner']['max_iters'] == 15000
        assert all(cfg[k]['channel_order'] == CHANNELS[t['data']['train'][k]['view']] for k in ('source', 'target'))
        assert cfg['model']['input_channels'] == 3 and cfg['seed'] == 2026
        configs.add(t['config'])
        paths.add(cfg['work_dir'])
        ids.add(cfg['experiment_id'])
        keys.add(protocol.key(tid, 'uda', 2026, variant))
        if variant == 'baseline':
            continue
        assert t['modules'] == {k: k in variant.split('_') for k in ('M1', 'M2')}
        assert cfg['model']['options'] == cfg['uda']['options'] == options(variant)
        assert t['name'] == Path(t['config']).stem == base['name']+'_'+variant
        assert cfg['name'] == t['name'] and cfg['model']['structure_source'] == cfg['structure_source']
        assert cfg['work_dir'] == base_path(base, variant)
        assert cfg['experiment_id'] == f'{tid}_sam2_unet_{variant}_uda_targetbn_warm_15k'
        short = job(t, 'audit')['settings']
        assert short['deterministic'] and short['runner']['max_iters'] == 4
        train_config.check_common(short)
        replay = evaluation.parser().parse_args([t['config'], '--mode', 'uda', '--plan', '--split', 'target_val'])
        assert evaluation.options(replay)[1]['experiment_id'] == cfg['experiment_id']
        reject(plan, t, 'source_only')
        reject(plan, t, 'uda', backbone=DINO)
        bad = deepcopy(t)
        bad['modules']['M1'] = not bad['modules']['M1']
        reject(plan, bad, 'uda')
        reject(plan, dict(t, name=t['name']+'_M2'), 'uda')
        reject(identify, dict(cfg['model'], variant_version='obsolete'), cfg['source'])
    assert len(configs) == len(paths) == len(keys) == len(ids) == 24
    assert len(tasks) == len(COMPARISON_TASKS)*4
    grid = register({})
    assert grid['training'].keys() == keys and len({protocol.result_dir('results', j['settings'], matrix=grid)
                                                   for j in grid['training'].values()}) == 24
    reject(register, {'C2/M1': job(tasks['C2', 'M2'])['run_dir']})
    a, b = [job(tasks['C2', k])['settings'] for k in ('M1', 'M1_M2')]

    def resolve(cfg, *args):
        return train_config.resolve(train_config.parser().parse_args([cfg['config'], '--mode', 'uda', *args]))

    reject(resolve, a, '--work-dir', b['work_dir'])
    reject(resolve, job(tasks['C2', 'baseline'])['settings'], '--work-dir', a['work_dir'])
    reject(resolve, a, '--resume-from', b['work_dir']+'/latest.pth', '--work-dir', a['work_dir']+'_resume')
    reject(resolve, a, '--resume-from', a['work_dir']+'/latest.pth', '--work-dir', a['work_dir'])
    reject(resolve, a, '--work-dir', a['datasets_root']+'/'+Path(a['work_dir']).name)
    resolve(a, '--resume-from', a['work_dir']+'/latest.pth', '--work-dir', a['work_dir']+'_resume')
    formulas()
    assert 'torch' not in sys.modules
    print('OK: 8 originals, 12+12 legacy plans, 18 variants, 24 UDA identities, exclusions and formula bounds')


def base_path(base, variant):
    return f"{EXPERIMENTS}/work_dirs/{base['name_dataset']}/{base['name']}_{variant}_uda_targetbn_warm_15k"


def gpu():
    import torch
    from uda import runtime
    from uda.data import guard_target_train
    from uda.runner import source_stream
    from uda.structure import OFFSETS, neighbor, raw_affinity, source_footprint
    from uda.reliability import evidence_loss, reliability, semantic, weighted_ce
    from utils.losses import DeepSupervisionCE

    tasks = catalog()
    task = tasks['C2', 'M1_M2']
    cfg = job(task)['settings']
    guard_target_train(cfg['target']['root'])
    stream = source_stream(task, cfg)
    for _ in range(10):
        batch = next(stream)
        source = batch['source']
        if source['label'].ne(255).any():
            break
    require(source['label'].ne(255).any(), 'No valid real source batch')
    x, labels = source['image'].cuda(), source['label'].cuda()
    mask = source_footprint(source['meta'], x)

    def initialize(v):
        spec = job(tasks['C2', v])['settings']
        torch.manual_seed(cfg['seed'])
        model = build_student(spec['model'], cfg['source'], 5, cfg['hiera_checkpoint']).cuda().eval()
        runtime.parameter_groups(model)
        return model

    def digest(model, prefix):
        return runtime.state_digest({k: v for k, v in model.state_dict().items() if k.startswith(prefix)})

    base = initialize('baseline')
    rng = torch.get_rng_state()
    common = runtime.state_digest(base.state_dict())
    levels = []

    def observe(xs, _):
        levels.extend(xs)

    with torch.no_grad(), runtime.autocast('bf16'):
        heads = base(x, feature_hook=observe)
    del base
    for variant in VARIANTS:
        model = initialize(variant)
        shared = {k: v for k, v in model.state_dict().items() if not k.startswith(('dynamic.', 'evidence_head.'))}
        require(torch.equal(rng, torch.get_rng_state()) and runtime.state_digest(shared) == common, 'Changed initialization')
        del shared
        if variant == 'M1':
            assert not hasattr(model, 'evidence_head')
            dynamic = digest(model, 'dynamic.')
            del model
        elif variant == 'M2':
            assert not hasattr(model, 'dynamic')
            readout = digest(model, 'evidence_head.')
            with torch.no_grad(), runtime.autocast('bf16'):
                for expected, got in zip(heads, model(x)):
                    torch.testing.assert_close(got, expected)
            del model
    assert dynamic == digest(model, 'dynamic.') and readout == digest(model, 'evidence_head.')
    with torch.no_grad(), runtime.autocast('bf16'):
        zero = model(x, valid=mask, details=True, zero=True)
        for expected, got in zip((*levels, *heads), (*zero.levels, *zero.heads)):
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
        del zero
        calls, probe = [], {'inputs': []}
        handles = [wrapper.block.register_forward_hook(
            lambda mod, args, out, i=i: calls.append((i, tuple(args[0].shape), tuple(out.shape))))
            for i, wrapper in enumerate(model.encoder.blocks)]
        try:
            result = model(x, valid=mask, details=True, probe=probe)
        finally:
            for handle in handles:
                handle.remove()
        require([i for i, _, _ in calls] == list(range(48)), 'Unexpected Hiera execution order')
        torch.testing.assert_close(result.levels[0], levels[0], rtol=0, atol=0)
        for s, (before, plain) in enumerate(probe['inputs']):
            def relative(a, b):
                return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-6))
            change = relative(before, plain)
            impact = relative(result.levels[s+1], levels[s+1])
            print('transition', calls[model.transitions[s]], 'input delta', change, 'level delta', impact)
            require(change > 0 and impact > 0, 'Inactive transition')
        del result, probe, levels, heads
        h, w = x.shape[-2:]
        image = x[:1, :, :min(h, w)-32, :min(h, w)]
        valid = torch.ones_like(image[:, 0], dtype=torch.bool)
        valid[..., -3:, :] = False
        image = image.masked_fill(~valid[:, None], 0)
        test = model(image, valid=valid, details=True, evidence=True, role='teacher')
        assert test.heads[0].shape[-2:] == image.shape[-2:] and not test.affinity_s1.cells[:, :, -1].any()
    graph = test.affinity_s1
    for k, d in enumerate(OFFSETS):
        assert torch.equal(graph.weights[:, k], neighbor(graph.weights[:, (k+4)%8], *d))
        assert not graph.weights[:, k][~neighbor(torch.ones_like(graph.valid[:, k]), *d)].any()
    from uda import teacher
    p = test.heads[0].float().softmax(1)
    assert teacher.reliability(p.amax(1), torch.zeros_like(valid), valid.flatten(1).any(1), .968)[-1] is None
    y = p.argmax(1)
    none = raw_affinity(test.levels[0], torch.zeros_like(valid), cfg['uda']['options']['relation'])
    assert not none.weights.any()
    maps = reliability(p, y, test.evidence, none, valid, cfg['uda']['options'])
    assert not maps['gate'].any()
    torch.testing.assert_close(maps['R'], maps['E']*maps['D'])
    ce = -p.amax(1).clamp_min(1e-8).log()
    c = valid.clone()
    c[..., ::2] = False
    for q in (0., 1.):
        w = (valid & c).float() + q*(valid & ~c).float()
        loss, _ = weighted_ce(ce, valid, c, w, True)
        torch.testing.assert_close(loss, mecm.reduce_ce(ce, valid, c, q, audit=True)[0])
    e = x.new_tensor([[95, 0, 0, 0, 0], [48, 47, 0, 0, 0], [0, 95, 0, 0, 0], [0]*5, [5, 5, 0, 0, 0]])
    E, D, _ = semantic(e, labels.new_zeros(5), 1e-6)
    torch.testing.assert_close(E[:2], E.new_tensor([.95, .95]))
    torch.testing.assert_close(D, D.new_tensor([1, 1/95, 0, 0, 0]))
    with runtime.autocast('bf16'):
        out = model(x, valid=mask, details=True, evidence=True)
    evidence_loss(out.evidence, labels).backward()
    for name, param in model.named_parameters():
        require((param.grad is not None) == name.startswith('evidence_head.'), 'Evidence leakage: '+name)
    model.zero_grad(set_to_none=True)
    criterion = DeepSupervisionCE(5, 255, cfg['loss']['head_weights'])
    criterion.objective(criterion.sums(out.heads, labels), int(labels.ne(255).sum())).backward()
    for name, param in model.named_parameters():
        if not param.requires_grad or name.startswith(('up4.', 'evidence_head.')):
            require(param.grad is None, 'Unexpected gradient: '+name)
        elif name.startswith('dynamic.') or name.startswith(tuple(
                f'encoder.blocks.{i}.prompt_learn.' for i in model.transitions)):
            require(param.grad is not None and torch.isfinite(param.grad).all() and param.grad.any(),
                    'Missing or degenerate transition gradient: '+name)
    print('Verified real BF16 transition, geometry, source gradients and evidence isolation', runtime.cuda_memory(x.device))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    local()
    if args.gpu:
        gpu()
