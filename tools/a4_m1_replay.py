"""Read-only A4 Target Val replay, layer decision and matched log comparison."""
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path

from uda import checkpoint as ck, diagnostics, evaluation, protocol, run_io, train_config
from uda.config import CLASSES, HIERA, load_config, plan, require
from utils.logging_utils import write_json

DIRECTION = 'potsdamRGB2vaihingenIRRG'
BASE = 'configs/sam2_unet/' + DIRECTION + '_sam2_unet'
CONFIG = BASE + '_M1.py'
HISTORY = {'baseline': BASE+'.py', 'M1': CONFIG}
BASELINE_ORIGINAL = Path(plan(load_config(HISTORY['baseline']), 'uda')['work_dir'])
BASELINE_ARCHIVE = BASELINE_ORIGINAL.with_name(DIRECTION+'_sam2_unet_uda_baseline')
BLOCKS = (2, 8, 44)
LAYOUTS = (BLOCKS, (8, 44), (2, 44), (2, 8))
CLASSES_A4 = CLASSES['isprs']
FIELDS = ['mIoU', *CLASSES_A4, 'E']
STEPS = tuple(range(500, 15001, 500))


def scores(matrix):
    m = protocol.metrics(matrix, CLASSES_A4, 'isprs')
    denom = sum(matrix[0])
    require(denom > 0, 'No true impervious_surface pixels')
    ious = [row['iou'] for row in m['per_class']]
    values = [m['mIoU'], *ious, matrix[0][2]/denom]
    require(all(v is not None and math.isfinite(v) and 0 <= v <= 1 for v in values), 'Invalid global metrics')
    return dict(zip(FIELDS, values), errors_0_2=matrix[0][2])


def difference(current, normal):
    return {k: 100*(current[k]-normal[k]) for k in FIELDS}


def choose(runs):
    """Compare unrounded ratios to the same trained M1 normal, never to off_all."""
    normal = runs['normal']
    candidates, eligible = {}, []
    for block in BLOCKS:
        row = runs[f'off_{block}']
        ref, cur = normal['scores'], row['scores']
        a, b = normal['tile_mIoU'], row['tile_mIoU']
        require(len(a) == 7 and a.keys() == b.keys(), f'Block {block}: mismatched tile IDs')
        require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                    for v in [*a.values(), *b.values(), *(d[k] for d in (ref, cur) for k in FIELDS)]),
                f'Block {block}: invalid score')
        wins = sum(b[t] > a[t] for t in a)
        tests = dict(global_gain=cur['mIoU'] > ref['mIoU'], error_lower=cur['E'] < ref['E'],
                     both_non_decreasing=all(cur[CLASSES_A4[i]] >= ref[CLASSES_A4[i]] for i in (0, 2)),
                     majority=wins >= 4)
        passed = all(tests.values())
        if passed:
            eligible.append((cur['mIoU']-ref['mIoU'], block))
        candidates[str(block)] = dict(tests=tests, wins=wins, eligible=passed, delta_pp=difference(cur, ref))
    removed = max(eligible)[1] if eligible else None
    for key, item in candidates.items():
        item['selected'] = int(key) == removed
    return dict(candidates=candidates, removed=removed, active_blocks=[i for i in BLOCKS if i != removed])


def result(matrix, tiles, ids, normal=None):
    require(set(tiles) == set(ids) and len(tiles) == 7, 'Wrong A4 Target Val tile IDs')
    sums = [[0]*5 for _ in range(5)]
    per_tile = {}
    for name, counts in tiles.items():
        m = protocol.metrics(counts, CLASSES_A4, 'isprs')
        per_tile[name] = m['mIoU']
        for i, row in enumerate(counts):
            for j, count in enumerate(row):
                sums[i][j] += count
    require(sums == matrix and sum(map(sum, sums)) == 38765405, 'Wrong global matrix or valid pixel count')
    values = scores(matrix)
    if normal is not None:
        for name, counts in tiles.items():
            require(list(map(sum, counts)) == list(map(sum, normal['tiles'][name])),
                    f'{name}: ground-truth support differs')
    ref = normal['scores'] if normal else values
    return dict(confusion_matrix=matrix, tiles=tiles, tile_mIoU=per_tile, scores=values,
                delta_pp=difference(values, ref),
                delta_errors_0_2=values['errors_0_2']-ref['errors_0_2'],
                tile_delta_pp={k: 100*(v-normal['tile_mIoU'][k]) if normal else 0. for k, v in per_tile.items()})


def zero_check(model, image, precision):
    import torch
    from SAM2UNet import SAM2UNet
    from uda.runtime import autocast
    require(not model.training, 'Zero regression needs eval mode')
    with torch.inference_mode(), autocast(precision):
        heads = model(image, zero=True)
        reference = SAM2UNet.forward(model, image)
        errors = [float((x.float()-y.float()).abs().max()) for x, y in zip(heads, reference)]
    require(len(errors) == 3 and all(e <= 1e-6 for e in errors), f'Zero regression: {errors}')
    return errors


def historical_run(config):
    if config == HISTORY['baseline'] and not (BASELINE_ORIGINAL/'run_state.json').is_file():
        return BASELINE_ARCHIVE
    return Path(plan(load_config(config), 'uda')['work_dir'])


@contextmanager
def history_location(work):
    """Translate only the confirmed A4 baseline relocation for diagnostics.history."""
    if work != BASELINE_ARCHIVE:
        yield
        return
    original = run_io.configuration

    def relocated(root, state, *names, **kwargs):
        data = original(root, state, *names, **kwargs)
        if root == work.resolve() and 'effective_config' in data:
            cfg = data['effective_config']
            require(cfg['task_id'] == 'A4' and cfg['name_dataset'] == DIRECTION
                    and cfg['config'] == HISTORY['baseline'] and cfg['mode'] == 'uda'
                    and cfg['ablation'] == 'baseline' and cfg['run_purpose'] == 'train'
                    and cfg['work_dir'] in (BASELINE_ORIGINAL.as_posix(), BASELINE_ARCHIVE.as_posix()),
                    f"{work}/config.json: unexpected A4 baseline origin {cfg['work_dir']}")
            train_config.check_common(cfg)
            # Only the runtime location changes. Keep the snapshot, identities,
            # digest inputs and all on-disk artifacts intact.
            data['effective_config'] = dict(cfg, work_dir=work.as_posix())
        return data

    try:
        run_io.configuration = relocated
        yield
    finally:
        run_io.configuration = original


def evidence(config, work, expected):
    args = evaluation.parser().parse_args([config, '--mode', 'uda', '--split', 'target_val',
                                           '--run-dir', str(work), '--backbone', HIERA])
    task, info = evaluation.options(args)
    state = protocol.read(work/'run_state.json')
    cfg = protocol.read(work/'config.json')['effective_config']
    require(state['status'] == 'completed' and state['progress']['iter'] == expected['runner']['max_iters']
            and state['task_id'] == 'A4' and state['direction'] == DIRECTION, f'{work}: incomplete or wrong A4 run')
    for key in (*protocol.SOURCE_FIELDS, 'ablation', 'recipe_sha256', 'mode', 'run_purpose', 'config',
                'name_dataset', 'source', 'target', 'uda', 'checkpoint', 'logging', 'target_test_enabled'):
        if cfg[key] != expected[key]:
            if key == 'model':
                old = cfg[key].get('implementation_sha256', {})
                new = expected[key].get('implementation_sha256', {})
                changed = [p for p in old.keys() | new.keys() if old.get(p) != new.get(p)]
                raise ValueError(f'{work}/config.json: model identity differs, changed files {changed}')
            raise ValueError(f'{work}/config.json: {key} differs: {cfg[key]} vs {expected[key]}')
    with history_location(work):
        path, sha, best, _, _, chosen = evaluation.evidence(args, task, info)
    require(best['run_purpose'] == expected['run_purpose'] and best['source_identity']['model'] == expected['model']
            and best['adaptation_identity']['recipe_sha256'] == expected['recipe_sha256']
            and best['initialization']['path'] == '/root/shared-nvme/weights/sam2_hiera_large.pt'
            and chosen['val_samples'] == 75 and chosen['val_tiles'] == 7
            and chosen['val_tile_valid_pixels'] == 38765405, f'{path}: unexpected A4 selection')
    return task, info, path, sha, best, chosen


def evaluate_old(model, loader, criterion, device, cfg, disabled, identity, normal):
    from uda.runtime import evaluate_tiles
    tiles = {}

    def tile(name, shape, patches, prediction, metrics):
        require(name not in tiles, f'Duplicate tile {name}')
        tiles[name] = metrics['confusion_matrix']

    with ExitStack() as hooks:
        for block in disabled:
            prompt = model.dynamic[model.transitions.index(block)]
            handle = prompt.register_forward_hook(lambda layer, args, output: (args[1], output[1]))
            hooks.callback(handle.remove)
        _, _, metrics, count = evaluate_tiles(model, loader, criterion, device, cfg, on_tile=tile)
    require(count == 7, 'Expected 7 fused tiles')
    return result(metrics['confusion_matrix'], tiles, identity['extents'], normal)


def replay_group(name, config, cached, selection):
    import torch
    from uda import runtime
    from utils.losses import DeepSupervisionCE

    work = historical_run(config)
    print(f'A4 {name} history: {work}', flush=True)
    _, expected = train_config.resolve(train_config.parser().parse_args([config, '--mode', 'uda']))
    task, info, path, sha, best, chosen = evidence(config, work, expected)
    cfg = best['source_identity']
    require(cfg['precision'] == 'bf16' and best['run_purpose'] == 'train'
            and cfg['evaluation']['tile_fusion'] and cfg['evaluation']['inference_mode'] == 'whole'
            and CLASSES_A4[0] == 'impervious_surface' and CLASSES_A4[2] == 'low_vegetation',
            f'{path}: unexpected precision, purpose, fusion or classes')
    ds_cfg, ds = evaluation.selected_data(task, info, 'target_val')
    identity = evaluation.selection_identity(task, info, ds_cfg, ds)
    require(identity == best['selection_identity'] and len(ds) == 75, f'{path}: Target Val identity differs')
    require(selection is None or selection == identity, f'{path}: historical A4 Target Val identities differ')
    source = dict(path=str(path), sha256=sha, best=best['best'], run_dir=str(work),
                  source_sha256=protocol.digest(cfg), recipe_sha256=expected['recipe_sha256'],
                  selection_sha256=identity['sha256'], initialization=best['initialization'])
    if cached is None:
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
                'CUDA with native BF16 required')
        device = torch.device('cuda', torch.cuda.current_device())
        torch.use_deterministic_algorithms(cfg['deterministic'])
        torch.backends.cudnn.deterministic = cfg['deterministic']
        torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
        model = evaluation.student_from_best(best, device)
        loader = runtime.prepare_tile_loader(cfg, ds, torch.Generator().manual_seed(2026))
        criterion = DeepSupervisionCE(ds.num_classes, ds.ignore_index, cfg['loss']['head_weights'])
        if name == 'M1':
            require(model.transitions == BLOCKS and len(model.dynamic) == 3, 'Expected historical three-layer M1')
            errors = zero_check(model, next(iter(loader))['image'].to(device), cfg['precision'])
    else:
        require(cached['source'] == source, f'{path}: cached source or digest differs')
        if name == 'M1':
            errors = cached['zero_errors']
            require(len(errors) == 3 and all(0 <= v <= 1e-6 for v in errors), 'Invalid zero regression')
    runs = {}
    modes = {'normal': ()}
    if name == 'M1':
        modes.update({f'off_{b}': (b,) for b in BLOCKS}, off_all=BLOCKS)
    for key, disabled in modes.items():
        print(name, key, path, flush=True)
        if cached is None:
            row = evaluate_old(model, loader, criterion, device, cfg, disabled, identity, runs.get('normal'))
        else:
            old = cached['runs'][key]
            row = result(old['confusion_matrix'], old['tiles'], identity['extents'], runs.get('normal'))
        if key == 'normal':
            m = protocol.metrics(row['confusion_matrix'], CLASSES_A4, 'isprs')
            row['validation'] = evaluation.validate_replay(chosen, len(row['tiles']), m)
        runs[key] = row
    record = dict(source=source, runs=runs)
    if name == 'M1':
        record['zero_errors'] = errors
    return identity, record


def replay(report, decision_path):
    saved = protocol.read(decision_path.with_name('replay.json')) if decision_path else None
    records, selection = {}, None
    for name, config in HISTORY.items():
        try:
            selection, records[name] = replay_group(name, config, saved['records'][name] if decision_path else None,
                                                    selection)
        except Exception as exc:
            raise RuntimeError(f'{historical_run(config)}: {exc}') from exc
    data = dict(selection=selection, records=records)
    decision = dict(choose(records['M1']['runs']), replay_sha256=protocol.digest(data),
                    sources={k: v['source'] for k, v in records.items()}, selection_sha256=selection['sha256'])
    if decision_path:
        require(saved == data and protocol.read(decision_path) == decision,
                f'{decision_path}: replay, selection rules or identity changed')
    write_json(report/'replay.json', data)
    write_json(report/'decision.json', decision)
    print('A4 M1 decision', decision['candidates'], 'active_blocks', decision['active_blocks'], flush=True)


def curve(work, selection_sha, recipe, best_sha):
    with history_location(work):
        rows, state, cfg, identity, _ = diagnostics.history(work)
    require(identity['selection_identity']['sha256'] == selection_sha and cfg['recipe_sha256'] == recipe
            and state['best_sha256'] == best_sha
            and state['status'] == 'completed' and cfg['run_purpose'] == 'train', f'{work}: mismatched logs')
    values = {}
    for row in run_io.committed_vals(rows):
        step = row['iter']
        cm = row['metrics']['confusion_matrix']
        require(step in STEPS and sum(map(sum, cm)) == 38765405 and row['val_samples'] == 75
                and row['val_tiles'] == 7 and row['selection_sha256'] == selection_sha, f'{work}: invalid step {step}')
        values[step] = scores(cm)
        require(values[step]['mIoU'] == row[ck.METRIC], f'{work}: mIoU mismatch at {step}')
    if len(values) == len(STEPS):
        diagnostics.selection(rows, state['best'], identity['selection_identity'])
    return values


def compare(report, curves, runs, decision):
    missing = {name: sorted(set(STEPS)-series.keys()) for name, series in curves.items()}
    rows = []
    for step in STEPS:
        row = dict(iter=step)
        for name, series in curves.items():
            if step not in series:
                continue
            row.update({name+'_'+k: v for k, v in series[step].items()})
            if name != 'V2' and step in curves['V2']:
                row.update({'V2_minus_'+name+'_'+k+'_pp': v for k, v in
                            difference(curves['V2'][step], series[step]).items()})
        rows.append(row)
    protocol.table(report/'comparison.csv', rows)
    summary = dict(runs=runs, active_blocks=decision['active_blocks'], selection_sha256=decision['selection_sha256'],
                   missing=missing, units='ratios, pixel counts and percentage-point differences',
                   scope='A4 Target Val development only. Selection and tuning share Val. No attribution to individual changes.')
    if any(missing.values()):
        write_json(report/'summary.json', summary)
        raise ValueError(f'Missing Target Val records, no interpolation: {missing}')
    for name, series in curves.items():
        best = max(STEPS, key=lambda i: series[i]['mIoU'])
        late = {k: math.fsum(series[i][k] for i in STEPS[-20:])/20 for k in FIELDS}
        summary[name] = dict(best_iter=best, best=series[best], step_9500=series[9500], late_mean=late)
    for name in HISTORY:
        changes = {k: difference(summary['V2'][k], summary[name][k]) for k in ('best', 'step_9500', 'late_mean')}
        late = changes['late_mean']
        summary['V2_vs_'+name] = dict(delta_pp=changes, late_error_lower=late['E'] < 0,
                                      late_mIoU_higher=late['mIoU'] > 0, peak_higher=changes['best']['mIoU'] > 0,
                                      late_regressions=[k for k in CLASSES_A4 if late[k] < 0])
    write_json(report/'summary.json', summary)
    print('A4 Target Val', summary, flush=True)
