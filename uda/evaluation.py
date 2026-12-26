"""Replay Target Val, diagnose Source Val or evaluate locked Target Test. Heavy imports are runtime-only."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from uda import checkpoint as ck, run_io
from uda.config import BACKBONES, DINO, EVAL_SPLITS, HIERA, MODES, PROJECT, SELECTION, eval_paths, load_config, plan, require
from uda.variants import build_student, identify
from uda.protocol import (results_root, batch_dir, best_path, check_best, child, digest, key, load_lock, metrics, read,
                          result_dir, safe_output)
from uda.train_config import UDA_VERSION, INCOMPATIBLE, _MethodOption, _path
from utils.logging_utils import claim_output_dirs, environment_info, run_logger, timestamp, write_json


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('config')
    cli.add_argument('checkpoint', nargs='?')
    cli.add_argument('--backbone', choices=BACKBONES, action=_MethodOption)
    cli.add_argument('--mode', required=True, choices=MODES, action=_MethodOption)
    cli.add_argument('--split', required=True, choices=tuple(EVAL_SPLITS), action=_MethodOption)
    for name in ('run-dir', 'manifest', 'datasets-root', 'show-dir'):
        cli.add_argument('--'+name)
    cli.add_argument('--seed', type=int, default=2026)
    cli.add_argument('--num-workers', type=int)
    cli.add_argument('--eval', choices=['mIoU'], default='mIoU')
    cli.add_argument('--color-patches-only', action='store_true',
                     help='Export only color PNG patches from fused predictions, keeping all metrics')
    for flag in ('plan', 'export-patches', 'audit-source'):
        cli.add_argument('--'+flag, action='store_true')
    return cli


def options(args):
    source = args.split == 'source_val'
    if args.color_patches_only:
        require(not args.audit_source, 'Source audit requires whole-tile exports')
        args.export_patches = True
    require(not (args.checkpoint and args.run_dir), 'Choose a best file or --run-dir')
    require(not args.manifest or args.split == 'target_test', 'Manifest only applies to target_test')
    require(not args.audit_source or (source and (args.plan or args.run_dir)), 'Source audit needs --run-dir')
    require(args.num_workers is None or args.num_workers >= 0, 'Negative workers')
    require(0 <= args.seed < 2**32, 'Invalid seed')
    if not args.plan:
        if args.split == 'target_test':
            require(args.manifest, 'target_test requires a locked manifest')
        elif source:
            require(args.checkpoint or args.run_dir, 'source_val requires a best or run directory')
        else:
            require(args.run_dir, 'target_val requires --run-dir for committed selection evidence')
    task = load_config(args.config)
    info = plan(task, args.mode, args.seed, args.datasets_root, backbone=args.backbone or HIERA,
                warm_source=args.split == 'target_test')
    if args.mode == 'uda':
        info['uda_version'] = UDA_VERSION
    for path in (args.run_dir, args.checkpoint, args.manifest, args.show_dir, info['datasets_root']):
        if path is not None:
            _path(path)
    if args.show_dir:
        output = _path(args.show_dir)
        for p in (info['datasets_root'], args.run_dir, info['work_dir']):
            if p:
                require(output != _path(p) and _path(p) not in output.parents, 'Output overlaps data or training')
    return task, info


def selected_data(task, info, split):
    """Resolve exactly one labeled split. Training and independent evaluation share these checks."""
    from datasets import build_dataset
    from datasets.uda_dataset import checked_path
    from uda.data import labeled_config

    role, part = EVAL_SPLITS[split]
    spec = info[role]
    root = Path(spec['root'])
    context = f"{info['task_id']}/{split}/{spec['domain']}/{spec['view']} at {root}"
    try:
        cfg = labeled_config(task, info, role)
        base = read(PROJECT / 'configs/datasets' / (spec['dataset'] + '.json'))
        require(cfg['loader']['patch_stem_template'] == base['loader']['patch_stem_template']
                and all(cfg[k] == base[k] for k in ('palette', 'ignore_color', 'reduce_zero_label'))
                and cfg['channel_order'] == spec['channel_order'], 'Unexpected palette, channels or label convention')
        policy = cfg['loader'][part]
        require(policy['spatial_mode'] == 'native' and not any(v for k, v in policy.items() if k != 'spatial_mode'),
                'Evaluation requires unaugmented native windows')
        for name in ('tile_manifest.csv', 'patch_metadata.csv', 'split_manifest.json'):
            checked_path(info['datasets_root'], root/'metadata'/name)
        for folder in ('img_dir', 'ann_dir'):
            checked_path(info['datasets_root'], root/cfg[folder]/part, directory=True)
        ds = build_dataset(cfg, split=part, data_root=root, with_labels=True)
        for paths in (ds.images, ds.labels):
            for path in paths.values():
                checked_path(Path(info['datasets_root']).resolve(), path)
        if part == 'test' and task['group'] == 'ngmseg':
            prefix = base['test_prefix'][cfg['domain'][-2:]]
            require(all(s.startswith(prefix) and ds.patch_metadata[s]['tile_id'] == prefix.rstrip('_') for s in ds.stems),
                    f'Expected only {prefix} test windows')
        return cfg, ds
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ValueError(f'{context}: {exc}') from exc


def split_identity(ds, cfg):
    root = ds.data_root
    splits = read(root/cfg['split_manifest'])['splits']
    return dict(splits={k: sorted(map(str, v)) for k, v in splits.items()},
                manifest_sha256=digest({k: ck.file_digest(root/'metadata'/k)
                                        for k in ('tile_manifest.csv', 'patch_metadata.csv', 'split_manifest.json')}),
                classes=cfg['classes'], source_labels=cfg['source_labels'], label_remap=cfg['loader']['label_remap'],
                palette=cfg['palette'], ignore_index=cfg['ignore_index'], normalization=cfg['loader']['normalization'])


def selection_identity(task, info, cfg, ds):
    from uda.exports import read_extents
    from uda.protocol import check_selection

    def files(paths):
        return digest({p.relative_to(ds.data_root).as_posix(): ck.file_digest(p) for p in paths.values()})

    extents = read_extents(ds.data_root/'metadata/tile_manifest.csv', ds)
    context = f"{info['task_id']}/target_val {ds.data_root}"
    require(ds.split == 'val' and ds.data_root == Path(info['target']['root']).resolve()
            and len(ds) == sum(t['patch_count'] for t in extents.values()), f'{context}: wrong split or patch count')
    counts = {tile: 0 for tile in extents}
    for patch in ds.patch_metadata.values():
        tile = patch['tile_id']
        counts[tile] += 1
        require(patch['tile_shape'] == (extents[tile]['height'], extents[tile]['width']),
                f'{context}: inconsistent tile shape for {tile}')
    require(all(counts[t] == e['patch_count'] for t, e in extents.items()), f'{context}: wrong tile patch count')
    identity = dict(version=1, selection=SELECTION, group=info['group'], task_id=info['task_id'], direction=info['name_dataset'],
                    role='target', split=ds.split, domain=cfg['domain'], view=cfg['view'],
                    channel_order=cfg['channel_order'], patches=len(ds), tiles=len(extents), extents=extents,
                    spatial_sha256=digest(ds.patch_metadata), input_sha256=files(ds.images), gt_sha256=files(ds.labels),
                    **split_identity(ds, cfg))
    identity['sha256'] = digest(identity)
    check_selection(identity, info, task)
    return identity


def fingerprint(ds, cfg):
    root = ds.data_root
    files = [root / 'metadata' / name for name in ('tile_manifest.csv', 'patch_metadata.csv', 'split_manifest.json')]
    if cfg['domain'] != 'vaihingen':
        files.append(root / 'metadata' / (cfg['view']+'.json'))
    files.extend(ds.images.values())
    files.extend(ds.labels.values())
    return digest({p.relative_to(root).as_posix(): ck.file_digest(child(root, p.relative_to(root))) for p in files})


def evidence(args, task, info):
    record = replay = protocol = None
    run = Path(args.run_dir).resolve() if args.run_dir else None
    path = Path(args.checkpoint) if args.checkpoint else None
    if args.split == 'target_test':
        if Path(args.manifest).name == 'ablation.lock.json':
            from uda.ablation_protocol import load
            protocol = load(args.manifest)
        else:
            protocol = load_lock(args.manifest)
        entry = key(info['task_id'], args.mode, args.seed, info.get('ablation', 'baseline'))
        origin = protocol['matrix']['evaluations'].get(entry)
        require(origin is not None, f'{entry} is not registered')
        record = protocol['runs'][origin]
        registered = protocol['matrix']['training'][entry]['settings']
        if protocol['matrix'].get('result_layout') == 'ablation':
            from uda.ablation_protocol import check_files
            require(args.config == registered['config'] or task['config'] == registered['config'], 'Wrong lock entry')
            check_files(entry, record)
        require(all(info[role][k] == registered[role][k] for role in ('source', 'target')
                    for k in ('domain', 'view', 'channel_order', 'dataset')), 'Direction changed after lock')
        require(not run or run == Path(record['run_dir']), 'Run differs from lock')
        run = Path(record['run_dir'])
        if not args.datasets_root:
            info['datasets_root'] = protocol['matrix']['datasets_root']
        require(not (Path(args.manifest).parent / 'frozen').exists(), 'Frozen protocol is read-only')
        if args.run_dir:
            require(read(run / 'run_state.json')['best'] == record['best'], 'Run best changed')
        if path is None:
            path = best_path(run, record['best'])
    elif run:
        from uda.diagnostics import aggregate, best_checkpoint, history, selection
        events, state, cfg, identity, _ = history(run)
        require(cfg['task_id'] == info['task_id'] and cfg['mode'] == args.mode and cfg['seed'] == args.seed
                and cfg.get('run_purpose', 'train') in ('train', 'smoke'), 'Wrong replay run')
        require(cfg['selection'] == SELECTION, 'Legacy source selection cannot be replayed as Target Val')
        if not args.datasets_root:
            info['datasets_root'] = cfg['datasets_root']
        chosen = selection(events, state['best'], identity['selection_identity'])
        if args.mode == 'uda':
            aggregate(events, cfg, identity)
            best_checkpoint(events, chosen)
        if args.split == 'target_val':
            replay = chosen
        path = best_path(run, state['best'])
    require(path.is_file() and not path.is_symlink(), f'Invalid best: {path}')
    sha = ck.file_digest(path)
    require(not record or sha == record['sha256'], 'Best digest differs from lock')
    best = ck.load_file(path, 'best', args.mode)
    src = best['source_identity']
    backbone = identify(src['model'], src['protocol'], args.backbone)
    info.update(plan(task, args.mode, args.seed, info['datasets_root'], backbone=backbone,
                     max_iters=src['runner']['max_iters'], warm_source='warmup_iters' in src['lr_scheduler']))
    check_best(best, info, task, record)
    if not record and run:
        require(sha == chosen['best_sha256'] == state['best_sha256'], 'Student digest differs from selection commit')
        names = ['source_identity', 'selection_identity'] + (['adaptation_identity'] if args.mode == 'uda' else [])
        identities = run_io.configuration(run, state, *names, reader=read)
        require(best['best'] == chosen['best'] and all(best[k] == v for k, v in identities.items())
                and (args.mode != 'uda' or best['run_purpose'] == cfg['run_purpose']),
                'Student does not belong to replay logs')
    return path, sha, best, protocol, record, replay


def student_from_best(best, device):
    src = best['source_identity']
    student = build_student(src['model'], src['protocol'], src['protocol']['num_classes'])
    ck.check_parameters(student.state_dict(), best['model_state_dict'])
    student.load_state_dict(best['model_state_dict'], strict=True)
    return student.to(device).requires_grad_(False).eval()


def audit_heads(model, image, precision):
    import torch
    from uda.runtime import autocast

    with torch.inference_mode(), autocast(precision):
        original = model(image)
        observed = model(image, feature_hook=lambda features, context: features, role='student')
        require(len(original) == len(observed) == 3, 'Three outputs required')
        errors = [(x.float()-y.float()).abs().max().item() for x, y in zip(original, observed)]
    require(all(v <= 1e-6 for v in errors), f'M1 identity failed: {errors}')
    return errors


def validate_replay(replay, tiles, m):
    error = abs(replay[ck.METRIC] - m['mIoU'])
    require(replay['val_tiles'] == tiles and replay['val_tile_valid_pixels'] == m['valid_pixels']
            and replay['metrics']['confusion_matrix'] == m['confusion_matrix'] and error <= 1e-5,
            f"Replay differs from Target Val, mIoU error={error}, tiles={tiles}, valid={m['valid_pixels']}")
    return dict(miou_error=error, tolerance=1e-5, confusion_exact=True, best_iter=replay['iter'])


def _evaluate(args, task, info, output, evidence_tuple, event):
    import torch
    from uda import runtime
    from uda.exports import TileWriter
    from utils.losses import DeepSupervisionCE

    path, sha, best, protocol, record, replay = evidence_tuple
    start = perf_counter()
    require(torch.cuda.is_available(), 'CUDA required for actual evaluation')
    device = torch.device('cuda', torch.cuda.current_device())
    src = best['source_identity']
    require(src['precision'] != 'bf16' or torch.cuda.is_bf16_supported(including_emulation=False),
            'Native CUDA BF16 required')
    torch.use_deterministic_algorithms(src['deterministic'])
    torch.backends.cudnn.deterministic = src['deterministic']
    torch.backends.cudnn.benchmark = src['cudnn_benchmark']
    model = student_from_best(best, device)
    cfg = dict(precision=src['precision'], evaluation=src['evaluation'], data=dict(src['data']))
    if args.num_workers is not None:
        cfg['data']['num_workers'] = args.num_workers
    ds_cfg, ds = selected_data(task, info, args.split)
    if args.split == 'source_val':
        require(all(ds_cfg[k] == v for k, v in src['protocol'].items()),
                'Source Val protocol changed')
    elif args.split == 'target_val':
        observed = selection_identity(task, info, ds_cfg, ds)
        require(observed == best['selection_identity'], 'Target Val data or label protocol changed since selection')
    else:
        identity = best['selection_identity']
        require(all(identity[k] == v for k, v in split_identity(ds, ds_cfg).items())
                and {p['tile_id'] for p in ds.patch_metadata.values()} == set(identity['splits']['test']),
                'Target Test must use the registered independent split, view and label policy')
    files_sha = observed['sha256'] if args.split == 'target_val' else fingerprint(ds, ds_cfg)
    loader = runtime.prepare_tile_loader(cfg, ds, torch.Generator().manual_seed(args.seed))
    criterion = DeepSupervisionCE(ds.num_classes, ds.ignore_index, src['loss']['head_weights'])
    env = environment_info(torch, device)
    if info.get('backbone') == DINO:
        env.update(backbone=DINO, attention=src['model']['attention'])
    write_json(output/'configs/environment.json', env)
    write_json(output/'configs/effective_config.json', dict(info=info, runtime=cfg,
               args={k: v for k, v in vars(args).items() if not k.startswith('_') and (k != 'backbone' or v)}))
    write_json(output/'configs/dataset.json', ds_cfg)
    writer = TileWriter(output, ds, ds_cfg, info, args.export_patches or args.audit_source, args.audit_source,
                        event, color_patches_only=args.color_patches_only)
    audit = {}
    if args.audit_source:
        fixed = next(iter(loader))['image'].to(device)
        audit['head_errors'] = audit_heads(model, fixed, cfg['precision'])
        audit['head_atol'] = 1e-6
        del fixed
    timing = dict(forward_s=0., data_wait_s=0.)
    def progress(i, wait, forward):
        timing['forward_s'] += forward
        timing['data_wait_s'] += wait
    torch.cuda.reset_peak_memory_stats(device)
    losses, pixels, counts, tiles = runtime.evaluate_tiles(model, loader, criterion, device, cfg, on_input=writer.on_input,
                                                        on_fused=writer.on_fused, on_progress=progress)
    m, data = writer.finish(counts)
    data['split'] = ds.split
    if replay:
        require(len(ds) == replay['val_samples'], 'Target Val replay patch count differs')
        audit.update(validate_replay(replay, tiles, m))
    if args.audit_source:
        audit.update(exports_verified=True, excluded=['teacher', 'target_test', 'training'])
        event('source_audit', **audit)
    torch.cuda.synchronize(device)
    timing.update(end_to_end_s=perf_counter()-start, includes_export=True, warmup='source audit only' if args.audit_source else 'none',
                  gpu=env['gpu_name'], precision=cfg['precision'], patch_wh=ds_cfg['clip_size'], **runtime.cuda_memory(device))
    result = dict(mode=args.mode, split=args.split, seed=args.seed, group=info['group'], direction=info['name_dataset'],
                  experiment_id=info['experiment_id'], max_iters=src['runner']['max_iters'],
                  train_task_id=info['task_id'], selection_sha256=best['selection_identity']['sha256'], eval_task_id=info['task_id'],
                  source=info['source'], target=info['target'], checkpoint=str(path), sha256=sha, best=best['best'],
                  protocol_id=protocol['protocol_id'] if protocol else None, data_identity=data, files_sha256=files_sha,
                  metrics=m, tiles=writer.tiles, tile_count=tiles, patch_count=len(ds), patch_ce=losses,
                  patch_valid_pixels=pixels, resources=timing, audit=audit, exported_patches=writer.patches,
                  color_patches_only=writer.color_patches_only, formal=bool(record and not args.show_dir))
    if 'modules' in info:
        result.update(ablation=info['ablation'], structure_source=info['structure_source'],
                      recipe_sha256=best['adaptation_identity']['recipe_sha256'])
    if args.mode == 'uda':
        result['uda_version'] = best['adaptation_identity']['recipe']['version']
    write_json(output / 'metrics.json', result)
    return result


def artifacts(root):
    files = {}
    for p in sorted(root.rglob('*')):
        require(not p.is_symlink(), f'Linked evaluation output: {p}')
        if p.is_file() and p.name not in ('run_state.json', '.sam2unet-run'):
            files[p.relative_to(root).as_posix()] = ck.file_digest(p)
    return files


def verify_result(root, lock, name):
    state = read(root/'run_state.json')
    require(state['status'] == 'completed' and state['task'] == name and state['protocol_id'] == lock['protocol_id']
            and {'metrics.json', 'per_class_metrics.csv', 'per_tile_metrics.csv', 'confusion_matrix.csv',
                 'confusion_matrix.png', 'logs/test.log', 'logs/events.jsonl', 'configs/environment.json',
                 'configs/effective_config.json', 'configs/dataset.json'} <= state['artifacts'].keys()
            and state['artifacts'] == artifacts(root), f'{root}: incomplete or modified result. Use a new protocol directory.')
    r = read(root/'metrics.json')
    origin = lock['matrix']['evaluations'][name]
    run = lock['runs'][origin]
    if run['mode'] == 'uda':
        require(r.get('uda_version') == lock['matrix']['protocol'] == UDA_VERSION, INCOMPATIBLE)
    task = load_config(lock['matrix']['training'][name]['config'])
    info = plan(task, r['mode'], r['seed'], warm_source=True, backbone=lock['matrix'].get('backbone', HIERA))
    if 'modules' in info:
        require(r.get('ablation') == info['ablation'] and r.get('structure_source') == info['structure_source']
                and r.get('recipe_sha256') == run['adaptation_identity']['recipe_sha256'], 'Wrong ablation result')
    require(r['formal'] and r['split'] == 'target_test' and r['protocol_id'] == lock['protocol_id']
            and r['experiment_id'] == info['experiment_id'] == run['diagnostic']['experiment_id']
            and r['max_iters'] == lock['matrix']['max_iters']
            and key(r['eval_task_id'], r['mode'], r['seed'], info.get('ablation', 'baseline')) == name and r['train_task_id'] == run['train_task_id']
            and r['selection_sha256'] == run['selection_identity']['sha256'] and r['data_identity']['split'] == 'test'
            and {t['tile_id'] for t in r['tiles']} == set(run['selection_identity']['splits']['test'])
            and r['sha256'] == run['sha256'] and r['best'] == run['best'] and r['direction'] == info['name_dataset']
            and r['group'] == task['group'] and r['data_identity']['classes'] == info['classes']
            and all(r['data_identity'][k] == info['target'][k] for k in ('domain', 'view')),
            f'{root}: unexpected result identity')
    matrix = [[0]*5 for _ in range(5)]
    index = read(root/'prediction_index.json')
    require(len(index['patches']) == r['patch_count'] == state['patches'] and
            len(index['tiles']) == len(r['tiles']) == r['tile_count'] == state['tiles'] and
            digest([index['tiles'], index['patches']]) == r['data_identity']['spatial_sha256'], 'Spatial index mismatch')
    require(set(index['tiles']) == {t['tile_id'] for t in r['tiles']} and
            len({p['stem'] for p in index['patches']}) == r['patch_count'], 'Duplicate tile or patch')
    color_only = r.get('color_patches_only', False)
    require(type(color_only) is bool and (not color_only or r['exported_patches'])
            and all(bool(index[k]) == (not color_only) for k in ('tile_index', 'tile_color', 'gt'))
            and bool(index['patch_index']) == (r['exported_patches'] and not color_only)
            and bool(index['patch_color']) == r['exported_patches'], 'Inconsistent prediction export metadata')
    if r['exported_patches']:
        formats = [('target_prediction', '.png')]
        if not color_only:
            formats.append(('target_prediction_index', '.tif'))
        for patch in index['patches']:
            for folder, ext in formats:
                require(child(root, folder+'/'+patch['stem']+ext).is_file(), f'Missing fused patch {patch}')
    for t in r['tiles']:
        tile = t['tile_id']
        if not color_only:
            for folder, ext in [('tile_prediction_index', '.tif'), ('tile_prediction', '.png'), ('tile_gt', '.png'),
                                ('comparisons', '.png'), ('previews/input', '.png'), ('previews/gt', '.png'),
                                ('previews/prediction', '.png')]:
                require(child(root, f'{folder}/{tile}{ext}').is_file(), f'Missing {folder}/{tile}')
        actual = metrics(t['metrics']['confusion_matrix'], info['classes'], task['group'], allow_empty=True)
        require(actual == t['metrics'], f'{tile}: inconsistent scores')
        for row, values in zip(matrix, actual['confusion_matrix']):
            for j, n in enumerate(values):
                row[j] += n
    require(metrics(matrix, info['classes'], task['group']) == r['metrics']
            and r['metrics']['valid_pixels'] == r['data_identity']['valid_pixels'], 'Global scores differ')
    return r


def run(args, *, restart=False):
    task, info = options(args)
    if args.plan:
        root = Path(args.manifest).parent if args.manifest else batch_dir('comparison', [args.seed], args.backbone or HIERA)
        if args.split != 'target_test':
            root = results_root(args.backbone or HIERA)/'replays'
        print(json.dumps(dict(info, target_test_enabled=args.split == 'target_test', runtime_checked=False, action='plan', split=args.split,
                              selected=eval_paths(info, args.split), formal=False,
                              requires_manifest=args.split == 'target_test',
                              output=args.show_dir or result_dir(root, info, args.split).as_posix()), allow_nan=False))
        return
    if 'modules' in info and args.split == 'target_val':
        import os
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    evidence_tuple = evidence(args, task, info)
    path, sha, best, lock, record, replay = evidence_tuple
    name = key(info['task_id'], args.mode, args.seed, info.get('ablation', 'baseline'))
    base = Path(args.manifest).resolve().parent if lock else results_root(info.get('backbone', HIERA))/'replays'
    dest = result_dir(base, info, args.split, lock['matrix'] if lock else None, uuid4().hex[:12] if not lock else None)
    preds_run = None
    if args.show_dir:
        dest = safe_output(args.show_dir, base if lock else None)
    elif lock and lock['matrix'].get('result_layout') == 'run_preds':
        preds_run = Path(record['run_dir'])
        require(dest == child(preds_run, 'preds'), f'{name}: invalid registered output: {dest}')
    else:
        dest = child(base, dest.relative_to(base))
    if restart and lock and dest.exists():
        result = verify_result(dest, lock, name)
        cfg, ds = selected_data(task, info, args.split)
        require(fingerprint(ds, cfg) == result['files_sha256']
                and (args.color_patches_only or not result.get('color_patches_only', False))
                and (not args.export_patches or result['exported_patches']), f'{name}: changed inputs or export contract')
        print('Verified completed result', dest)
        return
    protected = [Path(r['run_dir']) for r in lock['runs'].values()] if lock else []
    protected.append(Path(info['work_dir']))
    output = safe_output(dest, info['datasets_root'], task['datasets_root'],
                         *(p for p in protected if p.resolve() != preds_run), preds_run=preds_run)
    require(not output.exists(), f'{output} exists. Reuse through batch test or set a new output.')
    claim_output_dirs(output)
    (output/'configs').mkdir()
    print('Evaluation output:', output, flush=True)
    state = dict(status='running', protocol_id=lock['protocol_id'] if lock else None, task=name, tiles=0, patches=0)
    write_json(output/'run_state.json', state)
    try:
        with run_logger(output/'logs/test.log') as logger, (output/'logs/events.jsonl').open('x', encoding='utf-8') as log:
            def event(kind, **values):
                line = json.dumps(dict(timestamp=timestamp(), event=kind, task=name, **values), allow_nan=False)
                log.write(line+'\n')
                log.flush()
                if kind == 'start':
                    logger.info('%s  %s  %s', name, args.split, path)
                elif kind == 'completed':
                    logger.info('Completed  %s', run_io.score_line(values))
                elif kind == 'tile':
                    logger.info('Tile [%d]  %s  patches %d', state['tiles']+1, values.get('tile_id', ''), values['patches'])
                    state['tiles'] += 1
                    state['patches'] += values['patches']
                    write_json(output/'run_state.json', state)
            try:
                event('start', sha256=sha, split=args.split)
                result = _evaluate(args, task, info, output, evidence_tuple, event)
                event('completed', **{k: result['metrics'][k] for k in run_io.SCORES}, **result['resources'])
            except BaseException:
                logger.exception('Evaluation failed')
                raise
        state.update(status='completed', artifacts=artifacts(output))
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(output/'run_state.json', state)


def main(argv=None):
    cli = parser()
    args = cli.parse_intermixed_args(argv)
    run(args)
