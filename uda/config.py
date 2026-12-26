"""Literal, one-level direction configs. Keep plan/list independent of torch and data mounts."""

import ast
from pathlib import Path, PurePosixPath, PureWindowsPath
import re


PROJECT = Path(__file__).resolve().parents[1]
DIRECTIONS = PROJECT / 'configs/sam2_unet'
BASES = PROJECT / 'configs/_base_/datasets'
EXPERIMENTS = '/root/shared-nvme/experiments/sam2_unet'
SELECTION = 'target_val/global_tile_mIoU/strict_max'
EVAL_SPLITS = {'source_val': ('source', 'val'), 'target_val': ('target', 'val'), 'target_test': ('target', 'test')}
MODES = ('source_only', 'uda')
HIERA = 'hiera_large'
DINO = 'dinov2_vitl14'
DINO_NAME = DINO + '_unet'
BACKBONES = (HIERA, DINO)
COMPARISON_TASKS = ('A1', 'A3', 'A4', 'C1', 'C2', 'C3')
VARIANTS = ('M1', 'M2', 'M1_M2')
FORMAL_ITERS = 15000


def switches(variant):
    require(variant in VARIANTS, f'Unknown SAM2 ablation: {variant}')
    return {name: name in variant.split('_') for name in ('M1', 'M2')}


CLASSES = {
    'isprs': ['impervious_surface', 'building', 'low_vegetation', 'tree', 'car'],
    'ngmseg': ['goji', 'vegetation', 'building', 'water', 'road'],
}
CHANNELS = {'irrg': ['NIR', 'Red', 'Green'], 'rgb': ['Red', 'Green', 'Blue']}
ALIASES = {'vaihingen': 'vaihingen', 'potsdam': 'potsdam', 'ZN_26': 'goji26', 'HN_30': 'goji30'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, fields, context):
    require(isinstance(value, dict) and set(value) == set(fields.split()), f'{context}: expected {fields}')


def _read(path, fields):
    entries = {}
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for stmt in tree.body:
        where = f'{path}:{stmt.lineno}'
        require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name),
                f'{where}: expected a literal assignment')
        key = stmt.targets[0].id
        require(key not in entries, f'{where}: duplicate {key}')
        for node in ast.walk(stmt.value):
            if isinstance(node, ast.Dict):
                keys = [ast.literal_eval(k) for k in node.keys]
                require(all(isinstance(k, str) for k in keys) and len(set(keys)) == len(keys),
                        f'{where}: invalid or duplicate dictionary key')
        entries[key] = ast.literal_eval(stmt.value)
    _fields(entries, fields, path)
    return entries


def _validate_base(base, filename):
    city = filename == 'uda_isprs.py'
    group = 'isprs' if city else 'ngmseg'
    require(base['group'] == group and base['exp'] == filename[4:-3] + '_uda', 'Wrong base group')
    mount = base['datasets_root']
    require(isinstance(mount, str) and PurePosixPath(mount).anchor == '/' and '\\' not in mount
            and '..' not in PurePosixPath(mount).parts, 'Expected absolute Linux datasets_root')
    domains = base['domains']
    _fields(domains, 'vaihingen potsdam' if city else 'ZN_26 HN_30', 'domains')
    for domain, spec in domains.items():
        _fields(spec, 'dataset root views', domain)
        expected = domain + '/processed' if city else 'mydataset/processed/' + domain[-2:]
        require(spec['dataset'] == (domain if city else group) and spec['root'] == expected
                and spec['views'] == (['irrg'] if domain == 'vaihingen' else ['irrg', 'rgb']),
                f'Invalid dataset, path or views for {domain}')
    geometry = base['target_geometry']
    if city:
        _fields(geometry, 'spatial_mode crop_size', 'target_geometry')
        size = geometry['crop_size']
        require(geometry['spatial_mode'] == 'random_crop' and isinstance(size, list) and len(size) == 2
                and all(type(i) is int and i > 0 for i in size), 'Invalid ISPRS crop')
    else:
        require(geometry == {'spatial_mode': 'native'}, 'NGMSeg requires native windows')
    require(base['normalization'] == dict(pixel_scale=255., mean=[0.485, 0.456, 0.406],
                                           std=[0.229, 0.224, 0.225]), 'Unexpected normalization')


def load_config(config):
    path = PROJECT / config
    require(path.parent.resolve() == DIRECTIONS.resolve() and path.suffix == '.py'
            and path.resolve().parent == DIRECTIONS.resolve() and not path.is_symlink(),
            f'Expected a direction in {DIRECTIONS}: {path}')
    variant = next((v for v in VARIANTS if path.stem.endswith('_sam2_unet_'+v)), None)
    entry = _read(path, '_base_ task_id name name_dataset data' + (' modules' if variant else ''))
    refs = entry.pop('_base_')
    require(isinstance(refs, list) and len(refs) == 1 and refs[0] in
            ('../_base_/datasets/uda_isprs.py', '../_base_/datasets/uda_goji.py'), f'{path}: invalid _base_')
    base_path = (path.parent / refs[0]).resolve()
    require(base_path.parent == BASES.resolve() and base_path.name == PurePosixPath(refs[0]).name,
            f'{path}: base escapes datasets')
    base = _read(base_path, 'exp group datasets_root domains target_geometry normalization')
    _validate_base(base, base_path.name)
    prefix = 'A' if base['group'] == 'isprs' else 'C'
    require(isinstance(entry['task_id'], str) and re.fullmatch(prefix + '[1-4]', entry['task_id']),
            f'{path}: unknown task or group')
    _fields(entry['data'], 'train', path)
    train = entry['data']['train']
    _fields(train, 'source target', path)
    names = []
    for role in ('source', 'target'):
        item = train[role]
        _fields(item, 'domain view', role)
        domain, view = item['domain'], item['view']
        require(domain in base['domains'] and view in base['domains'][domain]['views'],
                f'{path}: invalid {role} domain/view {domain}/{view}')
        names.append(ALIASES[domain] + view.upper())
    require(train['source']['domain'] != train['target']['domain'], f'{path}: same domain')
    direction = '2'.join(names)
    require(entry['name_dataset'] == direction and entry['name'] == path.stem == direction + '_sam2_unet' + ('_'+variant if variant else ''),
            f'{path}: direction conflicts with filename or name fields')
    if variant:
        flags = entry['modules']
        require(entry['task_id'] in COMPARISON_TASKS and flags == switches(variant)
                and all(type(v) is bool for v in flags.values()), f'{path}: invalid modules or task')
        original = DIRECTIONS / (direction + '_sam2_unet.py')
        other = load_config(original)
        require(all(entry[k] == other[k] for k in ('task_id', 'name_dataset', 'data'))
                and refs == _read(original, '_base_ task_id name name_dataset data')['_base_'],
                f'{path}: variant differs from its original direction')
        entry['ablation'] = variant
    return dict(base, **entry, config='configs/sam2_unet/' + path.name)


def list_variants():
    tasks = [load_config(p) for p in DIRECTIONS.glob('*_sam2_unet_*.py')]
    expected = [(tid, v) for tid in COMPARISON_TASKS for v in VARIANTS]
    require(sorted((t['task_id'], t['ablation']) for t in tasks) == sorted(expected), 'Invalid ablation grid')
    return sorted(tasks, key=lambda t: expected.index((t['task_id'], t['ablation'])))


def list_configs():
    tasks = [load_config(p) for p in DIRECTIONS.glob('*_sam2_unet.py')]
    for key in ('task_id', 'name_dataset'):
        require(len({t[key] for t in tasks}) == len(tasks), f'Duplicate {key}')
    require(len(tasks) == 8, 'Expected eight baseline directions')
    return sorted(tasks, key=lambda t: t['task_id'])


def budget_tag(steps):
    return f'{steps // 1000}k' if steps % 1000 == 0 else f'{steps}steps'


def method_tag(mode, warm_source=False):
    if mode == 'uda':
        return 'uda_targetbn_warm'
    return 'source_only_warm' if warm_source else mode


def check_run_path(path, info):
    """Lexical guard also used by plans, before any run directory is touched."""
    marked = [p for p in path.parts if re.search(r'_sam2_unet_M[12](?:_|$)', p)]
    if info.get('ablation') in VARIANTS:
        base = PurePosixPath(info['work_dir']).name
        require(marked == [path.name] and re.fullmatch(re.escape(base)+r'(?:_[A-Za-z0-9.-]+)*', path.name),
                f'Expected isolated {base} run: {path}')
    else:
        require(not marked, f'Baseline cannot use variant path: {path}')
    if info.get('backbone') == DINO:
        base = PurePosixPath(info['work_dir']).name
        require((path.name == base or path.name.startswith(base + '_'))
                and not any('_sam2_unet_' in p or p.endswith('_sam2_unet') for p in path.parts),
                f'Expected an isolated {base} directory: {path}')
    else:
        require(not any(DINO_NAME in p for p in path.parts), f'Hiera cannot use a DINOv2 run: {path}')


def plan(task, mode='source_only', seed=2026, datasets_root=None, *, max_iters=FORMAL_ITERS, warm_source=False,
         backbone=HIERA):
    require(backbone in BACKBONES, f'Unknown backbone: {backbone}')
    require(mode in MODES and type(seed) is int and seed >= 0, 'Invalid mode or seed')
    root = task['datasets_root'] if datasets_root is None else str(datasets_root)
    require(bool(root), 'Empty datasets root')
    mount = PureWindowsPath(root) if PureWindowsPath(root).drive else PurePosixPath(root)
    result = {k: task[k] for k in ('task_id', 'config', 'name_dataset', 'name', 'group')}
    suffix = '_' + budget_tag(max_iters) + ('' if seed == 2026 else f'_seed_{seed}')
    parent = PurePosixPath(EXPERIMENTS) / 'work_dirs' / task['name_dataset']
    tag = method_tag(mode, warm_source)
    prefix = task['task_id']
    if 'modules' in task or 'ablation' in task:
        v = task['ablation']
        require(mode == 'uda' and backbone == HIERA and task['modules'] == switches(v)
                and task['task_id'] in COMPARISON_TASKS and task['name'] == task['name_dataset']+'_sam2_unet_'+v,
                'Ablations require a registered Hiera UDA direction and matching switches')
        result.update(ablation=v, modules=task['modules'], structure_source=(
            'm1_shared' if v == 'M1_M2' else 'raw_hiera' if v == 'M2' else 'adapter_only'))
        prefix += '_sam2_unet_'+v
    if backbone == DINO:
        result.update(backbone=DINO, name=task['name_dataset'] + '_' + DINO_NAME)
        prefix += '_' + DINO_NAME
    work = parent / (result['name'] + '_' + tag + suffix)
    result.update(mode=mode, seed=seed, experiment_id=prefix + '_' + tag + suffix,
                  datasets_root=mount.as_posix(), work_dir=work.as_posix(),
                  classes=CLASSES[task['group']])
    for role, selected in task['data']['train'].items():
        spec = task['domains'][selected['domain']]
        result[role] = dict(selected, dataset=spec['dataset'], root=(mount / spec['root']).as_posix(),
                            channel_order=CHANNELS[selected['view']], active=role == 'source' or mode == 'uda')
    result.update(selection=SELECTION, target_val=eval_paths(result, 'target_val'), target_test_enabled=False)
    return result


def eval_paths(info, split):
    role, part = EVAL_SPLITS[split]
    spec = info[role]
    root, view = spec['root'], spec['view']
    folder = 'img_dir' if view == 'irrg' else 'rgb_dir'
    config = 'configs/datasets/vaihingen.json' if spec['domain'] == 'vaihingen' else f'{root}/metadata/{view}.json'
    return dict(role=role, split=part, eval_split=split, domain=spec['domain'], view=view, root=root,
                channel_order=spec['channel_order'], config=config, images=f'{root}/{folder}/{part}',
                labels=f'{root}/ann_dir/{part}')
