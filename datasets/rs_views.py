"""Resolve one physical three-band view. No annotation access for train_images."""

from copy import deepcopy
import json
from pathlib import Path
import re

from PIL import Image


VIEWS = {'irrg': ('img_dir', ['NIR', 'Red', 'Green']), 'rgb': ('rgb_dir', ['Red', 'Green', 'Blue'])}
CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'datasets'
WINDOW = re.compile(r'(?:area)?(?P<tile>\d+(?:_\d+)?)_(\d+)_(\d+)_(\d+)_(\d+)')


def check_band_source(config, split):
    """Refuse legacy Potsdam NIR/G/B products, including a not-yet-rebuilt split."""
    if config['dataset_name'] != 'potsdam' or config.get('view') != 'irrg':
        return
    source = config.get('band_source', {})
    if (source.get('archive') != '4_Ortho_RGBIR.zip' or source.get('bands') != [4, 1, 2]
            or source.get('order') != VIEWS['irrg'][1] or split not in source.get('splits', ())):
        raise ValueError(f'Potsdam {split}: expected verified IRRG from RGBIR [4,1,2]. '
                         'Sync the rebuilt img_dir split and matching metadata/irrg.json.')


def base_config(name):
    return json.loads((CONFIGS / f'{name}.json').read_text(encoding='utf-8'))


def view_config(base, root, view, *, area=None, encoding=None, size=None):
    cfg = deepcopy(base)
    cfg['data_root'] = str(root)
    cfg['view'] = view
    cfg['img_dir'], cfg['channel_order'] = deepcopy(VIEWS[view])
    if cfg['dataset_name'] == 'ngmseg':
        cfg['domain'] = cfg['domains'][area]
        if encoding not in ('raw', 'reduced') or not size:
            raise ValueError('NGMSeg needs confirmed encoding and native [W,H]')
        cfg['label_encoding'] = encoding
        cfg['clip_size'] = list(size)
        if encoding == 'reduced':
            cfg['source_labels'] = {k: cfg[k] for k in ('classes', 'palette', 'ignore_index', 'ignore_color')}
            cfg['loader']['label_remap'] = {}
    return cfg


def train_images(config, root=None):
    """Derive an image-only inventory directly from filenames and image headers."""
    root = Path(root or config['data_root'])
    directory = root / config['img_dir'] / 'train'
    domain = config.get('domain', config['dataset_name'])
    view = config.get('view', 'irrg')
    if (config['img_dir'], config['channel_order']) != VIEWS[view]:
        raise ValueError(f'{domain}: inconsistent image view {view}')
    seen = set()
    for path in sorted(directory.iterdir()):
        match = WINDOW.fullmatch(path.stem)
        if (path.is_symlink() or not path.is_file() or path.suffix.lower() != config['image_suffix']
                or not match or path.stem.casefold() in seen):
            raise ValueError(f'Invalid or duplicate train image: {path}')
        seen.add(path.stem.casefold())
        tile = match['tile']
        coords = list(map(int, match.groups()[1:]))
        x, y, end_x, end_y = coords
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.size != (end_x - x, end_y - y):
                raise ValueError(f'Image does not match window: {path}')
        yield dict(dataset=config['dataset_name'], domain=domain, view=view, sample_id=path.stem,
                   image=path.relative_to(root).as_posix(), tile_id=tile, source_window=coords,
                   width=end_x - x, height=end_y - y)
    if not seen:
        raise ValueError(f'No train images in {directory}')
