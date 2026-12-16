"""Inspect, stage or independently verify Potsdam and NGMSeg. Defaults to read-only."""

import argparse
import json
import random
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tools import prepare_ngmseg, prepare_potsdam
from datasets import build_dataset
from datasets.rs_views import train_images
from tools.rs_preparation import audit_product, check, linked, save_preview, verify_batch, verify_sample


ADAPTERS = {'potsdam': ('potsdam', prepare_potsdam), 'ngmseg': ('mydataset', prepare_ngmseg)}


def deployment_root(value):
    root = PurePosixPath(value)
    if root.anchor != '/' or '..' in root.parts or '\\' in value or ':' in value:
        raise argparse.ArgumentTypeError('Expected an absolute POSIX training mount')
    return root


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="For optional CPU loader checks use --verify-loader --help")
    parser.add_argument('--datasets-root', required=True, type=Path, help='explicit data mount')
    parser.add_argument('--training-datasets-root', type=deployment_root,
                        help='absolute POSIX mount for exported views only (default: local mount)')
    parser.add_argument('--dataset', choices=(*ADAPTERS, 'all'), default='all')
    group = parser.add_mutually_exclusive_group()
    for flag, mode in [('--inspect-only', 'inspect'), ('--prepare', 'prepare'), ('--verify-only', 'verify')]:
        group.add_argument(flag, dest='mode', action='store_const', const=mode)
    parser.set_defaults(mode='inspect')
    parser.add_argument('--potsdam-label-zip', type=Path, help='absolute or relative to ROOT/potsdam')
    parser.add_argument('--potsdam-exclude-tiles', nargs='+', default=[], metavar='ROW_COL',
                        help='omit whole tiles from all modalities after the seeded assignment')
    parser.add_argument('--ngmseg-label-encoding', default='auto',
                        choices=('auto', 'raw', 'reduced', '26=raw,30=reduced', '26=reduced,30=raw'),
                        help='area-wide evidence by default; raw = 1..5, reduced = 0..4')
    return parser.parse_args(argv)


def require_absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to replace {path}; use --verify-only for an existing product')


def run_one(parent, adapter, args):
    check(parent.is_dir() and not linked(parent), f'Missing or linked source directory: {parent}')
    final = parent / 'processed'
    check(not final.is_symlink() and not (final.exists() and linked(final)), f'Linked output refused: {final}')
    print(args.mode, 'source:', parent, 'product:', final,
          'exists:', final.exists(), 'training mount:', args.training_datasets_root,
          'free GiB:', round(shutil.disk_usage(parent).free / 2**30, 2), flush=True)
    if args.mode == 'prepare':
        require_absent(final)
        with TemporaryDirectory(dir=parent, prefix='.rs-stage-') as temp:
            stage = Path(temp) / 'processed'
            stage.mkdir()
            adapter.run(parent, stage, args.mode, args, {})
            require_absent(final)
            os.rename(stage, final)
    else:
        if args.mode == 'verify':
            check(final.is_dir(), f'Missing product: {final}')
            if adapter is prepare_ngmseg:
                check({p.name for p in final.iterdir()} == {'26', '30'}, f'Unexpected product layout: {final}')
        adapter.run(parent, final, args.mode, args, {})


def verify_loader(argv):
    parser = argparse.ArgumentParser(description="Read-only CPU loader verification")
    parser.add_argument('--dataset-config', type=Path, default=Path(__file__).resolve().parents[1] / 'configs/datasets/vaihingen.json')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--audit-datasets-root', type=Path, help='audit a local product with zero workers')
    parser.add_argument('--check-train-images', action='store_true', help='derive a train inventory from images alone')
    parser.add_argument('--split', choices=('all', 'train', 'val', 'test'), default='all')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--report', type=Path, help='write a new JSON report')
    parser.add_argument('--preview', type=Path, help='write one representative PNG preview outside the data root')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('batch size must be positive and num-workers must be nonnegative')

    if args.audit_datasets_root:
        check(args.data_root and not args.num_workers, 'Audit requires explicit data root and zero workers')
        audit = audit_product(args.data_root.resolve(), args.audit_datasets_root.resolve())
    config = json.loads(args.dataset_config.read_text(encoding='utf-8'))
    root = Path(config['data_root'] if args.data_root is None else args.data_root).resolve()
    for path in (args.report, args.preview):
        if path is not None:
            if path.exists():
                parser.error(f'output already exists: {path}')
            if root in path.resolve().parents:
                parser.error(f'output must be outside the prepared dataset: {path}')

    random.seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    selected = ('train', 'val', 'test') if args.split == 'all' else (args.split,)
    results = {}
    preview_written = False
    for split in selected:
        dataset = build_dataset(config, split=split, data_root=root)
        if split == 'train' and args.check_train_images:
            records = list(train_images(config, root))
            images = {r['sample_id'].casefold() for r in records}
            check(images == set(dataset.stems), 'Image-only train inventory differs from supervised samples')
            if args.audit_datasets_root:
                manifest = root / config['metadata_dir'] / f"train_images_{config['view']}.jsonl"
                check(records == [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()],
                        'Published image-only index differs from Train images')
        samples = []
        for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
            sample = dataset[index]
            stats, arrays = verify_sample(sample, config, root)
            samples.append(stats)
            if split != 'train':
                repeated = dataset[index]
                check(torch.equal(sample['image'], repeated['image']) and torch.equal(sample['label'], repeated['label']),
                        f'{split}: repeated sample changed')
            if args.preview and not preview_written:
                save_preview(args.preview, arrays, config)
                preview_written = True
        result = {'samples': len(dataset), 'tile_ids': sorted({r['tile_id'] for r in dataset.patch_metadata.values()}),
                  'representative_samples': samples,
                  'batch': verify_batch(dataset, args.batch_size, args.num_workers, args.seed)}
        if split != 'train':
            images_only = build_dataset(config, split=split, data_root=root, with_labels=False)
            result['image_only_batch'] = verify_batch(images_only, args.batch_size, args.num_workers, args.seed)
        results[split] = result

    report = {'device': 'cpu', 'torch_version': str(torch.__version__), 'data_root': str(root),
              'dataset_name': config['dataset_name'], 'num_classes': config['num_classes'],
              'ignore_index': config['ignore_index'], 'channel_order': config['channel_order'],
              'formats': {'image_suffix': config['image_suffix'], 'label_suffix': config['label_suffix']},
              'batch_size': args.batch_size, 'num_workers': args.num_workers, 'seed': args.seed,
              'total_samples': sum(result['samples'] for result in results.values()), 'splits': results}
    if args.audit_datasets_root:
        check(all(audit.get(k) for k in ('metadata', config['img_dir'], 'ann_dir', 'ann_dir_rgb')),
                'Incomplete product access audit')
        report.update(product_access=audit, train_images=len(records) if args.check_train_images and 'train' in selected else None)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(serialized + '\n')
    print(serialized)


def main():
    if sys.argv[1:2] == ['--verify-loader']:
        return verify_loader(sys.argv[2:])
    args = arguments()
    root = args.datasets_root.resolve(strict=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    failed = []
    for name, (folder, adapter) in ADAPTERS.items():
        if args.dataset not in ('all', name):
            continue
        try:
            run_one(root / folder, adapter, args)
        except Exception as error:
            failed.append(name)
            print(f'FAILED {name} {root / folder}: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        else:
            print(f'OK {name} {args.mode}', flush=True)
    if failed:
        raise SystemExit(f'Datasets failed: {failed}')


if __name__ == '__main__':
    main()
