"""Inspect, stage or independently verify Potsdam and NGMSeg. Defaults to read-only."""

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tools import prepare_ngmseg, prepare_potsdam
from tools.rs_preparation import check, linked


ADAPTERS = {'potsdam': ('potsdam', prepare_potsdam), 'ngmseg': ('mydataset', prepare_ngmseg)}


def deployment_root(value):
    root = PurePosixPath(value)
    if root.anchor != '/' or '..' in root.parts or '\\' in value or ':' in value:
        raise argparse.ArgumentTypeError('Expected an absolute POSIX training mount')
    return root


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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


def main():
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
