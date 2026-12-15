"""List directions, show a static plan or fetch a few batches without a model."""

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda.config import MODES, list_configs, load_config, plan


def inspect_batches(task, args):
    import torch
    from uda.data import build_train_stream

    cuda = args.device == 'cuda'
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Use --device cpu explicitly for CPU inspection.')
    if not cuda:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    stream = build_train_stream(task, args.mode, args.seed, args.source_batch_size, args.target_batch_size,
                                args.num_workers, pin_memory=cuda, datasets_root=args.datasets_root)
    for step in range(args.batches):
        batch = next(stream)
        output = {'batch': step + 1, 'target': None}
        for role, sample in batch.items():
            if sample is None:
                continue
            meta = sample['meta']
            item = {'sample_id': meta['stem' if role == 'source' else 'sample_id'], 'tile_id': meta['tile_id']}
            for key, value in sample.items():
                if torch.is_tensor(value):
                    tensor = value.to(args.device, non_blocking=cuda)
                    item[key] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), device=str(tensor.device))
                    if key == 'valid_mask':
                        item['valid_fraction'] = tensor.float().mean().item()
            output[role] = item
        print(json.dumps(output, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--list', action='store_true')
    action.add_argument('--plan', action='store_true')
    action.add_argument('--batches', type=int)
    parser.add_argument('--mode', choices=MODES, default='source_only')
    parser.add_argument('--datasets-root')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--source-batch-size', type=int, default=1)
    parser.add_argument('--target-batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    if args.list:
        if args.config:
            parser.error('Use --list without a direction')
        for task in list_configs():
            print(task['task_id'], task['config'])
        return
    if not args.config or (args.batches is not None and args.batches < 1):
        parser.error('Specify a direction config and --plan or a positive --batches count')
    task = load_config(args.config)
    info = plan(task, args.mode, args.seed, args.datasets_root)
    print(json.dumps(dict(info, action='plan' if args.plan else 'batches'), ensure_ascii=False), flush=True)
    if args.batches:
        inspect_batches(task, args)


if __name__ == '__main__':
    main()
