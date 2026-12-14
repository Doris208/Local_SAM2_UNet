"""Independent labeled Test evaluation and fused patch export for SAM2-UNet."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
import torch

from datasets import build_dataset
from datasets.rs_dataset import index_files
from tools.prepare_vaihingen import colorize_labels
from train import (CLASS_FIELDS, DISPLAY_VAL_METRICS, cuda_memory, evaluate_tiles, log_class_metrics,
                   model_data_protocol, prepare_tile_loader, project_path, resolve_config)
from utils.checkpoint import checkpoint_work_dir, load_checkpoint
from utils.logging_utils import (atomic_file, claim_output_dirs, environment_info, format_log_value,
                                 format_log_values, log_configuration, run_logger, timestamp, write_json)
from utils.losses import DeepSupervisionCE


LOG_INTERVAL = 10
RGB_DIR = 'target_prediction'
INDEX_DIR = 'target_prediction_index'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate the labeled Test split with a project Best checkpoint',
                                     epilog='For historical binary inference, use python test_binary.py --help.')
    parser.add_argument('config', type=Path, help='experiment JSON or its saved effective config')
    parser.add_argument('checkpoint', type=Path, help='trusted project Best checkpoint')
    parser.add_argument('--eval', choices=('mIoU',), default='mIoU', help='evaluate fused original tiles (default: mIoU)')
    parser.add_argument('--show-dir', type=Path, help='new output directory (default: checkpoint experiment/preds)')
    return parser.parse_args(argv)


def resolve_output_dir(show_dir, checkpoint, cfg):
    experiment = checkpoint_work_dir(checkpoint)
    output = project_path(show_dir) if show_dir is not None else (experiment / 'preds').resolve()
    if any(output == root or output in root.parents for root in (experiment, Path(cfg['work_dir']))):
        raise ValueError('Choose a separate Test output directory within or outside the experiment')
    data_root = Path(cfg['data_root'])
    if output == data_root or data_root in output.parents or output in data_root.parents:
        raise ValueError('Choose a Test output directory outside the prepared dataset')
    return output


def check_rgb_stems(dataset, dataset_config):
    if dataset_config.get('ann_dir_rgb'):
        directory = dataset.data_root / dataset_config['ann_dir_rgb'] / 'test'
        if directory.is_dir():
            rgb = index_files(directory, dataset_config['label_suffix'])
            if {path.stem for path in rgb.values()} != {path.stem for path in dataset.images.values()}:
                raise ValueError(f'{directory}: RGB GT stems differ from the Test images and index GT')


def checkpoint_details(checkpoint, cfg, metadata):
    identity = checkpoint['identity']
    for name, recorded in (('metadata', checkpoint['metadata']), ('identity.model_data', identity.get('model_data'))):
        if not isinstance(recorded, dict):
            raise ValueError(f'Checkpoint is missing {name}')
        # Train records Train/Val counts, Test indexes its own split. A recorded source label protocol must match.
        fields = (metadata.keys() - {'split_counts'}) | (recorded.keys() & {'source_labels'})
        mismatches = sorted(key for key in fields if recorded.get(key) != metadata.get(key))
        if mismatches:
            raise ValueError(f'Checkpoint {name} differs from the Test protocol: {", ".join(mismatches)}')
    if (any(identity.get(key) != cfg[key] for key in ('precision', 'loss'))
            or identity.get('data', {}).get('val_batch_size') != cfg['data']['val_batch_size']
            or any(identity.get('evaluation', {}).get(key) != cfg['evaluation'][key]
                   for key in ('inference_mode', 'tile_fusion', 'metric'))):
        raise ValueError('Checkpoint precision, loss, batch size or Val inference setting differs from the Test protocol')

    progress = checkpoint['progress']
    epoch, best_epoch, score = (progress.get(key) for key in ('epoch', 'best_epoch', 'best_val_miou'))
    run_id = checkpoint['run_id']
    if (type(epoch) is not int or type(best_epoch) is not int or epoch < 1 or epoch != best_epoch
            or type(score) not in (int, float) or not 0 <= score <= 1
            or not isinstance(run_id, str) or not run_id or progress.get('best_run_id') != run_id):
        raise ValueError('Project Best checkpoint has inconsistent epoch, mIoU or run identity')
    return dict(kind=checkpoint['kind'], epoch=epoch, best_epoch=best_epoch, best_val_miou=score, run_id=run_id)


def export_patches(prediction, patches, colors, output):
    for stem, (x1, y1, x2, y2) in patches:
        index = prediction[y1:y2, x1:x2]
        rgb = colorize_labels(index, colors, stem)
        with atomic_file(output / INDEX_DIR / f'{stem}.tif', 'wb') as stream:
            Image.fromarray(index).save(stream, format='TIFF')
        with atomic_file(output / RGB_DIR / f'{stem}.png', 'wb') as stream:
            Image.fromarray(rgb).save(stream, format='PNG')


def write_metrics(directory, classes, metrics, tiles):
    with atomic_file(directory / 'per_class_metrics.csv', 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in CLASS_FIELDS if key != 'epoch'], lineterminator='\n')
        writer.writeheader()
        for name, values in zip(classes, metrics['per_class']):
            writer.writerow(dict(split='test_tile', class_name=name, **values))
    with atomic_file(directory / 'per_tile_metrics.csv', 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=('tile_id', 'height', 'width', 'patches', 'valid_pixels',
                                                    *DISPLAY_VAL_METRICS), lineterminator='\n')
        writer.writeheader()
        writer.writerows(tiles)
    with atomic_file(directory / 'confusion_matrix.csv', 'w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('gt/pred', *classes))
        writer.writerows((name, *row) for name, row in zip(classes, metrics['confusion_matrix']))


def run_test(args, cfg, dataset_config, model_config, checkpoint_path, output, logger, summary):
    from SAM2UNet import SAM2UNet
    from utils.confusion_plot import save_confusion_matrix

    device = torch.device('cuda', torch.cuda.current_device())
    if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('CUDA device lacks native BF16 support required by the experiment config')
    torch.use_deterministic_algorithms(cfg['deterministic'])
    torch.backends.cudnn.deterministic = cfg['deterministic']
    torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
    dataset = build_dataset(dataset_config, split='test', with_labels=True)
    loader = prepare_tile_loader(cfg, dataset, torch.Generator().manual_seed(cfg['seed'] + 1))
    check_rgb_stems(dataset, dataset_config)
    metadata = model_data_protocol(dataset_config, model_config, dataset)
    colors = dict(enumerate(dataset.palette))
    if any(len(rgb) != 3 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in rgb)
           for rgb in colors.values()):
        raise ValueError('Dataset palette must contain uint8 RGB triples')
    expected = metadata['split_counts']['test']
    summary.update(expected_patches=expected['patches'], expected_tiles=expected['tiles'], classes=list(dataset.classes))

    checkpoint = load_checkpoint(checkpoint_path, 'best')
    details = dict(path=str(checkpoint_path), **checkpoint_details(checkpoint, cfg, metadata))
    summary['checkpoint'] = details
    protocol = dict(split='test', evaluation=args.eval, inference_mode=cfg['evaluation']['inference_mode'],
                    input_size=list(dataset.patch_shape), batch_size=loader.batch_size, precision=cfg['precision'],
                    num_workers=loader.num_workers, pin_memory=loader.pin_memory, shuffle=False, drop_last=False,
                    seed=cfg['seed'], deterministic=cfg['deterministic'], cudnn_benchmark=cfg['cudnn_benchmark'],
                    loss=cfg['loss'], log_interval=LOG_INTERVAL,
                    tile_fusion='mean overlapping FP32 main logits, then argmax',
                    patch_loss='valid-pixel-weighted three-head CE over prepared patches, including overlap',
                    cuda_forward_timing='CUDA events around infer_logits, including conversion to FP32',
                    test_timing='wall time including batch loading, forward, loss, tile fusion and patch export')
    run_config = dict(config=str(project_path(args.config)), dataset_config=cfg['dataset_config'],
                      model_config=cfg['model_config'], data_root=cfg['data_root'], show_dir=str(output),
                      checkpoint=details, data_protocol=metadata, test_protocol=protocol)
    environment = environment_info(torch, device)
    environment['gpu_total_memory_mib'] = torch.cuda.get_device_properties(device).total_memory / 1024**2
    log_dir = output / 'logs'
    write_json(log_dir / 'run_config.json', run_config)
    write_json(log_dir / 'environment.json', environment)
    logger.info('Checkpoint: %s, epoch: %d, best_epoch: %d, Val best mIoU: %s, run_id: %s',
                checkpoint_path, details['epoch'], details['best_epoch'], format_log_value(details['best_val_miou']),
                details['run_id'])
    log_configuration(logger, 'Independent Test', {key: value for key, value in run_config.items() if key != 'checkpoint'},
                      environment)
    write_json(log_dir / 'summary.json', summary)

    model = SAM2UNet(checkpoint_path=None, num_classes=dataset.num_classes)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    model.to(device)
    criterion = DeepSupervisionCE(dataset.num_classes, dataset.ignore_index, cfg['loss']['head_weights'])
    for name in (RGB_DIR, INDEX_DIR):
        (output / name).mkdir()
    tiles = []

    def save_tile(tile_id, shape, patches, prediction, metrics):
        export_patches(prediction, patches, colors, output)
        tiles.append(dict(tile_id=tile_id, height=shape[0], width=shape[1], patches=len(patches),
                          valid_pixels=metrics['valid_pixels'], **{key: metrics[key] for key in DISPLAY_VAL_METRICS}))
        summary['processed_tiles'] += 1
        summary['exported_patches'] += len(patches)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = window_start = perf_counter()
    window_count = 0
    window_wait = 0.0

    def report_patch(completed, data_time, forward_time):
        nonlocal window_count, window_wait, window_start
        summary['processed_patches'] = completed
        summary['cuda_forward_time_s'] += forward_time
        window_count += 1
        window_wait += data_time
        if completed % LOG_INTERVAL == 0 or completed == expected['patches']:
            logger.info('Test [%d/%d] time: %.3f, data_time: %.3f', completed, expected['patches'],
                        (perf_counter() - window_start) / window_count, window_wait / window_count)
            window_count, window_wait, window_start = 0, 0.0, perf_counter()

    try:
        losses, patch_pixels, metrics, tile_count = evaluate_tiles(model, loader, criterion, device, cfg,
                                                                   on_tile=save_tile, on_progress=report_patch)
        torch.cuda.synchronize(device)
    finally:
        summary.update(test_time_s=perf_counter() - start, **cuda_memory(device))
    if ((summary['processed_patches'], summary['exported_patches'], tile_count)
            != (expected['patches'], expected['patches'], expected['tiles'])):
        raise RuntimeError('Test ended without processing and exporting every expected patch and tile')

    write_metrics(log_dir, dataset.classes, metrics, tiles)
    save_confusion_matrix(log_dir / 'confusion_matrix.png', dataset.classes, metrics['confusion_matrix'])
    summary.update(test_patch_loss=losses, test_patch_valid_pixels=patch_pixels, test_tile_metrics=metrics)
    logger.info('Test loss: %s, %s, time: %.3f, memory: %.0f', format_log_value(losses['loss']),
                format_log_values(metrics, DISPLAY_VAL_METRICS), summary['test_time_s'], summary['peak_allocated_mib'])
    log_class_metrics(logger, dataset.classes, metrics)


def main(args):
    cfg, dataset_config, model_config = resolve_config(args)
    if cfg['evaluation']['inference_mode'] != 'whole' or dataset_config['loader']['test']['spatial_mode'] != 'native':
        raise ValueError('Independent Test requires Whole inference on native patches')
    if not torch.cuda.is_available():
        raise RuntimeError('Independent Test requires CUDA')
    checkpoint = project_path(args.checkpoint)
    output = resolve_output_dir(args.show_dir, checkpoint, cfg)
    claim_output_dirs(output)
    logs = output / 'logs'
    logs.mkdir()
    state_path = logs / 'summary.json'
    start = perf_counter()
    summary = dict(status='running', split='test', started_at=timestamp(), show_dir=str(output),
                   checkpoint={'path': str(checkpoint)}, processed_patches=0, processed_tiles=0, exported_patches=0,
                   cuda_forward_time_s=0.0)
    log_path = output / datetime.now().strftime('%Y%m%d_%H%M%S.log')
    with run_logger(log_path) as logger:
        write_json(state_path, summary)
        try:
            run_test(args, cfg, dataset_config, model_config, checkpoint, output, logger, summary)
            summary['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as error:
            summary.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                           error_type=type(error).__name__, error=str(error))
            logger.exception('Independent Test stopped before completion')
            raise
        finally:
            summary.update(finished_at=timestamp(), total_time_s=perf_counter() - start)
            write_json(state_path, summary)
            logger.info('Test status: %s, patches: %d, tiles: %d, time: %.3f', summary['status'],
                        summary['exported_patches'], summary['processed_tiles'], summary['total_time_s'])


def cli(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(arg == '--checkpoint' or arg.startswith('--checkpoint=') for arg in argv):
        from test_binary import main as binary_main, parse_args as binary_args

        return binary_main(binary_args(argv))
    return main(parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(cli())
