import argparse
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from utils.logging_utils import (atomic_file, claim_output_dirs, environment_info, log_configuration,
                                 peak_memory_mib, run_logger, timestamp, write_json)


INPUT_SIZE = 352
THRESHOLD = 0.5
IMAGE_FIELDS = ('filename', 'original_width', 'original_height', 'output_width', 'output_height',
                'inference_time_ms', 'forward_time_ms', 'foreground_ratio', 'probability_mean',
                'probability_min', 'probability_max', 'status', 'error')
INFERENCE_TIMING = 'wall time: input transfer, forward, resize, Sigmoid and CPU transfer; excludes loading and PNG I/O'
FORWARD_TIMING = 'CUDA event elapsed time around model(image), excluding H2D, resize and D2H'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run historical binary SAM2-UNet inference')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--test_image_path', required=True)
    parser.add_argument('--test_gt_path', help='optional PNG masks for stem and size checks')
    parser.add_argument('--save_path', required=True, help='output directory for original grayscale predictions')
    parser.add_argument('--binary_save_path', help='optional output directory for binary predictions')
    parser.add_argument('--work_dir', help='inference log directory (defaults to SAVE_PATH/inference)')
    parser.add_argument('--log_interval', type=int, default=20)
    args = parser.parse_args(argv)
    if args.log_interval < 1:
        parser.error('log_interval must be positive')
    return args


def save_predictions(probability, path, gray_dir, binary_dir):
    import imageio.v2 as imageio

    if not np.isfinite(probability).all():
        raise FloatingPointError('Non-finite prediction probabilities')
    binary = probability >= THRESHOLD
    minimum, maximum = probability.min(), probability.max()
    res = (probability - minimum) / (maximum - minimum + 1e-8)
    res = (res * 255).astype(np.uint8)
    name = path.with_suffix('.png').name
    with atomic_file(gray_dir / name, 'wb') as stream:
        imageio.imsave(stream, res, format='PNG')
        if binary_dir is not None:
            with atomic_file(binary_dir / name, 'wb') as binary_stream:
                imageio.imsave(binary_stream, binary.astype(np.uint8) * 255, format='PNG')
    return dict(foreground_ratio=float(binary.mean()), probability_mean=float(probability.mean()),
                probability_min=float(minimum), probability_max=float(maximum))


@torch.inference_mode()
def predict(args, gray_dir, binary_dir, work_dir, logger, summary, timings, writer, stream):
    from SAM2UNet import SAM2UNet
    from dataset import EvaluationDataset

    dataset = EvaluationDataset(args.test_image_path, args.test_gt_path, INPUT_SIZE)
    device = torch.device('cuda')
    checkpoint = Path(args.checkpoint).resolve()
    summary.update(total_samples=len(dataset), checkpoint=str(checkpoint), model='SAM2-UNet / Hiera Large',
                   image_path=str(Path(args.test_image_path).resolve()),
                   gt_path=str(Path(args.test_gt_path).resolve()) if args.test_gt_path else None,
                   input_size=[INPUT_SIZE, INPUT_SIZE], gray_output=str(gray_dir),
                   binary_output=str(binary_dir) if binary_dir else None, work_dir=str(work_dir),
                   binary_threshold=THRESHOLD, log_interval=args.log_interval,
                   output_size_strategy='bilinear logits to original image HxW, align_corners=False; '
                                        'optional GT must match the image size',
                   inference_timing=INFERENCE_TIMING, forward_timing=FORWARD_TIMING)
    summary['environment'] = environment_info(torch, device)
    log_configuration(logger, 'Inference experiment', summary)
    torch.cuda.reset_peak_memory_stats(device)
    model = SAM2UNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'), strict=True)
    model.eval()
    forward_start, forward_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    for i, stem in enumerate(dataset.stems):
        record = dict(filename=dataset.images[stem].name)
        try:
            image, original, path, gt_path = dataset[i]
            width, height = original.size
            record.update(original_width=width, original_height=height)
            if gt_path is not None:
                with Image.open(gt_path) as gt:
                    if gt.size != original.size:
                        raise ValueError(f'Image and GT sizes differ: {original.size}, {gt.size}')

            start = perf_counter()
            image = image.unsqueeze(0).to(device)
            forward_start.record()
            logits, _, _ = model(image)
            forward_end.record()
            res = F.interpolate(logits, size=(height, width), mode='bilinear', align_corners=False)
            probability = res.sigmoid()[0, 0].cpu().numpy()  # Blocking copy also completes the forward events.
            inference_ms = (perf_counter() - start) * 1000
            forward_ms = forward_start.elapsed_time(forward_end)
            record.update(output_width=probability.shape[1], output_height=probability.shape[0],
                          inference_time_ms=inference_ms, forward_time_ms=forward_ms)
            record.update(save_predictions(probability, path, gray_dir, binary_dir), status='ok')
            timings.append((inference_ms, forward_ms, record['foreground_ratio']))
            summary['success_count'] += 1
        except Exception as error:
            record.update(status='failed', error=str(error))
            summary['failure_count'] += 1
            logger.error('Image %s failed: %s', record['filename'], error)
            if not isinstance(error, (ValueError, OSError, FloatingPointError)):
                raise
        finally:
            if 'status' in record:
                writer.writerow(record)
                if record['status'] == 'failed' or (i + 1) % args.log_interval == 0 or i + 1 == len(dataset):
                    stream.flush()

        if (i + 1) % args.log_interval == 0 or i + 1 == len(dataset):
            logger.info('Infer [%d/%d] image=%s orig=%sx%s output=%sx%s time_ms=%s avg_ms=%s '
                        'peak_allocated=%.0fMiB ok=%d failed=%d', i + 1, len(dataset), record['filename'],
                        record.get('original_width', '-'), record.get('original_height', '-'),
                        record.get('output_width', '-'), record.get('output_height', '-'),
                        round(record['inference_time_ms'], 2) if 'inference_time_ms' in record else '-',
                        round(mean(row[0] for row in timings), 2) if timings else '-',
                        peak_memory_mib(torch, device), summary['success_count'], summary['failure_count'])


def main(args):
    gray_dir = Path(args.save_path).resolve()
    binary_dir = Path(args.binary_save_path).resolve() if args.binary_save_path else None
    work_dir = Path(args.work_dir).resolve() if args.work_dir else gray_dir / 'inference'
    if binary_dir == gray_dir:
        raise ValueError('--save_path and --binary_save_path must be different directories')
    claim_output_dirs(work_dir, gray_dir, *([binary_dir] if binary_dir else []))
    started_at, start = timestamp(), perf_counter()
    summary = dict(started_at=started_at, status='running', total_samples=0, success_count=0, failure_count=0)
    timings = []
    with run_logger(work_dir / 'inference.log') as logger:
        logger.info('Starting inference checkpoint=%s images=%s', Path(args.checkpoint).resolve(),
                    Path(args.test_image_path).resolve())
        try:
            with (work_dir / 'per_image.csv').open('x', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=IMAGE_FIELDS)
                writer.writeheader()
                predict(args, gray_dir, binary_dir, work_dir, logger, summary, timings, writer, stream)
            summary['status'] = 'completed' if not summary['failure_count'] else 'completed_with_errors'
        except (Exception, KeyboardInterrupt) as error:
            summary.update(status='failed', error=str(error))
            logger.exception('Inference ended before completion')
            raise
        finally:
            wall, forward, foreground = zip(*timings) if timings else ((), (), ())
            summary.update(finished_at=timestamp(), total_time_s=perf_counter() - start,
                           unprocessed_count=summary['total_samples'] - summary['success_count'] - summary['failure_count'],
                           mean_inference_time_ms=mean(wall) if wall else None,
                           mean_foreground_ratio=mean(foreground) if foreground else None,
                           forward_time_ms=dict(mean=mean(forward), min=min(forward), max=max(forward)) if forward else None,
                           max_memory_allocated_mib=peak_memory_mib(torch, torch.device('cuda'))
                           if 'environment' in summary else None)
            write_json(work_dir / 'summary.json', summary)
            logger.info('Inference status=%s ok=%d failed=%d elapsed=%.2fs', summary['status'],
                        summary['success_count'], summary['failure_count'], summary['total_time_s'])
    return int(summary['failure_count'] > 0)


if __name__ == '__main__':
    raise SystemExit(main(parse_args()))
