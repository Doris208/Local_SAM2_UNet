import os
import argparse
import csv
import json
import math
import random
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import EvaluationDataset, FullDataset
from SAM2UNet import SAM2UNet
from utils.logging_utils import (atomic_file, claim_output_dirs, environment_info,
                                 log_configuration, peak_memory_mib, run_logger, timestamp, write_json)
from utils.metrics import BinaryConfusion


INPUT_SIZE = 352
TRAIN_LOSSES = ('train_loss', 'train_loss_main', 'train_loss_aux1', 'train_loss_aux2')
VAL_METRICS = ('val_loss', 'val_fg_iou', 'val_fg_dice', 'val_precision', 'val_recall', 'val_miou_2class')
EPOCH_FIELDS = ('epoch', 'lr', *TRAIN_LOSSES, 'train_samples', 'train_time_s', *VAL_METRICS,
                'val_samples', 'val_time_s', 'max_memory_allocated_mib', 'is_best',
                'best_epoch', 'best_val_fg_iou')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train SAM2-UNet')
    parser.add_argument('--hiera_path', required=True, help='pretrained SAM2 Hiera weights')
    parser.add_argument('--train_image_path', required=True)
    parser.add_argument('--train_mask_path', required=True)
    parser.add_argument('--save_path', help='checkpoint directory (overrides WORK_DIR/checkpoints)')
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=12)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--val_image_path')
    parser.add_argument('--val_mask_path')
    parser.add_argument('--val_interval', type=int, default=1)
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument('--work_dir', help='new experiment directory (defaults to --save_path)')
    parser.add_argument('--seed', type=int, help='optional Python, NumPy and PyTorch seed')
    parser.add_argument('--vis_num_samples', type=int, choices=range(5), default=4,
                        help='number of fixed validation visualizations per epoch (0 disables)')
    parser.add_argument('--legacy_epoch_checkpoints', action='store_true',
                        help='also save SAM2-UNet-N.pth every 5 epochs and at the final epoch')
    args = parser.parse_args(argv)
    if not (args.save_path or args.work_dir):
        parser.error('provide --save_path or --work_dir')
    if bool(args.val_image_path) != bool(args.val_mask_path):
        parser.error('--val_image_path and --val_mask_path must be provided together')
    if min(args.epoch, args.batch_size, args.val_interval, args.log_interval) < 1:
        parser.error('epoch, batch_size, val_interval and log_interval must be positive')
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error('seed must be in [0, 2**32)')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('lr must be finite and positive; weight_decay must be finite and nonnegative')
    return args


def structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()


def train_epoch(model, loader, optim, device, epoch, args, logger, steps, prior_train_time):
    start = previous = window_start = perf_counter()
    samples = window_iters = 0
    data_time = 0.0
    sums = torch.zeros(len(TRAIN_LOSSES), device=device, dtype=torch.float64)
    lr = optim.param_groups[0]['lr']
    for i, batch in enumerate(loader, start=1):
        data_time += perf_counter() - previous
        x, target = batch['image'].to(device), batch['label'].to(device)
        optim.zero_grad()
        pred0, pred1, pred2 = model(x)
        loss0 = structure_loss(pred0, target)
        loss1 = structure_loss(pred1, target)
        loss2 = structure_loss(pred2, target)
        loss = loss0 + loss1 + loss2
        loss.backward()
        optim.step()
        batch_size = x.size(0)
        samples += batch_size
        values = torch.stack([loss.detach(), loss0.detach(), loss1.detach(), loss2.detach()])
        sums += values.to(dtype=sums.dtype) * batch_size
        window_iters += 1
        if i % args.log_interval == 0 or i == len(loader):
            # Transfer only at the logging boundary, completing pending GPU work for this window.
            logged_values = torch.cat((values, sums)).cpu().tolist()
            instant, totals = logged_values[:len(TRAIN_LOSSES)], logged_values[len(TRAIN_LOSSES):]
            now = perf_counter()
            if not all(map(math.isfinite, instant + totals)):
                raise FloatingPointError(f'Non-finite train loss at epoch {epoch}, iteration {i}')
            global_iter = (epoch - 1) * len(loader) + i
            eta = (prior_train_time + now - start) / global_iter * (args.epoch * len(loader) - global_iter)
            record = dict(timestamp=timestamp(), epoch=epoch, max_epochs=args.epoch, iteration=i,
                          iterations_per_epoch=len(loader), global_iter=global_iter, lr=lr,
                          batch_size=batch_size, loss=instant[0], loss_main=instant[1],
                          loss_aux1=instant[2], loss_aux2=instant[3],
                          mean_iter_time_s=(now - window_start) / window_iters,
                          mean_data_time_s=data_time / window_iters, train_eta_s=eta,
                          max_memory_allocated_mib=peak_memory_mib(torch, device))
            steps.write(json.dumps(record, allow_nan=False) + '\n')
            steps.flush()
            logger.info('Epoch(train) [%d/%d][%d/%d] global=%d lr=%.3e train_eta=%s '
                        'mean_iter=%.3fs mean_data=%.3fs batch_loss=%.4f main=%.4f aux1=%.4f aux2=%.4f '
                        'peak_allocated=%.0fMiB', epoch, args.epoch, i, len(loader), global_iter, lr,
                        timedelta(seconds=int(eta)), record['mean_iter_time_s'], record['mean_data_time_s'],
                        *instant, record['max_memory_allocated_mib'])
            window_iters, data_time = 0, 0.0
            window_start = perf_counter()
        previous = perf_counter()
    return dict(zip(TRAIN_LOSSES, (total / samples for total in totals))), samples, perf_counter() - start


@torch.inference_mode()
def validate(model, dataset, device, vis_dir, vis_num_samples):
    start = perf_counter()
    model.eval()
    confusion = BinaryConfusion()
    loss_sum = 0.0
    for i in range(len(dataset)):
        image, original, path, gt_path = dataset[i]
        with Image.open(gt_path) as mask:
            if mask.size != original.size:
                raise ValueError(f'Image and GT sizes differ for {path.name}: {original.size}, {mask.size}')
            gt = np.asarray(mask.convert('L'))
        if not np.isin(gt, (0, 255)).all():
            raise ValueError(f'GT must contain only 0 and 255: {gt_path}')

        pred0, pred1, pred2 = model(image.unsqueeze(0).to(device))
        target = torch.from_numpy(gt == 255)[None, None].to(device=device, dtype=torch.float32)
        loss_target = F.interpolate(target, size=(INPUT_SIZE, INPUT_SIZE), mode='nearest')
        loss = sum(structure_loss(pred, loss_target) for pred in (pred0, pred1, pred2))
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f'Non-finite validation loss for {path.name}')
        loss_sum += loss_value

        restored = F.interpolate(pred0, size=gt.shape, mode='bilinear', align_corners=False)
        probability = restored.sigmoid()[0, 0].cpu().numpy()
        if not np.isfinite(probability).all():
            raise FloatingPointError(f'Non-finite validation probabilities for {path.name}')
        predicted_fg = probability >= 0.5
        confusion.update(predicted_fg, gt == 255)
        if i < vis_num_samples:
            sample_dir = vis_dir / path.stem
            sample_dir.mkdir(parents=True, exist_ok=False)
            original.save(sample_dir / 'input.png')
            Image.fromarray(gt).save(sample_dir / 'gt.png')
            Image.fromarray(predicted_fg.astype(np.uint8) * 255).save(sample_dir / 'prediction.png')

    return {'val_loss': loss_sum / len(dataset), **confusion.compute(),
            'val_samples': len(dataset), 'val_time_s': perf_counter() - start}


def save_weights(model, path, logger):
    with atomic_file(path, 'wb') as stream:
        torch.save(model.state_dict(), stream)
    logger.info('Saved model weights %s', path)


def train(args, work_dir, checkpoint_dir, log_dir, logger, state, started_at):
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    dataset = FullDataset(os.path.join(args.train_image_path, ''), os.path.join(args.train_mask_path, ''),
                          INPUT_SIZE, mode='train')
    if not len(dataset) or len(dataset.images) != len(dataset.gts):
        raise ValueError('Training images and GT must have the same nonzero count')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)
    val_dataset = None
    if args.val_image_path:
        if (Path(args.val_image_path).resolve() == Path(args.train_image_path).resolve() or
                Path(args.val_mask_path).resolve() == Path(args.train_mask_path).resolve()):
            raise ValueError('Training and validation must use separate image and mask directories')
        val_dataset = EvaluationDataset(args.val_image_path, args.val_mask_path, INPUT_SIZE)

    device = torch.device('cuda')
    environment = environment_info(torch, device)
    write_json(log_dir / 'environment.json', environment)
    model = SAM2UNet(args.hiera_path).to(device)
    # The original builder leaves pretrained modules in eval mode. Preserve that mixed mode.
    pretrained_eval = [module for module in model.modules() if not module.training]
    optim = opt.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    config = {**vars(args), 'experiment': work_dir.name, 'started_at': started_at,
              'model': 'SAM2-UNet / Hiera Large', 'input_size': [INPUT_SIZE, INPUT_SIZE],
              'train_samples': len(dataset), 'val_samples': len(val_dataset) if val_dataset else 0,
              'steps_per_epoch': len(loader), 'data_workers': 8,
              'parameters_total': total_params, 'parameters_trainable': trainable_params,
              'parameters_frozen': total_params - trainable_params,
              'optimizer': 'AdamW', 'scheduler': {'type': 'CosineAnnealingLR', 'T_max': args.epoch,
                                                 'eta_min': 1.0e-7, 'step': 'once after each train epoch'},
              'loss': 'structure_loss summed over main and two auxiliary outputs', 'supervised_branches': 3,
              'loss_reduction': 'sample-weighted mean; validation GT resized using nearest at 352x352',
              'validation': 'original-size bilinear logits, sigmoid >= 0.5, dataset pixel confusion; '
                            'zero denominators = 0; absent classes excluded from mIoU',
              'best_selection': 'max val_fg_iou, earliest epoch wins ties',
              'checkpoint_policy': ('best on validation improvement; last at final epoch; '
                                    'model state_dict only' + ('; legacy snapshots every 5 epochs and final'
                                                              if args.legacy_epoch_checkpoints else '')),
              'work_dir': str(work_dir), 'checkpoint_dir': str(checkpoint_dir), 'log_dir': str(log_dir),
              'visualization_dir': str(work_dir / 'visualizations'),
              'step_timing': 'mean wall iteration time over logged interval with GPU completion at interval end; '
                             'data time measures host batch wait; ETA estimates remaining train time only'}
    for key in ('hiera_path', 'train_image_path', 'train_mask_path', 'val_image_path', 'val_mask_path', 'save_path'):
        if config[key]:
            config[key] = str(Path(config[key]).resolve())
    write_json(log_dir / 'run_config.json', config)
    log_configuration(logger, 'Training experiment', config, environment)

    meta_path = checkpoint_dir / 'checkpoint_meta.json'
    write_json(meta_path, state)
    prior_train_time = 0.0
    with ((log_dir / 'train_steps.jsonl').open('x', encoding='utf-8') as step_log,
          (log_dir / 'train_epochs.csv').open('x', encoding='utf-8', newline='') as epoch_log):
        writer = csv.DictWriter(epoch_log, fieldnames=EPOCH_FIELDS)
        writer.writeheader()
        epoch_log.flush()
        for epoch in range(1, args.epoch + 1):
            model.train()
            for module in pretrained_eval:
                module.training = False
            torch.cuda.reset_peak_memory_stats(device)
            lr = optim.param_groups[0]['lr']
            losses, samples, train_time = train_epoch(model, loader, optim, device, epoch, args,
                                                       logger, step_log, prior_train_time)
            prior_train_time += train_time
            scheduler.step()
            val = {}
            is_best = False
            if val_dataset is not None and (epoch % args.val_interval == 0 or epoch == args.epoch):
                vis_dir = work_dir / 'visualizations' / f'epoch_{epoch:03d}'
                val = validate(model, val_dataset, device, vis_dir, args.vis_num_samples)
                score = val['val_fg_iou']
                if state['best_epoch'] is None or score > state['best_val_fg_iou']:
                    best_path = checkpoint_dir / 'best.pth'
                    save_weights(model, best_path, logger)
                    state.update(best_epoch=epoch, best_val_fg_iou=score, best_checkpoint=str(best_path))
                    write_json(meta_path, state)
                    is_best = True
                logger.info('Epoch(val) [%d/%d] %s samples=%d time=%.2fs', epoch, args.epoch,
                            ' '.join(f'{key}={val[key]:.4f}' for key in VAL_METRICS),
                            val['val_samples'], val['val_time_s'])

            if epoch == args.epoch:
                last_path = checkpoint_dir / 'last.pth'
                save_weights(model, last_path, logger)
                state.update(last_checkpoint=str(last_path), last_epoch=epoch)
            if args.legacy_epoch_checkpoints and (epoch % 5 == 0 or epoch == args.epoch):
                save_weights(model, checkpoint_dir / f'SAM2-UNet-{epoch}.pth', logger)

            peak = peak_memory_mib(torch, device)
            writer.writerow(dict(epoch=epoch, lr=lr, **losses, train_samples=samples,
                                 train_time_s=train_time, **val, max_memory_allocated_mib=peak,
                                 is_best=int(is_best), best_epoch=state['best_epoch'],
                                 best_val_fg_iou=state['best_val_fg_iou']))
            epoch_log.flush()
            state['final_epoch'] = epoch
            write_json(meta_path, state)
            logger.info('Epoch(summary) [%d/%d] %s lr=%.3e train_time=%.2fs val_time=%.2fs '
                        'peak_allocated=%.0fMiB best_updated=%d best_epoch=%s', epoch, args.epoch,
                        ' '.join(f'{key}={value:.4f}' for key, value in losses.items()), lr, train_time,
                        val.get('val_time_s', 0.0), peak, int(is_best), state['best_epoch'])


def main(args):
    work_dir = Path(args.work_dir or args.save_path).resolve()
    checkpoint_dir = Path(args.save_path).resolve() if args.save_path else work_dir / 'checkpoints'
    claim_output_dirs(work_dir, checkpoint_dir)
    log_dir = work_dir / 'logs'
    start, started_at = perf_counter(), timestamp()
    state = dict(best_epoch=None, best_val_fg_iou=None, best_checkpoint=None, last_checkpoint=None,
                 last_epoch=None, final_epoch=0, best_metric='val_fg_iou', rule='max, first on ties',
                 checkpoint_format='model.state_dict()')
    summary = dict(status='running', started_at=started_at)
    with run_logger(log_dir / 'train.log') as logger:
        logger.info('Starting training experiment %s, checkpoints=%s', work_dir, checkpoint_dir)
        try:
            train(args, work_dir, checkpoint_dir, log_dir, logger, state, started_at)
            summary['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as error:
            summary.update(status='failed', error=str(error))
            logger.exception('Training ended before completion')
            raise
        finally:
            summary.update(state, finished_at=timestamp(), total_time_s=perf_counter() - start)
            write_json(log_dir / 'summary.json', summary)
            logger.info('Training status=%s final_epoch=%d elapsed=%.2fs', summary['status'],
                        state['final_epoch'], summary['total_time_s'])


if __name__ == "__main__":
    main(parse_args())
