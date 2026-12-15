import copy
from contextlib import nullcontext, redirect_stderr
from io import StringIO
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

import test as independent_test
import train
from utils.checkpoint import (FORMAT_VERSION, LATEST_CHECKPOINT, best_checkpoint_name, best_payload, capture_rng,
                              checkpoint_work_dir, inherit_best, is_better, load_checkpoint, remove_previous_best,
                              restore_rng, save_best_checkpoint, save_checkpoint, validate_resume)
from utils.inference import TileAccumulator, check_hiera_size, infer_logits, slide_windows
from utils.logging_utils import format_log_value, format_log_values, run_logger
from utils.losses import DeepSupervisionCE, PixelLossTotals
from utils.metrics import MulticlassConfusion


CONFIG = 'configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json'


class LossTests(unittest.TestCase):
    def test_head_weights_ignore_and_pixel_weighted_epoch(self):
        criterion = DeepSupervisionCE(2, 255, (1.0, 0.4, 0.4))
        target = torch.tensor([[[0, 1, 255]]])
        head = torch.tensor([[[[0., 0., -100.]], [[0., 2., 100.]]]])
        outputs = (head, head.flip(1), torch.zeros_like(head))
        sums = criterion.sums(outputs, target)
        main = math.log(2) + math.log1p(math.exp(-2))
        aux1 = math.log(2) + math.log1p(math.exp(2))
        aux2 = 2 * math.log(2)
        torch.testing.assert_close(sums, torch.tensor([main, aux1, aux2]))
        self.assertAlmostEqual(criterion.objective(sums, 2).item(), (main + .4 * aux1 + .4 * aux2) / 2, places=6)
        totals = PixelLossTotals(criterion, 'cpu')
        totals.update(sums, 2)
        totals.update(torch.tensor([9., 12., 15.]), 3)
        self.assertAlmostEqual(totals.compute()['loss_main'], (main + 9) / 5, places=6)
        self.assertEqual(totals.valid_pixels, 5)
        with self.assertRaisesRegex(ValueError, 'logit'):
            criterion.sums((head[:, :1], *outputs[1:]), target)

    def test_half_logits_are_summed_in_float32(self):
        criterion = DeepSupervisionCE(6, 255, (1.0, 0.4, 0.4))
        logits = torch.zeros(1, 6, 200, 200, dtype=torch.float16)
        target = torch.zeros(1, 200, 200, dtype=torch.long)
        sums = criterion.sums((logits, logits, logits), target)
        self.assertEqual(sums.dtype, torch.float32)
        self.assertGreater(sums[0].item(), torch.finfo(torch.float16).max)
        self.assertTrue(torch.isfinite(sums).all().item())

    def test_all_ignore_skips_model_and_optimizer(self):
        criterion = DeepSupervisionCE(2, 255, (1.0, 0.4, 0.4))
        target = torch.full((1, 2, 2), 255, dtype=torch.long)
        logits = torch.ones(1, 2, 2, 2)
        sums = criterion.sums((logits, logits, logits), target)
        self.assertEqual(sums.tolist(), [0, 0, 0])
        self.assertEqual(criterion.objective(sums, 0).item(), 0)
        totals = PixelLossTotals(criterion, 'cpu')
        totals.update(sums, 0)
        self.assertEqual(totals.valid_pixels, 0)
        self.assertIsNone(totals.compute()['loss'])
        model, optimizer = Mock(), Mock()
        batch = {'label': target, 'meta': {'ignore_pixels': torch.tensor([4])}}
        result = train.train_step(model, batch, optimizer, None, criterion, 'cuda', 'fp32', False)
        self.assertEqual(result, (0, None, None, None, 'all_ignore'))
        model.assert_not_called()
        self.assertEqual(optimizer.mock_calls, [])

    def test_epoch_with_no_updates_reports_skip_and_fails(self):
        criterion = DeepSupervisionCE(2, 255, (1.0, 0.4, 0.4))
        model = Mock()
        optimizer = Mock(param_groups=[{'lr': .001}])
        steps = StringIO()
        logger = Mock()
        batch = {'image': torch.empty(1, 3, 2, 2), 'label': torch.full((1, 2, 2), 255),
                 'meta': {'ignore_pixels': torch.tensor([4])}}
        cfg = {'runner': {'max_epochs': 1}, 'logging': {'interval': 20}, 'precision': 'fp32',
               'data': {'pin_memory': False}}
        progress = {'global_iter': 0, 'train_time_s': 0., 'optimizer_updates': 0}
        with patch('train.torch.cuda.synchronize'), \
             patch('train.cuda_memory', return_value={'peak_allocated_mib': 0, 'peak_reserved_mib': 0}):
            with self.assertRaisesRegex(RuntimeError, 'without optimizer updates'):
                train.train_epoch(model, [batch], optimizer, None, criterion, 'cpu', 1, cfg, logger, steps, progress)
        record = json.loads(steps.getvalue())
        self.assertEqual(record['window_skips'], {'all_ignore': 1, 'fp16_overflow': 0})
        self.assertEqual(record['valid_pixels'], 0)
        self.assertIsNone(record['loss'])
        self.assertIsNone(record['window_loss'])
        self.assertIn('all_ignore', logger.warning.call_args.args)
        model.assert_not_called()
        self.assertEqual(optimizer.mock_calls, [])


class LoggingTests(unittest.TestCase):
    def test_iteration_handlers_window_losses_and_diagnostics(self):
        criterion = DeepSupervisionCE(2, 255, (1.0, .25, .5))
        optimizer = Mock(param_groups=[{'lr': .0005}])
        cfg = {'runner': {'max_epochs': 2}, 'logging': {'interval': 3}, 'precision': 'fp16',
               'data': {'pin_memory': False}}
        progress = {'global_iter': 8, 'train_time_s': 8., 'optimizer_updates': 4}
        memory = {'peak_allocated_mib': 2543.125, 'peak_reserved_mib': 2789.234567}
        first = torch.tensor([.12345678, .23456789, .3456789])
        second = torch.tensor([4.1234567, 1.2345678, 2.3456789])
        tiny = torch.tensor([1e-20, 2e-20, 3e-20])
        skip = (0, None, None, None, 'all_ignore')
        first_target = torch.zeros((1, 1, 2), dtype=torch.long)
        second_target = torch.zeros((1, 1, 4), dtype=torch.long)
        tiny_target = torch.zeros((1, 1, 1), dtype=torch.long)
        iterations = [skip, (2, first, first_target, first_target, None),
                      (4, second, second_target, second_target, 'fp16_overflow'), skip, skip, skip,
                      (1, tiny, tiny_target, tiny_target, None), skip]
        loader = [{'image': Mock(shape=(1,))}] * len(iterations)
        console, steps = StringIO(), StringIO()
        with TemporaryDirectory() as directory, redirect_stderr(console):
            log_path = Path(directory) / '20261213_000000.log'
            with run_logger(log_path) as logger, patch('train.train_step', side_effect=iterations), \
                 patch('train.torch.cuda.synchronize') as synchronize, patch('train.cuda_memory', return_value=memory):
                # Exercise the file formatter first to catch any LogRecord changes leaking to the console.
                logger.handlers.reverse()
                epoch = train.train_epoch(Mock(), loader, optimizer, None, criterion, 'cpu', 2, cfg, logger, steps, progress)
            file_lines = log_path.read_text(encoding='utf-8').splitlines()

        records = [json.loads(line) for line in steps.getvalue().splitlines()]
        self.assertEqual([record['iteration'] for record in records], [3, 6, 8])
        self.assertEqual(synchronize.call_count, 3)
        full, ignored, tail = records
        self.assertEqual((full['batch_size'], full['valid_pixels'], full['skip_reason'], full['optimizer_updates']),
                         (1, 4, 'fp16_overflow', 5))
        self.assertEqual(full['window_skips'], {'all_ignore': 1, 'fp16_overflow': 1})
        self.assertEqual(ignored['window_skips'], {'all_ignore': 3, 'fp16_overflow': 0})
        self.assertEqual(tail['window_skips'], {'all_ignore': 1, 'fp16_overflow': 0})
        self.assertEqual(full['peak_reserved_mib'], memory['peak_reserved_mib'])
        for key, value in criterion.means(second, 4).items():
            self.assertEqual(full[key], value)
            self.assertIsNone(ignored[key])
            self.assertIsNone(ignored[f'window_{key}'])
            self.assertIsNone(tail[key])
        head_means = [(a + b) / 6 for a, b in zip(first.tolist(), second.tolist())]
        for head, expected, tail_value in zip(('main', 'aux1', 'aux2'), head_means, tiny.tolist()):
            self.assertEqual(full[f'window_loss_{head}'], expected)
            self.assertEqual(tail[f'window_loss_{head}'], tail_value)
        expected_loss = sum(value * weight for value, weight in zip(head_means, criterion.weights))
        self.assertEqual(full['window_loss'], expected_loss)
        self.assertAlmostEqual(epoch['train_loss'], expected_loss * 6 / 7)
        self.assertEqual(epoch['train_crop_OA'], 1.0)
        self.assertEqual(epoch['train_valid_pixels'], 7)

        lines = console.getvalue().splitlines()
        info = [line for line in lines if ' | INFO | ' in line]
        self.assertEqual(len(info), 3)
        self.assertRegex(info[0], r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO \| Epoch\(train\) '
                                 r'\[2/2\]\[3/8\] lr: 5\.000e-04, eta: \d+:\d{2}:\d{2}, '
                                 r'time: \d+\.\d{3}, data_time: \d+\.\d{3}, memory: 2543, '
                                 r'loss_main: \d+\.\d{4}, loss_aux1: \d+\.\d{4}, loss_aux2: \d+\.\d{4}, loss: \d+\.\d{4}$')
        self.assertTrue(info[1].endswith('loss_main: N/A, loss_aux1: N/A, loss_aux2: N/A, loss: N/A'))
        self.assertTrue(info[2].endswith('loss_main: 0.0000, loss_aux1: 0.0000, loss_aux2: 0.0000, loss: 0.0000'))
        file_info = [line for line in file_lines if ' | INFO | ' in line]
        self.assertEqual(file_info, [f"{line}, global_iter: {record['global_iter']}" for line, record in zip(info, records)])
        warnings = [line for line in lines if ' | WARNING | ' in line]
        self.assertEqual(warnings, [line for line in file_lines if ' | WARNING | ' in line])
        self.assertEqual(sum(line.endswith('all_ignore') for line in warnings), 5)
        self.assertEqual(sum(line.endswith('fp16_overflow') for line in warnings), 1)

    def test_metric_display_preserves_values_and_best_selection(self):
        best, score = .80001, .80002
        metrics = {'val_tile_mIoU': score, 'val_tile_mF1': .87654321, 'val_tile_mAcc': None,
                   'val_tile_OA': 1.0, 'val_tile_mPrecision': .01234567}
        original = metrics.copy()
        self.assertEqual(format_log_values(metrics, train.DISPLAY_VAL_METRICS, 'val_tile_'),
                         'mIoU: 0.8000, mF1: 0.8765, mAcc: N/A, OA: 1.0000, mPrecision: 0.0123')
        self.assertEqual(format_log_value(best), format_log_value(score))
        self.assertTrue(is_better(metrics['val_tile_mIoU'], best))
        self.assertEqual(metrics, original)


class MetricsAndFusionTests(unittest.TestCase):
    def test_default_whole_validation_uses_one_forward_for_loss_pngs_and_tile_metrics(self):
        cfg, dataset_cfg, _ = train.resolve_config(train.parse_args([CONFIG]))
        self.assertEqual(cfg['evaluation']['inference_mode'], 'whole')
        self.assertEqual(dataset_cfg['loader']['train']['crop_size'], [512, 512])
        check_hiera_size(tuple(dataset_cfg['clip_size']))
        height, width = 4, 6
        num_classes = dataset_cfg['num_classes']
        label = torch.arange(height * width).reshape(height, width) % num_classes
        prediction = label.clone()
        prediction[0, 0] = 4
        label[-1, -1] = 255
        raw_image = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
        image = torch.from_numpy(raw_image.copy()).permute(2, 0, 1).float()
        main = torch.nn.functional.one_hot(prediction, num_classes).permute(2, 0, 1)[None].float()
        outputs = (main * 4, main * 2, main)
        model = Mock(return_value=outputs)
        colors = train.label_colors(dataset_cfg)
        palette = np.array(dataset_cfg['palette'], dtype=np.uint8)
        gt = train.colorize_labels(label.numpy().astype(np.uint8), colors, 'test GT')
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image_path = root / 'patch.tif'
            Image.fromarray(raw_image).save(image_path)
            loader = DataLoader([{'image': image, 'label': label, 'meta': {
                'tile_id': '1', 'tile_shape': torch.tensor([height, width]), 'spatial_mode': 'native',
                'window': torch.tensor([0, 0, width, height]), 'filename': image_path.name,
                'image_path': str(image_path), 'label_path': 'patch_gt.tif', 'stem': image_path.stem,
                'ignore_pixels': 1,
            }}], batch_size=1)
            with patch('utils.inference.slide_windows', side_effect=AssertionError('Whole called slide_windows')), \
                 patch('train.autocast', return_value=nullcontext()) as amp, \
                 patch('train.torch.cuda.synchronize'), patch('train.torch.cuda.reset_peak_memory_stats'), \
                 patch('train.cuda_memory', return_value={'peak_allocated_mib': 4, 'peak_reserved_mib': 6}):
                result, metrics = train.validate(model, loader, DeepSupervisionCE(num_classes, 255, (1, .4, .4)),
                                                 'cpu', cfg, root / 'visualizations', colors)
            amp.assert_called_once_with('bf16')
            model.eval.assert_called_once()
            model.assert_called_once()
            torch.testing.assert_close(model.call_args[0][0], image.unsqueeze(0))
            for name, expected in (('input', raw_image), ('gt', gt),
                                   ('prediction', palette[prediction.numpy()])):
                with Image.open(root / 'visualizations' / 'patch' / f'{name}.png') as exported:
                    self.assertEqual(exported.size, (width, height))
                    np.testing.assert_array_equal(np.array(exported), expected)
        valid = label.numel() - 1
        for name, boost in zip(('main', 'aux1', 'aux2'), (4, 2, 1)):
            expected = math.log(math.exp(boost) + num_classes - 1) - boost * (valid - 1) / valid
            self.assertAlmostEqual(result[f'val_patch_loss_{name}'], expected, places=6)
        self.assertEqual(result['val_tile_valid_pixels'], valid)
        self.assertEqual(metrics['confusion_matrix'][0][4], 1)
        self.assertEqual((result['val_peak_allocated_mib'], result['val_peak_reserved_mib']), (4, 6))

    def test_confusion_counts_macro_undefined_and_ignore(self):
        gt = torch.tensor([0, 0, 1, 1, 2, 255])
        pred = torch.tensor([0, 1, 1, 1, 1, 99])
        combined = MulticlassConfusion(4, 255)
        combined.update(pred, gt)
        split = MulticlassConfusion(4, 255)
        split.update(pred[:2], gt[:2])
        split.update(pred[2:], gt[2:])
        result = combined.compute()
        self.assertEqual(result, split.compute())
        self.assertEqual(result['confusion_matrix'], [[1, 1, 0, 0], [0, 2, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        for name, expected in (('OA', .6), ('aAcc', .6), ('mIoU', 1/3), ('mF1', 4/9), ('mAcc', .5), ('mPrecision', .75)):
            self.assertAlmostEqual(result[name], expected)
        self.assertIsNone(result['per_class'][2]['precision'])
        self.assertEqual(result['per_class'][2]['recall'], 0)
        self.assertIsNone(result['per_class'][3]['iou'])
        self.assertEqual(result['per_class'][2]['f1'], 0)
        json.dumps(result, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'illegal class ID'):
            combined.update(torch.tensor([4]), torch.tensor([1]))

    def test_no_valid_pixels_never_produce_best_score(self):
        confusion = MulticlassConfusion(6, 255)
        confusion.update(torch.tensor([5]), torch.tensor([255]))
        metrics = confusion.compute()
        self.assertIsNone(metrics['mIoU'])
        self.assertIsNone(metrics['OA'])
        self.assertFalse(is_better(metrics['mIoU'], None))
        self.assertTrue(is_better(.5, None))
        self.assertFalse(is_better(.5, .5))
        confusion.update(torch.tensor([0, 0]), torch.tensor([0, 5]))
        self.assertEqual(confusion.compute()['per_class'][5]['iou'], 0.)
        self.assertEqual(confusion.compute()['mIoU'], .25)

    def test_edge_windows_cover_and_use_valid_geometry(self):
        self.assertEqual(slide_windows((1024, 1024), (512, 512), (512, 512)),
                         [(0, 0, 512, 512), (512, 0, 1024, 512), (0, 512, 512, 1024), (512, 512, 1024, 1024)])
        windows = slide_windows((6, 8), (3, 4), (2, 3))
        self.assertEqual(len(windows), len(set(windows)))
        self.assertEqual(windows[-1], (4, 3, 8, 6))
        count = np.zeros((6, 8), dtype=np.int64)
        for x1, y1, x2, y2 in windows:
            count[y1:y2, x1:x2] += 1
        self.assertTrue(np.all(count > 0))
        check_hiera_size((512, 1024))
        with self.assertRaisesRegex(ValueError, 'divisible by 8'):
            check_hiera_size((515, 512))
        with self.assertRaises(ValueError):
            slide_windows((6, 8), (3, 4), (4, 3))

    def test_three_head_slide_averages_logits_and_whole_checks_shape(self):
        image = torch.arange(4).view(1, 1, 1, 4).expand(1, 3, 2, 4)

        def window_values(window):
            value = window[:, :1, :1, :1].half().expand(1, 2, *window.shape[-2:])
            return value, 2 * value, 3 * value

        outputs = infer_logits(window_values, image, 2, 'slide', (2, 3), (2, 2))
        expected = torch.tensor([0., .5, .5, 1.]).expand(1, 2, 2, 4)
        for i, result in enumerate(outputs, start=1):
            self.assertEqual(result.dtype, torch.float32)
            torch.testing.assert_close(result, i * expected)
        torch.testing.assert_close(infer_logits(window_values, image, 2)[0], torch.zeros_like(expected))
        with self.assertRaisesRegex(ValueError, 'logit outputs'):
            infer_logits(window_values, image, 4)

    def test_tile_reconstructs_targets_and_counts_each_original_pixel_once(self):
        target = np.array([[0, 1, 1, 1], [0, 255, 1, 1]], dtype=np.uint8)
        left = np.broadcast_to(np.array([1, 0], dtype=np.float32)[:, None, None], (2, 2, 3))
        right = np.broadcast_to(np.array([0, 3], dtype=np.float32)[:, None, None], (2, 2, 3))
        tile = TileAccumulator('7', (2, 4), 2, 255)
        tile.add(left, target[:, :3], (0, 0, 3, 2))
        with self.assertRaisesRegex(ValueError, 'uncovered'):
            tile.finish()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            tile.add(left, target[:, :3], (0, 0, 3, 2))
        with self.assertRaisesRegex(ValueError, 'overlapping GT differs'):
            tile.add(right, np.zeros((2, 3), dtype=np.uint8), (1, 0, 4, 2))
        tile.add(right, target[:, 1:], (1, 0, 4, 2))
        result, labels = tile.finish()
        np.testing.assert_array_equal(labels, target)
        np.testing.assert_array_equal(result[:, 0], [[1., .5, .5, 0.], [0., 1.5, 1.5, 3.]])
        confusion = MulticlassConfusion(2, 255)
        confusion.update(result.argmax(axis=0), labels)
        self.assertEqual(confusion.compute()['valid_pixels'], 7)
        self.assertEqual(confusion.compute()['mIoU'], 1.)


class CheckpointAndConfigTests(unittest.TestCase):
    def test_baseline_defaults_and_exact_output_dir(self):
        cfg, dataset, _ = train.resolve_config(train.parse_args([CONFIG]))
        self.assertEqual(cfg['runner']['max_epochs'], 200)
        self.assertEqual(cfg['data'], dict(train_batch_size=4, val_batch_size=1, num_workers=4,
                                           pin_memory=True, drop_last=False))
        self.assertEqual(cfg['optimizer']['lr'], 0.0006)
        self.assertEqual(cfg['optimizer']['weight_decay'], 0.01)
        self.assertEqual(cfg['lr_scheduler']['eta_min'], 1e-7)
        self.assertEqual(cfg['logging'], dict(interval=10, vis_num_samples=4))
        self.assertEqual(cfg['dataset_config'], dataset)
        self.assertIsInstance(cfg['model_config'], dict)
        self.assertEqual(cfg['work_dir'], str(Path(cfg['work_dir_root']) / cfg['name']))
        self.assertEqual((cfg['precision'], cfg['evaluation']['inference_mode']), ('bf16', 'whole'))
        self.assertTrue(cfg['evaluation']['tile_fusion'])
        self.assertEqual(dataset['loader']['train']['crop_size'], [512, 512])
        self.assertEqual(dataset['clip_size'], [1024, 1024])

    def test_work_dir_priorities_and_config_stem_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'my_experiment.json'
            original = train.read_json(train.PROJECT_ROOT / CONFIG)
            original['work_dir_root'] = str(root / 'runs')
            original['work_dir'] = str(root / 'configured')

            def resolve(*options):
                path.write_text(json.dumps(original), encoding='utf-8')
                return train.resolve_config(train.parse_args([str(path), *options]))[0]

            self.assertEqual(Path(resolve('--work-dir', str(root / 'cli'))['work_dir']), root / 'cli')
            self.assertEqual(Path(resolve()['work_dir']), root / 'configured')
            original['work_dir'] = None
            self.assertEqual(Path(resolve()['work_dir']), root / 'runs' / original['name'])
            del original['name'], original['work_dir']
            resolved = resolve()
            self.assertEqual(resolved['name'], 'my_experiment')
            self.assertEqual(Path(resolved['work_dir']), root / 'runs' / 'my_experiment')

    def test_config_cli_overrides_and_protocol_rejections(self):
        args = train.parse_args([CONFIG, '--epochs', '2', '--lr', '.002', '--batch-size', '3', '--num-workers', '0',
                                 '--precision', 'fp16', '--seed', '12', '--data-root', 'data/x',
                                 '--hiera-checkpoint', 'weights/new.pt'])
        cfg, dataset, model = train.resolve_config(args)
        self.assertEqual((cfg['runner']['max_epochs'], cfg['optimizer']['lr'], cfg['precision'], cfg['seed']), (2, .002, 'fp16', 12))
        self.assertEqual((cfg['data']['train_batch_size'], cfg['data']['val_batch_size'], cfg['data']['num_workers']), (3, 1, 0))
        self.assertEqual(cfg['data_root'], str(train.PROJECT_ROOT / 'data/x'))
        self.assertEqual(cfg['hiera_checkpoint'], str(train.PROJECT_ROOT / 'weights/new.pt'))
        self.assertEqual(dataset['data_root'], cfg['data_root'])
        self.assertEqual(model['pretrained_checkpoint'], cfg['hiera_checkpoint'])
        self.assertEqual(dataset['num_classes'], 5)
        self.assertEqual(model['sam2_model_config'], 'sam2_hiera_l.yaml')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            cfg = train.read_json(train.PROJECT_ROOT / CONFIG)
            cfg['data']['typo'] = 1
            path.write_text(json.dumps(cfg), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unknown keys.*typo'):
                train.resolve_config(train.parse_args([str(path)]))

    def test_legacy_effective_config_uses_local_snapshots(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshots = root / 'configs'
            snapshots.mkdir()
            cfg, dataset, model = train.resolve_config(train.parse_args([CONFIG]))
            dataset.update(dataset.pop('source_labels'), num_classes=6)
            dataset['loader'].pop('label_remap')
            dataset['loader']['train'] = dict(spatial_mode='random_crop', crop_size=[512, 512],
                                              horizontal_flip_prob=.5, vertical_flip_prob=.5)
            cfg['runner']['max_epochs'] = 100
            cfg['optimizer'].update(lr=.0005, weight_decay=.0005)
            dataset_path, model_path = snapshots / 'dataset_config.json', snapshots / 'model_config.json'
            train.write_json(dataset_path, dataset)
            train.write_json(model_path, model)
            original = train.read_json(train.PROJECT_ROOT / CONFIG)
            legacy = dict(cfg, work_dir=str(root), dataset_config=original['dataset_config'],
                          model_config='configs/models/missing_model.json')
            path = root / Path(CONFIG).name
            backup = root / f'source_{path.name}'
            train.write_json(path, legacy)
            train.write_json(backup, original)
            args = independent_test.parse_args([str(path), 'best_mIoU.pth'])
            effective, resolved_dataset, resolved_model = train.resolve_config(args)
            self.assertEqual((resolved_dataset, resolved_model), (dataset, model))
            self.assertEqual(effective['dataset_config']['classes'][-1], 'clutter')
            self.assertNotIn('label_remap', effective['dataset_config']['loader'])

            # A source backup still resolves its original references even inside an experiment.
            (root / '.sam2unet-run').touch()
            train.write_json(backup, dict(legacy, model_config=original['model_config']))
            _, source_dataset, _ = train.resolve_config(train.parse_args([str(backup)]))
            self.assertEqual(source_dataset['num_classes'], 5)
            backup.rename(root / 'archived_input.json')
            model_path.rename(snapshots / 'model_config_missing.json')
            with self.assertRaisesRegex(FileNotFoundError, 'missing historical configuration snapshot.*model_config.json'):
                train.resolve_config(args)
            self.assertEqual(train.read_json(path), legacy)

    def test_legacy_effective_config_without_backups_requires_snapshots(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / Path(CONFIG).name
            original = train.read_json(train.PROJECT_ROOT / CONFIG)
            cfg, _, _ = train.resolve_config(train.parse_args([CONFIG]))
            legacy = dict(cfg, work_dir=str(root), dataset_config=original['dataset_config'],
                          model_config=original['model_config'])
            train.write_json(path, legacy)

            # An output override must not alter where the historical snapshots are found.
            args = train.parse_args([str(path), '--work-dir', str(root / 'replay')])
            with self.assertRaisesRegex(FileNotFoundError, r'missing historical configuration snapshot.*dataset_config\.json'):
                train.resolve_config(args)

            # A development config can specify absolute runtime overrides and a separate output directory.
            other_dir = str((root / 'other_experiment').resolve())
            train.write_json(path, dict(legacy, work_dir=other_dir))
            effective, dataset, _ = train.resolve_config(train.parse_args([str(path)]))
            self.assertEqual(effective['work_dir'], other_dir)
            self.assertEqual(dataset['num_classes'], 5)

            # The saved run record still identifies the effective config after moving an experiment.
            train.write_json(root / 'checkpoint_meta.json', {'run_id': 'parent'})
            with self.assertRaisesRegex(FileNotFoundError, 'missing historical configuration snapshot'):
                train.resolve_config(args)

    def payload(self, epoch, best_epoch, run='parent', origin='parent'):
        return dict(format_version=FORMAT_VERSION, kind='last', run_id=run, identity={'precision': 'fp32'},
                    metadata={}, model_state_dict={'head.weight': torch.tensor([epoch])}, optimizer={},
                    scheduler={'last_epoch': epoch, 'T_max': 4}, scaler=None, rng={}, experiment_config={},
                    progress=dict(epoch=epoch, global_iter=3*epoch, optimizer_updates=2*epoch,
                                  best_epoch=best_epoch, best_val_miou=.5, best_run_id=origin, train_time_s=1.))

    def test_resume_protocol_and_inherited_best_survive_new_output(self):
        for subdir, last_name, best_name in (('.', LATEST_CHECKPOINT, 'best_mIoU_epoch_1.pth'),
                                            ('.', LATEST_CHECKPOINT, 'best_mIoU.pth'),
                                            ('checkpoints', 'last.pth', 'best.pth')):
            with self.subTest(source=last_name, best=best_name):
                self.check_resume_layout(subdir, last_name, best_name)

    def check_resume_layout(self, subdir, last_name, best_name):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'old'
            source, best = parent / subdir / last_name, parent / subdir / best_name
            destination = root / 'new' / best_checkpoint_name(1)
            last = self.payload(epoch=2, best_epoch=1, run='child')
            save_checkpoint(source, last)
            save_checkpoint(best, best_payload(self.payload(epoch=1, best_epoch=1)))
            (source.parent / 'best_mIoU_epoch_99.pth').write_bytes(b'unrelated file')
            restored = load_checkpoint(source, 'last')
            self.assertEqual(checkpoint_work_dir(source), parent)
            validate_resume(restored, last['identity'], 4, 3, 'fp32')
            inherit_best(restored, source, destination)
            self.assertEqual(load_checkpoint(destination, 'best')['model_state_dict']['head.weight'].item(), 1)
            self.assertEqual([path.name for path in destination.parent.iterdir()], ['best_mIoU_epoch_1.pth'])
            self.assertTrue(best.is_file())
            with self.assertRaisesRegex(ValueError, 'precision'):
                validate_resume(restored, {'precision': 'bf16'}, 4, 3, 'bf16')
            with self.assertRaisesRegex(ValueError, 'expected a project last'):
                load_checkpoint(best, 'last')
            broken = copy.deepcopy(restored)
            broken['scheduler']['last_epoch'] = 1
            with self.assertRaisesRegex(ValueError, 'scheduler'):
                validate_resume(broken, last['identity'], 4, 3, 'fp32')

    def test_last_recovers_best_if_publication_was_interrupted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'old' / LATEST_CHECKPOINT
            destination = root / 'new' / best_checkpoint_name(2)
            last = self.payload(epoch=2, best_epoch=2)
            save_checkpoint(source, last)
            inherit_best(load_checkpoint(source, 'last'), source, destination)
            self.assertEqual(load_checkpoint(destination, 'best')['model_state_dict']['head.weight'].item(), 2)
            with patch('utils.checkpoint.shutil.disk_usage', return_value=Mock(free=0)):
                with self.assertRaisesRegex(OSError, 'free bytes'):
                    save_checkpoint(source, self.payload(epoch=3, best_epoch=2))
            self.assertEqual(load_checkpoint(source, 'last')['progress']['epoch'], 2)

    def test_best_rotation_publishes_weights_and_metadata_before_cleanup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work_dir = root / 'run'
            summary_path = work_dir / 'logs' / 'summary.json'
            summary_path.parent.mkdir(parents=True)
            first, second = self.payload(1, 1), self.payload(2, 2)
            second['progress']['best_val_miou'] = .500001
            old_path, new_path = (work_dir / best_checkpoint_name(epoch) for epoch in (1, 2))
            latest = work_dir / LATEST_CHECKPOINT
            summary = dict(run_id='parent', last_checkpoint=str(latest), progress=first['progress'])
            logger = Mock()
            managed = train.publish_best_checkpoint(work_dir, summary_path, summary, first, None, logger)
            save_checkpoint(latest, second)
            unrelated = work_dir / best_checkpoint_name(99)
            unrelated.write_bytes(b'unrelated file')
            historical = root / 'history' / old_path.name
            historical.parent.mkdir()
            historical.write_bytes(b'historical file')

            def interrupted_save(_payload, stream):
                stream.write(b'incomplete')
                raise OSError('write interrupted')

            summary['progress'] = second['progress']
            with patch('utils.checkpoint.torch.save', side_effect=interrupted_save):
                with self.assertRaisesRegex(OSError, 'write interrupted'):
                    train.publish_best_checkpoint(work_dir, summary_path, summary, second, managed, logger)
            self.assertTrue(old_path.is_file())
            self.assertFalse(new_path.exists())
            self.assertEqual(train.read_json(summary_path)['best_checkpoint'], str(old_path))

            def check_published(previous):
                self.assertTrue(old_path.is_file())
                self.assertEqual(load_checkpoint(new_path, 'best')['progress'], second['progress'])
                for state_path in (summary_path, work_dir / 'checkpoint_meta.json'):
                    state = train.read_json(state_path)
                    self.assertEqual(state['last_checkpoint'], str(latest))
                    self.assertEqual(state['best_checkpoint'], str(new_path))
                    self.assertEqual(state['best_checkpoint_epoch'], 2)
                    self.assertEqual(state['best_checkpoint_miou'], .500001)
                return remove_previous_best(previous)

            with patch('train.remove_previous_best', side_effect=check_published) as cleanup:
                train.publish_best_checkpoint(work_dir, summary_path, summary, second, managed, logger)
            cleanup.assert_called_once_with(managed)
            self.assertFalse(old_path.exists())
            self.assertEqual(load_checkpoint(latest, 'last')['progress']['epoch'], 2)
            self.assertEqual(unrelated.read_bytes(), b'unrelated file')
            self.assertEqual(historical.read_bytes(), b'historical file')

    def test_best_checkpoint_leaves_unowned_file_at_managed_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / best_checkpoint_name(35)
            self.assertEqual(path.name, 'best_mIoU_epoch_35.pth')
            checkpoint = self.payload(35, 35)
            managed = save_best_checkpoint(path, checkpoint)
            path.write_bytes(b'replacement file')
            self.assertFalse(remove_previous_best(managed))
            with self.assertRaises(FileExistsError):
                save_best_checkpoint(path, checkpoint)
            self.assertEqual(path.read_bytes(), b'replacement file')

    def test_safe_rng_serialization_and_restore(self):
        generators = {name: torch.Generator().manual_seed(seed) for name, seed in (('train', 21), ('val', 22))}
        original = capture_rng(generators, None)
        self.addCleanup(restore_rng, original, generators, None)
        state = capture_rng(generators, None)

        def draws():
            return (random.random(), np.random.rand(), torch.rand(1).item(),
                    *[torch.rand(1, generator=generator).item() for generator in generators.values()])

        expected = draws()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            save_checkpoint(path, dict(self.payload(1, 1), rng=state))
            restore_rng(load_checkpoint(path, 'last')['rng'], generators, None)
            self.assertEqual(draws(), expected)

    def test_run_status_and_existing_directory_protection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            basename = 'named_baseline.json'
            config_path = root / basename
            original = train.read_json(train.PROJECT_ROOT / CONFIG)
            original['work_dir_root'] = str(root / 'runs')
            dataset_path, model_path = root / 'dataset.json', root / 'model.json'
            train.write_json(dataset_path, train.read_json(train.project_path(original['dataset_config'])))
            train.write_json(model_path, train.read_json(train.project_path(original['model_config'])))
            original.update(dataset_config=str(dataset_path), model_config=str(model_path))
            config_path.write_text(json.dumps(original), encoding='utf-8')
            work_dir = root / 'runs' / original['name']
            args = train.parse_args([str(config_path), '--epochs', '2', '--data-root', str(root / 'data'),
                                     '--hiera-checkpoint', str(root / 'weight.pt')])
            with patch('train.torch.cuda.is_available', return_value=True), \
                 patch('train.train', side_effect=KeyboardInterrupt('test interrupt')):
                with self.assertRaises(KeyboardInterrupt):
                    train.main(args)
                with self.assertRaisesRegex(FileExistsError, 'not empty'):
                    train.main(args)
            self.assertEqual((work_dir / f'source_{basename}').read_bytes(), config_path.read_bytes())
            snapshot = work_dir / basename
            effective = train.read_json(snapshot)
            self.assertEqual(effective['runner']['max_epochs'], 2)
            self.assertEqual(Path(effective['work_dir']), work_dir.resolve())
            self.assertEqual(effective['dataset_config']['data_root'], effective['data_root'])
            self.assertEqual(effective['model_config']['pretrained_checkpoint'], effective['hiera_checkpoint'])
            augmentation = effective['dataset_config']['loader']['train']
            self.assertEqual(augmentation['scale_factors'], [.75, 1., 1.25, 1.5])
            self.assertEqual(augmentation['cat_max_ratio'], .75)
            self.assertEqual(augmentation['crop_max_attempts'], 10)
            self.assertEqual(augmentation['rotate90_prob'], .25)
            self.assertEqual(augmentation['photometric'], dict(prob=.25, brightness_limit=.1, contrast_limit=.1))
            train.write_json(dataset_path, {'num_classes': 1})
            model_path.rename(root / 'relocated_model.json')
            test_cfg, _, _ = train.resolve_config(independent_test.parse_args([str(snapshot), 'best_mIoU.pth']))
            self.assertEqual(test_cfg, effective)
            replay_dir = str((root / 'replay').resolve())
            replay, _, _ = train.resolve_config(train.parse_args([str(snapshot), '--work-dir', replay_dir]))
            self.assertEqual(replay, dict(effective, work_dir=replay_dir))
            logs = list(work_dir.glob('*.log'))
            self.assertEqual(len(logs), 1)
            self.assertRegex(logs[0].name, r'^\d{8}_\d{6}\.log$')
            self.assertIn(' | ERROR | Training stopped before completion', logs[0].read_text(encoding='utf-8'))
            self.assertEqual(list(work_dir.glob('run_*')), [])
            summary = json.loads((work_dir/'logs'/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'interrupted')
            self.assertEqual(summary['progress']['epoch'], 0)
            self.assertIsNone(summary['last_checkpoint'])

    def test_prepared_data_directory_is_protected(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            output = data / 'experiment'
            args = train.parse_args([CONFIG, '--data-root', str(data), '--work-dir', str(output)])
            with patch('train.torch.cuda.is_available', return_value=True):
                with self.assertRaisesRegex(ValueError, 'outside the prepared dataset'):
                    train.main(args)
            self.assertFalse(output.exists())

    def test_cuda_is_required_before_claiming_an_output(self):
        with TemporaryDirectory() as directory:
            work_dir = Path(directory) / 'no_run'
            args = train.parse_args([CONFIG, '--work-dir', str(work_dir)])
            with patch('train.torch.cuda.is_available', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'requires CUDA'):
                    train.main(args)
            self.assertFalse(work_dir.exists())


if __name__ == '__main__':
    unittest.main()
