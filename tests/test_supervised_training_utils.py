import copy
from io import StringIO
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import train
from utils.checkpoint import (FORMAT_VERSION, best_payload, capture_rng, inherit_best, is_better,
                              load_checkpoint, restore_rng, save_checkpoint, validate_resume)
from utils.inference import TileAccumulator, check_hiera_size, infer_logits, slide_windows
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
        batch = {'image': torch.empty(1, 3, 2, 2), 'label': torch.full((1, 2, 2), 255),
                 'meta': {'ignore_pixels': torch.tensor([4])}}
        cfg = {'runner': {'max_epochs': 1}, 'logging': {'interval': 20}, 'precision': 'fp32',
               'data': {'pin_memory': False}}
        progress = {'global_iter': 0, 'train_time_s': 0., 'optimizer_updates': 0}
        with patch('train.torch.cuda.synchronize'), \
             patch('train.cuda_memory', return_value={'peak_allocated_mib': 0, 'peak_reserved_mib': 0}):
            with self.assertRaisesRegex(RuntimeError, 'without optimizer updates'):
                train.train_epoch(model, [batch], optimizer, None, criterion, 'cpu', 1, cfg, Mock(), steps, progress)
        record = json.loads(steps.getvalue())
        self.assertEqual(record['window_skips'], {'all_ignore': 1, 'fp16_overflow': 0})
        self.assertEqual(record['valid_pixels'], 0)
        self.assertIsNone(record['loss'])
        model.assert_not_called()
        self.assertEqual(optimizer.mock_calls, [])


class MetricsAndFusionTests(unittest.TestCase):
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
    def test_config_cli_overrides_and_protocol_rejections(self):
        args = train.parse_args([CONFIG, '--epochs', '2', '--lr', '.002', '--batch-size', '3', '--num-workers', '0',
                                 '--precision', 'fp16', '--seed', '12', '--data-root', 'data/x',
                                 '--hiera-checkpoint', 'weights/new.pt'])
        cfg, dataset, model = train.resolve_config(args)
        self.assertEqual((cfg['runner']['max_epochs'], cfg['optimizer']['lr'], cfg['precision'], cfg['seed']), (2, .002, 'fp16', 12))
        self.assertEqual((cfg['data']['train_batch_size'], cfg['data']['val_batch_size'], cfg['data']['num_workers']), (3, 1, 0))
        self.assertEqual(cfg['data_root'], str(train.PROJECT_ROOT / 'data/x'))
        self.assertEqual(cfg['hiera_checkpoint'], str(train.PROJECT_ROOT / 'weights/new.pt'))
        self.assertEqual(dataset['num_classes'], 6)
        self.assertEqual(model['sam2_model_config'], 'sam2_hiera_l.yaml')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            cfg = train.read_json(train.PROJECT_ROOT / CONFIG)
            cfg['data']['typo'] = 1
            path.write_text(json.dumps(cfg), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unknown keys.*typo'):
                train.resolve_config(train.parse_args([str(path)]))

    def payload(self, epoch, best_epoch, run='parent', origin='parent'):
        return dict(format_version=FORMAT_VERSION, kind='last', run_id=run, identity={'precision': 'fp32'},
                    metadata={}, model_state_dict={'head.weight': torch.tensor([epoch])}, optimizer={},
                    scheduler={'last_epoch': epoch, 'T_max': 4}, scaler=None, rng={}, experiment_config={},
                    progress=dict(epoch=epoch, global_iter=3*epoch, optimizer_updates=2*epoch,
                                  best_epoch=best_epoch, best_val_miou=.5, best_run_id=origin, train_time_s=1.))

    def test_resume_protocol_and_inherited_best_survive_new_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, best = root/'old'/'last.pth', root/'old'/'best.pth'
            destination = root/'new'/'best.pth'
            last = self.payload(epoch=2, best_epoch=1, run='child')
            save_checkpoint(source, last)
            save_checkpoint(best, best_payload(self.payload(epoch=1, best_epoch=1)))
            restored = load_checkpoint(source, 'last')
            validate_resume(restored, last['identity'], 4, 3, 'fp32')
            inherit_best(restored, source, destination)
            self.assertEqual(load_checkpoint(destination, 'best')['model_state_dict']['head.weight'].item(), 1)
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
            source, destination = root/'old'/'last.pth', root/'new'/'best.pth'
            last = self.payload(epoch=2, best_epoch=2)
            save_checkpoint(source, last)
            inherit_best(load_checkpoint(source, 'last'), source, destination)
            self.assertEqual(load_checkpoint(destination, 'best')['model_state_dict']['head.weight'].item(), 2)
            with patch('utils.checkpoint.shutil.disk_usage', return_value=Mock(free=0)):
                with self.assertRaisesRegex(OSError, 'free bytes'):
                    save_checkpoint(source, self.payload(epoch=3, best_epoch=2))
            self.assertEqual(load_checkpoint(source, 'last')['progress']['epoch'], 2)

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
            work_dir = Path(directory) / 'new_run'
            args = train.parse_args([CONFIG, '--work-dir', str(work_dir)])
            with patch('train.torch.cuda.is_available', return_value=True), \
                 patch('train.train', side_effect=KeyboardInterrupt('test interrupt')):
                with self.assertRaises(KeyboardInterrupt):
                    train.main(args)
                with self.assertRaisesRegex(FileExistsError, 'not empty'):
                    train.main(args)
            summary = json.loads((work_dir/'logs'/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'interrupted')
            self.assertEqual(summary['progress']['epoch'], 0)
            self.assertIsNone(summary['last_checkpoint'])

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
