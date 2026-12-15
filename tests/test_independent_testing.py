import copy
from contextlib import redirect_stderr
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

import test as independent
from datasets import build_dataset
from train import evaluate_tiles, model_data_protocol, prepare_tile_loader, resolve_config
from utils.checkpoint import FORMAT_VERSION, load_checkpoint
from utils.losses import DeepSupervisionCE


CONFIG = 'configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json'


class IndependentTestTests(unittest.TestCase):
    def test_cli_and_output_protection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            experiment = root / 'trained'
            experiment.mkdir()
            checkpoint = experiment / 'best_mIoU.pth'
            checkpoint.write_bytes(b'existing file')
            args = independent.parse_args([CONFIG, str(checkpoint), '--eval', 'mIoU'])
            cfg, dataset_cfg, _ = resolve_config(args)
            self.assertEqual((args.eval, cfg['precision'], cfg['evaluation']['inference_mode']), ('mIoU', 'bf16', 'whole'))
            self.assertEqual((cfg['data']['val_batch_size'], dataset_cfg['num_classes']), (1, 5))
            self.assertEqual(independent.resolve_output_dir(None, checkpoint, cfg), experiment / 'preds')
            legacy = experiment / 'checkpoints' / 'best.pth'
            self.assertEqual(independent.resolve_output_dir(None, legacy, cfg), experiment / 'preds')
            with self.assertRaisesRegex(ValueError, 'separate Test output'):
                independent.resolve_output_dir(experiment, checkpoint, cfg)
            with self.assertRaisesRegex(ValueError, 'outside the prepared dataset'):
                independent.resolve_output_dir(Path(cfg['data_root']) / 'preds', checkpoint, cfg)
            output = experiment / 'preds'
            output.mkdir()
            previous = output / 'previous.log'
            previous.write_text('existing output', encoding='utf-8')
            with patch('test.torch.cuda.is_available', return_value=True), patch('test.run_test') as run:
                with self.assertRaisesRegex(FileExistsError, 'not empty'):
                    independent.main(args)
            run.assert_not_called()
            self.assertEqual(previous.read_text(encoding='utf-8'), 'existing output')
            self.assertEqual(checkpoint.read_bytes(), b'existing file')

    def test_failed_sample_leaves_failed_status_without_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = independent.parse_args([CONFIG, str(root / 'best_mIoU.pth'), '--show-dir', str(root / 'preds')])
            console = StringIO()
            with redirect_stderr(console), patch('test.torch.cuda.is_available', return_value=True), \
                 patch('test.run_test', side_effect=ValueError('uncovered original pixels')):
                with self.assertRaisesRegex(ValueError, 'uncovered original pixels'):
                    independent.main(args)
            summary = json.loads((args.show_dir / 'logs' / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual((summary['status'], summary['error']), ('failed', 'uncovered original pixels'))
            self.assertNotIn('test_tile_metrics', summary)
            self.assertFalse((args.show_dir / 'logs' / 'confusion_matrix.csv').exists())
            log_path, = args.show_dir.glob('*.log')
            self.assertIn(' | ERROR | Independent Test stopped before completion', log_path.read_text(encoding='utf-8'))
            self.assertIn(' | ERROR | Independent Test stopped before completion', console.getvalue())

    def test_checkpoint_identity_and_labeled_test_loader(self):
        args = independent.parse_args([CONFIG, 'best_mIoU.pth'])
        cfg, dataset_cfg, model_cfg = resolve_config(args)
        cfg['data'].update(num_workers=0, pin_memory=False)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_cfg.update(clip_size=[1, 1], split_tile_ids={'train': [1], 'val': [4], 'test': [8, 10]})
            (root / 'metadata').mkdir()
            (root / dataset_cfg['split_manifest']).write_text(json.dumps({'splits': dataset_cfg['split_tile_ids']}),
                                                             encoding='utf-8')
            rows = []
            for split, tile_ids in dataset_cfg['split_tile_ids'].items():
                for tile_id in tile_ids:
                    name = f'area{tile_id}_0_0_1_1.tif'
                    rows.append(dict(filename=name, label_filename=name, tile_id=tile_id, split=split,
                                     x1=0, y1=0, x2=1, y2=1, original_height=1, original_width=1,
                                     patch_height=1, patch_width=1))
                    if split == 'test':
                        for key, pixels in (('img_dir', np.zeros((1, 1, 3), dtype=np.uint8)),
                                            ('ann_dir', np.full((1, 1), 5, dtype=np.uint8))):
                            folder = root / dataset_cfg[key] / split
                            folder.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(pixels).save(folder / name)
            patch_path = root / 'metadata' / dataset_cfg['loader']['patch_metadata']
            with patch_path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            config_path = root / 'dataset.json'
            config_path.write_text(json.dumps(dataset_cfg), encoding='utf-8')
            dataset = build_dataset(config_path, split='test', data_root=root, with_labels=True)
            loader = prepare_tile_loader(cfg, dataset, torch.Generator())
            self.assertEqual([batch['meta']['tile_id'][0] for batch in loader], ['10', '8'])
            self.assertEqual(dataset[0]['label'].item(), 255)
            metadata = model_data_protocol(dataset_cfg, model_cfg, dataset)
            self.assertEqual(metadata['split_counts'], {'test': {'patches': 2, 'tiles': 2}})
            self.assertEqual(metadata['loader']['label_remap'], {'5': 255})
            self.assertEqual(metadata['source_labels']['classes'][-1], 'clutter')
            trained_metadata = dict(metadata, split_counts={'train': {'patches': 1, 'tiles': 1},
                                                            'val': {'patches': 1, 'tiles': 1}})
            payload = dict(format_version=FORMAT_VERSION, kind='best', metadata=trained_metadata, run_id='fixture',
                           model_state_dict={}, progress={'epoch': 42, 'best_epoch': 42, 'best_val_miou': .71123456,
                                                          'best_run_id': 'fixture'},
                           identity=dict(model_data=trained_metadata, **{key: cfg[key] for key in
                                         ('precision', 'loss', 'data', 'evaluation')}))
            path = root / 'best_mIoU.pth'
            torch.save(payload, path)
            checkpoint = load_checkpoint(path, 'best')
            details = independent.checkpoint_details(checkpoint, cfg, metadata)
            self.assertEqual((details['epoch'], details['best_val_miou']), (42, .71123456))
            for key in ('num_classes', 'palette', 'patch_metadata_sha256', 'split_manifest_sha256', 'loader', 'source_labels'):
                with self.subTest(protocol_key=key):
                    changed = copy.deepcopy(metadata)
                    changed[key] = None
                    with self.assertRaisesRegex(ValueError, key):
                        independent.checkpoint_details(checkpoint, cfg, changed)
            old_config = copy.deepcopy(dataset_cfg)
            old_config['loader']['train'] = dict(spatial_mode='random_crop', crop_size=[512, 512],
                                                 horizontal_flip_prob=.5, vertical_flip_prob=.5)
            old_five = build_dataset(old_config, split='test', data_root=root, with_labels=True)
            old_five_metadata = model_data_protocol(old_config, model_cfg, old_five)
            old_five_checkpoint = dict(checkpoint, metadata=old_five_metadata,
                                       identity=dict(checkpoint['identity'], model_data=old_five_metadata))
            self.assertEqual(independent.checkpoint_details(old_five_checkpoint, cfg, old_five_metadata), details)
            with self.assertRaisesRegex(ValueError, 'loader'):
                independent.checkpoint_details(old_five_checkpoint, cfg, metadata)
            old_config.update(old_config.pop('source_labels'), num_classes=6)
            old_config['loader'].pop('label_remap')
            old_dataset = build_dataset(old_config, split='test', data_root=root, with_labels=True)
            self.assertEqual(old_dataset[0]['label'].item(), 5)
            old_metadata = model_data_protocol(old_config, model_cfg, old_dataset)
            old_checkpoint = dict(checkpoint, metadata=old_metadata,
                                  identity=dict(checkpoint['identity'], model_data=old_metadata))
            self.assertEqual(independent.checkpoint_details(old_checkpoint, cfg, old_metadata), details)
            for saved, current in ((old_checkpoint, metadata), (checkpoint, old_metadata)):
                with self.assertRaisesRegex(ValueError, 'num_classes'):
                    independent.checkpoint_details(saved, cfg, current)

    def test_fused_crops_rgb_and_global_metrics_agree(self):
        cfg, dataset_cfg, _ = resolve_config(independent.parse_args([CONFIG, 'best_mIoU.pth']))
        colors = dict(enumerate(dataset_cfg['palette']))
        criterion = DeepSupervisionCE(len(colors), dataset_cfg['ignore_index'], cfg['loss']['head_weights'])

        def patch_batch(tile_id, width, x, stem, values):
            label = torch.tensor([[values]], dtype=torch.long)
            return dict(image=torch.empty((1, 3, 1, 3)), label=label,
                        meta=dict(tile_id=[tile_id], tile_shape=torch.tensor([[1, width]]), spatial_mode=['native'],
                                  window=torch.tensor([[x, 0, x + 3, 1]]), stem=[stem], filename=[stem + '.tif'],
                                  ignore_pixels=(label == criterion.ignore_index).sum().reshape(1)))

        def logit_heads(ids, strength):
            main = torch.zeros((1, len(colors), 1, 3))
            main[0, ids, 0, range(3)] = torch.tensor(strength, dtype=torch.float32)
            return main, main * .5, main * .25

        loader = [patch_batch('8', 4, 0, 'west', [0, 4, 255]), patch_batch('8', 4, 1, 'east', [4, 255, 1]),
                  patch_batch('9', 3, 0, 'single', [4, 0, 1])]
        heads = [logit_heads([0, 1, 4], [2, 1, 1]), logit_heads([4, 2, 1], [3, 3, 3]),
                 logit_heads([0, 0, 1], [2, 2, 2])]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (independent.RGB_DIR, independent.INDEX_DIR):
                (root / name).mkdir()
            tiles = []

            def save_tile(tile_id, shape, patches, prediction, metrics):
                independent.export_patches(prediction, patches, colors, root)
                tiles.append(dict(tile_id=tile_id, height=shape[0], width=shape[1], patches=len(patches),
                                  valid_pixels=metrics['valid_pixels'],
                                  **{key: metrics[key] for key in independent.DISPLAY_VAL_METRICS}))

            model = Mock(side_effect=AssertionError('Do not run a model forward in this test'))
            with patch('train.infer_logits', side_effect=heads), patch('train.autocast'), \
                 patch('train.torch.cuda.Event', return_value=Mock(**{'elapsed_time.return_value': 2.0})):
                progress = Mock()
                losses, patch_pixels, metrics, count = evaluate_tiles(model, loader, criterion, 'cpu', cfg,
                                                                      on_tile=save_tile, on_progress=progress)
            model.assert_not_called()
            self.assertEqual(progress.call_count, len(loader))
            self.assertEqual(progress.call_args.args[2], .002)
            self.assertEqual((count, patch_pixels, metrics['valid_pixels']), (2, 7, 6))
            self.assertAlmostEqual(losses['loss'], sum(losses[f'loss_{key}'] * weight for key, weight in
                                  zip(('main', 'aux1', 'aux2'), criterion.weights)))
            self.assertEqual(metrics['confusion_matrix'][4], [1, 0, 0, 0, 1])
            self.assertEqual(metrics['OA'], 5 / 6)
            self.assertIsNone(metrics['per_class'][2]['iou'])
            for stem, expected in {'west': [0, 4, 2], 'east': [4, 2, 1], 'single': [0, 0, 1]}.items():
                with Image.open(root / independent.INDEX_DIR / f'{stem}.tif') as image:
                    self.assertEqual((image.format, image.mode), ('TIFF', 'L'))
                    saved = np.array(image)
                np.testing.assert_array_equal(saved, [expected])
                with Image.open(root / independent.RGB_DIR / f'{stem}.png') as image:
                    self.assertEqual((image.format, image.mode), ('PNG', 'RGB'))
                    np.testing.assert_array_equal(np.array(image), np.array(dataset_cfg['palette'])[saved])
            self.assertEqual({path.name for path in root.iterdir()}, {'target_prediction', 'target_prediction_index'})
            independent.write_metrics(root, tuple(dataset_cfg['classes']), metrics, tiles)
            with (root / 'per_tile_metrics.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual([row['valid_pixels'] for row in csv.DictReader(stream)], ['3', '3'])
            with (root / 'confusion_matrix.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.reader(stream))
                self.assertEqual(rows[0], ['gt/pred', *dataset_cfg['classes']])
                self.assertEqual(rows[-1], ['car', '1', '0', '0', '0', '1'])


if __name__ == '__main__':
    unittest.main()
