import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets import RemoteSensingDataset, build_dataset
from datasets.transforms import SegmentationTransform


CONFIG = Path(__file__).resolve().parents[1] / 'configs/datasets/vaihingen.json'


class RemoteSensingDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.config.pop('split_manifest')
        self.config['loader'].pop('patch_metadata')
        self.config['loader'].pop('patch_stem_template')
        self.config['data_root'] = str(self.root)
        self.config['clip_size'] = [7, 3]
        self.config['loader']['train'] = dict(spatial_mode='random_crop', crop_size=[2, 3],
                                              horizontal_flip_prob=.5, vertical_flip_prob=.5)
        self.label = np.array([[0, 1, 2, 3, 4, 5, 255], [2, 3, 4, 5, 0, 1, 255],
                               [255, 0, 5, 4, 3, 2, 1]], dtype=np.uint8)
        yy, xx = np.indices(self.label.shape, dtype=np.uint8)
        self.image = np.stack((self.label, xx * 30, yy * 90), axis=-1)

    @property
    def supervision(self):
        return np.where(self.label == 5, 255, self.label)

    def write_pair(self, split, stem='patch', label_suffix='.tif'):
        img_dir, ann_dir = (self.root / self.config[key] / split for key in ('img_dir', 'ann_dir'))
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        image_path = img_dir / (stem + '.tif')
        label_path = ann_dir / (stem + label_suffix)
        Image.fromarray(self.image).save(image_path)
        Image.fromarray(self.label).save(label_path)
        return image_path, label_path

    def expected_image(self, pixels):
        norm = self.config['loader']['normalization']
        return ((pixels.astype(np.float64) / norm['pixel_scale'] - norm['mean']) / norm['std']).transpose(2, 0, 1)

    def test_merged_loader_verification(self):
        from tools.rs_preparation import verify_batch, verify_sample

        self.write_pair('val')
        self.config['export_rgb_gt'] = False
        dataset = RemoteSensingDataset(self.config, 'val')
        stats, _ = verify_sample(dataset[0], self.config, self.root)
        self.assertEqual(stats['ignore_pixels'], 6)
        self.assertEqual(verify_batch(dataset, 1, 0, 2026)['label_shape'], [1, 3, 7])
        images = RemoteSensingDataset(self.config, 'val', with_labels=False)
        self.assertNotIn('label_shape', verify_batch(images, 1, 0, 2026))

    def test_tiff_preserves_channel_order_normalization_and_integer_ids(self):
        self.write_pair('val')
        sample = RemoteSensingDataset(self.config, 'val')[0]
        self.assertEqual((sample['image'].dtype, sample['label'].dtype), (torch.float32, torch.int64))
        self.assertEqual((tuple(sample['image'].shape), tuple(sample['label'].shape)), ((3, 3, 7), (3, 7)))
        np.testing.assert_allclose(sample['image'].numpy(), self.expected_image(self.image), atol=1e-6)
        np.testing.assert_array_equal(sample['label'].numpy(), self.supervision)
        self.assertEqual(sample['label'].unique().tolist(), [0, 1, 2, 3, 4, 255])
        self.assertEqual(sample['meta']['ignore_pixels'], 6)
        self.assertFalse(sample['meta']['all_ignore'])

    def test_stem_pairs_mixed_suffixes_in_deterministic_order(self):
        self.config['image_suffix'] = '.tiff'
        self.config['label_suffix'] = '.png'
        for stem in ('zeta', 'alpha'):
            image_path, _ = self.write_pair('val', stem, label_suffix='.png')
            image_path.rename(image_path.with_suffix('.tiff'))
        dataset = RemoteSensingDataset(self.config, 'val')
        self.assertEqual(dataset.stems, ['alpha', 'zeta'])
        sample = dataset[0]
        self.assertEqual(sample['meta']['filename'], 'alpha.tiff')
        self.assertTrue(sample['meta']['label_path'].endswith('alpha.png'))
        np.testing.assert_array_equal(sample['label'].numpy(), self.supervision)

    def test_reports_missing_extra_and_missing_directory(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Data directory not found'):
            RemoteSensingDataset(self.config, 'test')
        _, label_path = self.write_pair('test')
        label_path.rename(label_path.with_name('orphan.tif'))
        with self.assertRaisesRegex(ValueError, "missing labels=\\['patch'\\], extra labels=\\['orphan'\\]"):
            RemoteSensingDataset(self.config, 'test')

    def test_reports_duplicate_stem_and_wrong_suffix(self):
        _, label_path = self.write_pair('val')
        other = label_path.with_suffix('.tiff')
        Image.fromarray(self.label).save(other)
        with self.assertRaisesRegex(ValueError, 'duplicate stem'):
            RemoteSensingDataset(self.config, 'val')
        label_path.unlink()
        with self.assertRaisesRegex(ValueError, 'expected suffix'):
            RemoteSensingDataset(self.config, 'val')

    def test_rejects_wrong_content_mode_and_shape(self):
        image_path, label_path = self.write_pair('val')
        dataset = RemoteSensingDataset(self.config, 'val')
        Image.fromarray(self.image).save(image_path, format='PNG')
        with self.assertRaisesRegex(ValueError, 'expected single-frame TIFF RGB'):
            dataset[0]
        Image.fromarray(self.image).save(image_path)
        Image.fromarray(self.image).save(label_path)
        with self.assertRaisesRegex(ValueError, 'expected single-frame TIFF L'):
            dataset[0]
        Image.fromarray(self.label[:2]).save(label_path)
        with self.assertRaisesRegex(ValueError, 'expected H/W'):
            dataset[0]

    def test_illegal_category_is_rejected_before_crop(self):
        self.label[0, 6] = 17
        _, label_path = self.write_pair('train')
        with self.assertRaisesRegex(ValueError, r'patch\.tif: illegal source class IDs \[17\]'):
            RemoteSensingDataset(self.config, 'train')[0]
        self.assertTrue(label_path.is_file())

    def test_all_ignore_crop_preserves_ignore_ids(self):
        self.label[:] = 5
        self.write_pair('train')
        sample = RemoteSensingDataset(self.config, 'train')[0]
        self.assertTrue(torch.all(sample['label'] == 255).item())
        self.assertTrue(sample['meta']['all_ignore'])
        self.assertEqual(sample['meta']['ignore_pixels'], 6)

    def test_crop_and_both_flips_share_pixels(self):
        self.write_pair('train')
        dataset = RemoteSensingDataset(self.config, 'train')
        with patch('datasets.transforms.random.randint', side_effect=[1, 1]), \
             patch('datasets.transforms.random.random', side_effect=[0.1, 0.2]):
            sample = dataset[0]
        self.assertEqual(sample['meta']['crop_bbox'].tolist(), [1, 1, 4, 3])
        self.assertEqual(sample['meta']['patch_shape'].tolist(), [3, 7])
        self.assertTrue(sample['meta']['horizontal_flip'] and sample['meta']['vertical_flip'])
        np.testing.assert_array_equal(sample['label'].numpy(), self.supervision[1:3, 1:4][::-1, ::-1])
        np.testing.assert_allclose(sample['image'].numpy(), self.expected_image(self.image[1:3, 1:4][::-1, ::-1]), atol=1e-6)

    def test_label_remap_rejects_undeclared_ids_and_preserves_ignore(self):
        for remap in ({'6': 255}, {'5': 5}, {'5': True}, {'5': 255, '255': 0}, {}):
            with self.subTest(remap=remap), self.assertRaisesRegex(ValueError, 'loader.label_remap'):
                self.config['loader']['label_remap'] = remap
                RemoteSensingDataset(self.config, 'val')

    def test_rejects_crop_larger_than_patch_and_random_evaluation(self):
        self.write_pair('train')
        self.config['loader']['train']['crop_size'] = [4, 3]
        with self.assertRaisesRegex(ValueError, 'crop .* exceeds image shape'):
            RemoteSensingDataset(self.config, 'train')[0]
        self.config['loader']['val']['horizontal_flip_prob'] = 0.5
        with self.assertRaisesRegex(ValueError, 'val transforms must be deterministic'):
            RemoteSensingDataset(self.config, 'val')

    def test_resize_uses_bilinear_image_nearest_mask_and_keeps_original(self):
        self.write_pair('val')
        self.config['loader']['val'].update(spatial_mode='resize', resize_size=[5, 4])
        sample = RemoteSensingDataset(self.config, 'val')[0]
        expected_image = np.array(Image.fromarray(self.image).resize((4, 5), Image.Resampling.BILINEAR))
        expected_mask = np.array(Image.fromarray(self.supervision).resize((4, 5), Image.Resampling.NEAREST))
        np.testing.assert_allclose(sample['image'].numpy(), self.expected_image(expected_image), atol=1e-6)
        np.testing.assert_array_equal(sample['label'].numpy(), expected_mask)
        np.testing.assert_array_equal(sample['original_label'].numpy(), self.supervision)
        self.assertEqual(sample['label'].dtype, torch.int64)

    def test_eval_and_default_collate_are_deterministic(self):
        for split in ('val', 'test'):
            with self.subTest(split=split):
                self.write_pair(split, 'a')
                self.write_pair(split, 'b')
                dataset = RemoteSensingDataset(self.config, split)
                self.assertTrue(torch.equal(dataset[0]['image'], dataset[0]['image']))
                self.assertTrue(torch.equal(dataset[0]['label'], dataset[0]['label']))
                np.testing.assert_array_equal(dataset[0]['label'].numpy(), self.supervision)
                batch = next(iter(DataLoader(dataset, batch_size=2)))
                self.assertEqual(tuple(batch['image'].shape), (2, 3, 3, 7))
                self.assertEqual(tuple(batch['label'].shape), (2, 3, 7))
                self.assertEqual(batch['meta']['filename'], ['a.tif', 'b.tif'])
                self.assertEqual(batch['meta']['input_shape'].tolist(), [[3, 7], [3, 7]])

    def test_image_only_collates_without_annotation_directories(self):
        folder = self.root / 'img_dir/test'
        folder.mkdir(parents=True)
        Image.fromarray(self.image).save(folder / 'patch.tif')
        dataset = RemoteSensingDataset(self.config, 'test', with_labels=False)
        batch = next(iter(DataLoader(dataset, batch_size=1)))
        self.assertNotIn('label', batch)
        self.assertNotIn('label_path', batch['meta'])
        self.assertEqual(tuple(batch['image'].shape), (1, 3, 3, 7))
        with self.assertRaisesRegex(ValueError, 'Train requires'):
            RemoteSensingDataset(self.config, 'train', with_labels=False)

    def test_json_root_override_uses_supplied_configuration(self):
        self.write_pair('val')
        self.config['data_root'] = str(self.root / 'unavailable')
        self.config['loader']['normalization'] = {'pixel_scale': 100.0, 'mean': [0, 0, 0], 'std': [1, 1, 1]}
        path = self.root / 'config.json'
        path.write_text(json.dumps(self.config), encoding='utf-8')
        dataset = build_dataset(path, split='val', data_root=self.root)
        self.assertEqual(dataset.data_root, self.root.resolve())
        np.testing.assert_allclose(dataset[0]['image'].numpy(), self.expected_image(self.image), atol=1e-6)
        inline = build_dataset(self.config, split='val', data_root=self.root)
        self.assertEqual(inline.stems, dataset.stems)
        torch.testing.assert_close(inline[0]['image'], dataset[0]['image'])
        torch.testing.assert_close(inline[0]['label'], dataset[0]['label'])

    def test_patch_metadata_preserves_original_window_and_detects_split_leakage(self):
        self.write_pair('val', 'north')
        meta = self.root / 'metadata'
        meta.mkdir()
        self.config['loader']['patch_metadata'] = 'patch_metadata.csv'
        self.config['split_manifest'] = 'metadata/split_manifest.json'
        manifest = {'train': ['other'], 'val': ['scene-7'], 'test': []}
        self.config['split_tile_ids'] = manifest
        (meta / 'split_manifest.json').write_text(json.dumps({'splits': manifest}), encoding='utf-8')
        row = dict(tile_id='scene-7', split='val', filename='north.tif', label_filename='north.tif',
                   x1=4, y1=5, x2=11, y2=8, original_width=20, original_height=15, patch_width=7, patch_height=3)
        second = dict(row, tile_id='other', split='train', filename='south.tif', label_filename='south.tif')

        def save_rows():
            with (meta / 'patch_metadata.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows([row, second])

        save_rows()
        sample = RemoteSensingDataset(self.config, 'val')[0]
        self.assertEqual(sample['meta']['tile_id'], 'scene-7')
        self.assertEqual(sample['meta']['window'].tolist(), [4, 5, 11, 8])
        self.assertEqual(sample['meta']['tile_shape'].tolist(), [15, 20])
        self.assertEqual(sample['meta']['crop_bbox'].tolist(), [0, 0, 7, 3])
        second['tile_id'] = 'scene-7'
        save_rows()
        with self.assertRaisesRegex(ValueError, 'multiple splits'):
            RemoteSensingDataset(self.config, 'val')


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        loader = json.loads(CONFIG.read_text(encoding='utf-8'))['loader']
        self.settings, self.normalization = loader['train'], loader['normalization']

    def transform(self, **settings):
        crop = dict(spatial_mode='random_crop', crop_size=[2, 2], **settings)
        return SegmentationTransform(crop, self.normalization, 'train', 255)

    def test_all_configured_scales_produce_fixed_input_and_valid_ids(self):
        labels = np.resize(np.array([0, 1, 2, 3, 4, 255], dtype=np.uint8), (1024, 1024))
        image = np.repeat(labels[..., None], 3, axis=-1)
        transform = SegmentationTransform(self.settings, self.normalization, 'train', 255)
        for scale in self.settings['scale_factors']:
            with self.subTest(scale=scale), patch('datasets.transforms.random.choice', return_value=scale):
                sample = transform(image, labels, 'fixture')
                self.assertEqual(tuple(sample['image'].shape), (3, 512, 512))
                self.assertEqual(tuple(sample['label'].shape), (512, 512))
                self.assertTrue(set(sample['label'].unique().tolist()) <= {0, 1, 2, 3, 4, 255})
                trace = sample['meta']['augmentation']
                self.assertEqual(trace['scaled_shape'].tolist(), [int(1024 * scale)] * 2)
                self.assertEqual(trace['pad_bottom_right'].tolist(), [0, 0])
                self.assertEqual(trace['crop_space'], 'scaled_padded_patch')

    def test_small_scaled_patch_pads_only_with_ignored_supervision(self):
        image = np.full((2, 2, 3), 20, dtype=np.uint8)
        labels = np.full((2, 2), 4, dtype=np.uint8)
        sample = self.transform(scale_factors=[.5])(image, labels, 'fixture')
        self.assertEqual(sample['meta']['augmentation']['pad_bottom_right'].tolist(), [1, 1])
        self.assertEqual(sample['meta']['ignore_pixels'], 3)
        self.assertEqual(sample['label'].tolist(), [[4, 255], [255, 255]])

    def test_smart_crop_accepts_exact_ratio_and_bounded_fallback(self):
        transform = self.transform(cat_max_ratio=.75, crop_max_attempts=3)
        labels = np.array([[0, 0, 1, 1, 255, 255], [0, 0, 1, 2, 255, 255]], dtype=np.uint8)
        image = np.zeros((2, 6, 3), dtype=np.uint8)
        for expected_x, expected_calls, all_ignore in ((2, 4, False), (2, 6, False), (4, 6, True)):
            with self.subTest(calls=expected_calls, all_ignore=all_ignore):
                candidate = labels.copy()
                if expected_calls == 6:
                    candidate[1, 3] = 1
                if all_ignore:
                    candidate[:] = 255
                with patch('datasets.transforms.random.randint', side_effect=[0, 0, 2, 0, 4, 0]) as randint:
                    sample = transform(image, candidate, 'fixture')
                self.assertEqual(randint.call_count, expected_calls)
                self.assertEqual(sample['meta']['crop_bbox'].tolist(), [expected_x, 0, expected_x + 2, 2])
                self.assertEqual(sample['meta']['all_ignore'], all_ignore)

    def test_flips_rotation_and_shared_band_photometry(self):
        labels = np.array([[0, 1], [2, 255]], dtype=np.uint8)
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3) * 20
        transform = self.transform(horizontal_flip_prob=1, vertical_flip_prob=1, rotate90_prob=1,
                                   photometric=dict(prob=1, contrast_limit=.1, brightness_limit=.1))
        with patch('datasets.transforms.random.randint', side_effect=[0, 0, 1]), \
             patch('datasets.transforms.random.uniform', side_effect=[1.1, .1]):
            sample = transform(image, labels, 'fixture')
        expected_label = np.rot90(labels[::-1, ::-1])
        geometric_image = np.rot90(image[::-1, ::-1])
        expected_image = np.rint(np.clip(1.1 * geometric_image.astype(np.float32) + 25.5, 0, 255)).astype(np.uint8)
        expected_pixels = (expected_image / 255 - self.normalization['mean']) / self.normalization['std']
        np.testing.assert_array_equal(sample['label'].numpy(), expected_label)
        np.testing.assert_allclose(sample['image'].numpy(), expected_pixels.transpose(2, 0, 1), atol=1e-6)
        self.assertTrue(sample['image'].is_contiguous() and sample['label'].is_contiguous())
        self.assertEqual(sample['meta']['augmentation']['rotation_degrees'], 90)

    def test_seed_reproducibility_and_legacy_rng_sequence(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        labels = np.arange(16, dtype=np.uint8).reshape(4, 4) % 5
        extended = self.transform(scale_factors=[.75, 1, 1.25, 1.5], cat_max_ratio=.75,
                                  horizontal_flip_prob=.5, vertical_flip_prob=.5, rotate90_prob=.25,
                                  photometric=dict(prob=.25, brightness_limit=.1, contrast_limit=.1))
        random.seed(2026)
        first = extended(image, labels, 'fixture')
        random.seed(2026)
        second = extended(image, labels, 'fixture')
        torch.testing.assert_close(first['image'], second['image'])
        torch.testing.assert_close(first['label'], second['label'])
        first_trace, second_trace = first['meta']['augmentation'], second['meta']['augmentation']
        for key, value in first_trace.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, second_trace[key])
            else:
                self.assertEqual(value, second_trace[key])

        legacy = self.transform(horizontal_flip_prob=.5, vertical_flip_prob=.5)
        expected_rng = random.Random(2026)
        x, y = expected_rng.randint(0, 2), expected_rng.randint(0, 2)
        horizontal, vertical = expected_rng.random() < .5, expected_rng.random() < .5
        random.seed(2026)
        sample = legacy(image, labels, 'fixture')
        self.assertEqual(random.getstate(), expected_rng.getstate())
        self.assertNotIn('augmentation', sample['meta'])
        self.assertEqual(sample['meta']['crop_bbox'].tolist(), [x, y, x + 2, y + 2])
        expected = labels[y:y + 2, x:x + 2][::(-1 if vertical else 1), ::(-1 if horizontal else 1)]
        np.testing.assert_array_equal(sample['label'].numpy(), expected)

    def test_invalid_augmentation_and_eval_settings_are_rejected(self):
        for settings in (dict(scale_factors=[float('inf')]), dict(scale_factors=[0]), dict(crop_max_attempts=0),
                         dict(cat_max_ratio=0), dict(rotate90_prob=1.1), dict(photometric={'contrast_limit': 1.1})):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.transform(**settings)
        with self.assertRaisesRegex(ValueError, 'square output size'):
            SegmentationTransform(dict(spatial_mode='random_crop', crop_size=[2, 3], rotate90_prob=.25),
                                  self.normalization, 'train', 255)
        for split in ('val', 'test'):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, 'must be deterministic'):
                SegmentationTransform(dict(spatial_mode='native', photometric={'prob': .25}),
                                      self.normalization, split, 255)


if __name__ == '__main__':
    unittest.main()
