"""03-A pure protocol tests. No dataset or model required."""

from io import BytesIO
from pathlib import Path
import random
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from datasets.rs_dataset import build_label_lookup
from datasets.rs_views import base_config, train_images, view_config
from tools import prepare_ngmseg as ng
from tools import prepare_potsdam as pots
from tools.prepare_rs_datasets import ADAPTERS, arguments, require_absent
from tools.prepare_vaihingen import colorize_labels, label_colors, patch_rows, window_starts
from tools.rs_preparation import check_geo


class PreparationTests(unittest.TestCase):
    def test_scope_and_no_overwrite(self):
        self.assertEqual(set(ADAPTERS), {'potsdam', 'ngmseg'})
        for mount in ('/shared-nvme/datasets', '/root/shared-nvme/datasets'):
            args = arguments(['--datasets-root', mount])
            self.assertEqual((args.mode, args.dataset), ('inspect', 'all'))
        with self.assertRaises(FileExistsError):
            require_absent(Path(__file__).parent)

    def test_potsdam_ids_and_unsafe_archives(self):
        self.assertEqual(pots.tile_number('labels/x/top_potsdam_2_10_label_noBoundary.TIFF'), (2, 10))
        self.assertEqual(pots.tile_number('top_potsdam_12_1_IRRG.tif'), (12, 1))
        with self.assertRaises(ValueError):
            pots.tile_number('2_10_4_5.tif')
        for names in [('../2_10.tif',), ('2_10.TIF', '2_10.tif'), ('a/2_10.tif', 'b/2_10.tiff')]:
            with ZipFile(BytesIO(), 'w') as z:
                for name in names:
                    z.writestr(name, b'x')
                with self.assertRaises(ValueError):
                    pots.index_zip(z, 'gt')

    def test_numeric_shuffle_and_shared_windows(self):
        cfg = base_config('potsdam')
        ids = [(i//10+1, i%10+1) for i in range(38)]
        before = random.getstate()
        assigned = pots.assign_tiles(reversed(ids), cfg)
        self.assertEqual(random.getstate(), before)
        random.Random(2026).shuffle(ids)
        self.assertEqual(list(map(len, assigned.values())), [23, 8, 7])
        self.assertEqual(sum(assigned.values(), []), [f'{r}_{c}' for r, c in ids])
        with self.assertRaises(ValueError):
            pots.assign_tiles(ids[:-1], cfg)
        self.assertEqual(window_starts(6000, 1024, 768), [0, 768, 1536, 2304, 3072, 3840, 4608, 4976])
        def rows(c):
            return list(patch_rows('2_10', 'test', 6000, 6000, c['clip_size'], c['stride_size'], '.tif', '.tif'))
        for v in ('irrg', 'rgb'):
            actual = rows(view_config(cfg, '.', v))
            self.assertEqual(actual, rows(base_config('vaihingen')))
            self.assertEqual(actual[-1]['filename'], 'area2_10_4976_4976_6000_6000.tif')
            self.assertEqual(len(actual), 64)
        self.assertEqual(cfg['loader'], base_config('vaihingen')['loader'])

    def test_tiff_and_world_coordinates_in_memory(self):
        pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format='TIFF')
        with ZipFile(BytesIO(), 'w') as z:
            z.writestr('ortho/top_potsdam_2_10_RGB.tif', buf.getvalue())
            z.writestr('ortho/top_potsdam_2_10_RGB.tfw', '1\n0\n0\n-1\n5\n7')
            index = pots.index_zip(z, 'rgb')
            result, geo = pots.read_tile(z, index, (2, 10), (3, 2))
            np.testing.assert_array_equal(result, pixels)
            self.assertEqual(geo['affine'], [1, 0, 0, -1, 5, 7])
            with self.assertRaisesRegex(ValueError, 'spatial metadata'):
                check_geo({'rgb': geo, 'irrg': {'affine': [1, 0, 0, -1, 5, 8]}}, '2_10')

    def test_complete_gt_exact_boundaries_and_shared_bands(self):
        cfg = base_config('potsdam')
        colors = label_colors(cfg['source_labels'])
        label = np.array([[0, 1, 5, 255], [2, 3, 4, 0]], dtype=np.uint8)
        rgb = colorize_labels(label, colors, 'test')
        np.testing.assert_array_equal(pots.encode_complete(rgb, colors, '2_10'), label)
        np.testing.assert_array_equal(rgb[0, 2:], [[255, 0, 0], [0, 0, 0]])
        self.assertEqual(pots.compare_bands(rgb, rgb[..., [2, 0, 1]], '2_10')['Green']['changed'], 0)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            pots.compare_bands(rgb, rgb, '2_10')
        rgb[1, 0] = 7
        with self.assertRaisesRegex(ValueError, r'2_10.*xy=\(0,1\)'):
            pots.encode_complete(rgb, colors, '2_10')

    def test_ngmseg_partition_conserves_all_keys(self):
        for area, ids, prefix in [('26', ['2', '20', '12'], '2_'), ('30', ['4', '42', '14'], '4_')]:
            train = {i+'_0_0_8_4' for i in ids}
            val = {'3_0_0_8_4'}
            self.assertEqual(base_config('ngmseg')['test_prefix'][area], prefix)
            result, scenes = ng.partition(train, val, prefix)
            self.assertEqual(scenes['test'], ids[:1])
            self.assertEqual(result['train'] | result['test'], train)
            self.assertFalse(result['train'] & result['test'])
            self.assertEqual(result['val'], val)
            with self.assertRaisesRegex(ValueError, 'scene conflict'):
                ng.partition(train, {prefix+'8_0_16_4'}, prefix)
            with self.assertRaisesRegex(ValueError, 'ndvi_dir.*missing'):
                ng.check_keys('ndvi_dir', result['test'], train)

    def test_ngmseg_modalities_and_coordinates(self):
        stem = '2_3_5_7_7'
        for relative in ('ann_dir/Train/'+stem+'_RGB.TIFF', 'ann_dir_rgb/train/'+stem+'.tif',
                         'ann_dir/train_vis/'+stem+'_vis.tif'):
            self.assertEqual(ng.classify(Path(relative)), ('train', 'ann_dir_rgb', stem, False))
        self.assertEqual(ng.classify(Path('rgb_dir/train/'+stem+'.tif.aux.xml')), ('train', 'rgb_dir', stem, True))
        rows, info = ng.scene_rows([stem, '2_5_5_9_7'], 'test', (4, 2), None)
        self.assertEqual((info['width'], info['height'], rows[1]['x1']), (6, 2, 2))
        self.assertEqual(base_config('ngmseg')['loader']['patch_stem_template'].format(**rows[0]), stem)
        with self.assertRaises(ValueError):
            ng.scene_rows([stem], 'test', (4, 2), (10, 10))

    def test_coverage_holes_and_overlap_conflict(self):
        band = ng.WindowBand(3, 3, 2, '2')
        part = {'ann_dir': np.array([[255, 1], [1, 1]], np.uint8)}
        total = band.add(0, 0, part, 'first')
        with self.assertRaisesRegex(ValueError, 'conflict'):
            band.add(1, 0, part, 'second')
        with self.assertRaisesRegex(ValueError, 'gap'):
            band.add(0, 1, part, 'third')
        for x, y in [(1, 0), (0, 1), (1, 1)]:
            total += band.add(x, y, {'ann_dir': np.ones((2, 2), np.uint8)}, 'overlap')
        band.finish()
        self.assertEqual((total.sum(), total[255]), (9, 1))

    def test_encoding_and_distinct_domain_semantics(self):
        counts = np.bincount([0, 1, 4, 255], minlength=256)
        both = {'raw', 'reduced'}
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            ng.decide_encoding(counts, both, 'auto')
        self.assertEqual(ng.decide_encoding(counts, {'reduced'}, 'auto'), 'reduced')
        counts[5] = 1
        self.assertEqual(ng.decide_encoding(counts, both, 'auto'), 'raw')
        with self.assertRaises(ValueError):
            ng.decide_encoding(counts, both, 'reduced')
        for name, area in [('potsdam', None), ('ngmseg', '26'), ('ngmseg', '30')]:
            for view in ('irrg', 'rgb'):
                cfg = view_config(base_config(name), '.', view, area=area, encoding='raw', size=(8, 4))
                self.assertEqual((cfg['input_channels'], cfg['num_classes'], cfg['ignore_index']), (3, 5, 255))
                self.assertEqual(cfg['channel_order'][0], 'NIR' if view == 'irrg' else 'Red')
                lut = build_label_lookup(cfg['source_labels'], cfg['loader']['label_remap'], 5, 255)
                self.assertEqual(cfg['classes'][0], 'goji' if area else 'impervious_surface')
                expected = [255, 0, 1, 2, 3, 4, 255] if area else [0, 1, 2, 3, 4, 255, 255]
                np.testing.assert_array_equal(lut[[0, 1, 2, 3, 4, 5, 255]], expected)
        reduced = view_config(base_config('ngmseg'), '.', 'rgb', area='26', encoding='reduced', size=(8, 4))
        self.assertEqual(reduced['loader']['label_remap'], {})
        self.assertEqual(reduced['source_labels']['classes'], reduced['classes'])

    def test_target_index_uses_only_image_names_and_headers(self):
        # No annotation paths, metadata, split or statistics in the supplied config.
        for domain, stem in [('ZN_26', '2_0_0_4_3'), ('HN_30', '2_0_0_4_3'), ('vaihingen', 'area10_0_0_4_3'),
                             ('potsdam', 'area2_10_0_0_4_3')]:
            cfg = dict(domain=domain, dataset_name=domain, img_dir='img_dir', image_suffix='.tif',
                       channel_order=['NIR', 'Red', 'Green'])
            image = Path('img_dir/train') / (stem+'.tif')
            with patch.object(Path, 'iterdir', return_value=[image]), patch.object(Path, 'is_file', return_value=True), \
                    patch.object(Image, 'open', return_value=Image.new('RGB', (4, 3))) as read:
                item, = train_images(cfg, Path('.'))
                read.assert_called_once_with(image)
            self.assertEqual(item['domain'], domain)
            self.assertEqual(set(item), {'dataset', 'domain', 'view', 'sample_id', 'image', 'tile_id',
                                         'source_window', 'width', 'height'})
