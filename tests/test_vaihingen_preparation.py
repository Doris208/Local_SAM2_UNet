import json
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image

from tools.prepare_vaihingen import (
    CONFIG_PATH, build_split_manifest, colorize_labels, encode_labels, export_existing_rgb_gt,
    index_archive, label_colors, match_archives, parse_tile_id, patch_rows, prepare, process_tile,
    read_patch, read_rgb_raster, validate_split_manifest, window_starts,
)


OFFICIAL_COLORS = {
    0: (255, 255, 255), 1: (0, 0, 255), 2: (0, 255, 255), 3: (0, 255, 0),
    4: (255, 255, 0), 5: (255, 0, 0), 255: (0, 0, 0),
}
SPLIT_COUNTS = {'train': 20, 'val': 7, 'test': 6}


class VaihingenPreparationTests(unittest.TestCase):
    def test_area_id_parsing(self):
        self.assertEqual(parse_tile_id('top/top_mosaic_09cm_area17.tif'), 17)
        self.assertEqual(parse_tile_id(r'wrapper\TOP\mosaic-AREA_009_COMPLETE.TIFF'), 9)
        self.assertEqual(parse_tile_id('top_mosaic_09cm_area29.tif'), 29)
        for name in ('area1/top.tif', 'myarea1.tif', 'area9aux.tif', 'area9_area29.tif'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'exactly one area ID'):
                parse_tile_id(name)

    def test_image_index_selects_top_over_other_tiffs(self):
        with ZipFile(BytesIO(), 'w') as archive:
            archive.writestr('wrapper/TOP/top_mosaic_area9.tiff', b'')
            archive.writestr('dsm/dsm_matching_area9.tif', b'')
            archive.writestr('gts_for_participants/top_mosaic_area9.tif', b'')
            index, inventory = index_archive(archive, images=True)
        self.assertEqual([entry.filename for entry in index[9]], ['wrapper/TOP/top_mosaic_area9.tiff'])
        self.assertEqual(inventory['selected_raster_count'], 1)

    def test_pairing_error_lists_missing_labels_images_and_duplicates(self):
        with ZipFile(BytesIO(), 'w') as images, ZipFile(BytesIO(), 'w') as labels:
            for tile_id in (1, 2):
                images.writestr(f'top/top_mosaic_area{tile_id}.tif', b'')
            for name in ('area2.tif', 'area2_second.tif', 'area3.tif'):
                labels.writestr(name, b'')
            with self.assertRaises(ValueError) as error:
                match_archives(images, labels, expected_count=33)
        message = str(error.exception)
        self.assertIn('missing_label_tile_ids": [\n    1', message)
        self.assertIn('missing_image_tile_ids": [\n    3', message)
        self.assertIn('area2_second.tif', message)

    def test_maps_official_colors_and_preserves_clutter(self):
        rgb = np.array([list(OFFICIAL_COLORS.values())], dtype=np.uint8)
        mask = encode_labels(rgb, OFFICIAL_COLORS, 'area1')
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask, [[0, 1, 2, 3, 4, 5, 255]])

    def test_unknown_colors_report_exact_rgb_and_count(self):
        # (3, 253, 0) collides with official green under the old 2R + 3G + 4B formula.
        rgb = np.array([[(3, 253, 0), (3, 253, 0), (1, 2, 3), (0, 255, 0)]], dtype=np.uint8)
        with self.assertRaises(ValueError) as error:
            encode_labels(rgb, OFFICIAL_COLORS, 'area9')
        self.assertIn('area9: unknown RGB colors', str(error.exception))
        self.assertIn('(3, 253, 0): 2', str(error.exception))
        self.assertIn('(1, 2, 3): 1', str(error.exception))

    def test_window_starts_align_last_window_without_duplicates(self):
        self.assertEqual(window_starts(1024, 1024, 768), [0])
        self.assertEqual(window_starts(2560, 1024, 768), [0, 768, 1536])
        self.assertEqual(window_starts(2561, 1024, 768), [0, 768, 1536, 1537])
        with self.assertRaisesRegex(ValueError, 'smaller than clip size'):
            window_starts(1023, 1024, 768)
        with self.assertRaisesRegex(ValueError, 'Stride'):
            window_starts(12, 4, 5)

    def test_patch_windows_cover_non_square_tile(self):
        height, width = 9, 11
        rows = list(patch_rows(4, 'val', width, height, (5, 4), 3, '.png', '.png'))
        coverage = np.zeros((height, width), dtype=bool)
        for row in rows:
            x1, y1, x2, y2 = (row[key] for key in ('x1', 'y1', 'x2', 'y2'))
            self.assertTrue(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
            self.assertEqual((x2 - x1, y2 - y1), (5, 4))
            coverage[y1:y2, x1:x2] = True
        self.assertTrue(coverage.all())
        self.assertEqual(rows[-1]['filename'], 'area4_6_5_11_9.png')
        self.assertEqual({row['position_type'] for row in rows}, {'corner', 'edge', 'middle'})

    def test_filenames_are_unique_across_windows_and_tiles(self):
        filenames = [row['filename'] for tile_id in (9, 29)
                     for row in patch_rows(tile_id, 'train', 12, 9, (4, 4), 3, '.png', '.png')]
        self.assertEqual(len(filenames), len(set(filenames)))

    def test_fixed_split_reuses_config_and_rejects_reassigned_manifest(self):
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        groups = config['split_tile_ids']
        ids = sorted(sum(groups.values(), []), reverse=True)
        manifest = build_split_manifest(ids, config, None)
        self.assertEqual(manifest['splits'], groups)
        self.assertEqual({split: len(group) for split, group in manifest['splits'].items()}, SPLIT_COUNTS)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'split_manifest.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            self.assertEqual(build_split_manifest(ids, config, path), manifest)
            changed = json.loads(path.read_text(encoding='utf-8'))
            train, val = (changed['splits'][name] for name in ('train', 'val'))
            train[0], val[0] = val[0], train[0]
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the fixed Vaihingen tile assignments'):
                build_split_manifest(ids, config, path)

    def test_saved_manifest_is_authoritative_and_rejects_overlap(self):
        ids = list(range(1, 34))
        groups = {'train': ids[:20], 'val': ids[20:27], 'test': ids[27:]}
        manifest = {'dataset_name': 'vaihingen', 'split_seed': 2026, 'splits': groups}
        self.assertEqual(validate_split_manifest(manifest, ids, SPLIT_COUNTS, 2026), groups)
        groups['test'][0] = groups['val'][0]
        with self.assertRaisesRegex(ValueError, 'each matched tile exactly once'):
            validate_split_manifest(manifest, ids, SPLIT_COUNTS, 2026)

    def test_tile_preserves_tiff_png_and_mixed_input_formats(self):
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        label_rgb = np.array([list(OFFICIAL_COLORS.values())] * 3, dtype=np.uint8)
        image = np.arange(3 * 7 * 3, dtype=np.uint8).reshape(label_rgb.shape)
        expected_labels = np.array([list(OFFICIAL_COLORS)] * 3, dtype=np.uint8)
        args = SimpleNamespace(clip_size=(7, 3), stride_size=3)
        for image_suffix, image_format, label_suffix, label_format in (
            ('.tif', 'TIFF', '.tif', 'TIFF'),
            ('.png', 'PNG', '.png', 'PNG'),
            ('.tiff', 'TIFF', '.png', 'PNG'),
            ('.png', 'PNG', '.tiff', 'TIFF'),
        ):
            with self.subTest(image=image_suffix, label=label_suffix), TemporaryDirectory() as directory:
                output = Path(directory)
                with ZipFile(BytesIO(), 'w') as images, ZipFile(BytesIO(), 'w') as labels:
                    for archive, name, pixels, fmt in (
                        (images, f'top/top_mosaic_area1{image_suffix}', image, image_format),
                        (labels, f'area1{label_suffix}', label_rgb, label_format),
                    ):
                        stream = BytesIO()
                        Image.fromarray(pixels).save(stream, format=fmt)
                        archive.writestr(name, stream.getvalue())
                    pairs, _ = match_archives(images, labels, expected_count=1)
                    for folder in (config['img_dir'], config['ann_dir']):
                        (output / folder / 'train').mkdir(parents=True)
                    tile, patches, _, _ = process_tile(images, labels, pairs[1], 1, 'train', config,
                                                       args, OFFICIAL_COLORS, output, preview=False)
                self.assertEqual((tile['image_suffix'], tile['label_suffix']), (image_suffix, label_suffix))
                patch, = patches
                img_path = output / config['img_dir'] / 'train' / patch['filename']
                gt_path = output / config['ann_dir'] / 'train' / patch['label_filename']
                self.assertEqual((img_path.suffix, gt_path.suffix), (image_suffix, label_suffix))
                self.assertEqual(img_path.stem, gt_path.stem)
                for path, fmt, mode, expected in ((img_path, image_format, 'RGB', image),
                                                  (gt_path, label_format, 'L', expected_labels)):
                    with closing(Image.open(path)) as saved:
                        self.assertEqual((saved.format, saved.mode, saved.size), (fmt, mode, (7, 3)))
                        self.assertEqual(np.asarray(saved).dtype, np.uint8)
                        np.testing.assert_array_equal(np.asarray(saved), expected)

    def test_read_rejects_png_renamed_as_tiff(self):
        stream = BytesIO()
        Image.new('RGB', (1, 1)).save(stream, format='PNG')
        with ZipFile(BytesIO(), 'w') as archive:
            archive.writestr('area1.tif', stream.getvalue())
            with self.assertRaisesRegex(ValueError, 'expected TIFF, got PNG'):
                read_rgb_raster(archive, archive.getinfo('area1.tif'))

    def test_colorization_uses_official_rgb_for_every_class_and_rejects_unknown_ids(self):
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        colors = label_colors(config['source_labels'])
        indices = np.array([list(OFFICIAL_COLORS)], dtype=np.uint8)
        rgb = colorize_labels(indices, colors, 'patch')
        np.testing.assert_array_equal(rgb, [list(OFFICIAL_COLORS.values())])
        np.testing.assert_array_equal(encode_labels(rgb, colors, 'patch'), indices)
        self.assertNotIn(5, label_colors(config))
        with self.assertRaisesRegex(ValueError, 'unexpected class IDs'):
            colorize_labels(np.array([[6, 254]], dtype=np.uint8), colors, 'patch')

    def test_full_prepare_and_existing_rgb_export(self):
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        config['split_counts'] = {'train': 1, 'val': 1, 'test': 1}
        config['split_tile_ids'] = {'train': [1], 'val': [2], 'test': [3]}
        size = (7, 2)
        rgb = np.array([list(OFFICIAL_COLORS.values())] * 2, dtype=np.uint8)
        args = SimpleNamespace(clip_size=size, stride_size=2, seed=2026, split_manifest=None)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with ZipFile(BytesIO(), 'w') as images, ZipFile(BytesIO(), 'w') as labels:
                for tile, fmt, suffix in ((1, 'TIFF', '.tif'), (2, 'PNG', '.png'), (3, 'TIFF', '.tiff')):
                    stream = BytesIO()
                    Image.fromarray(rgb).save(stream, format=fmt)
                    images.writestr(f'top/top_mosaic_area{tile}{suffix}', stream.getvalue())
                    labels.writestr(f'area{tile}{suffix}', stream.getvalue())
                pairs, inventory = match_archives(images, labels, expected_count=3)
                summary = prepare(images, labels, pairs, inventory, config, args, output, perf_counter())

            self.assertEqual(summary['num_classes'], 6)
            self.assertEqual(summary['classes'][-1], 'clutter')
            rgb_root = output / config['ann_dir_rgb']
            train = rgb_root / 'train' / 'area1_0_0_7_2.tif'
            val = rgb_root / 'val' / 'area2_0_0_7_2.png'
            test = rgb_root / 'test' / 'area3_0_0_7_2.tiff'
            for path in (train, val, test):
                np.testing.assert_array_equal(read_patch(path, 'RGB', size), rgb)
            summary_path = output / config['metadata_dir'] / 'dataset_summary.json'
            prior_summary = summary_path.read_bytes()
            prior_timestamp = train.stat().st_mtime_ns
            val.unlink()
            self.assertEqual(export_existing_rgb_gt(output, config), summary['rgb_gt'])
            self.assertEqual(train.stat().st_mtime_ns, prior_timestamp)
            self.assertEqual(summary_path.read_bytes(), prior_summary)
            np.testing.assert_array_equal(read_patch(val, 'RGB', size), rgb)

            Image.new('RGB', size, 'black').save(test)
            incorrect = test.read_bytes()
            with self.assertRaisesRegex(ValueError, 'RGB GT round trip differs from the index GT'):
                export_existing_rgb_gt(output, config)
            self.assertEqual(test.read_bytes(), incorrect)


if __name__ == '__main__':
    unittest.main()
