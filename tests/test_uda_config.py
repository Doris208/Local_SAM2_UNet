"""Static direction contract. These tests also run under python -S."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools.inspect_uda import main
from uda.config import BASES, DIRECTIONS, MODES, PROJECT, list_configs, load_config, plan


EXPECTED = {
    'A1': ('vaihingenIRRG2potsdamIRRG', 'vaihingen', 'irrg', 'potsdam', 'irrg'),
    'A2': ('potsdamIRRG2vaihingenIRRG', 'potsdam', 'irrg', 'vaihingen', 'irrg'),
    'A3': ('vaihingenIRRG2potsdamRGB', 'vaihingen', 'irrg', 'potsdam', 'rgb'),
    'A4': ('potsdamRGB2vaihingenIRRG', 'potsdam', 'rgb', 'vaihingen', 'irrg'),
    'C1': ('goji30IRRG2goji26IRRG', 'HN_30', 'irrg', 'ZN_26', 'irrg'),
    'C2': ('goji26IRRG2goji30IRRG', 'ZN_26', 'irrg', 'HN_30', 'irrg'),
    'C3': ('goji26IRRG2goji30RGB', 'ZN_26', 'irrg', 'HN_30', 'rgb'),
    'C4': ('goji26RGB2goji30RGB', 'ZN_26', 'rgb', 'HN_30', 'rgb'),
}


def filename(key):
    return 'configs/sam2_unet/' + EXPECTED[key][0] + '_sam2_unet.py'


class DirectionTests(unittest.TestCase):
    def test_list_and_sixteen_plans(self):
        output = StringIO()
        with redirect_stdout(output):
            main(['--list'])
        self.assertEqual(output.getvalue().splitlines(), [k + ' ' + filename(k) for k in EXPECTED])
        for key, (name, source, sv, target, tv) in EXPECTED.items():
            for mode in MODES:
                with self.subTest(task=key, mode=mode), redirect_stdout(StringIO()) as out:
                    main([filename(key), '--mode', mode, '--plan'])
                    info = json.loads(out.getvalue())
                    self.assertEqual((info['task_id'], info['name_dataset'], info['mode']), (key, name, mode))
                    for role, domain, view in [('source', source, sv), ('target', target, tv)]:
                        spec = info[role]
                        self.assertEqual((spec['domain'], spec['view']), (domain, view))
                        self.assertEqual(spec['channel_order'], ['NIR', 'Red', 'Green'] if view == 'irrg'
                                         else ['Red', 'Green', 'Blue'])
                        self.assertTrue(spec['root'].startswith('/root/shared-nvme/datasets/'))
                        self.assertNotIn('\\', spec['root'])
                    self.assertEqual(info['target']['active'], mode == 'ema')
                    self.assertTrue(info['work_dir'].endswith(f'/{name}/{name}_sam2_unet_{mode}/seed_2026'))

    def test_one_entry_no_data_or_other_configs(self):
        allowed = {PROJECT / filename('C3'), BASES / 'uda_goji.py'}
        accessed = []
        original = Path.read_text
        original_stat = Path.stat

        def read(path, **kwargs):
            self.assertIn(path.resolve(), allowed)
            accessed.append(path.resolve())
            return original(path, **kwargs)

        def guarded(path, *args, **kwargs):
            self.assertNotIn('shared-nvme', path.parts)
            return original_stat(path, *args, **kwargs)

        with patch.object(Path, 'read_text', read), patch.object(Path, 'stat', guarded), \
                patch.object(Path, 'glob', side_effect=AssertionError):
            task = load_config(PROJECT / filename('C3'))
            self.assertEqual(plan(task, datasets_root='D:\\local')['target']['root'], 'D:/local/mydataset/processed/30')
            self.assertEqual(plan(task, datasets_root='/shared-nvme/datasets')['source']['root'],
                             '/shared-nvme/datasets/mydataset/processed/26')
            self.assertEqual(plan(task)['target']['root'], '/root/shared-nvme/datasets/mydataset/processed/30')
        self.assertCountEqual(accessed, allowed)

    def test_outside_cwd_without_site_packages(self):
        output = subprocess.check_output([sys.executable, '-B', '-S', str(PROJECT / 'tools/inspect_uda.py'),
                                          filename('A1'), '--plan'], cwd=PROJECT / 'tests')
        self.assertEqual(json.loads(output)['task_id'], 'A1')

    def test_bad_literals_groups_views_and_names(self):
        entry = PROJECT / filename('A1')
        source = entry.read_text(encoding='utf-8')
        base = (BASES / 'uda_isprs.py').read_text(encoding='utf-8')
        for bad in [source.replace("'A1'", "'A9'"), source.replace("'A1'", "'C2'"),
                    source.replace("'irrg'", "'rgb'", 1), source.replace("'potsdam'", "'ZN_26'"),
                    source.replace("'potsdam'", "'vaihingen'"), source.replace('vaihingenIRRG2', 'bad'),
                    source.replace('../_base_/datasets/uda_isprs.py', entry.name),
                    source.replace('../_base_', '../../_base_'), source + "\ntask_id='A1'",
                    source.replace("'train':", "'train': {}, 'train':"), source + '\nimport torch',
                    source.replace("'A1'", "str('A1')")]:
            with self.subTest(config=bad), patch.object(Path, 'read_text', side_effect=[bad, base]):
                with self.assertRaises(ValueError):
                    load_config(entry)
        with patch.object(Path, 'read_text', side_effect=[source, base + "\n_base_ = ['uda_isprs.py']"]):
            with self.assertRaises(ValueError):
                load_config(entry)
        with patch.object(Path, 'read_text', side_effect=[source, base.replace('potsdam/processed', '../bad')]):
            with self.assertRaises(ValueError):
                load_config(entry)
        with self.assertRaises(ValueError):
            load_config(BASES / 'uda_isprs.py')

    def test_duplicate_task_and_direction(self):
        tasks = list_configs()
        for field in ('task_id', 'name_dataset'):
            bad = [dict(t) for t in tasks]
            bad[0][field] = bad[1][field]
            with patch('uda.config.load_config', side_effect=bad), self.assertRaises(ValueError):
                list_configs()
