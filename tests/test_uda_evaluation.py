"""Static CLI, independent evidence and split isolation without torch."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from test_uda_config import EXPECTED, filename
from uda import checkpoint as ck, evaluation as ev
from uda.config import PROJECT, load_config, plan
from uda.protocol import SOURCE_FIELDS, check_best, decode, metrics, read, safe_output
from uda.train_config import parser, resolve

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from uda.exports import assemble
    from utils.inference import TileAccumulator


def student(tid, mode):
    task, info = resolve(parser().parse_args([filename(tid), '--mode', mode]))
    spec = info['source']
    base = read(PROJECT/'configs/datasets'/(spec['dataset']+'.json'))
    p = {k: base[k] for k in ('dataset_name', 'classes', 'palette', 'num_classes', 'ignore_index', 'ignore_color',
                                'source_labels', 'loader', 'stride_size')}
    p.update(domain=spec['domain'], view=spec['view'], clip_size=[32, 32], channel_order=spec['channel_order'])
    src = {k: info[k] for k in SOURCE_FIELDS}
    src.update(protocol=p, train_samples=5, val_samples=2, initialization_sha256='a'*64,
               input=dict(policy=dict(p, reduce_zero_label=False), seed=info['seed'], workers=4,
                          batch_size=4, spatial_sha256='b'*64))
    state = dict(format=ck.FORMATS[mode], version=1, kind='best', run_id='r', source_identity=src,
                 model_state_dict={'structure': None}, best=ck.best_record(500, .5, 'r'),
                 initialization=dict(path='original', sha256='a'*64))
    if mode == 'ema':
        target = dict(domain=info['target']['domain'], view=info['target']['view'], batch_size=4,
                      records_sha256='c'*64, normalization=task['normalization'], geometry=task['target_geometry'],
                      photo=task['target_photometric'])
        a = dict(method=mode, task_id=tid, direction=info['name_dataset'], group=info['group'],
                 source=task['data']['train']['source'], target=target, classes=p['classes'], target_size=7,
                 recipe=info['ema'], inference_role='student')
        state.update(mode=mode, adaptation_identity=a, run_purpose='train', inference_role='student')
    return state, info, task


class CliTests(unittest.TestCase):
    def test_locked_digest_before_model_or_split(self):
        task = load_config(filename('A1'))
        name = 'A1/ema/seed_2026'
        lock = dict(matrix=dict(evaluations={name: name}, training={name: dict(settings=plan(task, 'ema'))},
                                datasets_root=task['datasets_root']),
                    runs={name: dict(run_dir='absent', sha256='different')})
        with patch.object(ev, 'load_lock', return_value=lock), patch.object(ck, 'load_file', side_effect=AssertionError), \
                patch.object(ev, 'selected_data', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'digest'):
            ev.main([filename('A1'), filename('A1'), '--mode', 'ema', '--split', 'target_test',
                     '--manifest', 'absent/protocol.lock.json'])

    def test_all_32_plans_without_mount_or_weights(self):
        roots = set()
        original = Path.stat
        def guard(path, *args, **kw):
            if 'absent' in path.parts:
                raise AssertionError('Unexpected access to mount')
            return original(path, *args, **kw)
        with patch.object(Path, 'stat', guard), patch.object(Path, 'mkdir', side_effect=AssertionError), \
                patch.object(ck, 'load_file', side_effect=AssertionError), patch.object(ev, 'load_lock', side_effect=AssertionError):
            for tid, (direction, src, sv, dst, tv) in EXPECTED.items():
                for mode in ('source_only', 'ema'):
                    for split in ('source_val', 'target_test'):
                        with redirect_stdout(StringIO()) as out:
                            ev.main([filename(tid), '--split', split, '--mode', mode, '--plan', '--datasets-root', '/absent'])
                        p = decode(out.getvalue())
                        self.assertFalse(p['runtime_checked'])
                        self.assertEqual((p['mode'], p['split']), (mode, split))
                        self.assertEqual((p['selected']['domain'], p['selected']['view']),
                                         (src, sv) if split == 'source_val' else (dst, tv))
                        self.assertIn(direction, p['output'])
                        self.assertNotIn('\\', p['output'])
                        roots.add(p['output'])
        self.assertEqual(len(roots), 32)

    def test_early_rejection(self):
        base = [filename('A1'), '--mode', 'ema']
        for args in (['--split', 'target_test'], ['--split', 'source_val', '--manifest', 'x'],
                     ['--split', 'source_val', '--run-dir', 'r', 'b'], ['--split', 'target_test', '--audit-source'],
                     ['--split', 'source_val', '--plan', '--show-dir', '/root/shared-nvme/datasets/x']):
            with patch.object(ev, 'selected_data', side_effect=AssertionError), self.assertRaises(ValueError):
                ev.main(base+args)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            ev.main(base+['--mode', 'teacher', '--split', 'target_test'])
        with patch.object(ev, 'selected_data', side_effect=AssertionError), self.assertRaises(FileNotFoundError):
            ev.main(base+['--split', 'target_test', '--manifest', 'absent/protocol.lock.json'])

    def test_single_split_and_reused_direction(self):
        task = load_config(filename('A3'))
        info = plan(task, 'source_only')
        for name, role, split, view in [('source_val', 'source', 'val', 'irrg'), ('target_test', 'target', 'test', 'rgb')]:
            cfg = read(PROJECT/'configs/datasets'/(info[role]['dataset']+'.json'))
            factory, resolver = Mock(), Mock(return_value=cfg)
            ev.selected_data(task, info, name, factory, resolver)
            resolver.assert_called_once_with(task, info, role)
            factory.assert_called_once_with(cfg, split=split, data_root=Path(info[role]['root']), with_labels=True)
            self.assertEqual(info[role]['view'], view)
            cfg['palette'].reverse()
            with self.assertRaisesRegex(ValueError, 'palette'):
                ev.selected_data(task, info, name, factory, resolver)
            self.assertEqual(factory.call_count, 1)
        self.assertFalse(info['target']['active'])

    def test_protected_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in (root/'data', root/'data/eval', root/'x/../data'):
                with self.assertRaises(ValueError):
                    safe_output(p, root/'data')
            (root/'.sam2unet-run').touch()
            with self.assertRaises(ValueError):
                safe_output(root/'out')


class BestTests(unittest.TestCase):
    def test_all_best_and_legacy(self):
        for tid in EXPECTED:
            for mode in ('source_only', 'ema'):
                best, info, task = student(tid, mode)
                check_best(best, info, task)
                if mode == 'source_only':
                    self.assertNotIn('run_purpose', best)
                with self.assertRaises(ValueError):
                    check_best(dict(best, kind='latest'), info, task)
        a1 = student('A1', 'source_only')[0]
        check_best(a1, *student('A3', 'source_only')[1:])
        with self.assertRaises(ValueError):
            check_best(a1, *student('C2', 'source_only')[1:])

    def test_ema_mismatch_or_diagnostic(self):
        b, info, task = student('A1', 'ema')
        check_best(dict(b, run_purpose='smoke'), info, task)
        for value in ('probe', 'smoke'):
            with self.assertRaises(ValueError):
                check_best(dict(b, run_purpose=value), info, task, {'purpose': 'train'})
        with self.assertRaises(ValueError):
            check_best(dict(b, run_purpose='probe'), info, task)
        with self.assertRaises(ValueError):
            check_best(b, *student('A3', 'ema')[1:])
        for k, v in [('view', 'rgb'), ('classes', list(reversed(info['classes']))), ('ignore_index', 0)]:
            other = deepcopy(b)
            other['source_identity']['protocol'][k] = v
            with self.assertRaises(ValueError):
                check_best(other, info, task)

    def test_replay_counts(self):
        m = dict(mIoU=.4, valid_pixels=2, confusion_matrix=[[2]])
        log = dict(val_tile_mIoU=.4, val_tiles=1, val_tile_valid_pixels=2, metrics=m, iter=50)
        self.assertTrue(ev.validate_replay(log, 1, m)['confusion_exact'])
        with self.assertRaises(ValueError):
            ev.validate_replay(log, 2, m)

    def test_global_metrics_and_missing_classes(self):
        matrix = [[0]*5 for _ in range(5)]
        matrix[0][:2] = [1, 1]
        matrix[1][1] = 1
        classes = ['goji', 'vegetation', 'building', 'water', 'road']
        m = metrics(matrix, classes, 'ngmseg')
        self.assertEqual((m['valid_pixels'], m['OA'], m['mIoU'], m['mF1']), (3, 2/3, .5, 2/3))
        self.assertEqual(m['Veg_mIoU'], .5)
        self.assertIsNone(m['NonVeg_mIoU'])
        self.assertEqual(m['included_count']['mIoU'], 2)
        matrix[0][3] = 1
        self.assertEqual(metrics(matrix, classes, 'ngmseg')['per_class'][3]['iou'], 0.)
        for bad in ([[0]*5]*5, [[-1]*5]*5, [[1]*4]*5):
            with self.assertRaises(ValueError):
                metrics(bad, classes, 'ngmseg')


@unittest.skipIf(np is None, 'NumPy required')
class FusionTests(unittest.TestCase):
    def setUp(self):
        self.tile = TileAccumulator('2', (1, 3), 5, 255)
        self.first = np.zeros((5, 1, 2), np.float32)
        self.first[0] = 2
        self.second = self.first*0
        self.second[1] = 6
        self.gt = np.array([[0, 1]], np.uint8)
        self.tile.add(self.first, self.gt, (0, 0, 2, 1))

    def test_shifted_grid_and_recut(self):
        origin_x, origin_y = 100, 17
        window = (101-origin_x, 17-origin_y, 103-origin_x, 18-origin_y)
        self.tile.add(self.second, np.array([[1, 255]], np.uint8), window)
        self.assertEqual(self.tile.count.tolist(), [[1, 2, 1]])
        logits, truth = self.tile.finish()
        self.assertEqual(logits[:2, 0, 1].tolist(), [1., 3.])
        pred = logits.argmax(0)
        self.assertEqual(pred[:, :2].tolist(), [[0, 1]])
        self.assertEqual(int((truth != 255).sum()), 2)
        with self.assertRaises(ValueError):
            self.tile.finish()

    def test_overlap_bounds_and_gap(self):
        for box in [(0, 0, 2, 1), (1, 0, 3, 1), (2, 0, 4, 1), (-1, 0, 1, 1)]:
            with self.assertRaises(ValueError):
                self.tile.add(self.first, self.gt, box)
        with self.assertRaises(ValueError):
            self.tile.finish()

    def test_nonfinite_and_input_overlap(self):
        self.second[0, 0, 0] = np.nan
        self.tile.add(self.second, np.array([[1, 1]], np.uint8), (1, 0, 3, 1))
        with self.assertRaises(FloatingPointError):
            self.tile.finish()
        canvas = np.zeros((1, 3), np.uint8)
        mask = np.zeros_like(canvas, dtype=bool)
        assemble(canvas, mask, self.gt, (0, 0, 2, 1))
        with self.assertRaises(ValueError):
            assemble(canvas, mask, self.gt, (1, 0, 3, 1))
