"""Source-only plans, production loop dispatch and checkpoint contracts without torch or data."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.train import main
from uda import checkpoint as ck
from uda.config import PROJECT, list_configs
from uda.runner import Session, claim_work, optimize, run_updates, source_stream
from uda.train_config import check_shared_source, parser, resolve


FILES = {t['task_id']: t['config'] for t in list_configs()}


def config(key='A1', *args):
    return resolve(parser().parse_args([FILES[key], *args]))


class Plans(unittest.TestCase):
    def test_all_cli_plans(self):
        dirs = set()
        for key, file in FILES.items():
            result = subprocess.check_output([sys.executable, '-B', '-S', 'tools/train.py', file,
                                              '--mode', 'source_only', '--plan'], cwd=PROJECT)
            cfg = json.loads(result)
            self.assertEqual(cfg['task_id'], key)
            self.assertEqual(cfg['group'], 'isprs' if key.startswith('A') else 'ngmseg')
            self.assertFalse(cfg['target']['active'] or cfg['runtime_checked'])
            self.assertTrue(cfg['source']['active'])
            self.assertEqual(cfg['model']['num_classes_source'],
                             cfg['source']['domain'] + '/' + cfg['source']['view'] + ':num_classes')
            self.assertEqual(cfg['runner']['max_iters'], cfg['lr_scheduler']['T_max'])
            self.assertEqual((cfg['runner']['max_iters'], cfg['data']['train_batch_size'], cfg['precision'],
                              cfg['evaluation']['interval'], cfg['logging']['interval']), (10000, 4, 'bf16', 500, 10))
            self.assertEqual(cfg['evaluation']['save_best'], ck.METRIC)
            self.assertEqual(cfg['loss']['head_weights'], [1., .4, .4])
            self.assertTrue(cfg['work_dir'].endswith('/' + cfg['name'] + '_source_only/seed_2026'))
            self.assertNotIn('\\', cfg['work_dir'])
            dirs.add(cfg['work_dir'])
        self.assertEqual(len(dirs), 8)

    def test_no_io_and_overrides(self):
        original = Path.stat

        def stat(path, *args, **kwargs):
            if 'absent' in path.parts:
                self.fail(str(path))
            return original(path, *args, **kwargs)

        with patch.object(Path, 'stat', stat), patch.object(Path, 'mkdir', side_effect=AssertionError), \
                redirect_stdout(StringIO()) as output:
            main([FILES['A4'], '--plan', '--datasets-root', '/absent/data', '--hiera-checkpoint', '/absent/sam.pt',
                  '--work-dir', '/absent/out', '--seed', '0', '--max-iters', '7', '--num-workers', '0',
                  '--val-interval', '2', '--checkpoint-interval', '3', '--log-interval', '1', '--precision', 'fp16',
                  '--source-batch-size', '2', '--stop-after-iters', '4', '--trace-batches'])
            cfg = json.loads(output.getvalue())
            self.assertEqual(cfg['source']['root'], '/absent/data/potsdam/processed')
            self.assertEqual(cfg['hiera_checkpoint'], '/absent/sam.pt')
            self.assertEqual((cfg['lr_scheduler']['T_max'], cfg['seed'], cfg['data']['num_workers'],
                              cfg['checkpoint']['interval'], cfg['precision'], cfg['data']['train_batch_size']),
                             (7, 0, 0, 3, 'fp16', 2))
            _, resumed = config('C1', '--resume-from', '/absent/old/latest.pth', '--work-dir', '/absent/new')
            self.assertIsNone(resumed['hiera_checkpoint'])

    def test_bad_arguments(self):
        for args in (['--mode', 'ema', '--target-batch-size', '0'], ['--seed', '-1'], ['--num-workers', '-1'], ['--log-interval', '0'],
                     ['--source-batch-size', '0'], ['--max-iters', '3', '--stop-after-iters', '3'],
                     ['--resume-from', 'latest.pth'], ['--resume-from', '/parent/latest.pth', '--work-dir', '/parent/new'],
                     ['--resume-from', '/parent/best.pth', '--work-dir', '/new'], ['--val-interval', '0'],
                     ['--work-dir', '/root/shared-nvme/datasets/potsdam/processed/out']):
            with self.subTest(args=args), redirect_stderr(StringIO()) as msg, patch('uda.runner.run') as start:
                with self.assertRaises(SystemExit) as error:
                    main([FILES['A1'], *args])
                self.assertNotEqual(error.exception.code, 0)
                start.assert_not_called()
                if 'ema' in args:
                    self.assertIn('target batch size', msg.getvalue())

    def test_dedup_gate(self):
        for a, b in [('A1', 'A3'), ('C2', 'C3')]:
            check_shared_source(FILES[a], FILES[b], '--seed', '42', '--plan')
        with self.assertRaises(ValueError):
            check_shared_source(FILES['A1'], FILES['A4'])

    def test_directory_protection(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp) / 'parent'
            parent.mkdir()
            (parent / 'keep.txt').write_text('keep')
            cfg = config()[1]
            cfg['work_dir'] = str(parent)
            with self.assertRaises(FileExistsError):
                claim_work(cfg)
            cfg['resume_from'] = str(parent / 'latest.pth')
            cfg['work_dir'] = str(parent / 'child')
            with self.assertRaises(ValueError):
                claim_work(cfg)
            cfg['work_dir'] = str(Path(tmp) / 'new')
            claim_work(cfg)
            with self.assertRaises(FileExistsError):
                claim_work(cfg)
            self.assertEqual((parent / 'keep.txt').read_text(), 'keep')

    def test_runtime_assembly_only_source(self):
        for key in FILES:
            task, cfg = config(key)
            factory = Mock(return_value=Stream([]))
            with patch.object(Path, 'stat', side_effect=AssertionError), \
                    patch.object(Path, 'open', side_effect=AssertionError), \
                    patch.object(Path, 'iterdir', side_effect=AssertionError):
                stream = source_stream(task, cfg, factory)
            factory.assert_called_once_with(task, mode='source_only', seed=2026, source_batch_size=4,
                                            num_workers=4, pin_memory=True, datasets_root=cfg['datasets_root'])
            self.assertIs(stream, factory.return_value)


class Stream:
    def __init__(self, events, offset=0):
        self.events, self.delivered = events, offset
        self.source_val_loader = object()

    def __next__(self):
        status, size = self.events[self.delivered]
        self.delivered += 1
        return dict(source=dict(status=status, meta=dict(stem=list(range(size)))), target=None)


class Recorder:
    """Record the production loop's calls instead of constructing a model or touching CUDA."""
    run_id = 'run'

    def __init__(self, stream, p):
        self.stream, self.p, self.calls = stream, p, []
        self.lr = p['next_lr'] if p['iter'] else 1.

    def update(self, source):
        self.calls.append(('batch', self.stream.delivered))
        return 0 if source['status'] == 'all_ignore' else 1, source['status'], None

    def after_update(self):
        self.lr *= .5
        self.calls.append(('scheduler', self.p['iter']))

    def record_batch(self, source, size, valid, skipped, losses, lr, elapsed):
        self.calls.append((skipped or 'success', size, lr, self.lr))

    def log_window(self):
        self.calls.append(('log', self.p['iter']))

    def validate(self, loader):
        if loader is not self.stream.source_val_loader:
            raise AssertionError('Wrong validation loader')
        self.calls.append(('val', self.p['iter']))
        return dict(val_tile_valid_pixels=1, val_tile_mIoU=0.), {}

    def event(self, name, **values):
        self.calls.append((name, values['improved']))

    def save(self, improved):
        self.calls.append(('save', self.p['iter'], improved))


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config('A1', '--max-iters', '3', '--val-interval', '2', '--checkpoint-interval', '2',
                          '--precision', 'fp16', '--log-interval', '2')[1]
        self.events = [('all_ignore', 4), (None, 2), (None, 4), ('fp16_overflow', 2), (None, 4)]

    def execute(self, p):
        stream = Stream(self.events, p['attempted_batches'])
        session = Recorder(stream, p)
        status = run_updates(self.cfg, stream, p, session)
        return status, session.calls

    def test_skips_tail_coinciding_intervals_and_final(self):
        p = ck.initial_progress()
        status, calls = self.execute(p)
        self.assertEqual(status, 'completed')
        self.assertEqual((p['iter'], p['attempted_batches'], p['source_samples']), (3, 5, 16))
        self.assertEqual([e for e in calls if e[0] == 'scheduler'], [('scheduler', i) for i in (1, 2, 3)])
        self.assertEqual([e for e in calls if e[0] == 'save'], [('save', 2, True), ('save', 3, False)])
        self.assertEqual([e[1] for e in calls if e[0] == 'val'], [2, 3])
        self.assertEqual(p['best']['iter'], 2)

    def test_pause_before_or_at_validation_and_resume(self):
        reference = ck.initial_progress()
        _, calls = self.execute(reference)
        for stop in (1, 2):
            self.cfg['stop_after_iters'] = stop
            p = ck.initial_progress()
            status, first = self.execute(p)
            self.assertEqual(status, 'paused')
            self.assertGreater(p['attempted_batches'], stop)
            self.assertEqual(p['best'] is None, stop == 1)
            self.assertEqual(first[-1], ('save', stop, stop == 2))
            self.cfg['stop_after_iters'] = None
            resumed = deepcopy(p)
            status, rest = self.execute(resumed)
            self.assertEqual(status, 'completed')
            self.assertEqual(rest, calls[calls.index(('batch', p['attempted_batches']+1)):])
            self.assertEqual(resumed, reference)

    def test_skip_limit_and_unexpected_target(self):
        self.cfg['runner']['max_consecutive_skips'] = 1
        with self.assertRaisesRegex(RuntimeError, 'consecutive skips'):
            self.execute(ck.initial_progress())
        with self.assertRaisesRegex(RuntimeError, 'target data'):
            run_updates(self.cfg, iter([{'target': {}}]), ck.initial_progress(), None)

    def test_all_ignore_no_forward_and_scaler_semantics(self):
        session = SimpleNamespace(baseline=SimpleNamespace(batch_valid_pixels=lambda _: 0))
        self.assertEqual(Session.update(session, {}), (0, 'all_ignore', None))
        for scales, expected in [([8., 4.], 'fp16_overflow'), ([8., 8.], None), ([8., 16.], None)]:
            scaler, opt = Mock(), Mock()
            scaler.get_scale.side_effect = scales
            scaler.step.return_value = None
            self.assertEqual(optimize(object(), opt, scaler), expected)
            scaler.step.assert_called_once_with(opt)
            scaler.update.assert_called_once()
            opt.step.assert_not_called()

    def test_selection(self):
        p = ck.initial_progress()
        for i, (score, expected) in enumerate([(0., True), (0., False), (.12341, True), (.12342, True)], 1):
            p['iter'] = i
            self.assertEqual(ck.select_best(p, dict(val_tile_mIoU=score, val_tile_valid_pixels=4), 'r'), expected)
        for score, pixels in [(None, 4), (float('nan'), 4), (float('inf'), 4), (1.1, 4), (.9, 0)]:
            with self.assertRaises(ValueError):
                ck.select_best(p, dict(val_tile_mIoU=score, val_tile_valid_pixels=pixels), 'r')
        self.assertEqual(p['best']['score'], .12342)
