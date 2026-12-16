"""Pure state checks. No checkpoints, weights, tensors or rasters are created."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

from uda import checkpoint as ck
from uda.config import list_configs
from uda.smoke import compare
from uda.train_config import parser, resolve


FILES = {t['task_id']: t['config'] for t in list_configs()}


def settings(key, *args):
    return resolve(parser().parse_args([FILES[key], '--max-iters', '4', '--val-interval', '2',
                                        '--log-interval', '2', *args]))[1]


def identity(cfg):
    # Use policy identifiers only. The production loader owns the actual spatial hash.
    source = cfg['source']
    protocol = dict.fromkeys(('dataset_name', 'domain', 'view', 'channel_order', 'classes', 'palette', 'num_classes',
                              'ignore_index', 'ignore_color', 'source_labels', 'loader', 'clip_size', 'stride_size'))
    protocol.update(domain=source['domain'], view=source['view'], classes=cfg['classes'], num_classes=5)
    stream = SimpleNamespace(source_config=protocol, source_identity=dict(dataset=source['domain']),
                             source_train=range(6), source_val=range(3),
                             state_dict=lambda: dict(identity=dict(task_id=cfg['task_id'], mode=cfg['mode'])))
    return ck.identities(cfg, stream, 'a'*64)


def boundary(cfg):
    src, resume = identity(cfg)
    init = dict(path='/weights/sam.pt', sha256='a'*64)
    best = ck.best_record(2, 0., 'r')
    p = ck.initial_progress()
    p.update(iter=2, attempted_batches=3, source_samples=10, all_ignore_batches=1, last_val_iter=2, best=best,
             lr=0.000512146678016905, next_lr=0.00030005)
    opt = cfg['optimizer']
    group = dict(lr=p['next_lr'], initial_lr=opt['lr'], weight_decay=opt['weight_decay'], betas=opt['betas'])
    scheduler = dict(last_epoch=2, _step_count=3, T_max=4, eta_min=1e-7, _last_lr=[p['next_lr']], base_lrs=[opt['lr']])
    window = dict(updates=0, valid_pixels=0, matrix=[[0]*5 for _ in range(5)], sums=[0.]*3, seconds=0.)
    return dict(format=ck.FORMAT, version=ck.VERSION, kind='latest', run_id='r', parent=None,
                model_state_dict={'structure': None}, effective_config=cfg, initialization=init, best=best,
                source_identity=src, resume_identity=resume, progress=p, scheduler=scheduler,
                stream=dict(identity=resume['stream'], delivered=3, positions={'source': dict(epoch=1, batch=1)}),
                optimizer=dict(param_groups=[group], state={0: {}}), scaler=None, window=window,
                rng=dict(python=(), numpy=(), torch=(), cuda=(), loaders={'source_val': ()}))


class CheckpointTests(unittest.TestCase):
    def test_best_rotation_waits_for_latest_and_protects_previous(self):
        cfg = settings('A1')
        payload = boundary(cfg)
        calls = []
        previous, current = object(), object()
        def write(path, student):
            calls.append(path.name)
            self.assertNotIn('optimizer', student)
            self.assertNotIn('teacher_state_dict', student)
            return current
        io = SimpleNamespace(save_checkpoint=Mock(side_effect=OSError('disk full')),
                             remove_previous_best=Mock())
        with patch.dict(sys.modules, {'utils.checkpoint': io}), patch.object(ck, 'write_best', side_effect=write):
            with self.assertRaisesRegex(OSError, 'disk full'):
                ck.publish(Path('run'), payload, True, previous)
            io.remove_previous_best.assert_not_called()
            io.save_checkpoint.side_effect = lambda path, data: calls.append(path.name)
            self.assertIs(ck.publish(Path('fresh'), payload, True, previous), current)
            io.remove_previous_best.assert_called_once_with(previous)
            self.assertEqual(calls, ['best_mIoU_iter_2.pth']*2 + ['latest.pth'])

    def test_training_identity_vs_resume_identity(self):
        for a, b in [('A1', 'A3'), ('C2', 'C3')]:
            source, resume = identity(settings(a))
            other, cross = identity(settings(b))
            self.assertEqual(source, other)
            self.assertNotEqual(resume, cross)
            self.assertEqual((source, resume), identity(settings(a, '--datasets-root', '/another/mount',
                                                                  '--work-dir', '/runs/other')))
            self.assertNotIn('target', str(source))
            self.assertNotIn('/root/', str(source))

    def test_valid_and_incompatible_state(self):
        cfg = settings('A1')
        payload = boundary(cfg)
        expected = identity(cfg)[1]
        ck.validate_latest(payload, cfg, expected)
        for key, args in [('A3', []), ('A2', []), ('C2', []), ('A1', ['--seed', '7']),
                          ('A1', ['--source-batch-size', '1']), ('A1', ['--num-workers', '1']),
                          ('A1', ['--precision', 'fp32']), ('A1', ['--max-iters', '5']),
                          ('A1', ['--stop-after-iters', '2'])]:
            new = settings(key, *args)
            with self.subTest(key=key, args=args), self.assertRaises(ValueError):
                ck.validate_latest(payload, new, identity(new)[1])
        for field, key, value in [(None, 'version', 99), (None, 'kind', 'best'), (None, 'format', '02H'),
                                  ('progress', 'source_samples', 12), ('progress', 'all_ignore_batches', 0),
                                  ('progress', 'lr', 0.), ('progress', 'last_val_iter', 0), ('stream', 'delivered', 2),
                                  ('stream', 'positions', {}), ('scheduler', 'last_epoch', 1), ('scheduler', 'T_max', 2),
                                  ('window', 'updates', 1), ('rng', 'loaders', {}), (None, 'scaler', {})]:
            broken = deepcopy(payload)
            (broken if field is None else broken[field])[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ck.validate_latest(broken, cfg, expected)
        with self.assertRaises(ValueError):
            ck.validate_header({'format_version': 1, 'kind': 'last'}, 'latest')

    def test_pause_without_best_and_completed_budget(self):
        cfg = settings('A1')
        payload = boundary(cfg)
        p = payload['progress']
        p.update(iter=1, attempted_batches=2, source_samples=6, best=None, last_val_iter=0, lr=0.0006, next_lr=p['lr'])
        payload['stream'].update(delivered=2, positions={'source': dict(epoch=1, batch=0)})
        ck.validate_progress(cfg, p, payload['stream'], 6, resume=True)
        payload['best'] = None
        self.assertIsNone(ck.referenced_best(payload, Path('.')))
        p['iter'] = 4
        with self.assertRaisesRegex(ValueError, 'Completed'):
            ck.validate_progress(cfg, p, payload['stream'], 6, resume=True)

    def test_referenced_best_cannot_fall_back_to_latest(self):
        payload = boundary(settings('C3'))
        parent = Path('parent')
        with patch.object(Path, 'is_symlink', return_value=False), patch.object(Path, 'is_file', return_value=False):
            with self.assertRaises(FileNotFoundError):
                ck.referenced_best(payload, parent)
        best = dict(payload, kind='best')
        with patch.object(Path, 'is_symlink', return_value=False), patch.object(Path, 'is_file', return_value=True):
            def load(path, kind):
                self.assertEqual((path, kind), (parent / 'best_mIoU_iter_2.pth', 'best'))
                return best
            self.assertIs(ck.referenced_best(payload, parent, load), best)
            for key, value in [('run_id', 'other'), ('kind', 'latest'), ('best', ck.best_record(2, .1, 'r')),
                               ('source_identity', identity(settings('C4'))[0])]:
                with self.assertRaises(ValueError):
                    ck.referenced_best(payload, parent, lambda *_: dict(best, **{key: value}))


class SmokeComparisonTests(unittest.TestCase):
    def test_comparison_rejects_mismatched_trace_and_reports_drift(self):
        def run(owner, steps, best):
            batches = []
            for i in steps:
                batches.append(dict(iter=i, attempted_batches=i, source_samples=i, all_ignore_batches=0,
                                    fp16_overflow_batches=0, consecutive_skips=0, batch_size=1, stems=[str(i)],
                                    tile_ids=['1'], windows=[], crops=[], valid_pixels=10, status='updated',
                                    lr=1/i, next_lr=1/(i+1), scheduler_step=i,
                                    losses=dict(loss=1., loss_main=1., loss_aux1=0., loss_aux2=0.)))
            vals = [dict(iter=i, val_tile_mIoU=.5, val_tile_valid_pixels=10, improved=i == 2, best=best,
                         run_id=owner) for i in steps if i%2 == 0]
            return dict(batches=batches, vals=vals, resumes=[], best=best, identity={}, run_id=owner,
                        stream=dict(delivered=steps[-1], positions={}), parent=None)
        full = run('full', [1, 2, 3, 4], ck.best_record(2, .5, 'full'))
        first = run('first', [1, 2], ck.best_record(2, .5, 'first'))
        last = run('last', [3, 4], first['best'])
        last['parent'] = dict(run_id='first')
        last['resumes'] = [dict(iter=2, attempted_batches=2, inherited_best=first['best'],
                                parent=last['parent'], next_lr=1/3)]
        with patch('builtins.print'):
            self.assertTrue(compare(full, first, last))
            last['batches'][0]['losses']['loss'] = 2.
            self.assertFalse(compare(full, first, last))
            last['batches'][0]['stems'] = ['wrong']
            with self.assertRaises(ValueError):
                compare(full, first, last)
