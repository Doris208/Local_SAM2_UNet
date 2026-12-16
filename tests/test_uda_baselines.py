"""Only in-memory protocol data and temporary text, no rasters, weights or experiment outputs."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_uda_baselines_admission import matrix, records
from uda import baselines as b, checkpoint as ck, diagnostics as d, ema, reports
from uda.config import CLASSES
from uda.protocol import check_matrix, decode, fresh_dir, load_lock, result_dir
from utils.logging_utils import write_json


def registry(m):
    return dict(matrix=m, runs=records(m))


class MatrixTests(unittest.TestCase):
    def test_counts_and_seeds(self):
        for args, seeds, counts in [((), (2026,), (14, 16, 8)), (('--group', 'goji'), (1,), (7, 8, 4)),
                                   (('--group', 'isprs'), (1,), (7, 8, 4)),
                                   (('--all-directions',), (1,), (16, 16, 8)), ((), (1, 2), (28, 32, 16))]:
            m = matrix(*args, seeds=seeds)
            self.assertEqual((m['train_count'], m['evaluation_count'], m['pairs']), counts)
            self.assertEqual(len(set(m['result_paths'].values())), counts[1])
            check_matrix(registry(m))

    def test_layout_is_explicit_and_existing_results_are_preserved(self):
        m = matrix()
        cfg = m['training']['A3/ema/seed_2026']['settings']
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = result_dir(root, cfg, matrix={})
            self.assertEqual(old.relative_to(root).parts, ('evaluations', 'isprs', cfg['name_dataset'],
                                                          'ema', 'seed_2026', 'target_test'))
            self.assertEqual(result_dir(root, cfg, matrix=m), root/cfg['name_dataset']/'ema_seed_2026')
            for folder in ('summary', 'diagnostics'):
                first = fresh_dir(root, folder)
                first.mkdir()
                self.assertTrue(fresh_dir(root, folder).name.startswith(folder+'_'))

    def test_reuse_only_as_registered(self):
        data = registry(matrix())
        name = 'A3/source_only/seed_2026'
        self.assertEqual(data['matrix']['evaluations'][name], 'A1/source_only/seed_2026')
        for task, change in [(name, 'A2/source_only/seed_2026'), ('C3/ema/seed_2026', 'C2/ema/seed_2026')]:
            bad = deepcopy(data)
            bad['matrix']['evaluations'][task] = change
            with self.assertRaises(ValueError):
                check_matrix(bad)
        data['runs']['A3/ema/seed_2026']['source_identity'] = {}
        with self.assertRaises(ValueError):
            check_matrix(data)

    def test_no_runtime_in_plan(self):
        with patch.object(Path, 'mkdir', side_effect=AssertionError), patch.object(b, 'read', side_effect=AssertionError), \
                patch.object(b.subprocess, 'run', side_effect=AssertionError), redirect_stdout(StringIO()) as buffer:
            b.main(['train', '--plan', '--seed', '1', '2', '--run-map', '/absent/runs.json'])
        data = decode(buffer.getvalue())
        self.assertEqual(data['pairs'], 16)
        self.assertFalse(data['runtime_checked'])

    def test_map_and_hash(self):
        m = matrix('--group', 'goji')
        with self.assertRaises(ValueError):
            b.apply_map(m, {'unknown': '/no'})
        with self.assertRaises(ValueError):
            b.apply_map(m, dict.fromkeys(m['training'], str(Path.cwd())))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'protocol.lock.json'
            write_json(path, dict(status='planned', protocol_id='tampered', version=1))
            with self.assertRaises(ValueError):
                load_lock(path)
            with self.assertRaises(ValueError):
                decode('{"a":1,"a":2}')

    def test_freeze_requires_every_result(self):
        data = registry(matrix(seeds=(1, 2)))
        with patch.object(b, 'check_evidence'), patch.object(reports, 'collect', return_value=({}, ['missing'], {}, {})), \
                patch.object(Path, 'mkdir', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'Cannot freeze'):
            reports.summarize(Path('.'), data, freeze=True)

    def test_batch_uses_eval_config_not_origin(self):
        lock = registry(matrix())
        args = b.parser().parse_args(['test'])
        with patch.object(b.evaluation, 'run') as start:
            b.evaluate_all(Path('protocol.lock.json'), lock, args)
        self.assertEqual(start.call_count, 16)
        a3 = start.call_args_list[4].args[0]
        self.assertIn('potsdamRGB', a3.config)
        self.assertEqual((a3.mode, a3.split), ('source_only', 'target_test'))

    def test_registration_checks_changed_file(self):
        record = dict(chain=[dict(root=str(Path.cwd()), evidence={'train.py': 'old'})])
        with patch.object(b, 'check_matrix'), patch.object(ck, 'file_digest', return_value='changed'), \
                self.assertRaisesRegex(ValueError, 'evidence changed'):
            b.check_evidence(dict(runs={'A': record}))

    def test_missing_registered_run_never_retrains(self):
        with TemporaryDirectory() as tmp, patch.object(b.subprocess, 'run', side_effect=AssertionError):
            root = Path(tmp).resolve()
            (root/'registered').mkdir()
            job = dict(run_dir=str(root/'missing'))
            write_json(root/'registered/A.json', job)
            with self.assertRaisesRegex(ValueError, 'registered run missing'):
                b.training(root, dict(training={'A': job}))


class LogTests(unittest.TestCase):
    def test_old_source_resume_and_wrong_parent(self):
        with TemporaryDirectory() as tmp:
            first, second = (Path(tmp).resolve()/s for s in ('first', 'second'))
            parent = dict(run_id='p', path=str(first/'latest.pth'), iter=2, attempted_batches=2)
            cfg = dict(task_id='A1', mode='source_only')
            files = {first/'run_state.json': dict(task_id='A1', run_id='p', parent=None),
                     second/'run_state.json': dict(task_id='A1', run_id='child', parent=parent,
                                                  resume_from=parent['path'])}
            for root in (first, second):
                files[root/'configs/effective_config.json'] = dict(cfg, work_dir=str(root),
                    resume_from=parent['path'] if root == second else None)
                files[root/'configs/resume_identity.json'] = {'shared': True}
            p = dict(ck.initial_progress(), iter=2, attempted_batches=2, best=ck.best_record(2, .1, 'p'))
            logs = {first/'logs/events.jsonl': [dict(event='start', run_id='p'),
                    dict(p, event='checkpoint', run_id='p', latest=dict(path='latest.pth', iter=2)),
                    dict(event='source_train', run_id='p', iter=4)],
                    second/'logs/events.jsonl': [dict(p, event='resume', parent=parent, run_id='child',
                                                       inherited_best=p['best'])]}
            with patch.object(d, 'read', side_effect=files.__getitem__), patch.object(d, 'log_rows', side_effect=lambda path, until: logs[path]), \
                    patch.object(ck, 'file_digest', return_value='text'):
                self.assertEqual([r['event'] for r in d.history(second)[0]], ['start', 'checkpoint', 'resume'])
                parent['run_id'] = 'different'
                with self.assertRaisesRegex(ValueError, 'Wrong parent'):
                    d.history(second)

    def test_cut_and_selection(self):
        best = ck.best_record(2, .6, 'p')
        val = dict(run_id='p', event='source_val', iter=2, val_tile_mIoU=.6, val_tile_valid_pixels=2,
                   improved=True, best=best)
        rows = [val, dict(event='checkpoint', run_id='p', attempted_batches=3, iter=2,
                          latest=dict(path='latest.pth', iter=2)), dict(val, iter=4, val_tile_mIoU=.9)]
        parent = dict(iter=2, run_id='p', attempted_batches=3)
        committed = d.committed(rows, parent)
        self.assertEqual(len(committed), 2)
        resumed = committed+[dict(val, run_id='child', improved=False, iter=4)]
        self.assertIs(d.selection(resumed, best), val)
        with self.assertRaises(ValueError):
            d.selection(resumed, dict(best, run_id='child'))
        with self.assertRaises(ValueError):
            d.committed(rows, dict(parent, run_id='wrong'))

    def test_truncated_or_nonfinite_logs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'lines'
            for raw in ['{"n":NaN}\n', '{"n":Infinity}\n', '{}\n{"x":', '{}']:
                path.write_text(raw)
                with self.assertRaises(ValueError):
                    d.log_rows(path)

    def test_weighted_acceptance_and_ce(self):
        windows = [dict(ema.empty_stats(), updates=1, target_updates=1, n_keep=n, n_valid=v, loss_pixels=n,
                        class_counts=[n, 0, 0, 0, 0], ce_sum=ce, total_sum=ce/n)
                   for n, v, ce in [(1, 2, 2.), (9, 10, 9.)]]
        r = d.aggregate(windows, 1.)
        self.assertEqual((r['coverage'], r['loss_target'], r['loss_total'], r['target_updates']), (10/12, 1.1, 1.5, 2))
        z = d.aggregate([dict(ema.empty_stats(), updates=1, zero_accept_batches=1)], 0.)
        self.assertIsNone(z['coverage'])
        self.assertEqual(z['zero_rate'], 1.)
        with self.assertRaises(ValueError):
            d.aggregate([dict(windows[0], ce_sum=float('nan'))], 1.)

    def test_complete_event_accounting(self):
        cfg = matrix()['training']['A1/source_only/seed_2026']['settings']
        cfg['runner']['max_iters'] = 2
        p = ck.initial_progress()
        ref = ck.best_record(2, 1., 'x')
        p.update(iter=2, attempted_batches=2, source_samples=6, last_val_iter=2, best=ref, lr=.1, next_lr=.01)
        state = dict(progress=p, best=ref, status='completed', latest=dict(path='latest.pth', iter=2))
        cm = [[0]*5 for _ in range(5)]
        cm[0][0] = 1
        events = [dict(p, event='source_train', loss=1., loss_main=1., loss_aux1=0., loss_aux2=0.,
                       seconds=1., window_updates=2, valid_pixels=1),
                  dict(p, event='source_val', metrics=dict(confusion_matrix=cm), val_tile_mIoU=1.,
                       val_tiles=1, val_samples=1, val_tile_valid_pixels=1, run_id='x', improved=True),
                  dict(p, event='checkpoint', latest=state['latest']), dict(p, event='completed')]
        source = dict(train_samples=6, val_samples=1)
        d.check_events(events, state, cfg, source, None)
        with self.assertRaises(ValueError):
            d.check_events(events[1:], state, cfg, source, None)


class PairTests(unittest.TestCase):
    def record(self, mode, score):
        return dict(group='isprs', mode=mode, seed=1, protocol_id='x', eval_task_id='A1', files_sha256='abc',
                    data_identity=dict(view='irrg', classes=CLASSES['isprs'], spatial_sha256='s', gt_sha256='gt'),
                    metrics=dict(mIoU=score, mF1=score, OA=score, mAcc=score, mPrecision=score,
                                 per_class=[{'iou': score}]*5))

    def test_delta_before_rounding(self):
        new, old = self.record('ema', .58), self.record('source_only', .60)
        change = reports.differences(new, old)
        self.assertAlmostEqual(change['mIoU_pp'], -2.)
        self.assertEqual(change['transfer'], 'negative')
        self.assertLess(reports.delta(.600001, .600002), 0)
        self.assertIsNone(reports.stats([.6])['sample_std'])
        self.assertAlmostEqual(reports.stats([1, 2])['sample_std'], 2**-.5)
        with self.assertRaises(ValueError):
            reports.differences(dict(new, files_sha256='altered'), old)

    def test_target_spectrum_and_missing_pair(self):
        a = self.record('ema', .4)
        b = dict(a, eval_task_id='A3', files_sha256='other', data_identity=dict(a['data_identity'], view='rgb'))
        self.assertEqual(reports.differences(b, a, spectral='target')['mIoU_pp'], 0.)
        self.assertEqual(reports.pair_all({'A1/ema/seed_1': a}, [1]), ([], []))
        b['data_identity']['gt_sha256'] = 'bad'
        with self.assertRaises(ValueError):
            reports.differences(b, a, spectral='target')

    def test_cross_seed_input_identity(self):
        a = self.record('ema', .4)
        b = dict(a, seed=2, files_sha256='changed')
        with self.assertRaisesRegex(ValueError, 'inputs differ'):
            reports.pair_all({'A1/ema/seed_1': a, 'A1/ema/seed_2': b}, [1, 2])
