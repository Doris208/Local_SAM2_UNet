"""Six successful updates. Only synthetic event records and temporary text files."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_uda_evaluation import student
from uda import baselines as b, checkpoint as ck, comparison, diagnostics as d, ema, evaluation, protocol, reports
from uda import run_io
from utils.logging_utils import write_json


def matrix(*opts, seeds=(2026,)):
    args = b.parser().parse_args(['plan', '--protocol-dir', '/absent', *opts])
    return b.make_matrix(args, list(seeds))


def six(cfg, owner, hits=(1, 2, 3), tie=False, cut=None):
    dual = cfg['mode'] == 'ema'
    p = ck.initial_progress(cfg['mode'])
    rows = []
    last = 0
    def emit(kind, **extra):
        row = dict(p, event=kind, run_id=owner, timestamp='2026-01-01T00:00:00', **extra)
        if dual:
            row.update(run_purpose='train', lambda_target=cfg['ema']['lambda_target'])
        rows.append(row)
    emit('start')
    for i in range(1, 7):
        p.update(iter=i, attempted_batches=i, lr=.1, next_lr=.01, source_samples=ck.position(5, 4, i)[1])
        if dual:
            p.update(ema_updates=i, target_updates=sum(n <= i for n in hits), target_samples=ck.position(7, 4, i)[1])
        if i % cfg['logging']['interval'] == 0 or i == 6:
            emit('source_train', loss=1., loss_main=1., loss_aux1=0., loss_aux2=0.,
                 seconds=1., window_updates=i-last, valid_pixels=1)
            if dual:
                n = sum(last < step <= i for step in hits)
                w = dict(ema.empty_stats(), updates=i-last, target_updates=n, n_keep=n, n_valid=i-last,
                         class_counts=[n, 0, 0, 0, 0], loss_pixels=n, zero_accept_batches=i-last-n)
                emit('target_unlabeled', window=ema.summarize(w, cfg['ema']['lambda_target']))
            last = i
        if i in (3, 6):
            cm = [[0]*5 for _ in range(5)]
            cm[0][int(i == 6 and not tie)] = 1
            val = dict(val_tile_valid_pixels=1, val_tiles=1, val_samples=2, metrics=dict(confusion_matrix=cm),
                       val_tile_mIoU=float(cm[0][0]))
            emit('source_val', improved=ck.select_best(p, val, owner), **val)
        if i in (3, 6, cut):
            latest = dict(path='latest.pth', iter=i)
            emit('checkpoint', latest=latest)
        if i == cut:
            owner = 'child'
            emit('resume', inherited_best=p['best'])
    emit('completed')
    state = dict(progress=p, best=p['best'], latest=latest, run_id=owner, status='completed')
    return rows, state


def schedule(*args, seeds=(2026,)):
    return matrix('--max-iters', '6', '--log-interval', '3', '--val-interval', '3',
                  '--checkpoint-interval', '3', *args, seeds=seeds)


def audit(cfg, rows, state):
    d.check_events(rows, state, cfg, dict(train_samples=5, val_samples=2), dict(target_size=7))
    d.selection(rows, state['best'])
    return d.summarize_log(rows, cfg, state, {})[0]


def records(m):
    runs = {}
    for name, job in m['training'].items():
        cfg = job['settings']
        tid, mode = cfg['task_id'], cfg['mode']
        payload = student(tid, mode)[0]
        src = payload['source_identity']
        src.update({k: cfg[k] for k in protocol.SOURCE_FIELDS})
        src['input']['seed'] = cfg['seed']
        rows, state = six(cfg, name)
        diag = d.summarize_log(rows, cfg, state, {})[0]
        runs[name] = dict(run_dir=job['run_dir'], status='completed', purpose='train', train_task_id=tid,
                          seed=cfg['seed'], mode=mode, final_run_id=name, sha256=protocol.digest(name),
                          best=state['best'], source_identity=src, initialization=payload['initialization'],
                          adaptation_identity=payload.get('adaptation_identity'), diagnostic=diag,
                          chain=[dict(run_id=name, parent=None, evidence={'logs/events.jsonl': 'd'*64})])
        if mode == 'ema':
            runs[name]['adaptation_identity']['recipe'] = cfg['ema']
            runs[name]['best_evidence'] = d.best_evidence(rows, runs[name])
    return runs


def publish(root, m, runs):
    m = deepcopy(m)
    for job in m['training'].values():
        cfg = job['settings']
        cfg['datasets_root'] = str(root)
        cfg['target']['root'] = str(root/cfg['target']['domain'])
    by_path = {r['run_dir']: r for r in runs.values()}
    with patch.object(d, 'inspect', side_effect=lambda path, *a, **kw: deepcopy(by_path[path])), redirect_stdout(StringIO()):
        b.lock_runs(root, m, b.parser().parse_args(['lock']))
    return root/'protocol.lock.json'


def reseal(path, lock):
    lock.pop('protocol_id')
    lock['protocol_id'] = protocol.digest(lock)
    write_json(path, lock)
    write_json(path.with_name('protocol.sha256.json'), dict(sha256=ck.file_digest(path)))


class AdmissionTests(unittest.TestCase):
    def test_lock_from_log_files_without_training_or_target_access(self):
        old = self.lock_from_logs(flat=False)
        new = self.lock_from_logs(flat=True)
        for name, run in old['runs'].items():
            current = new['runs'][name]
            for k in ('best', 'diagnostic', 'source_identity', 'adaptation_identity'):
                self.assertEqual(current[k], run[k])
            segment = current['chain'][0]
            self.assertIn('config.json', segment['evidence'])
            self.assertNotIn('logs/events.jsonl', segment['evidence'])
            if run['mode'] == 'ema':
                self.assertEqual(current['best_evidence']['events_sha256'], segment['evidence'][segment['events_path']])

    def lock_from_logs(self, flat):
        m = schedule('--group', 'isprs')
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            payloads = {}
            for name, job in m['training'].items():
                cfg = job['settings']
                run = root/name
                job['run_dir'] = cfg['work_dir'] = str(run)
                cfg['datasets_root'] = str(root)
                cfg['target']['root'] = str(root/cfg['target']['domain'])
                payload = student(cfg['task_id'], cfg['mode'])[0]
                src = payload['source_identity']
                src.update({k: cfg[k] for k in protocol.SOURCE_FIELDS})
                rows, state = six(cfg, name)
                payload.update(run_id=name, best=state['best'])
                payloads[run/state['best']['path']] = payload
                state.update(task_id=cfg['task_id'], mode=cfg['mode'], parent=None)
                identity = dict(source=src, mode=cfg['mode'], task_id=cfg['task_id'], direction=cfg['name_dataset'],
                                stream=dict(source=src['input']), log_interval=3)
                run.mkdir(parents=True)
                details = dict(initialization=payload['initialization'], environment={},
                               source=dict(src['protocol'], **src['input']['policy']))
                if cfg['mode'] == 'ema':
                    state['run_purpose'] = 'train'
                    adaptation = payload['adaptation_identity']
                    identity.update(adaptation=adaptation, run_purpose='train')
                    identity['stream']['target'] = adaptation['target']
                    if flat:
                        t = adaptation['target']
                        details['comparison_identity'] = dict(version=comparison.SPACE_VERSION, run_id=name,
                            task_id=cfg['task_id'], domain=t['domain'], view=t['view'], target_size=7,
                            records_sha256=t['records_sha256'], spatial_sha256='a'*64)
                if flat:
                    state.update(run_io.new_logs())
                    write_json(run/'config.json', run_io.snapshot(cfg, identity, **details))
                else:
                    (run/'configs').mkdir()
                    (run/'logs').mkdir()
                    if cfg['mode'] == 'ema':
                        write_json(run/'configs/adaptation_identity.json', adaptation)
                    for field, value in [('effective_config', cfg), ('source_identity', src),
                                         ('resume_identity', identity), ('initialization', payload['initialization'])]:
                        write_json(run/'configs'/(field+'.json'), value)
                write_json(run/'run_state.json', state)
                log, events = run_io.logs(state)
                (run/events).write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
                (run/log).write_text('six updates', encoding='utf-8')
            original = ck.file_digest
            def file_hash(path):
                return protocol.digest(str(path)) if path in payloads else original(path)
            with patch.object(d, 'best_path', side_effect=lambda run, ref: run/ref['path']), \
                    patch.object(ck, 'file_digest', side_effect=file_hash), \
                    patch.object(ck, 'load_file', side_effect=lambda path, *args: payloads[path]), redirect_stdout(StringIO()):
                b.lock_runs(root, m, b.parser().parse_args(['lock']))
            lock = protocol.load_lock(root/'protocol.lock.json')
            self.assertEqual(len(lock['runs']), 7)
            self.assertEqual(lock['runs']['A1/ema/seed_2026']['diagnostic']['best_target_updates'], 3)

        return lock

    def test_best_not_final(self):
        cfg = schedule()['training']['A1/ema/seed_2026']['settings']
        for hits in [(4, 5, 6), (), (1, 2, 3), (3,)]:
            with self.subTest(hits=hits):
                rows, state = six(cfg, 'parent', hits)
                diag = audit(cfg, rows, state)
                self.assertIs(diag['effective_ema'], bool(hits))
                self.assertEqual(diag['target_updates'], len(hits))
                self.assertEqual(diag.get('best_target_updates'), sum(i <= 3 for i in hits))
                self.assertIs(diag['best_effective_ema'], 3 in hits)
                self.assertEqual(diag['hook_confirmed_steps'], 0)

    def test_parent_best_between_windows_and_late_child_contribution(self):
        cfg = schedule('--log-interval', '5')['training']['A1/ema/seed_2026']['settings']
        for hits in [(3,), (5, 6)]:
            rows, state = six(cfg, 'parent', hits, tie=True, cut=4)
            parent = dict(run_id='parent', iter=4, attempted_batches=4)
            first = [r for r in rows if r['run_id'] == 'parent']
            first.append(dict(rows[-1], run_id='parent', event='source_val'))
            retained = d.committed(first, parent) + [r for r in rows if r['run_id'] == 'child']
            diag = audit(cfg, retained, state)
            self.assertEqual((diag['best_run_id'], diag['best_iter']), ('parent', 3))
            self.assertIs(diag['best_effective_ema'], 3 in hits)
            self.assertEqual(diag['best_target_updates'], int(3 in hits))
            next(r for r in rows if r['event'] == 'resume')['target_updates'] += 1
            with self.assertRaisesRegex(ValueError, 'target_updates'):
                audit(cfg, rows, state)

    def test_counter_corruption_diagnosable_but_not_eligible(self):
        cfg = schedule()['training']['A1/ema/seed_2026']['settings']
        for n in (None, True, -1, 4, 0, 2):
            with self.subTest(n=n):
                rows, state = six(cfg, 'p', (3,))
                val = d.selection(rows, state['best'])
                if n is None:
                    del val['target_updates']
                else:
                    val['target_updates'] = n
                report = d.summarize_log(rows, cfg, state, {})[0]
                self.assertIsNone(report['best_effective_ema'])
                self.assertIn('target_updates', report['best_ema_reason'])
                with self.assertRaises(ValueError):
                    audit(cfg, rows, state)
        rows, state = six(cfg, 'p', (3,))
        state['progress']['target_updates'] = True
        with self.assertRaises(ValueError):
            audit(cfg, rows, state)
        rows, state = six(cfg, 'p')
        rows.insert(3, deepcopy(rows[3]))
        with self.assertRaises(ValueError):
            audit(cfg, rows, state)
        rows, state = six(cfg, 'p')
        rows[2]['window']['target_updates'] = 2
        with self.assertRaises(ValueError):
            audit(cfg, rows, state)
        rows, state = six(cfg, 'p')
        del rows[2]['window']
        diag, curves = d.summarize_log(rows, cfg, state, {})
        self.assertIsNone(diag['best_effective_ema'])
        self.assertEqual(curves['target_unlabeled'], [])
        rows, state = six(cfg, 'p')
        rows = [r for r in rows if r['event'] != 'checkpoint' or r['iter'] != 3]
        with self.assertRaisesRegex(ValueError, 'best checkpoint'):
            audit(cfg, rows, state)

    def test_incomplete_and_zero_lambda(self):
        cfg = schedule('--lambda-target', '0')['training']['A1/ema/seed_2026']['settings']
        rows, state = six(cfg, 'p', ())
        self.assertEqual(audit(cfg, rows, state)['best_ema_reason'], 'lambda_target=0')
        state.update(best=None, status='running', progress=ck.initial_progress('ema'))
        diag = d.summarize_log(rows[:1], cfg, state, {})[0]
        self.assertIsNone(diag['best_effective_ema'])
        self.assertIn('No committed', diag['best_ema_reason'])

    def test_source_replay_does_not_require_target_eligibility(self):
        cfg = schedule()['training']['A1/ema/seed_2026']['settings']
        payload, _, task = student('A1', 'ema')
        rows, state = six(cfg, 'p', (4, 5, 6))
        payload.update(best=state['best'], run_id='p')
        payload['source_identity'].update({k: cfg[k] for k in protocol.SOURCE_FIELDS})
        files = {'source_identity.json': payload['source_identity'],
                 'adaptation_identity.json': payload['adaptation_identity']}
        args = evaluation.parser().parse_args([cfg['config'], '--mode', 'ema', '--run-dir', 'absent',
                                               '--split', 'source_val'])
        with patch.object(d, 'history', return_value=(rows, state, cfg, None, None)), \
                patch.object(evaluation, 'best_path', return_value=Path(cfg['config'])), \
                patch.object(evaluation, 'load_lock', side_effect=AssertionError), \
                patch.object(evaluation, 'read', side_effect=lambda path: files[path.name]), \
                patch.object(ck, 'load_file', return_value=payload):
            replay = evaluation.evidence(args, task, cfg)[-1]
            self.assertEqual((replay['iter'], replay['target_updates']), (3, 0))

    def test_actual_selected_event_controls_lock_and_summary(self):
        m = schedule('--group', 'isprs')
        runs = records(m)
        name = 'A1/ema/seed_2026'
        r = runs[name]
        for hits in [(), (4, 5, 6), (1, 2, 3), (3,)]:
            with self.subTest(hits=hits), TemporaryDirectory() as tmp:
                cfg = m['training'][name]['settings']
                rows, state = six(cfg, name, hits)
                r['diagnostic'] = audit(cfg, rows, state)
                r['best_evidence'] = d.best_evidence(rows, r)
                root = Path(tmp)
                if 3 in hits:
                    self.assertEqual(protocol.load_lock(publish(root, m, runs))['version'], 2)
                    continue
                with self.assertRaisesRegex(ValueError, 'target_updates'):
                    publish(root, m, runs)
                self.assertFalse((root/'protocol.lock.json').exists())
                for freeze in (False, True):
                    with patch.object(reports, 'collect', side_effect=AssertionError), self.assertRaises(ValueError):
                        reports.summarize(root, dict(matrix=m, runs=runs), freeze=freeze)

    def test_reject_false_before_lock(self):
        m = schedule()
        runs = records(m)
        runs['C4/ema/seed_2026']['diagnostic']['effective_ema'] = False
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'C4/ema/seed_2026 best'):
            publish(Path(tmp), m, runs)

    def test_recheck_before_dispatch(self):
        m = schedule()
        with TemporaryDirectory() as tmp:
            path = publish(Path(tmp), m, records(m))
            data = protocol.load_lock(path)
            data['runs']['C4/ema/seed_2026']['diagnostic']['effective_ema'] = False
            reseal(path, data)
            with patch.object(evaluation, 'run') as start:
                with self.assertRaises(ValueError):
                    b.main(['test', '--protocol-dir', str(path.parent)])
                start.assert_not_called()

    def test_unknown_or_forged_last_entry_stops_even_single_source_only_test(self):
        m = schedule()
        with TemporaryDirectory() as tmp:
            path = publish(Path(tmp), m, records(m))
            valid = protocol.load_lock(path)
            cfg = m['training']['A1/source_only/seed_2026']['config']
            for change in ('missing', 'boolean', 'counter', 'checkpoint', 'student', 'legacy', 'owner'):
                lock = deepcopy(valid)
                r = lock['runs']['C4/ema/seed_2026']
                if change == 'missing':
                    del r['diagnostic']['best_effective_ema']
                elif change == 'boolean':
                    r['diagnostic']['best_effective_ema'] = 1
                elif change == 'counter':
                    r['best_evidence']['source_val']['target_updates'] = 0
                elif change == 'checkpoint':
                    r['best_evidence']['source_val']['target_updates'] = r['diagnostic']['best_target_updates'] = 2
                elif change == 'student':
                    r['sha256'] = 'a'*64
                elif change == 'legacy':
                    lock['version'] = 1
                else:
                    r['best_evidence']['source_val']['run_id'] = 'stranger'
                reseal(path, lock)
                with self.subTest(change=change), patch.object(evaluation, 'selected_data') as data, \
                        patch.object(ck, 'load_file') as weights, patch.object(evaluation, '_evaluate') as execute:
                    with self.assertRaisesRegex(ValueError, 'C4/ema/seed_2026|Old or unknown lock'):
                        evaluation.main([cfg, '--mode', 'source_only', '--split', 'target_test', '--manifest', str(path)])
                    data.assert_not_called()
                    weights.assert_not_called()
                    execute.assert_not_called()

    def test_valid_multiple_seeds_then_changed_train_evidence_on_read(self):
        m = schedule(seeds=(2026, 2027))
        with TemporaryDirectory() as tmp:
            path = publish(Path(tmp), m, records(m))
            original = protocol.load_lock(path)
            for field in ('initialization_sha256', 'records_sha256', 'spatial_sha256'):
                data = deepcopy(original)
                for mode in ('source_only', 'ema'):
                    r = data['runs']['A4/'+mode+'/seed_2027']
                    if field == 'initialization_sha256':
                        r['initialization']['sha256'] = r['source_identity'][field] = 'f'*64
                    elif field == 'spatial_sha256':
                        r['source_identity']['input'][field] = 'f'*64
                    elif mode == 'ema':
                        r['adaptation_identity']['target'][field] = 'f'*64
                reseal(path, data)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, ' vs .*'+field):
                    protocol.load_lock(path)

    def test_cross_run_conflicts(self):
        m = schedule(seeds=(2026, 2027))
        for field in ('initialization_sha256', 'records_sha256', 'spatial_sha256'):
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                runs = records(m)
                for mode in ('source_only', 'ema'):
                    r = runs['A4/'+mode+'/seed_2027']
                    if field == 'initialization_sha256':
                        r['initialization']['sha256'] = r['source_identity'][field] = 'f'*64
                    elif field == 'spatial_sha256':
                        r['source_identity']['input'][field] = 'f'*64
                    elif mode == 'ema':
                        r['adaptation_identity']['target'][field] = 'f'*64
                with self.assertRaisesRegex(ValueError, field):
                    publish(Path(tmp), m, runs)


def inventory(view, tiles=('1', '2'), offset=0, goji=False):
    rows = []
    for tile in tiles:
        tile = tile if goji else tile+'_10'
        stem = ('' if goji else 'area') + tile + f'_{offset}_0_{32+offset}_32'
        folder = 'img_dir' if view == 'irrg' else 'rgb_dir'
        rows.append(dict(dataset='ngmseg' if goji else 'potsdam', domain='HN_30' if goji else 'potsdam',
                         view=view, sample_id=stem, image=f'{folder}/train/{stem}.tif', tile_id=tile,
                         source_window=[offset, 0, 32+offset, 32], width=32, height=32))
    return rows


def set_inventory(run, rows):
    a = run['adaptation_identity']
    a['target_size'] = len(rows)
    a['target']['records_sha256'] = protocol.digest(sorted(rows, key=lambda r: r['sample_id']))
    return comparison.spatial_evidence(rows, a, run['final_run_id'])


class SpectrumTests(unittest.TestCase):
    def test_image_only_recovery_matches_training_projection(self):
        m = schedule('--all-directions')
        runs = records(m)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid in ('A1', 'A3', 'C2', 'C3', 'C4'):
                r = runs[tid+'/ema/seed_2026']
                t = r['adaptation_identity']['target']
                rows = inventory(t['view'], goji=tid.startswith('C'))
                proof = set_inventory(r, rows)
                if tid in ('A1', 'C2', 'C4'):
                    r['comparison_identity'] = proof
                else:
                    folder = root/t['domain']/'metadata'
                    folder.mkdir(parents=True)
                    (folder/'train_images_rgb.jsonl').write_text(
                        ''.join(json.dumps(row)+'\n' for row in rows[::-1]), encoding='utf-8')
            path = publish(root, m, runs)
            data = protocol.load_lock(path)
            self.assertEqual(data['not_verified'], [])
            for task, ref in [('A3', 'A1'), ('C3', 'C2')]:
                x, y = [data['runs'][tid+'/ema/seed_2026']['comparison_identity'] for tid in (task, ref)]
                self.assertEqual(x['spatial_sha256'], y['spatial_sha256'])
                self.assertNotEqual(x['records_sha256'], y['records_sha256'])
            data['runs']['A3/ema/seed_2026']['comparison_identity']['spatial_sha256'] = 'e'*64
            reseal(path, data)
            with self.assertRaisesRegex(ValueError, 'A3.*A1.*spatial_sha256'):
                protocol.load_lock(path)

    def test_changed_window_missing_tile_or_duplicate(self):
        m = schedule('--group', 'isprs')
        runs = records(m)
        r, s = [runs[k+'/ema/seed_2026'] for k in ('A1', 'A3')]
        r['comparison_identity'] = set_inventory(r, inventory('irrg'))
        for rows, field in [(inventory('rgb', offset=1), 'spatial_sha256'),
                            (inventory('rgb', tiles=('1',)), 'target_size'),
                            (inventory('rgb', tiles=('1', '3')), 'spatial_sha256')]:
            s['comparison_identity'] = set_inventory(s, rows)
            with self.assertRaisesRegex(ValueError, 'A3.*A1.*'+field):
                protocol.check_matrix(dict(matrix=m, runs=runs))
        bad = inventory('rgb')
        bad[0]['source_window'] = [1, 0, 33, 32]
        for rows in [bad, inventory('rgb', tiles=('1', '1'))]:
            with self.assertRaisesRegex(ValueError, 'misaligned'):
                set_inventory(s, rows)
        with self.assertRaisesRegex(ValueError, 'records_sha256'):
            comparison.spatial_evidence(inventory('rgb'), s['adaptation_identity'], s['final_run_id'])

    def test_source_view_change_keeps_space_and_same_target(self):
        m = schedule()
        for task, ref in [('A4', 'A2'), ('C4', 'C3')]:
            runs = records(m)
            for mode in ('ema', 'source_only'):
                runs[f'{task}/{mode}/seed_2026']['source_identity']['input']['spatial_sha256'] = 'f'*64
            with self.assertRaisesRegex(ValueError, task+'.*'+ref+'.*spatial_sha256'):
                protocol.check_matrix(dict(matrix=m, runs=runs))
            runs = records(m)
            runs[task+'/ema/seed_2026']['adaptation_identity']['target']['records_sha256'] = 'b'*64
            with self.assertRaisesRegex(ValueError, task+'.*'+ref+'.*records_sha256'):
                protocol.check_matrix(dict(matrix=m, runs=runs))

    def test_missing_evidence_retains_negative_gains_only(self):
        m = schedule('--group', 'isprs')
        data = dict(matrix=m, runs=records(m))
        pending = protocol.check_matrix(data)
        self.assertEqual([p['task'] for p in pending], ['A3'])
        samples = {}
        for task, view in [('A1', 'irrg'), ('A3', 'rgb')]:
            for mode, score in [('source_only', .60), ('ema', .58)]:
                samples[protocol.key(task, mode, 2026)] = dict(group='isprs', mode=mode, seed=2026, protocol_id='x',
                    eval_task_id=task, files_sha256=view, data_identity=dict(view=view, spatial_sha256='s',
                    classes=['a']*5, gt_sha256='gt'), metrics=dict(mIoU=score, mF1=score, OA=score,
                    mAcc=score, mPrecision=score, per_class=[{'iou': score}]*5))
        gains, spectra = reports.pair_all(samples, [2026], pending)
        self.assertEqual([r['transfer'] for r in gains], ['negative', 'negative'])
        self.assertEqual([r['status'] for r in spectra], ['not_verified', 'not_verified'])
        self.assertTrue(all('mIoU_pp' not in r for r in spectra))
        with patch.object(b, 'check_evidence'), patch.object(reports, 'collect', return_value=(samples, [], {}, {})), \
                self.assertRaisesRegex(ValueError, 'not_verified'):
            reports.summarize(Path('.'), data, freeze=True)
