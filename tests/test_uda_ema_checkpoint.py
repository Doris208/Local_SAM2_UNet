"""EMA provenance, tail batches and unfinished windows without loading weights."""

from copy import deepcopy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_uda_train_checkpoint import boundary, settings, identity
from uda import checkpoint as ck, ema
from uda.smoke import compare_ema, check_ema_trace


def dual(key='A1', *args):
    return settings(key, '--mode', 'ema', *args)


def identities(cfg, digest='b'*64):
    source = identity(dict(cfg, mode='source_only'))[0]
    spec = cfg['target']
    target = dict(domain=spec['domain'], view=spec['view'], records_sha256=digest,
                  geometry={}, photo={}, normalization={}, batch_size=cfg['ema']['target_batch_size'])
    stream = NS(source_config=source['protocol'], source_identity=source['input'], source_train=range(6),
                source_val=range(3), target_size=7, state_dict=lambda: dict(identity=dict(
                    task_id=cfg['task_id'], mode=cfg['mode'], target=target)))
    return ck.identities(cfg, stream, 'a'*64)


def latest(cfg):
    payload = boundary(dict(cfg, mode='source_only'))
    src, resume = identities(cfg)
    state = dict(head=NS(shape=(5,), dtype='float32'))
    payload.update(format=ck.FORMATS['ema'], effective_config=cfg, mode='ema', inference_role='student',
                   run_purpose=cfg['run_purpose'], source_identity=src, adaptation_identity=resume['adaptation'],
                   resume_identity=resume, teacher_state_dict=deepcopy(state), model_state_dict=state,
                   target_totals=dict(ema.empty_stats(), updates=2, zero_accept_batches=2),
                   diagnostics=dict(no_gradient=1, concentrated=0))
    p = payload['progress']
    pos, count = ck.position(7, cfg['ema']['target_batch_size'], 3)
    p.update(target_samples=count, ema_updates=2, alpha=ema.alpha(2, .999), target_updates=0)
    payload['stream']['identity'] = resume['stream']
    payload['stream']['positions']['target'] = pos
    payload['window']['target'] = ema.empty_stats()
    return payload


class ResumeTests(unittest.TestCase):
    def test_publish_student_only_before_latest(self):
        payload = latest(dual())
        calls = []
        def publish_best(path, best):
            ck.validate_header(best, 'best', 'ema')
            self.assertIs(best['model_state_dict'], payload['model_state_dict'])
            self.assertNotIn('teacher_state_dict', best)
            calls.append('best')
            return 'new'
        api = NS(save_checkpoint=lambda path, state: calls.append(state['kind']),
                 remove_previous_best=lambda ref: calls.append(ref))
        with patch.dict(sys.modules, {'utils.checkpoint': api}), patch.object(ck, 'write_best', publish_best):
            self.assertEqual(ck.publish(Path('.'), payload, True, 'old'), 'new')
            self.assertEqual(calls, ['best', 'latest', 'old'])
            api.save_checkpoint = Mock(side_effect=OSError)
            calls.clear()
            with self.assertRaises(OSError):
                ck.publish(Path('.'), payload, True, 'old')
            self.assertEqual(calls, ['best'])

    def test_tail_progress_and_skips(self):
        for batch, offset, count in [(3, 2, 13), (2, 1, 9)]:
            cfg = dual('A1', '--precision', 'fp16', '--source-batch-size', '2', '--target-batch-size', str(batch))
            p = ck.initial_progress('ema')
            p.update(iter=3, ema_updates=3, attempted_batches=5, source_samples=9, target_samples=count,
                     last_val_iter=2, best=ck.best_record(2, .3, 'r'), all_ignore_batches=1, fp16_overflow_batches=1,
                     lr=.00030005, next_lr=1e-7+(.0006-1e-7)*(1+math.cos(math.pi*.75))/2, alpha=.75)
            state = dict(delivered=5, positions=dict(source=dict(epoch=1, batch=2), target=dict(epoch=1, batch=offset)))
            ck.validate_progress(cfg, p, state, 5, resume=True, target_size=7)
            with self.assertRaises(ValueError):
                ck.validate_progress(cfg, dict(p, target_samples=count+1), state, 5, resume=True, target_size=7)

    def test_source_comparable_adaptation_distinct(self):
        for key, other in [('A1', 'A3'), ('C2', 'C3')]:
            source, resume = identities(dual(key))
            self.assertEqual(source, identity(settings(key))[0])
            self.assertEqual(source, identities(dual(other))[0])
            self.assertNotEqual(resume['adaptation'], identities(dual(other))[1]['adaptation'])
            self.assertEqual(resume, identities(dual(key, '--datasets-root', '/new/mount'))[1])
            self.assertNotIn('/root/', str(resume))

    def test_reject_mode_direction_and_purpose(self):
        cfg = dual()
        payload = latest(cfg)
        ck.validate_latest(payload, cfg, identities(cfg)[1])
        for other in [dual('A3'), dual('A1', '--run-purpose', 'smoke'), dual('A1', '--run-purpose', 'probe'),
                      dual('A1', '--pseudo-threshold', '.7'), dual('A1', '--ema-alpha-max', '.1'),
                      dual('A1', '--target-batch-size', '1'), dual('A1', '--lambda-target', '0')]:
            with self.assertRaises(ValueError):
                ck.validate_latest(payload, other, identities(other)[1])
        with self.assertRaises(ValueError):
            ck.validate_latest(payload, cfg, identities(cfg, 'c'*64)[1])
        with self.assertRaises(ValueError):
            ck.validate_header(payload, 'latest')
        with self.assertRaises(ValueError):
            ck.validate_header(boundary(settings('A1')), 'latest', 'ema')

    def test_corruption(self):
        cfg = dual()
        payload = latest(cfg)
        for section, key, value in [(None, 'teacher_state_dict', {}), (None, 'kind', 'best'),
                                    ('teacher_state_dict', 'head', NS(shape=(4,), dtype='float32')),
                                    ('teacher_state_dict', 'head', NS(shape=(5,), dtype='float16')),
                                    ('progress', 'ema_updates', 3), ('progress', 'target_samples', 0),
                                    ('progress', 'alpha', .5), ('progress', 'target_updates', 1),
                                    ('stream', 'positions', {'source': dict(epoch=1, batch=1)}),
                                    ('window', 'target', {}), ('target_totals', 'n_keep', 1),
                                    ('target_totals', 'total_sum', math.inf), ('diagnostics', 'no_gradient', -1)]:
            broken = deepcopy(payload)
            (broken[section] if section else broken)[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ck.validate_latest(broken, cfg, identities(cfg)[1])

    def test_nonlog_pause_before_and_after_validation(self):
        for interval in (2, 3):
            cfg = dual('A1', '--log-interval', '3', '--val-interval', str(interval))
            payload = latest(cfg)
            payload['effective_config'] = dict(cfg, stop_after_iters=2)
            if interval == 3:
                payload['best'] = None
                payload['progress'].update(best=None, last_val_iter=0)
                self.assertIsNone(ck.referenced_best(payload, Path('.')))
            w = payload['window']
            w.update(updates=2, valid_pixels=2, sums=[1., 0., 0.], target=deepcopy(payload['target_totals']))
            w['matrix'][0][0] = 2
            ck.validate_latest(payload, cfg, identities(cfg)[1])
            w['target']['updates'] = 1
            with self.assertRaises(ValueError):
                ck.validate_latest(payload, cfg, identities(cfg)[1])

    def test_best_without_teacher_and_wrong_direction(self):
        cfg = dual()
        payload = latest(cfg)
        fields = ('format', 'version', 'run_id', 'initialization', 'source_identity', 'model_state_dict', 'best',
                  *ck.EMA_FIELDS)
        best = dict({k: payload[k] for k in fields}, kind='best')
        ck.validate_header(best, 'best', 'ema')
        for invalid in [dict(best, teacher_state_dict={}), dict(best, inference_role='teacher')]:
            with self.assertRaises(ValueError):
                ck.validate_header(invalid, 'best', 'ema')
        with self.assertRaises(ValueError):
            ck.validate_header(best, 'latest', 'ema')
        with patch.object(Path, 'is_symlink', return_value=False), patch.object(Path, 'is_file', return_value=True):
            self.assertIs(ck.referenced_best(payload, Path('.'), lambda *_: best), best)
            wrong = dict(best, adaptation_identity=identities(dual('A3'))[1]['adaptation'])
            with self.assertRaises(ValueError):
                ck.referenced_best(payload, Path('.'), lambda *_: wrong)


class SmokeTests(unittest.TestCase):
    def test_probe_requires_real_gradient_evidence(self):
        cfg = dual('A1', '--run-purpose', 'probe', '--pseudo-threshold', '0')
        last = latest(cfg)
        last['progress'].update(iter=1, target_updates=1)
        last['stream']['delivered'] = 1
        stats = dict(ema.empty_stats(), n_keep=1, n_valid=1, updates=1, target_updates=1,
                     class_counts=[1, 0, 0, 0, 0], loss_pixels=1, ce_sum=1., total_sum=1.)
        b = dict(iter=1, ema_updates=1, scheduler_step=1, alpha=.5, status='updated', attempted_batches=1,
                 all_ignore_batches=0, fp16_overflow_batches=0, source_samples=4, target_samples=4,
                 target_meta=dict.fromkeys(ema.META), teacher_attempted=True, target_updates=1,
                 positions=dict.fromkeys(('source', 'target'), dict(epoch=0, batch=1)),
                 teacher_check=dict(bn_counters=1, head_max_error=0., buffers_equal=True, eval_no_grad=True),
                 target_unlabeled=ema.summarize(stats, 1.), target_backward=True, target_contributed=True,
                 target_grad_norm=.2, target_grad_finite_nonzero=True)
        with patch('builtins.print'):
            self.assertEqual(check_ema_trace([b], cfg, last), [1])
        for change in (dict(target_grad_norm=0.), dict(target_grad_norm=math.nan), dict(target_backward=False),
                       dict(target_grad_finite_nonzero=False), dict(alpha=.9)):
            with self.assertRaises(ValueError):
                check_ema_trace([dict(b, **change)], cfg, last)

    def test_reject_wrong_teacher_digest(self):
        with self.assertRaisesRegex(ValueError, 'teacher prediction'):
            compare_ema(dict(initial_digest='a'), dict(initial_digest='a', saved_digest='b'), dict(initial_digest='a'))
