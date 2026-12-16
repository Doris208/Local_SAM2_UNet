"""Production training boundaries with scalar arithmetic and call recorders only."""

from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_uda_config import EXPECTED, filename
from uda.extensions import feature_levels, filter_pixels
from uda import checkpoint as ck, ema
from uda.config import PROJECT
from uda.runner import Session, run_updates, source_stream
from uda.train_config import parser, resolve, check_shared_source, EMA_RECIPE


try:
    import torch
except ImportError:
    torch = None


def config(*extra):
    return resolve(parser().parse_args([filename('A1'), '--mode', 'ema', *extra]))[1]


def target(spec, n=3):
    meta = {k: [spec.get(k, 'id')]*n for k in ema.META}
    def tensor(shape, dtype):
        x = NS(shape=shape, device='cpu', dtype=dtype, is_floating_point=lambda: dtype == 'float')
        x.to = lambda **kwargs: x
        return x
    return dict(meta=meta, weak=tensor((n, 3, 4, 2), 'float'), strong=tensor((n, 3, 4, 2), 'float'),
                valid_mask=tensor((n, 4, 2), 'torch.bool'))


class Plans(unittest.TestCase):
    def test_sixteen_plans_and_streams(self):
        paths = set()
        for key, (direction, source, sv, dest, tv) in EXPECTED.items():
            for mode in ('source_only', 'ema'):
                args = [filename(key), '--mode', mode, '--plan']
                result = subprocess.check_output([sys.executable, '-B', '-S', 'tools/train.py', *args], cwd=PROJECT)
                cfg = json.loads(result)
                self.assertFalse(cfg['runtime_checked'])
                self.assertTrue(cfg['source']['active'])
                self.assertEqual((cfg['task_id'], cfg['name_dataset'], cfg['source']['domain'], cfg['source']['view'],
                                  cfg['target']['domain'], cfg['target']['view'], cfg['target']['active']),
                                 (key, direction, source, sv, dest, tv, mode == 'ema'))
                self.assertTrue(cfg['work_dir'].endswith(f'/work_dirs/{direction}/{direction}_sam2_unet_{mode}'))
                paths.add(cfg['work_dir'])
                task = resolve(parser().parse_args(args))[0]
                factory = Mock()
                with patch.object(Path, 'stat', side_effect=AssertionError), patch.object(Path, 'open', side_effect=AssertionError):
                    source_stream(task, cfg, factory)
                kwargs = factory.call_args.kwargs
                self.assertEqual(kwargs['mode'], mode)
                if mode == 'ema':
                    self.assertEqual(kwargs['target_batch_size'], 4)
                    self.assertEqual(cfg['ema']['pseudo_threshold'], .968)
                    self.assertEqual(ema.check_target(target(cfg['target']), cfg['target']), 3)
                else:
                    self.assertNotIn('ema', cfg)
                    self.assertNotIn('target_batch_size', kwargs)
        self.assertEqual(len(paths), 16)

    def test_recipe_and_priority(self):
        self.assertEqual(config('--source-batch-size', '2')['ema']['target_batch_size'], 2)
        cfg = config('--source-batch-size', '2', '--target-batch-size', '3', '--pseudo-threshold', '0',
                     '--run-purpose', 'probe', '--ema-alpha-max', '.2', '--lambda-target', '0')
        self.assertEqual([cfg['ema'][k] for k in ('target_batch_size', 'pseudo_threshold', 'lambda_target', 'alpha_max')],
                         [3, 0., 0., .2])
        self.assertNotIn('target_batch_size', cfg['data'])
        with self.assertRaises(ValueError):
            check_shared_source(filename('A1'), filename('A3'), '--mode', 'ema')
        original = Path.read_text
        for line in ('lambda_target = False', 'unknown = 1', 'buffer_policy = "mean"', 'target_batch_size = True'):
            raw = original(EMA_RECIPE, encoding='utf-8')
            raw = '\n'.join(x for x in raw.splitlines() if not x.startswith(line.split()[0])) + '\n' + line
            with patch.object(Path, 'read_text', lambda p, **kw: raw if p == EMA_RECIPE else original(p, **kw)):
                with self.assertRaises(ValueError):
                    config()
                self.assertNotIn('ema', resolve(parser().parse_args([filename('A1')]))[1])

    def test_invalid_options(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            config('--pseudo-threshold', '.9', '--pseudo-threshold', '.8')
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            config('--mode', 'source_only')
        for flag, value in [('ema-alpha-max', '1'), ('ema-alpha-max', '-.1'), ('pseudo-threshold', '0'),
                            ('pseudo-threshold', '1.2'), ('lambda-target', 'nan'), ('lambda-target', '-1'),
                            ('target-batch-size', '-1'), ('pseudo-threshold', 'inf'), ('run-purpose', 'train')]:
            args = ['--'+flag, value]
            with self.assertRaises(ValueError):
                resolve(parser().parse_args([filename('A1'), *args]))
            if flag != 'run-purpose':
                with self.assertRaises(ValueError):
                    config(*args)

    def test_target_contract(self):
        spec = config()['target']
        clean = target(spec)
        wrong = deepcopy(clean)
        wrong['strong'].shape = (3, 3, 3, 2)
        for bad in (None, {}, dict(clean, label=0), wrong, dict(clean, meta=dict(clean['meta'], label=['x']*3)),
                    target(dict(spec, view='rgb'))):
            with self.assertRaises(ValueError):
                ema.check_target(bad, spec)

    def test_missing_target_and_nonfinite_context(self):
        cfg = config()
        session = Mock(lr=.1)
        session.update.side_effect = FloatingPointError('Non-finite teacher logits')
        stream = Mock(delivered=1)
        stream.__next__ = Mock(side_effect=[dict(source=dict(meta=dict(stem=['s'])), target=t)
                                            for t in (None, target(cfg['target']))])
        for expected in ('unlabeled', 'Non-finite teacher'):
            with self.assertRaisesRegex(RuntimeError, f'A1/.*delivered=1.*s.*{expected}'):
                run_updates(cfg, stream, ck.initial_progress('ema'), session)
        session.update.assert_called_once()
        session.after_update.assert_not_called()


class Scalar:
    shape, dtype, device, grad = (), 'float', 'cpu', None

    def __init__(self, value, train=True):
        self.value, self.requires_grad = value, train

    def untyped_storage(self):
        return NS(data_ptr=lambda: id(self))

    def mul_(self, rate):
        self.value *= rate
        return self

    def add_(self, other, alpha):
        self.value += other.value * alpha

    def copy_(self, other):
        self.value = other.value


class State:
    training = True

    def __init__(self):
        self.params = dict(head=Scalar(2), frozen=Scalar(1, False))
        self.buffers = dict(mean=Scalar(0), num_batches_tracked=Scalar(0))
        self.buffers['num_batches_tracked'].dtype = 'int64'

    def parameters(self):
        return self.params.values()

    def named_parameters(self):
        return self.params.items()

    def named_buffers(self):
        return self.buffers.items()

    def modules(self):
        return [self]

    def requires_grad_(self, enabled):
        for p in self.parameters():
            p.requires_grad = enabled

    def eval(self):
        self.training = False


class TeacherTests(unittest.TestCase):
    def test_copy_freeze_buffer_and_names(self):
        s = State()
        t = ema.clone_teacher(s, lambda a, b: a.value == b.value)
        self.assertTrue(s.training and not t.training and not any(p.requires_grad for p in t.parameters()))
        s.params['frozen'].value = 7
        s.buffers['mean'].value = .42
        s.buffers['num_batches_tracked'].value = 10
        self.assertEqual(t.params['frozen'].value, 1)
        self.assertEqual([ema.alpha(i, .999) for i in (1, 2, 3)], [.5, 1-1/3, .75])
        self.assertEqual(ema.alpha(10000, .999), .999)
        for step, value in enumerate((4, 6), 1):
            s.params['head'].value = value
            ema.update_teacher(s, t, ema.alpha(step, .999), NS(no_grad=nullcontext))
            self.assertAlmostEqual(t.params['head'].value, step + 2)
            self.assertEqual(t.params['frozen'].value, 1)
            self.assertEqual([x.value for x in t.buffers.values()], [.42, 10])
        t.params['other'] = t.params.pop('head')
        with self.assertRaises(ValueError):
            ema.update_teacher(s, t, .5, NS(no_grad=nullcontext))

    def test_only_student_validated(self):
        session = Session.__new__(Session)
        session.model, session.teacher = State(), ema.clone_teacher(State())
        session.cfg, session.work, session.p = config(), PROJECT, dict(iter=2)
        session.criterion, session.device, session.colors, session.pretrained_eval = None, None, None, []
        session.baseline, session.torch = Mock(), Mock()
        session.baseline.validate.return_value = ({}, {})
        loader = object()
        session.validate(loader)
        self.assertEqual(session.baseline.validate.call_args.args[:2], (session.model, loader))
        session.baseline.set_train_mode.assert_called_once_with(session.model, [])
        ema.check_teacher(session.teacher)

    def test_loop_skip_and_ema_order(self):
        cfg = config('--max-iters', '2', '--precision', 'fp16', '--log-interval', '2', '--val-interval', '2')
        p, history = ck.initial_progress('ema'), []
        session = Session.__new__(Session)
        session.cfg, session.p, session.model, session.audit = cfg, p, State(), False
        session.teacher = ema.clone_teacher(session.model)
        session.torch, session.updates = NS(no_grad=nullcontext), 0
        session.optimizer = NS(param_groups=[dict(lr=1.)])
        session.scheduler = NS(last_epoch=0)
        def schedule():
            session.scheduler.last_epoch += 1
            history.append(('lr', session.teacher.params['head'].value))
        session.scheduler.step = schedule
        session.record_batch, session.event, session.save, session.log_window = Mock(), Mock(), Mock(), Mock()
        session.run_id = 'r'
        session.validate = Mock(return_value=(dict(val_tile_valid_pixels=1, val_tile_mIoU=.5), {}))

        class Stream:
            delivered = 0
            source_val_loader = object()

            def __next__(self):
                self.delivered += 1
                return dict(source=dict(meta=dict(stem=['a', 'b'])), target=target(cfg['target']))

        stream = Stream()
        def update(src, dest):
            history.append(('before', session.teacher.params['head'].value))
            reason = ['all_ignore', None, 'fp16_overflow', None][stream.delivered-1]
            if not reason:
                session.model.params['head'].value += 2
            return int(reason != 'all_ignore'), reason, None
        session.update = update
        self.assertEqual(run_updates(cfg, stream, p, session), 'completed')
        self.assertEqual(history[:-1], [('before', 2), ('before', 2), ('lr', 3), ('before', 3), ('before', 3)])
        self.assertEqual(history[-1][0], 'lr')
        self.assertAlmostEqual(history[-1][1], 4)
        self.assertEqual((p['source_samples'], p['target_samples'], p['ema_updates'], p['target_updates']), (8, 12, 2, 0))
        session.validate.assert_called_once_with(stream.source_val_loader)
        session.save.assert_called_once_with(True)


class ObjectiveTests(unittest.TestCase):
    def test_threshold_and_class_zero(self):
        # Scalar comparison recorder mirrors elementwise logical operations.
        class Mask(int):
            def __and__(self, other):
                return Mask(bool(self) and other)

            def __invert__(self):
                return not self

        result = []
        for y, c, v in zip(range(5), [.75, .74, .99, .90], [True, True, False, True]):
            label = 4 if y == 3 else y
            pixel = NS(masked_fill=lambda drop, ignore: ignore if drop else label)
            result.append(ema.select_pixels(c, pixel, Mask(v), .75)[1])
        self.assertEqual(result, [0, 255, 255, 4])
        stats = dict(ema.empty_stats(), updates=1, target_updates=1, n_valid=3, n_keep=2,
                     loss_pixels=2, class_counts=[result.count(i) for i in range(5)], ce_sum=2+4,
                     source_sum=1.5, total_sum=3.)
        report = ema.summarize(stats, .5)
        self.assertEqual((report['coverage'], report['class_counts'], report['loss_target']), (2/3, [1, 0, 0, 0, 1], 3))
        self.assertIsNone(ema.summarize(ema.empty_stats(), 1.)['coverage'])

    def test_target_branch_and_denominators(self):
        cfg = config()
        pair = target(cfg['target'])
        for valid, kept, weight in [(0, 0, 1), (3, 0, 1), (3, 2, 0), (3, 2, .5)]:
            cfg['ema']['lambda_target'] = weight
            stats = dict(ema.empty_stats(), updates=1, n_valid=valid, n_keep=kept,
                         class_counts=[kept//2, 0, 0, 0, kept//2], zero_accept_batches=int(not kept))
            with patch.object(ema, 'check_tensor'), patch.object(ema, 'predict', return_value=('ids', stats)) as pred, \
                    patch.object(ema, 'target_loss', return_value=(3., 6.)) as loss, \
                    patch.object(ema, 'target_backward', return_value={}) as backward:
                s, _ = ema.target_step('student', 'teacher', pair, cfg, 'cpu', None, 1.5)
                pred.assert_called_once_with('teacher', pair['weak'], pair['valid_mask'], .968, 'bf16')
                ema.validate_stats(s, 1, weight)
                if kept and weight:
                    loss.assert_called_once_with('student', pair['strong'], 'ids', 2, 'bf16')
                    backward.assert_called_once_with('student', 1.5, None, False)
                    self.assertEqual(ema.summarize(s, weight)['loss_total'], 3.)
                else:
                    loss.assert_not_called()
                    backward.assert_not_called()
                    self.assertEqual(s['total_sum'], 1.5)

    def test_main_ce_sum_only(self):
        logits, pseudo = Mock(), Mock()
        from unittest.mock import MagicMock
        ce = MagicMock()
        ce.__truediv__.side_effect = lambda n: 6/n
        ce.detach.return_value.item.return_value = 6.
        student = Mock(return_value=(logits, object(), object()))
        strong = NS(shape=(3, 3, 4, 2), device='cpu')
        functional = Mock(cross_entropy=Mock(return_value=ce))
        modules = {'torch': NS(nn=NS(functional=functional)), 'torch.nn': NS(functional=functional),
                   'torch.nn.functional': functional, 'train': NS(autocast=lambda _: nullcontext())}
        with patch.dict(sys.modules, modules), patch.object(ema, 'check_tensor'):
            self.assertEqual(ema.target_loss(student, strong, pseudo, 2, 'fp32'), (3., 6.))
        functional.cross_entropy.assert_called_once_with(logits.float(), pseudo.long(), ignore_index=255, reduction='sum')

    def test_single_commit_and_overflow(self):
        for scales in (None, [8, 8], [8, 4]):
            session = Session.__new__(Session)
            session.cfg, session.p, session.audit = config(), ck.initial_progress('ema'), False
            session.baseline, session.optimizer, session.torch = Mock(), Mock(), Mock()
            session.device, session.model, session.teacher = 'cpu', Mock(), Mock()
            session.criterion, session.totals, session.confusion = Mock(), Mock(), Mock()
            session.scaler = Mock() if scales else None
            if scales:
                session.scaler.get_scale.side_effect = scales
            session.target_totals, session.target_window = ema.empty_stats(), ema.empty_stats()
            session.baseline.batch_valid_pixels.side_effect = [5, 0]
            calls = []
            supervised = Mock()
            supervised.detach.return_value.item.return_value = 1.
            session.optimizer.zero_grad.side_effect = lambda **kw: calls.append('zero')
            def target_step(*args):
                calls.append('weak')
                ema.backward('weighted', session.scaler)
                return dict(ema.empty_stats(), updates=1, target_updates=1), {}
            if scales:
                session.scaler.scale.side_effect = lambda x: NS(backward=lambda: calls.append(x))
                session.scaler.step.side_effect = lambda opt: calls.append('step')
            else:
                session.optimizer.step.side_effect = lambda: calls.append('step')
            with patch('uda.runner.source_loss', return_value=(supervised, 1, 2, 3)) as source, \
                    patch.object(ema, 'target_step', side_effect=target_step), \
                    patch.object(ema, 'backward', side_effect=None if scales else lambda x, _: calls.append(x),
                                 wraps=ema.backward):
                skipped = session.update({}, {})[1]
                self.assertEqual(calls, ['zero', supervised, 'weak', 'weighted', 'step'])
                self.assertEqual(skipped, 'fp16_overflow' if scales == [8, 4] else None)
                self.assertEqual(session.p['target_updates'], int(not skipped))
                self.assertEqual(session.update({}, {}), (0, 'all_ignore', None))
                self.assertIsNone(session.batch_stats)
                source.assert_called_once()
                session.optimizer.zero_grad.assert_called_once()
                if scales:
                    session.scaler.update.assert_called_once()
                    session.optimizer.step.assert_not_called()
                else:
                    session.optimizer.step.assert_called_once()

    def test_hook_only_around_target_backward(self):
        student, loss = Mock(), Mock()
        grad = Mock()
        grad.detach.return_value.float.return_value.norm.return_value.item.return_value = .25
        hook = student.head.weight.register_hook
        loss.backward.side_effect = lambda: hook.call_args.args[0](grad)
        evidence = ema.target_backward(student, loss, None, True)
        self.assertEqual(evidence, dict(target_grad_finite_nonzero=True, target_grad_norm=.25))
        hook.return_value.remove.assert_called_once()

    def test_window_means_and_diagnostic_reset(self):
        session = Session.__new__(Session)
        session.cfg = config('--lambda-target', '.5')
        session.torch, session.baseline, session.confusion = Mock(), Mock(), Mock()
        session.baseline.cuda_memory.return_value = {}
        session.totals = Mock()
        session.totals.compute.return_value = dict(loss=1.5)
        session.device, session.updates, session.seconds = 'cpu', 2, .1
        session.diagnostics = dict(no_gradient=0, concentrated=1)
        session.event = Mock()
        session.target_window = dict(ema.empty_stats(), updates=1, target_updates=1, n_valid=3, n_keep=2,
                                     loss_pixels=2, class_counts=[2, 0, 0, 0, 0], ce_sum=6., source_sum=1.5, total_sum=3.)
        ema.accumulate(session.target_window, dict(ema.empty_stats(), updates=1, n_valid=7, zero_accept_batches=1,
                                                  source_sum=1.5, total_sum=1.5))
        session.log_window()
        event = session.event.call_args.kwargs
        self.assertEqual(event['warnings'], ['concentrated'])
        self.assertEqual((event['window']['coverage'], event['window']['loss_total']), (.2, 2.25))
        self.assertEqual(session.target_window, ema.empty_stats())


class CallbackTests(unittest.TestCase):
    def test_disabled(self):
        levels = tuple(object() for _ in range(4))
        self.assertIs(feature_levels(levels), levels)
        self.assertIs(filter_pixels(None, None, None, levels), levels)

    @unittest.skipIf(torch is None, 'Tensor-only extension contract')
    def test_levels(self):
        levels = tuple(torch.ones(1, 1, 1, 1, requires_grad=True) for _ in range(4))
        self.assertIs(feature_levels(levels, lambda x, ctx: x, training=True), levels)
        with self.assertRaises(ValueError):
            feature_levels(levels, lambda x, ctx: tuple(v.detach() for v in x))
        with self.assertRaises(ValueError):
            feature_levels(levels, lambda x, ctx: x[:-1])

    @unittest.skipIf(torch is None, 'Tensor-only extension contract')
    def test_keep_before_ignore(self):
        confidence = torch.tensor([[[.75, .74, .99, .90]]])
        classes = torch.tensor([[[0, 1, 2, 4]]])
        valid = torch.tensor([[[True, True, False, True]]])
        kwargs = (confidence, classes, valid, .75)
        initial = ema.select_pixels(*kwargs)
        self.assertEqual(initial[1].flatten().tolist(), [0, 255, 255, 4])
        def observe(c, y, mask, keep, counts):
            self.assertEqual(y.flatten().tolist(), [0, 1, 2, 4])
            self.assertEqual(counts, dict(n_valid=3, n_keep=2))
            return keep
        self.assertTrue(torch.equal(initial[1], ema.select_pixels(*kwargs, mask_hook=observe)[1]))
        _, ids = ema.select_pixels(*kwargs, mask_hook=lambda *args: torch.ones_like(valid))
        self.assertEqual(ids.flatten().tolist(), [0, 1, 255, 4])
        with self.assertRaises(ValueError):
            ema.select_pixels(*kwargs, mask_hook=lambda *args: classes)
