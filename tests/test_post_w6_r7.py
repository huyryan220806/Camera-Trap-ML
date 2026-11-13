"""CPU-only contract and synthetic training checks; no real images or GPU jobs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import copy
from contextlib import ExitStack
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from src.training import post_w6_r7 as r
from src.training import dino_probe as w5
from src.training import dino_w6 as w6
from scripts import post_w6_r7 as cli


def fixtures():
    rows = []
    for image in range(35):
        for crop in range(2 if image % 3 == 0 else 1):
            rows.append(dict(image_id=f'img{image}', crop_id=f'img{image}_crop{crop}', class_id=image % 8))
    generator = torch.Generator().manual_seed(111)
    x = torch.randn(len(rows), 384, generator=generator) * .1
    # Shared signal for all crops of the same class.
    for i, row in enumerate(rows):
        x[i, row['class_id']] += 2
    return dict(train=rows, val=copy.deepcopy(rows)), dict(train=x, val=x.clone()), {str(i): f'class{i}' for i in range(8)}


class R7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='r7_test_')
        self.root = Path(self.temp.name)
        self.c = copy.deepcopy(r.CONFIG)
        self.rows, self.features, self.cmap = fixtures()

    def tearDown(self):
        self.temp.cleanup()

    def test_recipe_and_protocol_pin_and_change_rejection(self):
        r.validate(w5.read_json(cli.CONFIG))
        protocol = w5.read_json(cli.PROTOCOL)
        self.assertEqual(protocol['budget'], self.c['budget'])
        self.assertFalse(protocol['official_test_allowed'])
        self.assertEqual(protocol['w6_attempts_added'], 0)
        for path, value in [('seed', 42), ('feature_dim', 768), ('epochs', 50), ('dropout', .1)]:
            changed = copy.deepcopy(self.c); changed[path] = value
            with self.assertRaises(ValueError):
                r.validate(changed)

    def test_parent_balanced_loss_matches_manual_and_partial_batch(self):
        logits = torch.randn(4, 8, requires_grad=True)
        targets = torch.tensor([0, 0, 1, 2])
        losses = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
        actual = w5.image_balanced_loss(logits, targets, [[0, 1], [2], [3]])
        expected = ((losses[0] + losses[1]) / 2 + losses[2] + losses[3]) / 3
        self.assertTrue(torch.equal(actual, expected))
        a = torch.autograd.grad(actual, logits, retain_graph=True)[0]
        b = torch.autograd.grad(expected, logits)[0]
        self.assertTrue(torch.equal(a, b))

    def test_resume_is_exact_and_epoch_metrics_are_same_mode(self):
        self.c.update(epochs=4, patience=5)
        full_head = r.new_head(self.c, 'cpu')
        full = r.fit_head(full_head, self.c, self.features, self.rows, self.cmap,
                          self.root / 'full', {'binding': 1}, 'cpu')
        r.fit_head(r.new_head(self.c, 'cpu'), self.c, self.features, self.rows, self.cmap,
                   self.root / 'resume', {'binding': 1}, 'cpu', stop_after=2)
        random.random(); torch.rand(17)
        head = r.new_head(self.c, 'cpu')
        restored = r.fit_head(head, self.c, self.features, self.rows, self.cmap,
                             self.root / 'resume', {'binding': 1}, 'cpu', resume=True)
        for key in ('head', 'best_head', 'optimizer', 'scheduler', 'rng', 'best_score', 'best_epoch', 'bad_epochs'):
            self.assertTrue(r.state_equal(full[key], restored[key]), key)
        self.assertEqual([v['lr_head'] for v in full['history']], [v['lr_head'] for v in restored['history']])
        for h in full['history']:
            self.assertEqual(h['train_eval_loss'], h['val_loss'])
            self.assertEqual(h['train_eval_macro_f1'], h['val_macro_f1'])
            self.assertEqual(h['train_images'], 35)
        self.assertEqual(full['history'][-1]['stop_reason'], 'max_epochs')
        with self.assertRaisesRegex(ValueError, 'Resume'):
            r.fit_head(r.new_head(self.c, 'cpu'), self.c, self.features, self.rows, self.cmap,
                       self.root / 'resume', {'binding': 2}, 'cpu', resume=True)

    def test_early_stop_tie_keeps_earliest_and_resume_does_not_reset(self):
        self.c.update(epochs=20, patience=2)
        self.c['optimizer']['lr'] = 0
        state = r.fit_head(r.new_head(self.c, 'cpu'), self.c, self.features, self.rows, self.cmap,
                           self.root / 'stop', {}, 'cpu')
        self.assertEqual((state['best_epoch'], state['epoch'], state['bad_epochs']), (1, 3, 2))
        resumed = r.fit_head(r.new_head(self.c, 'cpu'), self.c, self.features, self.rows, self.cmap,
                             self.root / 'stop', {}, 'cpu', resume=True)
        self.assertEqual(resumed['epoch'], 3)

    def test_eval_preserves_rng_modes_and_parameters(self):
        head = r.new_head(self.c, 'cpu'); head.train()
        before = w6.cpu_state(head); rng = w5.rng_state()
        result = r.evaluate_head(head, self.features['val'], self.rows['val'], self.cmap, self.c, 'cpu')
        self.assertTrue(head.training)
        self.assertTrue(r.state_equal(before, w6.cpu_state(head)))
        self.assertTrue(r.state_equal(rng, w5.rng_state()))
        self.assertEqual(result['metrics']['images'], 35)
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            r.evaluate_head(head, self.features['val'], self.rows['val'], self.cmap, self.c, 'cpu',
                            tick=lambda: (_ for _ in ()).throw(RuntimeError('interruption')))
        self.assertTrue(head.training)
        self.assertTrue(r.state_equal(rng, w5.rng_state()))

    def test_cache_identity_reuse_and_corruption_fail_closed(self):
        rows = self.rows['train']
        folder = self.root / 'cache'
        with patch.object(r, 'extract_features', return_value=self.features['train']) as extract:
            actual = r.cached_features(None, self.c, rows, {'b': 1}, folder, 'cpu')
            repeated = r.cached_features(None, self.c, rows, {'b': 1}, folder, 'cpu')
            self.assertEqual(extract.call_count, 1)
            self.assertTrue(torch.equal(actual, repeated))
            with self.assertRaisesRegex(ValueError, 'identity'):
                r.cached_features(None, self.c, rows, {'b': 2}, folder, 'cpu')
            (folder / '000000.pt').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'Corrupt'):
                r.cached_features(None, self.c, rows, {'b': 1}, folder, 'cpu')

    def test_extraction_returns_normal_frozen_features_without_augmentation(self):
        class Backbone(torch.nn.Module):
            def forward_features(self, x):
                return dict(x_norm_clstoken=x)
        calls = []
        def crops(rows, indices, config, root, training):
            calls.append(training)
            return self.features['train'][indices]
        with patch.object(w6, 'crop_batch', side_effect=crops):
            features = r.extract_features(Backbone(), self.c, self.rows['train'], 'cpu')
        self.assertFalse(features.is_inference())
        self.assertTrue(torch.equal(features, self.features['train']))
        self.assertTrue(calls and not any(calls))
        head = r.new_head(self.c, 'cpu'); head(features).sum().backward()
        self.assertTrue(all(p.grad is not None for p in head.parameters()))

    def test_smoke_binding_fails_if_stale_or_validation_was_used(self):
        good = dict(status='PASS', binding={'b': 1}, official_training=False, validation_inference=False,
                    test_opened=False, resume_exact=True, backbone_unchanged=True, strict_roundtrip=True)
        cli.check_smoke(good, {'b': 1})
        with self.assertRaises(ValueError):
            cli.check_smoke(good, {'b': 2})
        for key in ('validation_inference', 'test_opened', 'official_training'):
            changed = copy.deepcopy(good); changed[key] = True
            with self.assertRaises(ValueError):
                cli.check_smoke(changed, {'b': 1})

    def test_gpu_accounting_single_attempt_resume_and_unknown_session(self):
        folder = self.root / 'new_ledger'
        old = self.root / 'outputs/tv3_w6/usage.json'
        old.parent.mkdir(parents=True); old.write_bytes(b'historical ledger, untouched')
        with r.gpu_session('smoke', 'synthetic booking', folder, root=self.root):
            pass
        with self.assertRaises(ValueError):
            with r.gpu_session('smoke', 'synthetic booking', folder, root=self.root):
                pass
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            with r.gpu_session('train', 'synthetic booking', folder, root=self.root):
                raise RuntimeError('simulated')
        with self.assertRaises(ValueError):
            with r.gpu_session('train', 'synthetic booking', folder, root=self.root):
                pass
        with r.gpu_session('train', 'synthetic booking', folder, resume=True, root=self.root):
            pass
        with self.assertRaises(ValueError):
            with r.gpu_session('train', 'synthetic booking', folder, resume=True, root=self.root):
                pass
        with r.gpu_session('reload', 'synthetic booking', folder, root=self.root):
            pass
        usage = w5.read_json(folder / 'usage.json')
        self.assertEqual([s['status'] for s in usage['sessions']], ['COMPLETED', 'FAILED', 'COMPLETED', 'COMPLETED'])
        self.assertGreater(r.usage_total(usage), 0)
        self.assertEqual(sum(s['kind'] == 'train' and not s['resumed'] for s in usage['sessions']), 1)
        self.assertEqual(old.read_bytes(), b'historical ledger, untouched')
        for invalid in (None, -1, float('nan'), 10801):
            with self.assertRaises(ValueError):
                r.usage_total(dict(sessions=[dict(id='bad', seconds=invalid)]))
        with self.assertRaises(ValueError):
            r.usage_total(dict(sessions=[dict(id='a', seconds=1)] * 2))

    def test_atomic_torch_retries_only_access_denied_without_deleting(self):
        denied = PermissionError('Windows lock'); denied.winerror = 5
        with patch.object(w5, 'atomic_torch', side_effect=[denied, None]) as write, patch.object(r.time, 'sleep') as sleep:
            r.atomic_torch(self.root / 'x.pt', {})
            self.assertEqual(write.call_count, 2); sleep.assert_called_once_with(.05)
        with patch.object(w5, 'atomic_torch', side_effect=denied) as write, patch.object(r.time, 'sleep'):
            with self.assertRaises(PermissionError):
                r.atomic_torch(self.root / 'x.pt', {})
            self.assertEqual(write.call_count, 6)
        with patch.object(w5, 'atomic_torch', side_effect=OSError('disk full')) as write:
            with self.assertRaises(OSError):
                r.atomic_torch(self.root / 'x.pt', {})
            self.assertEqual(write.call_count, 1)

    def test_distinct_checkpoint_strict_load_and_checksum(self):
        head = r.new_head(self.c, 'cpu')
        fake = torch.nn.Linear(384, 384).requires_grad_(False).eval()
        checkpoint = self.root / 'package.pt'
        value = dict(format=r.FORMAT, config=self.c, binding={'config_sha256': w6.digest(self.c)},
                     backbone_config={'model': {}}, backbone=fake.state_dict(), head=head.state_dict())
        r.atomic_torch(checkpoint, value)
        with patch.object(w5, 'load_backbone', return_value=fake):
            _, restored, _ = r.load_package(checkpoint, w5.sha(checkpoint), self.root)
            self.assertTrue(r.state_equal(head.state_dict(), restored.state_dict()))
            with self.assertRaisesRegex(ValueError, 'SHA'):
                r.load_package(checkpoint, 'bad', self.root)
            value['head']['weight'] = torch.zeros(8, 768)
            r.atomic_torch(checkpoint, value)
            with self.assertRaises(RuntimeError):
                r.load_package(checkpoint, w5.sha(checkpoint), self.root)

    def test_package_checks_reload_and_archive_hashes_cpu_only(self):
        run = self.root / 'run'; run.mkdir()
        base = self.root / 'out'; base.mkdir()
        with patch.multiple(cli, ROOT=self.root, RUN=run, BASE=base, R6_VAL=self.root / 'r6.json'):
            w5.atomic_json(run / 'status.json', {'status': 'TRAINED_AWAITING_RELOAD'})
            w5.atomic_json(run / 'reload01.json', {'status': 'FAIL'})
            with self.assertRaises(ValueError):
                cli.package(SimpleNamespace())
            val = r.evaluate_head(r.new_head(self.c, 'cpu'), self.features['val'], self.rows['val'], self.cmap, self.c, 'cpu')
            w5.atomic_json(cli.R6_VAL, val)
            state = r.fit_head(r.new_head(self.c, 'cpu'), self.c, self.features, self.rows, self.cmap,
                               run, {}, 'cpu', stop_after=1)
            checkpoint = run / 'best_model.pt'; checkpoint.write_bytes(b'synthetic checkpoint for archive only')
            sha = w5.sha(checkpoint)
            binding = dict(source_index={'files_sha256': {}}, config_sha256=w6.digest(self.c))
            for name, value in [('validation.json', val), ('reload01.predictions.json', val),
                ('status.json', {'status': 'COMPLETED_PENDING_INDEPENDENT_REVIEW', 'checkpoint_sha256': sha}),
                ('metrics.json', {'best_epoch': 1}), ('binding.json', binding), ('smoke.json', {'status': 'PASS'}),
                ('class_map.json', self.cmap), ('usage.json', {'sessions': []})]:
                w5.atomic_json(run / name, value)
            w5.atomic_json(run / 'reload01.json', dict(status='PASS', passed=True, exact_predictions_and_metrics=True,
                binding=binding, checkpoint_sha256=sha, predictions_sha256=w5.sha(run / 'reload01.predictions.json')))
            w5.atomic_json(base / 'usage.json', dict(sessions=[dict(id='one', kind='train', resumed=False, seconds=1)]))
            with patch.object(cli, 'R6_VAL_SHA', w5.sha(cli.R6_VAL)):
                cli.package(SimpleNamespace())
            result = w5.read_json(self.root / 'reports/tv3/post_w6_r7/package.json')
            self.assertEqual(w5.sha(result['zip_path']), result['zip_sha256'])
            self.assertEqual(w5.read_json(run / 'handoff.json')['tv2_independent_review'], 'PENDING')
            with self.assertRaisesRegex(ValueError, 'Output exists'):
                cli.package(SimpleNamespace())

    def test_cli_smoke_train_reload_package_end_to_end_on_synthetic_cpu_features(self):
        """Exercise orchestration with real head training and mocked GPU/data boundary only."""
        original_root = cli.ROOT
        fake = torch.nn.Linear(384, 384).requires_grad_(False).eval()
        base, run, smoke = self.root / 'out', self.root / 'run', self.root / 'smoke'
        source = dict(commit='synthetic-commit', files_sha256={})
        for relative in r.SOURCE_FILES:
            path = self.root / relative; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((original_root / relative).read_bytes())
            source['files_sha256'][relative] = w5.sha(path)
        binding = dict(config_sha256=w6.digest(self.c), source_index=source)
        rows_by_id = {row['crop_id']: self.features['train'][i] for i, row in enumerate(self.rows['train'])}
        def features(backbone, c, rows, device, tick=lambda: None, root=None):
            tick()
            return torch.stack([rows_by_id[v['crop_id']] for v in rows])
        orig_head, orig_fit, orig_eval, orig_load, orig_session = r.new_head, r.fit_head, r.evaluate_head, r.load_package, r.gpu_session
        def fit(*args, **kwargs):
            a = list(args); a[7] = 'cpu'
            kwargs.setdefault('stop_after', 2)
            return orig_fit(*a, **kwargs)
        def evaluate(*args, **kwargs):
            a = list(args); a[5] = 'cpu'
            return orig_eval(*a, **kwargs)
        baseline = orig_eval(orig_head(self.c, 'cpu'), self.features['val'], self.rows['val'], self.cmap, self.c, 'cpu')
        baseline_path = self.root / 'r6.json'; w5.atomic_json(baseline_path, baseline)
        with ExitStack() as stack:
            stack.enter_context(patch.multiple(cli, ROOT=self.root, BASE=base, RUN=run, SMOKE=smoke,
                PROTOCOL=self.root / 'configs/post_w6/R7.protocol.json', R6_VAL=baseline_path, R6_VAL_SHA=w5.sha(baseline_path)))
            stack.enter_context(patch.object(cli, 'context', return_value=(self.c, self.rows, self.cmap, binding)))
            stack.enter_context(patch.object(w6, 'verify_pixels', return_value=35))
            stack.enter_context(patch.object(r, 'backbone_from_r0', return_value=(fake, self.cmap, {'model': {}})))
            stack.enter_context(patch.object(w5, 'load_backbone', return_value=fake))
            stack.enter_context(patch.object(r, 'new_head', side_effect=lambda c, device: orig_head(c, 'cpu')))
            stack.enter_context(patch.object(r, 'fit_head', side_effect=fit))
            stack.enter_context(patch.object(r, 'evaluate_head', side_effect=evaluate))
            stack.enter_context(patch.object(r, 'extract_features', side_effect=features))
            stack.enter_context(patch.object(r, 'cached_features', side_effect=lambda backbone, c, rows, binding, folder, device, tick:
                features(backbone, c, rows, 'cpu', tick)))
            stack.enter_context(patch.object(r, 'load_package', side_effect=lambda path, sha, repo, device: orig_load(path, sha, repo, 'cpu')))
            stack.enter_context(patch.object(r, 'gpu_session', side_effect=lambda kind, booking, folder, resume=False:
                orig_session(kind, booking, folder, resume, self.root)))
            stack.enter_context(patch.object(cli, 'emit'))
            cli.smoke(SimpleNamespace(booking='synthetic CPU smoke'))
            receipt = w5.read_json(smoke / 'receipt.json')
            self.assertEqual(receipt['status'], 'PASS')
            self.assertFalse(receipt['validation_inference'])
            with patch.object(cli.os, 'getpid', return_value=101):
                cli.train(SimpleNamespace(booking='synthetic CPU train', resume=False))
            self.assertEqual(w5.read_json(run / 'status.json')['status'], 'TRAINED_AWAITING_RELOAD')
            with self.assertRaisesRegex(ValueError, 'Run already exists'):
                cli.train(SimpleNamespace(booking='synthetic duplicate', resume=False))
            with patch.object(cli.os, 'getpid', return_value=102):
                cli.reload_model(SimpleNamespace(booking='synthetic CPU reload'))
            self.assertTrue(w5.read_json(run / 'reload01.json')['exact_predictions_and_metrics'])
            cli.package(SimpleNamespace())
            handoff = w5.read_json(run / 'handoff.json')
            self.assertEqual(handoff['checkpoint_format'], r.FORMAT)
            self.assertEqual(handoff['post_w6_training_attempts'], 1)
            self.assertFalse(handoff['test_opened'])


if __name__ == '__main__':
    unittest.main()
