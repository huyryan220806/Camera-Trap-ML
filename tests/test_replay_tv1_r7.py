"""CPU-only tests. Synthetic evaluation is never an actual R7 replay receipt."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from src.training import dino_probe as old
from src.training import replay_tv1_r7 as r


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            r.write(path, value)
        return path

    def result(self):
        rows = [dict(crop_id=str(i), image_id=str(i // 2), class_id=i // 2) for i in range(4)]
        cmap = {str(i): 'class' + str(i) for i in range(8)}
        return old.evaluate_logits(torch.arange(32).reshape(4, 8).float() / 100, rows, cmap)

    def test_pairing_by_id_not_position_and_tiny_delta_not_hidden(self):
        expected = self.result(); actual = copy.deepcopy(expected)
        actual['crop_predictions'].reverse(); actual['image_predictions'].reverse()
        self.assertTrue(r.compare(expected, actual)['meets_original_numeric_thresholds'])
        actual['crop_predictions'][0]['logits'][0] += 2e-6
        self.assertFalse(r.compare(expected, actual)['meets_original_numeric_thresholds'])

    def test_missing_duplicate_gt_and_nonfinite_vectors_rejected(self):
        expected = self.result()
        for kind in ('missing', 'duplicate', 'gt', 'nonfinite'):
            actual = copy.deepcopy(expected)
            if kind == 'missing': actual['crop_predictions'].pop()
            if kind == 'duplicate': actual['crop_predictions'].append(actual['crop_predictions'][0])
            if kind == 'gt': actual['crop_predictions'][0]['y_true'] = 7
            if kind == 'nonfinite': actual['crop_predictions'][0]['logits'][0] = float('nan')
            with self.assertRaises(ValueError, msg=kind):
                r.compare(expected, actual)

    def test_inference_preserves_mixed_modes_rng_and_weights(self):
        from sklearn import metrics as _metrics
        model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Dropout(.5))
        model.train(); model[0].eval()
        modes = [m.training for m in model.modules()]
        before = r.state_sha(model)
        rng = torch.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, 'synthetic'):
            with r.inference_state(model, old):
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertTrue(all(not m.training for m in model.modules()))
                torch.rand(9)
                raise RuntimeError('synthetic')
        self.assertEqual([m.training for m in model.modules()], modes)
        self.assertEqual(before, r.state_sha(model))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_output_exists_and_wrong_checkpoint_fail_before_import(self):
        checkpoint = self.put('checkpoint.pt', b'fake')
        output = self.root / 'out'; output.mkdir()
        args = SimpleNamespace(intake_root=str(self.root / 'intake'), checkpoint=str(checkpoint),
            checkpoint_sha256='wrong', output=str(output), data_root=str(self.root), manifest_root=None)
        with patch.object(r, 'load_original') as loader:
            with self.assertRaisesRegex(ValueError, 'checkpoint SHA'):
                r.replay(args)
            loader.assert_not_called()
            args.checkpoint_sha256 = r.BEST_SHA
            with patch.object(r, 'BEST_SHA', r.sha(checkpoint)):
                args.checkpoint_sha256 = r.sha(checkpoint)
                with self.assertRaisesRegex(ValueError, 'Output exists'):
                    r.replay(args)
            loader.assert_not_called()

    def test_source_hash_mismatch_and_path_escape_rejected(self):
        self.put('source.py', b'original')
        binding = {'source': {'files': {'source.py': 'bad'}}}
        with self.assertRaisesRegex(ValueError, 'Original source mismatch'):
            r.verify_source(self.root, binding)
        for name in ('../escape', '/absolute', 'C:/escape', 'a\\b'):
            with self.assertRaises(ValueError): r.confined(self.root, name)

    def test_evaluate_partial_batch_multi_crop_and_finite_scores(self):
        rows = [dict(crop_id=str(i), image_id=str(i // 2), class_id=i // 2) for i in range(5)]
        cmap = {str(i): 'class' + str(i) for i in range(8)}
        model = torch.nn.Linear(2, 8); model.train()
        seen = []
        def logits(model, c, rows, device, root, tick):
            self.assertFalse(model.training)
            self.assertTrue(torch.is_inference_mode_enabled())
            chunks = []
            for start in range(0, len(rows), 2):
                tick(); seen.append(len(rows[start:start+2]))
                chunks.append(model(torch.ones(len(rows[start:start+2]), 2)))
            return torch.cat(chunks)
        before = r.state_sha(model)
        result = r.evaluate(model, {}, rows, cmap, 'cpu', self.root,
            SimpleNamespace(validation_logits=logits), old, lambda: None)
        self.assertEqual(seen, [2, 2, 1])
        self.assertEqual((result['metrics']['images'], result['metrics']['crops']), (3, 5))
        self.assertIn('y_pred', result['crop_predictions'][0])
        self.assertTrue(model.training)
        self.assertEqual(r.state_sha(model), before)

    def run_fixture(self, runtime_diff):
        """Exercise CLI orchestration with synthetic model/data and hashed fixture inputs."""
        root = self.root / 'intake'; run = root / r.RUN_REL
        cmap = {str(i): 'class' + str(i) for i in range(8)}
        config = dict(seed=43, preprocessing={'frozen': True}, runtime={'device': 'cuda'})
        datasets = {}
        for split, parents, crops in [('train', 4246, 4729), ('val', 600, 680)]:
            datasets[split] = [dict(image_id=f'{split}{i}', crop_id=f'{split}{i}_0', class_id=i % 8) for i in range(parents)]
            datasets[split] += [dict(image_id=f'{split}{i}', crop_id=f'{split}{i}_1', class_id=i % 8) for i in range(crops-parents)]
        model = torch.nn.Linear(2, 8)
        weights = copy.deepcopy(model.state_dict())
        def logits(model, c, rows, device, root, tick):
            self.assertFalse(model.training); self.assertTrue(torch.is_inference_mode_enabled())
            tick()
            return model(torch.ones(len(rows), 2))
        with torch.inference_mode():
            reference = old.evaluate_logits(model(torch.ones(680, 2)), datasets['val'], cmap)
            train_result = old.evaluate_logits(model(torch.ones(4729, 2)), datasets['train'], cmap)
        receipt = dict(current_lock_status='OFFICIALLY_APPROVED_BY_TV2', release_provenance_sha256='exp')
        receipt_path = self.put('intake/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json', receipt)
        gate = dict(files={}, expansion={'files': {}}, data_acceptance_sha256=r.sha(receipt_path))
        binding = dict(source={'files': {}}, config=config, data=gate, class_map=cmap,
                       runtime={'execution_device': 'cpu', 'test_env': 'original'})
        self.put('intake/' + str(r.RUN_REL / 'binding.json'), binding)
        self.put('intake/' + str(r.RUN_REL / 'config.json'), config)
        self.put('intake/' + str(r.RUN_REL / 'validation.json'), reference)
        self.put('intake/' + str(r.RUN_REL / 'train_log.json'), [dict(epoch=11, train_eval={k:train_result['metrics'][k]
                 for k in ('accuracy','macro_f1','image_balanced_crop_ce','images','crops')})])
        self.put('intake/' + str(r.RUN_REL / 'last_model.pt'), b'historical resume')
        self.put('intake/outputs/post_w6/usage.json', {'historical': 'unchanged'})
        checkpoint = run / 'best_model.pt'
        torch.save(dict(format='format', epoch=11, binding=binding, config=config, class_map=cmap, model=weights), checkpoint)
        actual_rt = copy.deepcopy(binding['runtime'])
        if runtime_diff: actual_rt['test_env'] = 'different'
        base = SimpleNamespace(PREPROCESS=config['preprocessing'], EXPANSION_SHA='exp',
            read_data=lambda *a, **k:(datasets, cmap, dict(verified_source_images=0,
                **{k:v for k,v in gate.items() if k!='data_acceptance_sha256'})),
            verify_pixels=lambda *a, **k:None,
            initialize=lambda *a, **k:(model, cmap), validation_logits=logits)
        original = SimpleNamespace(FORMAT='format', load_config=lambda *a:copy.deepcopy(config),
                                   runtime=lambda *a:actual_rt)
        args = SimpleNamespace(intake_root=str(root), checkpoint=str(checkpoint), checkpoint_sha256=r.sha(checkpoint),
            output=str(self.root / 'result'), data_root=str(self.root / 'images'), manifest_root=None,
            evaluator='TV2 synthetic CPU fixture', booking='test only', split='both', device='cpu',
            allow_runtime_difference=True, max_seconds=60, vendor=str(self.root))
        before = r.sha(checkpoint)
        with patch.object(r, 'BEST_SHA', before), patch.object(r, 'verify_intake'), \
             patch.object(r, 'load_original', return_value=(old,base,original)):
            report = r.replay(args)
        self.assertEqual(report['status'], 'MEASURED_PENDING_RUNTIME_REVIEW' if runtime_diff else 'REPLAY_MATCH')
        self.assertTrue(report['model_state_unchanged'])
        self.assertTrue(report['original_files_unchanged'])
        self.assertEqual(report['evaluator'], 'TV2 synthetic CPU fixture')
        self.assertEqual(report['splits']['val']['comparison']['max_abs_logit_delta'], 0)
        self.assertEqual(r.sha(checkpoint), before)
        self.assertTrue((self.root / 'result/ARTIFACTS.json').exists())
        for relative, entry in r.read(self.root / 'result/ARTIFACTS.json').items():
            self.assertEqual(r.sha(self.root / 'result' / relative), entry['sha256'])

    def test_end_to_end_same_runtime_fixture(self):
        self.run_fixture(False)

    def test_end_to_end_different_runtime_requires_review(self):
        self.run_fixture(True)

    def test_modified_package_index_and_payload_rejected(self):
        index = self.put('PACKAGE_CONTENTS.json', {'files': []})
        with self.assertRaisesRegex(ValueError, 'index changed'):
            r.verify_intake(self.root)
        content = self.put('payload', b'original')
        r.write(index, {'files': [{'path': 'payload', 'bytes': content.stat().st_size, 'sha256': r.sha(content)}]})
        with patch.object(r, 'INDEX_SHA', r.sha(index)):
            r.verify_intake(self.root)
            content.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'payload changed'):
                r.verify_intake(self.root)
