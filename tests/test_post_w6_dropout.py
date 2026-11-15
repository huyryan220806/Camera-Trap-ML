"""CPU fixtures only. These are NOT GPU smoke or experiment results."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from src.training import dino_probe as old, dino_w6 as base
from src.training import post_w6_dropout as d
from src.training.r7_head_dropout import add_head_dropout, verify_r0


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(384, 384) for _ in range(3)])
        self.norm = nn.LayerNorm(384)
    def forward_features(self, x):
        for layer in self.blocks:
            x = torch.tanh(layer(x))
        return {'x_norm_clstoken': self.norm(x)}


def same(a, b):
    if isinstance(a, torch.Tensor): return torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class DropoutCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.c = dict(seed=43, recipe='R2', feature_dim=384, pooling='x_norm_clstoken', epochs=20,
            parent_batch=2, crop_microbatch=2, augmentation={'horizontal_flip': .5},
            optimizer=dict(backbone_lr=1e-5, head_lr=1e-4, weight_decay=.03), runtime={'device':'cpu'})
        self.rows = [dict(crop_id=str(i), image_id=str(i//2), class_id=i//2) for i in range(5)]
        self.cmap = {str(i):str(i) for i in range(8)}

    def tearDown(self):
        self.tmp.cleanup()

    def model(self):
        torch.manual_seed(43)
        return add_head_dropout(base.Classifier(Backbone(), self.c))

    def ctx(self):
        return dict(base=base, old=old, c=self.c, spec=copy.deepcopy(d.EXPECTED),
                    rows={'train':self.rows,'val':self.rows}, data=self.path, cmap=self.cmap)

    def synthetic_crops(self, rows, indices, c, root, training):
        # Exercise Python augmentation RNG together with torch's dropout RNG.
        x = torch.stack([torch.linspace(-1, 1, 384)*(i+1) for i in indices])
        if training and random.random() < .5: x = -x
        return x

    def evaluate(self, model, split):
        with d.ref.inference_state(model, old):
            logits = model(self.synthetic_crops(self.rows, range(5), self.c, self.path, False))
            return old.evaluate_logits(logits, self.rows, self.cmap)

    def test_head_and_full_backbone_init_no_added_parameters(self):
        model = self.model()
        payload = dict(head=copy.deepcopy(model.head.state_dict()), backbone=copy.deepcopy(model.backbone.state_dict()))
        self.assertTrue(verify_r0(model, payload)['backbone_exact'])
        self.assertEqual(set(model.head.state_dict()), {'weight','bias'})
        model.train()
        self.assertTrue(model.head.head_dropout.training)
        self.assertFalse(model.backbone.blocks[0].training)
        self.assertTrue(model.backbone.blocks[-1].training)
        optimizer = base.optimizer_for(model, self.c)
        self.assertEqual(sum(len(g['params']) for g in optimizer.param_groups),
                         sum(p.requires_grad for p in model.parameters()))
        with torch.no_grad(): model.backbone.norm.bias.add_(1)
        with self.assertRaisesRegex(ValueError,'backbone'): verify_r0(model, payload)

    def test_fixed_11_epochs_original_cosine_and_exact_resume_with_dropout(self):
        ctx = self.ctx()
        binding = dict(source=d.source_index(), runtime={'execution_device':'cpu'})
        a, b = self.path/'a', self.path/'b'
        a.mkdir(); b.mkdir()
        with patch.object(base, 'crop_batch', side_effect=self.synthetic_crops):
            full = d.train_loop(ctx, self.model(), a, binding, lambda:None, evaluate_fn=self.evaluate)
            def stop(state):
                if state['epoch'] == 3: raise InterruptedError('fixture interruption')
            with self.assertRaises(InterruptedError):
                d.train_loop(ctx, self.model(), b, binding, lambda:None, evaluate_fn=self.evaluate, after_epoch=stop)
            resumed = d.train_loop(ctx, self.model(), b, binding, lambda:None, resume=True, evaluate_fn=self.evaluate)
        self.assertEqual(full['epoch'], 11)
        for key in ('model','optimizer','scheduler','rng','best_state','best_epoch','latest_predictions'):
            self.assertTrue(same(full[key],resumed[key]),key)
        for i, row in enumerate(full['history']):
            self.assertAlmostEqual(row['learning_rates'][0], 1e-5*base.schedule_factor(i,self.c))
        self.assertGreater(full['history'][-1]['learning_rates'][0],0)
        self.assertEqual(ctx['c']['epochs'],20)
        # Stop rule is explicitly fixed horizon, even if metrics plateau >5 epochs.
        self.assertEqual(len(full['history']),11)

    def test_roundtrip_reinstalls_dropout_and_preserves_eval_logits(self):
        model = self.model().eval()
        inputs = torch.randn(3,384)
        with torch.inference_mode(): expected = model(inputs)
        d.atomic(self.path/'checkpoint.pt', {'model':model.state_dict()}, checkpoint=True)
        new = self.model()
        new.load_state_dict(torch.load(self.path/'checkpoint.pt', weights_only=True)['model'], strict=True)
        new.eval()
        with torch.inference_mode(): self.assertTrue(torch.equal(expected,new(inputs)))
        new.train(); self.assertTrue(new.head.head_dropout.training)

    def test_failed_gpu_time_counted_and_open_session_blocks(self):
        with patch.object(torch.cuda,'synchronize'):
            with self.assertRaisesRegex(RuntimeError,'synthetic'):
                with d.gpu_session(self.path,'smoke','CPU fixture only',d.EXPECTED):
                    raise RuntimeError('synthetic failure')
        ledger = d.read(self.path/'usage.json')
        self.assertEqual(ledger['sessions'][0]['status'],'FAILED')
        self.assertGreater(d.usage_total(ledger),0)
        ledger['sessions'][0]['seconds'] = None
        ledger['sessions'][0]['status'] = 'RUNNING'
        d.atomic(self.path/'usage.json',ledger)
        before = d.sha(self.path/'usage.json')
        with self.assertRaisesRegex(ValueError,'Unmeasured'):
            with d.gpu_session(self.path,'train','fixture',d.EXPECTED): pass
        self.assertEqual(before,d.sha(self.path/'usage.json'))

    def test_budget_reserve_and_duplicate_attempt_are_enforced(self):
        ledger = dict(experiment_id=d.EXPERIMENT, sessions=[dict(id='a',kind='train',status='FAILED',seconds=2.)])
        d.atomic(self.path/'usage.json',ledger)
        with self.assertRaisesRegex(ValueError,'requires --resume'):
            with d.gpu_session(self.path,'train','fixture',d.EXPECTED): pass
        ledger['sessions'][0]['seconds'] = 3.75*3600-900
        d.atomic(self.path/'usage.json',ledger)
        with self.assertRaisesRegex(ValueError,'budget exhausted'):
            with d.gpu_session(self.path,'train','fixture',d.EXPECTED,resume=True): pass
        self.assertEqual(d.usage_total(d.read(self.path/'usage.json')),12600)

    def test_io_retry_is_bounded_and_utf8_has_no_bom(self):
        exc = PermissionError('fixture transient lock')
        exc.winerror = 5
        with patch.object(d.os,'replace',side_effect=[exc,exc,None]) as replace, patch.object(d.time,'sleep'):
            d.retry_io(lambda: d.os.replace('source','target'))
            self.assertEqual(replace.call_count,3)
        with patch.object(d.time,'sleep'), self.assertRaises(PermissionError):
            d.retry_io(lambda: (_ for _ in ()).throw(exc))
        d.atomic(self.path/'receipt.json',{'value':'đúng'})
        self.assertFalse((self.path/'receipt.json').read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(d.read(self.path/'receipt.json')['value'],'đúng')

    def test_train_reload_package_orchestration_and_tamper_guard(self):
        ctx = self.ctx()
        campaign = self.path/'campaign'
        intake = self.path/'intake'
        campaign.mkdir(); intake.mkdir()
        binding = dict(source=d.source_index(), runtime={'execution_device':'cpu'},
            reference_source={'files':{}}, recipe=self.c, spec=d.EXPECTED, class_map=self.cmap)
        ctx.update(binding=binding, campaign=campaign, intake=intake,
                   original=SimpleNamespace(plot_history=lambda *a:None))
        args = SimpleNamespace(resume=False, accept_gpu_cap_hours=3.75, booking='CPU fixture only',
                               receipt='reload01', allow_runtime_difference=False,
                               campaign=str(campaign), intake_root=str(intake))
        d.atomic(campaign/'smoke01/receipt.json',dict(status='PASS',binding=binding))
        d.atomic(campaign/'smoke01/usage.snapshot.json',dict(experiment_id=d.EXPERIMENT,sessions=[]))
        initializer = lambda *a:(self.model(),dict(synthetic_fixture=True))
        with patch.object(d,'prepare',return_value=ctx), patch.object(d,'initialized',side_effect=initializer), \
             patch.object(base,'crop_batch',side_effect=self.synthetic_crops), \
             patch.object(d,'evaluate',side_effect=lambda ctx, model, split, tick:self.evaluate(model,split)), \
             patch.object(torch.cuda,'synchronize'):
            d.train(args)
            folder=campaign/d.EXPERIMENT
            self.assertEqual(d.read(folder/'training_complete.json')['completed_epochs'],11)
            with patch.object(d.os,'getpid',return_value=-1): d.reload_run(args)
            self.assertTrue(d.read(campaign/'reload01/receipt.json')['passed'])
            ledger_sha = d.sha(campaign/'usage.json')
            args.replay_output = str(self.path/'independent')
            args.evaluator = 'TV2 synthetic fixture'
            with patch.object(d.os,'getpid',return_value=-1): d.reload_run(args)
            self.assertEqual(d.sha(campaign/'usage.json'), ledger_sha)
            self.assertTrue(d.read(self.path/'independent/reload01/receipt.json')['original_files_unchanged'])
            args.replay_output = None
            r7=d.read(folder/'epoch11.val.predictions.json')
            d.atomic(intake/d.ref.RUN_REL/'validation.json',r7)
            with patch.object(d.ref,'verify_intake'):
                d.package(args)
                self.assertTrue((campaign/(d.EXPERIMENT+'.zip.sha256')).is_file())
                with self.assertRaisesRegex(ValueError,'Output exists'): d.package(args)
            d.atomic(folder/'epoch11.val.predictions.json',{})
            args.receipt='reload02'
            with self.assertRaisesRegex(ValueError,'Training artifact changed'): d.reload_run(args)


if __name__ == '__main__': unittest.main()
