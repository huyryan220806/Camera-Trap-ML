"""Post-W6 CPU invariants; synthetic images, no GPU training or Test access."""
import copy
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from src.training import dino_post_w6 as d
from src.training import dino_probe as old
from src.training import dino_w6_r6 as base
from test_dino_w6 import TinyBackbone, tensor_rows, fake_crops


def config():
    c = d.load_config(d.ROOT/'configs/post_w6/R7.json')
    c['runtime']['device'] = 'cpu'
    c.update(epochs=4, patience=10, parent_batch=2, crop_microbatch=2)
    return c


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class PostW6Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        old.seed_all(43)
        self.c = config()
        self.rows = {'train':tensor_rows(9), 'val':tensor_rows(6)}
        self.cmap = {str(i):f'class_{i}' for i in range(8)}
        self.model = base.Classifier(TinyBackbone(), self.c)

    def test_recipe_only_registered_change_and_invalid_configs_rejected(self):
        c = d.load_config(d.ROOT/'configs/post_w6/R7.json')
        self.assertEqual(c['optimizer']['weight_decay'], .03)
        self.assertEqual((c['seed'],c['parent_batch'],c['epochs'],c['patience']), (43,16,20,5))
        spec = c['post_w6']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.json'
            for key,value in [('run_id','R8'),('seed',42),('weight_decay',.1),('trainable_blocks',1),
                              ('crop_microbatch',0),('max_gpu_hours',4),('unknown',True)]:
                invalid = dict(spec); invalid[key] = value
                old.atomic_json(path, invalid)
                with self.assertRaises(ValueError):
                    d.load_config(path)

    def test_missing_or_failed_smoke_stops_before_expensive_preflight(self):
        spec=importlib.util.spec_from_file_location('post_w6_cli_test',d.ROOT/'scripts/dino_post_w6.py')
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli,'setup') as setup:
            path=Path(tmp)/'receipt.json'
            args=SimpleNamespace(device='cuda',attempt='R7_attempt01',smoke=str(path))
            with self.assertRaisesRegex(ValueError,'Missing smoke receipt'):
                cli.train(args)
            setup.assert_not_called()
            old.atomic_json(path,{'status':'FAIL'})
            with self.assertRaisesRegex(ValueError,'Smoke did not PASS'):
                cli.train(args)
            setup.assert_not_called()

    def test_evaluate_preserves_rng_modes_and_counts_parent_images(self):
        # Import metrics before capture, as a real runner does via runtime().
        from sklearn import metrics
        self.model.train()
        before = old.rng_state()
        modes = [m.training for m in self.model.modules()]
        with patch.object(base, 'crop_batch', side_effect=fake_crops):
            result = d.evaluate(self.model, self.c, self.rows['train'], self.cmap)
        self.assertTrue(same(before, old.rng_state()))
        self.assertEqual(modes,[m.training for m in self.model.modules()])
        self.assertEqual(result['metrics']['images'],5)
        self.assertEqual(result['metrics']['crops'],9)
        self.assertFalse(self.model.backbone.blocks[0].training)
        self.assertTrue(self.model.backbone.blocks[-1].training)

    def _parity(self, interrupt_mid_epoch):
        with tempfile.TemporaryDirectory() as tmp, patch.object(base,'crop_batch',side_effect=fake_crops), \
                patch.object(d,'write_history'):
            full, resumed = Path(tmp)/'full',Path(tmp)/'resumed'
            full.mkdir();resumed.mkdir()
            initial = copy.deepcopy(self.model)
            expected,_ = d.train_epochs(copy.deepcopy(initial),self.c,self.rows,self.cmap,full,{'fixture':1})
            count = 0
            def tick():
                nonlocal count
                count += 1
                if interrupt_mid_epoch and count == 5:
                    raise KeyboardInterrupt('synthetic partial epoch')
            def stop(state):
                if not interrupt_mid_epoch and state['epoch']==2:
                    raise KeyboardInterrupt('synthetic boundary')
            with self.assertRaises(KeyboardInterrupt):
                d.train_epochs(copy.deepcopy(initial),self.c,self.rows,self.cmap,resumed,{'fixture':1},
                               tick=tick,epoch_callback=stop)
            saved = torch.load(resumed/'last_model.pt',weights_only=True)
            self.assertEqual(saved['epoch'],0 if interrupt_mid_epoch else 2)
            if not interrupt_mid_epoch:
                candidate = old.read_json(resumed/'validation.json')
                self.assertEqual(candidate['metrics']['macro_f1'],saved['best_score'])
            old.seed_all(999)
            actual,_ = d.train_epochs(copy.deepcopy(initial),self.c,self.rows,self.cmap,resumed,{'fixture':1},resume=True)
            for k in ('epoch','best_epoch','best_score','bad_epochs','model','best_state','best_validation','optimizer','scheduler','rng'):
                self.assertTrue(same(expected[k],actual[k]),k)
            for a,b in zip(expected['history'],actual['history']):
                self.assertTrue(same({k:v for k,v in a.items() if k!='seconds'},
                                     {k:v for k,v in b.items() if k!='seconds'}))

    def test_resume_at_epoch_boundary_is_exact(self):
        self._parity(False)

    def test_partial_epoch_replays_from_previous_checkpoint_exactly(self):
        self._parity(True)

    def test_binding_change_rejected_and_stop_marker_prevents_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'STOP.request').write_text('pause')
            frozen=copy.deepcopy(self.model.state_dict())
            with self.assertRaises(InterruptedError):
                d.train_epochs(self.model,self.c,self.rows,self.cmap,folder,{'fixture':1})
            self.assertTrue(same(frozen,self.model.state_dict()))
            with self.assertRaisesRegex(ValueError,'binding'):
                d.train_epochs(self.model,self.c,self.rows,self.cmap,folder,{'fixture':2},resume=True)

    def test_committed_last_checkpoint_heals_best_and_charts_on_resume(self):
        c=copy.deepcopy(self.c);c['epochs']=3;c['patience']=1
        with tempfile.TemporaryDirectory() as tmp, patch.object(base,'crop_batch',side_effect=fake_crops), \
                patch.object(d,'write_history') as logs:
            folder=Path(tmp)
            # Force interruption between last checkpoint commit and best export.
            with patch.object(d,'write_best',side_effect=OSError('synthetic interrupted export')):
                with self.assertRaises(OSError):
                    d.train_epochs(self.model,c,self.rows,self.cmap,folder,{})
            self.assertTrue((folder/'last_model.pt').exists())
            self.assertFalse((folder/'best_model.pt').exists())
            d.train_epochs(self.model,c,self.rows,self.cmap,folder,{},resume=True)
            self.assertTrue((folder/'best_model.pt').exists())
            self.assertEqual((folder/'best_model.sha256').read_text().strip(),old.sha(folder/'best_model.pt'))
            self.assertTrue(logs.called)

    def test_plot_csv_metrics_and_rng_unchanged(self):
        history=[]
        for epoch in (1,2):
            metric=dict(image_balanced_crop_ce=.8/epoch,accuracy=.5+epoch*.1,macro_f1=.4+epoch*.1,images=5,crops=9)
            history.append(dict(epoch=epoch,train_loss_online=.9/epoch,train_eval=metric,
                                validation=dict(metric),learning_rates=[1e-5,1e-5,1e-4,1e-4],seconds=2.))
        before=old.rng_state()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);d.write_history({'history':history},folder)
            for name in ('loss','accuracy','macro_f1'):
                data=(folder/'plots'/(name+'.png')).read_bytes()
                self.assertTrue(data.startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertGreater(len(data),10000)
            with (folder/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                records=list(csv.DictReader(f))
            self.assertEqual(len(records),2)
            self.assertEqual(float(records[1]['validation_accuracy']),.7)
            self.assertEqual(float(records[0]['lr_head']),1e-4)
        self.assertTrue(same(before,old.rng_state()))

    def test_usage_counts_interruptions_and_rejects_exhausted_or_unclosed_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with self.assertRaises(KeyboardInterrupt):
                with d.session(folder,'R7','train',3,['synthetic']):
                    raise KeyboardInterrupt()
            ledger=old.read_json(folder/'usage.json')
            self.assertEqual(ledger['sessions'][0]['status'],'INTERRUPTED')
            self.assertGreater(ledger['sessions'][0]['seconds'],0)
            ledger['sessions'][0]['seconds']=10800
            old.atomic_json(folder/'usage.json',ledger)
            with self.assertRaisesRegex(ValueError,'budget exhausted'):
                with d.session(folder,'R7','train',3,[]): pass
            ledger['sessions'][0].update(seconds=1,status='RUNNING')
            old.atomic_json(folder/'usage.json',ledger)
            with self.assertRaisesRegex(ValueError,'Unclosed session'):
                with d.session(folder,'R7','train',3,[]): pass

    def test_smoke_and_full_data_have_same_binding_identity(self):
        c=d.load_config(d.ROOT/'configs/post_w6/R7.json')
        train,cmap,a=d.data(c,train_only=True)
        full,other,b=d.data(c)
        self.assertEqual(a,b)
        self.assertEqual(cmap,other)
        self.assertEqual(set(train),{'train'})
        self.assertEqual(set(full),{'train','val'})
        self.assertEqual(len(old.groups_for(full['train'])),4246)
        self.assertEqual(len(old.groups_for(full['val'])),600)


if __name__=='__main__':
    unittest.main()
