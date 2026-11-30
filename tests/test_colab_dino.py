"""Meaningful portable trainer invariants using tiny synthetic fixtures, never Test data."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
from src.training import colab_dino as d

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Linear(3,384);self.blocks=nn.ModuleList([nn.Linear(384,384) for _ in range(3)]);self.norm=nn.LayerNorm(384)
    def forward_features(self,x):
        x=self.embed(x.mean((-1,-2)))
        for b in self.blocks:x=torch.tanh(b(x))
        return {'x_norm_clstoken':self.norm(x)}

def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def fixture(root):
    result={}
    for split,n in [('train',8),('val',5)]:
        rows=[]
        for i in range(n):
            for j in range(2 if i%3==0 else 1):
                name=f'{split}_{i}_{j}.png';arr=np.arange(24*24*3,dtype=np.uint16).reshape(24,24,3)
                Image.fromarray(((arr+i*7+j*19)%255).astype(np.uint8)).save(root/name)
                rows.append(dict(path=name,image_id=f'{split}_{i}',crop_id=f'{split}_{i}_{j}',class_id=i%8))
        result[split]=rows
    return result

class ColabTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);d.seed_all(43)
        self.c=dict(d.DEFAULT,run_id='COLAB_TEST',epochs=4,patience=10,parent_batch=3,crop_microbatch=2,eval_batch=3,workers=0,head_dropout=.1)
        self.cmap={str(i):f'class_{i}' for i in range(8)}
        self.rt={'device':'cpu','test_fixture':True}

    def test_weighted_microbatches_equal_one_parent_balanced_objective(self):
        x=torch.arange(24,dtype=torch.float32).reshape(3,8).div(7).requires_grad_()
        y=torch.tensor([0,0,1]);w=torch.tensor([.5,.5,1.])
        expected=(torch.nn.functional.cross_entropy(x,y,reduction='none')*w/2).sum()
        expected.backward();gradient=x.grad.clone();x.grad=None
        actual=d.backward_batch(nn.Identity(),(x,y,w,[0,1,2],2),dict(self.c,crop_microbatch=1),
                                'cpu',torch.amp.GradScaler('cuda',enabled=False))
        self.assertAlmostEqual(actual,expected.item(),places=6);self.assertTrue(torch.allclose(x.grad,gradient,atol=1e-7))

    def test_metrics_use_parent_mean_softmax_and_all_eight_classes(self):
        logits=torch.zeros(3,8);logits[0,0]=10;logits[1,1]=10;logits[2,1]=10
        rows=[dict(image_id='a',crop_id='a1',class_id=0),dict(image_id='a',crop_id='a2',class_id=0),dict(image_id='b',crop_id='b1',class_id=1)]
        m=d.metrics_from_logits(logits,rows,self.cmap)['metrics']
        self.assertEqual((m['images'],m['crops']),(2,3));self.assertEqual(m['accuracy'],1.);self.assertEqual(m['macro_f1'],.25)

    def test_scheduler_updates_every_epoch_and_reaches_zero_only_after_final(self):
        for epochs,warmup in [(3,1),(3,2),(4,2),(20,2),(20,10)]:
            with self.subTest(epochs=epochs,warmup=warmup):
                p=nn.Parameter(torch.tensor(1.,dtype=torch.float64))
                optimizer=torch.optim.SGD([p],lr=.01)
                scheduler=d.scheduler_for(optimizer,dict(self.c,epochs=epochs,warmup_epochs=warmup))
                rates=[]
                for epoch in range(epochs):
                    rates.append(optimizer.param_groups[0]['lr'])
                    self.assertGreater(rates[-1],0.)
                    before=p.item();p.grad=torch.ones_like(p);optimizer.step()
                    self.assertLess(p.item(),before,'Final scheduled epoch must update the parameter')
                    scheduler.step()
                self.assertAlmostEqual(rates[0],.01/warmup)
                self.assertAlmostEqual(rates[warmup-1],.01)
                self.assertTrue(all(a>b for a,b in zip(rates[warmup-1:],rates[warmup:])))
                self.assertEqual(optimizer.param_groups[0]['lr'],0.)

    def parity(self,partial):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'):
            root=Path(tmp);rs=fixture(root);model=d.Classifier(TinyBackbone(),self.c);initial=copy.deepcopy(model)
            bound=dict(config=self.c,code_sha256=d.sha(d.__file__),fixture=True)
            full=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'full',bound,self.rt)
            count=0
            def tick():
                nonlocal count
                count+=1
                if partial and count==3:raise KeyboardInterrupt('fixture mid-epoch')
            def callback(s):
                if not partial and s['epoch']==1:raise KeyboardInterrupt('fixture committed epoch')
            with self.assertRaises(KeyboardInterrupt):
                d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',bound,self.rt,tick=tick,epoch_callback=callback)
            checkpoint=torch.load(root/'resume/last_model.pt',weights_only=True)
            self.assertEqual(checkpoint['epoch'],0 if partial else 1)
            d.seed_all(999)
            resumed=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',bound,self.rt,resume=True)
            for k in ('model','optimizer','scheduler','scaler','rng','loader_rng','best_state','best_validation','bad_epochs','best_epoch','best_score'):
                self.assertTrue(equal(full[k],resumed[k]),k)
            for a,b in zip(full['history'],resumed['history']):
                self.assertTrue(equal({k:v for k,v in a.items() if k!='seconds'},{k:v for k,v in b.items() if k!='seconds'}))
            changed=copy.deepcopy(bound);changed['config']=dict(self.c,weight_decay=.03)
            with self.assertRaisesRegex(ValueError,'Config/data/code changed'):
                d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',changed,self.rt,resume=True)
            with self.assertRaisesRegex(ValueError,'Runtime/GPU changed'):
                d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',bound,dict(self.rt,new_gpu=True),resume=True)

    def test_resume_committed_epoch_exact(self):self.parity(False)
    def test_resume_partial_epoch_exact(self):self.parity(True)

    def test_backup_falls_back_and_never_publishes_partial_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=d.BackupStore(root/'drive');source=root/'last.pt'
            source.write_bytes(b'epoch1');store.publish(source,1)
            source.write_bytes(b'epoch2');store.publish(source,2)
            index=d.read_json(store.path/'latest.json');self.assertEqual(len(index['entries']),2)
            (store.path/index['entries'][0]['file']).write_bytes(b'corrupt')
            entry=store.restore(root/'restore.pt');self.assertEqual(entry['epoch'],1);self.assertEqual((root/'restore.pt').read_bytes(),b'epoch1')
            source.write_bytes(b'epoch3')
            with patch.object(d.shutil,'copy2',side_effect=OSError('disconnect')):
                with self.assertRaises(OSError):store.publish(source,3)
            self.assertEqual(d.read_json(store.path/'latest.json'),index)

    def test_dropout_freezing_and_eval_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rs=fixture(root);model=d.Classifier(TinyBackbone(),self.c);model.train()
            self.assertFalse(model.backbone.blocks[0].training);self.assertTrue(model.backbone.blocks[-1].training)
            self.assertFalse(model.backbone.blocks[0].weight.requires_grad);self.assertTrue(model.head.weight.requires_grad)
            before=d.rng_state();modes=[m.training for m in model.modules()]
            result=d.evaluate(model,root,rs['val'],self.c,self.cmap,'cpu')
            self.assertEqual(result['metrics']['images'],5);self.assertTrue(equal(before,d.rng_state()))
            self.assertEqual(modes,[m.training for m in model.modules()])

    def test_checkpoint_restores_best_exports_after_interrupted_export(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'plots'):
            root=Path(tmp);rs=fixture(root);c=dict(self.c,epochs=3,patience=1);model=d.Classifier(TinyBackbone(),c)
            bound=dict(config=c,code_sha256=d.sha(d.__file__),fixture=True)
            with patch.object(d,'export_state',side_effect=OSError('export interrupted')):
                with self.assertRaises(OSError):d.train_loop(model,root,rs,c,self.cmap,root/'run',bound,self.rt)
            self.assertTrue((root/'run/last_model.pt').is_file())
            state=d.train_loop(model,root,rs,c,self.cmap,root/'run',bound,self.rt,resume=True)
            self.assertEqual(d.sha(root/'run/best_model.pt'),(root/'run/best_model.sha256').read_text().strip())
            self.assertEqual(d.read_json(root/'run/validation.json')['metrics']['macro_f1'],state['best_score'])

    def test_config_rejects_unknown_nonfinite_and_bad_run_ids(self):
        for changes in [dict(extra=True),dict(weight_decay=float('nan')),dict(head_dropout=-.1),dict(run_id='../R7'),dict(trainable_blocks=13)]:
            with self.assertRaises(ValueError):d.validate_config(dict(d.DEFAULT,**changes))

if __name__=='__main__':unittest.main()
