"""Behavioral checks for augmentation, no-gradient validation, and exact recovery."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from src.training import colab_dino as old
from src.training import colab_dino_augment as d
from tests.test_colab_dino import TinyBackbone,fixture,equal


class AugmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);d.seed_all(43)
        self.c=dict(d.DEFAULT,run_id='COLAB_AUG_TEST',epochs=3,warmup_epochs=1,patience=10,
                    parent_batch=3,crop_microbatch=2,eval_batch=3,workers=0,head_dropout=.1,augmentation='photometric_v1')
        self.rt={'device':'cpu','test_fixture':True};self.cmap={str(i):f'class_{i}' for i in range(8)}
    def bound(self,c):return dict(config=c,code_sha256=d.sha(d.__file__),fixture=True)
    def state_equal(self,a,b):
        for k in ('model','optimizer','scheduler','scaler','rng','loader_rng','best_state','best_validation','best_score','best_epoch','bad_epochs'):
            self.assertTrue(equal(a[k],b[k]),k)
        for arow,brow in zip(a['history'],b['history']):
            self.assertTrue(equal({k:v for k,v in arow.items() if k!='seconds'},{k:v for k,v in brow.items() if k!='seconds'}))

    def test_none_and_eval_are_identical_to_frozen_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rs=fixture(root)
            reference=old.ParentDataset(root,rs['train'],False)
            actual=d.ParentDataset(root,rs['train'],False,augmentation='photometric_v1')
            before=d.rng_state();a=reference[0];b=actual[0]
            self.assertTrue(equal(a,b));self.assertTrue(equal(before,d.rng_state()))
            training=d.ParentDataset(root,rs['train'],True,flip=0.,augmentation='photometric_v1')
            d.seed_all(10);x=training[0];d.seed_all(10);y=training[0]
            self.assertTrue(equal(x,y));self.assertEqual(x[1:],a[1:])
            self.assertFalse(torch.equal(x[0][0],a[0][0]));self.assertEqual(x[0][0].shape,a[0][0].shape)
            d.seed_all(11);self.assertFalse(equal(x[0],training[0][0]))

    def test_none_training_matches_C01S_despite_epoch_zero_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'),patch.object(old,'export_state'):
            root=Path(tmp);rs=fixture(root);newc=dict(self.c,augmentation='none');oldc={k:v for k,v in newc.items() if k!='augmentation'}
            initial=d.Classifier(TinyBackbone(),newc)
            ref=old.train_loop(copy.deepcopy(initial),root,rs,oldc,self.cmap,root/'ref',dict(config=oldc,code_sha256=old.sha(old.__file__)),self.rt)
            actual=d.train_loop(copy.deepcopy(initial),root,rs,newc,self.cmap,root/'actual',self.bound(newc),self.rt)
            self.state_equal(ref,actual)
            self.assertEqual(actual['initial_metrics']['epoch'],0)

    def test_validation_labels_cannot_change_optimizer_updates(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'):
            root=Path(tmp);rs=fixture(root);altered=copy.deepcopy(rs)
            for r in altered['val']:r['class_id']=(r['class_id']+3)%8
            initial=d.Classifier(TinyBackbone(),self.c)
            a=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'a',self.bound(self.c),self.rt)
            b=d.train_loop(copy.deepcopy(initial),root,altered,self.c,self.cmap,root/'b',self.bound(self.c),self.rt)
            self.assertTrue(equal(a['model'],b['model']));self.assertTrue(equal(a['optimizer'],b['optimizer']))
            self.assertNotEqual(a['history'][0]['validation'],b['history'][0]['validation'])

    def test_photometric_resume_after_partial_and_completed_epoch(self):
        for partial in (True,False):
            with self.subTest(partial=partial),tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'):
                root=Path(tmp);rs=fixture(root);initial=d.Classifier(TinyBackbone(),self.c)
                full=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'full',self.bound(self.c),self.rt)
                count=0;original=d.backward_batch
                def interrupted(*args,**kwargs):
                    nonlocal count
                    count+=1
                    value=original(*args,**kwargs)
                    if partial and count==2:raise KeyboardInterrupt('during second batch')
                    return value
                def callback(state):
                    if not partial and state['epoch']==1:raise KeyboardInterrupt('after committed epoch')
                with patch.object(d,'backward_batch',side_effect=interrupted),self.assertRaises(KeyboardInterrupt):
                    d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',self.bound(self.c),self.rt,epoch_callback=callback)
                saved=torch.load(root/'resume/last_model.pt',weights_only=True)
                self.assertEqual(saved['epoch'],0 if partial else 1)
                if partial:self.assertTrue(equal(saved['model'],initial.state_dict()))
                d.seed_all(900)
                resumed=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',self.bound(self.c),self.rt,resume=True)
                self.state_equal(full,resumed)
                self.assertTrue(equal(full['initial_metrics'],resumed['initial_metrics']))

    def test_recipe_change_is_rejected_for_resume(self):
        with self.assertRaises(ValueError):d.validate_config(dict(self.c,augmentation='unknown'))
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'):
            root=Path(tmp);rs=fixture(root);model=d.Classifier(TinyBackbone(),self.c)
            d.train_loop(model,root,rs,self.c,self.cmap,root/'run',self.bound(self.c),self.rt)
            changed=dict(self.c,augmentation='none')
            with self.assertRaisesRegex(ValueError,'Config/data/code changed'):
                d.train_loop(model,root,rs,changed,self.cmap,root/'run',self.bound(changed),self.rt,resume=True)

    def test_resume_interrupted_epoch_zero_audit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,'export_state'):
            root=Path(tmp);rs=fixture(root);initial=d.Classifier(TinyBackbone(),self.c)
            full=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'full',self.bound(self.c),self.rt)
            def stop():raise KeyboardInterrupt('during initial audit')
            with self.assertRaises(KeyboardInterrupt):
                d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',self.bound(self.c),self.rt,tick=stop)
            saved=torch.load(root/'resume/last_model.pt',weights_only=True)
            self.assertEqual(saved['epoch'],0);self.assertNotIn('initial_metrics',saved)
            self.assertTrue(equal(saved['model'],initial.state_dict()))
            resumed=d.train_loop(copy.deepcopy(initial),root,rs,self.c,self.cmap,root/'resume',self.bound(self.c),self.rt,resume=True)
            self.state_equal(full,resumed)


if __name__=='__main__':unittest.main()
