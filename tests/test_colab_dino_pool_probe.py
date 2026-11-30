"""Independent checks of weighted gradient, train-only fitting and export parity."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits
import torch
from src.training import colab_dino_pool_probe as p
from tests.test_colab_dino import fixture


class PoolProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(91)

    def test_regularized_weighted_gradient_matches_finite_difference(self):
        x = self.rng.normal(size=(11, 3)); y = np.arange(11) % 8
        w = np.arange(1, 12, dtype=float); w /= w.sum()
        theta = self.rng.normal(scale=.2, size=32)
        args = (x, y, w, .01)
        err = check_grad(lambda z: p.objective(z, *args)[0], lambda z:p.objective(z, *args)[1], theta)
        self.assertLess(err, 1e-6)

    def test_standardizer_uses_parent_weights(self):
        x = np.array([[0., 3.], [0., 3.], [10., 3.]])
        mean, std = p.standardize_train(x, np.array([.5, .5, 1.]))
        np.testing.assert_allclose(mean, [5., 3.]); np.testing.assert_allclose(std, [5., 1e-6])

    def test_fast_history_metrics_match_auditor_with_multiple_crops(self):
        rows=[dict(image_id='a',crop_id='a1',class_id=2),dict(image_id='a',crop_id='a2',class_id=2),
              dict(image_id='b',crop_id='b1',class_id=4),dict(image_id='c',crop_id='c1',class_id=0)]
        x=self.rng.normal(size=(4,7)); theta=self.rng.normal(size=64)
        actual=p.history_evaluator(x,rows)(theta)
        expected=p.score(theta,x,rows,{str(i):str(i) for i in range(8)})['metrics']
        for k in expected:self.assertAlmostEqual(actual[k],expected[k],places=12)

    def test_validation_labels_do_not_change_fit_or_train_normalizer(self):
        rows = {}; features = {}
        for split, n in [('train', 24), ('val', 8)]:
            features[split] = self.rng.normal(size=(n, 768)).astype(np.float32)
            rows[split] = [dict(crop_id=f'{split}{i}', image_id=f'{split}{i}', class_id=i%8,
                               sample_weight=1.) for i in range(n)]
        cmap = {str(i):str(i) for i in range(8)}; changed = copy.deepcopy(rows)
        for r in changed['val']: r['class_id'] = (r['class_id'] + 1) % 8
        with threadpool_limits(limits=1):
            a = p.fit_head(features, rows, cmap, 'cls_patch', .01, maxiter=15)
            b = p.fit_head(features, changed, cmap, 'cls_patch', .01, maxiter=15)
        np.testing.assert_array_equal(a['theta'], b['theta'])
        np.testing.assert_array_equal(a['mean'], b['mean'])
        np.testing.assert_array_equal(a['std'], b['std'])

    def test_exported_probe_matches_numpy_and_pools_only_patch_tokens(self):
        class Fake(torch.nn.Module):
            def forward_features(self, x):
                return dict(x_norm_clstoken=x[:, :384], x_norm_patchtokens=x[:,384:].reshape(-1, 2, 384),
                            x_storage_tokens=torch.full((len(x),4,384), 1e6))
        x = torch.from_numpy(self.rng.normal(size=(3, 1152)).astype(np.float32))
        b = Fake(); f = p.pooled_features(b, x).numpy()
        np.testing.assert_array_equal(f[:,384:], x[:,384:].reshape(-1,2,384).mean(1).numpy())
        for recipe, width in [('cls',384), ('cls_patch',768)]:
            mean = self.rng.normal(size=width); std = np.ones(width)
            theta = self.rng.normal(size=(width+1)*8)
            model = p.Probe(b, recipe, mean, std, theta)
            expected = ((f[:,:width].astype(float)-mean)/std) @ theta[:-8].reshape(width,8)+theta[-8:]
            np.testing.assert_allclose(model(x).numpy(), expected, atol=1e-10)

    def test_feature_cache_reuses_completed_shards_and_rejects_tampering(self):
        class Fake(torch.nn.Module):
            def forward_features(self, x):
                cls = x.mean((1,2,3))[:,None].repeat(1,384)
                return dict(x_norm_clstoken=cls, x_norm_patchtokens=cls[:,None,:].repeat(1,4,1))
        class Container(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.backbone=Fake(); self.head=torch.nn.Linear(384,8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rows=fixture(root)['train']
            # The fixture has real PNGs; add the portable crop contract.
            for r in rows:
                r['sha256']=p.d.sha(root/r['path'])
                with p.Image.open(root/r['path']) as im:r['crop_size']=list(im.size)
            model=Container(); bound=dict(fixture=True)
            a=p.extract(model,root,rows,root/'features',bound,'cpu',batch=2)
            with patch.object(model.backbone,'forward_features',side_effect=AssertionError('must use cache')):
                b=p.extract(model,root,rows,root/'features',bound,'cpu',batch=2)
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
            path=root/'features/000000.npz'
            path.write_bytes(path.read_bytes()+b'tampered')
            with self.assertRaisesRegex(ValueError,'Feature cache changed'):
                p.extract(model,root,rows,root/'features',bound,'cpu',batch=2)


if __name__ == '__main__': unittest.main()
