"""Metric and score helpers of osr16_eval on synthetic arrays."""
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from osr16_eval import FeatureScores, aurc, auroc_w, fpr95, group_mean, l2n, oscr  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_weighted_auroc_matches_sklearn_with_ties(self):
        rng = np.random.default_rng(0)
        a, b = rng.integers(0, 5, 40).astype(float), rng.integers(0, 5, 30).astype(float)
        wa, wb = rng.integers(0, 3, 40), rng.integers(0, 3, 30)
        ref = roc_auc_score(np.r_[np.ones(40), np.zeros(30)], np.r_[a, b], sample_weight=np.r_[wa, wb])
        self.assertAlmostEqual(auroc_w(a, b, wa, wb), ref, places=10)

    def test_oscr_perfect_and_fpr95(self):
        known, unknown = np.array([3., 4., 5.]), np.array([0., 1.])
        self.assertAlmostEqual(oscr(known, np.array([1., 1., 1.]), unknown), 1.0)
        self.assertAlmostEqual(oscr(known, np.array([1., 0., 1.]), unknown), 2 / 3)
        self.assertEqual(fpr95(known, unknown), 0.0)

    def test_aurc(self):
        self.assertAlmostEqual(aurc(np.array([3., 2., 1.]), np.array([1., 1., 0.])), (0 + 0 + 1 / 3) / 3)

    def test_group_mean(self):
        m, uniq, inv = group_mean(np.array([1., 3., 5.]), np.array(['a', 'a', 'b']))
        np.testing.assert_allclose(m[inv], [2., 2., 5.])

    def test_feature_scores_match_brute_force(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(60, 6)) + np.repeat(np.eye(3, 6) * 4, 20, axis=0)
        y = np.repeat(np.arange(3), 20)
        w, b = rng.normal(size=(3, 6)), rng.normal(size=3)
        fs = FeatureScores(x, y, 3, (w, b), np.ones(60))
        q = rng.normal(size=(5, 6))
        out = fs(q, np.ones(5))
        f = l2n(q)
        brute = np.array([min((fi - m) @ fs.prec @ (fi - m) for m in fs.means) for fi in f])
        np.testing.assert_allclose(-out['maha++'], brute, rtol=1e-6)
        sims = np.sort(f @ l2n(x).T, axis=1)[:, ::-1]
        np.testing.assert_allclose(out['knn'], sims[:, 9], rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
