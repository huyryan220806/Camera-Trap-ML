import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import open_clip  # noqa: F401  (C24 runners need the research env, see requirements-research.txt)
except ImportError:
    raise unittest.SkipTest("open_clip not installed; run with the research env")
from c24_kernel import gram, ridge_fit, ridge_predict
from c24_fusion import fuse, learn


class MatchedKernelTest(unittest.TestCase):
    def test_repeat_parent_with_half_weight_leaves_predictions_unchanged(self):
        x = np.eye(8, dtype=np.float32)
        y = np.arange(8)
        k = gram(x, x)
        support, bias = ridge_fit(k, y, np.ones(8), .2)
        scores = ridge_predict(k, support, bias)
        idx = np.repeat(np.arange(8), 2)
        duplicate, center = ridge_fit(k[np.ix_(idx, idx)], y[idx], np.full(16, .5), .2)
        np.testing.assert_allclose(ridge_predict(k[:, idx], duplicate, center), scores, atol=1e-5)
        np.testing.assert_array_equal(scores.argmax(1), y)

    def test_fusion_uses_the_predictive_expert_and_normalizes_scores(self):
        y = np.tile(np.arange(8), 5)
        accurate = .9 * np.eye(8)[y] + .1 / 8
        blind = np.full(accurate.shape, 1 / 8)
        scores = np.stack([accurate, blind], axis=1)
        coefficients = learn(scores, y, np.ones(len(y)) / len(y))
        self.assertGreater(coefficients[0], coefficients[1])
        fused = fuse(scores, coefficients)
        np.testing.assert_allclose(fused.sum(1), 1)
        np.testing.assert_array_equal(fused.argmax(1), y)


if __name__ == "__main__":
    unittest.main()
