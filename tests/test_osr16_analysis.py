import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import osr16_analysis as A  # noqa: E402
import osr16_eval as E  # noqa: E402


def test_boot_auroc_matches_per_draw_auroc_w():
    rng = np.random.default_rng(0)
    known = np.round(rng.normal(1, 1, 60), 1)  # rounding makes ties
    unknown = np.round(rng.normal(0, 1, 40), 1)
    lk, lu = rng.integers(0, 7, 60), rng.integers(0, 7, 40)
    draws = np.stack([np.bincount(rng.integers(0, 7, 7), minlength=7) for _ in range(50)])
    got = A.boot_auroc(known, unknown, lk, lu, draws, chunk=13)
    for d, g in zip(draws, got):
        wk, wu = d[lk], d[lu]
        if wk.sum() == 0 or wu.sum() == 0:
            assert np.isnan(g)
        else:
            assert abs(g - E.auroc_w(known, unknown, wk, wu)) < 1e-12


def test_holm():
    np.testing.assert_allclose(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
