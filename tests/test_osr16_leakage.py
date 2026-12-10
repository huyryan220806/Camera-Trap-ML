import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import osr16_analysis as A  # noqa: E402
import osr16_leakage as L  # noqa: E402


def test_per_label_combination_equals_pooled_auroc():
    rng = np.random.default_rng(1)
    known = np.round(rng.normal(1, 1, 80), 1)
    unknown = np.round(rng.normal(0, 1, 60), 1)
    lab = rng.integers(0, 4, 60)
    lk, lu = rng.integers(0, 9, 80), rng.integers(0, 9, 60)
    draws = np.stack([np.bincount(rng.integers(0, 9, 9), minlength=9) for _ in range(40)])
    pooled = A.boot_auroc(known, unknown, lk, lu, draws)
    aucs = [A.boot_auroc(known, unknown[lab == j], lk, lu[lab == j], draws) for j in range(4)]
    weights = [draws[:, lu[lab == j]].sum(1) for j in range(4)]
    np.testing.assert_allclose(L.combine(aucs, weights), pooled, atol=1e-12)


def test_removal_never_drops_known_rows():
    import osr16_eval as E
    rem = L.removal(A.taxonomy(), E.sn_indices())
    known = set(E.sn_indices().tolist())
    assert all(not (set(v) & known) for v in rem.values())
    assert len(rem["red_muntjac"]) > 0 and len(rem["unidentified_bird"]) > 1000
