"""Guards of the C25/C26 workflow that run without GPUs, encoders or the large working-copy inputs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c25_fusion
import c25_mca_oof
import c26_peer_mca


def write_lock(root, **fields):
    path = Path(root) / "outputs/c26/model/locked_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields), encoding="utf-8")


class C26AdoptionGuard(unittest.TestCase):
    def test_missing_lock_stops(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            c26_peer_mca.require_adopted(tmp)

    def test_rejected_lock_blocks_deploy_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_lock(tmp, model="C26", adopted=False)
            with self.assertRaises(SystemExit) as stop:
                c26_peer_mca.require_adopted(tmp)
            self.assertIn("rejected", str(stop.exception))
            args = type("A", (), {"root": Path(tmp), "workers": 0})()
            for phase in (c26_peer_mca.run_deploy, c26_peer_mca.run_evaluate):
                with self.assertRaises(SystemExit) as blocked:
                    phase(args)
                self.assertIn("rejected", str(blocked.exception))

    def test_adopted_lock_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_lock(tmp, model="C26", adopted=True, oof_scores_sha256="x")
            self.assertTrue(c26_peer_mca.require_adopted(tmp)["adopted"])


class C25AdapterStaging(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.released = self.root / c25_mca_oof.RELEASED
        self.released.parent.mkdir(parents=True)
        self.released.write_bytes(b"adapter")
        self.digest = hashlib.sha256(b"adapter").hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def test_stage_copies_verified_adapter_where_the_cli_reads_it(self):
        target = c25_mca_oof.stage_adapter(self.root, self.digest)
        self.assertEqual(target, self.root / c25_mca_oof.STAGED)
        self.assertEqual(target.read_bytes(), b"adapter")
        self.assertEqual(c25_mca_oof.adapter_path(self.root, self.digest), target)

    def test_cli_falls_back_to_released_adapter(self):
        self.assertEqual(c25_mca_oof.adapter_path(self.root, self.digest), self.released)

    def test_wrong_hash_is_refused(self):
        with self.assertRaises(ValueError):
            c25_mca_oof.stage_adapter(self.root, "0" * 64)
        with self.assertRaises(ValueError):
            c25_mca_oof.adapter_path(self.root, "0" * 64)


class RunnerCheck(unittest.TestCase):
    def test_missing_working_copy_runner_is_named(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit) as stop:
            c25_fusion.require_runners(Path(tmp), ["scripts/predict_c24.py"])
        self.assertIn("scripts/predict_c24.py", str(stop.exception))


class FusionEndpoints(unittest.TestCase):
    def test_mix_endpoints_are_exact(self):
        import numpy as np
        a, b = np.full((3, 8), 1 / 8), np.eye(8)[:3]
        np.testing.assert_array_equal(c25_fusion.mix(a, b, 0.), a)
        np.testing.assert_array_equal(c25_fusion.mix(a, b, 1.), b)


if __name__ == "__main__":
    unittest.main()
