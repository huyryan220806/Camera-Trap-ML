"""Independent end-to-end regression checks; temporary fixtures, no HTTP access."""

import argparse
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from PIL import Image

HELPERS = Path(__file__).resolve().parents[1] / "review_w2_round2/reproduce_tv3.py"
spec = importlib.util.spec_from_file_location("round4_helpers", HELPERS)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


class ReviewChecks(unittest.TestCase):
    crop = None
    dataset = None

    def run_crop(self, out, limit=1, version="v1", split="train"):
        self.crop.crop_split_multithread(split, out, limit=limit, workers=1, manifest_version=version)

    def test_persist_then_resume_after_worker_io_failure(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            original = self.crop.process_record

            def fail_second(record, *args):
                if record["image_id"] == "b":
                    raise OSError("injected disk failure")
                return original(record, *args)

            with patch.object(self.crop, "process_record", side_effect=fail_second):
                with self.assertRaises(OSError):
                    self.run_crop(out, limit=2)
            manifest = out / "crop_manifest_train.jsonl"
            self.assertEqual([r["image_id"] for r in h.read_rows(manifest)], ["a"])
            with patch.object(self.crop, "process_record", wraps=original) as processed:
                self.run_crop(out, limit=2)
            self.assertEqual([call.args[0]["image_id"] for call in processed.call_args_list], ["b"])
            ds = self.dataset.CropDataset("train", out, source / "class_map.json", root=root, preflight_hash_check=True)
            self.assertEqual(len(ds), 2)

    def test_missing_metadata_rejected_without_writing(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            self.run_crop(out)
            manifest = out / "crop_manifest_train.jsonl"
            before = manifest.read_bytes()
            meta = out / "run_meta_train.json"
            meta.unlink()
            with patch.object(self.crop, "process_record") as processed:
                with self.assertRaises(ValueError):
                    self.run_crop(out)
                processed.assert_not_called()
            self.assertFalse(meta.exists())
            self.assertEqual(manifest.read_bytes(), before)

    def test_http_hash_accepts_correct_and_rejects_changed_bytes(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            good = (root / "a.png").read_bytes()
            (root / "a.png").unlink()
            buf = BytesIO()
            Image.new("RGB", (32, 32), "blue").save(buf, format="PNG")
            for raw, expected_rows in ((buf.getvalue(), 0), (good, 1)):
                response = Mock(content=raw)
                response.raise_for_status.return_value = None
                with patch.object(self.crop.requests, "get", return_value=response):
                    rows, errors = self.crop.process_record(records[0], out, "train", {"sambar": 0})
                self.assertEqual(len(rows), expected_rows)
                self.assertEqual([e["reason"] for e in errors], [] if expected_rows else ["source_hash_mismatch"])

    def test_truncated_tail_repaired_when_pending_is_zero(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            self.run_crop(out)
            manifest = out / "crop_manifest_train.jsonl"
            before = manifest.read_bytes()
            manifest.write_bytes(before + b'{"crop_id":')
            with patch.object(self.crop, "process_record") as processed:
                self.run_crop(out)
                processed.assert_not_called()
            self.assertEqual(len(h.read_rows(manifest)), 1)
            ds = self.dataset.CropDataset("train", out, source / "class_map.json", root=root, preflight_hash_check=True)
            self.assertEqual(len(ds), 1)

    def test_mid_file_corruption_rejected_without_overwrite(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            self.run_crop(out)
            manifest = out / "crop_manifest_train.jsonl"
            original = manifest.read_bytes()
            damaged = original + b"BROKEN\n" + original
            manifest.write_bytes(damaged)
            with self.assertRaises(ValueError):
                self.run_crop(out)
            self.assertEqual(manifest.read_bytes(), damaged)

    def test_multi_box_missing_crop_repair_and_no_duplicates(self):
        with h.fixture(self.crop, box_count=2) as (root, source, v2, out, records):
            self.run_crop(out)
            manifest = out / "crop_manifest_train.jsonl"
            both = h.read_rows(manifest)
            (root / both[1]["file_path"]).unlink()
            h.write_rows(manifest, both[:1])
            self.run_crop(out)
            self.run_crop(out)
            rows = h.read_rows(manifest)
            self.assertEqual(len(rows), 2)
            self.assertEqual(len({r["crop_id"] for r in rows}), 2)
            ds = self.dataset.CropDataset("train", out, source / "class_map.json", root=root, preflight_hash_check=True)
            self.assertEqual(len(ds), 2)

    def test_limit_stays_fixed_and_source_change_rejected(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            self.run_crop(out)
            self.run_crop(out)
            self.assertEqual(len(h.read_rows(out / "crop_manifest_train.jsonl")), 1)
            v2.mkdir()
            (v2 / "class_map.json").write_bytes((source / "class_map.json").read_bytes())
            h.write_rows(v2 / "train.jsonl", records[1:])
            with self.assertRaises(ValueError):
                self.run_crop(out, version="v2")

    def test_train_val_metadata_share_one_output_directory(self):
        with h.fixture(self.crop) as (root, source, v2, out, records):
            h.write_rows(source / "val.jsonl", [{**records[1], "split": "val"}])
            self.run_crop(out)
            self.run_crop(out, split="val")
            self.assertTrue((out / "run_meta_train.json").is_file())
            self.assertTrue((out / "run_meta_val.json").is_file())
            self.assertEqual([r["image_id"] for r in h.read_rows(out / "crop_manifest_val.jsonl")], ["b"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ReviewChecks.crop = h.load_module("round4_crop", args.repo / "scripts/crop_dataset.py")
    ReviewChecks.dataset = h.load_module("round4_dataset", args.repo / "src/data/crop_dataset.py")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReviewChecks)
    names = [test.id() for test in suite]
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    report = {"review_date": "2026-10-14", "tests_run": result.testsRun, "tests": names,
              "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
              "passed": result.wasSuccessful(), "details": [(test.id(), error) for test, error in result.failures + result.errors],
              "scope": "Independent end-to-end fixtures. Real runner/writer/loader; mocked HTTP; no source artifact changes."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
