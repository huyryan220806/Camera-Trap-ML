"""Review probes for TV3 repair/resume; temporary synthetic fixtures, no network."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from PIL import Image


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def fixture(crop, *, box_count=1, second_box_invalid=False):
    with tempfile.TemporaryDirectory(prefix="tv3-round2-") as tmp:
        root = Path(tmp)
        source = root / "v1"
        source.mkdir()
        v2 = root / "v2"
        out = root / "crops"
        out.mkdir()
        (source / "class_map.json").write_text('{"0":"sambar","1":"chinese_serow"}')
        records = []
        for image_id in ("a", "b"):
            path = root / f"{image_id}.png"
            Image.new("RGB", (32, 32), "red").save(path)
            boxes = [{"annotation_id": f"box-{i}", "label": "sambar", "bbox_xywh": [0, 0, 16, 16]}
                     for i in range(box_count)]
            if second_box_invalid:
                boxes[1]["bbox_xywh"] = [0, 0, 1, 1]
            records.append({"image_id": image_id, "file_name": path.name, "url": "https://fixture.invalid/image",
                            "width": 32, "height": 32, "split": "train", "label": "sambar", "class_id": 0,
                            "quality": {"local_path": path.name, "sha256": sha(path)}, "boxes": boxes})
        write_rows(source / "train.jsonl", records)
        with patch.object(crop, "ROOT", root), patch.object(crop, "MANIFEST_V1_DIR", source), patch.object(crop, "MANIFEST_V2_DIR", v2), patch.object(crop.requests, "get", side_effect=AssertionError("Network is forbidden in this probe")):
            yield root, source, v2, out, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    crop = load_module("review_tv3_pipeline", args.repo / "scripts/crop_dataset.py")
    dataset = load_module("review_tv3_dataset", args.repo / "src/data/crop_dataset.py")
    result = {}

    with fixture(crop) as (root, source, v2, out, records):
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        manifest = out / "crop_manifest_train.jsonl"
        first = read_rows(manifest)
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        result["unchanged_source_limit_is_stable"] = read_rows(manifest) == first
        (root / first[0]["file_path"]).unlink()
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        repaired = read_rows(manifest)
        try:
            dataset.CropDataset("train", out, source / "class_map.json", root=root)
            error = None
        except (ValueError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        result["missing_crop_repair"] = {
            "file_restored": (root / first[0]["file_path"]).is_file(),
            "manifest_rows": len(repaired), "crop_id_counts": dict(Counter(row["crop_id"] for row in repaired)),
            "dataset_error": error,
        }

    with fixture(crop, box_count=2) as (root, source, v2, out, records):
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        manifest = out / "crop_manifest_train.jsonl"
        both = read_rows(manifest)
        write_rows(manifest, both[:1])
        (root / both[1]["file_path"]).unlink()
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        result["partial_multi_box_resume"] = {
            "expected_boxes": 2, "manifest_rows_after_resume": len(read_rows(manifest)),
            "second_crop_restored": (root / both[1]["file_path"]).is_file(),
        }

    with fixture(crop, box_count=2, second_box_invalid=True) as (root, source, v2, out, records):
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        valid = read_rows(out / "crop_manifest_train.jsonl")[0]
        (root / valid["file_path"]).unlink()
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        result["one_invalid_box_blocks_valid_crop_repair"] = {
            "logged_reason": read_rows(out / "crop_errors_train.jsonl")[0]["reason"],
            "valid_crop_restored": (root / valid["file_path"]).is_file(),
        }

    with fixture(crop) as (root, source, v2, out, records):
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        v2.mkdir()
        (v2 / "class_map.json").write_bytes((source / "class_map.json").read_bytes())
        write_rows(v2 / "train.jsonl", records[1:])
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        result["automatic_v1_to_v2_transition"] = {
            "selected_v2_ids": [r["image_id"] for r in records[1:]],
            "manifest_parent_ids": [r["image_id"] for r in read_rows(out / "crop_manifest_train.jsonl")],
            "command_limit": 1,
        }

    with fixture(crop) as (root, source, v2, out, records):
        Image.new("RGB", (32, 32), "blue").save(root / "a.png")
        output, errors = crop.process_record(records[0], out, "train", {"sambar": 0})
        result["modified_v2_source_image"] = {
            "source_hash_matches_frozen": sha(root / "a.png") == records[0]["quality"]["sha256"],
            "accepted_crop_rows": len(output), "errors": errors,
        }

    with fixture(crop) as (root, source, v2, out, records):
        manifest = out / "crop_manifest_train.jsonl"
        manifest.write_text('{"image_id":', encoding="utf-8")
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        try:
            read_rows(manifest)
            error = None
        except json.JSONDecodeError as exc:
            error = str(exc)
        result["truncated_tail_resume"] = {"runner_returned_normally": True, "manifest_parse_error": error}

    with fixture(crop) as (root, source, v2, out, records):
        write_rows(out / "crop_errors_train.jsonl", [{"image_id": "a", "reason": "download_failed"}])
        crop.crop_split_multithread("train", out, limit=1, workers=1)
        result["download_failure_retried"] = len(read_rows(out / "crop_manifest_train.jsonl")) == 1
        original = read_rows(out / "crop_manifest_train.jsonl")[0]
        checks = {}
        for name, changes, hash_check in (
            ("split", {"split": "val"}, False),
            ("mapping", {"class_id": 1}, False),
            ("hash_opt_in", {"sha256": "0" * 64}, True),
        ):
            write_rows(out / "crop_manifest_train.jsonl", [{**original, **changes}])
            try:
                dataset.CropDataset("train", out, source / "class_map.json", root=root, preflight_hash_check=hash_check)
                checks[name] = "ACCEPTED"
            except ValueError:
                checks[name] = "REJECTED"
        result["dataset_checks"] = checks

    result["scope"] = "Synthetic temporary fixtures; real crop runner/decoder/writer/loader; no network or original artifact edits."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
