"""Round-3 probes using the temporary fixture helper preserved from round 2."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
import importlib.util

HELPERS_PATH = Path(__file__).resolve().parents[1] / "review_w2_round2/reproduce_tv3.py"
spec = importlib.util.spec_from_file_location("tv3_review_helpers", HELPERS_PATH)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def run(crop, out, limit=1, version="v1"):
    crop.crop_split_multithread("train", out, limit=limit, workers=1, manifest_version=version)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    crop = h.load_module("round3_crop", args.repo / "scripts/crop_dataset.py")
    dataset = h.load_module("round3_dataset", args.repo / "src/data/crop_dataset.py")
    result = {}

    with h.fixture(crop) as (root, source, v2, out, records):
        run(crop, out)
        manifest = out / "crop_manifest_train.jsonl"
        first = h.read_rows(manifest)
        (root / first[0]["file_path"]).unlink()
        run(crop, out)
        ds = dataset.CropDataset("train", out, source / "class_map.json", root=root, preflight_hash_check=True)
        result["repair_missing_crop"] = {"manifest_rows": len(h.read_rows(manifest)), "dataset_samples": len(ds)}

    with h.fixture(crop, box_count=2) as (root, source, v2, out, records):
        run(crop, out)
        manifest = out / "crop_manifest_train.jsonl"
        both = h.read_rows(manifest)
        h.write_rows(manifest, both[:1])
        (root / both[1]["file_path"]).unlink()
        run(crop, out)
        result["partial_multi_box_repair"] = {"manifest_rows": len(h.read_rows(manifest)), "second_crop_restored": (root / both[1]["file_path"]).is_file()}

    with h.fixture(crop, box_count=2, second_box_invalid=True) as (root, source, v2, out, records):
        run(crop, out)
        valid = h.read_rows(out / "crop_manifest_train.jsonl")[0]
        (root / valid["file_path"]).unlink()
        run(crop, out)
        result["mixed_valid_invalid_repair"] = {"valid_crop_restored": (root / valid["file_path"]).is_file()}

    with h.fixture(crop) as (root, source, v2, out, records):
        run(crop, out)
        v2.mkdir()
        (v2 / "class_map.json").write_bytes((source / "class_map.json").read_bytes())
        h.write_rows(v2 / "train.jsonl", records[1:])
        try:
            run(crop, out, version="v2")
            rejected = False
        except ValueError:
            rejected = True
        result["source_change_with_metadata_rejected"] = rejected
        (out / "run_meta_train.json").unlink()
        run(crop, out, version="v2")
        result["existing_crops_without_metadata"] = {
            "new_source_ids": ["b"],
            "manifest_parent_ids": [r["image_id"] for r in h.read_rows(out / "crop_manifest_train.jsonl")],
            "new_meta_version": json.loads((out / "run_meta_train.json").read_text())["manifest_version"],
        }

    with h.fixture(crop) as (root, source, v2, out, records):
        raw_buffer = BytesIO()
        Image.new("RGB", (32, 32), "blue").save(raw_buffer, format="PNG")
        changed = raw_buffer.getvalue()
        (root / "a.png").write_bytes(changed)
        local_rows, local_errors = crop.process_record(records[0], out, "train", {"sambar": 0})
        (root / "a.png").unlink()
        response = Mock(content=changed)
        response.raise_for_status.return_value = None
        with patch.object(crop.requests, "get", return_value=response):
            network_rows, network_errors = crop.process_record(records[0], out, "train", {"sambar": 0})
        result["source_hash_local_vs_network"] = {
            "local_crop_rows": len(local_rows), "local_error_reasons": [e["reason"] for e in local_errors],
            "network_bytes_match_frozen_hash": crop.sha256_bytes(changed) == records[0]["quality"]["sha256"],
            "network_crop_rows": len(network_rows), "network_errors": network_errors,
        }

    with h.fixture(crop) as (root, source, v2, out, records):
        original = crop.process_record

        def fail_second(record, *args):
            if record["image_id"] == "b":
                raise OSError("injected disk failure after first image")
            return original(record, *args)

        with patch.object(crop, "process_record", side_effect=fail_second):
            try:
                run(crop, out, limit=2)
            except OSError:
                pass
        manifest = out / "crop_manifest_train.jsonl"
        before_retry = {"crop_files_saved": len(list(out.rglob("*.jpg"))), "manifest_exists": manifest.exists()}
        calls = []

        def count_calls(record, *args):
            calls.append(record["image_id"])
            return original(record, *args)

        with patch.object(crop, "process_record", side_effect=count_calls):
            run(crop, out, limit=2)
        result["interruption_loses_completion_records"] = {**before_retry, "images_reprocessed_on_retry": calls}

    with h.fixture(crop) as (root, source, v2, out, records):
        run(crop, out)
        manifest = out / "crop_manifest_train.jsonl"
        manifest.write_text(manifest.read_text(encoding="utf-8") + '{"crop_id":', encoding="utf-8")
        run(crop, out)
        try:
            dataset.CropDataset("train", out, source / "class_map.json", root=root)
            error = None
        except json.JSONDecodeError as exc:
            error = f"JSONDecodeError: {exc}"
        result["truncated_tail_after_completed_target"] = {"runner_returned_normally": True, "dataset_error": error}
        damaged = out / "middle.jsonl"
        damaged.write_text('{"crop_id":"a"}\nBROKEN\n{"crop_id":"b"}\n', encoding="utf-8")
        result["corruption_in_middle_skipped"] = len(crop.load_jsonl_safe(damaged)) == 2

    with h.fixture(crop) as (root, source, v2, out, records):
        manifest = out / "writer.jsonl"
        h.write_rows(manifest, [{"crop_id": "original"}])
        copyfile = crop.shutil.copyfile
        with patch.object(crop.shutil, "copyfile", wraps=copyfile) as copied:
            crop.atomic_rewrite_jsonl(manifest, [{"crop_id": "replacement"}])
        copied_over_target = copied.called
        before = manifest.read_bytes()

        def interrupted_copy(source_path, destination_path, **kwargs):
            Path(destination_path).write_bytes(b'{"crop_id":')
            raise OSError("injected interruption during non-atomic target copy")

        error = None
        with patch.object(crop.shutil, "copyfile", side_effect=interrupted_copy):
            try:
                crop.atomic_rewrite_jsonl(manifest, [{"crop_id": "next"}])
            except OSError as exc:
                error = str(exc)
        result["writer_replace_on_current_os"] = {
            "copy_fallback_observed": copied_over_target,
            "injected_copy_error": error,
            "old_manifest_preserved_after_failure": None if error is None else manifest.read_bytes() == before,
            "note": "No copy-fallback finding is claimed when the injected path was not exercised.",
        }

    result["scope"] = "Synthetic temporary fixtures only. Original code/artifacts unchanged. HTTP bytes mocked; no network downloads."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
