"""Recreate the nine newly committed crops without modifying TV3 artifacts."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch


def rows(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_rows(path):
    return rows(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tv1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, tv1 = args.repo.resolve(), args.tv1.resolve()
    baseline = "d2b5c0ab0a88a6ebf9f17fe91d764a5e09348365"
    manifest = "data/crops/v1_run03/crop_manifest_train.jsonl"
    old = rows(subprocess.check_output(["git", "show", f"{baseline}:{manifest}"], cwd=repo, text=True))
    current = read_rows(repo / manifest)
    if current[:len(old)] != old:
        raise ValueError("Existing manifest rows changed")
    added = current[len(old):]
    previous = json.loads((tv1 / "reports/review_w2_round4/artifact_audit.json").read_text())
    unresolved = set(previous["train"]["unresolved_parent_ids"])
    if len(added) != 9 or {r["image_id"] for r in added} != unresolved:
        raise ValueError("Additions do not exactly cover previous unresolved images")
    source = {r["image_id"]: r for r in read_rows(repo / "data/processed/v1/train.jsonl")[:4000]}
    cache = {r["image_id"]: r for r in read_rows(tv1 / "data/processed/v2/train.jsonl")}
    cmap = json.loads((repo / "data/processed/v1/class_map.json").read_text())
    spec = importlib.util.spec_from_file_location("round5_crop", repo / "scripts/crop_dataset.py")
    crop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crop)
    result = {
        "review_date": "2026-10-14",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "baseline": baseline,
        "existing_rows_unchanged": True,
        "exactly_covers_previous_unresolved": True,
        "added_rows": len(added),
        "results": [],
    }
    staging = tv1 / "outputs/review_w2_round5"
    staging.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify-added-", dir=staging) as temporary:
        with patch.object(crop, "ROOT", tv1):
            for expected in added:
                record = dict(source[expected["image_id"]])
                if record["image_id"] in cache:
                    record["quality"] = cache[record["image_id"]]["quality"]
                raw, origin = crop.load_source_image(record)
                if raw is None:
                    item = {"image_id": record["image_id"], "passed": False, "error": origin}
                else:
                    with patch.object(crop, "load_source_image", return_value=(raw, origin)):
                        generated, errors = crop.process_record(record, Path(temporary), "train", {v: int(k) for k, v in cmap.items()})
                    matching = [r for r in generated if r["crop_id"] == expected["crop_id"]]
                    differences = [] if len(matching) == 1 else ["crop_count"]
                    if len(matching) == 1:
                        differences = [key for key in expected if key != "file_path" and matching[0].get(key) != expected[key]]
                    item = {"image_id": record["image_id"], "crop_id": expected["crop_id"],
                            "source": origin, "source_sha256": crop.sha256_bytes(raw),
                            "source_hash_checked_against_tv1": bool(record.get("quality", {}).get("sha256")),
                            "errors": errors, "differing_fields": differences,
                            "passed": len(generated) == 1 and not errors and not differences}
                result["results"].append(item)
                result["finished_images"] = len(result["results"])
                result["passed"] = len(result["results"]) == 9 and all(r["passed"] for r in result["results"])
                args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(item), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
