"""Read-only audit of the new TV3 crop run and TV2's exported TV4 result."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import jsonschema


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for name in ("tv1", "tv2", "tv3", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = {"review_date": "2026-10-11", "commits": {name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=getattr(args, name), text=True).strip() for name in ("tv2", "tv3")}}
    cmap_path = args.tv3 / "data/processed/v1/class_map.json"
    cmap = json.loads(cmap_path.read_text())
    v2_ids = {r["image_id"] for split in ("train", "val") for r in rows(args.tv1 / f"data/processed/v2/{split}.jsonl")}
    run = args.tv3 / "data/crops/v1_run02"
    counts = {}
    for split, limit in (("train", 4000), ("val", 1000)):
        source_path = args.tv3 / f"data/processed/v1/{split}.jsonl"
        target = {r["image_id"]: r for r in rows(source_path)[:limit]}
        crops = rows(run / f"crop_manifest_{split}.jsonl")
        errors = rows(run / f"crop_errors_{split}.jsonl")
        parent_ids = {r["image_id"] for r in crops}
        success_box_ids = {r["crop_id"] for r in crops}
        fatal_box_ids = {r["crop_id"] for r in errors if r.get("crop_id") and r["reason"] in ("invalid_box_geometry", "missing_box_label", "missing_bbox")}
        accounted = success_box_ids | fatal_box_ids
        fully_accounted = sum(all(f"{r['image_id']}_{b['annotation_id']}" in accounted for b in r["boxes"]) for r in target.values())
        mismatches = []
        for row in crops:
            parent = target.get(row["image_id"])
            boxes = [] if not parent else [b for b in parent["boxes"] if b["annotation_id"] == row["annotation_id"]]
            if (not parent or len(boxes) != 1 or boxes[0]["label"] != row["label"]
                    or boxes[0]["bbox_xywh"] != row["bbox_xywh_original"]
                    or cmap.get(str(row["class_id"])) != row["label"] or row["split"] != split):
                mismatches.append(row["crop_id"])
        meta_path = run / f"run_meta_{split}.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        counts[split] = {
            "selected_parent_images": limit, "crop_rows": len(crops), "parent_images_with_crops": len(parent_ids),
            "fully_accounted_parents_in_metadata": fully_accounted, "unresolved_parents_in_metadata": limit - fully_accounted,
            "duplicate_crop_ids": len(crops) - len(success_box_ids), "outside_selected_parent_ids": len(parent_ids - set(target)),
            "annotation_mapping_mismatches": mismatches, "parent_images_in_tv1_v2": len(parent_ids & v2_ids),
            "error_rows": len(errors), "error_reasons": dict(Counter(r["reason"] for r in errors)),
            "crop_class_counts": dict(sorted(Counter(r["label"] for r in crops).items())),
            "crop_files_in_checkout": sum((args.tv3 / r["file_path"]).is_file() for r in crops),
            "run_meta_present": meta is not None,
            "run_meta_matches_source": None if meta is None else (meta["manifest_sha256"] == sha(source_path) and meta["class_map_sha256"] == sha(cmap_path) and meta["limit"] == limit and meta["split"] == split and meta["manifest_version"] == "v1"),
        }
    result["tv3_v1_run02"] = counts
    export = json.loads((args.tv2 / "reports/tv2/final_handoff/tv4_exported_result.json").read_text())
    schema = json.loads((args.tv1 / "contracts/detector_demo.schema.json").read_text())
    jsonschema.validate(export, schema)
    result["tv2_exported_tv4_result_valid_against_handoff_schema"] = True
    result["scope"] = "Metadata audit only for TV3; ignored crop JPEGs not downloaded or inspected."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
