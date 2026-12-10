"""Audit v1_run03 metadata and optionally reproduce one cached train image per class."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tv1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spot-check", action="store_true")
    args = parser.parse_args()
    args.repo, args.tv1 = args.repo.resolve(), args.tv1.resolve()
    cmap_path = args.repo / "data/processed/v1/class_map.json"
    cmap = json.loads(cmap_path.read_text())
    v2_train = {r["image_id"]: r for r in rows(args.tv1 / "data/processed/v2/train.jsonl")}
    run = args.repo / "data/crops/v1_run03"
    report = {"review_date": "2026-10-14", "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(), "run": "v1_run03"}
    parents, all_crops = {}, {}
    for split, limit in (("train", 4000), ("val", 1000)):
        source_path = args.repo / f"data/processed/v1/{split}.jsonl"
        target = {r["image_id"]: r for r in rows(source_path)[:limit]}
        crops = rows(run / f"crop_manifest_{split}.jsonl")
        all_crops[split] = crops
        errors = rows(run / f"crop_errors_{split}.jsonl")
        parents[split] = {r["image_id"] for r in crops}
        success_ids = {r["crop_id"] for r in crops}
        fatal_ids = {e["crop_id"] for e in errors if e.get("crop_id") and e["reason"] in ("invalid_box_geometry", "missing_box_label", "missing_bbox")}
        unresolved = sorted(r["image_id"] for r in target.values() if not all(f"{r['image_id']}_{b['annotation_id']}" in success_ids | fatal_ids for b in r["boxes"]))
        mismatches = []
        for crop in crops:
            parent = target.get(crop["image_id"])
            boxes = [] if not parent else [b for b in parent["boxes"] if b["annotation_id"] == crop["annotation_id"]]
            if (len(boxes) != 1 or boxes[0]["label"] != crop["label"] or boxes[0]["bbox_xywh"] != crop["bbox_xywh_original"]
                    or cmap.get(str(crop["class_id"])) != crop["label"] or crop["split"] != split):
                mismatches.append(crop["crop_id"])
        meta = json.loads((run / f"run_meta_{split}.json").read_text())
        expected = {"manifest_version": "v1", "split": split, "limit": limit,
                    "manifest_sha256": sha(source_path), "class_map_sha256": sha(cmap_path)}
        report[split] = {"target_images": limit, "parent_images_with_crops": len(parents[split]), "crop_rows": len(crops),
                         "duplicate_crop_ids": len(crops) - len(success_ids), "outside_target_ids": sorted(parents[split] - set(target)),
                         "annotation_mapping_mismatches": mismatches, "run_meta_matches_source": meta == expected,
                         "error_reasons": dict(Counter(e["reason"] for e in errors)),
                         "unresolved_parent_ids": unresolved, "unresolved_count": len(unresolved),
                         "crop_class_counts": dict(sorted(Counter(c["label"] for c in crops).items())),
                         "crop_jpegs_present_in_checkout": sum((args.repo / c["file_path"]).is_file() for c in crops)}
    report["train_val_parent_overlap"] = len(parents["train"] & parents["val"])
    prior_meta = json.loads((args.repo / "data/crops/v1_run02/run_meta_train.json").read_text())
    report["run02_missing_train_metadata_restored_and_hash_valid"] = (
        prior_meta["manifest_sha256"] == sha(args.repo / "data/processed/v1/train.jsonl")
        and prior_meta["class_map_sha256"] == sha(cmap_path) and prior_meta["split"] == "train" and prior_meta["limit"] == 4000)
    if args.spot_check:
        spec = importlib.util.spec_from_file_location("round4_real_crop", args.repo / "scripts/crop_dataset.py")
        crop_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(crop_module)
        chosen = {}
        expected_crops = {c["crop_id"]: c for c in all_crops["train"]}
        for c in sorted(all_crops["train"], key=lambda r: (r["image_id"], r["crop_id"])):
            if c["image_id"] in v2_train:
                chosen.setdefault(c["label"], c["image_id"])
        staging = args.tv1 / "outputs/review_w2_round4"
        staging.mkdir(parents=True, exist_ok=True)
        results = []
        with tempfile.TemporaryDirectory(prefix="real-crop-", dir=staging) as temporary:
            with patch.object(crop_module, "ROOT", args.tv1), patch.object(crop_module.requests, "get", side_effect=AssertionError("Network forbidden in spot check")):
                for label, image_id in sorted(chosen.items()):
                    record = v2_train[image_id]
                    source = (args.tv1 / record["quality"]["local_path"]).resolve()
                    if not source.is_relative_to(args.tv1) or sha(source) != record["quality"]["sha256"]:
                        raise ValueError(f"Changed TV1 source image: {image_id}")
                    generated, errors = crop_module.process_record(record, Path(temporary), "train", {v: int(k) for k, v in cmap.items()})
                    results.append({"label": label, "image_id": image_id, "crop_count": len(generated), "errors": errors,
                                    "matching_committed_crop_hashes": sum(r["sha256"] == expected_crops.get(r["crop_id"], {}).get("sha256") for r in generated)})
        report["real_train_spot_check"] = results
        report["spot_check_scope"] = "One locally available train image per class, original source SHA verified against TV1 v2; recropped temporarily and compared with run03 hashes. No HTTP or validation/test image inference."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
