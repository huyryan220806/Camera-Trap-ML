"""Verify the handed-off B0 weights and rerun validation without retraining."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import requests

EXPECTED_SHA = "d1ba497f1c21a5a259a99f55335d47288ee047f7f1c6236ec8b8dfa439649680"
EXPECTED_BYTES = 44837567
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id=18ESoOAV8KqvSV2StS808BvKkcWaNSpUr&export=download&confirm=t"
SHARED_URL = "https://drive.google.com/file/d/18ESoOAV8KqvSV2StS808BvKkcWaNSpUr/view?usp=drive_link"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ledger(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tv1", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.repo, args.tv1 = args.repo.resolve(), args.tv1.resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.cache / "best_model.pth"
    result = {"review_date": "2026-10-11", "shared_url": SHARED_URL, "authenticated_request": False}
    try:
        if not checkpoint.exists():
            print("Downloading the handed-off checkpoint", flush=True)
            temporary = checkpoint.with_suffix(".part")
            with requests.get(DOWNLOAD_URL, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                if "text/html" in response.headers.get("Content-Type", ""):
                    raise ValueError("Expected weights, received a web page")
                count = 0
                with temporary.open("wb") as destination:
                    for block in response.iter_content(1024 * 1024):
                        count += len(block)
                        if count > EXPECTED_BYTES:
                            raise ValueError("Download exceeds the handed-off checkpoint size")
                        destination.write(block)
            if temporary.stat().st_size != EXPECTED_BYTES or sha(temporary) != EXPECTED_SHA:
                raise ValueError("Downloaded checkpoint does not match handed-off SHA/size")
            temporary.replace(checkpoint)
            result["downloaded_this_run"] = True
        else:
            result["downloaded_this_run"] = False
        if checkpoint.stat().st_size != EXPECTED_BYTES or sha(checkpoint) != EXPECTED_SHA:
            raise ValueError("Cached checkpoint does not match handed-off SHA/size")
        result.update(checkpoint_bytes=checkpoint.stat().st_size, checkpoint_sha256=sha(checkpoint))
        print("Weights hash/size match; preparing only the 64 validation images", flush=True)
        run = args.repo / "experiments/B0_run01"
        before = ledger(run)
        v2 = {r["image_id"]: r for r in rows(args.tv1 / "data/processed/v2/val.jsonl")}
        selected = rows(run / "used_val.jsonl")
        image_root = (args.repo / "data/images").resolve()
        for row in selected:
            quality_row = v2[row["image_id"]]
            if quality_row["split"] != "val" or quality_row["file_name"] != row["file_name"]:
                raise ValueError("Validation image identity mismatch")
            source = (args.tv1 / quality_row["quality"]["local_path"]).resolve()
            destination = (image_root / row["file_name"]).resolve()
            if not source.is_relative_to(args.tv1) or not destination.is_relative_to(image_root):
                raise ValueError("Image path outside expected root")
            expected = quality_row["quality"]["sha256"]
            if sha(source) != expected:
                raise ValueError(f"TV1 image changed: {row['image_id']}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(source, destination)
            if sha(destination) != expected:
                raise ValueError(f"Existing review image differs: {row['image_id']}")
        result["validation_images_verified_against_tv1_v2"] = len(selected)
        sys.path.insert(0, str(args.repo))
        spec = importlib.util.spec_from_file_location("tv2_review_validator", args.repo / "scripts/validate_b0.py")
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        import torch
        import torchvision
        torch.set_num_threads(4)
        result["environment"] = {"python": sys.version.split()[0], "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}
        print("Running the actual B0 checkpoint on validation only", flush=True)
        result["validation"] = validator.validate_checkpoint(checkpoint, root=args.repo)
        result["B0_run01_artifacts_unchanged"] = ledger(run) == before
        if not result["B0_run01_artifacts_unchanged"]:
            raise RuntimeError("Historical run artifacts changed")
        result["retrained"] = False
        result["test_inference_used"] = False
        result["status"] = "PASS"
    except Exception as exc:
        result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
