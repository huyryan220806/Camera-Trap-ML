"""Audit the SWG context cohort, projected boxes and cross-split image identity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

from PIL import Image

import c24_context_data as frames
from prepare_tv1_w6 import perceptual_hashes

OUT = frames.OUT
ROOT = frames.ROOT


def rgb_digest(rgb):
    h = hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def receipt(path):
    raw = frames.load_json(path)
    cache = OUT / "audit" / path.name
    job = raw["job"]
    file = OUT / "frames" / (job["peer"] + ".jpg")
    actual = frames.sha256(file)
    if actual != raw["frame_sha256"]:
        raise ValueError("Peer file changed " + str(file))
    crop_sha = [frames.sha256(OUT / r["path"]) for r in raw["crops"]]
    if crop_sha != [r["sha256"] for r in raw["crops"]]:
        raise ValueError("Changed peer crop bytes")
    binding = dict(receipt=frames.sha256(path), audit=frames.sha256(__file__))
    if cache.exists():
        result = frames.load_json(cache)
        if result["binding"] == binding:
            return result
    with Image.open(file) as image:
        rgb = image.convert("RGB")
        if list(rgb.size) != job["size"]:
            raise ValueError("Peer dimensions differ from source index")
        requests = {r["crop_id"]: r for r in job["requests"]}
        crops = []
        for r in raw["crops"]:
            req = requests[r["crop_id"]]
            bounds = [round(min(1,max(0,c)) * rgb.size[i%2]) for i,c in enumerate(req["coords"])]
            if r["bounds"] != bounds or r["image_id"] != req["focal"]:
                raise ValueError("Stored projected crop boundaries changed")
            expected = rgb.crop(bounds)
            expected.thumbnail((512,512),Image.Resampling.LANCZOS)
            pixels = rgb_digest(expected)
            with Image.open(OUT / r["path"]) as saved:
                if rgb_digest(saved.convert("RGB")) != pixels:
                    raise ValueError("Saved crop differs from independently projected pixels")
            crops.append(dict(id=r["crop_id"], sha256=r["sha256"], pixel_sha256=pixels))
        out = dict(id=job["peer"], sha256=actual, pixel_sha256=rgb_digest(rgb),
                   **perceptual_hashes(rgb), crops=crops, binding=binding)
    frames.atomic_json(cache, out)
    return out


def read_lines(path):
    import json
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def focal_sources():
    kit = ROOT/"outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"
    all_rows = {r["crop_id"]: (r, kit) for split in ("train","val")
                for r in read_lines(kit/"data"/(split+".jsonl"))}
    for folder, name in ((ROOT/"outputs/c15/data","candidates.json"),
                         (ROOT/"outputs/c16/extension","candidates.json"),
                         (ROOT/"outputs/c22/support","rows.json")):
        all_rows.update({r["crop_id"]:(r,folder) for r in frames.load_json(folder/name)})
    quality = {r["image_id"]:r for r in read_lines(ROOT/"data/processed/train_expansion_w6_v1/features.jsonl")
               if r["split"] in ("train","val")}
    for folder in (ROOT/"outputs/c15/data",ROOT/"outputs/c16/extension"):
        quality.update({r["image_id"]:r for r in frames.load_json(folder/"screen.json") if "pixel_sha256" in r})
    crops = {r["crop_id"]:r for r in read_lines(ROOT/"reports/colab/C04S_20261119/crop_quality_features.jsonl")}
    return all_rows, quality, crops


def near_pairs(train, valid):
    def items(rows):
        return [(r["id"],int(r["phash64"],16),int(r["dhash128"],16)) for r in rows]
    a, b = items(train), items(valid)
    return [[i,j] for i,x,y in a for j,u,v in b
            if (x^u).bit_count()<=4 and (y^v).bit_count()<=8]


def run(partial):
    (OUT/"audit").mkdir(exist_ok=True)
    records = sorted((OUT/"records").glob("*.json"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        peers = {r["id"]:r for r in pool.map(receipt,records)}
    print("Decoded geometry, image and crop hashes", len(peers), flush=True)
    if partial:
        return
    focal_meta, quality, crop_quality = focal_sources()
    jobs = frames.make_jobs()
    meta = frames.manifests()
    frame_rows, crop_rows, stats = {}, {}, {}
    for split, rows in meta.items():
        selected = set(jobs[split])
        if not selected <= peers.keys():
            raise ValueError("Not all frames have been audited")
        verified, crop_sigs, originals = {}, [], {}
        for row in rows:
            cid, image = row["crop_id"], row["image_id"]
            saved, folder = focal_meta[cid]
            if (row["seq_id"],row["location"],image)!=(saved["seq_id"],saved["location"],saved["image_id"]):
                raise ValueError("Focal source identity mismatch")
            source = quality.get(image)
            if source is None:
                source = frames.load_json(ROOT/"outputs/c22/support/frame_audit"/(image+".json"))
            if source["sha256"]!=saved["source_sha256"]:
                raise ValueError("Focal source hash mismatch")
            verified[image] = dict(id=image, **{k:source[k] for k in ("sha256","pixel_sha256","phash64","dhash128")})
            originals[cid] = (source["width"],source["height"],saved["bbox_xyxy"])
            if frames.sha256(folder/saved["path"])!=saved["sha256"]:
                raise ValueError("Changed focal crop")
            pix = crop_quality.get(cid,{}).get("pixel_sha256")
            if pix is None:
                with Image.open(folder/saved["path"]) as im:
                    pix = rgb_digest(im.convert("RGB"))
            crop_sigs.append(dict(id=cid,sha256=saved["sha256"],pixel_sha256=pix))
        source_ids = [r["image_id"] for r in frames.load_json(OUT/(split+"_crops.json"))]
        for item in jobs[split].values():
            for req in item["requests"]:
                width,height,box = originals[req["crop_id"]]
                left,top,right,bottom=req["coords"]
                bw,bh=(right-left)*width/1.5,(bottom-top)*height/1.5
                unpadded = (left*width+.25*bw,top*height+.25*bh,right*width-.25*bw,bottom*height-.25*bh)
                if max(abs(a-b) for a,b in zip(box,unpadded))>1.01:
                    raise ValueError("Peer projection does not match the focal crop " + req["crop_id"])
        frame_rows[split] = list(verified.values()) + [peers[i] for i in selected]
        crop_rows[split] = crop_sigs + [r for i in selected for r in peers[i]["crops"]]
        stats[split] = dict(images=len(verified), focal_crops=len(rows),distinct_peer_frames=len(selected),
                            available_images=len(set(source_ids)),available_crops=len(source_ids),
                            fallback_images=len(verified)-len(set(source_ids)),fallback_crops=len(rows)-len(source_ids))
    overlaps = {}
    for level, groups in (("frames",frame_rows),("crops",crop_rows)):
        for field in ("sha256","pixel_sha256"):
            a={r[field] for r in groups["train"]}
            b={r[field] for r in groups["val"]}
            overlaps[level+"_"+field]=sorted(a&b)
    near = near_pairs(frame_rows["train"],frame_rows["val"])
    binding = {s:frames.sha256(OUT/(s+"_crops.json")) for s in meta}
    out=dict(counts=stats, cross_split_exact=overlaps, cross_split_full_frame_near_pairs=near,
             near_rule="pHash64 distance <=4 and dHash128 distance <=8; candidate, requires inspection",
             geometry="Reprojected every selected focal box and compared saved peer crop decoded RGB",
             peer_selection="No neighbor species labels and no neighbor ground-truth boxes",
             bounds_limit="Crop projected from the focal frame; moving animal can leave it",
             source_files=binding, inventory_sha256=frames.sha256(frames.INVENTORY),test_evaluated=False)
    frames.atomic_json(ROOT/"reports/colab/C24/context_audit.json",out)
    print(stats,overlaps,"near-pairs:",len(near),flush=True)
    if any(overlaps.values()):
        raise ValueError("Cross-split exact duplicates require investigation")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial",action="store_true")
    run(ap.parse_args().partial)
