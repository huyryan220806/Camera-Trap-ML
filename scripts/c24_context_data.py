"""Prepare nearest same-sequence SWG frames without reading their labels or boxes."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time

from PIL import Image
import requests

from download_subset import BASE, ROOT, atomic_json, load_json, sha256

OUT = ROOT / "outputs/c24/context"
PACK = ROOT / "outputs/c16/expanded/pack"
INVENTORY = ROOT / "outputs/c23/nearby_frame_manifest.json"
TLS = threading.local()


def manifests():
    pack = load_json(PACK / "pack.json")
    if sha256(PACK / "rows.json") != pack["files"]["rows.json"]:
        raise ValueError("Focal rows changed")
    meta = load_json(PACK / "rows.json")
    support_path = ROOT / "outputs/c22/support/rows.json"
    if sha256(support_path) != load_json(ROOT / "outputs/c22/support_features.json")["rows"]:
        raise ValueError("Training supplement changed")
    return {"train": meta["train"] + meta["extra"] + load_json(support_path), "val": meta["val"]}


def make_jobs():
    rows = manifests()
    nearby = load_json(INVENTORY)
    assert set(nearby) == set(rows)
    for key in ("location", "seq_id", "image_id", "crop_id"):
        if {r[key] for r in rows["train"]} & {r[key] for r in rows["val"]}:
            raise ValueError(f"Split overlap: {key}")
    all_focal = {r["image_id"] for split in rows.values() for r in split}
    detected = {r["crop_id"]: r["bbox_xyxy"] for r in load_json(ROOT/"outputs/c16/extension/candidates.json")
                if r["crop_id"].endswith("_MDv5a")}
    jobs = {}
    db_uri = (ROOT / "data/interim/swg.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(db_uri, uri=True) as db:
        for split, focal in rows.items():
            split_jobs = {}
            for r in focal:
                n = nearby[split].get(r["image_id"])
                if n is None:
                    continue
                peer = n["image_id"]
                if peer in all_focal:
                    raise ValueError("A scored frame was selected as an extra frame")
                source = db.execute("SELECT seq_id,location,datetime,width,height FROM images WHERE id=?",
                                    (r["image_id"],)).fetchone()
                target = db.execute("SELECT seq_id,location,datetime,width,height,file_name,is_public,corrupt FROM images WHERE id=?",
                                    (peer,)).fetchone()
                if (source[:2] != (r["seq_id"], r["location"]) or target[:2] != source[:2]
                        or target[5:] != (n["file_name"], 1, 0)
                        or not target[5].startswith("public/") or ".." in Path(target[5]).parts
                        or abs((datetime.fromisoformat(target[2])-datetime.fromisoformat(source[2])).total_seconds()) != n["seconds"]
                        or not 0 <= n["seconds"] <= 10):
                    raise ValueError("Nearby-frame provenance mismatch")
                box = db.execute("SELECT bbox FROM boxes WHERE id=? AND image_id=? AND status='valid'",
                                 (r["crop_id"].split("_",1)[1],r["image_id"])).fetchone()
                if box:
                    x,y,w,h = json.loads(box[0])
                elif r["crop_id"] in detected and split == "train":
                    x,y,x2,y2 = detected[r["crop_id"]]
                    w,h = x2-x,y2-y
                else:
                    raise ValueError("Missing focal geometry")
                # Same stationary camera. Allow 25% movement on either side of the focal box.
                coords = [(x-.25*w)/source[3], (y-.25*h)/source[4],
                          (x+1.25*w)/source[3], (y+1.25*h)/source[4]]
                item = split_jobs.setdefault(peer,dict(peer=peer,filename=target[5],size=list(target[3:5]),requests=[]))
                item["requests"].append(dict(focal=r["image_id"],crop_id=r["crop_id"],coords=coords))
            jobs[split] = split_jobs
    if jobs["train"].keys() & jobs["val"].keys():
        raise ValueError("A peer appears on both sides of the split")
    return jobs


def build_crops(item):
    peer = item["peer"]
    frame = OUT / "frames" / (peer+".jpg")
    receipt = OUT / "records" / (peer+".json")
    if receipt.is_file():
        saved = load_json(receipt)
        if (saved["job"] != item or not frame.is_file() or sha256(frame) != saved["frame_sha256"]
                or any(sha256(OUT/r["path"]) != r["sha256"] for r in saved["crops"])):
            raise ValueError("Changed nearby frame or crops " + peer)
        return saved["crops"]
    existing = [ROOT / "data/images" / s / item["filename"] for s in ("swg_pilot_v2","swg_w5_extension")]
    if not frame.is_file():
        tmp = frame.with_suffix(".part")
        cache = next((p for p in existing if p.is_file()), None)
        if cache:
            tmp.write_bytes(cache.read_bytes())
        else:
            if not hasattr(TLS,"session"):
                TLS.session = requests.Session()
            for attempt in range(3):
                try:
                    with TLS.session.get(BASE+item["filename"],timeout=(12,35)) as response:
                        response.raise_for_status()
                        data = response.content
                        expected = [x.strip()[4:] for x in response.headers.get("x-goog-hash","").split(",") if x.strip().startswith("md5=")]
                        if expected and base64.b64encode(hashlib.md5(data).digest()).decode() != expected[0]:
                            raise ValueError("Download checksum failed")
                        tmp.write_bytes(data)
                    break
                except (OSError,requests.RequestException,ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(.5 * (attempt+1))
        with Image.open(tmp) as im:
            im.verify()
        tmp.replace(frame)
    out_rows = []
    with Image.open(frame) as im:
        if tuple(item["size"]) != im.size:
            raise ValueError(f"Dimension mismatch at {peer}: {im.size} vs {item['size']}")
        rgb = im.convert("RGB")
        for r in item["requests"]:
            bounds = tuple(round(min(1,max(0,v))*im.size[j%2]) for j,v in enumerate(r["coords"]))
            crop = rgb.crop(bounds)
            crop.thumbnail((512,512), Image.Resampling.LANCZOS)
            path = Path("crops")/(r["crop_id"]+".png")
            crop.save(OUT/path, compress_level=1)
            out_rows.append(dict(crop_id=r["crop_id"],image_id=r["focal"],peer=peer,
                                 path=path.as_posix(),sha256=sha256(OUT/path),bounds=bounds))
    atomic_json(receipt,dict(job=item,crops=out_rows,frame_sha256=sha256(frame)))
    return out_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train","val","both"), default="both")
    ap.add_argument("--workers",type=int,default=12)
    a = ap.parse_args()
    jobs = make_jobs()
    for name in ("frames","records","crops"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    for split in (("val","train") if a.split=="both" else (a.split,)):
        done,errors = [],{}
        with ThreadPoolExecutor(a.workers) as pool:
            futures={pool.submit(build_crops,x):key for key,x in jobs[split].items()}
            for j,f in enumerate(as_completed(futures),start=1):
                try:
                    done.extend(f.result())
                except (requests.RequestException,OSError) as e:
                    errors[futures[f]]=str(e)
                if j%100==0 or j==len(futures):
                    print(split,j,"/",len(futures),"failed",len(errors),flush=True)
        if errors:
            atomic_json(OUT / (split+"_unavailable.json"),errors)
            raise RuntimeError(f"Retry {len(errors)} failed downloads with the same command")
        order = {r["crop_id"]:j for j,r in enumerate(manifests()[split])}
        done.sort(key=lambda r:order[r["crop_id"]])
        assert len(done)==len({r["crop_id"] for r in done})
        atomic_json(OUT/(split+"_crops.json"),done)


if __name__=="__main__":
    main()
