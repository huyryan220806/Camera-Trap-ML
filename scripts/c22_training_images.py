"""Prepare a separate camera-stratified SWG deer supplement using published animal boxes."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3

from PIL import Image

from c15_data import ROOT, atomic_json, get_frame, records, sha256, view
from c16_extra_data import duplicate, hash_record, signature
from download_subset import BASE


OUT = ROOT / "outputs/c22"
DATA = OUT / "support"
PACK = ROOT / "outputs/c16/expanded/pack"
ORIGINAL = ROOT / "data/processed/train_expansion_w6_v1"
CATEGORIES = ((0, "large_antlered_muntjac"), (2, "sambar"))
CAP = 192


def read(path):
    return json.loads(path.read_bytes())


def pick():
    snapshot = read(PACK / "rows.json")
    old = snapshot["train"] + snapshot["extra"]
    manifest = records(ROOT / "data/processed/v1/manifest_v1.jsonl")
    stations = {r["location"] for r in manifest if r["split"] == "train"}
    protected = {r["location"] for r in manifest if r["split"] != "train"}
    if stations & protected:
        raise ValueError("Camera split changed")
    blocked = {r["seq_id"] for r in old + snapshot["val"]}
    blocked.update(r["seq_id"] for r in manifest if r["split"] != "train")
    for path in (ROOT/"outputs/c15/data/candidates.json", ROOT/"outputs/c16/extension/sources.json"):
        blocked.update(r["seq_id"] for r in read(path))
    rejected = {r["image_id"] for r in records(ORIGINAL / "excluded.jsonl")}
    rejected.update(r["image_id"] for r in records(ROOT / "data/processed/comparison_v1/excluded.jsonl"))
    coverage = Counter((r["class_id"], r["location"]) for r in {s["image_id"]:s for s in old}.values())
    def order(ident):
        return hashlib.sha256(("c22|43|" + ident).encode()).digest()
    selected = []
    with sqlite3.connect((ROOT/"data/interim/swg.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        for cls, species in CATEGORIES:
            groups = defaultdict(list)
            query = """SELECT i.id,i.seq_id,i.location,i.file_name,i.width,i.height,b.id,b.bbox
                       FROM boxes b JOIN images i ON i.id=b.image_id JOIN image_labels l ON l.image_id=i.id
                       WHERE b.category_name=? AND b.status='valid' AND l.label=? AND l.nlabels=1
                       AND i.is_public=1 AND i.corrupt=0
                       AND (SELECT COUNT(*) FROM boxes b2 WHERE b2.image_id=i.id)=1"""
            for image,seq,site,path,w,h,bid,box in db.execute(query,(species,species)):
                if site not in stations or not seq or seq in blocked or image in rejected:
                    continue
                parts = PurePosixPath(path).parts
                x,y,bw,bh = json.loads(box)
                if (not parts or parts[0]!="public" or ".." in parts or not w or not h or min(bw,bh)<48
                        or min(x,y)<0 or x+bw>w+1e-6 or y+bh>h+1e-6):
                    continue
                groups[seq].append(dict(image_id=image,seq_id=seq,location=site,file_name=path,url=BASE+path,
                    width=w,height=h,split="train",label=species,class_id=cls,
                    boxes=[dict(annotation_id=bid,bbox_xywh=[x,y,bw,bh])]))
            buckets = defaultdict(list)
            for seq, members in groups.items():
                row = min(members,key=lambda r:order(r["image_id"]))
                verdict = db.execute("""SELECT DISTINCT i.location,l.nlabels,l.label FROM images i
                         LEFT JOIN image_labels l ON l.image_id=i.id WHERE i.seq_id=?""",(seq,)).fetchall()
                if verdict == [(row["location"],1,species)]:
                    buckets[row["location"]].append(row)
            for members in buckets.values():
                members.sort(key=lambda r:order(r["seq_id"]))
            sites = sorted(buckets,key=lambda s:(coverage[cls,s],order(s)))
            candidates = (buckets[s][depth] for depth in range(max(map(len,buckets.values()),default=0))
                          for s in sites if depth<len(buckets[s]))
            from itertools import islice
            selected.extend(islice(candidates,CAP))
    if len({r["seq_id"] for r in selected}) != len(selected):
        raise ValueError("Duplicate support sequence")
    return selected


def prepare():
    for n in ("frames","crops","context"):
        (DATA/n).mkdir(parents=True,exist_ok=True)
    chosen = pick()
    manifest = DATA/"sources.json"
    if manifest.is_file() and read(manifest)!=chosen:
        raise ValueError("Existing source selection differs")
    atomic_json(manifest,chosen)
    print("Source sequences",dict(Counter(r["label"] for r in chosen)),flush=True)
    refs = [signature(r) for r in records(ORIGINAL/"features.jsonl")]
    crop_refs = [signature(r) for r in records(ROOT/"reports/colab/C04S_20261119/crop_quality_features.jsonl")]
    for directory in (ROOT/"outputs/c15/data",ROOT/"outputs/c16/extension"):
        refs.extend(signature(r) for r in read(directory/"screen.json") if "phash64" in r)
        crop_refs.extend(signature(hash_record(directory/r["path"])) for r in read(directory/"candidates.json"))
    crops, log = [], []
    def cached_frame(r):
        file = DATA/"frame_audit"/(r["image_id"]+".json")
        path = DATA/"frames"/(r["image_id"]+".jpg")
        if file.exists() and path.exists():
            saved = read(file)
            if saved["sha256"]==sha256(path):
                return saved
        rec = get_frame(r,DATA)
        if "error" not in rec:
            atomic_json(file,rec)
        return rec
    with ThreadPoolExecutor(max_workers=10) as pool:
        for row, quality in zip(chosen,pool.map(cached_frame,chosen),strict=True):
            ident=row["image_id"]
            record=dict(image_id=ident)
            log.append(record)
            if "error" in quality:
                record.update(status="download_error",error=quality["error"])
                continue
            if duplicate(quality,refs):
                record["status"]="duplicate_frame"
                continue
            box=row["boxes"][0]
            x,y,w,h=box["bbox_xywh"]
            bounds=(round(x),round(y),round(x+w),round(y+h))
            path=Path("crops")/(ident+".png")
            ctx=Path("context")/(ident+".png")
            with Image.open(DATA/"frames"/(ident+".jpg")) as img:
                rgb=img.convert("RGB")
                rgb.crop(bounds).save(DATA/path,compress_level=1)
                view(rgb,bounds).save(DATA/ctx,compress_level=1)
            sig=hash_record(DATA/path)
            if duplicate(sig,crop_refs):
                record["status"]="duplicate_crop"
                continue
            refs.append(signature(quality))
            crop_refs.append(signature(sig))
            record["status"]="retained"
            crops.append(dict(image_id=ident,crop_id=ident+"_"+box["annotation_id"],seq_id=row["seq_id"],
                location=row["location"],class_id=row["class_id"],sample_weight=1.,split="train",
                path=path.as_posix(),context=ctx.as_posix(),sha256=sha256(DATA/path),context_sha256=sha256(DATA/ctx),
                source_sha256=quality["sha256"],bbox_xyxy=list(bounds)))
            if len(crops)%50==0:
                print("Usable sequences",len(crops),flush=True)
    atomic_json(DATA/"audit.json",log)
    atomic_json(DATA/"rows.json",crops)
    print("Outcome",dict(Counter(r["status"] for r in log)),dict(Counter(r["class_id"] for r in crops)),flush=True)


if __name__=="__main__":
    prepare()
