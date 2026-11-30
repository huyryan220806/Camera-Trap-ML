"""Prepare a separate SWG train supplement, audit duplicates and export crops for review."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageOps

from download_subset import ROOT, atomic_json, inspect_image, sha256
from prepare_tv1_w6 import perceptual_hashes
from c12_context import view


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def get_frame(row, out):
    path = out/"frames"/(row["image_id"]+".jpg")
    tmp = path.with_suffix(".part")
    for attempt in range(3):
        try:
            if not path.exists():
                with urlopen(row["url"],timeout=35) as source, tmp.open("wb") as dest:
                    shutil.copyfileobj(source,dest)
                tmp.replace(path)
            quality=inspect_image(path,row)
            with Image.open(path) as im:
                return {**quality, **perceptual_hashes(im)}
        except (OSError,ValueError,RuntimeError) as e:
            if attempt==2:
                return {"error":str(e)}
            # Redownload only our own invalid cached candidate.
            path.unlink(missing_ok=True)


def save_sheets(samples, out):
    for start in range(0,len(samples),20):
        tiles=samples[start:start+20]
        page=Image.new("RGB",(1000,((len(tiles)+4)//5)*172),"white")
        draw=ImageDraw.Draw(page)
        for i,r in enumerate(tiles):
            x,y=i%5*200,i//5*172
            with Image.open(out/r["path"]) as im:
                thumb=ImageOps.contain(im,(195,143))
                page.paste(thumb,(x+(195-thumb.width)//2,y))
            draw.text((x+4,y+145),f"{r['review_id']}  {r['label']}",fill="black")
        page.save(out/f"review_{start//20+1:02}.jpg",quality=86)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    out=a.out
    for name in ("frames","crops","context"):
        (out/name).mkdir(parents=True,exist_ok=True)
    reserve=records(ROOT/"reports/colab/C14_20261122/ung_vien_chuoi_train_moi.jsonl")
    manifest=records(ROOT/"data/processed/v1/manifest_v1.jsonl")
    indexed={r["image_id"]:r for r in manifest}
    locked=ROOT/"data/processed/train_expansion_w6_v1"
    existing=records(locked/"features.jsonl")
    known_hashes={r[k] for r in existing for k in ("sha256","pixel_sha256")}
    reference=[(int(r["phash64"],16),int(r["dhash128"],16),r["image_id"]) for r in existing]
    protected_sites={r["location"] for r in manifest if r["split"]!="train"}
    protected_seqs={r["seq_id"] for r in manifest if r["split"]!="train"}
    used_seq={r["seq_id"] for r in records(locked/"b2/train.jsonl")}
    used_ids={r["image_id"] for r in existing}
    sources=[]
    for r in reserve:
        src=indexed[r["image_id"]]
        if (src["split"]!="train" or r["source_split"]!="train" or src["label"]!=r["species"]
                or src["boxes"]!=r["boxes"] or src["location"]!=r["location"] or src["seq_id"]!=r["sequence"]
                or src["location"] in protected_sites or src["seq_id"] in (protected_seqs|used_seq)
                or src["image_id"] in used_ids or src["url"]!=r["url"]):
            raise ValueError("Unexpected reserve identity or split")
        sources.append(src)
        used_seq.add(src["seq_id"])
    labels=json.loads((ROOT/"data/processed/v1/class_map.json").read_bytes())
    result,log=[],[]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for row, info in zip(sources,workers.map(lambda r:get_frame(r,out),sources),strict=True):
            image=row["image_id"]
            entry={"image_id":image,"seq_id":row["seq_id"],"location":row["location"],"label":row["label"],**info}
            log.append(entry)
            if "error" in info:
                entry["status"]="download_error"
                continue
            ph,dh=int(info["phash64"],16),int(info["dhash128"],16)
            match=next((i for p,h,i in reference if (p^ph).bit_count()<=4 and (h^dh).bit_count()<=8),None)
            if info["sha256"] in known_hashes or info["pixel_sha256"] in known_hashes or match:
                entry.update(status="quarantined_duplicate",matching_image=match)
                continue
            boxes=[]
            for b in row["boxes"]:
                x,y,w,h=b["bbox_xywh"]
                xy=[max(0,round(x)),max(0,round(y)),min(row["width"],round(x+w)),min(row["height"],round(y+h))]
                if b["label"]!=row["label"] or min(xy[2]-xy[0],xy[3]-xy[1])<8:
                    boxes=[]
                    break
                boxes.append((b["annotation_id"],xy))
            if not boxes:
                entry["status"]="invalid_box"
                continue
            if labels[str(row["class_id"])]!=row["label"]:
                raise ValueError("Invalid class map")
            known_hashes.update((info["sha256"],info["pixel_sha256"]))
            reference.append((ph,dh,image))
            with Image.open(out/"frames"/(image+".jpg")) as im:
                for annotation,xy in boxes:
                    cid=image+"_"+annotation
                    path=Path("crops")/(cid+".png")
                    ctx=Path("context")/(cid+".png")
                    im.crop(tuple(xy)).convert("RGB").save(out/path,compress_level=1)
                    view(im,xy).save(out/ctx,compress_level=1)
                    result.append(dict(image_id=image,crop_id=cid,path=path.as_posix(),context=ctx.as_posix(),
                                       sha256=sha256(out/path),context_sha256=sha256(out/ctx),bbox_xyxy=xy,
                                       seq_id=row["seq_id"],location=row["location"],class_id=row["class_id"],
                                       label=row["label"],source_sha256=info["sha256"],source_pixel_sha256=info["pixel_sha256"],
                                       split="train",sample_weight=1/len(boxes),review_id=len(result)+1))
            entry["status"]="pending_visual_review"
    atomic_json(out/"screen.json",log)
    atomic_json(out/"candidates.json",result)
    save_sheets(result,out)
    print(len(log),"source images;",len(result),"candidate boxes in",out)


if __name__=="__main__":
    main()
