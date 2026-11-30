"""Select previously unused SWG sequences at train cameras and screen detector-proposed crops."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from PIL import Image
from c15_data import ROOT,records,get_frame,perceptual_hashes,view,save_sheets,atomic_json,sha256
from download_subset import BASE
sys.path.insert(0,str(ROOT))
from src.demo import detector

OUT=ROOT/"outputs/c16/extension"
SPECIES=("large_antlered_muntjac","sambar","masked_palm_civet","common_palm_civet")


def select():
    manifest=records(ROOT/"data/processed/v1/manifest_v1.jsonl")
    used_seqs={r["seq_id"] for r in manifest}
    train_sites={r["location"] for r in manifest if r["split"]=="train"}
    if train_sites & {r["location"] for r in manifest if r["split"]!="train"}: raise ValueError("Mixed camera assignments")
    cmap=json.loads((ROOT/"data/processed/v1/class_map.json").read_bytes())
    meta=json.loads((ROOT/"outputs/c15/pack/rows.json").read_bytes())
    parents={r["image_id"]:r for s in ("train","extra") for r in meta[s]}
    counts=Counter((cmap[str(r["class_id"])],r["location"]) for r in parents.values())
    picked=[]
    with sqlite3.connect("file:"+str(ROOT/"data/interim/swg.sqlite")+"?mode=ro",uri=True) as db:
        for label in SPECIES:
            by_sequence=defaultdict(list)
            query="""SELECT i.id,i.seq_id,i.location,i.file_name,i.width,i.height
                FROM categories c JOIN annotations a ON a.category_id=c.id JOIN images i ON i.id=a.image_id
                JOIN image_labels l ON l.image_id=i.id
                WHERE c.name=? AND l.label=? AND l.nlabels=1 AND i.is_public=1 AND i.corrupt=0
                AND NOT EXISTS (SELECT 1 FROM boxes b WHERE b.image_id=i.id)"""
            for image,seq,site,path,w,h in db.execute(query,(label,label)):
                if site in train_sites and seq and seq not in used_seqs and path.startswith("public/") and w and h:
                    by_sequence[seq].append((path,image,site,w,h))
            chosen_sites=set()
            ordered=sorted(by_sequence,key=lambda seq:(counts[label,by_sequence[seq][0][2]],hashlib.sha256(("C16:"+seq).encode()).digest()))
            for seq in ordered:
                group=sorted(set(by_sequence[seq]))
                path,image,site,w,h=group[len(group)//2]
                if site in chosen_sites: continue
                verdict=list(db.execute("""SELECT DISTINCT i.location,l.nlabels,l.label FROM images i
                         LEFT JOIN image_labels l ON l.image_id=i.id WHERE i.seq_id=?""",(seq,)))
                if verdict!=[(site,1,label)]: continue
                picked.append(dict(image_id=image,seq_id=seq,location=site,file_name=path,url=BASE+path,width=w,height=h,
                                   label=label,class_id=next(int(k) for k,n in cmap.items() if n==label),boxes=[],split="train"))
                used_seqs.add(seq); chosen_sites.add(site)
                if len(chosen_sites)==56: break
    atomic_json(OUT/"sources.json",picked)
    return picked


def hash_record(path):
    with Image.open(path) as im:
        rgb=im.convert("RGB")
        pix=hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode()+rgb.tobytes()).hexdigest()
        return dict(pixel_sha256=pix,**perceptual_hashes(rgb))


def signature(r):
    return r["pixel_sha256"],int(r["phash64"],16),int(r["dhash128"],16)


def duplicate(q,ref):
    pix,ph,dh=signature(q)
    return any(pix==p or ((ph^h).bit_count()<=4 and (dh^v).bit_count()<=8) for p,h,v in ref)


def main():
    for k in ("frames","crops","context","detections"): (OUT/k).mkdir(parents=True,exist_ok=True)
    src=select()
    print("Selected",len(src),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool: info=list(pool.map(lambda r:get_frame(r,OUT),src))
    frames=records(ROOT/"data/processed/train_expansion_w6_v1/features.jsonl")
    frames+= [r for r in json.loads((ROOT/"outputs/c15/data/screen.json").read_bytes()) if "phash64" in r]
    ref=[signature(r) for r in frames]
    crop_ref=[signature(r) for r in records(ROOT/"reports/colab/C04S_20261119/crop_quality_features.jsonl")]
    crop_ref.extend(signature(hash_record(ROOT/"outputs/c15/data"/r["path"])) for r in json.loads((ROOT/"outputs/c15/data/candidates.json").read_bytes()))
    if detector.digest(detector.MODEL_PATH,"md5")!=detector.MODEL_MD5: raise ValueError("Wrong detector")
    import torch
    from megadetector.detection.run_detector import load_detector
    torch.set_num_threads(4)
    md=load_detector(str(detector.MODEL_PATH),force_cpu=not torch.cuda.is_available())
    crops,log=[],[]
    for r,q in zip(src,info,strict=True):
        image=r["image_id"]
        rec=dict(image_id=image,**q)
        log.append(rec)
        if "error" in q: rec["status"]="decode_error"; continue
        if duplicate(q,ref): rec["status"]="frame_duplicate"; continue
        ref.append(signature(q))
        cached=OUT/"detections"/(image+".json")
        with Image.open(OUT/"frames"/(image+".jpg")) as im:
            if cached.exists():
                det=json.loads(cached.read_bytes())
                if det["source"]!=q["sha256"]: raise ValueError("Changed source frame")
            else:
                raw=md.generate_detections_one_image(im.convert("RGB"),detection_threshold=.20,image_size=832,augment=False)
                boxes,others=detector.adapt_detections(raw,im.width,im.height,.20)
                det=dict(source=q["sha256"],boxes=boxes,others=others)
                atomic_json(cached,det)
            if det["others"] or len(det["boxes"])!=1 or det["boxes"][0]["score"]<.55:
                rec["status"]="detector_filter"; continue
            b=det["boxes"][0]
            x,y,w,h=b["bbox_xywh"]
            xy=[round(x),round(y),round(x+w),round(y+h)]
            if min(xy[2]-xy[0],xy[3]-xy[1])<48: rec["status"]="small_crop"; continue
            path=Path("crops")/(image+".png")
            ctx=Path("context")/(image+".png")
            im.crop(tuple(xy)).convert("RGB").save(OUT/path,compress_level=1)
            cq=hash_record(OUT/path)
            if duplicate(cq,crop_ref): rec["status"]="crop_duplicate"; continue
            crop_ref.append(signature(cq))
            view(im,xy).save(OUT/ctx,compress_level=1)
        rec["status"]="visual_review"
        crops.append(dict(image_id=image,seq_id=r["seq_id"],location=r["location"],class_id=r["class_id"],label=r["label"],
                          crop_id=image+"_MDv5a",path=path.as_posix(),context=ctx.as_posix(),sha256=sha256(OUT/path),
                          context_sha256=sha256(OUT/ctx),source_sha256=q["sha256"],source_pixel_sha256=q["pixel_sha256"],
                          bbox_xyxy=xy,detector_score=b["score"],split="train",sample_weight=1.,review_id=len(crops)+1))
        if len(crops)%25==0: print("Crops",len(crops),flush=True)
    atomic_json(OUT/"screen.json",log); atomic_json(OUT/"candidates.json",crops)
    save_sheets(crops,OUT)
    print("Review",len(crops),Counter(r["status"] for r in log))


if __name__=="__main__": main()
