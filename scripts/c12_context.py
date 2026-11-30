"""Prepare bound, lossless context views from only the original train and validation frames."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def view(im,box):
    x1,y1,x2,y2=box
    if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):
        raise ValueError("Invalid bounding box")
    dx,dy=round(.2*(x2-x1)),round(.2*(y2-y1))
    area=(max(0,x1-dx),max(0,y1-dy),min(im.width,x2+dx),min(im.height,y2+dy))
    return ImageOps.pad(im.crop(area).convert("RGB"),(320,320),method=Image.Resampling.BILINEAR,color=(124,116,104))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    inputs={"train":"train_expansion_w6_v1","val":"comparison_v1"}
    for split,source in inputs.items():
        locked=[json.loads(l) for l in (a.kit/"data"/f"{split}.jsonl").read_bytes().splitlines()]
        source_file=ROOT/"data/processed"/source/"b2"/f"{split}.jsonl"
        orig={r["crop_id"]:r for r in (json.loads(l) for l in source_file.read_bytes().splitlines())}
        if len(orig)!=len(locked):
            raise ValueError("Manifest length mismatch")
        out=a.out/split
        out.mkdir(parents=True,exist_ok=True)
        receipt=out/"manifest.json"
        if receipt.exists():
            meta=json.loads(receipt.read_bytes())
            if (meta["source"]!=sha(source_file) or meta["code"]!=sha(Path(__file__)) or
                    meta["locked"]!=sha(a.kit/"data"/f"{split}.jsonl") or
                    any(sha(out/r["file"])!=r["sha256"] for r in meta["rows"])):
                raise ValueError("Context export changed")
            continue
        def export(row):
            r=orig[row["crop_id"]]
            if (r["split"]!=split or r["quality"]["sha256"]!=row["source_sha256"] or
                    r["bbox_xyxy"]!=row["bbox_xyxy"] or r["image_id"]!=row["image_id"]):
                raise ValueError("Source-to-crop mismatch")
            path=ROOT/r["quality"]["local_path"]
            if sha(path)!=row["source_sha256"]:
                raise ValueError("Source pixels changed")
            name=hashlib.sha256(row["crop_id"].encode()).hexdigest()+".png"
            temp=(out/name).with_suffix(".tmp")
            with Image.open(path) as im:
                view(im,row["bbox_xyxy"]).save(temp,format="PNG",compress_level=1)
            temp.replace(out/name)
            return dict(crop_id=row["crop_id"],file=name,sha256=sha(out/name))
        with ThreadPoolExecutor(max_workers=6) as pool:
            exports=list(pool.map(export,locked))
        tmp=receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(source=sha(source_file),code=sha(Path(__file__)),
                            locked=sha(a.kit/"data"/f"{split}.jsonl"),rows=exports)),encoding="utf8")
        tmp.replace(receipt)
        print(split,len(exports),flush=True)


if __name__=="__main__":
    main()
