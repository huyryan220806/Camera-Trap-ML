"""Prepare reproducible wide SWG crops and extract target-region DINOv3 patch features."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import c12_species as c12
from c08_views import d, SHARD
from c08_gap import probe


SIZE=448
GRID=SIZE//16


def wide_view(im,box):
    x1,y1,x2,y2=box
    if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):
        raise ValueError("Box is outside the camera frame")
    dx,dy=round(.5*(x2-x1)),round(.5*(y2-y1))
    left,top=max(0,x1-dx),max(0,y1-dy)
    right,bottom=min(im.width,x2+dx),min(im.height,y2+dy)
    w,h=right-left,bottom-top
    scale=SIZE/max(w,h)
    rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
    ox,oy=(SIZE-rw)//2,(SIZE-rh)//2
    square=Image.new("RGB",(SIZE,SIZE),(124,116,104))
    square.paste(im.crop((left,top,right,bottom)).convert("RGB").resize((rw,rh),Image.Resampling.BILINEAR),(ox,oy))
    roi=[ox+(x1-left)*rw/w,oy+(y1-top)*rh/h,ox+(x2-left)*rw/w,oy+(y2-top)*rh/h]
    return square,roi


def roi_weights(box):
    x1,y1,x2,y2=box
    start=np.arange(GRID)*16
    wx=np.maximum(0,np.minimum(start+16,x2)-np.maximum(start,x1))
    wy=np.maximum(0,np.minimum(start+16,y2)-np.maximum(start,y1))
    area=np.outer(wy,wx)
    if area.sum()<=0:
        raise ValueError("Empty projected box")
    return torch.from_numpy((area/area.sum()).astype("float32"))


def pixels(a):
    import json
    rows,_,_=d.load_data(a.kit)
    root=Path(__file__).resolve().parents[1]
    for split,source in (("train","train_expansion_w6_v1"),("val","comparison_v1")):
        folder=a.out/split
        folder.mkdir(parents=True,exist_ok=True)
        manifest=root/"data/processed"/source/"b2"/(split+".jsonl")
        originals={r["crop_id"]:r for r in (json.loads(l) for l in manifest.read_bytes().splitlines())}
        def export(row):
            r=originals[row["crop_id"]]
            path=root/r["quality"]["local_path"]
            if (row["bbox_xyxy"]!=r["bbox_xyxy"] or row["source_sha256"]!=r["quality"]["sha256"]
                    or d.sha(path)!=row["source_sha256"]):
                raise ValueError("Source frame or target changed")
            filename=hashlib.sha256(row["crop_id"].encode()).hexdigest()+".png"
            dest=folder/filename
            with Image.open(path) as im:
                square,roi=wide_view(im,row["bbox_xyxy"])
            if not dest.exists():
                tmp=dest.with_suffix(".tmp")
                square.save(tmp,format="PNG",compress_level=1)
                tmp.replace(dest)
            else:
                with Image.open(dest) as stored:
                    if stored.mode!="RGB" or not np.array_equal(np.asarray(square),np.asarray(stored)):
                        raise ValueError("Existing context pixels changed")
            return dict(crop_id=row["crop_id"],file=filename,roi=roi,sha256=d.sha(dest))
        with ThreadPoolExecutor(max_workers=6) as pool:
            result=list(pool.map(export,rows[split]))
        d.write_json(folder/"manifest.json",dict(rows=result,source=d.sha(manifest),kit=d.sha(a.kit/"data"/(split+".jsonl"))))
        print(split,len(result),flush=True)


class WideCrops(Dataset):
    def __init__(self,folder,rows):
        self.folder=folder
        self.rows=d.read_json(folder/"manifest.json")["rows"]
        if [r["crop_id"] for r in self.rows]!=[r["crop_id"] for r in rows]:
            raise ValueError("Wide pixel order does not match SWG")
        self.tf=c12.pad.PaddedCrops(folder,[]).tensor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row=self.rows[i]
        p=self.folder/row["file"]
        if d.sha(p)!=row["sha256"]:
            raise ValueError("Wide view changed")
        with Image.open(p) as im:
            if im.mode!="RGB" or im.size!=(SIZE,SIZE):
                raise ValueError("Wide view has wrong size")
            return self.tf(im),roi_weights(row["roi"])


@torch.inference_mode()
def encode(model,images,weights,device):
    images,weights=images.to(device),weights.to(device)
    features,native=[],[]
    for batch,mask in ((images,weights),(images.flip((-1,)),weights.flip((-1,)))):
        f=model.backbone.forward_features(batch)
        patch=f["x_norm_patchtokens"]
        if patch.shape[1]!=GRID*GRID:
            raise ValueError("Unexpected DINOv3 patch geometry")
        cls=f["x_norm_clstoken"]
        target=(patch*mask.flatten(1)[:,:,None]).sum(1)
        features.append(torch.cat((cls,target),dim=1).cpu().numpy())
        native.append(model.head(cls).cpu().numpy())
    return np.stack(features,axis=1),np.stack(native,axis=1)


def cache(a):
    rows,cmap,_=d.load_data(a.kit)
    model,rt=c12.pad.load_backbone(a.kit,a.c05,a.device)
    bind=dict(dataset=d.sha(a.kit/"data/dataset.json"),class_map=cmap,weights=d.sha(a.c05),
              source=d.sha(__file__),pixels={s:d.sha(a.pixels/s/"manifest.json") for s in rows},runtime=rt)
    receipt=a.out/"binding.json"
    if receipt.is_file() and d.read_json(receipt)!=bind:
        raise ValueError("Use a new cache for a changed extraction")
    d.write_json(receipt,bind)
    for s,rs in rows.items():
        ds=WideCrops(a.pixels/s,rs)
        for start in range(0,len(rs),SHARD):
            ids=[r["crop_id"] for r in rs[start:start+SHARD]]
            path=a.out/s/f"{start:06d}.npz"
            rec=path.with_suffix(".json")
            if rec.is_file():
                old=d.read_json(rec)
                if old["crop_ids"]!=ids or old["sha256"]!=d.sha(path):
                    raise ValueError("Altered shard")
                continue
            features,raw=[],[]
            for images,mask in DataLoader(torch.utils.data.Subset(ds,range(start,start+len(ids))),batch_size=12):
                v,z=encode(model,images,mask,a.device)
                features.append(v)
                raw.append(z)
            probe.atomic_npz(path,cls=np.concatenate(features),logits=np.concatenate(raw))
            d.write_json(rec,dict(crop_ids=ids,sha256=d.sha(path)))
            print(s,start+len(ids),len(ds),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for op,fields in (("pixels",("kit","out")),("cache",("kit","c05","pixels","out"))):
        sp=sub.add_parser(op)
        for k in fields:
            sp.add_argument("--"+k,type=Path,required=True)
        if op=="cache":
            sp.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    args=parser.parse_args()
    {"pixels":pixels,"cache":cache}[args.action](args)
