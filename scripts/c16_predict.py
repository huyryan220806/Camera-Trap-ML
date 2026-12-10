"""Replay C16 on all validation pixels or score a new camera frame and its animal boxes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import timm
import torch
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from threadpoolctl import threadpool_limits

import c15_features as prev
from c12_context import view
from c16_train import predict,unit,d,gap,CE
from c16_views import MODEL,WEIGHT_SHA,Crops,extract,sha


def score_pixels(a,root,rows,c13,text,model):
    original=prev.encode_pixels(a,root,rows,text,c13)
    if sha(a.large_weights)!=WEIGHT_SHA: raise ValueError("Unexpected DINOv2 checkpoint")
    encoder=timm.create_model(MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    encoder.load_state_dict(load_file(str(a.large_weights)),strict=True)
    encoder=encoder.eval().requires_grad_(False).to(a.device)
    if a.device=="cuda": encoder.half()
    parts=[]
    for start in range(0,len(rows),256):
        parts.append(extract(encoder,DataLoader(Crops(root,rows[start:start+256]),batch_size=12),a.device))
    x={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    for k in ("cls","patch"): x[k]=unit(x[k].astype(float))
    x.update(visual=unit(original["visual"].astype(float)),prior=original["prior"],text=original["text"],mono=x["mono"].astype(int))
    return predict(x,model)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("kit","pack","anchor","weights","c05","large-weights","model"):
        ap.add_argument("--"+name,required=True,type=Path)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replay",action="store_true")
    modes.add_argument("--image",type=Path)
    ap.add_argument("--context",type=Path)
    ap.add_argument("--box",type=int,nargs=4,action="append")
    ap.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=ap.parse_args()
    kit_rows,cmap,anchor,c13=prev.inputs(a)
    pack=d.read_json(a.pack/"pack.json")
    meta=d.read_json(a.model/"fit.json")
    if (pack["anchor"]!=anchor["files"]["head.npz"] or pack["dataset"]!=anchor["dataset"] or
        meta["binding"]["pack"]!=d.sha(a.pack/"pack.json") or d.sha(a.pack/"text.npz")!=pack["files"]["text.npz"] or
        any(d.sha(a.model/k)!=v for k,v in meta["files"].items())): raise ValueError("Inputs differ from trained checkpoint")
    with np.load(a.pack/"text.npz") as f: text=f["text"]
    with np.load(a.model/"head.npz") as ck: head=dict(ck)
    if a.replay:
        if not a.context: raise ValueError("Validation replay needs the C12 context directory")
        val=kit_rows["val"]
        folder=a.context/"val"
        contexts=d.read_json(folder/"manifest.json")["rows"]
        if [r["crop_id"] for r in val]!=[r["crop_id"] for r in contexts]: raise ValueError("Validation identity mismatch")
        rows=[dict(r,context=str((folder/c["file"]).resolve()),context_sha256=c["sha256"]) for r,c in zip(val,contexts,strict=True)]
        scores=score_pixels(a,a.kit,rows,c13,text,head)
        metrics=gap.ParentMetrics(val)
        m,labels=metrics.get(scores)
        with np.load(a.model/"validation.npz") as saved:
            delta=float(abs(scores-saved["crop_scores"]).max())
            expected=metrics.get(saved["crop_scores"])[0]
            if (delta>.003 or abs(m[CE]-expected[CE])>.001 or not np.array_equal(metrics.ids,saved["image_ids"])
                    or not np.array_equal(labels,saved["predicted"])): raise ValueError("Pixel replay failed")
        receipt=dict(status="PASS",images=len(labels),crops=len(scores),max_crop_score_error=delta,metrics=m)
        d.write_json(a.model/"replay.json",receipt)
        print(receipt)
    else:
        if not a.box: raise ValueError("Supply animal box coordinates in pixels")
        with TemporaryDirectory() as tmp, Image.open(a.image) as im:
            root=Path(tmp)
            rows=[]
            for i,box in enumerate(a.box):
                tight=root/f"roi{i}.png"
                context=root/f"context{i}.png"
                view(im,box).save(context)
                im.crop(tuple(box)).convert("RGB").save(tight)
                rows.append(dict(path=tight.name,sha256=sha(tight),crop_id=str(i),context=context.name,context_sha256=sha(context)))
            scores=score_pixels(a,root,rows,c13,text,head)
        print(json.dumps([dict(box=box,top3=[(cmap[str(i)],float(p[i])) for i in np.argsort(-p)[:3]])
                          for box,p in zip(a.box,scores,strict=True)],ensure_ascii=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=4): main()
