"""Bind C15 to the frozen encoders, the exact image lists and the C13 checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from threadpoolctl import threadpool_limits

import c12_species as c12
import c14_bio_views as bio
from c09_species_heads import unit
from c12_species import c11, d, gap, probe


def combine(raw, padded, context, visual, text, head):
    x, prior, _ = c12.prepare(raw,padded,context,head)
    v=unit(visual.mean(axis=1,dtype=float))
    return dict(dino=unit(x[:,:-1]).astype("float32"), visual=v.astype("float32"),
                prior=c11.probabilities(x,prior,head), text=v@text.T)


class Context(Dataset):
    def __init__(self, root, rows, for_bio):
        self.root,self.rows,self.for_bio=root,rows,for_bio
        self.tensor=c12.pad.PaddedCrops(root,[]).tensor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r=self.rows[i]
        path=self.root/r["context"]
        if d.sha(path)!=r["context_sha256"]:
            raise ValueError("Context pixels changed")
        with Image.open(path) as im:
            if not self.for_bio:
                return self.tensor(im.convert("RGB"))
            context=bio.to_input(im)
        with Image.open(self.root/r["path"]) as im:
            return torch.stack((bio.to_input(im),context))


def encode_pixels(a, root, rows, text, head):
    net=bio.load_model(a.weights,a.device)
    ds=Context(root,rows,True)
    parts=[]
    for start in range(0,len(ds),c12.SHARD):
        shard=Subset(ds,range(start,min(start+c12.SHARD,len(ds))))
        parts.extend(bio.encode(net,p,a.device) for p in DataLoader(shard,batch_size=12))
    visual=np.concatenate(parts)
    del net
    net,_=c12.pad.load_backbone(a.kit,a.c05,a.device)
    streams=[DataLoader(ds,batch_size=c12.BATCH) for ds in
             (c12.FourViews(root,rows),c12.pad.PaddedCrops(root,rows),Context(root,rows,False))]
    chunks=[]
    offset=0
    for orig,pad,ctx in zip(*streams,strict=True):
        n=len(ctx)
        chunks.append(combine(c12.pad.encode(net,orig,a.device),
                              c12.pad.encode(net,(pad,pad.flip((-1,))),a.device),
                              c12.aux.encode(net,(ctx,ctx.flip((-1,))),a.device),
                              visual[offset:offset+n],text,head))
        offset+=n
    return {k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}


def inputs(a):
    rows,cmap,_=d.load_data(a.kit)
    anchor=d.read_json(a.anchor/"fit.json")
    if (d.sha(a.kit/"data/dataset.json")!=anchor["dataset"] or d.sha(a.anchor/"head.npz")!=anchor["files"]["head.npz"]
            or anchor["method"]!="C13_ES" or anchor["seed"]!=43 or anchor["class_map"]!=cmap):
        raise ValueError("Unexpected anchor or dataset")
    with np.load(a.anchor/"head.npz") as ck: head=dict(ck)
    return rows,cmap,anchor,head


def build(a):
    rows,cmap,anchor,head=inputs(a)
    with np.load(a.bio/"text.npz") as f: text=f["text"].astype(float)
    bindings=[d.read_json(p/"binding.json") for p in (a.original,a.padded,a.ctx,a.bio)]
    if (any(b["dataset"]!=anchor["dataset"] or b["class_map"]!=cmap for b in bindings) or
        any(b["model"]!=gap.mv.CHECKPOINT_SHA for b in bindings[:3]) or
        bindings[-1]["sha256"]!=bio.SHA or bindings[-1]["context"]!=bindings[2]["context"]):
        raise ValueError("Cached encoders or source mismatch")
    packs={}
    h=d.read_json(a.anchor/"history.json")[anchor["selected_step"]-1]
    for split,rs in rows.items():
        vis,z=gap.load_cache(a.bio,split,rs)
        if not np.allclose(vis@text.T,z,atol=1e-5):
            raise ValueError("Wrong species text vectors")
        pack=combine(*(gap.load_cache(path,split,rs) for path in (a.original,a.padded,a.ctx)),vis,text,head)
        m=gap.ParentMetrics(rs).get(pack["prior"])[0]
        if any(abs(m[k]-h[split][k])>1e-7 for k in m):
            raise ValueError("C13 baseline does not reproduce")
        packs[split]=pack
    candidates=d.read_json(a.extra/"candidates.json")
    review=d.read_json(a.review)
    if d.sha(a.extra/"candidates.json")!=review["candidates_sha256"]:
        raise ValueError("Visual review is for a different set of crops")
    skip=set(review["excluded_images"])
    new=[r for r in candidates if r["image_id"] not in skip]
    if not new or not skip.issubset({r["image_id"] for r in candidates}):
        raise ValueError("Invalid review")
    if set(r["location"] for r in new) & set(r["location"] for r in rows["val"]):
        raise ValueError("Extension contains a validation site")
    packs["extra"]=encode_pixels(a,a.extra,new,text,head)
    metadata={}
    for split,rs in {**rows,"extra":new}.items():
        metadata[split]=[{k:r[k] for k in ("image_id","crop_id","class_id","seq_id","location","sample_weight")} for r in rs]
        probe.atomic_npz(a.out/(split+".npz"),**packs[split])
    d.write_json(a.out/"rows.json",metadata)
    probe.atomic_npz(a.out/"text.npz",text=text)
    files={k:d.sha(a.out/k) for k in ("train.npz","val.npz","extra.npz","text.npz","rows.json")}
    d.write_json(a.out/"pack.json",dict(files=files,class_map=cmap,anchor=anchor["files"]["head.npz"],
                 dataset=anchor["dataset"],review=d.sha(a.review),c05=gap.mv.CHECKPOINT_SHA,bio=bio.SHA,
                 code=d.sha(__file__),test_evaluated=False))


def replay(a):
    import os
    from c15_train import predict_head
    rows,_,anchor,head=inputs(a)
    pack=d.read_json(a.pack/"pack.json")
    if pack["anchor"]!=anchor["files"]["head.npz"] or pack["dataset"]!=anchor["dataset"]:
        raise ValueError("Checkpoint/data mismatch")
    for name in ("text.npz","val.npz","rows.json"):
        if d.sha(a.pack/name)!=pack["files"][name]: raise ValueError("Changed feature pack")
    val=rows["val"]
    ctx=a.context/"val"
    pixels=d.read_json(ctx/"manifest.json")["rows"]
    if [r["crop_id"] for r in val]!=[p["crop_id"] for p in pixels]:
        raise ValueError("Mismatched validation context")
    merged=[dict(r,context=os.path.abspath(ctx/p["file"]),context_sha256=p["sha256"]) for r,p in zip(val,pixels,strict=True)]
    with np.load(a.pack/"text.npz") as f: text=f["text"]
    actual=encode_pixels(a,a.kit,merged,text,head)
    meta=d.read_json(a.model/"fit.json")
    if d.sha(a.model/"head.npz")!=meta["head_sha256"] or d.sha(a.pack/"pack.json")!=meta["pack_sha256"]:
        raise ValueError("Unexpected fitted model")
    with np.load(a.model/"head.npz") as ck, np.load(a.pack/"val.npz") as cached:
        p=predict_head(actual,ck)
        expected=predict_head(cached,ck)
    metrics,labels=gap.ParentMetrics(val).get(p)
    ref_m,reference=gap.ParentMetrics(val).get(expected)
    delta=float(abs(p-expected).max())
    if not np.array_equal(labels,reference) or delta>.003 or abs(metrics[c11.CE]-ref_m[c11.CE])>.001:
        raise ValueError(f"Raw replay mismatch: {delta}")
    d.write_json(a.model/"replay.json",dict(metrics=metrics,max_crop_score_error=delta,same_image_labels=len(labels)))
    print(metrics,delta)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action,fields in (("build",("original","padded","ctx","bio","extra","review","out")),
                          ("replay",("context","model","pack"))):
        sp=sub.add_parser(action)
        for f in ("kit","anchor","c05","weights",*fields): sp.add_argument("--"+f,type=Path,required=True)
        sp.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    a=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        (build if a.action=="build" else replay)(a)


if __name__=="__main__":
    main()
