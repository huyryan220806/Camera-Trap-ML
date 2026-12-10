"""Add screened train sequences to C16 and refit the already selected architecture."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from threadpoolctl import threadpool_limits

from c15_features import inputs,encode_pixels
from c16_views import MODEL,WEIGHT_SHA,Crops,extract,save
from c16_train import d,probe,load_split,train_one


def link(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if d.sha(src)!=d.sha(dest): raise ValueError("Conflicting cached input")
        return
    try: os.link(src,dest)
    except OSError: shutil.copyfile(src,dest)


def build(a):
    candidates=d.read_json(a.new/"candidates.json")
    review=d.read_json(a.review)
    if d.sha(a.new/"candidates.json")!=review["candidates_sha256"]: raise ValueError("Visual review mismatch")
    ids={r["image_id"] for r in candidates}
    if (len(candidates)!=len(ids) or review["reviewed_boxes"]!=len(candidates) or
            not set(review["excluded_images"]).issubset(ids)): raise ValueError("Incomplete crop review")
    new=[r for r in candidates if r["image_id"] not in review["excluded_images"]]
    if not new: raise ValueError("Empty extension")
    rows=d.read_json(a.pack/"rows.json")
    known=rows["train"]+rows["extra"]+rows["val"]
    train_sites={r["location"] for r in rows["train"]+rows["extra"]}
    # Some sites fixed to train in manifest v1 have no images in the smaller pilot.
    if not all(r["split"]=="train" for r in new): raise ValueError("Unexpected candidate split")
    if ({r["location"] for r in new}&{r["location"] for r in rows["val"]} or
        any({r[k] for r in new}&{r[k] for r in known} for k in ("seq_id","image_id","crop_id")) or
        len({r["seq_id"] for r in new})!=len(new)): raise ValueError("Unsafe train extension")
    contract=d.read_json(a.pack/"pack.json")
    if any(d.sha(a.pack/n)!=v for n,v in contract["files"].items()): raise ValueError("C15 inputs changed")
    bn=d.read_json(a.features/"binding.json")
    if bn["pack"]!=d.sha(a.pack/"pack.json") or bn["weights"]!=WEIGHT_SHA: raise ValueError("C16 feature binding mismatch")
    out_pack=a.out/"pack"; out_features=a.out/"features"
    for n in ("train.npz","val.npz","text.npz"): link(a.pack/n,out_pack/n)
    for s in ("train","val"):
        for ext in (".npz",".sha256"): link(a.features/(s+ext),out_features/(s+ext))
    _,_,anchor,head=inputs(a)
    if anchor["files"]["head.npz"]!=contract["anchor"] or d.sha(a.large_weights)!=WEIGHT_SHA: raise ValueError("Wrong encoder")
    with np.load(a.pack/"text.npz") as txt: old_sources=encode_pixels(a,a.new,new,txt["text"],head)
    with np.load(a.pack/"extra.npz") as base:
        probe.atomic_npz(out_pack/"extra.npz",**{k:np.concatenate((base[k],old_sources[k])) for k in base.files})
    rows["extra"]+= [{k:r[k] for k in rows["extra"][0]} for r in new]
    d.write_json(out_pack/"rows.json",rows)
    contract.update(files={k:d.sha(out_pack/k) for k in contract["files"]},parent_pack=d.sha(a.pack/"pack.json"),
                    extra_review=d.sha(a.review),extension_source=d.sha(a.new/"sources.json"),extension_code=d.sha(__file__))
    d.write_json(out_pack/"pack.json",contract)
    net=timm.create_model(MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    net.load_state_dict(load_file(str(a.large_weights)),strict=True)
    net=net.eval().requires_grad_(False).to(a.device)
    if a.device=="cuda": net.half()
    enc=extract(net,DataLoader(Crops(a.new,new),batch_size=12),a.device)
    ext=out_features/"extra.npz"
    with np.load(a.features/"extra.npz") as b:
        save(ext,crop_ids=np.array([r["crop_id"] for r in rows["extra"]]),
             **{k:np.concatenate((b[k],v)) for k,v in enc.items()})
    ext.with_suffix(".sha256").write_text(d.sha(ext),encoding="ascii")
    d.write_json(out_features/"binding.json",{**bn,"pack":d.sha(out_pack/"pack.json"),"supplement":d.sha(a.review)})
    d.write_json(a.out/"supplement.json",dict(added=len(new),sites=len({r["location"] for r in new}),
                  by_species=dict(Counter(r["label"] for r in new)),selected_sources=len(d.read_json(a.new/"sources.json")),
                  screen=dict(Counter(r["status"] for r in d.read_json(a.new/"screen.json"))),
                  visually_excluded=len(review["excluded_images"]),
                  additional_sites=len({r["location"] for r in new}-train_sites),
                  weak_labels="single-species SWG sequence; MDv5a.0.1 animal box"))


def fit(a):
    meta=d.read_json(a.pack/"rows.json")
    receipt=d.read_json(a.pack/"pack.json")
    extract_meta=d.read_json(a.features/"binding.json")
    select=d.read_json(a.selection)
    if (extract_meta["weights"]!=WEIGHT_SHA or extract_meta["pack"]!=d.sha(a.pack/"pack.json") or
        select["binding"]["pack"]!=receipt["parent_pack"] or any(d.sha(a.pack/k)!=v for k,v in receipt["files"].items())):
        raise ValueError("Wrong extended pack or parent selection")
    tr,ext,val=[load_split(a.pack,a.features,meta[s],s) for s in ("train","extra","val")]
    x={k:np.concatenate((tr[k],ext[k])) for k in tr}
    rs=meta["train"]+meta["extra"]
    for k in ("seq_id","location","image_id","crop_id"):
        if {r[k] for r in rs}&{r[k] for r in meta["val"]}: raise ValueError("Cross-split overlap")
    binding=dict(pack=extract_meta["pack"],code=select["binding"]["code"],supplement_code=d.sha(__file__),
                 features={s:d.sha(a.features/(s+".npz")) for s in meta},parent_selection=d.sha(a.selection))
    if binding["code"]!=d.sha(Path(__file__).with_name("c16_train.py")): raise ValueError("C16 algorithm changed")
    for seed in (43,44,45):
        train_one(a.out/f"C16plus_{seed}",x,val,rs,meta["val"],len(tr["prior"]),tuple(select["full"]["names"]),
                  select["full"]["width"],seed,binding)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("build","fit"):
        p=sub.add_parser(action)
        for k in ("pack","features","out",*(("kit","new","review","anchor","weights","c05","large-weights") if action=="build" else ("selection",))):
            p.add_argument("--"+k,type=Path,required=True)
        if action=="build": p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        (build if args.action=="build" else fit)(args)
