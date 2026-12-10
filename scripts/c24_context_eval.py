"""Use one preregistered temporal view per crop and validate the fixed fusion against its controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import timm
import torch
from torch.utils.data import DataLoader

import c16_views as vision
import c23_deer_group as c23
from c19_balanced import SequenceGroups
from report_c15 import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/c24/context"
REPORT = ROOT/"reports/colab/C24"
FRACTION = .25


def digest(path):
    return vision.sha(path)


def encode(rows,split,batch):
    weights = ROOT/"outputs/c16/weights/model.safetensors"
    if digest(weights) != vision.WEIGHT_SHA:
        raise ValueError("Unexpected DINOv2 weights")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(vision.MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    model.load_state_dict(load_file(str(weights)))
    model.eval().requires_grad_(False)
    if device=="cuda":
        model.half()
    model.to(device)
    blocks=[]
    unit=c23.deer.c16_train.unit
    rows_hash=digest(OUT/(split+"_crops.json"))
    for start in range(0,len(rows),80):
        group=rows[start:start+80]
        block=OUT/"features"/split/f"{start:05}.npz"
        receipt=block.with_suffix(".json")
        binding=dict(rows_sha=rows_hash,ids=[r["crop_id"] for r in group],encoder=digest(vision.__file__),
                     weights=vision.WEIGHT_SHA,device=device,code=digest(__file__))
        if not receipt.is_file():
            x=vision.extract(model,DataLoader(vision.Crops(OUT,group),batch_size=batch),device)
            feat=unit(np.column_stack((unit(x["cls"].astype(float)),unit(x["patch"].astype(float)))))
            vision.save(block,x=feat.astype(np.float32),ids=binding["ids"])
            c23.deer.d.write_json(receipt,dict(binding=binding,sha=digest(block)))
        saved=vision.read(receipt)
        if saved["binding"]!=binding or saved["sha"]!=digest(block):
            raise ValueError(f"Stale peer features: {block}")
        with np.load(block) as a:
            np.testing.assert_array_equal(a["ids"],binding["ids"])
            blocks.append(a["x"])
        print(split,start+len(group),"/",len(rows),flush=True)
    return np.vstack(blocks)


def parents():
    meta=vision.read(c23.deer.PACK/"rows.json")
    return dict(train=meta["train"]+meta["extra"]+vision.read(c23.deer.DATA/"rows.json"),val=meta["val"])


def score_peers(rows,subset,x,split):
    path=c23.OUT/"benchmark/probe_0.npz"
    with np.load(path) as ck:
        scores=softmax(x @ ck["coef"].T+ck["intercept"],axis=1)
    idx={r["crop_id"]:i for i,r in enumerate(rows)}
    available=np.zeros(len(rows),dtype=bool)
    peer=np.zeros((len(rows),8))
    pos=np.array([idx[r["crop_id"]] for r in subset])
    if len(np.unique(pos)) != len(pos):
        raise ValueError("Repeated focal crop")
    available[pos]=True
    peer[pos]=scores
    path_out=OUT/(split+"_evidence.npz")
    vision.save(path_out,ids=[r["crop_id"] for r in rows],available=available,peer=peer)
    c23.deer.d.write_json(path_out.with_suffix(".json"),dict(probe=digest(path),rows=digest(OUT/(split+"_crops.json")),
                              sha256=digest(path_out), fraction=FRACTION))
    return available,peer


def evaluate(rows):
    info=vision.read(OUT/"val_evidence.json")
    peer_path=OUT/"val_evidence.npz"
    if info["sha256"]!=digest(peer_path):
        raise ValueError("Peer probabilities changed")
    with np.load(peer_path) as saved:
        np.testing.assert_array_equal(saved["ids"],[r["crop_id"] for r in rows])
        avail,peer=saved["available"],saved["peer"]
    metric=c23.deer.gap.ParentMetrics(rows)
    groups=SequenceGroups(rows)
    ncam=len({r["location"] for r in rows})
    draws=np.random.default_rng(43).multinomial(ncam,np.full(ncam,1/ncam),size=4000)
    baseline=c23.deer.d.read_json(c23.REPORT/"benchmark_verified.json")
    scores, with_context = {}, {}
    for key,file,field,rec in (
            ("C23",c23.OUT/"single_validation.npz","crop_scores",baseline["c23"]),
            ("DINOv2-L/14",c23.OUT/"benchmark/probe_0.npz","single_crop_scores",baseline["models"]["DINOv2-L/14"])):
        with np.load(file) as ck:
            np.testing.assert_array_equal(ck["image_ids"],metric.ids)
            np.testing.assert_array_equal(ck["labels"],metric.truth)
            anchor=ck[field]
        single=np.where(avail[:,None],(1-FRACTION)*anchor+FRACTION*peer,anchor)
        scores[key]={}
        for mode, apply in (("single",lambda p:p),("sequence",groups.pool)):
            ref=apply(anchor)
            p=apply(single)
            ref_m,_=metric.get(ref)
            for k in ref_m:
                np.testing.assert_allclose(ref_m[k],rec[mode][k],atol=1e-8,rtol=0)
            m,pred=metric.get(p)
            np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-8)
            assert p.min()>=0 and np.isfinite(p).all()
            counts=np.bincount(metric.truth[pred==metric.truth],minlength=8)
            scores[key][mode]=dict(**m,paired_own=paired(p,rows,ref,draws),correct_per_class=counts.tolist())
            with_context[key,mode]=p
            print(key,mode,m,flush=True)
    matched={m:paired(with_context["C23",m],rows,with_context["DINOv2-L/14",m],draws)
             for m in ("single","sequence")}
    pred_path=OUT/"val_predictions.npz"
    vision.save(pred_path,ids=[r["crop_id"] for r in rows],
                c23_single=with_context["C23","single"],c23_sequence=with_context["C23","sequence"],
                dino_single=with_context["DINOv2-L/14","single"],dino_sequence=with_context["DINOv2-L/14","sequence"])
    report=dict(protocol="Frozen DINOv2 peer probe, 0.75 anchor + 0.25 peer, then original within-burst pool",
                images=len(metric.ids),locations=ncam,available_images=len({r["image_id"] for r,b in zip(rows,avail) if b}),
                crops=len(rows),available_crops=int(avail.sum()),peer_fraction=FRACTION,results=scores,
                c23_minus_dino_both_with_peer=matched,inventory=digest(c23.OUT/"nearby_frame_manifest.json"),
                inputs=info,predictions=digest(pred_path),test_evaluated=False)
    REPORT.mkdir(parents=True,exist_ok=True)
    c23.deer.d.write_json(REPORT/"context_dino.json",report)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split",choices=("train","val"),default="val")
    ap.add_argument("--batch",type=int,default=3)
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    rows=parents()[args.split]
    if not args.verify:
        subset=vision.read(OUT/(args.split+"_crops.json"))
        x=encode(subset,args.split,args.batch)
        score_peers(rows,subset,x,args.split)
    if args.split=="val":
        evaluate(rows)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
