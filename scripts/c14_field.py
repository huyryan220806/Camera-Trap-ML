"""Fit C14's wide-field DINOv3 classifiers and replay from complete camera frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c14_wide_views as wide
import c14_hierarchy as hierarchy
from c14_species import (learn, predict, inner_folds, temperature, verify_pixel_scores, c12, c11,
                         d, gap, probe, unit, lda, PATIENCE)


def wide_signals(feat,native,anchor):
    cls,target=np.split(feat.astype(float),2,axis=-1)
    linear=c12.probs(cls,anchor,anchor["six_view_theta"])
    direct=.5*linear+.5*softmax(native.astype(float),axis=-1).mean(1)
    representation=unit(np.concatenate([unit(cls.mean(1)),unit(target.mean(1))],axis=1))
    return np.log(np.clip(direct,1e-20,1)),representation


def design(data,m,b):
    old,direct,x=data
    return np.stack([old,direct,x@m+b],axis=1)


def ensemble_design(data,head):
    return np.stack([design(data,m,b)/t[None,:,None] for m,b,t in zip(head["lda"],head["bias"],head["temp"],strict=True)])


def folds_for(data,rs,seed):
    old,direct,x=data
    y=np.array([r["class_id"] for r in rs])
    sites=np.array([r["location"] for r in rs])
    w=np.array([r["sample_weight"] for r in rs])
    held,locations=c11.group_folds(rs,seed)
    folds,ms,bs,ts=[],[],[],[]
    for k in range(c11.FOLDS):
        tr,ho=np.where(held!=k)[0],np.where(held==k)[0]
        def train(idx):
            return lda(x[idx],y[idx],w[idx],sites[idx],.9)
        m,b=train(tr)
        z=design((old[tr],direct[tr],x[tr]),m,b)
        count=np.zeros(len(tr),dtype=int)
        for mask in inner_folds([rs[i] for i in tr],seed+k):
            mi,bi=train(tr[~mask])
            z[mask,2]=x[tr[mask]]@mi+bi
            count[mask]+=1
        if not np.all(count==1):
            raise ValueError("Incomplete OOF scores for wide-field classifier")
        weights=w[tr]/w[tr].sum()
        t=np.array([temperature(z[:,j],y[tr],weights) for j in range(3)])
        ext=design((old[ho],direct[ho],x[ho]),m,b)
        folds.append((z/t[None,:,None],y[tr],weights,ho,ext/t[None,:,None]))
        ms.append(m)
        bs.append(b)
        ts.append(t)
    return folds,dict(lda=np.stack(ms),bias=np.stack(bs),temp=np.stack(ts)),locations


def fit(a):
    rows,cmap,_=d.load_data(a.kit)
    ds=d.sha(a.kit/"data/dataset.json")
    paths=(a.original,a.padded,a.context_features)
    contracts=[d.read_json(p/"binding.json") for p in (*paths,a.wide)]
    anchor_meta=d.read_json(a.anchor/"fit.json")
    if (any(c["dataset"]!=ds or c["class_map"]!=cmap for c in contracts)
            or contracts[-1]["weights"]!=gap.mv.CHECKPOINT_SHA or contracts[-1]["source"]!=d.sha(wide.__file__)
            or d.sha(a.anchor/"head.npz")!=anchor_meta["files"]["head.npz"]):
        raise ValueError("Wrong wide field features, kit or anchor")
    bind=dict(source=d.sha(__file__),hierarchy=d.sha(hierarchy.__file__),dataset=ds,anchor=d.sha(a.anchor/"head.npz"),
              caches=[d.sha(p/"binding.json") for p in (*paths,a.wide)])
    receipt=a.out/"field_binding.json"
    if receipt.is_file() and d.read_json(receipt)!=bind:
        raise ValueError("Use a fresh output directory")
    d.write_json(receipt,bind)
    metrics={s:gap.ParentMetrics(rs) for s,rs in rows.items()}
    ref=d.read_json(a.anchor/"history.json")[anchor_meta["selected_step"]-1]
    data={}
    with np.load(a.anchor/"head.npz") as anchor:
        for s,rs in rows.items():
            x,prior,_=c12.prepare(*(gap.load_cache(p,s,rs) for p in paths),anchor)
            old=c11.probabilities(x,prior,anchor)
            if any(abs(v-ref[s][k])>1e-6 for k,v in metrics[s].get(old)[0].items()):
                raise ValueError("C13 anchor does not reproduce baseline")
            direct,feat=wide_signals(*gap.load_cache(a.wide,s,rs),anchor)
            data[s]=(np.log(old),direct,feat)
    for seed in c11.SEEDS:
        folds,base,sites=folds_for(data["train"],rows["train"],seed)
        z={s:ensemble_design(data[s],base) for s in rows}
        for name,branches in (("C14D",(0,1,2)),("C14E",(1,2)),("C14F",None)):
            out=a.out/f"{name}_{seed}"
            rec=out/"fit.json"
            if rec.is_file():
                meta=d.read_json(rec)
                if meta["binding"]!=d.sha(receipt) or any(d.sha(out/k)!=v for k,v in meta["files"].items()):
                    raise ValueError("Saved fit changed")
                continue
            if name=="C14F":
                selected,states,history=hierarchy.learn(folds,rows["train"])
                classifier=hierarchy.predict
            else:
                selected,states,history=learn(folds,rows["train"],branches)
                classifier=predict
            for r,coef in zip(history,states,strict=True):
                for s in rows:
                    r[s]=metrics[s].get(classifier(z[s],coef))[0]
            probe.atomic_npz(out/"head.npz",**base,coeff=states[selected-1])
            with np.load(out/"head.npz") as ck:
                for s,rs in rows.items():
                    p=classifier(ensemble_design(data[s],ck),ck["coeff"])
                    check=d.metrics_from_logits(torch.from_numpy(np.log(p)),rs,cmap)
                    if any(abs(v-history[selected-1][s][k])>1e-7 for k,v in check["metrics"].items()):
                        raise ValueError("Restored model does not match checkpoint")
                    if s=="val": d.write_json(out/"validation.json",check)
            d.write_json(out/"history.json",history)
            d.write_json(rec,dict(method=name,seed=seed,selected_epoch=selected,stopped_epoch=len(history),
                                  stop_reason="patience" if history[-1]["wait"]==PATIENCE else "limit",class_map=cmap,
                                  dataset=ds,anchor=bind["anchor"],held_locations=sites,binding=d.sha(receipt),
                                  test_evaluated=False,files={k:d.sha(out/k) for k in ("head.npz","history.json","validation.json")}))
            print(out.name,selected,len(history),history[selected-1]["val"],flush=True)


def infer(a):
    meta={p:d.read_json(p/"fit.json") for p in (a.model,*(a.also_model or []))}
    if a.frame and (len(meta)!=1 or not a.box):
        raise ValueError("Supply one model and its boxes")
    heads={}
    for p,v in meta.items():
        if (d.sha(p/"head.npz")!=v["files"]["head.npz"] or d.sha(a.anchor/"head.npz")!=v["anchor"]
                or d.sha(a.kit/"data/dataset.json")!=v["dataset"]):
            raise ValueError("Checkpoint or dataset changed")
        with np.load(p/"head.npz") as ck: heads[p]=dict(ck)
    model,_=c12.pad.load_backbone(a.kit,a.c05,a.device)
    with np.load(a.anchor/"head.npz") as ck: anchor=dict(ck)
    if a.frame:
        tf=c12.pad.PaddedCrops(a.kit,[]).tensor
        with Image.open(a.frame) as im:
            pairs=[wide.wide_view(im,b) for b in a.box]
        wides=zip(torch.stack([tf(im) for im,_ in pairs]).split(c12.BATCH),
                  torch.stack([wide.roi_weights(b) for _,b in pairs]).split(c12.BATCH),strict=True)
        streams=c12.stream_frame(a)
    else:
        if not (a.context and a.pixels): raise ValueError("Replay needs both context pixel bundles")
        rows=d.load_data(a.kit)[0]["val"]
        wides=DataLoader(wide.WideCrops(a.pixels/"val",rows),batch_size=c12.BATCH)
        streams=zip(*(DataLoader(ds,batch_size=c12.BATCH) for ds in (c12.FourViews(a.kit,rows),
                      c12.pad.PaddedCrops(a.kit,rows),c12.ContextCrops(a.context/"val",rows))),strict=True)
    parts={p:[] for p in meta}
    for (imgs,mask),(orig,padded,ctx) in zip(wides,streams,strict=True):
        raw=wide.encode(model,imgs,mask,a.device)
        direct,feat=wide_signals(*raw,anchor)
        x,prior,_=c12.prepare(c12.pad.encode(model,orig,a.device),
                              c12.pad.encode(model,(padded,padded.flip((-1,))),a.device),
                              c12.aux.encode(model,(ctx,ctx.flip((-1,))),a.device),anchor)
        data=(np.log(c11.probabilities(x,prior,anchor)),direct,feat)
        for p,head in heads.items():
            classifier=hierarchy.predict if meta[p]["method"]=="C14F" else predict
            parts[p].append(classifier(ensemble_design(data,head),head["coeff"]))
    if a.frame:
        pred=np.concatenate(parts[a.model]).mean(0)
        print(json.dumps([(meta[a.model]["class_map"][str(i)],float(pred[i])) for i in np.argsort(-pred)[:3]]))
    else:
        for p,m in meta.items(): verify_pixel_scores(p,m,np.concatenate(parts[p]),rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for cmd,fields in (("fit",("kit","original","padded","context-features","wide","anchor","out")),
                       ("infer",("kit","c05","anchor","model"))):
        sp=sub.add_parser(cmd)
        for k in fields: sp.add_argument("--"+k,type=Path,required=True)
        if cmd=="infer":
            mode=sp.add_mutually_exclusive_group(required=True)
            mode.add_argument("--frame",type=Path)
            mode.add_argument("--replay",action="store_true")
            sp.add_argument("--box",nargs=4,type=int,action="append")
            for k in ("context","pixels"): sp.add_argument("--"+k,type=Path)
            sp.add_argument("--also-model",type=Path,nargs="+")
            sp.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        {"fit":fit,"infer":infer}[a.action](a)
