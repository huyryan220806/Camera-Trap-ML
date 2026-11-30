"""Evaluate and fit C12 from frozen crop features and reproducible image context."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import Dataset, DataLoader

import c08_gap as gap
import c10_views as pad
import c11_views as aux
import c11_species as c11
from c08_gap import d,probe
from c08_views import BATCH,SHARD,FourViews
from c10_species import six_view,probs
from c12_context import view


class ContextCrops(Dataset):
    def __init__(self,path,rows):
        self.root=path
        self.tensor=pad.PaddedCrops(path,[]).tensor
        self.rows=d.read_json(path/"manifest.json")["rows"]
        if [r["crop_id"] for r in self.rows]!=[r["crop_id"] for r in rows]:
            raise ValueError("Unexpected context image order")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        p=self.root/r["file"]
        if d.sha(p)!=r["sha256"]:
            raise ValueError("Context image changed")
        with Image.open(p) as im:
            if im.size!=(320,320) or im.mode!="RGB":
                raise ValueError("Context format mismatch")
            return self.tensor(im)


def cache_context(a):
    rows,cmap,_=d.load_data(a.kit)
    model,rt=pad.load_backbone(a.kit,a.c05,a.device)
    contract=dict(context={s:d.sha(a.context/s/"manifest.json") for s in rows},dataset=d.sha(a.kit/"data/dataset.json"),
                  code=d.sha(__file__),runtime=rt,class_map=cmap,model=gap.mv.CHECKPOINT_SHA)
    receipt=a.out/"binding.json"
    if receipt.exists() and d.read_json(receipt)!=contract:
        raise ValueError("Context cache binding changed")
    d.write_json(receipt,contract)
    for s,rs in rows.items():
        ds=ContextCrops(a.context/s,rs)
        for start in range(0,len(ds),SHARD):
            ids=[r["crop_id"] for r in rs[start:start+SHARD]]
            path=a.out/s/f"{start:06d}.npz"
            rec=path.with_suffix(".json")
            if rec.exists():
                meta=d.read_json(rec)
                if meta["crop_ids"]!=ids or d.sha(path)!=meta["sha256"]:
                    raise ValueError("Context shard changed")
                continue
            feats,logits=[],[]
            subset=torch.utils.data.Subset(ds,range(start,start+len(ids)))
            for square in DataLoader(subset,batch_size=BATCH,shuffle=False):
                f,z=aux.encode(model,(square,square.flip((-1,))),a.device)
                feats.append(f)
                logits.append(z)
            probe.atomic_npz(path,cls=np.concatenate(feats),logits=np.concatenate(logits))
            d.write_json(rec,dict(crop_ids=ids,sha256=d.sha(path)))
            print(s,start+len(ids),len(ds),flush=True)


def prepare(original,padded,context,h):
    orig=original[0]
    cf,native=context
    ccls,patch=np.split(cf,2,axis=-1)
    anchor=six_view((orig,padded[0],softmax(padded[1].astype(float),axis=-1).mean(1)),h,h["six_view_theta"])
    ctx=.5*(probs(ccls,h,h["six_view_theta"])+softmax(native.astype(float),axis=-1).mean(1))
    blocks=[np.concatenate([orig,padded[0]],axis=1).mean(1,dtype=float),ccls.mean(1,dtype=float),patch.mean(1,dtype=float)]
    x=np.column_stack([*(b*np.sqrt(b.shape[1]/3)/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12) for b in blocks),np.ones(len(orig))])
    return x,.6*anchor+.4*ctx,anchor


def fit(a):
    rows,cmap,_=d.load_data(a.kit)
    paths=(a.original,a.padded,a.extra)
    contracts=[d.read_json(p/"binding.json") for p in paths]
    ds=d.sha(a.kit/"data/dataset.json")
    if (any(c["dataset"]!=ds or c["model"]!=gap.mv.CHECKPOINT_SHA or c["class_map"]!=cmap for c in contracts)
            or contracts[0]["views"]!=[list(v) for v in gap.mv.VIEWS] or contracts[1]["source"]!=d.sha(pad.__file__)
            or contracts[2]["code"]!=d.sha(__file__) or d.sha(a.baseline/"head.npz")!=c11.BASE):
        raise ValueError("Unexpected C12 inputs")
    receipt=a.out/"binding.json"
    bind=dict(features=contracts,head_code=d.sha(c11.__file__),dataset=ds,baseline=c11.BASE)
    if receipt.exists() and d.read_json(receipt)!=bind:
        raise ValueError("Use a fresh fit folder")
    d.write_json(receipt,bind)
    with np.load(a.baseline/"head.npz") as saved:
        head={k:saved[k] for k in saved.files}
    data={s:prepare(*(gap.load_cache(p,s,r) for p in paths),head) for s,r in rows.items()}
    metrics={s:gap.ParentMetrics(r) for s,r in rows.items()}
    h=d.read_json(a.baseline/"history.json")
    base={s:metrics[s].get(data[s][2])[0] for s in rows}
    if any(abs(base[s][k]-v)>1e-5 for s in rows for k,v in h[12][s].items()):
        raise ValueError("C10 baseline mismatch")
    methods={"C10_step12":dict(metrics=base,tail=c11.tail_range(h))}
    for name,seed in [("C12A",None)]+[(f"C12B_{v}",v) for v in c11.SEEDS]:
        out=a.out/name
        rec=out/"fit.json"
        if rec.exists():
            meta=d.read_json(rec)
            if meta["binding"]!=d.sha(receipt) or any(d.sha(out/k)!=v for k,v in meta["files"].items()):
                raise ValueError("Saved C12 fit changed")
            result=meta["result"]
        else:
            out.mkdir(parents=True,exist_ok=True)
            model,history,stopping=c11.fit_heads(data,rows,seed) if seed else ({},[],{})
            probe.atomic_npz(out/"head.npz",**head,**model)
            measured={}
            with np.load(out/"head.npz") as exported:
                for s,(x,prior,_) in data.items():
                    p=c11.probabilities(x,prior,exported)
                    measured[s]=metrics[s].get(p)[0]
                    audit=d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                    if any(abs(v-measured[s][k])>1e-7 for k,v in audit["metrics"].items()):
                        raise ValueError("Metric mismatch")
                    if history and any(abs(v-history[stopping["selected_step"]-1][s][k])>1e-7 for k,v in measured[s].items()):
                        raise ValueError("Restored checkpoint mismatch")
                    if s=="val":
                        d.write_json(out/"validation.json",audit)
            d.write_json(out/"history.json",history)
            result=dict(metrics=measured,tail=c11.tail_range(history) if seed else None,**{k:v for k,v in stopping.items() if k!="held_locations"})
            d.write_json(rec,dict(method=name,seed=seed,binding=d.sha(receipt),class_map=cmap,dataset=ds,
                files={k:d.sha(out/k) for k in ("head.npz","history.json","validation.json")},result=result,
                held_locations=stopping.get("held_locations"),test_evaluated=False))
        methods[name]=result
        d.write_json(a.out/"comparison.json",methods)
        print(name,json.dumps(result),flush=True)


def stream_frame(a):
    from tempfile import TemporaryDirectory
    if not a.box:
        raise ValueError("Expected at least one --box x1 y1 x2 y2 for --frame")
    with TemporaryDirectory() as temp, Image.open(a.frame) as im:
        tmp=Path(temp)
        rows=[]
        context=[]
        transform=pad.PaddedCrops(tmp,[]).tensor
        for i,box in enumerate(a.box):
            context.append(transform(view(im,box)))
            p=tmp/f"{i}.png"
            im.crop(tuple(box)).convert("RGB").save(p)
            rows.append(dict(path=str(p.resolve()),sha256=d.sha(p),crop_id=str(i)))
        ds=zip(DataLoader(FourViews(tmp,rows),batch_size=BATCH),DataLoader(pad.PaddedCrops(tmp,rows),batch_size=BATCH),
               DataLoader(context,batch_size=BATCH),strict=True)
        yield from ds


def infer(a):
    paths=[a.model,*(a.also_model or [])]
    if a.frame and (a.also_model or a.context):
        raise ValueError("For a new frame supply one model and one or more boxes")
    meta={p:d.read_json(p/"fit.json") for p in paths}
    heads={}
    for p,m in meta.items():
        if d.sha(p/"head.npz")!=m["files"]["head.npz"] or d.sha(a.kit/"data/dataset.json")!=m["dataset"]:
            raise ValueError("C12 checkpoint/kit mismatch")
        with np.load(p/"head.npz") as h:
            heads[p]={k:h[k] for k in h.files}
        for k in ("mean","std","temperature","six_view_theta"):
            if not np.array_equal(heads[p][k],heads[a.model][k]):
                raise ValueError("Different anchors in joint replay")
    model,_=pad.load_backbone(a.kit,a.c05,a.device)
    if a.frame:
        streams=stream_frame(a)
    else:
        if not a.context:
            raise ValueError("--replay requires --context")
        rows=d.load_data(a.kit)[0]["val"]
        streams=zip(*(DataLoader(ds,batch_size=BATCH) for ds in
            (FourViews(a.kit,rows),pad.PaddedCrops(a.kit,rows),ContextCrops(a.context/"val",rows))),strict=True)
    scores={p:[] for p in paths}
    for orig,padded,ctx in streams:
        x,prior,_=prepare(pad.encode(model,orig,a.device),pad.encode(model,(padded,padded.flip((-1,))),a.device),
                          aux.encode(model,(ctx,ctx.flip((-1,))),a.device),heads[a.model])
        for path in paths:
            scores[path].append(c11.probabilities(x,prior,heads[path]))
    if a.frame:
        p=np.concatenate(scores[a.model]).mean(0)
        print(json.dumps([(meta[a.model]["class_map"][str(i)],float(p[i])) for i in np.argsort(-p)[:3]]))
        return
    for path in paths:
        c11.verify_replay(path,meta[path],np.concatenate(scores[path]),rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for op,fields in (("cache",("kit","c05","context","out")),("fit",("kit","original","padded","extra","baseline","out")),("infer",("kit","model","c05"))):
        sp=sub.add_parser(op)
        for fld in fields:
            sp.add_argument("--"+fld,type=Path,required=True)
        if op in ("cache","infer"):
            sp.add_argument("--device",choices=("cpu","cuda"),default="cuda")
        if op=="infer":
            choices=sp.add_mutually_exclusive_group(required=True)
            choices.add_argument("--frame",type=Path)
            choices.add_argument("--replay",action="store_true")
            sp.add_argument("--box",type=int,nargs=4,action="append")
            sp.add_argument("--context",type=Path)
            sp.add_argument("--also-model",nargs="+",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        {"cache":cache_context,"fit":fit,"infer":infer}[a.action](a)


if __name__=="__main__":
    main()
