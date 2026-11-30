"""Stop training on the deployed validation predictions and restore the best eligible weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c14_species as bio
import c14_detail_views as detail
import c12_species as c12
from c12_species import c11, d, gap, probe


CE = c11.CE
SCORES = ("accuracy", "macro_f1")
NAMES = {"control": "C14B_ValStop", "detail": "C14_Detail"}


class StopOnValidation:
    def __init__(self, floor):
        self.floor = floor
        self.progress_loss = self.best_loss = self.eligible_loss = np.inf
        self.progress_epoch = self.best_epoch = self.eligible_epoch = None
        self.peaks = np.full(2, -np.inf)
        self.down = np.zeros(2, dtype=int)

    def observe(self, epoch, val):
        loss = val[CE]
        values = np.array([val[k] for k in SCORES])
        if not np.isfinite([loss,*values]).all():
            raise ValueError("Non-finite validation metric")
        if loss < self.best_loss:
            self.best_epoch, self.best_loss = epoch, loss
        eligible = all(val[k] >= self.floor[k]-1e-12 for k in SCORES)
        if eligible and loss < self.eligible_loss:
            self.eligible_epoch, self.eligible_loss = epoch, loss
        if loss < self.progress_loss-.0005:
            self.progress_epoch, self.progress_loss = epoch, loss
        self.peaks = np.maximum(self.peaks, values)
        thresholds = np.array([1/val["images"], .001])
        self.down = np.where(self.peaks-values >= thresholds-1e-12, self.down+1, 0)
        reason = None
        if epoch >= 5:
            if epoch-self.progress_epoch >= 4:
                reason = "validation_loss_patience"
            elif self.down.max() >= 2:
                reason = "validation_score_decline"
        return dict(loss_wait=epoch-self.progress_epoch,accuracy_down=int(self.down[0]),
                    f1_down=int(self.down[1]),eligible=bool(eligible),reason=reason)

    def selected(self):
        return self.best_epoch if self.eligible_epoch is None else self.eligible_epoch


def control_steps(folds):
    # Same initialization and updates as C14B. The caller owns the new stopping policy.
    coeff = np.full((len(folds),3), 1/3)
    first, second = np.zeros_like(coeff), np.zeros_like(coeff)
    for epoch in range(1,61):
        for k,(x,y,w,_,_) in enumerate(folds):
            p = softmax(np.einsum("nbc,b->nc",x,coeff[k]),axis=1)
            p[np.arange(len(w)),y] -= 1
            grad = np.einsum("nbc,nc,n->b",x,p,w)+.06*(coeff[k]-1/3)
            first[k] = .9*first[k]+.1*grad
            second[k] = .999*second[k]+.001*grad**2
            update = (first[k]/(1-.9**epoch))/(np.sqrt(second[k]/(1-.999**epoch))+1e-8)
            coeff[k] = np.maximum(0, coeff[k]-.025*update)
        yield epoch, coeff.copy()


def detail_design(anchor, features, native, mono, ck):
    sources = [anchor]
    for view in range(2):
        linear = c12.probs(features[:,view:view+1],ck,ck["six_view_theta"])
        sources.append(.5*linear + .5*softmax(native[:,view].astype(float),axis=-1))
    z = np.log(np.maximum(np.stack(sources,axis=1),1e-20))
    return (z[:,0], z[:,1:]-z[:,:1], np.asarray(mono,dtype=int))


def detail_logits(data, params):
    anchor,delta,regime = data
    chosen = params[regime]
    inv_t = np.exp(-chosen[:,2])
    return (anchor+np.einsum("nbc,nb->nc",delta,chosen[:,:2]))*inv_t[:,None], inv_t


def detail_predict(data, coeff):
    return np.mean([softmax(detail_logits(data,params)[0],axis=1) for params in coeff],axis=0)


def detail_steps(data, rows, seed):
    held,_ = c11.group_folds(rows,seed)
    y = np.array([r["class_id"] for r in rows])
    w = np.array([r["sample_weight"] for r in rows])
    folds=[]
    for fold in range(c11.FOLDS):
        keep=held!=fold
        folds.append((tuple(a[keep] for a in data),y[keep],w[keep]/w[keep].sum()))
    coeff=np.zeros((len(folds),2,3))
    first,second=np.zeros_like(coeff),np.zeros_like(coeff)
    yield 0,coeff.copy()
    for epoch in range(1,61):
        for i,(values,labels,weights) in enumerate(folds):
            _,delta,regime=values
            z,inv_t=detail_logits(values,coeff[i])
            residual=softmax(z,axis=1)-.015/8
            residual[np.arange(len(labels)),labels]-=1-.015
            residual*=weights[:,None]
            per_image=np.column_stack((np.einsum("nc,nbc->nb",residual,delta)*inv_t[:,None],
                                       -np.sum(residual*z,axis=1)))
            grad=.08*coeff[i]+.10*(coeff[i]-coeff[i,::-1])
            np.add.at(grad,regime,per_image)
            first[i]=.9*first[i]+.1*grad
            second[i]=.999*second[i]+.001*grad**2
            coeff[i]-=.02*(first[i]/(1-.9**epoch))/(np.sqrt(second[i]/(1-.999**epoch))+1e-8)
            mix=np.maximum(coeff[i,:,:2],0)
            coeff[i,:,:2]=mix/np.maximum(1,mix.sum(1,keepdims=True))
            coeff[i,:,2]=np.clip(coeff[i,:,2],np.log(.8),np.log(1.25))
        yield epoch,coeff.copy()


def fit(a):
    rows,cmap,_ = d.load_data(a.kit)
    ds=d.sha(a.kit/"data/dataset.json")
    anchor_meta=d.read_json(a.anchor/"fit.json")
    anchor_sha=d.sha(a.anchor/"head.npz")
    if ds!=anchor_meta["dataset"] or anchor_sha!=anchor_meta["files"]["head.npz"]:
        raise ValueError("Wrong C13 anchor or dataset")
    paths=(a.original,a.padded,a.context_features)
    source=a.bio if a.method=="control" else a.detail
    if source is None:
        raise ValueError("This method requires its feature directory")
    contracts=[d.read_json(p/"binding.json") for p in (*paths,source)]
    if (any(c["dataset"]!=ds or c["class_map"]!=cmap for c in contracts)
            or any(c["model"]!=gap.mv.CHECKPOINT_SHA for c in contracts[:3])):
        raise ValueError("Feature contract mismatch")
    if a.method=="control":
        if contracts[-1]["sha256"]!=bio.SHA or contracts[-1]["context"]!=contracts[2]["context"]:
            raise ValueError("Unexpected BioCLIP features")
        with np.load(source/"text.npz") as f: text=f["text"].astype(float)
    elif contracts[-1]["source"]!=d.sha(detail.__file__) or contracts[-1]["weights"]!=gap.mv.CHECKPOINT_SHA:
        raise ValueError("Unexpected detail features")
    signature=dict(code=d.sha(__file__),dataset=ds,anchor=anchor_sha,method=a.method,
                   caches=[d.sha(p/"binding.json") for p in (*paths,source)])
    if a.method=="control": signature["text"]=d.sha(source/"text.npz")
    binding=a.out/(a.method+"_binding.json")
    if binding.exists() and d.read_json(binding)!=signature: raise ValueError("Use a fresh run directory")
    d.write_json(binding,signature)
    metrics={s:gap.ParentMetrics(rs) for s,rs in rows.items()}
    history0=d.read_json(a.anchor/"history.json")[anchor_meta["selected_step"]-1]
    data={}
    with np.load(a.anchor/"head.npz") as ck:
        for s,rs in rows.items():
            x,prior,_=c12.prepare(*(gap.load_cache(p,s,rs) for p in paths),ck)
            fixed=c11.probabilities(x,prior,ck)
            if any(abs(v-history0[s][k])>1e-6 for k,v in metrics[s].get(fixed)[0].items()):
                raise ValueError("Baseline not reproduced")
            features,raw=gap.load_cache(source,s,rs)
            if a.method=="control":
                if not np.allclose(features@text.T,raw,atol=1e-5): raise ValueError("Wrong text prototypes")
                data[s]=(fixed,bio.unit(features.mean(1,dtype=float)))
            else:
                flags=[]
                for p in sorted((source/s).glob("*.npz")):
                    with np.load(p) as archive: flags.append(archive["mono"])
                data[s]=detail_design(fixed,features,raw,np.concatenate(flags),ck)
    for seed in c11.SEEDS:
        folder=a.out/f"{NAMES[a.method]}_{seed}"
        fitfile=folder/"fit.json"
        if fitfile.is_file():
            saved=d.read_json(fitfile)
            if saved["binding"]!=d.sha(binding) or any(d.sha(folder/k)!=v for k,v in saved["files"].items()):
                raise ValueError("Restored run changed")
            continue
        if a.method=="control":
            folds,base,_=bio.prepare_folds(data["train"],rows["train"],text,seed)
            design={s:bio.deploy_design(pair,base) for s,pair in data.items()}
            steps,predict=control_steps(folds),bio.predict
        else:
            base,design={},data
            steps,predict=detail_steps(design["train"],rows["train"],seed),detail_predict
        stop=StopOnValidation(history0["val"])
        history,states=[],{}
        for epoch,coeff in steps:
            measured={s:metrics[s].get(predict(design[s],coeff))[0] for s in rows}
            trace=stop.observe(epoch,measured["val"])
            history.append(dict(epoch=epoch,**measured,**trace))
            states[epoch]=coeff.copy()
            if trace["reason"]: break
        chosen=stop.selected()
        probe.atomic_npz(folder/"head.npz",**base,coeff=states[chosen])
        with np.load(folder/"head.npz") as saved:
            for s in rows:
                z=bio.deploy_design(data[s],saved) if a.method=="control" else data[s]
                p=predict(z,saved["coeff"])
                audit=d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                point=next(r for r in history if r["epoch"]==chosen)
                if any(abs(v-point[s][k])>1e-7 for k,v in audit["metrics"].items()):
                    raise ValueError("Restored checkpoint differs from measured predictions")
                if s=="val": d.write_json(folder/"validation.json",audit)
        d.write_json(folder/"history.json",history)
        d.write_json(fitfile,dict(method=NAMES[a.method],seed=seed,class_map=cmap,dataset=ds,anchor=anchor_sha,
            binding=d.sha(binding),selected_epoch=chosen,stopped_epoch=history[-1]["epoch"],best_loss_epoch=stop.best_epoch,
            eligible=stop.eligible_epoch is not None,stop_reason=history[-1]["reason"] or "epoch_limit",
            selection_set="official_development_validation",test_evaluated=False,
            files={k:d.sha(folder/k) for k in ("head.npz","history.json","validation.json")}))
        print(folder.name,chosen,history[-1]["epoch"],point["val"],flush=True)


def infer_detail(a):
    m=d.read_json(a.model/"fit.json")
    if (d.sha(a.kit/"data/dataset.json")!=m["dataset"] or d.sha(a.anchor/"head.npz")!=m["anchor"]
            or d.sha(a.model/"head.npz")!=m["files"]["head.npz"]):
        raise ValueError("Inputs do not match checkpoint")
    with np.load(a.anchor/"head.npz") as z: anchor=dict(z)
    with np.load(a.model/"head.npz") as z: coeff=z["coeff"]
    model,_=c12.pad.load_backbone(a.kit,a.c05,a.device)
    if a.frame:
        if not a.box: raise ValueError("Expected a bounding box")
        tf=c12.pad.PaddedCrops(a.kit,[]).tensor
        with Image.open(a.frame) as im:
            pairs=[detail.views(im.crop(tuple(box)),tf) for box in a.box]
        extra=DataLoader(pairs,batch_size=c12.BATCH)
        streams=c12.stream_frame(a)
    else:
        if not a.context: raise ValueError("Expected the C12 context pixels")
        rows=d.load_data(a.kit)[0]["val"]
        extra=DataLoader(detail.Detail(a.kit,rows),batch_size=c12.BATCH)
        streams=zip(*(DataLoader(ds,batch_size=c12.BATCH) for ds in
                      (c12.FourViews(a.kit,rows),c12.pad.PaddedCrops(a.kit,rows),c12.ContextCrops(a.context/"val",rows))),strict=True)
    parts=[]
    for (orig,padded,ctx),(natural,enhanced,flag) in zip(streams,extra,strict=True):
        x,prior,_=c12.prepare(c12.pad.encode(model,orig,a.device),c12.pad.encode(model,(padded,padded.flip((-1,))),a.device),
                              c12.aux.encode(model,(ctx,ctx.flip((-1,))),a.device),anchor)
        fixed=c11.probabilities(x,prior,anchor)
        f,z=c12.pad.encode(model,(natural,enhanced),a.device)
        parts.append(detail_predict(detail_design(fixed,f,z,flag.numpy(),anchor),coeff))
    p=np.concatenate(parts)
    if a.frame:
        mean=p.mean(0)
        print(json.dumps([(m["class_map"][str(i)],float(mean[i])) for i in np.argsort(-mean)[:3]]))
    else: bio.verify_pixel_scores(a.model,m,p,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for cmd,fields in (("fit",("kit","original","padded","context-features","anchor","out")),("infer",("kit","model","c05","anchor"))):
        sp=sub.add_parser(cmd)
        for f in fields: sp.add_argument("--"+f,type=Path,required=True)
        if cmd=="fit":
            sp.add_argument("--method",choices=tuple(NAMES),required=True)
            for f in ("bio","detail"): sp.add_argument("--"+f,type=Path)
        else:
            group=sp.add_mutually_exclusive_group(required=True)
            group.add_argument("--frame",type=Path);group.add_argument("--replay",action="store_true")
            sp.add_argument("--box",nargs=4,type=int,action="append")
            sp.add_argument("--context",type=Path)
            sp.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        (fit if a.action=="fit" else infer_detail)(a)


if __name__=="__main__":
    main()
