"""Train camera-balanced bags of small ridge classifiers and replay full-image metrics."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from c18_camera import CE_GAP_LIMIT, c11, d, distances, gap, passes, probe, read_features, sequence_weights, temperature, train_objective, unit
from c18_siglip_views import WEIGHTS

CAMERA_COUNTS=(8,16)
VIEWS=("dino","visual","cls","patch","sig")
EPOCHS=40
REPEATS=6


def inputs(base, sig, name, rows):
    values=read_features(base,name,rows)
    file=sig/(name+".npz")
    if d.sha(file)!=file.with_suffix(".sha256").read_text(): raise ValueError("Changed SigLIP features")
    with np.load(file) as archive:
        if not np.array_equal(archive["ids"],[r["crop_id"] for r in rows]): raise ValueError("Wrong crop order")
        values["sig"]=archive["visual"]
    return values


def design(values):
    return np.ascontiguousarray(np.concatenate([unit(values[k].astype(np.float32)) for k in VIEWS],axis=1)/np.sqrt(np.float32(len(VIEWS))))


def similarity(query,refs):
    cosine=np.clip(query@refs.T,-1.,1.)
    return .65*cosine+.35*np.exp(3*(cosine-1))


def pools(rows):
    grouped={}
    for i,r in enumerate(rows):
        images=grouped.setdefault((r["class_id"],r["location"]),{})
        images.setdefault(r["image_id"],[]).append(i)
    return {k:list(v.values()) for k,v in grouped.items()}


def logits(kernel,indices,alpha,bias):
    return np.stack([kernel[:,idx]@a+b for idx,a,b in zip(indices,alpha,bias,strict=True)])


def fit_bags(kernel,rows,ncam,seed,fold):
    rng=np.random.default_rng(seed)
    cells=pools(rows)
    site_fold={r["location"]:int(i) for r,i in zip(rows,fold,strict=True)}
    y=np.array([r["class_id"] for r in rows])
    indices,solutions,biases,held=[],[],[],[]
    for i in range(5):
        hold=(fold-i)%5>=2
        site_groups=[[site for label,site in cells if label==c and (site_fold[site]-i)%5<2] for c in range(8)]
        for _ in range(REPEATS):
            picked=[]
            for label,sites in enumerate(site_groups):
                if len(sites)<ncam: raise ValueError("Not enough distinct train sites")
                for site in rng.choice(sites,ncam,replace=False):
                    images=cells[(label,site)]
                    picked.append(int(rng.choice(images[rng.integers(len(images))])))
            idx=np.asarray(picked)
            support=kernel[np.ix_(idx,idx)].astype(float)
            means=support.mean(axis=0)
            centered=support-means[None,:]-means[:,None]+means.mean()
            centered.flat[::len(centered)+1]+=.5
            a=solve(centered,np.eye(8)[y[idx]]-1/8,assume_a="pos")
            a-=a.mean(axis=0)
            indices.append(idx); solutions.append(a); biases.append(-means@a); held.append(hold)
    idx=np.asarray(indices)
    alpha,bias=np.stack(solutions),np.stack(biases)
    raw=logits(kernel,idx,alpha,bias)
    held=np.stack(held)
    _,j=np.nonzero(held)
    w=sequence_weights(rows)
    temp=temperature(raw[held],y[j],w[j]/held.sum(0)[j])
    prob=softmax(raw/temp,axis=-1)
    oof=(prob*held[:,:,None]).sum(0)/held.sum(0)[:,None]
    return dict(indices=idx,alpha=alpha,bias=bias,bag_temp=temp),oof,prob.mean(0)


def branches(values,bag_prob,text_temp):
    return np.stack((np.log(np.maximum(values["prior"],1e-30)), values["text"]/text_temp,
                     np.log(np.maximum(bag_prob,1e-30))),axis=1).astype(float)


def predict_logits(z,coef,scale):
    return softmax(np.einsum("nbc,b->nc",z,coef)*scale,axis=1)


def learn(z,rows):
    y=torch.tensor([r["class_id"] for r in rows])
    weights=torch.from_numpy(sequence_weights(rows))
    zz=torch.from_numpy(z)
    start=torch.tensor([.44,.10,.46],dtype=torch.float64)
    u=torch.zeros(4,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([u],lr=.02)
    for t in range(EPOCHS+1):
        coef=(start.log()+u[:3]).softmax(0)
        scale=u[-1].clamp(-.55,.55).exp()
        yield coef.detach().numpy().copy(),float(scale.detach())
        if t==EPOCHS: break
        lp=(torch.einsum("nbc,b->nc",zz,coef)*scale).log_softmax(1)
        loss=-weights@lp[torch.arange(len(y)),y]+.35*(coef-start).square().sum()+.08*u[-1].square()
        opt.zero_grad(); loss.backward(); opt.step()


class SequenceGroups:
    def __init__(self,rows):
        ids,idx,counts=np.unique([r["image_id"] for r in rows],return_inverse=True,return_counts=True)
        mapping={r["image_id"]:(r["location"],r["seq_id"]) for r in rows}
        groups=[mapping[id_] for id_ in ids]
        group_ids={g:i for i,g in enumerate(dict.fromkeys(groups))}
        self.seq=np.array([group_ids[g] for g in groups])
        self.idx,self.counts=idx,counts
        self.n=np.bincount(self.seq)

    def pool(self,scores):
        per_image=np.zeros((len(self.counts),8))
        np.add.at(per_image,self.idx,scores/self.counts[self.idx,None])
        totals=np.zeros((len(self.n),8))
        np.add.at(totals,self.seq,per_image)
        group=self.seq[self.idx]
        n=self.n[group]
        other=(totals[group]-per_image[self.idx])/np.maximum(n-1,1)[:,None]
        return np.where((n>1)[:,None],.5*(scores+other),scores)


def predict(values,head):
    kernel=similarity(design(values),head["support"])
    raw=logits(kernel,head["indices"],head["alpha"],head["bias"])
    probs=softmax(raw/float(head["bag_temp"]),axis=-1).mean(0)
    return predict_logits(branches(values,probs,float(head["text_temp"])),head["coef"],float(head["scale"]))


def run(args,seed,meta,train,rows):
    x=design(train)
    kernel=similarity(x,x)
    folds,_=c11.group_folds(rows,seed)
    labels=np.array([r["class_id"] for r in rows])
    text_temp=temperature(train["text"].astype(float),labels,sequence_weights(rows))
    metric=gap.ParentMetrics(rows)
    trials=[]
    best=None
    for ncam in CAMERA_COUNTS:
        model,oof,full=fit_bags(kernel,rows,ncam,seed,folds)
        held=branches(train,oof,text_temp)
        deployed=branches(train,full,text_temp)
        params=list(learn(held,rows))
        losses=[train_objective(metric.get(predict_logits(deployed,w,s))[0],metric.get(predict_logits(held,w,s))[0]) for w,s in params]
        score=float(np.mean(losses[1:]))
        epoch=1+int(np.argmin(losses[1:]))
        trials.append(dict(ncam=ncam,objective=score,epoch=epoch,curve=losses))
        if best is None or score<best[0]: best=(score,ncam,model,deployed,params,epoch)
    _,ncam,model,ztrain,params,epoch=best
    out=args.out/f"C19_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    d.write_json(out/"selection.json",dict(seed=seed,ncam=ncam,epoch=epoch,trials=trials))
    used,indices=np.unique(model["indices"],return_inverse=True)
    model.update(indices=indices.reshape(model["indices"].shape),support=x[used],text_temp=text_temp,coef=params[epoch][0],scale=params[epoch][1])
    probe.atomic_npz(out/"head.npz",**model)
    val=inputs(args.data,args.sig,"val",meta["val"])
    val_raw=logits(similarity(design(val),model["support"]),model["indices"],model["alpha"],model["bias"])
    zval=branches(val,softmax(val_raw/model["bag_temp"],axis=-1).mean(0),text_temp)
    vmetric=gap.ParentMetrics(meta["val"])
    groups,vgroups=SequenceGroups(rows),SequenceGroups(meta["val"])
    histories={"image":[],"sequence":[]}
    for t,(w,s) in enumerate(params):
        tr=predict_logits(ztrain,w,s); va=predict_logits(zval,w,s)
        for mode,tp,vp in (("image",tr,va),("sequence",groups.pool(tr),vgroups.pool(va))):
            tm,vm=metric.get(tp)[0],vmetric.get(vp)[0]
            delta=distances(tm,vm)
            histories[mode].append(dict(epoch=t,train=tm,val=vm,gaps=delta,within_010=passes(delta)))
    with np.load(out/"head.npz") as ck:
        for split,inputs_,mapper,metrics in (("train",train,groups,metric),("val",val,vgroups,vmetric)):
            pred=predict(inputs_,ck)
            for mode,p in (("image",pred),("sequence",mapper.pool(pred))):
                m,labels=metrics.get(p)
                if any(abs(m[k]-histories[mode][epoch][split][k])>1e-7 for k in m): raise ValueError("Restored score mismatch")
                if split=="val": probe.atomic_npz(out/(mode+"_validation.npz"),crop_scores=p,image_ids=metrics.ids,labels=metrics.truth,predicted=labels)
    for mode,h in histories.items(): d.write_json(out/(mode+"_history.json"),h)
    d.write_json(out/"fit.json",dict(epoch=epoch,seed=seed,ncam=ncam,ce_gap=CE_GAP_LIMIT,
        pack=d.sha(args.data/"pack/pack.json"),code=d.sha(__file__),sig_binding=d.sha(args.sig/"binding.json"),
        files={f:d.sha(out/f) for f in ("head.npz","selection.json","image_validation.npz","sequence_validation.npz","image_history.json","sequence_history.json")}))
    for mode,h in histories.items(): print(seed,mode,epoch,h[epoch]["val"],h[epoch]["gaps"],sum(r["within_010"] for r in h[1:]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in (("data","outputs/c16/expanded"),("sig","outputs/c18/sig_features"),("out","outputs/c19")):
        p.add_argument("--"+name,type=Path,default=Path(default))
    p.add_argument("--seeds",type=int,nargs="+",default=[43,44,45])
    args=p.parse_args()
    manifest=d.read_json(args.data/"pack/pack.json")
    sig_binding=d.read_json(args.sig/"binding.json")
    if (sig_binding["pack"]!=d.sha(args.data/"pack/pack.json") or sig_binding["weights"]!=WEIGHTS or
        d.read_json(args.data/"features/binding.json")["pack"]!=sig_binding["pack"] or
        any(d.sha(args.data/"pack"/k)!=v for k,v in manifest["files"].items())): raise ValueError("Pack mismatch")
    meta=d.read_json(args.data/"pack/rows.json")
    rows=meta["train"]+meta["extra"]
    if any({r[k] for r in rows}&{r[k] for r in meta["val"]} for k in ("location","seq_id","image_id","crop_id")):
        raise ValueError("Cross-split overlap")
    a,b=[inputs(args.data,args.sig,s,meta[s]) for s in ("train","extra")]
    train={k:np.concatenate((a[k],b[k])) for k in a}
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        for seed in args.seeds: run(args,seed,meta,train,rows)
