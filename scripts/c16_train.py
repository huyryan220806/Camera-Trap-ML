"""Cross-fit location-balanced species experts and a low-dimensional C16 fusion head."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from c09_species_heads import sequence_weights, unit
from c14_loss_stop import CE, StopOnValidation
from c14_species import c11, d, gap, probe, temperature
from c16_views import WEIGHT_SHA


FULL=("prior","text","visual","cls","patch")
CONTROL=FULL[:3]
KERNEL=FULL+("kernel",)
FLOOR=dict(accuracy=.90,macro_f1=.899127450675691)


def take(x,idx):
    return {k:v[idx] for k,v in x.items()}


def species_expert(x,mono,rows):
    """Shared covariance, site-balanced class means and shrunk means for each color mode."""
    y=np.asarray([r["class_id"] for r in rows])
    sites=np.asarray([r["location"] for r in rows])
    w=sequence_weights(rows)
    mean=np.stack([np.average(x[y==k],axis=0,weights=w[y==k]) for k in range(8)])
    by_mode=np.tile(mean[None],(2,1,1))
    for mode in (0,1):
        for k in range(8):
            use=(mono==mode)&(y==k)
            support=len(set(sites[use]))
            if support:
                local=np.average(x[use],axis=0,weights=w[use])
                by_mode[mode,k]+=.75*support/(support+18)*(local-mean[k])
    residual=x-by_mode[mono,y]
    cov=(residual.T*w)@residual
    variance=cov.trace()/len(cov)
    cov*=.22
    cov.flat[::len(cov)+1]+=.78*variance+1e-12
    vec=cho_solve(cho_factor(cov,check_finite=False),by_mode.reshape(16,-1).T,check_finite=False).T.reshape(by_mode.shape)
    bias=-.5*np.sum(by_mode*vec,axis=2)
    return vec,bias


def rbf_matrix(x,reference):
    q=np.column_stack((x["cls"],x["patch"])).astype(np.float32)
    result=np.empty((len(q),len(reference)),dtype=np.float32)
    for start in range(0,len(q),512):
        dist=np.maximum(0,1-.5*(q[start:start+512]@reference.T))
        result[start:start+len(dist)]=.5*(np.exp(-3*dist)+np.exp(-8*dist))
    return result


def raw_scores(head,x,names,kernel=None):
    n=len(x["mono"])
    out=np.empty((5,n,len(names),8))
    out[:,:,0]=np.log(np.maximum(x["prior"],1e-30))
    out[:,:,1]=x["text"]
    for b,key in enumerate(names[2:],2):
        if key=="kernel":
            matrix=rbf_matrix(x,head["reference"]) if kernel is None else kernel
            for i,alpha in enumerate(head["alpha"]): out[i,:,b]=matrix@alpha
            continue
        features=x[key]
        for mode in (0,1):
            use=x["mono"]==mode
            if use.any():
                out[:,use,b]=features[use]@head[key+"_vec"][:,mode].transpose(0,2,1)+head[key+"_bias"][:,mode,None,:]
    return out


def mean_branches(z,temps,mask=None):
    preds=softmax(z/temps[None,None,:,None],axis=-1)
    if mask is None:
        return preds.mean(axis=0)
    return np.sum(preds*mask[:,:,None,None],axis=0)/mask.sum(axis=0)[:,None,None]


def fit_experts(x,rows,seed,width,names):
    fold,_=c11.group_folds(rows,seed)
    hold=np.stack([(fold-i)%5>=width for i in range(5)])
    if not np.all(hold.sum(0)==5-width):
        raise ValueError("Invalid site cross-fit")
    checkpoint={}
    kernel=None
    if "kernel" in names:
        checkpoint["reference"]=np.column_stack((x["cls"],x["patch"])).astype(np.float32)
        kernel=rbf_matrix(x,checkpoint["reference"])
        alpha=np.zeros((len(hold),len(rows),8))
        for i,held in enumerate(hold):
            idx=np.flatnonzero(~held)
            rs=[rows[j] for j in idx]
            weights=sequence_weights(rs)*len(idx)
            mat=kernel[np.ix_(idx,idx)].astype(float)
            mat.flat[::len(mat)+1]+=6/weights
            target=np.eye(8)[[r["class_id"] for r in rs]]-1/8
            alpha[i,idx]=cho_solve(cho_factor(mat,check_finite=False),target,check_finite=False)
        checkpoint["alpha"]=alpha
    for key in (n for n in names[2:] if n!="kernel"):
        vec,bias=[],[]
        for held in hold:
            in_train=np.flatnonzero(~held)
            v,b=species_expert(x[key][in_train],x["mono"][in_train],[rows[i] for i in in_train])
            vec.append(v)
            bias.append(b)
        checkpoint[key+"_vec"]=np.stack(vec)
        checkpoint[key+"_bias"]=np.stack(bias)
    z=raw_scores(checkpoint,x,names,kernel)
    y=np.array([r["class_id"] for r in rows])
    w=sequence_weights(rows)
    _,j=np.nonzero(hold)
    calib=np.ones(len(names))
    for b in range(1,len(names)):
        calib[b]=temperature(z[:,:,b][hold],y[j],w[j]/(5-width))
    checkpoint["temps"]=calib
    checkpoint["names"]=np.array(names)
    return checkpoint,mean_branches(z,calib,hold),mean_branches(z,calib)


def fusion_weights(param):
    prior=.45*param[0].sigmoid()
    rest=param[1:-2].softmax(0)*(1-prior)
    return torch.cat([prior.reshape(1),rest]),param[-2].clamp(-.6,.6).exp(),param[-1].sigmoid()


def mix(branches,weights,inv_temp,geometric):
    arithmetic=branches.transpose(0,2,1)@weights
    log_pool=np.log(branches.clip(1e-30)).transpose(0,2,1)@weights
    return softmax(inv_temp*((1-geometric)*np.log(arithmetic.clip(1e-30))+geometric*log_pool),axis=1)


def train_fusion(oof,rows,max_epochs):
    y=torch.tensor([r["class_id"] for r in rows])
    branch=torch.from_numpy(oof)
    image=np.array([r["sample_weight"] for r in rows])
    by_class=np.bincount(y.numpy(),weights=image,minlength=8)
    w=torch.from_numpy(.5*sequence_weights(rows)+.5*image/(8*by_class[y.numpy()]))
    param=torch.zeros(oof.shape[1]+2,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([param],lr=.045)
    initial=fusion_weights(param)[0].detach().clone()
    for epoch in range(max_epochs+1):
        weights,inv_temp,geometric=fusion_weights(param)
        yield epoch,weights.detach().numpy().copy(),float(inv_temp.detach()),float(geometric.detach())
        if epoch==max_epochs: break
        combined=(branch.transpose(1,2)@weights).clamp_min(1e-30)
        log_pool=branch.clamp_min(1e-30).log().transpose(1,2)@weights
        logp=(inv_temp*((1-geometric)*combined.log()+geometric*log_pool)).log_softmax(1)
        loss=-w@logp[torch.arange(len(y)),y]+.025*(weights-initial).square().sum()+.02*param[-2].square()+.01*(geometric-.5).square()
        opt.zero_grad()
        loss.backward()
        opt.step()


def predict(x,ck):
    branches=mean_branches(raw_scores(ck,x,ck["names"].tolist()),ck["temps"])
    return mix(branches,ck["weights"],ck["inv_temp"],ck["geometric"])


def fit_width(x,rows):
    fold,_=c11.group_folds(rows,43)
    tr,dev=np.flatnonzero(fold!=0),np.flatnonzero(fold==0)
    rs=[rows[i] for i in tr]
    dev_rows=[rows[i] for i in dev]
    metric=gap.ParentMetrics(dev_rows)
    results={}
    for width in (2,4):
        ck,oof,_=fit_experts(take(x,tr),rs,43,width,KERNEL)
        unseen=mean_branches(raw_scores(ck,take(x,dev),KERNEL),ck["temps"])
        for names in (FULL,KERNEL):
            n=len(names)
            for _,w,t,g in train_fusion(oof[:,:n],rs,18): pass
            m=metric.get(mix(unseen[:,:n],w,t,g))[0]
            results[f"{width}_{n}"]=dict(width=width,names=names,metrics=m,objective=m[CE]+1-m["macro_f1"])
    chosen=min(results.values(),key=lambda r:r["objective"])
    return dict(width=chosen["width"],names=chosen["names"],development_images=len(metric.ids),development_locations=len({r["location"] for r in dev_rows}),
                candidates=results)


def load_split(pack,features,metadata,split):
    path=features/(split+".npz")
    if d.sha(path)!=path.with_suffix(".sha256").read_text().strip(): raise ValueError("C16 feature digest changed")
    with np.load(path) as f, np.load(pack/(split+".npz")) as old:
        if not np.array_equal(f["crop_ids"],[r["crop_id"] for r in metadata]): raise ValueError("Crop identity mismatch")
        return dict(prior=old["prior"],text=old["text"],visual=unit(old["visual"].astype(float)),
                    cls=unit(f["cls"].astype(float)),patch=unit(f["patch"].astype(float)),mono=f["mono"].astype(int))


def train_one(root,x,val,rows,valid,base_count,names,width,seed,binding):
    root.mkdir(parents=True,exist_ok=True)
    if (root/"fit.json").exists():
        rec=d.read_json(root/"fit.json")
        if rec["binding"]!=binding or any(d.sha(root/k)!=v for k,v in rec["files"].items()):
            raise ValueError("Use a fresh output directory")
        return
    model,oof,deploy=fit_experts(x,rows,seed,width,names)
    val_branches=mean_branches(raw_scores(model,val,names),model["temps"])
    train_metric,base_metric,val_metric=map(gap.ParentMetrics,(rows,rows[:base_count],valid))
    monitor=StopOnValidation(FLOOR)
    states,history=[],[]
    for epoch,w,t,g in train_fusion(oof,rows,50):
        train_p=mix(deploy,w,t,g)
        val_m=val_metric.get(mix(val_branches,w,t,g))[0]
        obs=monitor.observe(epoch,val_m)
        states.append((w,t,g))
        history.append(dict(epoch=epoch,train=train_metric.get(train_p)[0],train_original=base_metric.get(train_p[:base_count])[0],
                            val=val_m,train_new_heads_out_of_fold=train_metric.get(mix(oof,w,t,g))[0],**obs))
        if obs["reason"]: break
    chosen=monitor.selected()
    model["weights"],model["inv_temp"],model["geometric"]=states[chosen]
    probe.atomic_npz(root/"head.npz",**model)
    with np.load(root/"head.npz") as ck:
        for s,xx,metric in (("train",x,train_metric),("val",val,val_metric)):
            scores=predict(xx,ck)
            measured,pred=metric.get(scores)
            if max(abs(measured[k]-history[chosen][s][k]) for k in measured)>1e-9:
                raise ValueError("Restored score mismatch")
            if s=="val": probe.atomic_npz(root/"validation.npz",image_ids=metric.ids,labels=metric.truth,predicted=pred,crop_scores=scores)
    d.write_json(root/"history.json",history)
    files={k:d.sha(root/k) for k in ("head.npz","history.json","validation.npz")}
    d.write_json(root/"fit.json",dict(seed=seed,width=width,names=names,selected_epoch=chosen,stopped_epoch=history[-1]["epoch"],
                eligible=monitor.eligible_epoch is not None,stop_reason=history[-1]["reason"] or "epoch_limit",binding=binding,files=files))
    print(root.name,chosen,history[-1]["epoch"],history[chosen]["train"],history[chosen]["val"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","features","out"): ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    meta=d.read_json(a.pack/"rows.json")
    pack=d.read_json(a.pack/"pack.json")
    extract=d.read_json(a.features/"binding.json")
    if (extract["weights"]!=WEIGHT_SHA or extract["pack"]!=d.sha(a.pack/"pack.json")
        or any(d.sha(a.pack/k)!=v for k,v in pack["files"].items())): raise ValueError("Feature pack mismatch")
    rows=meta["train"]+meta["extra"]
    for k in ("image_id","crop_id","seq_id","location"):
        if {r[k] for r in rows}&{r[k] for r in meta["val"]}: raise ValueError("Cross-split overlap in "+k)
    tr,extra=[load_split(a.pack,a.features,meta[s],s) for s in ("train","extra")]
    x={k:np.concatenate((v,extra[k])) for k,v in tr.items()}
    a.out.mkdir(parents=True,exist_ok=True)
    binding=dict(pack=extract["pack"],code=d.sha(__file__),features={s:d.sha(a.features/(s+".npz")) for s in meta})
    select=a.out/"train_selection.json"
    if select.exists():
        info=d.read_json(select)
        if info["binding"]!=binding: raise ValueError("Training selection changed")
    else:
        info=dict(binding=binding,selection_data="train_only",full=fit_width(x,rows))
        d.write_json(select,info)
    val=load_split(a.pack,a.features,meta["val"],"val")
    selected=tuple(info["full"]["names"])
    for name,seed,names in (("C16_43",43,selected),("C16_no_v2_43",43,CONTROL),("C16_44",44,selected),("C16_45",45,selected)):
        train_one(a.out/name,x,val,rows,meta["val"],len(meta["train"]),names,info["full"]["width"],seed,binding)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=4): main()
