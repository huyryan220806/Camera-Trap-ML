"""Train a small strongly regularized fusion of fixed species scores."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from c18_camera import bank, branch_logits, c11, d, distances, gap, passes, probe, sequence_weights, temperature, train_objective
from c18_siglip_views import WEIGHTS

CFG = (0.,24)
TEXT_SHARES = (.15,.35,.55,.75)
SIG_SHARES = (0.,.15,.30)
EPOCHS = 40


def load(base,sig,name,rows):
    path=sig/(name+".npz")
    if d.sha(path)!=path.with_suffix(".sha256").read_text(): raise ValueError("Changed image features")
    with np.load(path) as z,np.load(base/"pack"/(name+".npz")) as a:
        if not np.array_equal(z["ids"],[r["crop_id"] for r in rows]): raise ValueError("Crop order changed")
        return dict(prior=a["prior"],text=a["text"],sig=z["visual"])


def branches(x,head):
    z=branch_logits(x,head,[CFG],("sig",))[CFG].astype(float)
    return z-z.mean(axis=2,keepdims=True)


def fixed_score(z,temps,text_share,sig_share):
    weights=np.array([(1-sig_share)*(1-text_share),(1-sig_share)*text_share,sig_share])
    combined=np.einsum("nvc,v->nc",z,weights/temps)
    return combined


def path_states(z,y,weights):
    log_scale=0.
    bias=np.zeros(8)
    for epoch in range(EPOCHS+1):
        yield epoch,np.exp(log_scale),bias.copy()
        if epoch==EPOCHS: break
        scores=np.exp(log_scale)*z
        error=softmax(scores+bias,axis=1)
        error[np.arange(len(y)),y]-=1.
        error*=weights[:,None]
        grad_scale=(error*scores).sum()+.12*log_scale
        grad_bias=error.sum(0)+.3*bias
        log_scale=float(np.clip(log_scale-.22*grad_scale,-.55,.55))
        bias-=.22*grad_bias


def fit_temperatures(z,y,w):
    return np.array([temperature(z[:,i],y,w) for i in range(3)])


def predict(x,head):
    features=branches(x,head)
    z=fixed_score(features,head["temps"],head["text_share"],head["sig_share"])
    return softmax(float(head["scale"])*z+head["bias"],axis=1)


def run(args,seed):
    base=args.data
    pack=base/"pack"
    manifest=d.read_json(pack/"pack.json")
    sigbind=d.read_json(args.sig/"binding.json")
    if (sigbind["pack"]!=d.sha(pack/"pack.json") or sigbind["weights"]!=WEIGHTS or
        any(d.sha(pack/k)!=v for k,v in manifest["files"].items())): raise ValueError("Input digest mismatch")
    meta=d.read_json(pack/"rows.json")
    rows=meta["train"]+meta["extra"]
    if any({r[k] for r in rows} & {r[k] for r in meta["val"]} for k in ("image_id","seq_id","location","crop_id")):
        raise ValueError("Split overlap")
    a,b=[load(base,args.sig,s,meta[s]) for s in ("train","extra")]
    x={k:np.concatenate((a[k],b[k])) for k in a}
    fold,_=c11.group_folds(rows,seed)
    all_y=np.array([r["class_id"] for r in rows])
    candidates={(t,s):[] for t in TEXT_SHARES for s in SIG_SHARES}
    scores_oof=np.empty((len(rows),3,8))
    for k in range(5):
        keep,hold=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        train=[rows[i] for i in keep]
        dev=[rows[i] for i in hold]
        tr={n:v[keep] for n,v in x.items()}
        head=bank(tr,train,("sig",))
        raw_ho=branches({n:v[hold] for n,v in x.items()},head)
        scores_oof[hold]=raw_ho
        if k>=3: continue
        raw_tr=branches(tr,head)
        wt=sequence_weights(train)
        temps=fit_temperatures(raw_tr,all_y[keep],wt)
        metrics=[gap.ParentMetrics(r) for r in (train,dev)]
        for (t,s),objectives in candidates.items():
            ztr=fixed_score(raw_tr,temps,t,s)
            zho=fixed_score(raw_ho,temps,t,s)
            epoch_scores=[]
            for epoch,scale,bias in path_states(ztr,all_y[keep],wt):
                seen=metrics[0].get(softmax(scale*ztr+bias,axis=1))[0]
                held=metrics[1].get(softmax(scale*zho+bias,axis=1))[0]
                epoch_scores.append(train_objective(seen,held))
            objectives.append(epoch_scores)
    curves={cfg:np.mean(vals,axis=0) for cfg,vals in candidates.items()}
    t,s=min(curves,key=lambda cfg:curves[cfg][1:].mean())
    epoch=1+int(np.argmin(curves[(t,s)][1:]))
    dest=args.out/f"C18_{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    selection=dict(epoch=epoch,text_share=t,sig_share=s,curves=[dict(text_share=i,sig_share=j,curve=v.tolist()) for (i,j),v in curves.items()])
    d.write_json(dest/"selection.json",selection)
    model=bank(x,rows,("sig",))
    temps=fit_temperatures(scores_oof,all_y,sequence_weights(rows))
    fit_z=fixed_score(scores_oof,temps,t,s)
    params=list(path_states(fit_z,all_y,sequence_weights(rows)))
    _,scale,bias=params[epoch]
    probe.atomic_npz(dest/"head.npz",**model,temps=temps,text_share=t,sig_share=s,scale=scale,bias=bias)
    val=load(base,args.sig,"val",meta["val"])
    tr_z=fixed_score(branches(x,model),temps,t,s)
    va_z=fixed_score(branches(val,model),temps,t,s)
    tr_metric,org_metric,va_metric=map(gap.ParentMetrics,(rows,meta["train"],meta["val"]))
    history=[]
    for idx,scale,bias in params:
        tr=softmax(scale*tr_z+bias,axis=1)
        tm=tr_metric.get(tr)[0]
        vm=va_metric.get(softmax(scale*va_z+bias,axis=1))[0]
        diff=distances(tm,vm)
        history.append(dict(epoch=idx,train=tm,val=vm,train_original=org_metric.get(tr[:len(meta["train"])])[0],
                            gaps=diff,within_010=passes(diff)))
    with np.load(dest/"head.npz") as ck:
        for key,xx,metric in (("train",x,tr_metric),("val",val,va_metric)):
            p=predict(xx,ck)
            m,pred=metric.get(p)
            if max(abs(history[epoch][key][k]-v) for k,v in m.items())>1.e-9: raise ValueError("Replay mismatch")
            if key=="val": probe.atomic_npz(dest/"validation.npz",crop_scores=p,image_ids=metric.ids,predicted=pred,labels=metric.truth)
    d.write_json(dest/"history.json",history)
    d.write_json(dest/"fit.json",dict(seed=seed,epoch=epoch,pack=d.sha(pack/"pack.json"),
          code=d.sha(__file__),bank_code=d.sha(Path(__file__).with_name("c18_camera.py")),sig_digest=d.sha(args.sig/"binding.json"),
          files={k:d.sha(dest/k) for k in ("history.json","validation.npz","head.npz","selection.json")}))
    print(seed,t,s,epoch,history[epoch]["val"],history[epoch]["gaps"],sum(r["within_010"] for r in history[1:]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("outputs/c16/expanded"))
    p.add_argument("--sig",type=Path,default=Path("outputs/c18/sig_features"))
    p.add_argument("--out",type=Path,default=Path("outputs/c18/ce010/fusion"))
    p.add_argument("--seeds",type=int,nargs="+",default=[43,44,45])
    args=p.parse_args()
    with threadpool_limits(limits=4):
        for seed in args.seeds: run(args,seed)
