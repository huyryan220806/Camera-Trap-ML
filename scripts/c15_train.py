"""Train C15's camera-balanced kernel head on the verified DINOv3/BioCLIP feature pack."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from c09_species_heads import sequence_weights
from c14_loss_stop import CE, StopOnValidation
from c14_species import temperature, c11, gap, d, probe


FOLDS=5
L2=.035
SMOOTH=.025


def subset(features, indices):
    return {key:value[indices] for key,value in features.items()}


def camera_folds(base, extra, seed):
    _,groups=c11.group_folds(base,seed)
    fold={site:i for i,sites in enumerate(groups) for site in sites}
    for r in extra:
        site=r["location"]
        if site not in fold:
            key=f"{seed}:{site}".encode()
            fold[site]=int.from_bytes(hashlib.sha256(key).digest()[:4],"big")%FOLDS
    return np.array([fold[r["location"]] for r in base+extra])


def landmarks(rows, seed, per_class):
    rng=np.random.default_rng(seed)
    index=[]
    for cls in range(8):
        pool=[i for i,row in enumerate(rows) if row["class_id"]==cls]
        chosen={}
        for i in rng.permutation(pool):
            chosen.setdefault(rows[i]["location"],i)
            if len(chosen)==per_class:
                break
        if len(chosen)!=per_class:
            raise ValueError("Insufficient distinct camera sites for class landmarks")
        index.extend(chosen.values())
    return index


def similarity(x, head):
    blocks=[]
    for key in ("dino","visual"):
        cosine=x[key]@head[key].T
        blocks.append(np.exp(3*(np.clip(cosine,-1,1)-1)))
    return np.column_stack(blocks).astype(float)


def fit_basis(x,rows,seed,per_class):
    w=sequence_weights(rows)
    idx=landmarks(rows,seed,per_class)
    head={key:x[key][idx] for key in ("dino","visual")}
    z=similarity(x,head)
    head["mean"]=w@z
    centered=z-head["mean"]
    cov=(centered.T*w)@centered
    eig,vec=eigh(cov)
    head["basis"]=vec/np.sqrt(eig.clip(0)+.04*eig.mean()+1e-12)
    labels=np.array([r["class_id"] for r in rows])
    head["temp"]=np.asarray(temperature(x["text"],labels,w))
    return head,w,labels


def design(x,head):
    features=(similarity(x,head)-head["mean"])@head["basis"]
    features=np.column_stack((features,np.ones(len(features))))
    prior=.70*np.log(np.maximum(x["prior"],1e-30))+.30*x["text"]/head["temp"]
    return features,prior


def probability(z,prior,weight):
    return softmax(prior+z@weight,axis=1)


def predict_head(x,ck):
    score=np.zeros((len(x["prior"]),8))
    for i in range(FOLDS):
        head={key:ck[key][i] for key in ("visual","dino","mean","basis","temp")}
        z,prior=design(x,head)
        score+=softmax((prior+z@ck["weight"][i])/ck["calibration"][i],axis=1)
    return score/FOLDS


def train_one(a,metadata,packs,tag,seed,expanded,disjoint=False):
    root=a.out/tag
    root.mkdir(parents=True,exist_ok=True)
    source=d.sha(a.pack/"pack.json")
    implementation=d.sha(__file__)
    if (root/"fit.json").is_file():
        previous=d.read_json(root/"fit.json")
        if (previous["pack_sha256"]!=source or previous["code_sha256"]!=implementation
                or any(d.sha(root/k)!=v for k,v in previous["files"].items())):
            raise ValueError("Use a new run directory after changing inputs or code")
        return
    base=metadata["train"]
    extra=metadata["extra"] if expanded else []
    train_rows=base+extra
    train={k:np.concatenate([packs["train"][k],packs["extra"][k]]) for k in packs["train"]} if expanded else packs["train"]
    val=packs["val"]
    fold=camera_folds(base,extra,seed)
    metrics=gap.ParentMetrics(train_rows)
    original=gap.ParentMetrics(base)
    validation=gap.ParentMetrics(metadata["val"])
    baseline=validation.get(val["prior"])[0]
    monitor=StopOnValidation(baseline)
    heads,designs=[],[]
    masks=[fold==i if disjoint else fold!=i for i in range(FOLDS)]
    per_class=16
    if disjoint:
        per_class=min(8,min(len({train_rows[j]["location"] for j in np.flatnonzero(mask)
                                  if train_rows[j]["class_id"]==cls}) for mask in masks for cls in range(8)))
        if per_class==0:
            raise ValueError("A disjoint train fold is missing a species")
    for i in range(FOLDS):
        tr=np.flatnonzero(masks[i])
        rs=[train_rows[j] for j in tr]
        head,w,y=fit_basis(subset(train,tr),rs,seed*31+i,per_class)
        z,prior=design(train,head)
        val_z,val_prior=design(val,head)
        cal=np.flatnonzero(~masks[i])
        calibration_rows=[train_rows[j] for j in cal]
        designs.append((z,prior,val_z,val_prior,z[tr],prior[tr],w,y,
                        cal,np.array([r["class_id"] for r in calibration_rows]),sequence_weights(calibration_rows)))
        heads.append(head)
    weight=np.zeros((FOLDS,designs[0][0].shape[1],8))
    velocity=np.zeros_like(weight)
    history,states=[],{}
    for epoch in range(61):
        p_train=np.zeros((len(train_rows),8))
        p_val=np.zeros((len(metadata["val"]),8))
        temperatures=np.ones(FOLDS)
        for i,(z,prior,val_z,val_prior,x,offset,w,y,cal,cal_y,cal_w) in enumerate(designs):
            if epoch:
                error=probability(x,offset,weight[i])-SMOOTH/8
                error[np.arange(len(y)),y]-=1-SMOOTH
                grad=x.T@(w[:,None]*error)+L2*weight[i]
                velocity[i]=.65*velocity[i]+grad
                weight[i]-=.8*velocity[i]
            logits=prior+z@weight[i]
            if disjoint:
                temperatures[i]=temperature(logits[cal],cal_y,cal_w)
            p_train+=softmax(logits/temperatures[i],axis=1)/FOLDS
            p_val+=softmax((val_prior+val_z@weight[i])/temperatures[i],axis=1)/FOLDS
        m_val=validation.get(p_val)[0]
        trace=monitor.observe(epoch,m_val)
        history.append(dict(epoch=epoch,train=metrics.get(p_train)[0],
                            train_original=original.get(p_train[:len(base)])[0],val=m_val,**trace))
        states[epoch]=(weight.copy(),temperatures)
        if trace["reason"]: break
    chosen=monitor.selected()
    ck={k:np.stack([head[k] for head in heads]) for k in heads[0]}
    ck["weight"],ck["calibration"]=states[chosen]
    probe.atomic_npz(root/"head.npz",**ck)
    with np.load(root/"head.npz") as saved:
        for split,x,targets in (("train",train,metrics),("train_original",packs["train"],original),("val",val,validation)):
            scores=predict_head(x,saved)
            measured,labels=targets.get(scores)
            if any(abs(measured[k]-history[chosen][split][k])>1e-7 for k in measured):
                raise ValueError("Restored checkpoint differs from logged epoch")
            if split=="val":
                probe.atomic_npz(root/"validation.npz",crop_scores=scores,image_ids=targets.ids,
                                 labels=targets.truth,predicted=labels)
    d.write_json(root/"history.json",history)
    files={k:d.sha(root/k) for k in ("history.json","head.npz","validation.npz")}
    d.write_json(root/"fit.json",dict(tag=tag,seed=seed,expanded=expanded,disjoint=disjoint,landmarks_per_class=per_class,
                pack_sha256=source,code_sha256=implementation,
                files=files,head_sha256=files["head.npz"],selected_epoch=chosen,stopped_epoch=history[-1]["epoch"],
                best_loss_epoch=monitor.best_epoch,eligible=monitor.eligible_epoch is not None,
                stop_reason=history[-1]["reason"] or "epoch_limit",test_evaluated=False))
    print(tag,"selected",chosen,"stopped",history[-1]["epoch"],history[chosen]["val"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    receipt=d.read_json(a.pack/"pack.json")
    if any(d.sha(a.pack/k)!=v for k,v in receipt["files"].items()):
        raise ValueError("C15 feature pack has changed")
    rows=d.read_json(a.pack/"rows.json")
    packs={}
    if set(rows)!={"train","extra","val"}:
        raise ValueError("Unexpected split names")
    train=rows["train"]+rows["extra"]
    for key in ("image_id","crop_id","seq_id","location"):
        if {r[key] for r in train}&{r[key] for r in rows["val"]}:
            raise ValueError(f"Validation overlap in {key}")
    for key in ("image_id","crop_id","seq_id"):
        if {r[key] for r in rows["train"]}&{r[key] for r in rows["extra"]}:
            raise ValueError(f"Extension overlap in {key}")
    for split,rs in rows.items():
        with np.load(a.pack/(split+".npz")) as f: packs[split]=dict(f)
        if any(len(x)!=len(rs) or not np.isfinite(x).all() for x in packs[split].values()):
            raise ValueError("Nonfinite or incomplete features")
    for tag,seed,expanded,disjoint in (("C15_43",43,True,False),("C15R_43",43,True,True),
            ("C15_base_43",43,False,False),("C15_44",44,True,False),("C15_45",45,True,False),
            ("C15R_44",44,True,True),("C15R_45",45,True,True)):
        train_one(a,rows,packs,tag,seed,expanded,disjoint)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
