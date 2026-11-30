"""Train deer specialists with site-disjoint folds and replay all eight species on the locked validation."""
import hashlib

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from c19_balanced import SequenceGroups
from c20_visual_residual import FEATURES, PACK, PARENT, ROOT, c16_train
from c21_context_gap import EPOCHS, KEYS, c11, d, gap, measurement, probe, sequence_weights
from c22_training_images import DATA, OUT


REPORT = ROOT/"reports/colab/C22"
SEED = 43
PAIR = (0,2)
SHARE = .65


def embedding(x):
    return np.ascontiguousarray(np.column_stack([c16_train.unit(x[k].astype(np.float32))
                                                 for k in ("cls","patch","visual")])/np.sqrt(np.float32(3)))


def get_original(meta,split,head):
    features=c16_train.load_split(PACK,FEATURES,meta[split],split)
    return embedding(features),c16_train.predict(features,head)


def design(x,center):
    return 8*c16_train.unit(x-center)


def fit_path(x,labels,rows,device):
    w=sequence_weights(rows)
    w=np.asarray(w/w.sum(),dtype=np.float32)
    center=np.average(x,axis=0,weights=w)
    z=torch.from_numpy(design(x,center)).to(device)
    target=torch.as_tensor(labels,device=device,dtype=torch.float32)
    weights=torch.from_numpy(w).to(device)
    theta=torch.zeros(z.shape[1]+1,device=device,requires_grad=True)
    opt=torch.optim.Adam([theta],lr=.018)
    path=[]
    for _ in range(EPOCHS):
        margins=z@theta[:-1]+theta[-1]
        loss=torch.nn.functional.binary_cross_entropy_with_logits(margins,target,weight=weights,reduction="sum")
        loss=loss+.003*theta[:-1].square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        path.append(theta.detach().cpu().numpy().copy())
    return center,np.stack(path)


def conditionals(x,center,path):
    return expit(design(x,center) @ path[:,:-1].T + path[:,-1])


def refine(p,q):
    # Preserve the total deer score. Apply the specialist only when a deer class leads.
    a,b=PAIR
    active=np.isin(p.argmax(1),PAIR)
    mass=p[active,a]+p[active,b]
    out=p.copy()
    out[active,b]=(1-SHARE)*p[active,b]+SHARE*mass*q[active]
    out[active,a]=mass-out[active,b]
    return out


def pick_model(x,rows,folds,include,device):
    y=np.asarray([r["class_id"] for r in rows])
    use=include & np.isin(y,PAIR)
    oof=np.full((len(y),EPOCHS),np.nan)
    centers,paths=[],[]
    for f in range(5):
        tr,held=use & (folds!=f),use & (folds==f)
        ids=np.flatnonzero(tr)
        if len(set(y[ids]))!=2 or not held.any():
            raise ValueError("Insufficient deer sites for a training fold")
        center,path=fit_path(x[tr],y[tr]==PAIR[1],[rows[i] for i in ids],device)
        oof[held]=conditionals(x[held],center,path)
        centers.append(center)
        paths.append(path)
    if not np.isfinite(oof[use]).all():
        raise ValueError("Missing camera-held predictions")
    subset=[r for r,keep in zip(rows,use) if keep]
    _,image,counts=np.unique([r["image_id"] for r in subset],return_inverse=True,return_counts=True)
    q=np.zeros((len(counts),EPOCHS))
    np.add.at(q,image,oof[use]/counts[image,None])
    truth=np.zeros(len(counts),dtype=int)
    truth[image]=y[use]==PAIR[1]
    # Binary class-balanced loss on independent cameras picks a step. No C16 scores enter selection.
    losses=(-.5*(np.log(q[truth==1].clip(1e-7,1)).mean(0)+np.log((1-q[truth==0]).clip(1e-7,1)).mean(0)))
    ep=int(losses.argmin())+1
    return np.stack(centers),np.stack(paths),dict(epoch=ep,held_balanced_ce=losses.tolist(),images=len(truth),
        held_accuracy=float(((q[:,ep-1]>=.5)==truth).mean()),sites=len({r["location"] for r in subset}))


def averaged(x,centers,paths):
    return np.mean([conditionals(x,c,t) for c,t in zip(centers,paths,strict=True)],axis=0)


def recall_by_class(metric,probabilities):
    pred=metric.get(probabilities)[1]
    n=np.bincount(metric.truth,minlength=8)
    correct=np.bincount(metric.truth[pred==metric.truth],minlength=8)
    return dict(images=n.tolist(),correct=correct.tolist(),recall=(correct/n).tolist())


def c13_scores(new,support):
    def prior(split):
        with np.load(PACK/(split+".npz")) as f:
            return f["prior"]
    shards=OUT/"features"/d.sha(ROOT/"scripts/c22_features.py")[:12]
    blocks=[prior("train"),prior("extra")]
    ids=[]
    for path in sorted(shards.glob("base_*.npz"),key=lambda f:int(f.stem.split("_")[-1])):
        receipt=d.read_json(path.with_suffix(".json"))
        if receipt["digest"]!=d.sha(path) or receipt["binding"]["rows"]!=support["rows"] or receipt["binding"]["pack"]!=support["pack"]:
            raise ValueError("C13 secondary baseline shard changed")
        ids.extend(receipt["binding"]["ids"])
        with np.load(path) as archive:
            blocks.append(archive["prior"])
    np.testing.assert_array_equal(ids,[r["crop_id"] for r in new])
    return np.vstack(blocks),prior("val")


def run():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    pack=d.read_json(PACK/"pack.json")
    fit=d.read_json(PARENT/"fit.json")
    support=d.read_json(OUT/"support_features.json")
    if (support["pack"]!=d.sha(PACK/"pack.json") or support["parent"]!=fit["files"]["head.npz"]
            or support["sha256"]!=d.sha(OUT/"support_features.npz") or support["rows"]!=d.sha(DATA/"rows.json")
            or pack["parent_pack"]!=fit["binding"]["pack"] or any(d.sha(PACK/k)!=v for k,v in pack["files"].items())
            or any(d.sha(PARENT/k)!=v for k,v in fit["files"].items())
            or d.read_json(FEATURES/"binding.json")["pack"]!=support["pack"]):
        raise ValueError("Input binding mismatch")
    meta=d.read_json(PACK/"rows.json")
    original=meta["train"]+meta["extra"]
    valid=meta["val"]
    new=d.read_json(DATA/"rows.json")
    all_rows=original+new
    for k in ("image_id","crop_id","seq_id","location"):
        if {r[k] for r in all_rows} & {r[k] for r in valid}:
            raise ValueError(f"Train/validation overlap: {k}")
        if k!="location" and {r[k] for r in new} & {r[k] for r in original}:
            raise ValueError(f"Repeat training example: {k}")
    with np.load(PARENT/"head.npz") as head:
        a,b=[get_original(meta,s,head) for s in ("train","extra")]
    with np.load(OUT/"support_features.npz") as ext:
        np.testing.assert_array_equal(ext["ids"],[r["crop_id"] for r in new])
        x=np.vstack((a[0],b[0],embedding(ext)))
        base=np.vstack((a[1],b[1],ext["base"]))
    original_folds,_=c11.group_folds(original,SEED)
    mapping={r["location"]:int(f) for r,f in zip(original,original_folds)}
    for site in sorted({r["location"] for r in new}-mapping.keys()):
        mapping[site]=int.from_bytes(hashlib.sha256(("43|"+site).encode()).digest()[:4],"big")%5
    folds=np.array([mapping[r["location"]] for r in all_rows])
    old_mask=np.arange(len(all_rows))<len(original)
    device="cuda" if torch.cuda.is_available() else "cpu"
    models={}
    for name,mask in (("control",old_mask),("expanded",np.ones(len(all_rows),dtype=bool)),("independent",~old_mask)):
        centers,paths,selection=pick_model(x,all_rows,folds,mask,device)
        models[name]=(centers,paths,selection)
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        d.write_json(folder/"train_selection.json",selection)
        probe.atomic_npz(folder/"head.npz",centers=centers,heads=paths[:,selection["epoch"]-1],share=SHARE,
                         parent_sha=support["parent"],epoch=selection["epoch"])
        print("Locked",name,selection["epoch"],selection["images"],flush=True)
    with np.load(PARENT/"head.npz") as head, np.load(PARENT/"validation.npz") as saved:
        xv,vb=get_original(meta,"val",head)
        np.testing.assert_allclose(saved["crop_scores"],vb,rtol=0,atol=1e-10)
    ov,om,am=gap.ParentMetrics(valid),gap.ParentMetrics(original),gap.ParentMetrics(all_rows)
    train_pool,val_pool=SequenceGroups(all_rows),SequenceGroups(valid)
    def metrics(p,v):
        rec=measurement(am,ov,p,v)
        rec["original"]=measurement(om,ov,p[:len(original)],v)
        return rec
    baseline={"single":metrics(base,vb),"sequence":metrics(train_pool.pool(base),val_pool.pool(vb))}
    artifact=dict(primary="expanded",weights=SHARE,baseline=baseline,runs={},sites=mapping,
                  support_images=len(new),support_sites=len({r["location"] for r in new}),support_binding=support,
                  fixed_original_images=len(om.ids),expanded_images=len(am.ids),code=d.sha(__file__),
                  original_recall=recall_by_class(om,base[:len(original)]),validation_recall=recall_by_class(ov,vb))
    # Apply the same expanded specialist to the C13 sequence baseline, which had the smallest C21 gaps.
    c13_train,c13_val=c13_scores(new,support)
    artifact["baseline_c13"]={"single":metrics(c13_train,c13_val),"sequence":metrics(train_pool.pool(c13_train),val_pool.pool(c13_val))}
    models["C13_expanded"]=models["expanded"]
    for name,(centers,paths,selection) in models.items():
        secondary=name=="C13_expanded"
        anchor,anchor_val=(c13_train,c13_val) if secondary else (base,vb)
        qt,qv=averaged(x,centers,paths),averaged(xv,centers,paths)
        history={"single":[],"sequence":[]}
        for step in range(EPOCHS):
            p,v=refine(anchor,qt[:,step]),refine(anchor_val,qv[:,step])
            for mode,train_p,val_p in (("single",p,v),("sequence",train_pool.pool(p),val_pool.pool(v))):
                history[mode].append(metrics(train_p,val_p))
        ep=selection["epoch"]
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        head_path=OUT/("expanded" if secondary else name)/"head.npz"
        with np.load(head_path) as ck:
            np.testing.assert_equal(float(ck["share"]),SHARE)
            p=refine(anchor,averaged(x,ck["centers"],ck["heads"][:,None,:])[:,0])
            v=refine(anchor_val,averaged(xv,ck["centers"],ck["heads"][:,None,:])[:,0])
        comparisons={}
        for mode,train_p,val_p,ref in (("single",p,v,anchor_val),("sequence",train_pool.pool(p),val_pool.pool(v),val_pool.pool(anchor_val))):
            val_metrics,pred=ov.get(val_p)
            restored=metrics(train_p,val_p)
            for s in ("train","val"):
                for k in KEYS:
                    np.testing.assert_allclose(restored[s][k],history[mode][ep-1][s][k],atol=1e-6,rtol=0)
            np.testing.assert_allclose(val_p.sum(1),1,atol=1e-7)
            if val_p.min() < -1e-10:
                raise ValueError("Negative species score")
            base_pred=ov.get(ref)[1]
            file=folder/(mode+"_validation.npz")
            probe.atomic_npz(file,image_ids=ov.ids,labels=ov.truth,predicted=pred,crop_scores=val_p)
            comparisons[mode]=dict(fixed=int(np.sum((pred==ov.truth)&(base_pred!=ov.truth))),
                 regressed=int(np.sum((pred!=ov.truth)&(base_pred==ov.truth))),sha256=d.sha(file))
            rec=history[mode][ep-1]
            print(name,mode,val_metrics["correct"],rec["gaps"],sum(r["passes"] for r in history[mode]),flush=True)
        artifact["runs"][name]=dict(epoch=ep,history=history,comparisons=comparisons,
             head=d.sha(head_path),selection=selection,anchor="C13" if secondary else "C16")
    d.write_json(REPORT/"metrics.json",artifact)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        run()
