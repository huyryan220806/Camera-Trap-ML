"""Select a camera-prototype classifier using only internal train-camera folds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from c09_species_heads import sequence_weights, unit
from c14_loss_stop import CE
from c16_train import c11, d, gap, load_split, probe, temperature

VIEWS = ("dino", "visual", "cls", "patch")
NEIGHBORS = (4, 12, 24)
SHRINK = (0., .6)
CONFIGS = tuple((amount, k) for amount in SHRINK for k in NEIGHBORS)
EPOCHS = 40
CE_GAP_LIMIT = .10
KEYS = (CE, "accuracy", "macro_f1")


def read_features(base, split, rows):
    data = load_split(base/"pack", base/"features", rows, split)
    with np.load(base/"pack"/(split+".npz")) as arr:
        data["dino"] = arr["dino"]
    return {k: v.astype(np.float32) for k, v in data.items() if k in (*VIEWS, "prior", "text")}


def bank(x, rows, views=VIEWS):
    labels = np.array([r["class_id"] for r in rows])
    names, index = np.unique([r["location"] for r in rows], return_inverse=True)
    cells, inv = np.unique(index*8+labels, return_inverse=True)
    classes, sites = cells%8, cells//8
    # Each sequence has equal mass within its species-camera cell.
    weights = sequence_weights(rows)
    weights = (weights/np.bincount(inv, weights=weights)[inv]).astype(np.float32)
    model = {"classes": classes}
    for key in views:
        proto = np.zeros((len(cells), x[key].shape[1]), dtype=np.float32)
        np.add.at(proto, inv, weights[:, None]*x[key])
        center = proto.mean(0)
        means = np.stack([proto[classes==i].mean(0) for i in range(8)])
        residual = np.zeros((len(names),proto.shape[1]), dtype=np.float32)
        np.add.at(residual, sites, proto-means[classes])
        residual /= np.sqrt(np.bincount(sites))[:,None]
        # Estimate recurring camera directions from within-species deviations.
        gram = residual @ residual.T
        eigenvalues, left = eigh(gram, subset_by_index=(len(gram)-16,len(gram)-1))
        axes = residual.T @ (left / np.sqrt(np.maximum(eigenvalues,1.e-8)))
        model[key+"_proto"] = proto
        model[key+"_axes"] = axes
        model[key+"_center"] = center
    return model


def branch_logits(x, model, configs, views=VIEWS):
    output = {cfg: np.empty((len(x["text"]),2+len(views),8),dtype=np.float32) for cfg in configs}
    for values in output.values():
        values[:,0] = np.log(np.maximum(x["prior"],1e-30))
        values[:,1] = x["text"]
    for branch,key in enumerate(views,2):
        proto = model[key+"_proto"]-model[key+"_center"]
        query = x[key]-model[key+"_center"]
        axes = model[key+"_axes"]
        for amount in sorted({cfg[0] for cfg in configs}):
            p, q = proto, query
            if amount:
                p = p-amount*((p@axes)@axes.T)
                q = q-amount*((q@axes)@axes.T)
            sim = unit(q) @ unit(p).T
            ks = [k for a,k in configs if a==amount]
            for label in range(8):
                s = sim[:,model["classes"]==label]
                if s.shape[1] <= max(ks): raise ValueError("Insufficient camera prototypes")
                n = max(ks)+1
                top = np.sort(np.partition(s,-n,axis=1)[:,-n:],axis=1)[:,::-1]
                for k in ks:
                    output[(amount,k)][:,branch,label] = top[:,1:k+1].mean(1)
    return output


def logits_at(z, coef, temps, scale):
    return softmax(((z/temps[None,:,None])*coef[None,:,None]).sum(1)*scale,axis=-1)


def states(oof, rows, initial=(.25,.075,.15,.15,.1875,.1875)):
    y = np.array([r["class_id"] for r in rows])
    wt = sequence_weights(rows)
    temps = np.array([temperature(oof[:,i,:].astype(float),y,wt) for i in range(oof.shape[1])])
    z = torch.from_numpy(oof/temps[None,:,None])
    target = torch.from_numpy(y)
    w = torch.from_numpy(wt)
    start = torch.tensor(initial,dtype=torch.float64)
    u = torch.zeros(len(initial)+1,dtype=torch.float64,requires_grad=True)
    opt = torch.optim.Adam([u],lr=.025)
    results=[]
    for epoch in range(EPOCHS+1):
        coef = (start.log()+u[:-1]).softmax(0)
        scale = u[-1].clamp(-.6,.6).exp()
        results.append((coef.detach().numpy().copy(),float(scale.detach())))
        if epoch == EPOCHS: break
        lp = (torch.einsum("nbc,b->nc",z,coef)*scale).log_softmax(1)
        loss = -w@lp[torch.arange(len(y)),target]+.22*(coef-start).square().sum()+.03*u[-1].square()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return temps, results


def distances(train, val):
    return [abs(train[k]-val[k])*s for k,s in zip(KEYS,(1,100,100),strict=True)]


def passes(gaps, ce=CE_GAP_LIMIT):
    return bool(np.all(np.array(gaps) <= np.array([ce,1.,1.])+1.e-12))


def train_objective(inside, outside):
    loss_gap, acc_gap, f1_gap = distances(inside,outside)
    return (outside[CE] + 1-outside["macro_f1"] +
            max(0.,loss_gap-CE_GAP_LIMIT) + (max(0.,acc_gap-1)+max(0.,f1_gap-1))/100)


def predict(x, checkpoint):
    cfg=(float(checkpoint["shrink"]),int(checkpoint["neighbors"]))
    views=tuple(checkpoint["views"].tolist()) if "views" in checkpoint else VIEWS
    z=branch_logits(x,checkpoint,[cfg],views)[cfg]
    return logits_at(z,checkpoint["coef"],checkpoint["temps"],float(checkpoint["scale"]))


def experiment(base, out, seed, sig=None):
    pack = base/"pack"
    manifest = d.read_json(pack/"pack.json")
    if (d.read_json(base/"features/binding.json")["pack"]!=d.sha(pack/"pack.json") or
            any(d.sha(pack/k)!=v for k,v in manifest["files"].items())): raise ValueError("Pack digest mismatch")
    meta = d.read_json(pack/"rows.json")
    rows = meta["train"] + meta["extra"]
    for key in ("location","seq_id","image_id","crop_id"):
        if {r[key] for r in rows} & {r[key] for r in meta["val"]}: raise ValueError("Overlapping splits")
    available=(*VIEWS,"sig") if sig else VIEWS
    def read(s):
        values=read_features(base,s,meta[s])
        if sig:
            from c18_siglip_views import WEIGHTS
            binding=d.read_json(sig/"binding.json")
            path=sig/(s+".npz")
            if (binding["pack"]!=d.sha(pack/"pack.json") or binding["weights"]!=WEIGHTS
                or d.sha(path)!=path.with_suffix(".sha256").read_text()): raise ValueError("SigLIP feature binding mismatch")
            with np.load(path) as f:
                if not np.array_equal(f["ids"],[r["crop_id"] for r in meta[s]]): raise ValueError("SigLIP crop mismatch")
                values["sig"]=f["visual"]
        return values
    a,b = [read(s) for s in ("train","extra")]
    x = {k:np.concatenate((a[k],b[k])) for k in a}
    folds,_ = c11.group_folds(rows,seed)
    oof = {cfg: np.empty((len(rows),2+len(available),8),dtype=np.float32) for cfg in CONFIGS}
    for fold in range(5):
        keep, held = np.flatnonzero(folds!=fold), np.flatnonzero(folds==fold)
        sub = bank({k:v[keep] for k,v in x.items()},[rows[i] for i in keep],available)
        scores = branch_logits({k:v[held] for k,v in x.items()},sub,CONFIGS,available)
        for cfg in CONFIGS: oof[cfg][held]=scores[cfg]
    model = bank(x,rows,available)
    full = branch_logits(x,model,CONFIGS,available)
    metric = gap.ParentMetrics(rows)
    best = None
    trials = []
    recipes=[(VIEWS,(.25,.075,.15,.15,.1875,.1875))]
    if sig:
        recipes.extend([(available,(.20,.06,.12,.12,.15,.15,.20)),
                        (("dino","visual","sig"),(.25,.075,.225,.225,.225))])
    for views,initial in recipes:
        columns=[0,1]+[2+available.index(key) for key in views]
        for cfg in CONFIGS:
            local=np.ascontiguousarray(oof[cfg][:,columns,:])
            deployed=np.ascontiguousarray(full[cfg][:,columns,:])
            temps, params = states(local,rows,initial)
            objectives=[]
            for coef,scale in params:
                seen = metric.get(logits_at(deployed,coef,temps,scale))[0]
                held = metric.get(logits_at(local,coef,temps,scale))[0]
                objectives.append(train_objective(seen,held))
            criterion = float(np.mean(objectives[1:]))
            epoch = 1+int(np.argmin(objectives[1:]))
            trials.append(dict(views=list(views),shrink=cfg[0],neighbors=cfg[1],objective=criterion,epoch=epoch,curve=objectives))
            if best is None or criterion<best[0]:
                best=(criterion,cfg,temps,params,epoch,views,deployed)
    _,cfg,temps,params,epoch,views,deployed=best
    out.mkdir(parents=True,exist_ok=True)
    d.write_json(out/"train_selection.json",dict(seed=seed,views=views,shrink=cfg[0],neighbors=cfg[1],epoch=epoch,candidates=trials))
    coef,scale=params[epoch]
    chosen_model={k:v for k,v in model.items() if k=="classes" or k.split("_",1)[0] in views}
    probe.atomic_npz(out/"head.npz",**chosen_model,views=np.asarray(views),shrink=cfg[0],neighbors=cfg[1],coef=coef,scale=scale,temps=temps)
    # The independent validation labels never participate in configuration, epoch or fusion fitting.
    val=read("val")
    vmetric=gap.ParentMetrics(meta["val"])
    v=branch_logits(val,model,[cfg],views)[cfg]
    history=[]
    original=gap.ParentMetrics(meta["train"])
    for t,(coef,scale) in enumerate(params):
        tr=logits_at(deployed,coef,temps,scale)
        va=logits_at(v,coef,temps,scale)
        trm,vm=metric.get(tr)[0],vmetric.get(va)[0]
        diff=distances(trm,vm)
        history.append(dict(epoch=t,train=trm,val=vm,train_original=original.get(tr[:len(meta["train"])])[0],
                       gaps=diff,within_010=passes(diff)))
    with np.load(out/"head.npz") as head:
        for key,features,measure in (("train",x,metric),("val",val,vmetric)):
            prediction=predict(features,head)
            m,labels=measure.get(prediction)
            if max(abs(v-history[epoch][key][k]) for k,v in m.items())>1e-9:
                raise ValueError("Reloaded metrics disagree")
            if key=="val": probe.atomic_npz(out/"validation.npz",crop_scores=prediction,image_ids=measure.ids,labels=measure.truth,predicted=labels)
    d.write_json(out/"history.json",history)
    d.write_json(out/"fit.json",dict(seed=seed,epoch=epoch,updates=EPOCHS,pack=d.sha(pack/"pack.json"),code=d.sha(__file__),
            features={s:d.sha(base/"features"/(s+".npz")) for s in ("train","extra","val")},
            sig_features={s:d.sha(sig/(s+".npz")) for s in ("train","extra","val")} if sig else {},
            files={n:d.sha(out/n) for n in ("head.npz","history.json","train_selection.json","validation.npz")}))
    print(seed,cfg,epoch,history[epoch]["val"],history[epoch]["gaps"],"passed",sum(r["within_010"] for r in history[1:]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("outputs/c16/expanded"))
    p.add_argument("--out",type=Path,default=Path("outputs/c18/ce010/camera"))
    p.add_argument("--seeds",type=int,nargs="+",default=[43,44,45])
    p.add_argument("--sig",type=Path,help="Add the pinned SigLIP feature cache to the train-only comparison")
    args=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        for seed in args.seeds:
            experiment(args.data,args.out/f"C18_{seed}",seed,args.sig)
