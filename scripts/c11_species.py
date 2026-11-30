"""Train and verify the C11 eight-view camera-trap classifiers."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c08_gap as gap
import c10_views as pad
import c11_views as aux
from c08_early_stop import PatienceReached
from c08_gap import d, mv, probe
from c08_views import BATCH, FourViews
from c10_species import six_view

CE = "image_balanced_crop_ce"
BASE = "a1385b985b4897bff30dbb39139b07400d94c04f6f298e5609e6896729af942d"
SEEDS = (43,44,45)
FOLDS = 5
L2 = .03


def prepare(original, padded, extra, head):
    features, native = original
    x, raw = extra
    cls, patches = np.split(x.mean(axis=1,dtype=float),2,axis=-1)
    blocks = [np.concatenate((features,padded[0]),axis=1).mean(axis=1,dtype=float),cls,patches]
    normalized = [b * np.sqrt(b.shape[1]/len(blocks)) / np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12) for b in blocks]
    design = np.column_stack([*normalized,np.ones(len(features))])
    c10 = six_view((features,padded[0],softmax(padded[1].astype(float),axis=-1).mean(1)),head,head["six_view_theta"])
    c11a = .5*c10 + .25*softmax(native.astype(float),axis=-1).mean(1) + .25*softmax(raw.astype(float),axis=-1).mean(1)
    return design,c11a,c10


def group_folds(rows,seed):
    parents = list({r["image_id"]:r for r in rows}.values())
    groups = np.array([r["location"] for r in parents])
    y = np.array([r["class_id"] for r in parents])
    sites = np.array([r["location"] for r in rows])
    held = np.full(len(rows),-1)
    kept = []
    for k, (_, idx) in enumerate(StratifiedGroupKFold(FOLDS,shuffle=True,random_state=seed).split(y,y,groups)):
        locations = np.unique(groups[idx])
        mask = np.isin(sites, locations)
        if (held[mask]!=-1).any():
            raise ValueError("Locations overlap")
        held[mask] = k
        kept.append(locations.tolist())
    if (held<0).any():
        raise ValueError("Incomplete head cross-fit")
    return held,kept


def mix(anchor, logits, temp):
    return .75*anchor + .25*softmax(logits/temp,axis=-1)


def fit_heads(data,rows,seed,observe=None):
    # One L-BFGS step updates all five heads. Each gradient has zero weight on its held-out sites.
    x,anchor,_ = data["train"]
    n,width = x.shape
    y = np.array([r["class_id"] for r in rows["train"]])
    weight = np.array([r["sample_weight"] for r in rows["train"]])
    weight /= weight.sum()
    held,sites = group_folds(rows["train"],seed)
    train_w = weight[:,None] * (held[:,None]!=np.arange(FOLDS))
    train_w /= train_w.sum(0)*FOLDS
    train_ids, fold_ids = np.arange(n)[:,None],np.arange(FOLDS)[None,:]
    truth = y[:,None]
    reg = L2/FOLDS
    metric = {s:gap.ParentMetrics(rs) for s,rs in rows.items()}

    def objective(flat):
        matrix = flat.reshape(width,-1)
        logits = (x@matrix).reshape(n,FOLDS,8)
        normalizer = logsumexp(logits,axis=2)
        loss = np.sum(train_w*(normalizer-logits[train_ids,fold_ids,truth]))
        p = np.exp(logits-normalizer[:,:,None])
        p[train_ids,fold_ids,truth] -= 1
        grad = x.T @ (p*train_w[:,:,None]).reshape(n,-1)
        grad[:-1] += reg*matrix[:-1]
        return loss+.5*reg*np.sum(matrix[:-1]**2),grad.ravel()

    history = []
    ema = np.zeros((width,FOLDS*8))
    best = None
    best_ce = np.inf
    best_step = 0

    def record(flat):
        nonlocal best,best_ce,best_step
        ema[:] = .75*ema + .25*flat.reshape(ema.shape)
        oof = (x@ema).reshape(n,FOLDS,8)[np.arange(n),held]
        def score(log_t):
            z = oof/np.exp(log_t)
            return float(weight @ (logsumexp(z,axis=1)-z[np.arange(n),y]))
        result = minimize_scalar(score,method="bounded",bounds=(np.log(.6),np.log(1.6)))
        if not result.success:
            raise RuntimeError("OOF temperature fit failed")
        temp = float(np.exp(result.x))
        oof_probs = mix(anchor,oof,temp)
        loss = float(-weight @ np.log(oof_probs[np.arange(n),y].clip(1e-300)))
        deploy = ema.reshape(width,FOLDS,8).mean(1)
        step = len(history)+1
        if observe is not None:
            observe(step,deploy,temp,-np.log(oof_probs[np.arange(n),y].clip(1e-300)))
        entry = dict(iteration=step,head_oof_ensemble_ce=loss,temperature=temp)
        for s,(features,prior,_) in data.items():
            entry[s] = metric[s].get(mix(prior,features@deploy,temp))[0]
        history.append(entry)
        if loss < best_ce-1e-6:
            best_step,best_ce,best = step,loss,dict(linear=deploy.copy(),linear_temperature=np.array(temp))
        elif step-best_step>=5:
            raise PatienceReached

    try:
        result = minimize(objective,np.zeros(ema.size),jac=True,method="L-BFGS-B",callback=record,
                          options=dict(maxiter=40,ftol=1e-10,gtol=1e-6))
        if not result.success and result.nit!=40:
            raise RuntimeError(result.message)
        reason = "limit" if result.nit==40 else "optimizer_converged"
    except PatienceReached:
        reason = "head_oof_patience"
    if best is None:
        raise ValueError("No accepted head step")
    return best, history, dict(selected_step=best_step,stopped_step=len(history),stop_reason=reason,held_locations=sites)


def probabilities(x, anchor, head):
    return mix(anchor,x@head["linear"],float(head["linear_temperature"])) if "linear" in head else anchor


def tail_range(history):
    return {k:float(np.ptp([v["val"][k] for v in history[-5:]])) for k in ("accuracy","macro_f1")}


def fit(args):
    rows,cmap,_ = d.load_data(args.kit)
    if d.sha(args.baseline/"head.npz")!=BASE:
        raise ValueError("Expected C10 step 12")
    paths = (args.original,args.padded,args.extra)
    four,two,new = [d.read_json(p/"binding.json") for p in paths]
    meta = d.read_json(args.baseline/"fit.json")
    if (any(c["dataset"]!=d.sha(args.kit/"data/dataset.json") or c["class_map"]!=cmap for c in (four,two,new))
            or four["model"]!=mv.CHECKPOINT_SHA or two["model"]!=mv.CHECKPOINT_SHA or new["model"]!=aux.C06_SHA
            or four["views"]!=[list(v) for v in mv.VIEWS] or two["source"]!=d.sha(pad.__file__)
            or new["source"]!=d.sha(aux.__file__) or meta["head_sha256"]!=BASE):
        raise ValueError("C11 feature contracts do not match")
    binding = dict(source=d.sha(__file__),baseline=BASE,features=[four,two,new],seeds=list(SEEDS))
    receipt = args.out/"binding.json"
    if receipt.exists() and d.read_json(receipt)!=binding:
        raise ValueError("Use a new run directory")
    d.write_json(receipt,binding)
    data = {}
    with np.load(args.baseline/"head.npz") as source:
        base_head = {k:source[k] for k in source.files}
    for s in rows:
        data[s] = prepare(*(gap.load_cache(p,s,rows[s]) for p in paths),base_head)
    metrics = {s:gap.ParentMetrics(r) for s,r in rows.items()}
    hist = d.read_json(args.baseline/"history.json")
    baseline = {s:metrics[s].get(data[s][2])[0] for s in rows}
    if any(abs(baseline[s][k]-v)>1e-5 for s in rows for k,v in hist[meta["selected_step"]][s].items()):
        raise ValueError("Baseline replay failed")
    results = {"C10_step12":dict(metrics=baseline,tail=tail_range(hist))}
    d.write_json(args.out/"comparison.json",results)
    for name, seed in [("C11A",None)]+[(f"C11B_{seed}",seed) for seed in SEEDS]:
        out = args.out/name
        fitfile = out/"fit.json"
        if fitfile.exists():
            info = d.read_json(fitfile)
            if any(d.sha(out/f)!=h for f,h in info["files"].items()) or info["binding"]!=d.sha(receipt):
                raise ValueError("Completed fit changed")
            results[name] = info["result"]
        else:
            out.mkdir(parents=True,exist_ok=True)
            extra,history,stopping = fit_heads(data,rows,seed) if seed else ({},[],{})
            probe.atomic_npz(out/"head.npz",**base_head,**extra)
            measured = {}
            with np.load(out/"head.npz") as saved:
                for s,(x,prior,_) in data.items():
                    p = probabilities(x,prior,saved)
                    measured[s] = metrics[s].get(p)[0]
                    audit = d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                    if any(abs(v-measured[s][k])>1e-7 for k,v in audit["metrics"].items()):
                        raise ValueError("Parent metrics mismatch")
                    if history and any(abs(v-history[stopping["selected_step"]-1][s][k])>1e-7 for k,v in measured[s].items()):
                        raise ValueError("Saved head differs from selected update")
                    if s=="val":
                        d.write_json(out/"validation.json",audit)
            d.write_json(out/"history.json",history)
            result = dict(metrics=measured,tail=tail_range(history) if history else None,**{k:v for k,v in stopping.items() if k!="held_locations"})
            d.write_json(fitfile,dict(binding=d.sha(receipt),files={f:d.sha(out/f) for f in ("head.npz","validation.json","history.json")},
                        method=name,seed=seed,result=result,held_locations=stopping.get("held_locations"),class_map=cmap,
                        dataset=four["dataset"],c05=mv.CHECKPOINT_SHA,c06=aux.C06_SHA,test_evaluated=False))
            results[name] = result
        d.write_json(args.out/"comparison.json",results)
        print(name,json.dumps(results[name]),flush=True)


def infer(args):
    if args.also_model and args.crop:
        raise ValueError("Additional models are only supported in validation replay")
    paths = [args.model, *(args.also_model or [])]
    heads, metadata = {}, {}
    for path in paths:
        meta = d.read_json(path/"fit.json")
        if (d.sha(path/"head.npz")!=meta["files"]["head.npz"] or d.sha(args.kit/"data/dataset.json")!=meta["dataset"]
                or meta["c05"]!=mv.CHECKPOINT_SHA or meta["c06"]!=aux.C06_SHA):
            raise ValueError("Unexpected head or kit")
        with np.load(path/"head.npz",allow_pickle=False) as f:
            heads[path] = {k:f[k] for k in f.files}
        metadata[path] = meta
        for k in ("mean","std","theta","six_view_theta","temperature"):
            if not np.array_equal(heads[path][k],heads[args.model][k]):
                raise ValueError("Joint replay requires the same C10 anchor")
    c05,_ = pad.load_backbone(args.kit,args.c05,args.device)
    c06,_ = aux.load(args.kit,args.c06,args.device)
    rows = [dict(path=str(p.resolve()),sha256=d.sha(p),crop_id=p.name) for p in args.crop] if args.crop else d.load_data(args.kit)[0]["val"]
    loaders = [DataLoader(ds(args.kit,rows),batch_size=BATCH,shuffle=False) for ds in (FourViews,pad.PaddedCrops,aux.AuxiliaryViews)]
    scores = {path:[] for path in paths}
    for old,square,views in zip(*loaders,strict=True):
        x,prior,_ = prepare(pad.encode(c05,old,args.device),pad.encode(c05,(square,square.flip((-1,))),args.device),
                            aux.encode(c06,views,args.device),heads[args.model])
        for path in paths:
            scores[path].append(probabilities(x,prior,heads[path]))
    if args.crop:
        p = np.concatenate(scores[args.model])
        avg = p.mean(0)
        print(json.dumps([(metadata[args.model]["class_map"][str(i)],float(avg[i])) for i in np.argsort(-avg)[:3]]))
        return
    for path in paths:
        verify_replay(path,metadata[path],np.concatenate(scores[path]),rows)


def verify_replay(path,meta,p,rows):
    if d.sha(path/"validation.json")!=meta["files"]["validation.json"]:
        raise ValueError("Validation reference changed")
    ref = d.read_json(path/"validation.json")
    audit = d.metrics_from_logits(torch.from_numpy(np.log(p)),rows,meta["class_map"])
    error = float(np.max(np.abs(p-np.exp(ref["crop_logits"]))))
    if (audit["crop_ids"]!=ref["crop_ids"] or error>1e-5 or
            any((u["image_id"],u["predicted_class"])!=(v["image_id"],v["predicted_class"])
                for u,v in zip(audit["predictions"],ref["predictions"],strict=True))
            or any(abs(v-ref["metrics"][k])>1e-6 for k,v in audit["metrics"].items())):
        raise RuntimeError(f"Pixel replay mismatch: {error}")
    result = dict(status="PASS",head_sha256=meta["files"]["head.npz"],max_crop_score_delta=error,metrics=audit["metrics"])
    d.write_json(path/"replay.json",result)
    print(path.name,json.dumps(result))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action",required=True)
    tp = sub.add_parser("fit")
    for k in ("kit","original","padded","extra","baseline","out"):
        tp.add_argument("--"+k,required=True,type=Path)
    ip = sub.add_parser("infer")
    for k in ("kit","model","c05","c06"):
        ip.add_argument("--"+k,required=True,type=Path)
    cmd = ip.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--crop",nargs="+",type=Path)
    cmd.add_argument("--replay",action="store_true")
    ip.add_argument("--also-model",nargs="+",type=Path,help="Other C11 heads to verify in the same pixel pass")
    ip.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        (fit if args.action=="fit" else infer)(args)


if __name__=="__main__":
    main()
