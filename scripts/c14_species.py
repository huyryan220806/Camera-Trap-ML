"""Train and run the C14 camera-trap ensemble on the locked SWG image set."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import c12_species as c12
from c09_species_heads import lda, unit
from c12_species import c11, d, gap, probe
from c14_bio_views import SHA, encode, load_model, to_input


CE = c11.CE
BRANCHES = {"C14A": (0, 1), "C14B": (0, 1, 2), "C14C": (1, 2)}
PATIENCE, MIN_DELTA, MAX_EPOCHS = 8, .0005, 60


def inner_folds(rows, seed):
    parents = list({r["image_id"]:r for r in rows}.values())
    groups = np.array([r["location"] for r in parents])
    y = [r["class_id"] for r in parents]
    sites = np.array([r["location"] for r in rows])
    for _, held in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(y,y,groups):
        yield np.isin(sites,groups[held])


def temperature(z, y, weights):
    idx = np.arange(len(y))
    def loss(log_temp):
        scaled = z/np.exp(log_temp)
        return weights @ (logsumexp(scaled, axis=1)-scaled[idx,y])
    res = minimize_scalar(loss, method="bounded", bounds=(-7, 8))
    if not res.success:
        raise RuntimeError("Source temperature fit failed")
    return float(np.exp(res.x))


def signals(fixed, visual, text, matrix, bias):
    return np.stack((np.log(np.clip(fixed, 1e-20, 1)), visual @ text.T, visual @ matrix + bias), axis=1)


def prepare_folds(train, rows, text, seed):
    fixed, visual = train
    y = np.array([r["class_id"] for r in rows])
    weights = np.array([r["sample_weight"] for r in rows])
    locations = np.array([r["location"] for r in rows])
    held, sites = c11.group_folds(rows, seed)
    folds, matrices, biases, temps = [], [], [], []
    for k in range(c11.FOLDS):
        tr, ho = np.where(held != k)[0], np.where(held == k)[0]
        def discriminant(idx):
            return lda(visual[idx], y[idx], weights[idx], locations[idx], .90)
        matrix, bias = discriminant(tr)
        raw = signals(fixed[tr], visual[tr], text, matrix, bias)
        counts = np.zeros(len(tr), dtype=int)
        for mask in inner_folds([rows[i] for i in tr], seed+k):
            m, b = discriminant(tr[~mask])
            raw[mask,2] = visual[tr[mask]] @ m + b
            counts[mask] += 1
        if not np.all(counts==1):
            raise ValueError("Incomplete inner held-location predictions")
        w = weights[tr]/weights[tr].sum()
        temp = np.array([temperature(raw[:,j], y[tr], w) for j in range(3)])
        outside = signals(fixed[ho], visual[ho], text, matrix, bias)
        folds.append((raw/temp[None,:,None], y[tr], w, ho, outside/temp[None,:,None]))
        matrices.append(matrix)
        biases.append(bias)
        temps.append(temp)
    return folds, dict(lda=np.stack(matrices), bias=np.stack(biases), temp=np.stack(temps), text=text), sites


def learn(folds, rows, branches):
    use = list(branches)
    coeff = np.zeros((len(folds),3))
    coeff[:,use] = 1/len(use)
    prior = coeff.copy()
    m, v = np.zeros_like(coeff), np.zeros_like(coeff)
    metric = gap.ParentMetrics(rows)
    held_scores = np.empty((len(rows),8))
    history, states = [], []
    best_value, chosen = np.inf, 0
    for epoch in range(1,MAX_EPOCHS+1):
        for k,(x, labels, w, idx, outside) in enumerate(folds):
            p = softmax(np.einsum("nbc,b->nc",x,coeff[k]),axis=1)
            p[np.arange(len(w)),labels] -= 1
            grad = np.einsum("nbc,nc,n->b",x,p,w) + .06*(coeff[k]-prior[k])
            m[k] = .9*m[k]+.1*grad
            v[k] = .999*v[k]+.001*grad**2
            update = (m[k]/(1-.9**epoch))/(np.sqrt(v[k]/(1-.999**epoch))+1e-8)
            coeff[k,use] = np.maximum(0,coeff[k,use]-.025*update[use])
            held_scores[idx] = softmax(np.einsum("nbc,b->nc",outside,coeff[k]),axis=1)
        held_m, _ = metric.get(held_scores)
        objective = held_m[CE] + 1 - held_m["macro_f1"]
        if objective < best_value-MIN_DELTA:
            best_value, chosen = objective, epoch
        history.append(dict(epoch=epoch, oof=held_m, monitor=float(objective), wait=epoch-chosen))
        states.append(coeff.copy())
        if epoch-chosen >= PATIENCE:
            break
    return chosen, states, history


def deploy_design(data, head):
    fixed, visual = data
    return np.stack([signals(fixed, visual, head["text"], a, b) / t[None,:,None]
                     for a,b,t in zip(head["lda"],head["bias"],head["temp"],strict=True)])


def predict(design, coeff):
    return softmax(np.einsum("fnbc,fb->fnc",design,coeff),axis=2).mean(0)


def fit(args):
    rows, cmap, _ = d.load_data(args.kit)
    features, text = args.bio, np.load(args.bio/"text.npz")["text"].astype(float)
    archived = d.read_json(args.anchor/"fit.json")
    ds = d.sha(args.kit/"data/dataset.json")
    paths = (args.original,args.padded,args.context_features)
    contracts = [d.read_json(p/"binding.json") for p in (*paths,features)]
    if (any(c["dataset"]!=ds or c["class_map"]!=cmap for c in contracts)
            or any(c["model"]!=gap.mv.CHECKPOINT_SHA for c in contracts[:3])
            or contracts[-1]["sha256"]!=SHA or contracts[-1]["context"]!=contracts[2]["context"]
            or archived["dataset"]!=ds or d.sha(args.anchor/"head.npz")!=archived["files"]["head.npz"]):
        raise ValueError("Mismatched encoder, SWG kit or checkpoint")
    bind = dict(source=d.sha(__file__), dataset=ds, anchor=d.sha(args.anchor/"head.npz"),
                caches=[d.sha(p/"binding.json") for p in (*paths,features)], text=d.sha(features/"text.npz"),
                rules=dict(patience=PATIENCE,min_delta=MIN_DELTA,epochs=MAX_EPOCHS))
    receipt = args.out/"binding.json"
    if receipt.exists() and d.read_json(receipt)!=bind:
        raise ValueError("Inputs or program changed. Use a new output directory.")
    d.write_json(receipt,bind)
    ref = d.read_json(args.anchor/"history.json")[archived["selected_step"]-1]
    data, metrics = {}, {s:gap.ParentMetrics(rs) for s,rs in rows.items()}
    with np.load(args.anchor/"head.npz") as anchor:
        for s, rs in rows.items():
            x, prior, _ = c12.prepare(*(gap.load_cache(path,s,rs) for path in paths),anchor)
            fixed = c11.probabilities(x,prior,anchor)
            if any(abs(ref[s][k]-v)>1e-6 for k,v in metrics[s].get(fixed)[0].items()):
                raise ValueError("C13 baseline replay failed")
            embeds, cosines = gap.load_cache(features,s,rs)
            if not np.allclose(embeds @ text.T,cosines,atol=1e-5):
                raise ValueError("BioCLIP text or feature alignment changed")
            data[s] = (fixed,unit(embeds.mean(1,dtype=float)))
    for seed in c11.SEEDS:
        folds, base, sites = prepare_folds(data["train"],rows["train"],text,seed)
        designs = {s:deploy_design(x,base) for s,x in data.items()}
        for name, branches in BRANCHES.items():
            folder = args.out/f"{name}_{seed}"
            rec = folder/"fit.json"
            if rec.exists():
                meta = d.read_json(rec)
                if meta["binding"]!=d.sha(receipt) or any(d.sha(folder/k)!=v for k,v in meta["files"].items()):
                    raise ValueError("Completed fit changed")
                continue
            chosen, states, history = learn(folds,rows["train"],branches)
            for entry,coeff in zip(history,states,strict=True):
                for s in rows:
                    entry[s] = metrics[s].get(predict(designs[s],coeff))[0]
            probe.atomic_npz(folder/"head.npz",**base,coeff=states[chosen-1])
            with np.load(folder/"head.npz") as saved:
                for s in rows:
                    p = predict(deploy_design(data[s],saved),saved["coeff"])
                    audit = d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                    if any(abs(history[chosen-1][s][k]-v)>1e-7 for k,v in audit["metrics"].items()):
                        raise ValueError("Saved and selected models disagree")
                    if s=="val":
                        d.write_json(folder/"validation.json",audit)
            d.write_json(folder/"history.json",history)
            d.write_json(rec,dict(method=name,seed=seed,selected_epoch=chosen,stopped_epoch=len(history),class_map=cmap,
                                  stop_reason="patience" if history[-1]["wait"]==PATIENCE else "limit",
                                  dataset=ds,anchor=bind["anchor"],bio_sha256=SHA,held_locations=sites,
                                  binding=d.sha(receipt),test_evaluated=False,
                                  files={k:d.sha(folder/k) for k in ("head.npz","history.json","validation.json")}))
            print(folder.name,chosen,len(history),history[chosen-1]["val"],flush=True)


def infer(args):
    if args.frame and args.also_model:
        raise ValueError("Choose one model for a private frame")
    models=[args.model,*(args.also_model or [])]
    metas,heads={},{}
    for path in models:
        meta=d.read_json(path/"fit.json")
        if (d.sha(path/"head.npz")!=meta["files"]["head.npz"] or d.sha(args.anchor/"head.npz")!=meta["anchor"]
                or d.sha(args.kit/"data/dataset.json")!=meta["dataset"]):
            raise ValueError("Wrong C14, anchor, or dataset weights")
        metas[path]=meta
        with np.load(path/"head.npz") as ck:
            heads[path]=dict(ck)
    with np.load(args.anchor/"head.npz") as ck:
        anchor=dict(ck)
    bio=load_model(args.weights,args.device)
    if args.frame:
        if not args.box:
            raise ValueError("A frame requires at least one box")
        with Image.open(args.frame) as im:
            pairs=torch.stack([torch.stack((to_input(im.crop(tuple(box))),to_input(c12.view(im,box)))) for box in args.box])
        pairs=pairs.split(12)
        streams=c12.stream_frame(args)
    else:
        if not args.context:
            raise ValueError("Specify --context for validation replay")
        from c14_bio_views import Pairs
        rows=d.load_data(args.kit)[0]["val"]
        # Reproduce fp16 encoder batch and shard boundaries before DINO's fp32 runtime is set.
        ds=Pairs(args.kit,args.context/"val",rows)
        pairs=(batch for start in range(0,len(ds),c12.SHARD)
               for batch in torch.utils.data.DataLoader(torch.utils.data.Subset(
                   ds,range(start,min(start+c12.SHARD,len(ds)))),batch_size=12))
        streams=zip(*(torch.utils.data.DataLoader(ds,batch_size=c12.BATCH) for ds in
                      (c12.FourViews(args.kit,rows),c12.pad.PaddedCrops(args.kit,rows),c12.ContextCrops(args.context/"val",rows))),strict=True)
    visual=unit(np.concatenate([encode(bio,pair,args.device) for pair in pairs]).mean(1,dtype=float))
    del bio
    dino,_=c12.pad.load_backbone(args.kit,args.c05,args.device)
    offset=0
    parts={p:[] for p in models}
    for orig,padded,ctx in streams:
        x,prior,_ = c12.prepare(c12.pad.encode(dino,orig,args.device),
                                c12.pad.encode(dino,(padded,padded.flip((-1,))),args.device),
                                c12.aux.encode(dino,(ctx,ctx.flip((-1,))),args.device),anchor)
        data=(c11.probabilities(x,prior,anchor),visual[offset:offset+len(x)])
        offset+=len(x)
        for path,head in heads.items():
            parts[path].append(predict(deploy_design(data,head),head["coeff"]))
    if offset!=len(visual):
        raise ValueError("Two encoders returned different crop counts")
    if args.frame:
        mean=np.concatenate(parts[args.model]).mean(axis=0)
        print(json.dumps([(metas[args.model]["class_map"][str(i)],float(mean[i])) for i in np.argsort(-mean)[:3]]))
        return
    for path in models:
        verify_pixel_scores(path,metas[path],np.concatenate(parts[path]),rows)


def verify_pixel_scores(path,meta,scores,rows):
    ref=d.read_json(path/"validation.json")
    if d.sha(path/"validation.json")!=meta["files"]["validation.json"]:
        raise ValueError("Changed validation reference")
    audit=d.metrics_from_logits(torch.from_numpy(np.log(scores)),rows,meta["class_map"])
    err=float(np.max(np.abs(scores-np.exp(ref["crop_logits"]))))
    if (audit["crop_ids"]!=ref["crop_ids"] or err>.003 or abs(audit["metrics"][CE]-ref["metrics"][CE])>.001
        or any((r["image_id"],r["predicted_class"])!=(v["image_id"],v["predicted_class"])
               for r,v in zip(audit["predictions"],ref["predictions"],strict=True))):
        raise ValueError(f"Pixel replay mismatch ({err})")
    result=dict(status="PASS",metrics=audit["metrics"],max_crop_score_delta=err)
    d.write_json(path/"replay.json",result)
    print(path.name,json.dumps(result))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for cmd,fields in (("fit",("kit","original","padded","context-features","bio","anchor","out")),
                       ("infer",("kit","model","c05","weights","anchor"))):
        sp=sub.add_parser(cmd)
        for field in fields:
            sp.add_argument("--"+field,type=Path,required=True)
        if cmd=="infer":
            mode=sp.add_mutually_exclusive_group(required=True)
            mode.add_argument("--frame",type=Path)
            mode.add_argument("--replay",action="store_true")
            sp.add_argument("--box",type=int,nargs=4,action="append")
            sp.add_argument("--context",type=Path)
            sp.add_argument("--also-model",type=Path,nargs="+")
            sp.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        {"fit":fit,"infer":infer}[args.action](args)


if __name__=="__main__":
    main()
