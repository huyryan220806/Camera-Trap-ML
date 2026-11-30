"""Fit the six-view C10 head or predict/replay directly from crops with C10 or C10-R."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c08_gap as gap
import c10_views as pad
from c08_early_stop import PatienceReached
from c08_gap import d, mv, probe
from c08_views import BATCH, FourViews

BASE_SHA = "3170825c33520516108b1ccfb30cdb6666b7242a6627aa6672ba16f79a15dc7b"
LINEAR = ("mean","std","theta","temperature")


def probs(features, head, theta):
    return softmax(gap.linear_logits(features,head["mean"],head["std"],theta)/head["temperature"],axis=-1).mean(1)


def six_view(cached, head, theta):
    orig, padded, native = cached
    return (4*probs(orig,head,theta) + probs(padded,head,theta) + native)/6


def retain_top1(anchor, candidate, group):
    """Move toward C10 up to the first top-class boundary of each parent image."""
    n = np.bincount(group)
    base = np.zeros((len(n),8))
    new = np.zeros_like(base)
    np.add.at(base,group,anchor)
    np.add.at(new,group,candidate)
    counts = np.maximum(n,1)[:,None]
    base /= counts
    new /= counts
    i = np.arange(len(n))
    best = base.argmax(1)
    margin = base[i,best,None]-base
    new_margin = new[i,best,None]-new
    # Only competitors tied with or ahead of the original winner can change top-1.
    crosses = (new_margin<=0) & (np.arange(8)!=best[:,None])
    denominator = margin-new_margin
    limits = np.ones_like(margin)
    np.divide(margin,denominator,out=limits,where=crosses & (denominator>0))
    limits[crosses & (denominator>0)] *= 1-1e-7
    alpha = limits.min(1)
    result = anchor+(candidate-anchor)*alpha[group,None]
    check = np.zeros_like(base)
    np.add.at(check,group,result)
    bad = (check.argmax(1)!=best)
    if bad.any():  # Exact ties or floating-point cancellation near a boundary.
        result[bad[group]] = anchor[bad[group]]
    return result


def fit(args):
    rows, cmap, _ = d.load_data(args.kit)
    cache = d.read_json(args.cache/"binding.json")
    extra = d.read_json(args.padded/"binding.json")
    old = d.read_json(args.baseline/"fit.json")
    if (any(cache[k]!=extra[k] for k in ("dataset","model","class_map","batch"))
            or cache["dataset"] != d.sha(args.kit/"data/dataset.json") or cache["class_map"] != cmap
            or cache["model"] != mv.CHECKPOINT_SHA or cache["views"] != [list(v) for v in mv.VIEWS]
            or extra["source"] != d.sha(pad.__file__) or d.sha(args.baseline/"head.npz")!=BASE_SHA
            or old["head_sha256"]!=BASE_SHA or old["binding"]["features"]["dataset"]!=cache["dataset"]):
        raise ValueError("Unexpected dataset, features or baseline")
    binding = dict(original=cache, padded=extra, baseline_sha256=BASE_SHA, source=d.sha(__file__))
    receipt = args.out/"binding.json"
    if receipt.exists() and d.read_json(receipt)!=binding:
        raise ValueError("Select a new output folder for this configuration")
    if not receipt.exists() and args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use an empty output folder for the first fit")
    d.write_json(receipt,binding)
    data = {}
    for s in rows:
        orig,_ = gap.load_cache(args.cache,s,rows[s])
        padded,raw = gap.load_cache(args.padded,s,rows[s])
        data[s] = (orig,padded,softmax(raw.astype(float),axis=-1).mean(1))
    with np.load(args.baseline/"head.npz") as old_head:
        head = {k: old_head[k] for k in LINEAR}
    x = (data["train"][0][:,0].astype(float)-head["mean"])/head["std"]
    weights = np.array([r["sample_weight"] for r in rows["train"]])
    labels = np.array([r["class_id"] for r in rows["train"]])
    metrics = {s:gap.ParentMetrics(rows[s]) for s in rows}
    anchor = {s:probs(data[s][0],head,head["theta"]) for s in rows}
    base = {s:metrics[s].get(anchor[s])[0] for s in rows}
    baseline_report = d.read_json(args.baseline/"summary.json")["selected"]
    if any(abs(base[s][k]-v)>1e-5 for s in rows for k,v in baseline_report[s].items()):
        raise ValueError("Baseline mismatch")
    history = []
    guarded_history = []
    best_step, best_score, selected = 0,-np.inf,None

    def record(theta):
        nonlocal best_step,best_score,selected
        step = len(history)
        entry, guarded = {"iteration":step},{"iteration":step}
        for s in rows:
            p = six_view(data[s],head,theta)
            entry[s] = metrics[s].get(p)[0]
            guarded[s] = metrics[s].get(retain_top1(anchor[s],p,metrics[s].idx))[0]
        history.append(entry)
        guarded_history.append(guarded)
        score = entry["val"]["macro_f1"]
        if step and score>best_score:
            best_step,best_score,selected = step,score,theta.copy()
        elif step and step-best_step>=5:
            raise PatienceReached

    init = np.zeros_like(head["theta"])
    record(init)
    try:
        result = minimize(probe.objective,init,args=(x,labels,weights/weights.sum(),gap.STRENGTH),
                          method="L-BFGS-B",jac=True,callback=record,
                          options=dict(ftol=1e-10,gtol=1e-6,maxiter=1000))
        if not result.success:
            raise ValueError(result.message)
        reason = "optimizer_converged"
    except PatienceReached:
        reason = "validation_patience"
    if selected is None:
        raise RuntimeError("No accepted update")
    results = {}
    for name,log in (("C10",history),("C10-R",guarded_history)):
        folder = args.out/name
        folder.mkdir(parents=True,exist_ok=True)
        probe.atomic_npz(folder/"head.npz", **head, six_view_theta=selected)
        with np.load(folder/"head.npz") as saved:
            for s in rows:
                p = six_view(data[s],saved,saved["six_view_theta"])
                if name=="C10-R":
                    p = retain_top1(probs(data[s][0],saved,saved["theta"]),p,metrics[s].idx)
                audit = d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                if any(abs(v-log[best_step][s][k])>1e-7 for k,v in audit["metrics"].items()):
                    raise ValueError("Restored checkpoint failed")
                if s=="val":
                    d.write_json(folder/"validation.json",audit)
        d.write_json(folder/"history.json",log)
        d.write_json(folder/"fit.json",dict(method=name,head_sha256=d.sha(folder/"head.npz"),class_map=cmap,
                     dataset=cache["dataset"],checkpoint_sha256=mv.CHECKPOINT_SHA,selected_step=best_step,
                     stopped_step=history[-1]["iteration"],stop_reason=reason,monitor="C10 val macro-F1",
                     validation_sha256=d.sha(folder/"validation.json"),synthesis_code=d.sha(__file__),
                     views_code=d.sha(pad.__file__),test_evaluated=False))
        results[name] = log[best_step]
    summary = dict(baseline=base,methods=results,test_evaluated=False)
    d.write_json(args.out/"comparison.json",summary)
    print(json.dumps(summary),flush=True)


def infer(args):
    meta = d.read_json(args.model/"fit.json")
    name = meta["method"]
    if (name not in ("C10","C10-R") or d.sha(args.model/"head.npz")!=meta["head_sha256"]
            or d.sha(args.kit/"data/dataset.json")!=meta["dataset"]
            or meta["views_code"]!=d.sha(pad.__file__) or d.sha(args.checkpoint)!=meta["checkpoint_sha256"]):
        raise ValueError("Unexpected inference contract")
    model,_ = pad.load_backbone(args.kit,args.checkpoint,args.device)
    rows = ([dict(path=str(p.resolve()),sha256=d.sha(p),crop_id=p.name,image_id="user")
             for p in args.crop] if args.crop else d.load_data(args.kit)[0]["val"])
    old_loader = DataLoader(FourViews(args.kit,rows),batch_size=BATCH,shuffle=False)
    new_loader = DataLoader(pad.PaddedCrops(args.kit,rows),batch_size=BATCH,shuffle=False)
    anchors, points = [], []
    with np.load(args.model/"head.npz") as head:
        for views, square in zip(old_loader,new_loader,strict=True):
            features,_ = pad.encode(model,views,args.device)
            padded,native = pad.encode(model,(square,square.flip((-1,))),args.device)
            anchors.append(probs(features,head,head["theta"]))
            points.append(six_view((features,padded,softmax(native.astype(float),axis=-1).mean(1)),
                                   head,head["six_view_theta"]))
    scores = np.concatenate(points)
    if name=="C10-R":
        _,group = np.unique([r["image_id"] for r in rows],return_inverse=True)
        scores = retain_top1(np.concatenate(anchors),scores,group)
    if args.crop:
        avg = scores.mean(0)
        print(json.dumps([(meta["class_map"][str(i)],float(avg[i])) for i in np.argsort(-avg)[:3]]))
        return
    if d.sha(args.model/"validation.json")!= meta["validation_sha256"]:
        raise ValueError("Validation reference changed")
    ref = d.read_json(args.model/"validation.json")
    audit = d.metrics_from_logits(torch.from_numpy(np.log(scores)),rows,meta["class_map"])
    error = np.max(np.abs(scores-np.exp(ref["crop_logits"])))
    if (audit["crop_ids"]!=ref["crop_ids"] or error>1e-5
            or any((a["image_id"],a["predicted_class"])!=(b["image_id"],b["predicted_class"])
                   for a,b in zip(audit["predictions"],ref["predictions"],strict=True))
            or any(abs(v-ref["metrics"][k])>1e-6 for k,v in audit["metrics"].items())):
        raise ValueError(f"Pixel replay failed: {error}")
    result = dict(status="PASS",head_sha256=meta["head_sha256"],max_crop_score_delta=error,
                  metrics=audit["metrics"],test_evaluated=False)
    d.write_json(args.model/"replay.json",result)
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    fit_parser = sub.add_parser("fit")
    for k in ("kit","cache","padded","baseline","out"):
        fit_parser.add_argument("--"+k,required=True,type=Path)
    ip = sub.add_parser("infer")
    for k in ("kit","checkpoint","model"):
        ip.add_argument("--"+k,required=True,type=Path)
    choice = ip.add_mutually_exclusive_group(required=True)
    choice.add_argument("--replay",action="store_true")
    choice.add_argument("--crop",nargs="+",type=Path)
    ip.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    args = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        (fit if args.action=="fit" else infer)(args)


if __name__=="__main__":
    main()
