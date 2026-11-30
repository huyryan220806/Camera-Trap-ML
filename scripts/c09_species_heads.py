"""Fit or replay location-balanced species heads on the locked C08 crop kit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c08_gap as gap
from c08_early_stop import CALIBRATION_SHA, PatienceReached
from c08_views import BATCH, FourViews
from c08_gap import d, mv, probe

BASE_SHA = "3170825c33520516108b1ccfb30cdb6666b7242a6627aa6672ba16f79a15dc7b"
MODELS = ("C09A", "C09B", "C09C")
LOSS = "image_balanced_crop_ce"
HEAD_WEIGHT = {"C09A": .5, "C09B": .5, "C09C": .75}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def representation(raw, branch):
    x = raw.astype(np.float64)
    if branch == "c05":
        return unit(x.mean(axis=1))
    cls, patches = np.split(x, 2, axis=-1)
    return unit(np.concatenate([unit(cls), unit(patches)], axis=-1))


def lda(x, labels, parent_weights, sites, shrink):
    cells = np.array([f"{s}/{c}" for s, c in zip(sites, labels)])
    _, cell = np.unique(cells, return_inverse=True)
    weights = parent_weights / np.sqrt(np.bincount(cell, weights=parent_weights)[cell])
    weights /= 8 * np.bincount(labels, weights=weights, minlength=8)[labels]
    means = np.stack([np.average(x[labels == k], axis=0, weights=weights[labels == k]) for k in range(8)])
    centered = x - means[labels]
    cov = (centered.T * weights) @ centered
    variance = cov.trace() / len(cov)
    cov *= 1 - shrink
    cov.flat[::len(cov)+1] += shrink * variance
    w = solve(cov, means.T, assume_a="pos")
    bias = -.5 * np.sum(means.T * w, axis=0)
    return w, bias


def fit_discriminant(x, rows, folds):
    labels = np.array([r["class_id"] for r in rows])
    sites = np.array([r["location"] for r in rows])
    weights = np.array([r["sample_weight"] for r in rows])
    masks = [np.isin(sites, f["held_locations"]) for f in folds]
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Training locations must be held out exactly once")
    trials = []
    for shrink in (.5, .9, .98):
        oof = np.empty((len(rows), 8))
        for mask in masks:
            w, bias = lda(x[~mask], labels[~mask], weights[~mask], sites[~mask], shrink)
            oof[mask] = x[mask] @ w + bias
        def ce(log_temp):
            z = oof / np.exp(log_temp)
            return np.average(logsumexp(z, axis=1) - z[np.arange(len(z)), labels], weights=weights)
        fit = minimize_scalar(ce, method="bounded", bounds=(-6, 9))
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError("OOF temperature fit failed")
        trials.append(dict(shrink=shrink, temperature=float(np.exp(fit.x)), oof_ce=float(fit.fun)))
    best = min(trials, key=lambda trial: trial["oof_ce"])
    w, bias = lda(x, labels, weights, sites, best["shrink"])
    return w / best["temperature"], bias / best["temperature"], dict(selected=best, trials=trials)


def read_r0(folder, split, rows, contract):
    ids, parts = [], []
    for path in sorted((folder/"features"/split).glob("*.npz")):
        rec = d.read_json(path.with_suffix(".json"))
        if rec["expected"]["binding"] != contract or d.sha(path) != rec["sha256"]:
            raise ValueError(f"Invalid R0 cache: {path}")
        ids.extend(rec["expected"]["crop_ids"])
        with np.load(path, allow_pickle=False) as saved:
            parts.append(saved["features"])
    if ids != [r["crop_id"] for r in rows]:
        raise ValueError("Invalid R0 crop order")
    return np.concatenate(parts)


def sequence_weights(rows):
    labels = np.array([r["class_id"] for r in rows])
    original = np.array([r["sample_weight"] for r in rows])
    sites = [f"{r['class_id']}/{r['location']}" for r in rows]
    seqs = [f"{site}/{r['seq_id']}" for site,r in zip(sites, rows)]
    _, site = np.unique(sites, return_inverse=True)
    _, seq = np.unique(seqs, return_inverse=True)
    weights = original / np.bincount(seq, weights=original)[seq]
    weights /= np.sqrt(np.bincount(site, weights=weights)[site])
    return weights / (8 * np.bincount(labels, weights=weights)[labels])


def sequence_temperature(features, rows, folds):
    sites = np.array([r["location"] for r in rows])
    labels = np.array([r["class_id"] for r in rows])
    weights = np.array([r["sample_weight"] for r in rows])
    oof = np.empty((*features.shape[:2],8))
    seen = np.zeros(len(rows), dtype=int)
    for fold in folds:
        held = np.isin(sites, fold["held_locations"])
        training = [r for r, keep in zip(rows, ~held) if keep]
        mean, std, theta, _ = gap.train_linear(features[~held,0].astype(float), labels[~held], sequence_weights(training))
        oof[held] = gap.linear_logits(features[held], mean, std, theta)
        seen[held] += 1
    if not np.all(seen == 1):
        raise ValueError("Incomplete sequence-balanced out-of-fold predictions")
    def ce(log_temp):
        p = softmax(oof/np.exp(log_temp),axis=-1).mean(1)
        return np.average(-np.log(p[np.arange(len(rows)),labels].clip(1e-300)), weights=weights)
    result = minimize_scalar(ce, method="bounded", bounds=(np.log(.2), np.log(5.)))
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Temperature fit failed")
    return dict(temperature=float(np.exp(result.x)), oof_ce=float(result.fun))


def fixed_scores(kind, features, native, pooled, model):
    first = softmax(representation(features, "c05") @ model["c05_w"] + model["c05_b"], axis=-1)
    if kind != "C09B":
        second = softmax(native.astype(np.float64), axis=-1).mean(1)
    else:
        second = softmax(representation(pooled, "r0") @ model["r0_w"] + model["r0_b"], axis=-1)
    return ((1-HEAD_WEIGHT[kind])/2) * (first + second)


def predict(kind, features, fixed, mean, std, theta, temperature):
    logits = gap.linear_logits(features, mean, std, theta)
    return HEAD_WEIGHT[kind] * softmax(logits / temperature, axis=-1).mean(1) + fixed


def train_linear(kind, rows, cached, model, temperature):
    x = cached["train"][0][:, 0].astype(np.float64)
    labels = np.array([r["class_id"] for r in rows["train"]])
    weights = np.array([r["sample_weight"] for r in rows["train"]])
    if kind == "C09C":
        weights = sequence_weights(rows["train"])
    mean, std = probe.standardize_train(x, weights)
    evaluators = {s: gap.ParentMetrics(rows[s]) for s in cached}
    fixed = {s: fixed_scores(kind, *values, model) for s, values in cached.items()}
    history = []
    best_step, best_score, best_theta = 0, -np.inf, None

    def record(theta):
        nonlocal best_step, best_score, best_theta
        step = len(history)
        entry = {"iteration": step}
        for s in cached:
            p = predict(kind, cached[s][0], fixed[s], mean, std, theta, temperature)
            entry[s] = evaluators[s].get(p)[0]
        history.append(entry)
        if step > 0 and entry["val"]["macro_f1"] > best_score:
            best_step, best_score, best_theta = step, entry["val"]["macro_f1"], theta.copy()
        elif step > 0 and step - best_step >= 5:
            raise PatienceReached

    init = np.zeros((x.shape[1]+1)*8)
    record(init)
    try:
        result = minimize(probe.objective, init, args=((x-mean)/std, labels, weights/weights.sum(), gap.STRENGTH),
                          method="L-BFGS-B", jac=True, callback=record,
                          options=dict(ftol=1e-10, gtol=1e-6, maxiter=1000))
        if not result.success:
            raise RuntimeError(result.message)
        reason = "optimizer_converged"
    except PatienceReached:
        reason = "validation_patience"
    if best_theta is None:
        raise RuntimeError("No accepted update")
    return {**model, "mean": mean, "std": std, "theta": best_theta, "temperature": np.array(temperature)}, history, best_step, reason


def fit(args):
    rows, cmap, _ = d.load_data(args.kit)
    ds = d.sha(args.kit/"data/dataset.json")
    cache = d.read_json(args.cache/"binding.json")
    old = d.read_json(args.baseline/"fit.json")
    r0_bind = d.read_json(args.r0_cache/"binding.json")
    r0 = r0_bind["feature_binding"]
    if (d.sha(args.calibration) != CALIBRATION_SHA or d.sha(args.baseline/"head.npz") != BASE_SHA
            or old["head_sha256"] != BASE_SHA or any(old["binding"]["features"][k] != cache[k]
                for k in ("dataset","model","views","class_map","source","base","multiview","batch"))
            or cache["class_map"] != cmap or cache["dataset"] != ds or cache["model"] != mv.CHECKPOINT_SHA
            or cache["views"] != [list(v) for v in mv.VIEWS] or r0_bind["class_map"] != cmap
            or r0["model_sha256"] != d.R0_SHA or r0["dataset_sha256"] != ds
            or r0["preprocessing"] != "locked_256_square_no_augmentation_fp32"):
        raise ValueError("Unexpected feature cache, baseline, or calibration receipt")
    calibration = d.read_json(args.calibration)
    args.out.mkdir(parents=True, exist_ok=True)
    binding = dict(code=d.sha(__file__), cache=cache, r0=r0, baseline=BASE_SHA, calibration=CALIBRATION_SHA)
    receipt = args.out/"binding.json"
    if receipt.exists() and d.read_json(receipt) != binding:
        raise ValueError("Use a new output folder for a different training run")
    if not receipt.exists() and any(args.out.iterdir()):
        raise ValueError("Use an empty folder for the first run")
    d.write_json(receipt, binding)
    cached = {s: (*gap.load_cache(args.cache, s, rows[s]), read_r0(args.r0_cache, s, rows[s], r0)) for s in rows}
    metrics = {}
    with np.load(args.baseline/"head.npz") as base:
        for s, (features, native, _) in cached.items():
            p, _ = gap.scores(features, softmax(native.astype(float), axis=-1).mean(1), base)
            metrics[s] = gap.ParentMetrics(rows[s]).get(p)[0]
    source = d.read_json(args.baseline/"summary.json")["selected"]
    if any(abs(metrics[s][k]-v)>1e-5 for s in rows for k,v in source[s].items()):
        raise ValueError("C08 baseline replay mismatch")
    heads, oof = {}, {}
    for branch, idx in (("c05", 0), ("r0", 2)):
        feats = representation(cached["train"][idx], branch)
        w, b, oof[branch] = fit_discriminant(feats, rows["train"], calibration["folds"])
        heads[branch+"_w"], heads[branch+"_b"] = w, b
    oof["sequence_head"] = sequence_temperature(cached["train"][0], rows["train"], calibration["folds"])
    results = {}
    for kind in MODELS:
        folder = args.out/kind
        folder.mkdir(parents=True, exist_ok=True)
        extra = heads if kind == "C09B" else {k:v for k,v in heads.items() if k.startswith("c05")}
        temp = oof["sequence_head"]["temperature"] if kind == "C09C" else calibration["train_only_temperature"]
        h, history, best, reason = train_linear(kind, rows, cached, extra, temp)
        probe.atomic_npz(folder/"head.npz", **h)
        with np.load(folder/"head.npz") as saved:
            for s,(f,n,r) in cached.items():
                p = predict(kind, f, fixed_scores(kind, f,n,r,saved), *(saved[k] for k in ("mean","std","theta","temperature")))
                audit = d.metrics_from_logits(torch.from_numpy(np.log(p)), rows[s], cmap)
                if any(abs(v-history[best][s][k])>1e-7 for k,v in audit["metrics"].items()):
                    raise ValueError("Saved model failed checkpoint verification")
                if s == "val":
                    d.write_json(folder/"validation.json", audit)
        d.write_json(folder/"history.json", history)
        d.write_json(folder/"fit.json", dict(method=kind, head_sha256=d.sha(folder/"head.npz"), dataset=ds,
                     c05_sha256=mv.CHECKPOINT_SHA, r0_sha256=d.R0_SHA, class_map=cmap, selected_step=best,
                     stopped_step=history[-1]["iteration"], stop_reason=reason, baseline_sha256=BASE_SHA,
                     validation_sha256=d.sha(folder/"validation.json"), history_sha256=d.sha(folder/"history.json"),
                     training_code_sha256=d.sha(__file__), test_evaluated=False))
        results[kind] = history[best]
    def gap_size(m,k):
        return abs(m["train"][k]-m["val"][k])
    def qualifies(m):
        return (m["val"][LOSS] < metrics["val"][LOSS] and all(
            m["val"][k] >= metrics["val"][k] and gap_size(m,k) < gap_size(metrics,k)
            for k in ("accuracy","macro_f1")))
    eligible = [k for k in MODELS if qualifies(results[k])]
    choice = max(eligible, key=lambda k:(results[k]["val"]["macro_f1"], -results[k]["val"][LOSS])) if eligible else None
    summary = dict(baseline=metrics, methods=results, meets_all=eligible, selected=choice, train_oof=oof, test_evaluated=False)
    d.write_json(args.out/"comparison.json", summary)
    print(json.dumps(summary), flush=True)


def infer(args):
    meta = d.read_json(args.model/"fit.json")
    kind = meta["method"]
    if (kind not in MODELS or d.sha(args.model/"head.npz") != meta["head_sha256"]
            or d.sha(args.checkpoint) != meta["c05_sha256"] or d.sha(args.kit/"data/dataset.json") != meta["dataset"]):
        raise ValueError("Model, dataset or weights mismatch")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    d.runtime(args.device, ck["config"])
    d.binding(args.kit, ck["config"])
    if ck["class_map"] != meta["class_map"]:
        raise ValueError("Class map mismatch")
    base = d.load_model(args.kit, ck["config"], args.device)
    base.load_state_dict(ck["model"], strict=True)
    base.eval().requires_grad_(False)
    r0 = d.load_model(args.kit, ck["config"], args.device).eval().requires_grad_(False) if kind=="C09B" else None
    if args.crop:
        rows = [dict(path=str(p.resolve()), sha256=d.sha(p), crop_id=p.name) for p in args.crop]
    else:
        rows = d.load_data(args.kit)[0]["val"]
    all_scores = []
    with np.load(args.model/"head.npz") as h, torch.inference_mode():
        for views in DataLoader(FourViews(args.kit, rows), batch_size=BATCH, shuffle=False):
            pooled = probe.pooled_features(r0.backbone, views[0].to(args.device)).cpu().numpy() if r0 else None
            cls, native = [], []
            for v in views:
                f = base.backbone.forward_features(v.to(args.device))["x_norm_clstoken"]
                cls.append(f.cpu().numpy())
                native.append(base.head(f).cpu().numpy())
            features = np.stack(cls, axis=1)
            fixed = fixed_scores(kind, features, np.stack(native, axis=1), pooled, h)
            all_scores.append(predict(kind, features, fixed, *(h[k] for k in ("mean","std","theta","temperature"))))
    scores = np.concatenate(all_scores)
    if args.crop:
        parent = scores.mean(0)
        print(json.dumps([(meta["class_map"][str(i)], float(parent[i])) for i in np.argsort(-parent)[:3]]))
        return
    if d.sha(args.model/"validation.json") != meta["validation_sha256"]:
        raise ValueError("Validation reference changed")
    actual = d.metrics_from_logits(torch.from_numpy(np.log(scores)), rows, meta["class_map"])
    ref = d.read_json(args.model/"validation.json")
    error = np.abs(scores-np.exp(ref["crop_logits"])).max()
    if (actual["crop_ids"] != ref["crop_ids"] or error>1e-5 or
            any((a["image_id"],a["predicted_class"])!=(b["image_id"],b["predicted_class"])
                for a,b in zip(actual["predictions"],ref["predictions"],strict=True)) or
            any(abs(actual["metrics"][k]-v)>1e-6 for k,v in ref["metrics"].items())):
        raise ValueError(f"Pixel replay mismatch: {error}")
    result = dict(status="PASS", head_sha256=meta["head_sha256"], max_crop_score_delta=error,
                  metrics=actual["metrics"], test_evaluated=False)
    d.write_json(args.model/"replay.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit_parser = sub.add_parser("fit")
    for name in ("kit", "cache", "r0-cache", "calibration", "baseline", "out"):
        fit_parser.add_argument("--"+name, type=Path, required=True)
    ip = sub.add_parser("infer")
    for name in ("kit","checkpoint","model"):
        ip.add_argument("--"+name, type=Path, required=True)
    mode = ip.add_mutually_exclusive_group(required=True)
    mode.add_argument("--crop", nargs="+", type=Path)
    mode.add_argument("--replay", action="store_true")
    ip.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        (fit if args.action=="fit" else infer)(args)


if __name__ == "__main__":
    main()
