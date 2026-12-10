"""Replay C16+ with loss patience and evaluate site-cross-fitted pair classifiers."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

import c16_train as c16
from c09_species_heads import sequence_weights
from c14_loss_stop import CE
from c16_train import d, gap, probe

PAIRS = ((0, 2), (5, 4))
EPOCHS = 40


def pair_input(features):
    return np.concatenate([features[k] for k in ("dino", "visual", "cls", "patch")], axis=1)


def conditional(scores, pair):
    a, b = pair
    return scores[:, b] / np.maximum(scores[:, a] + scores[:, b], 1e-30)


def fit_pairs(x, rows, seed, width, initial_oof):
    folds, _ = c16.c11.group_folds(rows, seed)
    held = np.stack([(folds - i) % 5 >= width for i in range(5)])
    labels = np.array([r["class_id"] for r in rows])
    weights = sequence_weights(rows)
    selected, evidence = {}, []
    for index, pair in enumerate(PAIRS):
        belongs = np.isin(labels, pair)
        truth = labels[belongs] == pair[1]
        w = weights[belongs]
        baseline = conditional(initial_oof[belongs], pair)
        best_loss = np.inf
        trials = []
        for strength in (2., 16., 64.):
            coefficients, intercepts = [], []
            oof = np.zeros(len(truth))
            for mask in held:
                use = belongs & ~mask
                model = LogisticRegression(C=strength, max_iter=300, tol=1e-5)
                model.fit(x[use], labels[use] == pair[1], sample_weight=weights[use] / weights[use].mean())
                if model.n_iter_.max() >= model.max_iter:
                    raise RuntimeError("Pair classifier did not converge")
                active = belongs & mask
                oof[mask[belongs]] += model.predict_proba(x[active])[:, 1]
                coefficients.append(model.coef_[0])
                intercepts.append(model.intercept_[0])
            oof /= held[:, belongs].sum(axis=0)
            for fraction in (0., .25, .5, .75, 1.):
                q = (1-fraction) * baseline + fraction * oof
                correct = np.where(truth, q, 1-q)
                loss = float(np.average(-np.log(np.maximum(1e-30, correct)), weights=w))
                trials.append(dict(C=strength, fraction=fraction, conditional_ce=loss))
                if loss < best_loss:
                    best_loss = loss
                    selected[f"pair_coef_{index}"] = np.stack(coefficients)
                    selected[f"pair_bias_{index}"] = np.asarray(intercepts)
                    selected[f"pair_fraction_{index}"] = np.array(fraction)
                    best = trials[-1]
        evidence.append(dict(pair=pair, selected=best, candidates=trials))
    return selected, evidence


def pair_outputs(matrix, head):
    return [expit(matrix @ head[f"pair_coef_{i}"].T + head[f"pair_bias_{i}"]).mean(axis=1)
            for i in range(len(PAIRS))]


def refine(scores, pair_predictions, head):
    out = scores.copy()
    for i, pair in enumerate(PAIRS):
        a, b = pair
        mass = scores[:, a] + scores[:, b]
        alpha = float(head[f"pair_fraction_{i}"])
        q = (1-alpha) * conditional(scores, pair) + alpha * pair_predictions[i]
        out[:, a], out[:, b] = mass * (1-q), mass * q
    return out


def predict(features, head):
    base = c16.predict(features, head)
    if "pair_coef_0" in head:
        return refine(base, pair_outputs(pair_input(features), head), head)
    return base


def run_variant(path, model, train_oof, branches, x, val, rows, valid, base_count, historical, pair_head, seed, binding):
    path.mkdir(parents=True, exist_ok=True)
    metrics = [gap.ParentMetrics(rs) for rs in (rows, valid, rows[:base_count])]
    pair_predictions = [pair_outputs(pair_input(xx), pair_head) for xx in (x, val)] if pair_head else []
    states, history = [], []
    best_loss, best_epoch, wait = np.inf, None, 0
    for epoch, weights, temp, geometric in c16.train_fusion(train_oof, rows, EPOCHS):
        scores = [c16.mix(z, weights, temp, geometric) for z in branches]
        if pair_head:
            scores = [refine(s, q, pair_head) for s, q in zip(scores, pair_predictions, strict=True)]
        tr, va, orig = [m.get(p)[0] for m, p in zip(metrics, (*scores, scores[0][:base_count]), strict=True)]
        if not pair_head and epoch < len(historical):
            for measured, key in ((tr, "train"), (va, "val"), (orig, "train_original")):
                if any(abs(value-historical[epoch][key][k]) > 1e-9 for k,value in measured.items()):
                    raise ValueError(f"Historical C16+ mismatch at epoch {epoch}")
        if epoch > 0 and va[CE] < best_loss - .0001:
            best_loss, best_epoch, wait = va[CE], epoch, 0
        elif epoch >= 24:
            wait += 1
        states.append((weights, temp, geometric))
        history.append(dict(epoch=epoch, train=tr, val=va, train_original=orig, wait=wait))
        if wait >= 10:
            break
    chosen = {**model, **pair_head}
    chosen["weights"], chosen["inv_temp"], chosen["geometric"] = states[best_epoch]
    probe.atomic_npz(path/"head.npz", **chosen)
    with np.load(path/"head.npz") as saved:
        for name, features, metric in (("train", x, metrics[0]), ("val",val,metrics[1])):
            scores = predict(features, saved)
            actual, labels = metric.get(scores)
            if any(abs(actual[k]-history[best_epoch][name][k])>1e-9 for k in actual):
                raise ValueError("Checkpoint replay mismatch")
            if name == "val":
                probe.atomic_npz(path/"validation.npz", crop_scores=scores, image_ids=metric.ids,
                                 predicted=labels, labels=metric.truth)
    eligible = [r for r in history[1:] if all(r["val"][k] >= floor-1e-12 for k,floor in c16.FLOOR.items())]
    d.write_json(path/"history.json", history)
    d.write_json(path/"fit.json", dict(seed=seed, epoch=best_epoch, stop=history[-1]["epoch"],
            reason="loss_patience" if wait>=10 else "epoch_limit", binding=binding,
            eligible_epoch=min(eligible,key=lambda r:r["val"][CE])["epoch"] if eligible else None,
            files={k:d.sha(path/k) for k in ("head.npz","history.json","validation.npz")}))
    print(path.name, best_epoch, history[-1]["epoch"], history[best_epoch]["val"], flush=True)


def main(args):
    base = args.data
    pack, features = base/"pack", base/"features"
    meta = d.read_json(pack/"rows.json")
    receipt = d.read_json(pack/"pack.json")
    if d.read_json(features/"binding.json")["pack"] != d.sha(pack/"pack.json") or any(
        d.sha(pack/k)!=v for k,v in receipt["files"].items()):
        raise ValueError("Unexpected feature pack")
    rows, valid = meta["train"] + meta["extra"], meta["val"]
    if any({r[k] for r in rows} & {r[k] for r in valid} for k in ("crop_id","image_id","seq_id","location")):
        raise ValueError("Train and validation overlap")
    splits = []
    for s in ("train","extra","val"):
        part = c16.load_split(pack, features, meta[s], s)
        with np.load(pack/(s+".npz")) as archive:
            part["dino"] = archive["dino"]
        splits.append(part)
    train, extra, val = splits
    x = {k: np.concatenate((train[k],extra[k])) for k in train}
    for seed in args.seeds:
        parent = args.parent/f"C16plus_{seed}"
        ref = d.read_json(parent/"fit.json")
        if (ref["binding"]["pack"] != d.sha(pack/"pack.json") or any(d.sha(parent/k)!=v for k,v in ref["files"].items())
            or any(d.sha(features/(s+".npz"))!=v for s,v in ref["binding"]["features"].items())
            or ref["binding"]["code"]!=d.sha(Path(c16.__file__))):
            raise ValueError("Reference experiment changed")
        historical = d.read_json(parent/"history.json")
        width, names = ref["width"], ref["names"]
        model, oof, full = c16.fit_experts(x, rows, seed, width, names)
        val_parts = c16.mean_branches(c16.raw_scores(model,val,names),model["temps"])
        _, w, t, g = next(c16.train_fusion(oof, rows, 0))
        pair_head, evidence = fit_pairs(pair_input(x),rows,seed,width,c16.mix(oof,w,t,g))
        args.out.mkdir(parents=True,exist_ok=True)
        d.write_json(args.out/f"pair_selection_{seed}.json",evidence)
        binding = dict(reference=d.sha(parent/"fit.json"), data=ref["binding"]["pack"], code=d.sha(__file__))
        for mode, head in (("patience",{}),("pair",pair_head)):
            run_variant(args.out/f"{mode}_{seed}",model,oof,(full,val_parts),x,val,rows,valid,len(meta["train"]),
                        historical,head,seed,binding)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("outputs/c16/expanded"))
    p.add_argument("--parent",type=Path,default=Path("outputs/c16/expanded_fit"))
    p.add_argument("--out",type=Path,default=Path("outputs/c17"))
    p.add_argument("--seeds",type=int,nargs="+",default=[43,44,45])
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        main(p.parse_args())
