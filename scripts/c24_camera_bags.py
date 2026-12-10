"""Reduce train memorization by ensembling kernels trained on disjoint camera sets."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from c24_kernel import OUT, REPORT, cohort, deer, gram, mix, read_views, ridge_fit, temperature
from c24_fusion import c23_focal, add_peer
from c19_balanced import SequenceGroups
from report_c15 import paired


def partitions(folds, locations, labels, parts):
    for f in range(5):
        ix = np.flatnonzero(folds == f)
        if parts == 1:
            yield f, ix
            continue
        cv = StratifiedGroupKFold(parts, shuffle=True, random_state=43 + f)
        for _, held in cv.split(ix, labels[ix], locations[ix]):
            yield f, ix[held]


def crossfit(k, metric, folds, sites, parts, penalty):
    alphas = np.zeros((5, len(k), 8))
    biases = np.zeros((5, 8))
    weights = 1 / metric.n[metric.idx]
    seen = np.zeros(len(k), dtype=int)
    for fold, subset in partitions(folds, sites, metric.crop_y, parts):
        coef, offset = ridge_fit(k[np.ix_(subset, subset)], metric.crop_y[subset], weights[subset], penalty)
        alphas[fold, subset] = coef / parts
        biases[fold] += offset / parts
        seen[subset] += 1
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    full, intercept = alphas.mean(0), biases.mean(0)
    deployed = k @ full + intercept
    oof = np.empty_like(deployed)
    for fold in range(5):
        use = folds == fold
        coefs = alphas[np.arange(5) != fold].mean(0)
        if np.any(coefs[use]):
            raise ValueError("Held camera contributed a kernel center")
        oof[use] = k[use] @ coefs + biases[np.arange(5) != fold].mean(0)
    return full, intercept, deployed, oof


def gaps(a, b):
    return [abs(a[k] - b[k]) for k in ("accuracy", "macro_f1", "image_balanced_crop_ce")]


def main():
    meta, support, rows, folds = cohort()
    valid = meta["val"]
    sites = np.array([r["location"] for r in rows])
    tm, vm = map(deer.gap.ParentMetrics, (rows, valid))
    tg, vg = map(SequenceGroups, (rows, valid))
    v = read_views(meta, support, "train", False)
    recipe = {"dino2": .75, "bio2": .25}
    sim = mix({k: gram(x,x) for k,x in v.items()}, recipe)
    out = OUT / "camera_bags"
    out.mkdir(exist_ok=True)
    weights = 1 / tm.n[tm.idx] / len(tm.ids)
    best, records = None, []
    for parts in (1, 2, 4, 8):
        for penalty in (.03, .3, 1.5):
            alpha, bias, deployed, oof = crossfit(sim, tm, folds, sites, parts, penalty)
            scale = temperature(oof, tm.crop_y, weights)
            train, held = [tm.get(tg.pool(softmax(x / scale, axis=1)))[0] for x in (deployed, oof)]
            gap = gaps(train, held)
            excess = max(0., gap[0]-.01, gap[1]-.01, .1*(gap[2]-.1))
            row = dict(parts=parts, penalty=penalty, temp=scale, train=train, oof=held, gaps=gap, excess=excess)
            records.append(row)
            key = (-excess, held["macro_f1"], -held["image_balanced_crop_ce"])
            if best is None or key > best[0]:
                best = key, row, alpha, bias
            print(parts, penalty, round(held["macro_f1"],4), [round(x,4) for x in gap], flush=True)
    _, selection, alpha, bias = best
    deer.d.write_json(out/"selection.json", dict(chosen=selection, trials=records, code=deer.d.sha(__file__)))
    ids = [r["crop_id"] for r in rows]
    va_ids = [r["crop_id"] for r in valid]
    deer.probe.atomic_npz(out/"head.npz", alpha=alpha, bias=bias, temperature=selection["temp"], ids=ids,
                          **{k:v[k] for k in recipe})
    valid_features = read_views(meta,support,"val",False)
    with np.load(out/"head.npz") as ck:
        np.testing.assert_array_equal(ck["ids"], ids)
        vk = mix({k:gram(valid_features[k],ck[k]) for k in recipe}, recipe)
        t,vv = [softmax((k@ck["alpha"]+ck["bias"])/ck["temperature"], axis=1) for k in (sim,vk)]
    anchor, val_anchor = c23_focal(meta,support)
    t, vv = .75*t+.25*anchor, .75*vv+.25*val_anchor
    res = dict(selection=selection, test_evaluated=False, modes={})
    cache = dict(focal=vv, train_focal=t, ids=va_ids, train_ids=ids)
    nsites = len(set(r["location"] for r in valid))
    draws = np.random.default_rng(43).multinomial(nsites, np.full(nsites,1/nsites), size=4000)
    for mode in ("single","sequence","neighbor_sequence"):
        def apply(p, split):
            if mode == "neighbor_sequence":
                p = add_peer(p, ids if split=="train" else va_ids, split)
            return (tg if split=="train" else vg).pool(p) if mode!="single" else p
        pred = apply(vv,"val")
        scores, outcome = vm.get(pred)
        row = dict(val=scores, counts=deer.recall_by_class(vm,pred),
                   vs_c23=paired(pred,valid,apply(val_anchor,"val"),draws))
        if mode != "neighbor_sequence" or (OUT/"context/train_evidence.json").exists():
            row["train"] = tm.get(apply(t,"train"))[0]
            row["gaps"] = gaps(row["train"],row["val"])
        res["modes"][mode]=row
        cache[mode+"_crop_scores"] = pred
        cache[mode+"_predicted"] = outcome
        print(mode,row,flush=True)
    deer.probe.atomic_npz(out/"scores.npz", **cache)
    res["checkpoint_sha"] = deer.d.sha(out/"head.npz")
    res["predictions_sha"] = deer.d.sha(out/"scores.npz")
    deer.d.write_json(REPORT/"camera_bags.json",res)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
