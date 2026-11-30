"""Evaluate clock time and animal box geometry on the original train/validation cohorts."""
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from c18_camera import KEYS, c11, d, distances, gap, passes, probe, sequence_weights
from c19_balanced import SequenceGroups
from c20_visual_residual import FEATURES, PACK, PARENT, ROOT, c16_train


DEST = ROOT / "outputs/c21"
REPORT = ROOT / "reports/colab/C21"
LIMITS = np.array([.10, 1., 1.])
PENALTIES = (.005, .025, .10)
EPOCHS = 40


def context(stamp, frame, box):
    """Only hour/minute as stored and the dimensions of the box enter the classifier."""
    circular = np.zeros(6)
    if stamp:
        clock = datetime.fromisoformat(stamp)
        angle = 2*np.pi*(clock.hour + clock.minute/60)/24
        orders = angle*np.arange(1, 4)
        circular = np.r_[np.sin(orders), np.cos(orders)]
    w, h = box
    fw, fh = frame
    if min(w, h, fw, fh) <= 0:
        raise ValueError("Invalid frame or animal box")
    aspect = np.clip(np.log(w/h), -2.5, 2.5)
    size = np.clip(np.log(w*h/(fw*fh)), -8, 0)
    aspect_bins = np.exp(-.5*((aspect - np.arange(-2, 2.1, .5))/.55)**2)
    size_bins = np.exp(-.5*((size - np.arange(-7, 1))/1.1)**2)
    return np.r_[circular, aspect_bins, size_bins, aspect_bins*size/4]


def load_context(db, rows, supplement):
    values = []
    missing = 0
    for row in rows:
        image = row["image_id"]
        stamp, fw, fh, seq, site = db.execute(
            "SELECT datetime,width,height,seq_id,location FROM images WHERE id=?", (image,)
        ).fetchone()
        if (seq, site) != (row["seq_id"], row["location"]):
            raise ValueError("Image metadata mismatch")
        crop = row["crop_id"]
        if crop in supplement:
            x1, y1, x2, y2 = supplement[crop]
        else:
            box_image, bounds = db.execute("SELECT image_id,bbox FROM boxes WHERE id=?",
                                           (crop.removeprefix(image + "_"),)).fetchone()
            if box_image != image:
                raise ValueError("Box attached to wrong image")
            x, y, w, h = json.loads(bounds)
            x1, y1, x2, y2 = max(0,round(x)), max(0,round(y)), min(fw,round(x+w)), min(fh,round(y+h))
        values.append(context(stamp, (fw, fh), (x2-x1, y2-y1)))
        missing += int(not stamp)
    return np.stack(values), missing


def predict(base, x, coeff):
    return softmax(np.log(np.maximum(base, 1e-30)) + x @ coeff, axis=1)


def updates(base, x, rows, penalty):
    labels = np.asarray([r["class_id"] for r in rows])
    weights = sequence_weights(rows)
    coeff = np.zeros((x.shape[1], 8))
    m, v = np.zeros_like(coeff), np.zeros_like(coeff)
    for epoch in range(1, EPOCHS + 1):
        error = predict(base, x, coeff)
        error[np.arange(len(labels)), labels] -= 1
        grad = x.T @ (weights[:, None]*error) + penalty*coeff
        m = .9*m + .1*grad
        v = .999*v + .001*grad**2
        coeff -= .035*(m/(1-.9**epoch))/(np.sqrt(v/(1-.999**epoch)) + 1e-8)
        yield coeff.copy()


def select(base, x, rows, folds):
    # The image backbone is historical. The camera folds cross-fit only the new context head.
    train_measure = gap.ParentMetrics(rows)
    candidates = []
    for strength in PENALTIES:
        held_scores = np.empty((EPOCHS, len(rows), 8))
        for fold in np.unique(folds):
            fit, held = folds != fold, folds == fold
            subset = [r for i, r in enumerate(rows) if fit[i]]
            for step, beta in enumerate(updates(base[fit], x[fit], subset, strength)):
                held_scores[step, held] = predict(base[held], x[held], beta)
        path = list(updates(base, x, rows, strength))
        history = []
        for step, beta in enumerate(path):
            inside = train_measure.get(predict(base, x, beta))[0]
            outside = train_measure.get(held_scores[step])[0]
            delta = distances(inside, outside)
            history.append(dict(epoch=step+1, held=outside, gaps=delta, passes=passes(delta)))
        candidates.append(dict(penalty=strength, path=path, history=history,
                               passed=sum(h["passes"] for h in history)))
    # Reward gap compliance across updates, then out-of-fold F1 and CE.
    chosen = max(candidates, key=lambda c:(c["passed"], np.mean([h["held"]["macro_f1"] for h in c["history"]]),
                                            -np.mean([h["held"][KEYS[0]] for h in c["history"]])))
    selected = max(chosen["history"], key=lambda h:(h["passes"], h["held"]["macro_f1"], -h["held"][KEYS[0]]))
    selection = [dict(penalty=c["penalty"], passed=c["passed"], history=c["history"]) for c in candidates]
    return chosen["path"], dict(penalty=chosen["penalty"], epoch=selected["epoch"], candidates=selection)


def measurement(tm, vm, train_scores, val_scores):
    train = tm.get(train_scores)[0]
    val = vm.get(val_scores)[0]
    delta = distances(train, val)
    return dict(train=train, val=val, gaps=delta, passes=passes(delta))


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    pack = d.read_json(PACK/"pack.json")
    fit = d.read_json(PARENT/"fit.json")
    if (pack["parent_pack"] != fit["binding"]["pack"] or d.sha(PACK/"pack.json") != d.read_json(FEATURES/"binding.json")["pack"]
            or any(d.sha(PACK/k) != v for k,v in pack["files"].items())
            or any(d.sha(PARENT/k) != v for k,v in fit["files"].items())):
        raise ValueError("Feature pack or parent changed")
    meta = d.read_json(PACK/"rows.json")
    rows = meta["train"] + meta["extra"]
    valid = meta["val"]
    for key in ("location","seq_id","image_id","crop_id"):
        if {r[key] for r in rows} & {r[key] for r in valid}:
            raise ValueError(f"Cross-split overlap in {key}")
    supplement = {r["crop_id"]:r["bbox_xyxy"] for r in d.read_json(ROOT/"outputs/c16/extension/candidates.json")}
    db_path = (ROOT/"data/interim/swg.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(db_path, uri=True) as db:
        x, missing_train = load_context(db, rows, supplement)
        xv, missing_val = load_context(db, valid, supplement)
    contexts = DEST/"context.npz"
    probe.atomic_npz(contexts, train=x, val=xv, train_ids=[r["crop_id"] for r in rows], val_ids=[r["crop_id"] for r in valid])
    def anchors(split, head):
        feats = c16_train.load_split(PACK, FEATURES, meta[split], split)
        return {"C13":feats["prior"], "C16":c16_train.predict(feats,head)}
    with np.load(PARENT/"head.npz") as head:
        a, b = [anchors(k,head) for k in ("train","extra")]
    train = {k:np.concatenate((a[k],b[k])) for k in a}
    tm, vm = gap.ParentMetrics(rows), gap.ParentMetrics(valid)
    folds, _ = c11.group_folds(rows, 43)
    selections = {}
    paths = {}
    for name, base in train.items():
        paths[name], selections[name] = select(base, x, rows, folds)
    d.write_json(DEST/"train_selection.json",selections)
    with np.load(PARENT/"head.npz") as head:
        val = anchors("val", head)
    with np.load(PARENT/"validation.npz") as old:
        np.testing.assert_allclose(val["C16"], old["crop_scores"], atol=1e-10, rtol=0)
    result = dict(limits=LIMITS.tolist(), seed=43, missing_clock_crops=[missing_train,missing_val],
                  pack=d.sha(PACK/"pack.json"), context=d.sha(contexts), selection=d.sha(DEST/"train_selection.json"),
                  code=d.sha(__file__), runs={})
    trains, vals = SequenceGroups(rows), SequenceGroups(valid)
    result["context_images"] = [int(np.sum(g.n[g.seq] > 1)) for g in (trains, vals)]
    for name, path in paths.items():
        dest = DEST/name
        dest.mkdir(exist_ok=True)
        epoch = selections[name]["epoch"]
        histories = {"image": [], "sequence": []}
        def both(train_p, val_p):
            return {"image": measurement(tm, vm, train_p, val_p),
                    "sequence": measurement(tm, vm, trains.pool(train_p), vals.pool(val_p))}
        for beta in [None, *path]:
            train_p = train[name] if beta is None else predict(train[name],x,beta)
            val_p = val[name] if beta is None else predict(val[name],xv,beta)
            for mode, record in both(train_p, val_p).items():
                histories[mode].append(record)
        probe.atomic_npz(dest/"head.npz", coeff=path[epoch-1], anchor=name, epoch=epoch)
        with np.load(dest/"head.npz") as ck:
            p = predict(val[name], xv, ck["coeff"])
            check = both(predict(train[name],x,ck["coeff"]),p)
        base_pred = vm.get(val["C16"])[1]
        for mode, scores in (("image", p), ("sequence", vals.pool(p))):
            history = histories[mode]
            for split in ("train", "val"):
                for k in KEYS:
                    np.testing.assert_allclose(check[mode][split][k],history[epoch][split][k],rtol=0,atol=1e-12)
            pred = vm.get(scores)[1]
            val_file = dest/(mode+"_validation.npz")
            probe.atomic_npz(val_file, image_ids=vm.ids, labels=vm.truth, predicted=pred, crop_scores=scores)
            result["runs"][name+"_"+mode] = dict(epoch=epoch, history=history, penalty=selections[name]["penalty"],
                    fixed=int(np.sum((pred==vm.truth)&(base_pred!=vm.truth))),
                    regressed=int(np.sum((pred!=vm.truth)&(base_pred==vm.truth))),
                    head=d.sha(dest/"head.npz"), validation=d.sha(val_file))
            print(name, mode, epoch, history[epoch], sum(row["passes"] for row in history[1:]), flush=True)
    d.write_json(REPORT/"result.json", result)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        run()
