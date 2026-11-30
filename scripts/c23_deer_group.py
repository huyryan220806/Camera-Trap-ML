"""Test a visual deer/non-deer branch, with the C22 species specialist frozen."""
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

import c22_deer as deer
from c19_balanced import SequenceGroups


OUT = deer.ROOT / "outputs/c23"
REPORT = deer.ROOT / "reports/colab/C23"
GROUP_WEIGHT = .5
OTHER = [i for i in range(8) if i not in deer.PAIR]


def fit_group(x, rows, folds):
    parents = deer.gap.ParentMetrics(rows)
    is_deer = np.isin(parents.crop_y, deer.PAIR)
    oof = np.full((len(rows), deer.EPOCHS), np.nan)
    centers, paths = [], []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for fold in range(5):
        held = folds == fold
        training_rows = [r for r, hold in zip(rows, held, strict=True) if not hold]
        if not held.any() or len({r["class_id"] for r in training_rows}) != 8:
            raise ValueError("Incomplete site fold")
        center, path = deer.fit_path(x[~held], is_deer[~held], training_rows, device)
        oof[held] = deer.conditionals(x[held], center, path)
        centers.append(center)
        paths.append(path)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold predictions")
    image_scores = np.zeros((len(parents.ids), deer.EPOCHS))
    np.add.at(image_scores, parents.idx, oof / parents.n[parents.idx, None])
    correct_score = np.where(np.isin(parents.truth, deer.PAIR)[:, None], image_scores, 1-image_scores)
    ce = -np.log(correct_score.clip(1e-8, 1))
    balanced = np.mean([ce[parents.truth == k].mean(0) for k in range(8)], axis=0)
    epoch = int(np.argmin(balanced)) + 1
    return np.stack(centers), np.stack(paths), dict(epoch=epoch, held_ce=balanced.tolist(), device=device)


def classify(base, group_score, species_score, group_weight=GROUP_WEIGHT, species_weight=deer.SHARE):
    """Combine group odds while conserving the eight-class probability mass."""
    a, b = deer.PAIR
    deer_mass = base[:, a] + base[:, b]
    log_odds = (1-group_weight)*logit(deer_mass.clip(1e-10, 1-1e-10))
    log_odds += group_weight*logit(group_score.astype(float).clip(1e-10, 1-1e-10))
    mass = expit(log_odds)
    ratio = np.divide(base[:, b], deer_mass, out=np.full_like(mass, .5), where=deer_mass > 0)
    ratio = (1-species_weight)*ratio + species_weight*species_score
    rest = base[:, OTHER]
    total = rest.sum(1, keepdims=True)
    out = np.empty_like(base)
    out[:, OTHER] = np.divide(rest, total, out=np.full_like(rest, 1/len(OTHER)), where=total > 0)*(1-mass[:, None])
    out[:, a] = mass*(1-ratio)
    out[:, b] = mass*ratio
    return out


def audit_changes(metric, reference, scores, unreachable, draws, rows):
    from report_c15 import paired
    old = metric.get(reference)[1]
    m, new = metric.get(scores)
    correct, prev = new == metric.truth, old == metric.truth
    deer_label = np.isin(metric.truth, deer.PAIR)
    fixed, regressed = correct & ~prev, prev & ~correct
    result = paired(scores, rows, reference, draws)
    result.update(correct=m["correct"], fixed_deer=int(sum(fixed & deer_label)), regressed_deer=int(sum(regressed & deer_label)),
                  fixed_other=int(sum(fixed & ~deer_label)), regressed_other=int(sum(regressed & ~deer_label)),
                  rescued_unreachable=int(sum(correct & unreachable)))
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    prev = deer.d.read_json(deer.REPORT / "metrics.json")
    support = prev["support_binding"]
    pack = deer.d.read_json(deer.PACK / "pack.json")
    head_path = deer.OUT / "expanded/head.npz"
    digest = deer.d.sha
    if (digest(head_path) != prev["runs"]["expanded"]["head"] or digest(deer.PARENT/"head.npz") != support["parent"]
            or digest(deer.OUT/"support_features.npz") != support["sha256"] or digest(deer.DATA/"rows.json") != support["rows"]
            or digest(deer.PACK/"pack.json") != support["pack"] or any(digest(deer.PACK/k)!=v for k,v in pack["files"].items())
            or deer.d.read_json(deer.FEATURES/"binding.json")["pack"] != support["pack"]):
        raise ValueError("C22 source binding mismatch")
    meta = deer.d.read_json(deer.PACK / "rows.json")
    original, valid = meta["train"] + meta["extra"], meta["val"]
    supplement = deer.d.read_json(deer.DATA / "rows.json")
    rows = original + supplement
    for key in ("location","seq_id","image_id","crop_id"):
        if {r[key] for r in rows} & {r[key] for r in valid}:
            raise ValueError(f"Train and validation overlap in {key}")
    with np.load(deer.PARENT/"head.npz") as head, np.load(deer.OUT/"support_features.npz") as new:
        a,b = [deer.get_original(meta, s, head) for s in ("train","extra")]
        np.testing.assert_array_equal(new["ids"], [r["crop_id"] for r in supplement])
        train_x = np.vstack((a[0], b[0], deer.embedding(new)))
        base = np.vstack((a[1], b[1], new["base"]))
    folds = np.array([prev["sites"][r["location"]] for r in rows])
    centers, paths, selection = fit_group(train_x, rows, folds)
    epoch = selection["epoch"]
    deer.d.write_json(OUT/"train_selection.json", selection)
    deer.probe.atomic_npz(OUT/"head.npz", centers=centers, heads=paths[:,epoch-1], group_weight=GROUP_WEIGHT,
                          species_weight=deer.SHARE, pair_sha=digest(head_path), parent_sha=support["parent"])
    with np.load(deer.PARENT/"head.npz") as head, np.load(deer.PARENT/"validation.npz") as saved:
        val_x, val_base = deer.get_original(meta, "val", head)
        np.testing.assert_allclose(val_base, saved["crop_scores"], atol=1e-10, rtol=0)
    with np.load(head_path) as ck:
        pair, val_pair = [deer.averaged(x,ck["centers"],ck["heads"][:,None,:])[:,0] for x in (train_x,val_x)]
    gate, val_gate = [deer.averaged(x, centers, paths) for x in (train_x,val_x)]
    tm, om, vm = map(deer.gap.ParentMetrics, (rows,original,valid))
    tg, vg = map(SequenceGroups, (rows,valid))
    hard = deer.refine(val_base, val_pair)
    old_single = vm.get(val_base)[1]
    any_active = np.bincount(vm.idx,weights=np.isin(val_base.argmax(1),deer.PAIR)) > 0
    unreachable = np.isin(vm.truth,deer.PAIR) & (old_single!=vm.truth) & ~any_active
    ns = len({r["location"] for r in valid})
    draws = np.random.default_rng(43).multinomial(ns, np.full(ns, 1/ns), size=4000)
    histories = {"single":[], "sequence":[]}
    for j in range(deer.EPOCHS):
        p = classify(base, gate[:,j], pair)
        v = classify(val_base, val_gate[:,j], val_pair)
        for mode,tp,vp in (("single",p,v),("sequence",tg.pool(p),vg.pool(v))):
            row = deer.measurement(tm,vm,tp,vp)
            row["original"] = deer.measurement(om,vm,tp[:len(original)],vp)
            histories[mode].append(row)
    audits = {}
    with np.load(OUT/"head.npz") as ck:
        def replay(x, anchor, species):
            group = deer.averaged(x,ck["centers"],ck["heads"][:,None,:])[:,0]
            return classify(anchor,group,species,float(ck["group_weight"]),float(ck["species_weight"]))
        tp = replay(train_x,base,pair)
        vp = replay(val_x,val_base,val_pair)
        for mode in histories:
            def apply(pool, scores):
                return scores if mode=="single" else pool.pool(scores)
            train_scores, val_scores = apply(tg,tp), apply(vg,vp)
            np.testing.assert_allclose(val_scores.sum(1),1,rtol=0,atol=1e-9)
            if val_scores.min()<0 or not np.isfinite(val_scores).all():
                raise ValueError("Invalid class scores")
            ref = apply(vg,hard)
            c22_file = deer.OUT/"expanded"/(mode+"_validation.npz")
            if digest(c22_file)!=prev["runs"]["expanded"]["comparisons"][mode]["sha256"]:
                raise ValueError("C22 reference predictions changed")
            with np.load(c22_file) as old:
                np.testing.assert_array_equal(old["image_ids"],vm.ids)
                np.testing.assert_array_equal(old["labels"],vm.truth)
                np.testing.assert_allclose(old["crop_scores"],ref,rtol=0,atol=1e-6)
            checkpoint = histories[mode][epoch-1]
            for s, metric, pred in (("train",tm,train_scores),("val",vm,val_scores)):
                measured = metric.get(pred)[0]
                for k in deer.KEYS:
                    np.testing.assert_allclose(measured[k],checkpoint[s][k],rtol=0,atol=1e-6)
            audits[mode] = dict(vs_c22=audit_changes(vm,ref,val_scores,unreachable,draws,valid),
                                vs_c16=audit_changes(vm,apply(vg,val_base),val_scores,unreachable,draws,valid))
            deer.probe.atomic_npz(OUT/(mode+"_validation.npz"),image_ids=vm.ids,labels=vm.truth,
                                  predicted=vm.get(val_scores)[1],crop_scores=val_scores)
            print(mode,epoch,checkpoint["val"],checkpoint["original"]["gaps"],checkpoint["gaps"],audits[mode],flush=True)
    deer.d.write_json(REPORT/"metrics.json",dict(epoch=epoch,history=histories,audit=audits,
                 unreachable=int(sum(unreachable)),old_wrong_deer=int(sum(np.isin(vm.truth,deer.PAIR)&(old_single!=vm.truth))),
                 source=prev["support_binding"],pair_sha=digest(head_path),head_sha=digest(OUT/"head.npz"),code=digest(__file__)))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        run()
