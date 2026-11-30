"""Train the C24 combination using only out-of-fold scores from training cameras."""
import argparse
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c23_deer_group as c23
from c24_kernel import OUT, REPORT, cohort, deer
from c19_balanced import SequenceGroups
from report_c15 import paired


def fuse(scores, coefficients):
    logits = np.einsum("nmc,m->nc", np.log(np.clip(scores, 1e-15, 1)), coefficients)
    return softmax(logits, axis=1)


def deployment_files(stage):
    kernel=OUT/("kernel_2026" if stage=="full" else "kernel")
    paths=[kernel/"head.npz",kernel/"selection.json",c23.OUT/"head.npz",deer.OUT/"expanded/head.npz",
           deer.PARENT/"head.npz",c23.OUT/"benchmark/probe_0.npz",deer.PACK/"text.npz",
           deer.ROOT/"outputs/c13_es_20261122/fit/C13_ES_43/head.npz"]
    if stage=="full":
        paths.extend([OUT/"bioclip25/probe.npz",OUT/"dinov3/scores.npz"])
    return {path.relative_to(deer.ROOT).as_posix():deer.d.sha(path) for path in paths}


def learn(scores, y, weights):
    """Regularized logarithmic pooling, fitted without using validation labels."""
    center = np.full(scores.shape[1], 1 / scores.shape[1])
    def loss(coef):
        p = fuse(scores, coef)
        return -weights @ np.log(p[np.arange(len(y)), y].clip(1e-15)) + .01 * np.sum((coef - center)**2)
    sol = minimize(loss, center, method="SLSQP", bounds=[(0., 1.)] * len(center),
                   constraints=[dict(type="eq", fun=lambda c: c.sum() - 1)],
                   options=dict(ftol=1e-10, maxiter=150))
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x


def c23_focal(meta, support):
    prev = deer.d.read_json(c23.REPORT / "metrics.json")
    group_head, pair_head = c23.OUT / "head.npz", deer.OUT / "expanded/head.npz"
    if deer.d.sha(group_head) != prev["head_sha"] or deer.d.sha(pair_head) != prev["pair_sha"]:
        raise ValueError("C23 head binding changed")
    with np.load(deer.PARENT / "head.npz") as parent, np.load(deer.OUT / "support_features.npz") as new:
        a, b = [deer.get_original(meta, split, parent) for split in ("train", "extra")]
        np.testing.assert_array_equal(new["ids"], [r["crop_id"] for r in support])
        x = np.vstack([a[0], b[0], deer.embedding(new)])
        base = np.vstack([a[1], b[1], new["base"]])
    with np.load(group_head) as g, np.load(pair_head) as p:
        group = deer.averaged(x, g["centers"], g["heads"][:, None, :])[:, 0]
        pair = deer.averaged(x, p["centers"], p["heads"][:, None, :])[:, 0]
        train = c23.classify(base, group, pair, float(g["group_weight"]), float(g["species_weight"]))
    with np.load(c23.OUT / "single_validation.npz") as ck:
        return train, ck["crop_scores"]


def add_peer(scores, ids, split):
    path = OUT / "context" / (split + "_evidence.npz")
    binding = deer.d.read_json(path.with_suffix(".json"))
    if binding["sha256"] != deer.d.sha(path) or binding["fraction"] != .25:
        raise ValueError("Peer evidence changed")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        return np.where(f["available"][:, None], .75 * scores + .25 * f["peer"], scores)


def load_branch(file, keys, train_ids, val_ids, folds):
    with np.load(file) as state:
        it, iv, oof, train, val = keys
        np.testing.assert_array_equal(state[it], train_ids)
        np.testing.assert_array_equal(state[iv], val_ids)
        if "folds" in state:
            np.testing.assert_array_equal(state["folds"], folds)
        arrays = [state[k] for k in (oof, train, val)]
    for a, n in zip(arrays, (len(train_ids), len(train_ids), len(val_ids)), strict=True):
        if a.shape != (n, 8) or not np.isfinite(a).all() or a.min() < 0:
            raise ValueError(f"Invalid expert scores in {file}")
        np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)
    return arrays


def run(stage):
    meta, support, rows, folds = cohort()
    valid = meta["val"]
    tr_ids = [r["crop_id"] for r in rows]
    va_ids = [r["crop_id"] for r in valid]
    tm, vm = map(deer.gap.ParentMetrics, (rows, valid))
    tg, vg = map(SequenceGroups, (rows, valid))
    out = OUT / ("fusion_" + stage)
    out.mkdir(parents=True, exist_ok=True)
    shared = ("ids", "val_ids", "oof", "train", "val")
    specs = {
        "kernel": (OUT / ("kernel_2026" if stage == "full" else "kernel") / "predictions.npz", shared),
        "DINOv2": (OUT / "kernel/linear.npz", shared)}
    if stage == "full":
        specs["DINOv3"] = (OUT / "dinov3/scores.npz",
                           ("train_crop_ids", "val_crop_ids", "train_oof", "train_scores", "val_scores"))
        specs["BioCLIP2.5"] = (OUT / "bioclip25/probe.npz",
                               ("train_ids", "ids", "oof_train_scores", "train_scores", "single_crop_scores"))
    branches = [load_branch(path, keys, tr_ids, va_ids, folds) for path, keys in specs.values()]
    oof, train, val = [np.stack(a, axis=1) for a in zip(*branches)]
    weight = 1 / tm.n[tm.idx] / len(tm.ids)
    coef = learn(oof, tm.crop_y, weight)
    files = {k: dict(path=p.relative_to(deer.ROOT).as_posix(), sha256=deer.d.sha(p)) for k,(p,_) in specs.items()}
    deer.d.write_json(out / "head.json", dict(branches=list(specs), coefficients=coef.tolist(),
                      c23_fraction=.25, peer_fraction=.25, sources=files, code=deer.d.sha(__file__),
                      deployment_files=deployment_files(stage), class_map=deer.d.read_json(deer.PACK/"pack.json")["class_map"],
                      c23_head_sha=deer.d.sha(c23.OUT / "head.npz")))
    frozen = deer.d.read_json(out / "head.json")
    core_t, core_v = [fuse(x, frozen["coefficients"]) for x in (train, val)]
    anchor_t, anchor_v = c23_focal(meta, support)
    frac = frozen["c23_fraction"]
    tp, vp = (1 - frac) * core_t + frac * anchor_t, (1 - frac) * core_v + frac * anchor_v
    prev = deer.d.read_json(c23.REPORT / "metrics.json")
    for metric, scores, split in ((tm, anchor_t, "train"), (vm, anchor_v, "val")):
        old = prev["history"]["single"][prev["epoch"]-1][split]
        for key in ("accuracy","macro_f1","image_balanced_crop_ce"):
            np.testing.assert_allclose(metric.get(scores)[0][key], old[key], atol=1e-6)
    refs = {"C23": anchor_v}
    for i, name in enumerate(("DINOv2-L/14", "BioCLIP 2", "SigLIP 2 B/16", "DINOv2 + BioCLIP 2")):
        with np.load(c23.OUT / "benchmark" / f"probe_{i}.npz") as ck:
            np.testing.assert_array_equal(ck["image_ids"], vm.ids)
            np.testing.assert_array_equal(ck["labels"], vm.truth)
            refs[name] = ck["single_crop_scores"]
    if stage == "full":
        refs.update({name: val[:, i] for i, name in enumerate(specs) if name in ("DINOv3", "BioCLIP2.5")})
    n_sites = len({r["location"] for r in valid})
    boot = np.random.default_rng(43).multinomial(n_sites, np.full(n_sites, 1/n_sites), size=4000)
    report = dict(phase=stage, primary="sequence", train_images=len(tm.ids), val_images=len(vm.ids),
                  val_sites=n_sites, weights=frozen, test_evaluated=False, modes={})
    save = dict(ids=va_ids, train_ids=tr_ids, train_focal=tp, focal=vp, core_focal=core_v,
                image_ids=vm.ids, labels=vm.truth)
    for mode in ("single", "sequence", "neighbor_sequence"):
        def transform(p, split):
            if mode == "neighbor_sequence":
                p = add_peer(p, tr_ids if split=="train" else va_ids, split)
            return (tg if split=="train" else vg).pool(p) if mode!="single" else p
        candidate = transform(vp, "val")
        scores, pred = vm.get(candidate)
        info = dict(candidate=scores, counts=deer.recall_by_class(vm, candidate), comparisons={},
                    core=vm.get(transform(core_v,"val"))[0])
        if mode != "neighbor_sequence" or (OUT / "context/train_evidence.json").exists():
            info["train"] = tm.get(transform(tp,"train"))[0]
        for name, ref in refs.items():
            compare = transform(ref, "val")
            info["comparisons"][name] = dict(scores=vm.get(compare)[0], **paired(candidate, valid, compare, boot))
        report["modes"][mode] = info
        save[mode+"_crop_scores"] = candidate
        save[mode+"_predicted"] = pred
    deer.probe.atomic_npz(out/"validation.npz", **save)
    report["predictions_sha"] = deer.d.sha(out/"validation.npz")
    deer.d.write_json(REPORT/("fusion_" + stage + ".json"), report)
    for mode, m in report["modes"].items():
        print(mode, m["candidate"], "train", m.get("train"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("local", "full"), required=True)
    with threadpool_limits(limits=3):
        run(parser.parse_args().stage)
