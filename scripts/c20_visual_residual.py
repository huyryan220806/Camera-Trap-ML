"""Evaluate a fixed 90% C16 blend with an image-only SigLIP head on the locked splits."""
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c16_train
from c18_camera import KEYS, c11, d, distances, gap, passes, probe, sequence_weights, unit
from c18_siglip_views import WEIGHTS
from c19_balanced import SequenceGroups


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "outputs/c16/expanded/pack"
FEATURES = PACK.parent / "features"
SIG = ROOT / "outputs/c18/sig_features"
PARENT = ROOT / "outputs/c16/fit/C16_43"
OUT = ROOT / "outputs/c20/seed43"
REPORT = ROOT / "reports/colab/C20"
EPOCHS = 40
AUX_SHARE = .10
MODES = ("single", "sequence")


def load_scores(split, rows, checkpoint):
    features = c16_train.load_split(PACK, FEATURES, rows, split)
    parent = c16_train.predict(features, checkpoint)
    path = SIG / (split + ".npz")
    if d.sha(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Changed SigLIP features for {split}")
    with np.load(path) as file:
        if not np.array_equal(file["ids"], [r["crop_id"] for r in rows]):
            raise ValueError(f"SigLIP crop order differs for {split}")
        image = unit(file["visual"].astype(np.float64))
    return parent, image


def design(x, center):
    return 12 * unit(x - center)


def fit_path(x, rows, weights):
    """One full-batch Adam update per epoch on weighted, L2-regularized softmax loss."""
    labels = np.asarray([r["class_id"] for r in rows])
    theta = np.zeros((x.shape[1] + 1, 8))
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    for epoch in range(1, EPOCHS + 1):
        residual = softmax(x @ theta[:-1] + theta[-1], axis=1)
        residual[np.arange(len(labels)), labels] -= 1
        residual *= weights[:, None]
        gradient = np.vstack((x.T @ residual + .001 * theta[:-1], residual.sum(axis=0)))
        m = .9 * m + .1 * gradient
        v = .999 * v + .001 * gradient ** 2
        theta -= .015 * (m / (1 - .9 ** epoch)) / (np.sqrt(v / (1 - .999 ** epoch)) + 1e-8)
        yield theta.copy()


def image_scores(x, centers, heads):
    return np.mean([softmax(design(x, center) @ head[:-1] + head[-1], axis=1)
                    for center, head in zip(centers, heads, strict=True)], axis=0)


class Fusion:
    def __init__(self, parent, rows):
        self.parent = parent
        groups = SequenceGroups(rows)
        self.multiple = groups.n[groups.seq[groups.idx]] > 1
        # pool averages this crop with the mean of OTHER images in the sequence.
        self.neighbors = 2 * groups.pool(parent) - parent

    def scores(self, auxiliary, share=AUX_SHARE):
        single = (1 - share) * self.parent + share * auxiliary
        # With another frame, divide the auxiliary budget between visual cues.
        extra = np.where(self.multiple[:, None], .5 * (auxiliary + self.neighbors), auxiliary)
        return {"single": single, "sequence": (1 - share) * self.parent + share * extra}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    pack = d.read_json(PACK / "pack.json")
    fit = d.read_json(PARENT / "fit.json")
    binding = d.read_json(SIG / "binding.json")
    pack_hash = d.sha(PACK / "pack.json")
    if (pack["parent_pack"] != fit["binding"]["pack"] or binding["weights"] != WEIGHTS
            or binding["pack"] != pack_hash or d.read_json(FEATURES / "binding.json")["pack"] != pack_hash
            or any(d.sha(PACK / k) != v for k, v in pack["files"].items())
            or any(d.sha(PARENT / k) != v for k, v in fit["files"].items())):
        raise ValueError("Invalid features, parent model or evaluation pack")
    meta = d.read_json(PACK / "rows.json")
    rows, valid = meta["train"] + meta["extra"], meta["val"]
    for key in ("location", "seq_id", "image_id", "crop_id"):
        if {r[key] for r in rows} & {r[key] for r in valid}:
            raise ValueError(f"Train/validation overlap in {key}")
    with np.load(PARENT / "head.npz") as head:
        a, b = (load_scores(split, meta[split], head) for split in ("train", "extra"))
        train_parent, x = (np.concatenate((a[i], b[i])) for i in (0, 1))
        parent_weights = dict(zip(head["names"].tolist(), head["weights"].tolist(), strict=True))
    tm = gap.ParentMetrics(rows)
    folds, cameras = c11.group_folds(rows, 43)
    oof = np.zeros((EPOCHS, len(rows), 8))
    centers, paths = [], []
    for fold in range(len(cameras)):
        keep, held = folds != fold, folds == fold
        rs = [row for i, row in enumerate(rows) if keep[i]]
        weights = sequence_weights(rs)
        center = np.average(x[keep], axis=0, weights=weights)
        path = np.stack(list(fit_path(design(x[keep], center), rs, weights)))
        xx = design(x[held], center)
        for e, head in enumerate(path):
            oof[e, held] = softmax(xx @ head[:-1] + head[-1], axis=1)
        centers.append(center)
        paths.append(path)
    oof_ce = [tm.get(p)[0][KEYS[0]] for p in oof]
    best = int(np.argmin(oof_ce))
    paths = np.stack(paths, axis=1)
    probe.atomic_npz(OUT / "head.npz", centers=np.stack(centers), heads=paths[best], share=AUX_SHARE)
    d.write_json(OUT / "selection.json", dict(epoch=best + 1, oof_ce=oof_ce, validation_used=False,
                 fold_locations=cameras, pack_sha256=pack_hash, c16_sha256=d.sha(PARENT / "head.npz")))

    with np.load(PARENT / "head.npz") as head:
        val_parent, val_x = load_scores("val", valid, head)
    vm = gap.ParentMetrics(valid)
    base_val, base_pred = vm.get(val_parent)
    with np.load(PARENT / "validation.npz") as saved:
        np.testing.assert_allclose(val_parent, saved["crop_scores"], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(vm.ids, saved["image_ids"])
        np.testing.assert_array_equal(base_pred, saved["predicted"])
    tf, vf = Fusion(train_parent, rows), Fusion(val_parent, valid)
    baseline = dict(train=tm.get(train_parent)[0], val=base_val)
    baseline["gaps"] = distances(baseline["train"], base_val)
    curves = {mode: [] for mode in MODES}
    for e, heads in enumerate(paths, 1):
        train_scores = tf.scores(image_scores(x, centers, heads))
        val_scores = vf.scores(image_scores(val_x, centers, heads))
        for mode in MODES:
            train_metrics = tm.get(train_scores[mode])[0]
            val_metrics = vm.get(val_scores[mode])[0]
            delta = distances(train_metrics, val_metrics)
            curves[mode].append(dict(epoch=e, train=train_metrics, val=val_metrics,
                                     gaps=delta, within_010=passes(delta)))

    changes = {}
    with np.load(OUT / "head.npz") as saved:
        for label, xx, fusion, metric in (("train", x, tf, tm), ("val", val_x, vf, vm)):
            scores = fusion.scores(image_scores(xx, saved["centers"], saved["heads"]), float(saved["share"]))
            np.testing.assert_allclose(scores["single"][~fusion.multiple], scores["sequence"][~fusion.multiple])
            for mode, probabilities in scores.items():
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-10)
                np.testing.assert_array_less(-1e-12, probabilities)
                m, pred = metric.get(probabilities)
                for k, value in m.items():
                    np.testing.assert_allclose(value, curves[mode][best][label][k], rtol=0, atol=1e-9)
                if label == "val":
                    corrected = (base_pred != vm.truth) & (pred == vm.truth)
                    regressed = (base_pred == vm.truth) & (pred != vm.truth)
                    changes[mode] = dict(corrected=int(corrected.sum()), regressed=int(regressed.sum()))
                    probe.atomic_npz(OUT / (mode + "_validation.npz"), crop_scores=probabilities,
                                     image_ids=vm.ids, labels=vm.truth, predicted=pred)
    results = dict(epoch=best + 1, seed=43, baseline=baseline, curves=curves, changes=changes,
                   parent_weights=parent_weights, auxiliary_share=AUX_SHARE,
                   validation_images_with_context=len({r["image_id"] for r,b in zip(valid, vf.multiple) if b}),
                   sha256={name:d.sha(OUT / name) for name in ("head.npz", "selection.json", "single_validation.npz",
                                                                "sequence_validation.npz")})
    d.write_json(REPORT / "result.json", results)
    for mode in MODES:
        print(mode, "epoch", best + 1, curves[mode][best], changes[mode], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        run()
