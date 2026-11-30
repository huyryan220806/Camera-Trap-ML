"""Train a nonlinear crop classifier on five disjoint groups of cameras."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c22_deer as deer
from c14_species import temperature
from c19_balanced import SequenceGroups
from benchmark_c23_backbones import fit as fit_linear


OUT = deer.ROOT / "outputs/c24"
REPORT = deer.ROOT / "reports/colab/C24"
BIO = OUT / "bioclip25"


def gram(x, reference):
    similarity = np.clip(x @ reference.T, -1., 1.)
    return .5 * similarity + .5 * np.exp(4 * (similarity - 1))


def ridge_fit(kernel, y, weights, penalty):
    """Solve weighted kernel ridge with an unpenalized intercept."""
    matrix = np.array(kernel, order="F", dtype=np.float64, copy=True)
    matrix.flat[::len(y) + 1] += penalty / weights
    target = np.column_stack((np.eye(8)[y], np.ones(len(y))))
    solution = cho_solve(cho_factor(matrix, overwrite_a=True, check_finite=False),
                         target, check_finite=False)
    bias = solution[:, :8].sum(0) / solution[:, -1].sum()
    return solution[:, :8] - solution[:, -1, None] * bias, bias


def ridge_predict(kernel, alpha, bias):
    return kernel @ alpha + bias


def cohort():
    pack = deer.d.read_json(deer.PACK / "pack.json")
    receipt = deer.d.read_json(deer.OUT / "support_features.json")
    sizes = deer.d.read_json(deer.REPORT / "metrics.json")
    if (deer.d.sha(deer.PACK / "pack.json") != receipt["pack"]
        or deer.d.sha(deer.OUT / "support_features.npz") != receipt["sha256"]
        or deer.d.sha(deer.DATA / "rows.json") != receipt["rows"]
        or any(deer.d.sha(deer.PACK / k) != v for k, v in pack["files"].items())):
        raise ValueError("C22 source data differ from the signed feature pack")
    meta = deer.d.read_json(deer.PACK / "rows.json")
    support = deer.d.read_json(deer.DATA / "rows.json")
    rows = meta["train"] + meta["extra"] + support
    for key in ("image_id", "crop_id", "location", "seq_id"):
        if {r[key] for r in rows} & {r[key] for r in meta["val"]}:
            raise ValueError("Split overlap in " + key)
    folds = np.array([sizes["sites"][r["location"]] for r in rows])
    assert set(folds) == set(range(5))
    return meta, support, rows, folds


def read_views(meta, support, split, modern):
    unit = deer.c16_train.unit
    names = ("train", "extra", "supplement") if split == "train" else ("val",)
    features = {"dino2": [], "bio2": []}
    ids = []
    for name in names:
        if name == "supplement":
            records = support
            with np.load(deer.OUT / "support_features.npz") as part:
                np.testing.assert_array_equal(part["ids"], [r["crop_id"] for r in records])
                values = {k: part[k] for k in ("cls", "patch", "visual")}
        else:
            records = meta[name]
            values = deer.c16_train.load_split(deer.PACK, deer.FEATURES, records, name)
        ids.extend(r["crop_id"] for r in records)
        dino = np.column_stack([unit(values[k].astype(np.float32)) for k in ("cls", "patch")])
        features["dino2"].append(unit(dino))
        features["bio2"].append(unit(values["visual"].astype(np.float32)))
    out = {k: np.vstack(chunks) for k, chunks in features.items()}
    if modern:
        with np.load(BIO / (split + ".npz")) as archive:
            np.testing.assert_array_equal(archive["ids"], ids)
            out["bio25"] = unit(archive["visual"].astype(np.float32))
    for x in out.values():
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
    return out


def mix(kernels, recipe):
    return sum(kernels[k] * weight for k, weight in recipe.items())


def run(modern):
    dest = OUT / ("kernel_2026" if modern else "kernel")
    dest.mkdir(parents=True, exist_ok=True)
    meta, support, rows, folds = cohort()
    metric = deer.gap.ParentMetrics(rows)
    assert len(metric.ids) == 4721
    views = read_views(meta, support, "train", modern)
    kernels = {k: gram(v, v) for k, v in views.items()}
    weights = 1 / metric.n[metric.idx]
    groups = SequenceGroups(rows)
    recipes = [{"dino2": 1.}, {"dino2": .75, "bio2": .25}]
    if modern:
        recipes.extend([{"dino2": .75, "bio25": .25}, {"dino2": .5, "bio25": .5},
                        {"bio25": 1.}])
    candidates = []
    winner = None
    for recipe in recipes:
        matrix = mix(kernels, recipe)
        for penalty in (.03, .3, 3.):
            oof = np.full((len(rows), 8), np.nan)
            for fold in range(5):
                train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                alpha, bias = ridge_fit(matrix[np.ix_(train, train)], metric.crop_y[train],
                                        weights[train], penalty)
                oof[held] = ridge_predict(matrix[np.ix_(held, train)], alpha, bias)
            if not np.isfinite(oof).all():
                raise ValueError("Nonfinite out-of-fold scores")
            scale = temperature(oof, metric.crop_y, weights / weights.sum())
            probs = softmax(oof / scale, axis=1)
            scores, _ = metric.get(groups.pool(probs))
            trial = dict(features=recipe, penalty=penalty, temperature=scale, scores=scores)
            candidates.append(trial)
            rank = (scores["macro_f1"], -scores["image_balanced_crop_ce"])
            if winner is None or rank > winner[0]:
                winner = rank, trial, probs
            print(recipe, penalty, round(scores["macro_f1"], 5), flush=True)
    _, chosen, held_scores = winner
    deer.d.write_json(dest / "selection.json", dict(chosen=chosen, candidates=candidates,
                      folds="frozen C22 train camera groups", source_code=deer.d.sha(__file__)))
    matrix = mix(kernels, chosen["features"])
    alpha, bias = ridge_fit(matrix, metric.crop_y, weights, chosen["penalty"])
    ids = [r["crop_id"] for r in rows]
    deer.probe.atomic_npz(dest / "head.npz", alpha=alpha, bias=bias, ids=ids,
                          temperature=chosen["temperature"], **{k: views[k] for k in chosen["features"]})
    valid_views = read_views(meta, support, "val", modern)
    with np.load(dest / "head.npz") as ck:
        np.testing.assert_array_equal(ck["ids"], ids)
        val_kernel = mix({k: gram(valid_views[k], ck[k]) for k in chosen["features"]}, chosen["features"])
        val = softmax(ridge_predict(val_kernel, ck["alpha"], ck["bias"]) / ck["temperature"], axis=1)
        train = softmax(ridge_predict(matrix, ck["alpha"], ck["bias"]) / ck["temperature"], axis=1)
    deer.probe.atomic_npz(dest / "predictions.npz", ids=ids, val_ids=[r["crop_id"] for r in meta["val"]],
                          folds=folds, oof=held_scores, train=train, val=val)
    if not modern:
        # Recompute OOF scores for the actual C23 DINOv2 baseline for late fusion.
        c = deer.d.read_json(deer.ROOT / "reports/colab/C23/benchmark_verified.json")["models"]["DINOv2-L/14"]["C"]
        dino = views["dino2"].astype(float)
        oof = np.zeros((len(rows), 8))
        for f in range(5):
            use = folds != f
            model = fit_linear(dino[use], metric.crop_y[use], weights[use], c)
            oof[~use] = model.predict_proba(dino[~use])
        with np.load(deer.ROOT / "outputs/c23/benchmark/probe_0.npz") as saved:
            train = softmax(dino @ saved["coef"].T + saved["intercept"], axis=1)
            original = saved["single_crop_scores"]
            np.testing.assert_allclose(softmax(valid_views["dino2"] @ saved["coef"].T + saved["intercept"],
                                               axis=1), original, atol=2e-6)
        deer.probe.atomic_npz(dest / "linear.npz", ids=ids, val_ids=[r["crop_id"] for r in meta["val"]],
                              folds=folds, oof=oof, train=train, val=original)
    print("Saved predictions", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modern", action="store_true", help="Also use BioCLIP 2.5 features")
    with threadpool_limits(limits=3):
        run(parser.parse_args().modern)
