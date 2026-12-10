"""Stop C13 learning on held-location macro-F1 and restore the selected head."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from c12_species import c11, d, gap, prepare, probe
from c08_early_stop import PatienceReached


def fold_objectives(x, rows, held, variant):
    labels = np.asarray([r["class_id"] for r in rows])
    weights = np.asarray([r["sample_weight"] for r in rows])
    locations = np.asarray([r["location"] for r in rows])
    folds = []
    for fold in range(c11.FOLDS):
        mask = held != fold
        y = labels[mask]
        w = weights[mask].copy()
        if variant == "Site":
            # A parent's crops have total weight one. Counts are numbers of original images.
            _, site = np.unique(locations[mask], return_inverse=True)
            site_class = site * 8 + y
            class_total = np.bincount(y, weights=w, minlength=8)
            w /= np.sqrt(np.bincount(site_class, weights=w)[site_class])
            w *= class_total[y] / np.bincount(y, weights=w, minlength=8)[y]
        features = x[mask, :-1]
        basis = None
        if variant == "7D":
            centers = np.stack([np.average(features[y == c], weights=w[y == c], axis=0) for c in range(8)])
            directions = centers[:-1] - centers[-1]
            if np.linalg.matrix_rank(directions) != 7:
                raise ValueError("Degenerate species centers in this fold")
            basis = np.linalg.qr(directions.T, mode="reduced")[0]
            features = features @ basis
        folds.append((features, y, w / w.sum(), basis))
    return folds


def fit(train, rows, seed, variant, patience, min_delta):
    x = train[0]
    held, sites = c11.group_folds(rows, seed)
    folds = fold_objectives(x, rows, held, variant)
    width = folds[0][0].shape[1] + 1
    metric = gap.ParentMetrics(rows)
    truth = metric.crop_y
    idx = np.arange(len(rows))
    weights = np.asarray([r["sample_weight"] for r in rows])
    weights /= weights.sum()
    ema = np.zeros((width, c11.FOLDS, 8))
    history, states = [], []
    selected, best = 0, -np.inf

    def objective(flat):
        matrix = flat.reshape(ema.shape)
        grad = np.empty_like(matrix)
        loss = 0.
        for k, (features, y, w, _) in enumerate(folds):
            value, g = probe.objective(matrix[:, k, :].ravel(), features, y, w, 0.30)
            loss += value
            grad[:, k, :] = g.reshape(width, 8)
        return loss / c11.FOLDS, grad.ravel() / c11.FOLDS

    def record(flat):
        nonlocal selected, best
        ema[:] = .75 * ema + .25 * flat.reshape(ema.shape)
        if variant == "7D":
            full = np.stack([np.vstack([basis @ ema[:-1, k, :], ema[-1, k, :]])
                             for k, (_, _, _, basis) in enumerate(folds)], axis=1)
        else:
            full = ema
        logits = (x @ full.reshape(x.shape[1], -1)).reshape(-1, c11.FOLDS, 8)[idx, held]

        def ce(log_temp):
            z = logits / np.exp(log_temp)
            return weights @ (logsumexp(z, axis=1) - z[idx, truth])

        scale = minimize_scalar(ce, method="bounded", bounds=np.log([.6, 1.6]))
        if not scale.success:
            raise RuntimeError("Head temperature fit failed")
        temp = float(np.exp(scale.x))
        score = metric.get(softmax(logits / temp, axis=1))[0]["macro_f1"]
        step = len(history) + 1
        states.append((full.mean(axis=1), temp))
        if score > best + min_delta:
            selected, best = step, score
        history.append(dict(iteration=step, head_oof_macro_f1=score,
                            best_monitor=best, wait=step-selected, temperature=temp))
        if step - selected >= patience:
            raise PatienceReached

    try:
        result = minimize(objective, np.zeros(ema.size), jac=True, method="L-BFGS-B", callback=record,
                          options=dict(maxiter=40, ftol=1e-10, gtol=1e-6))
        if not result.success and result.nit != 40:
            raise RuntimeError(result.message)
        reason = "max_updates" if result.nit == 40 else "optimizer_converged"
    except PatienceReached:
        reason = "head_oof_macro_f1_patience"
    if not selected:
        raise RuntimeError("Optimizer recorded no accepted step")
    return history, states, selected, reason, sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "original", "padded", "extra", "baseline", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=.001)
    args = parser.parse_args()
    if args.patience < 1 or not 0 <= args.min_delta < 1:
        parser.error("Require patience >= 1 and 0 <= min-delta < 1")
    rows, cmap, _ = d.load_data(args.kit)
    ds = d.sha(args.kit / "data/dataset.json")
    paths = (args.original, args.padded, args.extra)
    contracts = [d.read_json(p / "binding.json") for p in paths]
    if (any(c["dataset"] != ds or c["class_map"] != cmap or c["model"] != gap.mv.CHECKPOINT_SHA for c in contracts)
            or contracts[0]["views"] != [list(v) for v in gap.mv.VIEWS]
            or "views" in contracts[2] or "context" not in contracts[2]
            or d.sha(args.baseline / "head.npz") != c11.BASE):
        raise ValueError("Unexpected cache or baseline")
    signature = dict(dataset=ds, cache=[d.sha(p/"binding.json") for p in paths], source=d.sha(__file__),
                     baseline=c11.BASE, patience=args.patience, min_delta=args.min_delta, l2=.30)
    receipt = args.out / "binding.json"
    if receipt.exists() and d.read_json(receipt) != signature:
        raise ValueError("Use a separate output folder for a different configuration")
    d.write_json(receipt, signature)
    with np.load(args.baseline / "head.npz") as h:
        fixed = dict(h)
    data = {s:prepare(*(gap.load_cache(p, s, rs) for p in paths), fixed) for s, rs in rows.items()}
    metrics = {s:gap.ParentMetrics(rs) for s, rs in rows.items()}
    for variant in ("original", "Site", "7D"):
        for seed in c11.SEEDS:
            tag = "C13_ES" if variant == "original" else f"C13_ES_{variant}"
            folder = args.out / f"{tag}_{seed}"
            if (folder / "fit.json").is_file():
                meta = d.read_json(folder / "fit.json")
                if meta["binding"] != d.sha(receipt) or any(d.sha(folder / k) != v for k, v in meta["files"].items()):
                    raise ValueError(f"Saved checkpoint changed: {folder}")
                continue
            history, states, chosen, reason, sites = fit(data["train"], rows["train"], seed, variant,
                                                        args.patience, args.min_delta)
            # Both curves describe the actual deployed ensemble. Only the stopping monitor uses held heads.
            for entry, (matrix, temp) in zip(history, states, strict=True):
                for s, (x, anchor, _) in data.items():
                    entry[s] = metrics[s].get(c11.mix(anchor, x @ matrix, temp))[0]
            matrix, temp = states[chosen-1]
            probe.atomic_npz(folder / "head.npz", **fixed, linear=matrix, linear_temperature=np.array(temp))
            with np.load(folder / "head.npz") as saved:
                for s, (x, anchor, _) in data.items():
                    p = c11.probabilities(x, anchor, saved)
                    audit = d.metrics_from_logits(torch.from_numpy(np.log(p)), rows[s], cmap)
                    if any(abs(v - history[chosen-1][s][k]) > 1e-7 for k,v in audit["metrics"].items()):
                        raise ValueError("Restored weights do not reproduce the selected update")
                    if s == "val":
                        d.write_json(folder / "validation.json", audit)
            d.write_json(folder / "history.json", history)
            d.write_json(folder / "fit.json", dict(
                method=tag, seed=seed, variant=variant, selected_step=chosen,
                stopped_step=len(history), stop_reason=reason, patience=args.patience, min_delta=args.min_delta,
                class_map=cmap, dataset=ds, held_locations=sites, binding=d.sha(receipt), test_evaluated=False,
                files={k:d.sha(folder/k) for k in ("head.npz", "history.json", "validation.json")}))
            print(folder.name, chosen, len(history), history[chosen-1]["val"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        main()
