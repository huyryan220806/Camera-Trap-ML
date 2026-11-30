"""Fit a location-cross-fitted CLS head, evaluate paired gaps, or predict a new crop."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training import colab_dino_multiview as mv
from src.training import colab_dino_pool_probe as probe

d = mv.d
STRENGTH, SEED, FOLDS = 0.3, 43, 5


def load_cache(cache, split, rows):
    features, logits, crop_ids = [], [], []
    for path in sorted((cache/split).glob("*.npz")):
        receipt = d.read_json(path.with_suffix(".json"))
        if d.sha(path) != receipt["sha256"]:
            raise ValueError(f"Invalid cached data: {path}")
        crop_ids.extend(receipt["crop_ids"])
        with np.load(path, allow_pickle=False) as chunk:
            features.append(chunk["cls"])
            logits.append(chunk["logits"])
    if crop_ids != [r["crop_id"] for r in rows]:
        raise ValueError(f"Incomplete or reordered {split} feature cache")
    return np.concatenate(features), np.concatenate(logits)


def train_linear(x, y, weight, save_path=False):
    if x.ndim == 3:
        # Each crop keeps its original total weight across its training views.
        n_views = x.shape[1]
        x = x.reshape(-1, x.shape[-1])
        y = np.repeat(y, n_views)
        weight = np.repeat(weight / n_views, n_views)
    mean, std = probe.standardize_train(x, weight)
    normalized = (x - mean) / std
    initial = np.zeros((x.shape[1] + 1) * 8)
    steps = [initial] if save_path else []
    result = minimize(probe.objective, initial, args=(normalized, y, weight / weight.sum(), STRENGTH),
                      jac=True, method="L-BFGS-B", callback=(lambda v: steps.append(v.copy())) if save_path else None,
                      options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 1000})
    if not result.success:
        raise ValueError(result.message)
    return mean, std, result.x, steps


def linear_logits(features, mean, std, theta):
    # Combine scaler and affine layer once. Equivalent for any number of views.
    weight = theta[:-8].reshape(len(mean), 8) / std[:, None]
    bias = theta[-8:] - mean @ weight
    return features @ weight + bias


def fit_on_train(rows, features, folder, binding, training_views):
    y = np.array([r["class_id"] for r in rows])
    weight = np.array([r["sample_weight"] for r in rows])
    parents = {r["image_id"]: r for r in rows}
    groups = np.array([r["location"] for r in parents.values()])
    classes = np.array([r["class_id"] for r in parents.values()])
    crop_locations = np.array([r["location"] for r in rows])
    info = []
    counts = np.zeros(len(y), dtype=int)
    oof = np.empty((len(y), features.shape[1], 8))
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    x = features[:, :training_views].astype(np.float64)
    for _, held_parents in splitter.split(classes, classes, groups):
        locations = set(groups[held_parents].tolist())
        held = np.isin(crop_locations, list(locations))
        if locations.intersection(crop_locations[~held]) or set(y[~held]) != set(range(8)):
            raise ValueError("Invalid training fold")
        mean, std, theta, _ = train_linear(x[~held], y[~held], weight[~held])
        oof[held] = linear_logits(features[held], mean, std, theta)
        counts[held] += 1
        info.append({"held_locations": sorted(locations), "held_crops": int(held.sum())})
    if not (counts == 1).all():
        raise ValueError("Cross-fit coverage is incomplete")

    def heldout_ce(log_temperature):
        probabilities = softmax(oof / np.exp(log_temperature), axis=-1).mean(1)
        return np.average(-np.log(probabilities[np.arange(len(y)), y].clip(1e-300)), weights=weight)
    scale = minimize_scalar(heldout_ce, method="bounded", bounds=(np.log(.2), np.log(5.)),
                            options={"xatol": 1e-7})
    if not scale.success or not np.isfinite(scale.fun):
        raise ValueError("Train-only temperature fit failed")
    temp = float(np.exp(scale.x))
    mean, std, theta, steps = train_linear(x, y, weight, save_path=True)
    probe.atomic_npz(folder/"head.npz", mean=mean, std=std, theta=theta, temperature=np.array(temp))
    probe.atomic_npz(folder/"trajectory.npz", theta=np.stack(steps))
    d.write_json(folder/"fit.json", dict(binding=binding, lambda_l2=STRENGTH, seed=SEED, folds=info, training_views=training_views,
                 train_only_temperature=temp, heldout_head_ce_before=heldout_ce(0.),
                 heldout_head_ce_after=scale.fun, iterations=len(steps)-1,
                 head_sha256=d.sha(folder/"head.npz"), trajectory_sha256=d.sha(folder/"trajectory.npz")))


def scores(features, native, head, theta=None):
    calibrated = linear_logits(features, head["mean"], head["std"],
                               head["theta"] if theta is None else theta) / head["temperature"]
    new = softmax(calibrated, axis=-1).mean(1)
    return new, (native + new) / 2


class ParentMetrics:
    def __init__(self, rows):
        self.ids, self.idx = np.unique([r["image_id"] for r in rows], return_inverse=True)
        self.crop_y = np.array([r["class_id"] for r in rows])
        self.n = np.bincount(self.idx)
        self.truth = np.zeros(len(self.ids), dtype=int)
        self.truth[self.idx] = self.crop_y
        if not (self.truth[self.idx] == self.crop_y).all():
            raise ValueError("Mixed labels in parent")

    def get(self, probabilities):
        parent = np.zeros((len(self.ids), 8))
        np.add.at(parent, self.idx, probabilities)
        prediction = parent.argmax(1)
        cm = np.bincount(self.truth * 8 + prediction, minlength=64).reshape(8, 8)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(8), where=denom != 0)
        loss = -np.log(probabilities[np.arange(len(self.crop_y)), self.crop_y].clip(1e-300))
        metrics = dict(accuracy=float(np.mean(prediction == self.truth)), macro_f1=float(f1.mean()),
                       image_balanced_crop_ce=float(np.sum(loss / self.n[self.idx])/len(self.ids)),
                       images=len(self.ids), crops=len(self.crop_y), correct=int(np.trace(cm)))
        return metrics, prediction


def evaluate(cache, folder, rows, features, binding, head):
    all_metrics, all_predictions, history, head_history = {}, {}, [], []
    fit = d.read_json(folder/"fit.json")
    with np.load(folder/"trajectory.npz") as trajectory:
        steps = trajectory["theta"]
    for split in ("train", "val"):
        x, raw = features if split == "train" else load_cache(cache, split, rows[split])
        native_views = softmax(raw.astype(np.float64), axis=-1)
        native = native_views.mean(1)
        new, mixture = scores(x, native, head)
        methods = {"C05A": native_views[:,0], "C07TTA": native, "C08_head": new, "C08": mixture}
        evaluator = ParentMetrics(rows[split])
        all_metrics[split] = {}
        for name, probabilities in methods.items():
            m, pred = evaluator.get(probabilities)
            audit = d.metrics_from_logits(torch.from_numpy(np.log(probabilities)), rows[split], binding["class_map"])
            for key in audit["metrics"]:
                if abs(audit["metrics"][key] - m[key]) > 1e-7:
                    raise ValueError(f"Metric mismatch {split} {name} {key}")
            all_metrics[split][name] = m
            if split == "val":
                all_predictions[name] = pred
                if name in ("C08", "C08_head"):
                    d.write_json(folder/(name+"_validation.json"), audit)
        for i, step in enumerate(steps):
            head_only, mixed = scores(x, native, head, step)
            if split == "train":
                history.append({"iteration": i})
                head_history.append({"iteration": i})
            history[i][split] = evaluator.get(mixed)[0]
            head_history[i][split] = evaluator.get(head_only)[0]
    summary = {}
    for name in methods:
        tr, va = all_metrics["train"][name], all_metrics["val"][name]
        original = all_predictions["C07TTA"]
        pred = all_predictions[name]
        summary[name] = dict(train=tr, validation=va, gaps=dict(
            accuracy_pp=abs(tr["accuracy"]-va["accuracy"])*100,
            macro_f1_pp=abs(tr["macro_f1"]-va["macro_f1"])*100,
            ce=abs(tr["image_balanced_crop_ce"]-va["image_balanced_crop_ce"])),
            validation_fixed_vs_C07TTA=int(((original != evaluator.truth) & (pred == evaluator.truth)).sum()),
            validation_new_errors_vs_C07TTA=int(((original == evaluator.truth) & (pred != evaluator.truth)).sum()))
    d.write_json(folder/"summary.json", dict(methods=summary, temperature=fit["train_only_temperature"],
                 test_evaluated=False, metrics_recalculated=True))
    d.write_json(folder/"history.json", history)
    d.write_json(folder/"head_history.json", head_history)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--training-views", type=int, choices=(1,4), default=1)
    args = ap.parse_args()
    torch.set_num_threads(2)
    binding = d.read_json(args.cache/"binding.json")
    if (binding["model"] != mv.CHECKPOINT_SHA or binding["dataset"] != d.sha(args.kit/"data/dataset.json")
            or binding["views"] != list(map(list,mv.VIEWS))):
        raise ValueError("Invalid feature contract")
    rows, cmap, _ = d.load_data(args.kit)
    if cmap != binding["class_map"]:
        raise ValueError("Class map mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    contract = dict(features=binding, code=d.sha(__file__), optimizer=d.sha(probe.__file__),
                    training_views=args.training_views)
    features = load_cache(args.cache, "train", rows["train"])
    with threadpool_limits(limits=2):
        if (args.out/"fit.json").exists():
            fit = d.read_json(args.out/"fit.json")
            if (fit["binding"] != contract or fit["head_sha256"] != d.sha(args.out/"head.npz")
                    or fit["trajectory_sha256"] != d.sha(args.out/"trajectory.npz")):
                raise ValueError("Existing fit has a different binding")
        else:
            fit_on_train(rows["train"], features[0], args.out, contract, args.training_views)
        with np.load(args.out/"head.npz", allow_pickle=False) as head:
            evaluate(args.cache, args.out, rows, features, binding, head)


if __name__ == "__main__":
    main()
