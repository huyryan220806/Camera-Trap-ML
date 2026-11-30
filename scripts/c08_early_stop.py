"""Train the standalone C08 head and select a checkpoint by validation macro-F1."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c08_gap as gap
from c08_gap import ParentMetrics, d, mv, probe

# The original one-view fit estimated this temperature in five train-only location folds.
CALIBRATION_SHA = "9607d157ac668f3ea57a78c5d1bd26a0ce0c738cbfd252484e0b6e83d0e61a30"


class PatienceReached(Exception):
    """Stop after evaluating an accepted L-BFGS update."""


def train(rows, cached, temperature, patience):
    x = cached["train"][0][:, 0].astype(np.float64)
    labels = np.array([r["class_id"] for r in rows["train"]])
    weights = np.array([r["sample_weight"] for r in rows["train"]])
    mean, std = probe.standardize_train(x, weights)
    evaluators = {s: ParentMetrics(rows[s]) for s in cached}
    history = []
    best_step, best_score, best_theta = 0, -np.inf, None

    def record(theta):
        nonlocal best_step, best_score, best_theta
        step = len(history)
        entry = {"iteration": step}
        for split, (features, _) in cached.items():
            logits = gap.linear_logits(features, mean, std, theta)
            scores = softmax(logits / temperature, axis=-1).mean(1)
            entry[split] = evaluators[split].get(scores)[0]
        history.append(entry)
        if step == 0:
            return
        score = entry["val"]["macro_f1"]
        if score > best_score:
            best_step, best_score, best_theta = step, score, theta.copy()
        elif step - best_step >= patience:
            raise PatienceReached

    initial = np.zeros((x.shape[1] + 1) * 8)
    record(initial)
    try:
        result = minimize(probe.objective, initial, args=((x - mean) / std, labels,
                          weights / weights.sum(), gap.STRENGTH), method="L-BFGS-B", jac=True,
                          callback=record, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 1000})
        if not result.success:
            raise RuntimeError(result.message)
        reason = "optimizer_converged"
    except PatienceReached:
        reason = "validation_patience"
    if best_theta is None:
        raise RuntimeError("No accepted optimizer update")
    return dict(mean=mean, std=std, theta=best_theta, temperature=np.array(temperature)), history, best_step, reason


def plot(folder, history, best):
    last = history[-1]["iteration"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    fig.subplots_adjust(left=.065, right=.985, top=.77, bottom=.24, wspace=.27)
    fig.suptitle("C08 · Dừng sớm theo macro-F1 validation", x=.065, ha="left", weight="bold", fontsize=16)
    for ax, (key, title, scale) in zip(axes, (("accuracy", "Accuracy (%)", 100),
            ("macro_f1", "Macro-F1 (%)", 100), ("image_balanced_crop_ce", "Cross-entropy", 1))):
        for split, label, color in (("train", "Train", "#17644c"), ("val", "Validation", "#bc482d")):
            values = [r[split][key] * scale for r in history]
            n_images = f"{history[0][split]['images']:,}".replace(",", ".")
            ax.plot(range(len(history)), values, lw=1.9, color=color, label=f"{label} · {n_images} ảnh")
            ax.scatter(best, values[best], color=color, s=24, zorder=4)
        ax.axvline(best, color="#425477", ls="--", lw=1.4, label=f"Chọn bước {best}")
        ax.axvline(last, color="#49423b", ls=":", lw=1.6, label=f"Dừng bước {last}")
        ax.set(title=title, xlabel="Lần cập nhật L-BFGS")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=4)
    fig.savefig(folder/"head_training_history.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "cache", "calibration", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()
    if args.patience < 1 or d.sha(args.calibration) != CALIBRATION_SHA:
        ap.error("Expected positive patience and original C08 fit_one calibration receipt")
    torch.set_num_threads(2)
    source = d.read_json(args.calibration)
    features = d.read_json(args.cache/"binding.json")
    rows, cmap, _ = d.load_data(args.kit)
    if (features["model"] != mv.CHECKPOINT_SHA or features["dataset"] != d.sha(args.kit/"data/dataset.json")
            or features["views"] != [list(v) for v in mv.VIEWS] or features["class_map"] != cmap
            or any(features[k] != source["binding"]["features"][k] for k in
                   ("dataset", "model", "views", "class_map", "source", "base", "multiview", "batch"))
            or source["binding"]["optimizer"] != d.sha(probe.__file__) or source["binding"]["code"] != d.sha(gap.__file__)):
        raise ValueError("Cache, original calibration, kit or C08 source mismatch")
    policy = dict(monitor="val_image_macro_f1", mode="max", patience=args.patience,
                  min_delta=0, ties="keep_earliest", first_candidate=1)
    contract = dict(features=features, code=d.sha(__file__), calibration_sha256=CALIBRATION_SHA,
                    early_stopping=policy, training_views=1, method="C08_head")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/"fit.json").exists():
        fit = d.read_json(out/"fit.json")
        if fit["binding"] != contract:
            raise ValueError("Output belongs to a different fit. Select another --out.")
        if not all(d.sha(out/name) == digest for name, digest in fit["files"].items()):
            raise ValueError("Saved output hash mismatch")
        print((out/"summary.json").read_text(encoding="utf8"))
        return

    cached = {s: gap.load_cache(args.cache, s, rows[s]) for s in ("train", "val")}
    with threadpool_limits(limits=2):
        head, history, best, reason = train(rows, cached, source["train_only_temperature"], args.patience)
        probe.atomic_npz(out/"head.npz", **head)
        with np.load(out/"head.npz", allow_pickle=False) as restored:
            for split, (x, logits) in cached.items():
                standalone, blend = gap.scores(x, softmax(logits.astype(float), axis=-1).mean(1), restored)
                audit = d.metrics_from_logits(torch.from_numpy(np.log(standalone)), rows[split], cmap)
                if any(abs(history[best][split][k] - v) > 1e-7 for k, v in audit["metrics"].items()):
                    raise ValueError("Restored head disagrees with selected update")
                if split == "val":
                    d.write_json(out/"C08_head_validation.json", audit)
                    d.write_json(out/"C08_validation.json",
                                 d.metrics_from_logits(torch.from_numpy(np.log(blend)), rows[split], cmap))
    summary = dict(method="C08_head", rule=policy, selected=history[best], stopped=history[-1],
                   stop_reason=reason, restored_best=True, test_evaluated=False)
    d.write_json(out/"head_history.json", history)
    d.write_json(out/"summary.json", summary)
    plot(out, history, best)
    files = ("head.npz", "head_history.json", "summary.json", "head_training_history.png",
             "C08_validation.json", "C08_head_validation.json")
    d.write_json(out/"fit.json", dict(binding=contract, head_sha256=d.sha(out/"head.npz"),
                 lambda_l2=gap.STRENGTH, train_only_temperature=source["train_only_temperature"],
                 selected_step=best, stopped_step=history[-1]["iteration"], stop_reason=reason,
                 files={name: d.sha(out/name) for name in files}))
    print((out/"summary.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
