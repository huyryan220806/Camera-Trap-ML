"""Test stronger L2 in the C12 head, selecting checkpoints using train sites only."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from c12_species import c11, d, gap, prepare, probe


def fit_one(train, rows, seed):
    weights = np.array([r["sample_weight"] for r in rows])
    weights /= weights.sum()
    sites, site_idx = np.unique([r["location"] for r in rows], return_inverse=True)
    states = []

    def record(step, matrix, temp, losses):
        mean = weights @ losses
        influence = np.bincount(site_idx, weights=weights * (losses - mean))
        se = np.sqrt(len(sites) / (len(sites) - 1) * (influence @ influence))
        states.append((float(mean), float(se), matrix.copy(), float(temp)))

    # The original module's source hash is part of the archived C12 contract.
    with patch.object(c11, "L2", 0.30):
        _, history, stop = c11.fit_heads({"train": train}, {"train": rows}, seed, record)
    best = min(range(len(states)), key=lambda i: states[i][0])
    threshold = sum(states[best][:2])
    chosen = next(i for i, state in enumerate(states) if state[0] <= threshold)
    return states, history, stop, best, chosen, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "original", "padded", "extra", "baseline", "c12", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    rows, class_map, _ = d.load_data(args.kit)
    paths = (args.original, args.padded, args.extra)
    binding = d.read_json(args.c12 / "binding.json")
    if (binding["features"] != [d.read_json(p / "binding.json") for p in paths]
            or binding["dataset"] != d.sha(args.kit / "data/dataset.json")
            or binding["baseline"] != d.sha(args.baseline / "head.npz")):
        raise ValueError("Inputs do not match the original C12 fit")
    with np.load(args.baseline / "head.npz") as checkpoint:
        fixed = dict(checkpoint)
    data = {s: prepare(*(gap.load_cache(p, s, rs) for p in paths), fixed)
            for s, rs in rows.items()}
    metric = {s: gap.ParentMetrics(rs) for s, rs in rows.items()}
    reference = args.c12 / "C12B_1SE_43"
    reference_fit = d.read_json(reference / "fit.json")
    if d.sha(reference / "head.npz") != reference_fit["files"]["head.npz"]:
        raise ValueError("C12 reference head changed")
    with np.load(reference / "head.npz") as head:
        for split, (x, anchor, _) in data.items():
            measured = metric[split].get(c11.probabilities(x, anchor, head))[0]
            if any(abs(v - reference_fit["result"]["metrics"][split][k]) > 1e-7
                   for k, v in measured.items()):
                raise ValueError("Frozen data do not reproduce the C12 checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in c11.SEEDS:
        states, history, stop, best, chosen, threshold = fit_one(data["train"], rows["train"], seed)
        folder = args.out / f"C13_{seed}"
        folder.mkdir(exist_ok=True)
        # Evaluate validation only once the full trajectory and selection are fixed.
        x, prior, _ = data["val"]
        for entry, (_, _, matrix, temp) in zip(history, states, strict=True):
            entry["val"] = metric["val"].get(c11.mix(prior, x @ matrix, temp))[0]
        _, _, matrix, temp = states[chosen]
        probe.atomic_npz(folder / "head.npz", **fixed, linear=matrix, linear_temperature=np.array(temp))
        with np.load(folder / "head.npz") as saved:
            scores = c11.probabilities(x, prior, saved)
        validation = d.metrics_from_logits(torch.from_numpy(np.log(scores)), rows["val"], class_map)
        if any(abs(v - history[chosen]["val"][k]) > 1e-7 for k, v in validation["metrics"].items()):
            raise ValueError("Checkpoint does not reproduce the selected metrics")
        d.write_json(folder / "validation.json", validation)
        d.write_json(folder / "history.json", history)
        d.write_json(folder / "fit.json", dict(
            method=folder.name, L2=0.30, seed=seed, selected_step=chosen+1, oof_min_step=best+1,
            one_se_threshold=threshold, stopped_step=len(history), stop_reason=stop["stop_reason"],
            class_map=class_map, dataset=binding["dataset"], held_locations=stop["held_locations"],
            source=d.sha(__file__), head_code=d.sha(c11.__file__),
            c12_binding=d.sha(args.c12 / "binding.json"), test_evaluated=False,
            files={k: d.sha(folder / k) for k in ("head.npz", "validation.json", "history.json")}))
        print(folder.name, history[chosen], "last", history[-1], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        main()
