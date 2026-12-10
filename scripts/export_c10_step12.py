"""Compare C08 and C10 at the exact same fixed C08 head, separately from early stopping."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from c10_species import BASE_SHA, LINEAR, d, gap, probe, six_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit","cache","padded","baseline","run"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    meta = d.read_json(args.run/"C10/fit.json")
    baseline = d.read_json(args.baseline/"fit.json")
    rows, cmap, _ = d.load_data(args.kit)
    contract = d.read_json(args.run/"binding.json")
    if (baseline["selected_step"]!=12 or d.sha(args.baseline/"head.npz")!=BASE_SHA
            or contract["original"]!=d.read_json(args.cache/"binding.json")
            or contract["padded"]!=d.read_json(args.padded/"binding.json")
            or d.sha(args.kit/"data/dataset.json")!=meta["dataset"]):
        raise ValueError("Experiment and baseline are not bound to the same inputs")
    path = args.run/"C10_step12"
    path.mkdir(parents=True,exist_ok=True)
    history = d.read_json(args.run/"C10/history.json")
    if len(history)<=12:
        raise ValueError("C10 stopped before the fixed comparison step")
    with np.load(args.baseline/"head.npz") as old:
        probe.atomic_npz(path/"head.npz",**{k:old[k] for k in LINEAR},six_view_theta=old["theta"])
    with np.load(path/"head.npz") as head, threadpool_limits(limits=2):
        for s in rows:
            orig,_ = gap.load_cache(args.cache,s,rows[s])
            padded,raw = gap.load_cache(args.padded,s,rows[s])
            p = six_view((orig,padded,softmax(raw.astype(float),axis=-1).mean(1)),head,head["six_view_theta"])
            audit = d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
            if any(abs(v-history[12][s][k])>1e-7 for k,v in audit["metrics"].items()):
                raise ValueError("C08 head does not reproduce the observed C10 step 12")
            if s=="val":
                d.write_json(path/"validation.json",audit)
    d.write_json(path/"history.json",history)
    d.write_json(path/"fit.json",dict(meta,head_sha256=d.sha(path/"head.npz"),
                 validation_sha256=d.sha(path/"validation.json"), selected_step=12,
                 official_selected_step=meta["selected_step"], monitor="fixed C08 checkpoint",
                 selection="retrospective fixed-head comparison using the exact C08 step 12 weights"))
    summary = d.read_json(args.run/"comparison.json")
    summary["methods"]["C10_step12"] = history[12]
    summary["fixed_head_comparison"] = "C10_step12 uses six-view inference on the original C08 weights, analysed after C10."
    d.write_json(args.run/"comparison.json",summary)


if __name__ == "__main__":
    main()
