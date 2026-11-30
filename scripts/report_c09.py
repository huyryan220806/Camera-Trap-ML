"""Plot the logged C09 fits and compare errors using paired camera locations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, FuncFormatter
from scipy.special import logsumexp


def read(path):
    return json.loads(path.read_bytes())


def chart(folder):
    rows = [r for r in read(folder/"history.json") if r["iteration"] >= 1]
    meta = read(folder/"fit.json")
    x = np.array([r["iteration"] for r in rows])
    best = meta["selected_step"]
    fig, axes = plt.subplots(1, 3, figsize=(13.1, 4.6))
    fig.subplots_adjust(left=.062, right=.985, top=.74, bottom=.22, wspace=.25)
    fixed_head = "official_selected_step" in meta
    title = "C10 · Đối chiếu tại cùng trọng số C08" if fixed_head else f"{folder.name} · Lịch sử huấn luyện"
    fig.text(.061, .93, title, fontsize=18, weight="bold")
    note = "Các head LDA đã được học trên train trước bước 1"
    if folder.name.startswith("C10"):
        note = "Bốn view gốc và hai view giữ tỷ lệ khung hình"
    monitor = "macro-F1 validation C10" if folder.name == "C10-R" else "macro-F1 validation"
    subtitle = (f"Dấu chấm ở bước {best} dùng trọng số của C08   ·   Early stopping chọn bước {meta['official_selected_step']}, dừng ở bước {x[-1]}"
                if fixed_head else f"Chọn bước {best} theo {monitor}   ·   Dừng ở bước {x[-1]}   ·   {note}")
    fig.text(.061, .84, subtitle, fontsize=10)
    curves = (("image_balanced_crop_ce", "Loss (cross-entropy)", 1),
              ("accuracy", "Accuracy", 1), ("macro_f1", "Macro-F1", 1))
    for ax, (k, title, scale) in zip(axes, curves):
        for split, label, color in (("train", "Train", "#204bd4"), ("val", "Validation", "#ce3732")):
            y = np.array([r[split][k] * scale for r in rows])
            ax.plot(x, y, color=color, lw=2, label=label)
            ax.scatter(best, y[x==best], color=color, edgecolor="white", s=35, zorder=4)
        ax.axvline(best, color="#278043", ls="--", lw=1.4, label=f"Trọng số bước {best}")
        if fixed_head:
            official = meta["official_selected_step"]
            ax.axvline(official, color="#666666", ls=":", lw=1.4, label=f"Early stopping · bước {official}")
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Bước cập nhật L-BFGS")
        ax.set_xticks(sorted({1, *range(3,int(x[-1]),3), int(best), int(x[-1])}))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos:f"{value:.3f}".rstrip("0").rstrip(".").replace(".",",")))
        ax.margins(.03,.065)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.savefig(folder/"training_history.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def parent_stats(report, rows):
    if report["crop_ids"] != [r["crop_id"] for r in rows]:
        raise ValueError("Crop order differs")
    ids, parent = np.unique([r["image_id"] for r in rows], return_inverse=True)
    y = np.array([r["class_id"] for r in rows])
    logits = np.asarray(report["crop_logits"])
    ce = logsumexp(logits, axis=1) - logits[np.arange(len(rows)), y]
    losses = np.bincount(parent, weights=ce) / np.bincount(parent)
    by_image = {r["image_id"]:r for r in report["predictions"]}
    preds = np.array([by_image[k]["predicted_class"] for k in ids])
    truth = np.array([by_image[k]["true_class"] for k in ids])
    site = {r["image_id"]:r["location"] for r in rows}
    _, loc = np.unique([site[k] for k in ids], return_inverse=True)
    cm = np.bincount(loc*64 + truth*8 + preds, minlength=(loc.max()+1)*64).reshape(-1,64)
    return losses, preds==truth, loc, cm


def bootstrap(cm, loss_by_site, samples):
    matrices = (samples @ cm).reshape(-1,8,8)
    diag = np.diagonal(matrices,axis1=1,axis2=2)
    denom = matrices.sum(1)+matrices.sum(2)
    n = matrices.sum((1,2))
    return np.column_stack((diag.sum(1)/n,
        np.divide(2*diag,denom,out=np.zeros_like(diag,dtype=float),where=denom!=0).mean(1),
        (samples @ loss_by_site)/n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "kit", "baseline"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.kit/"data/val.jsonl").read_bytes().splitlines()]
    losses, correct, sites, cm = parent_stats(read(args.baseline/"C08_head_validation.json"), rows)
    nsites = len(cm)
    samples = np.random.default_rng(43).multinomial(nsites, np.full(nsites,1/nsites), size=4000)
    boot = bootstrap(cm, np.bincount(sites,weights=losses), samples)
    worst = np.argsort(-losses)[:60]
    audit = dict(validation_locations=nsites, bootstrap_units="paired locations with replacement", replicates=len(boot),
                 baseline_top60_loss_share=losses[worst].sum()/losses.sum(), methods={})
    for method in read(args.out/"comparison.json")["methods"]:
        folder = args.out/method
        other, ok, loc, mat = parent_stats(read(folder/"validation.json"), rows)
        assert np.array_equal(sites, loc)
        delta = bootstrap(mat, np.bincount(loc,weights=other), samples)-boot
        ci = np.quantile(delta,[.025,.975],axis=0)
        audit["methods"][method] = dict(fixed=int((ok & ~correct).sum()), regressions=int((~ok & correct).sum()),
            mean_loss_on_baseline_worst60=float(other[worst].mean()),baseline_worst60_mean_loss=float(losses[worst].mean()),
            paired_95pct={k:ci[:,j].tolist() for j,k in enumerate(("accuracy","macro_f1","image_balanced_crop_ce"))})
        chart(folder)
    (args.out/"paired.json").write_text(json.dumps(audit,indent=2), encoding="utf8")


if __name__=="__main__":
    main()
