"""C26 figure from the real logs: nested-fold and deployment epoch selection, train vs held-out cameras."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from c25_figures import BLUE, ORANGE, MUTED  # noqa: F401  (also applies the shared style)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    oof = json.loads((a.root / "outputs/c26/oof/oof.json").read_bytes())
    dep = json.loads((a.root / "outputs/c26/model/deploy.json").read_bytes())
    runs = [(f"fold {r['outer_fold']}", r["select_history"], r["selected_epoch"]) for r in oof["folds"]]
    runs.append(("triển khai", dep["select_history"], dep["selected_epoch"]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (name, h, best) in enumerate(runs):
        e = [r["epoch"] for r in h]
        deploy = name.startswith("triển")
        style = dict(color=BLUE if not deploy else "#0b0b0b", alpha=1 if deploy else .3 + .12 * i, marker="o", ms=3)
        ax[0].plot(e, [r["training_objective"] for r in h], **style)
        style["color"] = ORANGE if not deploy else "#0b0b0b"
        ax[1].plot(e, [100 * r["holdout_macro_f1"] for r in h], **style)
        ax[1].plot(best, 100 * h[best - 1]["holdout_macro_f1"], "o", ms=8, mfc="none", mec=MUTED, mew=1.2)
        ax[1].annotate(f"{name}→{best}", (e[-1], 100 * h[-1]["holdout_macro_f1"]), xytext=(4, -9 if deploy else 0),
                       textcoords="offset points", fontsize=7, color=MUTED, va="center")
    ax[0].set_title("CE huấn luyện trên camera train", fontsize=10, loc="left")
    ax[1].set_title("Macro-F1 trên camera giữ lại (%)", fontsize=10, loc="left")
    for x in ax:
        x.set_xlabel("epoch")
    fig.suptitle("C26 · 03 + token khung lân cận · log chọn epoch (đen: mô hình triển khai)", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    a.dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.dest / "c26_epoch_histories.png", dpi=150)
    print("saved", a.dest / "c26_epoch_histories.png")


if __name__ == "__main__":
    main()
