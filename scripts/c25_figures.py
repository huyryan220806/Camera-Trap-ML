"""C25 figures from the real logs: w curve (train camera-held vs validation after lock),
03 nested-fold epoch histories, and the train-validation gap of the deployed checkpoints."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    model = a.root / "outputs/c25/model"
    lock = json.loads((model / "locked_config.json").read_bytes())
    rep = json.loads((model / "metrics.json").read_bytes())
    oof = json.loads((a.root / "outputs/c25/mca_oof/mca_oof.json").read_bytes())
    a.dest.mkdir(parents=True, exist_ok=True)
    w = lock["w"]

    tr, va = lock["train_oof_curve"], rep["validation_w_curve_after_lock"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (key, label) in enumerate((("macro_f1", "Macro-F1 (%)"), ("ce", "Cross-entropy"))):
        scale = 100 if key == "macro_f1" else 1
        ax[i].plot([r["w"] for r in tr], [scale * r[key] for r in tr], color=BLUE, marker="o", ms=4,
                   label="Train, ngoài fold camera (dùng để chọn w)")
        ax[i].plot([r["w"] for r in va], [scale * r[key] for r in va], color=ORANGE, marker="o", ms=4,
                   label="Validation (chấm sau khi khóa w)")
        ax[i].axvline(w, color=MUTED, ls="--", lw=1)
        ax[i].set_xlabel("w  (0 = lõi C24, 1 = phiên 03)")
        ax[i].set_ylabel(label)
    ax[0].annotate(f"w khóa = {w:.2f}", (w, ax[0].get_ylim()[0]), xytext=(4, 6), textcoords="offset points", color=MUTED)
    ax[0].legend(loc="lower center", frameon=False, fontsize=8)
    fig.suptitle("C25 · trọng số trộn C24 lõi + 03", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(a.dest / "w_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for rec in oof["folds"]:
        h = rec["select_history"]
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["training_objective"] for r in h], color=BLUE, alpha=.35 + .13 * rec["outer_fold"], marker="o", ms=3)
        ax[1].plot(e, [100 * r["holdout_macro_f1"] for r in h], color=ORANGE, alpha=.35 + .13 * rec["outer_fold"], marker="o", ms=3)
        sel = h[rec["selected_epoch"] - 1]
        ax[1].plot(rec["selected_epoch"], 100 * sel["holdout_macro_f1"], "o", ms=8, mfc="none", mec=MUTED, mew=1.2)
        ax[1].annotate(f"fold {rec['outer_fold']}→{rec['selected_epoch']}", (e[-1], 100 * h[-1]["holdout_macro_f1"]),
                       xytext=(4, 0), textcoords="offset points", fontsize=7, color=MUTED, va="center")
    ax[0].set_title("CE huấn luyện (train của fold)", fontsize=10, loc="left")
    ax[1].set_title("Macro-F1 trên camera giữ lại bên trong", fontsize=10, loc="left")
    for x in ax:
        x.set_xlabel("epoch")
    ax[1].set_ylabel("%")
    fig.suptitle("Phiên 03 lồng fold · log thực của bước chọn epoch (5 fold ngoài)", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(a.dest / "mca_fold_histories.png", dpi=150)
    plt.close(fig)

    gap = rep["train_validation_gap"]
    names = [n for n in ("C24 core", "03", "C25") if n in gap]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for i, (key, label, s) in enumerate((("accuracy", "Accuracy (%)", 100), ("macro_f1", "Macro-F1 (%)", 100), ("ce", "CE", 1))):
        for j, n in enumerate(names):
            for k, (split, color) in enumerate((("train", BLUE), ("validation", ORANGE))):
                v = s * gap[n][split][key]
                ax[i].bar(j + (k - .5) * .38, v, width=.36, color=color, label=("Train (checkpoint cuối, eval)" if split == "train" else "Validation") if j == 0 and i == 0 else None)
                ax[i].annotate(f"{v:.2f}" if s == 100 else f"{v:.3f}", (j + (k - .5) * .38, v), ha="center", va="bottom", fontsize=7, color=MUTED)
        ax[i].set_xticks(range(len(names)), names)
        ax[i].set_title(label, fontsize=10, loc="left")
        if s == 100:
            lo = min(s * gap[n][sp][key] for n in names for sp in ("train", "validation"))
            ax[i].set_ylim(max(0, lo - 3), 100.5)
    fig.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Chênh train–validation của checkpoint triển khai", x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(a.dest / "train_val_gap.png", dpi=150)
    plt.close(fig)
    print("figures in", a.dest)


if __name__ == "__main__":
    main()
