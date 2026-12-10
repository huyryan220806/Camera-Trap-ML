"""Compare the real C12 and C13 learning curves using shared scales."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np


def load(folder, filename):
    return json.loads((folder / filename).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("c12", "c13", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = ("accuracy", "macro_f1", "image_balanced_crop_ce")
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6), sharex=True, sharey="col", layout="constrained")
    audit = {}
    for i, (family, root, prefix) in enumerate((("C12B", args.c12, "C12B_1SE_"), ("C13", args.c13, "C13_"))):
        by_seed = []
        for seed in (43, 44, 45):
            folder = root / (prefix + str(seed))
            meta = load(folder, "fit.json")
            history = load(folder, "history.json")
            step = meta.get("result", meta)["selected_step"]
            by_seed.append({r["image_id"]:r["predicted_class"] for r in load(folder, "validation.json")["predictions"]})
            result = {"step": step, "last_step": len(history)}
            for key, point in (("selected", step), ("last", len(history))):
                r = history[point-1]
                result[key] = {"train":r["train"], "val":r["val"], "gap":{k:r["train"][k]-r["val"][k] for k in scores}}
            audit[folder.name] = result
            if seed != 43:
                continue
            for j, (title, key, scale) in enumerate(zip(("Accuracy (%)", "Macro-F1 (%)", "Loss (cross-entropy)"), scores, (100, 100, 1))):
                ax = axes[i, j]
                for split, color in (("train", "#2055a5"), ("val", "#ae3c24")):
                    ax.plot([r["iteration"] for r in history], [r[split][key]*scale for r in history], color=color, lw=2)
                    ax.scatter(step, history[step-1][split][key]*scale, color=color, edgecolor="white", zorder=3)
                ax.axvline(step, color="#54665e", ls="--", lw=1)
                ax.set_title(f"{family}  ·  {title}", loc="left", weight="bold", fontsize=11)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
                ax.grid(axis="y", alpha=.22)
                ax.spines[["top","right"]].set_visible(False)
                if i == 1:
                    ax.set_xlabel("Bước cập nhật L-BFGS")
        if any(r.keys()!=by_seed[0].keys() for r in by_seed):
            raise ValueError("Validation image IDs differ")
        audit[family+"_identical_labels"] = sum(len({r[k] for r in by_seed})==1 for k in by_seed[0])
    fig.suptitle("Ảnh hưởng của L2 lên khoảng cách train và validation", weight="bold", fontsize=15)
    fig.legend(handles=[Line2D([], [], color=c, ls=style, label=label) for c,style,label in
                       (("#2055a5", "-", "Train"), ("#ae3c24", "-", "Validation"), ("#54665e", "--", "Checkpoint được chọn"))],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(args.out / "c12_c13_curves.png", dpi=160)
    plt.close(fig)
    (args.out / "comparison.json").write_text(json.dumps(audit, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
