"""Plot the actual C08 optimizer trajectory, including train and validation metrics."""
import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--method", choices=("C08","C08_head"), default="C08")
    args = parser.parse_args()
    single = args.method=="C08_head"
    history = json.loads((args.out/("head_history.json" if single else "history.json")).read_text(encoding="utf-8"))
    summary = json.loads((args.out/"summary.json").read_text(encoding="utf-8"))
    final = summary["methods"][args.method]
    panels = (("accuracy","Accuracy (%)",100),("macro_f1","Macro-F1 (%)",100),
              ("image_balanced_crop_ce","Cross-entropy",1))
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    figure.subplots_adjust(left=.06, right=.982, bottom=.22, top=.73, wspace=.30)
    title = "C08 · Chỉ dùng head mới" if single else "C08 · Kết hợp head mới và C05A"
    figure.text(.055,.94,title,
                fontsize=16,weight="bold")
    figure.text(.055,.856,"Đánh giá mỗi lần cập nhật bằng cùng bốn lượt suy luận trên cả hai tập.",
                fontsize=10)
    colors = {"train":"#17644c","val":"#be4a2f"}
    for ax,(key,title,factor) in zip(axes,panels):
        for split in ("train","val"):
            values = [h[split][key]*factor for h in history]
            expected = final["train" if split=="train" else "validation"][key]*factor
            if abs(values[-1]-expected)>1e-6:
                raise ValueError(f"Inconsistent final metric {key}")
            ax.plot([r["iteration"] for r in history], values, color=colors[split], lw=1.8)
            ax.scatter(history[-1]["iteration"], values[-1], color=colors[split], s=20,zorder=3)
        ax.set_title(title,loc="left",fontsize=12)
        ax.grid(axis="y",alpha=.18)
        ax.set_xlabel("Lần cập nhật L-BFGS")
        ax.spines[["top","right"]].set_visible(False)
    handles=[Line2D([],[],color=colors[k],lw=2,label=l) for k,l in
             (("train","Train · 4.246 ảnh"),("val","Validation · 600 ảnh"))]
    figure.legend(handles=handles,loc="lower center",ncol=2,frameon=False)
    figure.savefig(args.out/("head_training_history.png" if single else "training_history.png"),dpi=160,bbox_inches="tight")
    plt.close(figure)


if __name__=="__main__":
    main()
