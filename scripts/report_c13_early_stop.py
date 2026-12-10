"""Plot the complete early-stopped trajectory and quantify gaps at restoration and stopping."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


METRICS = (("image_balanced_crop_ce", "Loss (cross-entropy)", 1),
           ("accuracy", "Accuracy (%)", 100), ("macro_f1", "Macro-F1 (%)", 100))


def format_vi(value, places):
    return f"{value:.{places}f}".replace(".", ",")


def chart(name, history, selected, out):
    last = len(history)
    x = np.arange(1, last+1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    fig.subplots_adjust(left=.065, right=.982, top=.72, bottom=.25, wspace=.26)
    fig.text(.065, .935, f"{name.replace('_', '-')}  ·  Lịch sử đến khi dừng", weight="bold", fontsize=17)
    fig.text(.065, .842, "Seed 43   ·   4.246 ảnh train và 600 ảnh validation   ·   Theo dõi macro-F1 trên địa điểm giữ lại trong train", fontsize=10)
    scores = [100*r[s][k] for r in history for s in ("train","val") for k in ("accuracy","macro_f1")]
    lower, upper = np.floor((min(scores)-.12)*2)/2, np.ceil((max(scores)+.12)*2)/2
    for ax, (key, title, scale) in zip(axes, METRICS, strict=True):
        for split, color in (("train","#145b83"), ("val","#bd492c")):
            values = [r[split][key]*scale for r in history]
            ax.plot(x, values, lw=2.15, color=color)
            ax.scatter(selected, values[selected-1], s=42, facecolor=color, edgecolor="white", zorder=4)
        ax.axvline(selected, color="#388052", ls="--", lw=1.25)
        ax.axvline(last, color="#59535f", ls=":", lw=1.6)
        ax.set_xlim(.7,last+.3)
        if scale == 100:
            ax.set_ylim(lower,upper)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _:f"{y:g}".replace(".", ",")))
        stride = 5 if last>=16 else 3
        ticks = {1, selected, last} | {v for v in range(stride,last,stride) if min(abs(v-selected), last-v, v-1)>1}
        ax.set_xticks(sorted(ticks))
        ax.set_xlabel("Bước cập nhật L-BFGS", fontsize=9)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        point = history[selected-1]
        delta = abs(point["train"][key]-point["val"][key])*scale
        label = format_vi(delta, 4 if scale==1 else 2) + (" điểm %" if scale==100 else "")
        ax.text(0, -.34, "Chênh tại checkpoint: "+label, transform=ax.transAxes, fontsize=9)
    legend = [Line2D([],[],color=c,ls=style,lw=2,label=label) for c,style,label in
              (("#145b83","-","Train"),("#bd492c","-","Validation"),
               ("#388052","--",f"Khôi phục bước {selected}"),("#59535f",":",f"Dừng bước {last}"))]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / (name+".png"), dpi=165, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "fit", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ("C13", "C13_ES", "C13_ES_Site", "C13_ES_7D"):
        for seed in (43,44,45):
            folder = (args.old if name=="C13" else args.fit) / f"{name}_{seed}"
            meta, history = read(folder/"fit.json"), read(folder/"history.json")
            selected, stopped = meta["selected_step"], meta["stopped_step"]
            if len(history)!=stopped or [r["iteration"] for r in history]!=list(range(1,stopped+1)):
                raise ValueError("Incomplete training history")
            if name!="C13":
                # Reconstruct the stopping rule without using validation metrics.
                saved, best = 0, -np.inf
                for r in history:
                    if r["head_oof_macro_f1"] > best+meta["min_delta"]:
                        saved, best = r["iteration"], r["head_oof_macro_f1"]
                    if r["wait"] != r["iteration"]-saved or (r["wait"]>=meta["patience"] and r["iteration"]!=stopped):
                        raise ValueError("Mismatch in patience trace")
                if saved!=selected or (meta["stop_reason"]=="head_oof_macro_f1_patience" and stopped-saved!=meta["patience"]):
                    raise ValueError("Checkpoint or stop step mismatch")
                if seed==43:
                    chart(name, history, selected, args.out)
            info = dict(selected_step=selected, stopped_step=stopped, stop_reason=meta["stop_reason"])
            for key,index in (("selected",selected),("stopped",stopped)):
                r = history[index-1]
                info[key] = {s:r[s] for s in ("train","val")}
                info[key]["gap"] = {k:abs(r["train"][k]-r["val"][k])*scale for k,_,scale in METRICS}
            results[folder.name] = info
    (args.out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
