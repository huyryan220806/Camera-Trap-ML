"""Replay C12A on the exact parameter trajectory that generated the C10 learning curve."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import c08_gap as gap
from c08_gap import d
from c10_species import six_view,probs
from c11_species import tail_range


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("kit","original","padded","extra","baseline","trajectory","out"):
        ap.add_argument("--"+k,required=True,type=Path)
    a=ap.parse_args()
    rows,_,_=d.load_data(a.kit)
    previous=d.read_json(a.baseline/"history.json")
    selected=d.read_json(a.baseline/"fit.json")["selected_step"]
    with np.load(a.trajectory) as tr,np.load(a.baseline/"head.npz") as h:
        steps=tr["theta"][:len(previous)]
        if len(steps)!=len(previous) or not np.allclose(steps[selected],h["six_view_theta"],atol=1e-11,rtol=1e-9):
            raise ValueError("Different baseline trajectory")
        history=[dict(iteration=r["iteration"]) for r in previous]
        with threadpool_limits(limits=4):
            for s,rs in rows.items():
                metric=gap.ParentMetrics(rs)
                old,_=gap.load_cache(a.original,s,rs)
                pad,native=gap.load_cache(a.padded,s,rs)
                f,z=gap.load_cache(a.extra,s,rs)
                ctx=f[:,:,:384]
                native_ctx=softmax(z.astype(float),axis=-1).mean(1)
                original=(old,pad,softmax(native.astype(float),axis=-1).mean(1))
                for j,t in enumerate(steps):
                    base=six_view(original,h,t)
                    m=metric.get(base)[0]
                    if j and any(abs(m[k]-v)>1e-5 for k,v in previous[j][s].items()):
                        raise ValueError(f"Baseline trajectory mismatch at step {j}")
                    history[j][s]=metric.get(.6*base+.2*probs(ctx,h,t)+.2*native_ctx)[0]
    ref=d.read_json(a.out/"C12A/fit.json")["result"]["metrics"]
    if any(abs(v-history[selected][s][k])>1e-5 for s in rows for k,v in ref[s].items()):
        raise ValueError("Selected C12A weights differ")
    d.write_json(a.out/"C12A/paired_trajectory.json",dict(selected_step=selected,source="same accepted C10 updates",
                 train_performed_here=False,tail=tail_range(history),history=history))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.6))
    fig.subplots_adjust(left=.065,right=.985,bottom=.23,top=.74,wspace=.29)
    fig.text(.064,.928,"C12A · Ảnh gốc và vùng quanh box",fontsize=18,weight="bold")
    fig.text(.064,.83,"Train và validation tại cùng 14 lần cập nhật head của C10  ·  Giữ trọng số bước 12",fontsize=11)
    x=[r["iteration"] for r in history[1:]]
    for ax,(key,title) in zip(axes,(("image_balanced_crop_ce","Cross-entropy"),("accuracy","Accuracy"),("macro_f1","Macro-F1"))):
        for s,label,color in (("train","Train C12A","#244cdc"),("val","Validation C12A","#ce3732")):
            vals=[r[s][key] for r in history[1:]]
            ax.plot(x,vals,lw=2,color=color,label=label)
            ax.scatter(selected,vals[x.index(selected)],color=color,s=35,edgecolor="white",zorder=4)
        ax.plot(x,[r["val"][key] for r in previous[1:]],lw=1.4,color="#596573",ls=":",label="Validation C10")
        ax.axvline(selected,color="#278043",ls="--",lw=1.2,label="Trọng số bước 12")
        ax.set(title=title,xlabel="Bước cập nhật L-BFGS",xticks=[1,4,8,12,14])
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.margins(.025,.06)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.savefig(a.out/"C12A/paired_trajectory.png",dpi=175,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
