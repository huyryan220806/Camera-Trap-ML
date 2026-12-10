"""Measure checkpoint stability and paired validation differences versus the locked C10."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from report_c09 import parent_stats, bootstrap


def read(path):
    return json.loads(path.read_bytes())


def figure(out, methods, family, earlier=False):
    main=family+("B_1SE_43" if earlier else "B_43")
    history = read(out/main/"history.json")
    selected = methods[main]["selected_step"]
    x = [r["iteration"] for r in history]
    fig, axes = plt.subplots(1,3, figsize=(13.2,4.7))
    fig.subplots_adjust(left=.064,right=.984,top=.72,bottom=.235,wspace=.29)
    fig.text(.062,.925,f"{family}B · Loss và độ ổn định theo bước học",weight="bold",fontsize=18)
    subtitle=(f"Seed 43   ·   Bước {selected} theo quy tắc một sai số chuẩn, tính theo địa điểm trong train   ·   Lịch sử đến bước {x[-1]}"
              if earlier else f"Seed 43   ·   Chọn bước {selected} bằng loss trên các địa điểm giữ lại trong train   ·   Lịch sử đến bước {x[-1]}")
    fig.text(.062,.828,subtitle,fontsize=10)
    panels = (("image_balanced_crop_ce","Cross-entropy"),("accuracy","Accuracy"),("macro_f1","Macro-F1"))
    for ax,(k,title) in zip(axes,panels):
        for split,color in (("train","#244cdc"),("val","#ce3732")):
            y = [r[split][k] for r in history]
            ax.plot(x,y,color=color,linewidth=2)
            ax.scatter(selected,y[x.index(selected)],color=color,edgecolor="white",s=38,zorder=5)
        ax.axvline(selected,color="#288344",ls="--",lw=1.25)
        ax.axhline(methods["C10_step12"]["metrics"]["val"][k],color="#606876",ls=":",lw=1.25)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=13)
        ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:.3f}".rstrip("0").rstrip(".").replace(".",",")))
        ax.set_xlabel("Bước cập nhật L-BFGS")
        ax.margins(.025,.07)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    handles = [Line2D([],[],color=c,ls=s,lw=2,label=l) for c,s,l in
               (("#244cdc","-",f"Train {family}B"),("#ce3732","-",f"Validation {family}B"),
                ("#288344","--",f"Checkpoint {family}B"),("#606876",":","Validation C10 bước 12"))]
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False)
    fig.savefig(out/("training_history_1se.png" if earlier else "training_history.png"),dpi=175,bbox_inches="tight")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("kit","baseline","out"):
        ap.add_argument("--"+k,required=True,type=Path)
    a=ap.parse_args()
    methods=read(a.out/"comparison.json")
    family="C12" if "C12B_43" in methods else "C11"
    rows=[json.loads(line) for line in (a.kit/"data/val.jsonl").read_bytes().splitlines()]
    loss0,ok0,loc,cm0=parent_stats(read(a.baseline/"validation.json"),rows)
    sites=len(cm0)
    samples=np.random.default_rng(43).multinomial(sites,np.full(sites,1/sites),size=4000)
    reference=bootstrap(cm0,np.bincount(loc,weights=loss0),samples)
    audit={}
    baseline=methods["C10_step12"]["metrics"]
    base_history=read(a.baseline/"history.json")
    for name,summary in methods.items():
        if name=="C10_step12":
            continue
        model_report=read(a.out/name/"validation.json")
        loss,ok,locations,cm=parent_stats(model_report,rows)
        if not np.array_equal(loc,locations):
            raise ValueError("Locations reordered")
        ci=np.quantile(bootstrap(cm,np.bincount(loc,weights=loss),samples)-reference,[.025,.975],axis=0)
        m=summary["metrics"]
        gap={k:abs(m["train"][k]-m["val"][k]) for k in ("accuracy","macro_f1","image_balanced_crop_ce")}
        delta={k:m["val"][k]-baseline["val"][k] for k in gap}
        losskey="image_balanced_crop_ce"
        at_least_baseline=delta[losskey]<0 and gap[losskey]<abs(baseline["train"][losskey]-baseline["val"][losskey]) and min(delta["accuracy"],delta["macro_f1"])>=0
        audit[name]=dict(gap=gap,val_delta=delta,meets_checkpoint_targets=bool(at_least_baseline),fixed=int((ok&~ok0).sum()),
            regressions=int((~ok&ok0).sum()),locations=sites,paired_95pct={k:ci[:,i].tolist() for i,k in enumerate(gap)})
        cmap=read(a.out/name/"fit.json")["class_map"]
        support=cm0.sum(0).reshape(8,8).sum(1)
        top1=cm.sum(0).reshape(8,8).diagonal()
        top0=cm0.sum(0).reshape(8,8).diagonal()
        audit[name]["per_species"]={cmap[str(i)]:dict(correct=int(top1[i]),baseline_correct=int(top0[i]),
            images=int(support[i])) for i in range(8)}
        if summary.get("stopped_step"):
            history=read(a.out/name/"history.json")
            stop=min(history[-1]["iteration"],base_history[-1]["iteration"])
            common={}
            for label,log in (("C10",base_history),(name,history)):
                window=[r for r in log if max(1,stop-4)<=r["iteration"]<=stop]
                common[label]={k:float(np.ptp([r["val"][k] for r in window])) for k in ("accuracy","macro_f1")}
            audit[name]["matched_steps"]=dict(first=window[0]["iteration"],last=stop,ranges=common)
    for suffix,tag in (("B_","seed_check"),("B_1SE_","seed_check_1se")):
        prefix=family+suffix
        if prefix+"43" not in methods:
            continue
        by_seed=[]
        for seed in (43,44,45):
            pred=read(a.out/f"{prefix}{seed}/validation.json")["predictions"]
            by_seed.append({r["image_id"]:r["predicted_class"] for r in pred})
        if not all(b.keys()==by_seed[0].keys() for b in by_seed):
            raise ValueError("Inconsistent validation parents across fits")
        audit[tag]=dict(images=len(by_seed[0]),
            identical_top1=sum(len({b[i] for b in by_seed})==1 for i in by_seed[0]),
            metric_ranges={k:float(np.ptp([methods[f"{prefix}{i}"]["metrics"]["val"][k] for i in (43,44,45)]))
                           for k in ("accuracy","macro_f1","image_balanced_crop_ce")})
    (a.out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    figure(a.out,methods,family)
    if "seed_check_1se" in audit:
        figure(a.out,methods,family,True)
    print(json.dumps(audit))


if __name__=="__main__":
    main()
