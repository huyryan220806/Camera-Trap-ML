"""Report the observed C14 gaps for every one of the last five epochs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

from report_c09 import bootstrap, parent_stats


CE="image_balanced_crop_ce"
KEYS=("accuracy","macro_f1")


def read(p):
    return json.loads(p.read_bytes())


def vn(x, dec=2):
    return f"{x:.{dec}f}".replace(".",",")


def gaps(r):
    return [100*abs(r["train"][k]-r["val"][k]) for k in KEYS]


def chart(name, hist, selected, out):
    epochs=[r["epoch"] for r in hist]
    last=epochs[-1]
    fig=plt.figure(figsize=(12,6.5))
    gs=fig.add_gridspec(2,3,height_ratios=(1, .65),left=.073,right=.975,top=.80,bottom=.13,hspace=.60,wspace=.29)
    fig.text(.073,.941,f"{name}  ·  Huấn luyện bộ kết hợp",weight="bold",fontsize=18)
    fig.text(.073,.875,"Seed 43   ·   4.246 ảnh train và 600 ảnh validation   ·   Vùng tô nhạt là năm epoch cuối",fontsize=10)
    colors=("#195783","#b7472f")
    yrange=[r[s][k]*100 for r in hist for s in ("train","val") for k in KEYS]
    def format_ax(ax):
        ax.axvspan(max(1,last-4)-.2,last+.2,color="#647e70",alpha=.10,lw=0)
        ax.axvline(selected,color="#447548",ls="--",lw=1.1)
        ax.axvline(last,color="#66616c",ls=":",lw=1.2)
        ax.set_xlim(epochs[0]-.3,last+.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f"{y:g}".replace(".",",")))
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    for i,(key,label,mult) in enumerate(((CE,"Loss (cross-entropy)",1),("accuracy","Accuracy (%)",100),("macro_f1","Macro-F1 (%)",100))):
        ax=fig.add_subplot(gs[0,i])
        format_ax(ax)
        for s,color in zip(("train","val"),colors):
            y=[r[s][key]*mult for r in hist]
            ax.plot(epochs,y,color=color,lw=2)
            ax.scatter(selected,y[epochs.index(selected)],s=38,color=color,edgecolors="white",zorder=5)
        if mult==100:
            ax.set_ylim(np.floor((min(yrange)-.1)*2)/2,np.ceil((max(yrange)+.1)*2)/2)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_title(label,loc="left",weight="bold",fontsize=12)
    ax=fig.add_subplot(gs[1,:])
    format_ax(ax)
    for i,(label,color) in enumerate((("Chênh accuracy","#7158a0"),("Chênh macro-F1","#ab6c12"))):
        ax.plot(epochs,[gaps(r)[i] for r in hist],label=label,lw=2,color=color)
    ax.axhline(1,color="#40554b",lw=1.4,ls="--",label="Ngưỡng 1 điểm phần trăm")
    ax.set_ylim(bottom=0,top=max(1.25,max(max(gaps(r)) for r in hist)*1.13))
    ax.set_title("Khoảng cách tuyệt đối giữa train và validation (điểm phần trăm)",loc="left",fontsize=11,weight="bold")
    ax.legend(frameon=False,fontsize=8,ncol=3,loc="best")
    ax.set_xlabel("Epoch")
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=2,label=t) for c,ls,t in
                        ((colors[0],"-","Train"),(colors[1],"-","Validation"),("#447548","--",f"Khôi phục epoch {selected}"),
                         ("#66616c",":",f"Dừng epoch {last}"))],loc="lower center",ncol=4,frameon=False)
    fig.savefig(out/f"{name}.png",dpi=155,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("kit","anchor","fit","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(line) for line in (a.kit/"data/val.jsonl").read_bytes().splitlines()]
    ref=read(a.anchor/"fit.json")
    rh=read(a.anchor/"history.json")
    baseline=rh[ref["selected_step"]-1]
    err,ok,loc,cm=parent_stats(read(a.anchor/"validation.json"),rows)
    n=len(cm)
    rng=np.random.default_rng(43)
    resamples=rng.multinomial(n,np.full(n,1/n),size=4000)
    refboot=bootstrap(cm,np.bincount(loc,weights=err),resamples)
    full={}
    table=["| Mô hình | Chọn / dừng | Loss val | Acc val | F1 val | Chênh acc / F1 tại checkpoint (điểm %) | Chênh lớn nhất 5 epoch cuối, acc / F1 (điểm %) | Đúng / 600 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def line(label,steps,point,tail):
        v=point["val"]
        return f"| {label} | {steps} | {vn(v[CE],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | {' / '.join(vn(g) for g in gaps(point))} | {' / '.join(vn(g) for g in tail)} | {v['correct']} |"
    table.append(line("C13-ES",f"{ref['selected_step']} / {ref['stopped_step']} (bước)",baseline,np.max([gaps(r) for r in rh[-5:]],axis=0)))
    tail_lines=["| Mô hình | Epoch | Chênh accuracy (điểm %) | Chênh macro-F1 (điểm %) | Loss validation |",
                "|---|---:|---:|---:|---:|"]
    families=[k for k in ("C14A","C14B","C14C","C14D","C14E","C14F") if (a.fit/(k+"_43")/"fit.json").is_file()]
    if not families:
        raise ValueError("No C14 runs available")
    for name in families:
        for seed in (43,44,45):
            folder=a.fit/f"{name}_{seed}"
            meta,h=read(folder/"fit.json"),read(folder/"history.json")
            chosen,stop=meta["selected_epoch"],meta["stopped_epoch"]
            best,step=np.inf,0
            for i,r in enumerate(h,1):
                if r["monitor"]<best-.0005:
                    best,step=r["monitor"],i
                if r["epoch"]!=i or r["wait"]!=i-step or (r["wait"]>=8 and i!=len(h)):
                    raise ValueError("Invalid early-stop trajectory")
            if chosen!=step or stop!=len(h):
                raise ValueError("Invalid saved epoch")
            p=h[chosen-1]
            tail=np.max([gaps(r) for r in h[-5:]],axis=0)
            v=p["val"]
            l,correct,loc2,cm2=parent_stats(read(folder/"validation.json"),rows)
            if not np.array_equal(loc,loc2):
                raise ValueError("Unpaired validation locations")
            ci=np.quantile(bootstrap(cm2,np.bincount(loc,weights=l),resamples)-refboot,[.025,.975],axis=0)
            flags=dict(checkpoint_gap=max(gaps(p))<=1,tail_gap=bool(len(h)>=5 and tail.max()<=1),
                       lower_loss=v[CE]<baseline["val"][CE],
                       retains_scores=all(v[k]>=baseline["val"][k] for k in KEYS))
            full[folder.name]=dict(selected_epoch=chosen,stop=stop,metrics=p,tail_max=tail.tolist(),
                                   last_five=[dict(epoch=r["epoch"],gaps=gaps(r),val_loss=r["val"][CE]) for r in h[-5:]],
                                   flags=flags,all_targets=all(flags.values()),fixed=int((correct&~ok).sum()),
                                   regressions=int((ok&~correct).sum()),paired_ci=ci.tolist())
            if seed==43:
                cur,old=cm2.sum(0).reshape(8,8),cm.sum(0).reshape(8,8)
                full[folder.name]["species"]={meta["class_map"][str(i)]:
                    dict(correct=int(cur[i,i]),anchor_correct=int(old[i,i]),support=int(cur[i].sum()))
                    for i in range(8)}
            table.append(line(f"{name} seed {seed}",f"{chosen} / {stop}",p,tail))
            if seed==43:
                chart(name,h,chosen,a.out)
                tail_lines.extend(f"| {name} | {r['epoch']} | {vn(gaps(r)[0])} | {vn(gaps(r)[1])} | {vn(r['val'][CE],4)} |" for r in h[-5:])
    (a.out/"audit.json").write_text(json.dumps(full,indent=2),encoding="utf8")
    (a.out/"BANG_KET_QUA.md").write_text("\n".join(["# Kết quả C14 trên SWG","",*table,"",
        "## Diễn biến tại seed chính","","Hai cột chênh lấy trị tuyệt đối giữa cùng mô hình chạy trên train và validation. Mốc đạt là tối đa 1,00 điểm phần trăm cho cả hai ở từng epoch.","",*tail_lines,""]),encoding="utf8")


if __name__=="__main__":
    main()
