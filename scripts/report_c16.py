"""Audit C16 early stopping, class/site errors, validation deltas and the last five real epochs."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np

from c14_loss_stop import StopOnValidation,CE
from c08_gap import ParentMetrics,d
from c15_train import predict_head
from c16_train import FLOOR,load_split,predict
from report_c15 import paired,vn,gaps


def breakdown(p,rows):
    group=ParentMetrics(rows)
    _,pred=group.get(p)
    bad=pred!=group.truth
    lookup={r["image_id"]:r["location"] for r in rows}
    sites=[lookup[i] for i in group.ids]
    total=Counter(sites)
    counts=Counter(s for s,w in zip(sites,bad,strict=True) if w)
    losses=-np.log(p[np.arange(len(rows)),group.crop_y].clip(1e-30))
    by_image=np.bincount(group.idx,weights=losses)/group.n
    per_class={}
    for i in range(8):
        use=group.truth==i
        per_class[str(i)]=dict(images=int(use.sum()),errors=int(bad[use].sum()),ce=float(by_image[use].mean()))
    return dict(by_class=per_class,sites=len(total),sites_with_errors=len(counts),
                highest_error_counts=[dict(location=s,errors=n,images=total[s]) for s,n in counts.most_common(5)])


def distribution_check(train,validation):
    """Standardize train to validation's species/monochrome mix for descriptive diagnosis."""
    bins=[]
    for scores,rows,mono in (train,validation):
        metric=ParentMetrics(rows)
        y=metric.crop_y
        bin_crop=2*y+mono
        w=1/(metric.n[metric.idx]*len(metric.ids))
        loss=-np.log(np.maximum(scores[np.arange(len(y)),y],1e-30))
        mass=np.bincount(bin_crop,weights=w,minlength=16)
        loss_sum=np.bincount(bin_crop,weights=w*loss,minlength=16)
        image_mono=np.bincount(metric.idx,weights=mono)/metric.n>=.5
        bin_image=2*metric.truth+image_mono
        _,pred=metric.get(scores)
        cm=np.bincount(bin_image*64+8*metric.truth+pred,minlength=16*64).reshape(16,8,8)
        bins.append((mass,loss_sum,cm))
    t,ls,cm=bins[0]
    v=bins[1][0]
    mt,mv=cm.sum((1,2)),bins[1][2].sum((1,2))
    if np.any((v>0)&(t==0)) or np.any((mv>0)&(mt==0)):
        return dict(supported=False)
    standardized=np.einsum("b,bij->ij",np.divide(mv,mt,out=np.zeros(16),where=mt>0),cm)
    denom=standardized.sum(0)+standardized.sum(1)
    ce=float(np.sum(v*np.divide(ls,t,out=np.zeros(16),where=t>0)))
    return dict(supported=True,train_ce=float(ls.sum()),validation_ce=float(bins[1][1].sum()),standardized_train_ce=ce,
                ce_mix_component=ce-float(ls.sum()),ce_within_strata=float(bins[1][1].sum())-ce,
                standardized_train_acc=float(standardized.trace()/standardized.sum()),
                standardized_train_f1=float(np.mean(np.divide(2*standardized.diagonal(),denom,out=np.zeros(8),where=denom>0))),
                train_mono_share=float(t[1::2].sum()),val_mono_share=float(v[1::2].sum()))


def mono_flags(features):
    flags={}
    for s in ("train","extra","val"):
        with np.load(features/(s+".npz")) as f: flags[s]=f["mono"].astype(int)
    return np.concatenate((flags["train"],flags["extra"])),flags["val"]


def reference(a):
    rows=d.read_json(a.pack/"rows.json")
    train_rows=rows["train"]+rows["extra"]
    with np.load(a.pack/"train.npz") as tr,np.load(a.pack/"extra.npz") as ext:
        features={k:np.concatenate((tr[k],ext[k])) for k in tr.files}
    refs={}
    tm,vm=mono_flags(a.features)
    for name in ("C15_43","C15R_43"):
        folder=a.fit/name
        meta=d.read_json(folder/"fit.json")
        if any(d.sha(folder/k)!=v for k,v in meta["files"].items()): raise ValueError("C15 reference changed")
        p=d.read_json(folder/"history.json")[meta["selected_epoch"]]
        with np.load(folder/"validation.npz") as v,np.load(folder/"head.npz") as ck:
            q=predict_head(features,ck)
            ref=dict(point=p,val=breakdown(v["crop_scores"],rows["val"]),train=breakdown(q,train_rows),
                     distribution=distribution_check((q,train_rows,tm),(v["crop_scores"],rows["val"],vm)))
        refs[name]=ref
    d.write_json(a.out,refs)


def plot(h,chosen,stop,path,label="C16"):
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.3))
    fig.subplots_adjust(top=.75,bottom=.27,left=.065,right=.98,wspace=.23)
    fig.text(.065,.915,f"{label}   |   Kết quả theo epoch",fontsize=20,weight="bold")
    count=f"{h[0]['train']['images']:,}".replace(",",".")
    fig.text(.065,.829,f"{count} ảnh train  ·  600 ảnh validation  ·  Seed 43  ·  Khôi phục epoch {chosen}, dừng epoch {stop}",fontsize=10)
    epochs=np.array([r["epoch"] for r in h])
    score_range=[100*r[s][k] for r in h for k in ("accuracy","macro_f1") for s in ("train","val")]
    for i,(ax,k,title) in enumerate(zip(axes,(CE,"accuracy","macro_f1"),("Cross-entropy","Accuracy (%)","Macro-F1 (%)"))):
        scale=1 if not i else 100
        tr=np.array([r["train"][k]*scale for r in h])
        va=np.array([r["val"][k]*scale for r in h])
        if i:
            ax.fill_between(epochs,tr-1,tr+1,lw=0,color="#8bbca5",alpha=.22)
            ax.set_ylim(min(min(score_range)-.45,min(tr)-1.2,90.3),max(max(score_range)+.45,max(tr)+1.2,91.3))
        ax.axhline(.29 if not i else 90.8,color="#378656",ls="--",lw=1)
        ax.axvline(chosen,color="#78658f",ls="--",lw=1.1)
        ax.axvline(stop,color="#7d766c",ls=":",lw=1.1)
        for values,c in ((tr,"#175380"),(va,"#bd4b2b")):
            ax.plot(epochs,values,color=c,lw=2)
            ax.scatter(chosen,values[chosen],color=c,s=34,edgecolor="white",zorder=3)
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        ax.set_xlabel("Epoch"); ax.grid(axis="y",alpha=.17)
        ax.spines[["right","top"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_,n=(1 if i else 2):vn(v,n)))
    handles=[Line2D([],[],lw=2,ls=s,color=c,label=t) for t,c,s in (
        ("Train","#175380","-"),("Validation","#bd4b2b","-"),("Mốc mong muốn","#378656","--"),
        ("Checkpoint","#78658f","--"),("Dừng","#7d766c",":"))]
    handles.append(Patch(facecolor="#8bbca5",alpha=.32,label="±1 điểm % quanh train"))
    fig.legend(handles=handles,loc="lower center",ncol=6,frameon=False,columnspacing=1.35,fontsize=9)
    fig.savefig(path,dpi=155)
    plt.close(fig)


def report(a):
    rows=d.read_json(a.pack/"rows.json")
    refs=d.read_json(a.reference)
    c15=refs["C15_43"]["point"]
    c15r=refs["C15R_43"]["point"]
    select=d.read_json(a.fit/"train_selection.json")["full"]
    with np.load(a.base_scores) as arr: base=arr["crop_scores"]
    metric=ParentMetrics(rows["val"])
    if max(abs(metric.get(base)[0][k]-c15["val"][k]) for k in ("accuracy","macro_f1",CE))>1e-8:
        raise ValueError("Unexpected C15 validation reference")
    sites=len({r["location"] for r in rows["val"]})
    draws=np.random.default_rng(43).multinomial(sites,np.full(sites,1/sites),size=4000)
    a.out.mkdir(parents=True,exist_ok=True)
    results={}
    text=["# C16 trên ảnh bẫy camera Trường Sơn","","![Train và validation theo epoch](duong_hoc_C16.png)","",
          "| Checkpoint | CE val | Accuracy val | Macro-F1 val | Đúng / 600 | Chênh CE | Chênh accuracy / macro-F1 (điểm %) |","|---|---:|---:|---:|---:|---:|---:|"]
    def row(name,p):
        ce,acc,f1=gaps(p);v=p["val"]
        return f"| {name} | {vn(v[CE],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | {v['correct']} | {vn(ce,4)} | {vn(acc)} / {vn(f1)} |"
    text.extend([row("C15 / 43",c15),row("C15-R / 43",c15r)])
    for name in ("C16_43","C16_no_v2_43","C16_44","C16_45"):
        folder=a.fit/name
        m=d.read_json(folder/"fit.json")
        if any(d.sha(folder/k)!=v for k,v in m["files"].items()): raise ValueError("Modified run")
        h=d.read_json(folder/"history.json")
        monitor=StopOnValidation(FLOOR)
        for i,r in enumerate(h):
            trace=monitor.observe(i,r["val"])
            if i!=r["epoch"] or any(r[k]!=v for k,v in trace.items()) or (trace["reason"] and i<len(h)-1):
                raise ValueError("Invalid early stopping")
        chosen=monitor.selected()
        if not (chosen==m["selected_epoch"] and h[-1]["epoch"]==m["stopped_epoch"]): raise ValueError("Wrong restored epoch")
        p=h[chosen]
        tail=h[-5:]
        full,original=gaps(p),gaps(p,"train_original")
        worst=np.max([gaps(r) for r in tail],axis=0)
        orig_worst=np.max([gaps(r,"train_original") for r in tail],axis=0)
        gates=dict(c15_scores=all(p["val"][k]>=FLOOR[k]-1e-12 for k in FLOOR),
                   better_val_ce=p["val"][CE]<c15r["val"][CE],lower_ce_gap=full[0]<.0905,
                   full_score_gap=max(full[1:])<=1,original_score_gap=max(original[1:])<=1,
                   last_five_gaps=len(tail)==5 and tail[0]["epoch"]>0 and max(*worst[1:],*orig_worst[1:])<=1)
        with np.load(folder/"validation.npz") as saved:
            scores=saved["crop_scores"]
            measures,pred=metric.get(scores)
            if (not np.array_equal(saved["image_ids"],metric.ids) or not np.array_equal(saved["predicted"],pred)
                or max(abs(measures[k]-p["val"][k]) for k in measures)>1e-7): raise ValueError("Validation mismatch")
            summary=paired(scores,rows["val"],base,draws)
        results[name]=dict(**summary,point=p,selected=chosen,stop=h[-1]["epoch"],gaps=full,original_gaps=original,
                           worst=worst.tolist(),original_worst=orig_worst.tolist(),validation=breakdown(scores,rows["val"]),
                           gates={k:bool(v) for k,v in gates.items()},approved=bool(all(gates.values())))
        text.append(row(name,p))
        if name=="C16_43":
            plot(h,chosen,h[-1]["epoch"],a.out/"duong_hoc_C16.png")
            tr,ext=[load_split(a.pack,a.features,rows[s],s) for s in ("train","extra")]
            x={k:np.concatenate((tr[k],ext[k])) for k in tr}
            tm,vm=mono_flags(a.features)
            with np.load(folder/"head.npz") as ck: training_scores=predict(x,ck)
            results[name]["distribution"]=distribution_check((training_scores,rows["train"]+rows["extra"],tm),(scores,rows["val"],vm))
    main=results["C16_43"]
    v=main["point"]["val"]
    diag=refs["C15_43"];cmap=d.read_json(a.pack/"pack.json")["class_map"]
    ci=np.array(main["paired_site_interval"])*[100,100,1]
    text+=["","## Địa điểm và loài","",
           f"C15 sai trên {diag['val']['sites_with_errors']}/{sites} địa điểm validation. C16 seed 43 sai trên {main['validation']['sites_with_errors']}/{sites} địa điểm. So với C15, C16 sửa đúng {main['fixed']} ảnh và nhận sai thêm {main['regressed']} ảnh. Bootstrap ghép cặp 4.000 lần theo địa điểm cho chênh accuracy C16 trừ C15 từ {vn(ci[0,0])} đến {vn(ci[1,0])} điểm % (khoảng 95%).",
           "","| Loài | Ảnh val | Ảnh sai C15 → C16 | CE train C15 | CE val C15 → C16 |","|---|---:|---:|---:|---:|"]
    for i,sp in cmap.items():
        a15,b16=diag["val"]["by_class"][i],main["validation"]["by_class"][i]
        text.append(f"| {sp} | {a15['images']} | {a15['errors']} → {b16['errors']} | {vn(diag['train']['by_class'][i]['ce'],3)} | {vn(a15['ce'],3)} → {vn(b16['ce'],3)} |")
    ablation=results["C16_no_v2_43"]["point"]["val"]
    text+=["",f"Trên cùng mẫu bootstrap theo địa điểm, khoảng 95% cho chênh cross-entropy C16 trừ C15 là [{vn(ci[0,2],4)}, {vn(ci[1,2],4)}]. Khoảng tương ứng cho macro-F1 là [{vn(ci[0,1])}, {vn(ci[1,1])}] điểm phần trăm."]
    for label,record in (("C15",diag["distribution"]),("C16",main["distribution"])):
        if record["supported"]:
            text+=["",f"Với {label}, khi cân lại train theo tỉ lệ 16 nhóm loài × màu/gần đơn sắc của validation, CE train chuyển từ {vn(record['train_ce'],4)} sang {vn(record['standardized_train_ce'],4)}. So với validation vẫn còn chênh {vn(record['ce_within_strata'],4)}."]
    text+=["","## Chọn và kiểm tra checkpoint","",
           f"Dùng {select['development_images']} ảnh thuộc {select['development_locations']} địa điểm giữ lại trong train để chọn số fold cho mỗi head ({select['width']}/5) và nhánh kernel ({'có' if 'kernel' in select['names'] else 'bỏ'}). Trên cùng validation, đối chứng bỏ DINOv2 đúng {ablation['correct']}/600 với CE {vn(ablation[CE],4)}. C16 đầy đủ đúng {v['correct']}/600 với CE {vn(v[CE],4)}.",
           "",f"Seed 43 khôi phục epoch {main['selected']} và dừng ở epoch {main['stop']}. Khoảng cách accuracy / macro-F1 lớn nhất trong 5 epoch cuối là {vn(main['worst'][1])} / {vn(main['worst'][2])} điểm %. Trên 4.246 ảnh train cũ cố định, số tương ứng là {vn(main['original_worst'][1])} / {vn(main['original_worst'][2])} điểm %.",
           "",("C16 đạt các điều kiện định trước trên validation phát triển." if main["approved"] else "C16 chưa đạt đầy đủ điều kiện định trước để thay C13-ES cho demo."),
           "", "C16 kế thừa điểm C13 đã sử dụng nhãn train. Việc giữ lại địa điểm ở bước chọn head mới giúp sàng lọc cấu hình. Validation chính thức đã được dùng để chọn checkpoint trong nhiều vòng. Bootstrap mô tả độ bất định trên bộ validation này. Tập test tiếp tục khóa."]
    text+=["","Phần thử nghiệm bổ sung 4 loài có bảng chênh lệch và biểu đồ riêng. [Kết quả C16+](C16_PLUS.md)"]
    (a.out/"KET_QUA.md").write_text("\n".join(text)+"\n",encoding="utf8")
    d.write_json(a.out/"audit.json",dict(runs=results,train_selection=select,reference=refs,test_evaluated=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for action in ("reference","report"):
        sp=sub.add_parser(action)
        for k in (("pack","features","fit","out") if action=="reference" else ("pack","features","fit","out","base-scores","reference")):
            sp.add_argument("--"+k,required=True,type=Path)
    args=p.parse_args()
    (reference if args.action=="reference" else report)(args)
