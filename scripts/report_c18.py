"""Audit every recorded epoch against the requested tolerances, plus C16 performance."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from c18_camera import CE_GAP_LIMIT, KEYS, distances, passes, d, gap
from report_c15 import paired, vn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/colab/C18"
DATA=ROOT/"outputs/c16/expanded"


def chart(history,epoch,name,filename):
    fig, axes=plt.subplots(2,3,figsize=(13.4,6.8),sharex=True)
    fig.subplots_adjust(top=.80,bottom=.17,hspace=.31,wspace=.24,left=.07,right=.98)
    fig.text(.07,.94,name+" · Train và validation qua 40 epoch",fontsize=20,weight="bold")
    fig.text(.07,.875,"4.402 ảnh train, 600 ảnh validation  ·  Seed 43  ·  Dấu tròn là checkpoint chọn trong train",fontsize=10.5)
    epochs=[r["epoch"] for r in history]
    for j,(key,title,limit) in enumerate(zip(KEYS,("Cross-entropy","Accuracy (%)","Macro-F1 (%)"),(CE_GAP_LIMIT,1.,1.),strict=True)):
        top,bottom=axes[:,j]
        for split,color in (("train","#245782"),("val","#bb4d2a")):
            vals=[r[split][key]*(1 if j==0 else 100) for r in history]
            top.plot(epochs,vals,color=color,lw=2)
            top.scatter(epoch,vals[epoch],s=33,color=color,zorder=4,edgecolor="white",linewidth=.7)
        if j:
            score_range=[100*r[s][k] for r in history for s in ("train","val") for k in KEYS[1:]]
            top.set_ylim(min(score_range)-.25,max(score_range)+.25)
        top.set_title(title,loc="left",weight="bold")
        diff=[r["gaps"][j] for r in history]
        bottom.plot(epochs,diff,lw=2,color="#684b88")
        bottom.axhspan(0,limit,facecolor="#9ecab3",alpha=.32)
        bottom.axhline(limit,color="#31815f",ls="--",lw=1.2)
        bottom.set_ylim(0,1.12*max(max(diff),limit))
        bottom.set_xlabel("Epoch")
        if j==0: bottom.set_ylabel("Chênh tuyệt đối")
        else: bottom.set_ylabel("Điểm phần trăm")
        for ax in (top,bottom):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.17)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda t,pos,n=(2 if j==0 else 1):vn(t,n)))
    fig.legend(handles=[Line2D([],[],color=c,ls=style,lw=2,label=text) for c,style,text in
               (("#245782","-","Train"),("#bb4d2a","-","Validation"),("#684b88","-","Khoảng cách"),
                ("#31815f","--","Ngưỡng yêu cầu"))],
               loc="lower center",ncol=5,frameon=False)
    fig.savefig(OUT/filename,dpi=150)
    plt.close(fig)


def summarize(label,history,epoch):
    update=history[1:]
    gaps=[distances(r["train"],r["val"]) for r in history]
    vals=np.array(gaps[1:])
    return dict(model=label,epoch=epoch,updates=len(update),point=history[epoch],gaps=gaps[epoch],initial=gaps[0],
                worst=vals.max(0).tolist(),last_five_max=vals[-5:].max(0).tolist(),
                worst_epochs=(1+vals.argmax(0)).tolist(),
                all_pass_epochs=[i for i,v in enumerate(gaps[1:],1) if passes(v)],
                last_five_pass=sum(passes(v) for v in gaps[-5:]),
                
                individual=np.sum(vals <= [CE_GAP_LIMIT+1e-12,1.+1e-12,1.+1e-12],axis=0).tolist())


def fmt_triple(values):
    return " / ".join(vn(v,4 if i==0 else 2) for i,v in enumerate(values))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    meta=d.read_json(DATA/"pack/rows.json")
    valid=meta["val"]
    metric=gap.ParentMetrics(valid)
    cameras=len({r["location"] for r in valid})
    draws=np.random.default_rng(43).multinomial(cameras,np.full(cameras,1/cameras),size=4000)
    parent=ROOT/"outputs/c16/fit/C16_43"
    with np.load(parent/"validation.npz") as f:
        if not np.array_equal(metric.ids,f["image_ids"]): raise ValueError("Baseline validation IDs differ")
        ref=f["crop_scores"]
    results={}
    csvrows=[]
    runs=[("C16",parent),("C16+",ROOT/"outputs/c16/expanded_fit/C16plus_43")]
    runs.extend((f"{label} / {seed}",ROOT/"outputs/c18/ce010"/name/f"C18_{seed}")
                for label,name in (("C18","camera"),("C18 + phương án SigLIP","extended"),("Kết hợp ít tham số","fusion")) for seed in (43,44,45))
    text=["# Khoảng cách giữa train và validation","","## Checkpoint và toàn bộ quỹ đạo","",
          "Seed 43 là lượt chính. Mỗi dòng ghi số epoch đồng thời đạt chênh CE ≤ 0,10, chênh accuracy và macro-F1 ≤ 1 điểm phần trăm. Epoch 0 được lưu riêng. Các quyết định của C18 dùng năm fold chia theo địa điểm trong train, trước khi chấm validation. Khi suy luận, train và validation qua đúng cùng mô hình.","",
          "| Lượt chạy | Epoch chọn | CE val | Acc val | Macro-F1 val | Chênh CE / acc / F1 tại checkpoint | Epoch đạt cả ba | Đạt trong 5 cuối |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label,path in runs:
        fit=d.read_json(path/"fit.json")
        if any(d.sha(path/k)!=v for k,v in fit["files"].items()): raise ValueError("Invalid run digest")
        h=d.read_json(path/"history.json")
        if [r["epoch"] for r in h]!=list(range(len(h))): raise ValueError("Epoch sequence error")
        epoch=fit.get("epoch",fit.get("selected_epoch"))
        summary=summarize(label,h,epoch)
        for t,row in enumerate(h):
            diff=distances(row["train"],row["val"])
            if "gaps" in row and (not np.allclose(diff,row["gaps"]) or passes(diff)!=row["within_010"]):
                raise ValueError("Incorrect per-epoch gap")
            csvrows.append([label,t,*(row[s][k] for s in ("train","val") for k in KEYS),*diff,passes(diff),t==epoch])
        with np.load(path/"validation.npz") as f:
            val=f["crop_scores"]
            vm,pred=metric.get(val)
            if (not np.array_equal(metric.ids,f["image_ids"]) or not np.array_equal(metric.truth,f["labels"])
                or not np.array_equal(pred,f["predicted"]) or any(abs(vm[k]-h[epoch]["val"][k])>1e-9 for k in vm)):
                raise ValueError("Restored validation scores differ")
            summary["paired_c16"]=paired(val,valid,ref,draws)
        if label.startswith("Kết hợp"):
            sel=d.read_json(path/"selection.json")
            chosen=min(sel["curves"],key=lambda c:np.mean(c["curve"][1:]))
            if (chosen["text_share"]!=sel["text_share"] or chosen["sig_share"]!=sel["sig_share"] or
                epoch!=1+int(np.argmin(chosen["curve"][1:]))): raise ValueError("Fusion selection mismatch")
            summary.update(text_share=sel["text_share"],sig_share=sel["sig_share"])
        elif label not in ("C16","C16+"):
            selection=d.read_json(path/"train_selection.json")
            chosen=min(selection["candidates"],key=lambda s:s["objective"])
            if (chosen["epoch"]!=epoch or chosen["curve"][epoch]!=min(chosen["curve"][1:]) or
                tuple(chosen["views"])!=tuple(selection["views"])): raise ValueError("Selection differs from predeclared rule")
            summary["features"]=chosen["views"]
        results[label]=summary
        v=h[epoch]["val"]
        text.append(f"| {label} | {epoch} | {vn(v[KEYS[0]],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | "+
                    f"{fmt_triple(summary['gaps'])} | {len(summary['all_pass_epochs'])}/{len(h)-1} | {summary['last_five_pass']}/5 |")
        if label=="C18 + phương án SigLIP / 43": chart(h,epoch,"C18","train_validation.png")
        if label=="Kết hợp ít tham số / 43": chart(h,epoch,"Bộ kết hợp ít tham số","train_validation_fusion.png")
    primary=results["C18 + phương án SigLIP / 43"]
    text+=["","![Các giá trị đo và khoảng cách theo epoch](train_validation.png)","","## Các ngưỡng ở seed 43","",
           f"Cấu hình cuối chọn trên train dùng các đặc trưng {', '.join(primary['features'])}, cùng điểm loài DINOv3 và BioCLIP. Khoảng cách lớn nhất trong 40 lần cập nhật, theo thứ tự CE / accuracy / macro-F1, là {fmt_triple(primary['worst'])}. Các cực đại lần lượt ở epoch {', '.join(map(str,primary['worst_epochs']))}. Trong 5 epoch cuối, các giá trị lớn nhất là {fmt_triple(primary['last_five_max'])}.",
           "",f"Xét riêng từng ngưỡng có {primary['individual'][0]}/40 epoch đạt chênh CE ≤ 0,10, {primary['individual'][1]}/40 đạt chênh accuracy ≤ 1 điểm và {primary['individual'][2]}/40 đạt chênh macro-F1 ≤ 1 điểm. Ở epoch 0, ba khoảng cách là {fmt_triple(primary['initial'])}.",
           "","| Tập tại checkpoint | Số ảnh | CE | Accuracy | Macro-F1 |","|---|---:|---:|---:|---:|"]
    for key,name in (("train","Train"),("val","Validation")):
        m=primary["point"][key]
        text.append(f"| {name} | {m['images']} | {vn(m[KEYS[0]],4)} | {vn(100*m['accuracy'])}% | {vn(100*m['macro_f1'])}% |")
    stats=primary["paired_c16"]
    interval=np.array(stats["paired_site_interval"])*[100,100,1]
    small=results["Kết hợp ít tham số / 43"]
    text+=["",f"Trên cùng 600 ảnh so với C16, mô hình sửa đúng {stats['fixed']} ảnh và sai thêm {stats['regressed']} ảnh. Bootstrap ghép cặp theo {cameras} camera cho khoảng 95% của chênh accuracy [{vn(interval[0,0])}, {vn(interval[1,0])}] điểm và chênh loss [{vn(interval[0,2],4)}, {vn(interval[1,2],4)}]. Các lần thử trước đã dùng bộ validation này. 4.322 ảnh train của C16 là tập con của 4.402 ảnh ở C16+ và C18.","",
             "## Bộ kết hợp ít tham số","","![Quỹ đạo của bộ kết hợp ít tham số](train_validation_fusion.png)","",
             f"Seed 43 dùng tỷ trọng SigLIP {vn(small['sig_share'])} và tỷ trọng BioCLIP trong phần còn lại {vn(small['text_share'])}. Tại epoch {small['epoch']}, train có CE / accuracy / macro-F1 bằng {fmt_triple([small['point']['train'][KEYS[0]],100*small['point']['train']['accuracy'],100*small['point']['train']['macro_f1']])}, validation có {fmt_triple([small['point']['val'][KEYS[0]],100*small['point']['val']['accuracy'],100*small['point']['val']['macro_f1']])}. Chênh lệch lớn nhất trong 40 epoch là {fmt_triple(small['worst'])} và trong năm epoch cuối là {fmt_triple(small['last_five_max'])}.",
             "",f"Số epoch đạt từng ngưỡng theo thứ tự chênh CE ≤ 0,10 / accuracy ≤ 1 điểm / macro-F1 ≤ 1 điểm là {small['individual']} trên 40. Có {len(small['all_pass_epochs'])}/40 epoch đạt đồng thời. Ở epoch 0 các chênh lệch bằng {fmt_triple(small['initial'])}.",
           "","[Số liệu train, validation và ba khoảng cách của từng epoch](tung_epoch.csv) · [Thiết kế thử nghiệm](PROTOCOL.md)"]
    baseline=results["C16"]["point"]["val"]
    keepers=[]
    for name,run in results.items():
        if not name.endswith(" / 43"): continue
        val=run["point"]["val"]
        if (len(run["all_pass_epochs"])==run["updates"] and val[KEYS[0]]<=baseline[KEYS[0]]
            and val["accuracy"]>=baseline["accuracy"] and val["macro_f1"]>=baseline["macro_f1"]):
            keepers.append(name)
    if keepers:
        text+=["","Các lượt chính đạt cả ba ngưỡng suốt quỹ đạo và giữ hiệu năng validation của C16 gồm "+", ".join(keepers)+"."]
    else:
        text+=["","Các lượt chính chưa đồng thời đạt cả ba ngưỡng ở mọi epoch và giữ hiệu năng validation của C16. Tiếp tục dùng C16 làm mốc so sánh."]
    (OUT/"KET_QUA.md").write_text("\n".join(text)+"\n",encoding="utf8")
    with (OUT/"tung_epoch.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model","epoch","train_ce","train_accuracy","train_macro_f1","val_ce","val_accuracy","val_macro_f1",
                         "gap_ce","gap_accuracy_pp","gap_macro_f1_pp","all_pass_ce010","checkpoint"])
        writer.writerows(csvrows)
    d.write_json(OUT/"audit.json",results)


if __name__=="__main__":
    main()
