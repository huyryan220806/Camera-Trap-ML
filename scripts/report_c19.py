"""Recompute all train-validation gaps from measured scores, including epoch zero."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from c18_camera import CE_GAP_LIMIT, KEYS, d, distances, gap, passes
from report_c15 import paired, vn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/colab/C19"
EXPERIMENT=ROOT/"outputs/c19"


def check(path,mode,rows,ref,draws):
    fit=d.read_json(path/"fit.json")
    if any(d.sha(path/k)!=v for k,v in fit["files"].items()): raise ValueError("Experiment file changed")
    prefix=mode+"_" if mode in ("image","sequence") else ""
    h=d.read_json(path/(prefix+"history.json"))
    if [r["epoch"] for r in h]!=list(range(41)): raise ValueError("Incomplete trajectory")
    epoch=fit["epoch"]
    with np.load(path/(prefix+"validation.npz")) as z:
        metric=gap.ParentMetrics(rows)
        m,pred=metric.get(z["crop_scores"])
        if (not np.array_equal(metric.ids,z["image_ids"]) or not np.array_equal(metric.truth,z["labels"])
            or not np.array_equal(pred,z["predicted"]) or any(abs(v-h[epoch]["val"][k])>1e-8 for k,v in m.items())):
            raise ValueError("Metric replay mismatch")
        compare=paired(z["crop_scores"],rows,ref,draws)
    for r in h:
        delta=distances(r["train"],r["val"])
        if not np.allclose(delta,r["gaps"]) or passes(delta)!=r["within_010"]:
            raise ValueError("Incorrect gap flag")
    changes=np.array([r["gaps"] for r in h[1:]])
    mask=changes <= np.array([CE_GAP_LIMIT,1,1])+1e-12
    return h,dict(seed=fit["seed"],epoch=epoch,point=h[epoch],initial=h[0]["gaps"],
                  maximum=changes.max(0).tolist(),tail_max=changes[-5:].max(0).tolist(),
                  passed_by_metric=mask.sum(0).tolist(),pass_epochs=(np.flatnonzero(mask.all(1))+1).tolist(),
                  last_five=int(mask[-5:].all(1).sum()),comparison=compare)


def plot(runs,title="C19 · Dự đoán từng ảnh ở seed 43",filename="train_validation_C19.png"):
    fig,ax=plt.subplots(2,3,figsize=(12.3,6.0),sharex=True)
    fig.subplots_adjust(top=.76,bottom=.16,left=.07,right=.98,wspace=.24,hspace=.30)
    fig.text(.07,.925,title,fontsize=19,weight="bold")
    fig.text(.07,.846,"4.402 ảnh train, 600 ảnh validation  ·  Điểm tròn đánh dấu checkpoint chọn trên train",fontsize=10)
    h,ep=runs["image / 43"]
    epochs=[r["epoch"] for r in h]
    colors=["#18577d","#bc4a2c"]
    for i,(key,name,th) in enumerate(zip(KEYS,("Cross-entropy","Accuracy (%)","Macro-F1 (%)"),(CE_GAP_LIMIT,1.,1.),strict=True)):
        upper,lower=ax[:,i]
        for s,col in zip(("train","val"),colors):
            v=[r[s][key]*(100 if i else 1) for r in h]
            upper.plot(epochs,v,color=col,lw=2,label="Train" if s=="train" else "Validation")
            upper.scatter(ep,v[ep],color=col,s=29,zorder=3)
        upper.set_title(name,loc="left",weight="bold")
        if i:
            vals=[100*r[s][k] for k in KEYS[1:] for s in ("train","val") for r in h]
            upper.set_ylim(min(vals)-.3,max(vals)+.3)
        delta=[r["gaps"][i] for r in h]
        lower.plot(epochs,delta,color="#74578a",lw=2,label="Chênh tuyệt đối")
        lower.axhspan(0,th,color="#74ad8e",alpha=.16)
        lower.axhline(th,color="#357759",ls="--",label="Ngưỡng cho phép")
        lower.set_ylim(0,max(th,max(delta))*1.12)
        lower.set_xlabel("Epoch")
        for panel in (upper,lower):
            panel.grid(axis="y",alpha=.16)
            panel.spines[["top","right"]].set_visible(False)
            panel.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            panel.yaxis.set_major_formatter(FuncFormatter(lambda x,pos,j=i:vn(x,1 if j else 2)))
    handles=[];labels=[]
    for panel in ax[:,0]:
        hs,ls=panel.get_legend_handles_labels();handles.extend(hs);labels.extend(ls)
    fig.legend(handles,labels,ncol=4,loc="lower center",frameon=False)
    fig.savefig(OUT/filename,dpi=155);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    meta=d.read_json(ROOT/"outputs/c16/expanded/pack/rows.json")
    rows=meta["val"]
    with np.load(ROOT/"outputs/c16/fit/C16_43/validation.npz") as f:
        if not np.array_equal(f["image_ids"],gap.ParentMetrics(rows).ids): raise ValueError("Baseline images differ")
        reference=f["crop_scores"]
    sites=len({r["location"] for r in rows})
    draws=np.random.default_rng(43).multinomial(sites,np.full(sites,1/sites),size=4000)
    labels={"image":"C19 từng ảnh","sequence":"C19 có ảnh cùng chuỗi","score":"Tên khoa học, ưu tiên điểm","gap":"Tên khoa học, ưu tiên chênh lệch"}
    summary,trajectories={},{}
    text=["# Kiểm tra chênh lệch train và validation","",
          "Một epoch đạt khi chênh cross-entropy ≤ 0,10 và hai chênh lệch accuracy, macro-F1 đều ≤ 1 điểm phần trăm. Các giá trị là độ chênh tuyệt đối của hai tập tại cùng epoch. Dùng seed 43 làm kết quả chính. Từng ảnh là chế độ chính, ghép ảnh cùng chuỗi là một thử nghiệm có thêm ngữ cảnh.","",
          "| Phương án | Seed | Epoch | CE val | Acc val | F1 val | Chênh CE / acc / F1 | Đạt từng ngưỡng trên 40 epoch¹ | Đạt cả ba |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    with (OUT/"tung_epoch.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model","seed","epoch","train_ce","train_accuracy","train_macro_f1","val_ce","val_accuracy","val_macro_f1",
                         "gap_ce","gap_accuracy_pp","gap_macro_f1_pp","all_pass_ce010","checkpoint"])
        for mode,name in labels.items():
            for seed in (43,44,45):
                path=(EXPERIMENT/"taxonomy"/mode if mode in ("score","gap") else EXPERIMENT)/f"C19_{seed}"
                h,s=check(path,mode,rows,reference,draws)
                label=f"{mode} / {seed}"
                trajectories[label]=(h,s["epoch"]);summary[label]=s
                for r in h:
                    writer.writerow([name,seed,r["epoch"],*(r[x][k] for x in ("train","val") for k in KEYS),*r["gaps"],r["within_010"],r["epoch"]==s["epoch"]])
                r=s["point"];v=r["val"];delta=r["gaps"]
                counts=" / ".join(str(n) for n in s["passed_by_metric"])
                text.append(f"| {name} | {seed} | {s['epoch']} | {vn(v[KEYS[0]],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | {vn(delta[0],4)} / {vn(delta[1])} / {vn(delta[2])} | {counts} | {len(s['pass_epochs'])}/40 |")
    plot(trajectories)
    primary=summary["image / 43"]; point=primary["point"]
    text+=["","¹ Số epoch đạt theo thứ tự CE, accuracy, macro-F1. Mẫu số là 40 lần cập nhật. CSV còn có epoch 0, là thời điểm khởi tạo.","",
          "![Train, validation và các ngưỡng](train_validation_C19.png)","","## Checkpoint C19 từng ảnh, seed 43","",
          "| Tập | Số ảnh | CE | Accuracy | Macro-F1 |","|---|---:|---:|---:|---:|"]
    for s,name in (("train","Train"),("val","Validation")):
        m=point[s];text.append(f"| {name} | {m['images']} | {vn(m[KEYS[0]],4)} | {vn(100*m['accuracy'])}% | {vn(100*m['macro_f1'])}% |")
    text+=["",f"Chênh CE cao nhất qua 40 epoch là {vn(primary['maximum'][0],4)}. Trong năm epoch cuối đạt đồng thời {primary['last_five']}/5. So với C16, số ảnh sửa đúng là {primary['comparison']['fixed']}, số ảnh nhận sai thêm là {primary['comparison']['regressed']}.",
           "","Trên cùng 600 ảnh, C16 seed 43 đạt CE 0,3369, accuracy 90,17% và macro-F1 90,06%. C16 dùng 4.322 ảnh train. C16+ và C19 dùng cùng 4.402 ảnh train. Với C19, có 175 ảnh validation thuộc chuỗi có ít nhất hai ảnh và 425 ảnh còn lại đứng riêng. Ảnh cùng chuỗi chỉ được gộp trong phạm vi một tập, dùng chung mô hình và công thức cho train lẫn validation.",
           "","Các kết quả được đo trên bộ validation đã dùng nhiều vòng. [Lịch sử từng epoch](tung_epoch.csv) · [Thử 17 tỷ trọng và mức đánh đổi](DANH_DOI.md) · [Thiết kế thí nghiệm](PROTOCOL.md) · [Đối chiếu C16, C16+ và C18](../C18/KET_QUA.md)"]
    (OUT/"KET_QUA.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    d.write_json(OUT/"audit.json",summary)


if __name__=="__main__": main()
