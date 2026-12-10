"""Compare the two C17 experiments with their measured C16 checkpoints."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D
import numpy as np

from c08_gap import ParentMetrics, d
from c14_loss_stop import CE
from report_c15 import gaps, paired, vn

SCORES = (CE, "accuracy", "macro_f1")


def plot(history, epoch, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(top=.76,bottom=.23,left=.065,right=.98,wspace=.24)
    fig.text(.065,.93,"C16+ khi cho phép huấn luyện đến 40 epoch",fontsize=20,weight="bold")
    fig.text(.065,.845,"Cùng dữ liệu và bộ kết hợp  ·  Seed 43  ·  4.402 ảnh train và 600 ảnh validation",fontsize=11)
    epochs=[r["epoch"] for r in history]
    score_values=[r[s][k]*100 for r in history for s in ("train","val") for k in SCORES[1:]]
    for i,(ax,key,title) in enumerate(zip(axes,SCORES,("Cross-entropy","Accuracy (%)","Macro-F1 (%)"),strict=True)):
        for s,color in (("train","#215783"),("val","#bd512d")):
            values=[r[s][key]*(100 if i else 1) for r in history]
            ax.plot(epochs,values,color=color,lw=2)
            ax.scatter(epoch,values[epoch],color=color,s=27,zorder=5)
        if i: ax.set_ylim(min(score_values)-.35,max(score_values)+.35)
        ax.axvline(6,color="#726759",ls=":",lw=1.4)
        ax.axvline(epoch,color="#62568e",ls="--",lw=1.2)
        ax.set_title(title,loc="left",weight="bold")
        ax.set_xlabel("Epoch cập nhật bộ kết hợp")
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos,digits=(1 if i else 2):vn(x,digits)))
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,label=label) for c,ls,label in
        [("#215783","-","Train"),("#bd512d","-","Validation"),("#726759",":","Dừng cũ · 6"),
         ("#62568e","--",f"Chọn theo loss · {epoch}")]],loc="lower center",ncol=4,frameon=False)
    fig.savefig(out,dpi=150)
    plt.close(fig)


def main(args):
    out=args.report
    out.mkdir(parents=True,exist_ok=True)
    valid=d.read_json(args.data/"pack/rows.json")["val"]
    metric=ParentMetrics(valid)
    nsites=len(set(r["location"] for r in valid))
    draws=np.random.default_rng(43).multinomial(nsites,np.full(nsites,1/nsites),size=4000)
    with np.load(args.c16/"validation.npz") as f: baseline=f["crop_scores"]
    prefix=["# C17 · Kiểm tra việc dừng ở epoch 6","",
        "C16+ đổi từ 541 xuống 540 rồi 539 ảnh đúng ở epoch 4, 5 và 6. Quy tắc cũ so mỗi epoch với đỉnh validation đã thấy. Hai lần liên tiếp hụt ít nhất một ảnh ở accuracy hoặc 0,10 điểm phần trăm ở macro-F1 đủ để dừng sau epoch 5. Cả hai điều kiện phân loại đều kích hoạt ở epoch 6. Loss vẫn giảm. Checkpoint cũ lấy epoch 4 vì có loss thấp nhất trong số các epoch đạt sàn accuracy và macro-F1.","",
        "HR-Attrition bắt đầu đếm patience từ epoch 24, chờ 10 epoch, mức cải thiện loss tối thiểu 0,0001, tối đa 40 epoch. Nhóm đo lại train gốc và validation bằng mô hình EMA ở chế độ đánh giá. Mô hình HR chọn epoch 39, dự đoán đúng 5/36 ca nghỉ việc ở test theo ma trận nhầm lẫn đã công bố. Với ảnh bẫy, mỗi epoch ở đây cập nhật trọng số kết hợp những bộ phân loại đã học. Giữ cách đo trên train gốc và áp dụng quy tắc theo loss của HR cho thí nghiệm đối chứng. [Notebook HR-Attrition](https://github.com/huyryan220806/HR-Attrition/blob/f7eaffd186b6db323bd6b4182768db89e1ad3afb/HRAttrition.ipynb) · [Kết quả HR](https://github.com/huyryan220806/HR-Attrition/blob/f7eaffd186b6db323bd6b4182768db89e1ad3afb/README.md)","",
        "![Đối chứng chỉ thay quy tắc dừng](doi_chung_40_epoch.png)","","## Kết quả trên 600 ảnh validation","",
        "| Mô hình / seed | Chọn / dừng | CE val | Accuracy val | Macro-F1 val | Đúng | Chênh CE | Chênh acc / F1 (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def table(name,ep,stop,h):
        p=h[ep]; v=p["val"]; diff=gaps(p)
        worst=np.max([gaps(r) for r in h[-5:]],axis=0)
        return (f"| {name} | {ep} / {stop} | {vn(v[CE],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | "
                f"{v['correct']} | {vn(diff[0],4)} | {vn(diff[1])} / {vn(diff[2])} | {vn(worst[1])} / {vn(worst[2])} |")
    for reference,label in ((args.c16,"C16 / 43"),(args.parent/"C16plus_43","C16+ / 43")):
        r=d.read_json(reference/"fit.json")
        prefix.append(table(label,r["selected_epoch"],r["stopped_epoch"],d.read_json(reference/"history.json")))
    results={}
    for seed in (43,44,45):
        for tag,label in (("patience","Đối chứng"),("pair","C17 hai cặp loài")):
            folder=args.runs/f"{tag}_{seed}"
            r=d.read_json(folder/"fit.json")
            if any(d.sha(folder/k)!=v for k,v in r["files"].items()):
                raise ValueError("Modified experiment files")
            h=d.read_json(folder/"history.json")
            ep=r["epoch"]; p=h[ep]
            prefix.append(table(f"{label} / {seed}",ep,r["stop"],h))
            with np.load(folder/"validation.npz") as f:
                scores=f["crop_scores"]
                m,pred=metric.get(scores)
                if (not np.array_equal(pred,f["predicted"]) or not np.array_equal(f["image_ids"],metric.ids)
                        or any(abs(m[k]-p["val"][k])>1e-9 for k in m)):
                    raise ValueError("Reference predictions disagree")
            original_tail=np.max([gaps(row,"train_original") for row in h[-5:]],axis=0).tolist()
            results[f"{tag}_{seed}"]=dict(selected=ep,stopped=r["stop"],eligible_epoch=r["eligible_epoch"],
                   point=p,original_gaps=gaps(p,"train_original"),full_gaps=gaps(p),original_tail=original_tail,
                   full_tail=np.max([gaps(row) for row in h[-5:]],axis=0).tolist(),
                   muntjac_as_sambar=int(((metric.truth==0)&(pred==2)).sum()),
                   masked_as_common_civet=int(((metric.truth==5)&(pred==4)).sum()),
                   **paired(scores,valid,baseline,draws))
            if tag=="patience" and seed==43: plot(h,ep,out/"doi_chung_40_epoch.png")
    ctrl=results["patience_43"]; spec=results["pair_43"]
    prefix+=["","## So với dừng sớm và so với C16 chính","",
             f"Seed 43, nếu áp lại sàn phân loại cũ sau khi quan sát đủ 40 epoch của đối chứng, epoch tốt nhất theo loss trong số đủ điều kiện vẫn là {ctrl['eligible_epoch']}. Ở nhánh hai cặp loài, số ảnh mang lớn bị nhận thành nai sambar là {spec['muntjac_as_sambar']} (đối chứng {ctrl['muntjac_as_sambar']}); số ảnh cầy vòi mốc bị nhận thành cầy vòi hương là {spec['masked_as_common_civet']} (đối chứng {ctrl['masked_as_common_civet']}).",""]
    for label,run in (("Đối chứng",ctrl),("C17 hai cặp loài",spec)):
        ci=np.asarray(run["paired_site_interval"])*[100,100,1]
        orig=run["original_gaps"]
        prefix.append(f"{label} (seed 43) so với C16 chính sửa đúng {run['fixed']} ảnh và sai thêm {run['regressed']} ảnh. Khoảng bootstrap 95% ghép cặp theo {nsites} camera là [{vn(ci[0,0])}, {vn(ci[1,0])}] điểm % cho accuracy và [{vn(ci[0,2],4)}, {vn(ci[1,2],4)}] cho chênh CE. Trên 4.246 ảnh train gốc, các khoảng cách là {vn(orig[0],4)} CE, {vn(orig[1])} điểm accuracy và {vn(orig[2])} điểm macro-F1.")
        prefix.append("")
    prefix+=["Giữ C16 làm mốc phát triển và C13-ES cho demo. Chọn checkpoint chỉ theo CE cải thiện validation loss ở seed 43 nhưng làm giảm số ảnh đúng, mở rộng khoảng cách train–validation. Sáu lần chạy dùng cùng bộ validation phát triển, trong đó seed 43 là kết quả chính. Tập test tiếp tục được giữ kín.","",
             "Từ thư mục gốc, chạy lại trong môi trường C16 bằng `python scripts/c17_train.py` và `python scripts/report_c17.py`. Checkpoint, lịch sử từng epoch và dự đoán theo ảnh nằm trong `outputs/c17/`. [Thiết kế thử nghiệm](PROTOCOL.md)"]
    (out/"KET_QUA.md").write_text("\n".join(prefix)+"\n",encoding="utf-8")
    d.write_json(out/"audit.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key,default in (("data","outputs/c16/expanded"),("parent","outputs/c16/expanded_fit"),
            ("c16","outputs/c16/fit/C16_43"),("runs","outputs/c17"),("report","reports/colab/C17")):
        parser.add_argument("--"+key,type=Path,default=Path(default))
    main(parser.parse_args())
