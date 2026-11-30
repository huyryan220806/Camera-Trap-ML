"""Plot actual C15 epochs and check the performance targets on both train cohorts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np

from c14_loss_stop import CE,StopOnValidation
from c08_gap import ParentMetrics,d
from report_c09 import bootstrap


KEYS=(CE,"accuracy","macro_f1")


def gaps(point,train="train"):
    return [abs(point[train][k]-point["val"][k])*scale for k,scale in zip(KEYS,(1,100,100))]


def vn(value,digits=2):
    return f"{value:.{digits}f}".replace(".",",")


def draw(trajectories,out):
    fig,axs=plt.subplots(2,3,figsize=(13.6,7.1))
    fig.subplots_adjust(left=.095,right=.975,top=.82,bottom=.17,wspace=.26,hspace=.43)
    navy,red,green="#174f7b","#b6492e","#338455"
    fig.text(.095,.94,"C15   |   Đường học đo trên ảnh bẫy camera",fontsize=21,weight="bold",color="#172938")
    fig.text(.095,.881,"Seed 43   ·   4.322 ảnh train, 600 ảnh validation   ·   Chấm cùng một bộ suy luận ở mỗi epoch",fontsize=11)
    titles=("Loss (cross-entropy)","Accuracy (%)","Macro-F1 (%)")
    bounds=[[.29],[90.8],[90.8]]
    for h,_,_ in trajectories.values():
        for r in h:
            for i,k in enumerate(KEYS):
                bounds[i].extend(r[s][k]*(1 if i==0 else 100) for s in ("val","train"))
    bounds[1]=bounds[2]=bounds[1]+bounds[2]
    for row,(name,(h,chosen,stop)) in enumerate(trajectories.items()):
        epochs=[r["epoch"] for r in h]
        for i,(ax,k) in enumerate(zip(axs[row],KEYS)):
            scale=1 if i==0 else 100
            tr=np.array([r["train"][k]*scale for r in h])
            val=np.array([r["val"][k]*scale for r in h])
            if i:
                ax.fill_between(epochs,tr-1,tr+1,color=green,alpha=.10,linewidth=0)
            ax.axhline(.29 if i==0 else 90.8,color=green,linestyle=(0,(5,3)),lw=1.2)
            ax.axvline(chosen,color="#7b608c",ls="--",lw=1.15)
            ax.axvline(stop,color="#595959",ls=":",lw=1.1)
            for y,c in ((tr,navy),(val,red)):
                ax.plot(epochs,y,color=c,lw=2.2)
                ax.scatter(chosen,y[epochs.index(chosen)],s=38,color=c,edgecolor="white",zorder=4)
            pad=.012 if i==0 else 1.2
            ax.set_ylim(min(bounds[i])-pad,max(bounds[i])+pad)
            ax.set_xlim(-.35,stop+.45)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            digits=2 if i==0 else 1
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_,digits=digits:vn(x,digits)))
            ax.grid(axis="y",alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
            if row==0: ax.set_title(titles[i],loc="left",weight="bold",fontsize=13,pad=9)
            if i==0: ax.set_ylabel(name,weight="bold",fontsize=13,labelpad=10)
            if row==1: ax.set_xlabel("Epoch")
    handles=[Line2D([],[],lw=2.2,color=navy,label="Train"),Line2D([],[],lw=2.2,color=red,label="Validation"),
             Line2D([],[],lw=1.2,ls="--",color=green,label="Mốc phác thảo"),
             Patch(facecolor=green,alpha=.15,label="Trong 1 điểm % của train"),
             Line2D([],[],color="#7b608c",ls="--",label="Khôi phục"),Line2D([],[],ls=":",color="#595959",label="Dừng")]
    fig.legend(handles=handles,loc="lower center",ncol=6,frameon=False,bbox_to_anchor=(.53,.022),fontsize=9.7)
    fig.savefig(out,dpi=155,facecolor="white")
    plt.close(fig)


def paired(scores,rows,ref,draws):
    unique,idx=np.unique([r["image_id"] for r in rows],return_inverse=True)
    info={r["image_id"]:r for r in rows}
    truth=np.array([info[i]["class_id"] for i in unique])
    _,site=np.unique([info[i]["location"] for i in unique],return_inverse=True)
    group=ParentMetrics(rows)
    def totals(p):
        _,cls=group.get(p)
        cm=np.bincount(site*64+8*truth+cls,minlength=64*(site.max()+1)).reshape(-1,64)
        ce=-np.log(np.maximum(p[np.arange(len(rows)),group.crop_y],1e-30))
        per_image=np.bincount(idx,weights=ce)/np.bincount(idx)
        return cls,bootstrap(cm,np.bincount(site,weights=per_image),draws)
    first,refb=totals(ref)
    pred,b=totals(scores)
    return dict(fixed=int(np.sum((first!=truth)&(pred==truth))),regressed=int(np.sum((first==truth)&(pred!=truth))),
                paired_site_interval=np.quantile(b-refb,[.025,.975],axis=0).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","fit","reference","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=d.read_json(a.pack/"rows.json")
    ref=d.read_json(a.reference)["at_checkpoint"]
    with np.load(a.pack/"val.npz") as f: prior=f["prior"]
    anchors={s:None for s in ("train","val")}
    for s in anchors:
        with np.load(a.pack/(s+".npz")) as f: anchors[s]=ParentMetrics(rows[s]).get(f["prior"])[0]
    nsite=len({r["location"] for r in rows["val"]})
    draws=np.random.default_rng(43).multinomial(nsite,np.full(nsite,1/nsite),size=4000)
    series,results={},{}
    def table(tag,step,p,tail):
        v=p["val"]
        g=gaps(p)
        return (f"| {tag} | {step} | {vn(v[CE],4)} | {v['correct']}/600 | {vn(100*v['accuracy'])}% | "
                f"{vn(100*v['macro_f1'])}% | {vn(g[0],4)} | {vn(g[1])} / {vn(g[2])} | {tail} |")
    lines=["# Kết quả C15","",
           "Mốc phác thảo đọc xấp xỉ từ hình: CE 0,29, accuracy và macro-F1 90,8%. Một ảnh trong validation tương ứng 0,167 điểm phần trăm accuracy. Mỗi điểm trên hình là một phép đo trực tiếp; epoch 0 là bộ phân loại trước cập nhật đầu tiên.","",
           "![Đường học C15 và C15-R](duong_hoc_C15.png)","",
           "| Run | Khôi phục / dừng | CE val | Đúng | Accuracy val | Macro-F1 val | Chênh CE | Chênh acc / F1 (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|",table("C13-ES","14 / 19",anchors,"—"),
           table("C14B ValStop","15 / 15",ref,"1,86 / 1,97")]
    for name in ("C15_43","C15R_43","C15_base_43","C15_44","C15_45","C15R_44","C15R_45"):
        folder=a.fit/name
        meta=d.read_json(folder/"fit.json")
        if any(d.sha(folder/k)!=v for k,v in meta["files"].items()):
            raise ValueError("Checkpoint export file hash mismatch")
        hist=d.read_json(folder/"history.json")
        monitor=StopOnValidation(anchors["val"])
        for i,r in enumerate(hist):
            t=monitor.observe(i,r["val"])
            if r["epoch"]!=i or any(r[k]!=v for k,v in t.items()) or (t["reason"] and i!=len(hist)-1):
                raise ValueError("Invalid recorded stopping trace")
        selected,stop=meta["selected_epoch"],meta["stopped_epoch"]
        if selected!=monitor.selected() or stop!=hist[-1]["epoch"]:
            raise ValueError("Wrong checkpoint")
        p=hist[selected]
        last=[r for r in hist if r["epoch"]>0][-5:]
        worst=np.max([gaps(r) for r in last],axis=0)
        fixed_worst=np.max([gaps(r,"train_original") for r in last],axis=0)
        key=gaps(p)
        gates=dict(lower_validation_ce=p["val"][CE]<ref["val"][CE],
                   lower_ce_gap=key[0]<gaps(ref)[0],maintain_c13=all(p["val"][k]>=anchors["val"][k]-1e-12 for k in KEYS[1:]),
                   checkpoint_gap=max(key[1:])<=1,each_final_epoch_gap=len(last)==5 and max(worst[1:])<=1,
                   original_train_gap=max(gaps(p,"train_original")[1:]+list(fixed_worst[1:]))<=1)
        with np.load(folder/"validation.npz") as f:
            score=f["crop_scores"]
            calc=ParentMetrics(rows["val"])
            metrics,pred=calc.get(score)
            if (not np.array_equal(f["image_ids"],calc.ids) or not np.array_equal(f["predicted"],pred)
                    or any(abs(metrics[k]-p["val"][k])>1e-7 for k in KEYS)):
                raise ValueError("Scores and reported metrics disagree")
        gates={k:bool(v) for k,v in gates.items()}
        errors=np.bincount(calc.truth[pred!=calc.truth],minlength=8)
        results[name]=dict(selected=selected,stopped=stop,point=p,tail_max=worst.tolist(),errors_per_species=errors.tolist(),
                           original_train_gaps=gaps(p,"train_original"),fixed_tail_max=fixed_worst.tolist(),
                           gates=gates,passed=all(gates.values()),**paired(score,rows["val"],prior,draws))
        lines.append(table(name,f"{selected} / {stop}",p," / ".join(vn(v) for v in worst[1:])))
        if name in ("C15_43","C15R_43"):
            series["C15" if name=="C15_43" else "C15-R"]=(hist,selected,stop)
    draw(series,a.out/"duong_hoc_C15.png")
    lines+=["","## Đọc kết quả","",
            "Các gap là trị tuyệt đối. C13, C14B và C15_base chấm train trên 4.246 ảnh. Các run mở rộng chấm toàn bộ 4.322 ảnh. Cả bảy run dùng cùng 600 ảnh từ 102 địa điểm validation. File audit lưu cả các chênh lệch khi giữ cố định 4.246 ảnh train cũ.",""]
    for name in ("C15_43","C15R_43"):
        m=results[name]
        ci=np.array(m["paired_site_interval"])*[100,100,1]
        metrics=m["point"]["val"]
        lines.append(f"* {name}: so với C13 sửa đúng {m['fixed']} ảnh và sai thêm {m['regressed']} ảnh. Trên train cũ cố định, chênh accuracy / F1 là "
                     + " / ".join(vn(v) for v in m["original_train_gaps"][1:])+" điểm %. "
                     +f"Khoảng bootstrap ghép cặp 95% theo địa điểm cho chênh accuracy so với C13 là [{vn(ci[0,0])}; {vn(ci[1,0])}] điểm %. "
                     +f"So với nét xanh, validation còn cách mốc loss khoảng {vn(metrics[CE]-.29,4)}, accuracy {vn(90.8-100*metrics['accuracy'])} và macro-F1 {vn(90.8-100*metrics['macro_f1'])} điểm %.")
    base_labels=ParentMetrics(rows["val"]).get(prior)[1]
    truth=ParentMetrics(rows["val"]).truth
    base_errors=np.bincount(truth[base_labels!=truth],minlength=8)
    names=d.read_json(a.pack/"pack.json")["class_map"]
    lines+=["","### Ảnh validation nhận nhầm theo loài","",
            "| Nhãn loài SWG | Số ảnh | C13-ES sai | C15 sai | C15-R sai |","|---|---:|---:|---:|---:|"]
    for i in range(8):
        lines.append(f"| {names[str(i)]} | {int((truth==i).sum())} | {base_errors[i]} | "
                     f"{results['C15_43']['errors_per_species'][i]} | {results['C15R_43']['errors_per_species'][i]} |")
    chosen=[name for name in ("C15_43","C15R_43") if results[name]["passed"]]
    lines+=["","## Dữ liệu và quyết định","",
            "Từ 142 ứng viên train: cách ly 17 ảnh do bộ lọc trùng/gần trùng, 49 ảnh bị loại sau duyệt khả năng nhìn rõ trong box, giữ 76 ảnh từ 76 chuỗi và 61 địa điểm (83 crop). Bộ bổ sung gồm 26 ảnh nai sambar, 21 mang lớn, 18 lợn rừng và 11 cầy vòi hương. Không có ảnh cầy vòi mốc mới. Cùng phương pháp ở seed 43 trên train cũ đúng "
            +str(results["C15_base_43"]["point"]["val"]["correct"])+" ảnh, trên train mở rộng đúng "+str(results["C15_43"]["point"]["val"]["correct"])+" ảnh.","",
            ("Các run đạt tiêu chí: "+", ".join(chosen)) if chosen else "Giữ C13-ES trong demo. Các thử nghiệm C15 chưa đồng thời đạt sàn validation và khoảng cách theo yêu cầu.",
            "", "Validation được theo dõi để dừng và chọn checkpoint, và đã được dùng ở các vòng trước. Ba seed vẫn dùng cùng bộ ảnh. Ước lượng bootstrap ở đây mô tả độ bất định trên các địa điểm validation sau chọn mô hình. Tập test khóa trong toàn bộ thử nghiệm."]
    (a.out/"KET_QUA.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    d.write_json(a.out/"audit.json",dict(primary_seed=43,validation_sites=nsite,benchmarks=dict(C13=anchors,C14=ref),runs=results,
                                         approved_primary=chosen,test_evaluated=False))


if __name__=="__main__":
    main()
