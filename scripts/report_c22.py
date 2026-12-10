"""Audit C22 against matched baselines and show original and expanded train gaps."""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c19_balanced import SequenceGroups
from c22_deer import EPOCHS, KEYS, OUT, PACK, PARENT, REPORT, ROOT, d, gap
from c22_training_images import DATA
from c18_camera import distances, passes
from report_c15 import paired, vn


def chart(run):
    fig,axs=plt.subplots(2,3,figsize=(12.1,6),sharex=True)
    fig.subplots_adjust(left=.067,right=.985,bottom=.16,top=.82,hspace=.38,wspace=.24)
    fig.text(.067,.93,"C22 · Bộ phân biệt mang lớn và nai",weight="bold",fontsize=18)
    fig.text(.067,.865,"Cấu hình dùng dữ liệu cũ và ảnh bổ sung. Chấm tròn đánh dấu epoch chọn bằng các camera trong train.",fontsize=10)
    for i,(mode,mode_name) in enumerate((("single","Từng ảnh"),("sequence","Có chuỗi"))):
        h=run["history"][mode]
        for j,(key,title) in enumerate(zip(KEYS,("Cross-entropy","Accuracy (%)","Macro-F1 (%)"))):
            ax=axs[i,j]
            vals=np.asarray([[r[s][key] for r in h] for s in ("train","val")])*(100 if j else 1)
            for seq,name,col in zip(vals,("Train mở rộng","Validation"),("#165a77","#be512f")):
                ax.plot(range(1,EPOCHS+1),seq,lw=2,color=col,label=name)
                ax.scatter(run["epoch"],seq[run["epoch"]-1],color=col,s=22,zorder=3)
            if i==0: ax.set_title(title,loc="left",weight="bold")
            if i==1: ax.set_xlabel("Epoch")
            if j==0: ax.set_ylabel(mode_name,weight="bold")
            ax.grid(axis="y",alpha=.18)
            ax.spines[["right","top"]].set_visible(False)
            ax.set_xticks([1,10,20,30,40])
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.savefig(REPORT/"train_validation.png",dpi=150)
    plt.close(fig)


def deer_errors(pred,y):
    return [int(((y==a)&(pred==b)).sum()) for a,b in ((0,2),(2,0))]


def main():
    run=d.read_json(REPORT/"metrics.json")
    valid=d.read_json(PACK/"rows.json")["val"]
    metric=gap.ParentMetrics(valid)
    with np.load(PARENT/"validation.npz") as z:
        base=z["crop_scores"]
        np.testing.assert_array_equal(metric.ids,z["image_ids"])
    refs={"single":base,"sequence":SequenceGroups(valid).pool(base)}
    with np.load(PACK/"val.npz") as anchor:
        direct=anchor["prior"]
        c13refs={"single":direct,"sequence":SequenceGroups(valid).pool(direct)}
    n_sites=len({r["location"] for r in valid})
    draws=np.random.default_rng(43).multinomial(n_sites,np.full(n_sites,1/n_sites),size=4000)
    names={"base":"C16","base13":"C13","control":"C22 chỉ học cặp loài từ ảnh cũ","expanded":"C22 học từ ảnh cũ + mới","independent":"C22 chỉ học cặp loài từ ảnh mới","C13_expanded":"C13 + cùng bộ học từ ảnh cũ và mới"}
    modes={"single":"Từng ảnh","sequence":"Có chuỗi"}
    new=d.read_json(DATA/"rows.json")
    audit=Counter(r["status"] for r in d.read_json(DATA/"audit.json"))
    old_c21=d.read_json(ROOT/"reports/colab/C21/result.json")["runs"]["C16_image"]
    i=old_c21["epoch"]
    internal=d.read_json(ROOT/"outputs/c21/train_selection.json")["C16"]
    inner=next(r for r in internal["candidates"] if r["penalty"]==internal["penalty"])["history"][i-1]
    outside=old_c21["history"][i]
    with np.load(ROOT/"outputs/c21/C16/image_validation.npz") as c21:
        change=paired(c21["crop_scores"],valid,base,draws)
    lines=["# C22 · Vì sao C21 kém đi và ảnh train bổ sung có giúp không?", "",
      f"Ở C21, nhánh giờ chụp và box chọn epoch {i}. Accuracy nội bộ khi giữ riêng camera cho nhánh mới là "
      f"{vn(100*inner['held']['accuracy'])}%, trong khi accuracy validation là {vn(100*outside['val']['accuracy'])}%. "
      f"Trên cùng 600 ảnh, nhánh này sửa đúng {change['fixed']} ảnh của C16 và làm sai thêm {change['regressed']} ảnh. "
      "Các fold của C21 chỉ huấn luyện lại phần hiệu chỉnh. Điểm C16 đầu vào cho các fold đã được tính bằng các chuyên gia từng học từ tập train. "
      "Điểm nội bộ đó vì vậy không đo được khả năng tổng quát hóa của toàn bộ mô hình đến camera mới.", "",
      f"Đã tải {sum(audit.values())} ảnh có box công bố trong SWG, lấy một ảnh cho mỗi chuỗi ở địa điểm train. Giữ {len(new)} ảnh "
      f"({sum(r['class_id']==0 for r in new)} mang lớn và {sum(r['class_id']==2 for r in new)} nai) ở {run['support_sites']} địa điểm. "
      f"Bộ lọc loại {audit['duplicate_frame']} ảnh trùng hoặc gần trùng toàn khung và {audit['duplicate_crop']} crop trùng hoặc gần trùng. "
      "Nhãn là nhãn nguồn của SWG, không phải xác nhận của chuyên gia cho từng crop. Tập cũ và validation giữ nguyên.", "",
      "## Kết quả trên cùng 600 ảnh validation", "",
      "| Bộ phân loại | Suy luận | Đúng / 600 | Accuracy | Macro-F1 | CE | Gap acc / F1 (điểm %) / CE, trên 4.402 ảnh train cũ | Gap acc / F1 (điểm %) / CE, trên toàn bộ train mở rộng | Epoch đạt đủ, cũ / mở rộng |",
      "|---|---|---:|---:|---:|---:|---|---|---:|"]
    def gaps(point):
        ce,acc,f1=point["gaps"]
        return f"{vn(acc)} / {vn(f1)} / {vn(ce,4)}"
    def add(name,mode,point,count):
        v=point["val"]
        lines.append(f"| {names[name]} | {modes[mode]} | {v['correct']} | {vn(100*v['accuracy'])}% | "
                     f"{vn(100*v['macro_f1'])}% | {vn(v[KEYS[0]],4)} | {gaps(point['original'])} | {gaps(point)} | {count} |")
    summary={}
    for mode,point in run["baseline"].items():
        add("base",mode,point,"—")
    for mode,point in run["baseline_c13"].items():
        add("base13",mode,point,"—")
    for name,r in run["runs"].items():
        summary[name]={}
        for mode,h in r["history"].items():
            if len(h)!=EPOCHS: raise ValueError("Incomplete training trace")
            for p in h:
                for cohort in (p,p["original"]):
                    delta=distances(cohort["train"],cohort["val"])
                    np.testing.assert_allclose(delta,cohort["gaps"],rtol=0,atol=1e-9)
                    if cohort["passes"]!=passes(delta): raise ValueError("Incorrect gap flag")
            file=OUT/name/(mode+"_validation.npz")
            if d.sha(file)!=r["comparisons"][mode]["sha256"]: raise ValueError("Prediction archive changed")
            with np.load(file) as f:
                pred=f["predicted"];scores=f["crop_scores"]
                v,labels=metric.get(scores)
                np.testing.assert_array_equal(labels,pred)
                np.testing.assert_array_equal(f["image_ids"],metric.ids)
                np.testing.assert_array_equal(f["labels"],metric.truth)
                for k in KEYS:
                    np.testing.assert_allclose(v[k],h[r["epoch"]-1]["val"][k],rtol=0,atol=1e-6)
            original_pass=sum(x["original"]["passes"] for x in h)
            all_pass=sum(x["passes"] for x in h)
            cp=h[r["epoch"]-1]
            ref=(refs if r["anchor"]=="C16" else c13refs)[mode]
            res=paired(scores,valid,ref,draws)
            res.update(pair_confusions=deer_errors(pred,metric.truth),passes_original=original_pass,
                       passes_expanded=all_pass,checkpoint_passes=cp["passes"],epoch=r["epoch"])
            summary[name][mode]=res
            add(name,mode,cp,f"{original_pass}/40 · {all_pass}/40")
    lines+=["","## Ảnh đổi nhãn dự đoán", "",
            "| Cấu hình | Suy luận | Mốc sai → đúng | Mốc đúng → sai | Mang lớn → nai | Nai → mang lớn | Khoảng 95% Δ accuracy so với mốc (điểm %) |",
            "|---|---|---:|---:|---:|---:|---|"]
    for anchor,mode_refs in (("C13",c13refs),("C16",refs)):
        for mode,ref in mode_refs.items():
            errs=deer_errors(metric.get(ref)[1],metric.truth)
            lines.append(f"| {anchor} | {modes[mode]} | — | — | {errs[0]} | {errs[1]} | — |")
    for name in summary:
        for mode,res in summary[name].items():
            lo,hi=np.asarray(res["paired_site_interval"])[:,0]*100
            err=res["pair_confusions"]
            lines.append(f"| {names[name]} | {modes[mode]} | {res['fixed']} | {res['regressed']} | {err[0]} | {err[1]} | [{vn(lo)}, {vn(hi)}] |")
    tr,va=run["original_recall"],run["validation_recall"]
    standardized=100*float(np.mean(tr["recall"]))
    with np.load(OUT/"support_features.npz") as ext:
        np.testing.assert_array_equal(ext["ids"],[r["crop_id"] for r in new])
        support_pred=ext["base"].argmax(1)
    support_truth=np.asarray([r["class_id"] for r in new])
    lines+=["","Khoảng 95% lấy từ 4.000 lần bootstrap ghép cặp theo địa điểm. Mỗi cấu hình được so với mô hình gốc C16 hoặc C13 tương ứng, dùng cùng chế độ suy luận.", "",
       "## C16 tổng quát hóa kém nhất ở loài nào?", "",
       f"Validation có 75 ảnh mỗi loài. Khi tính lại train với mỗi loài chiếm đúng 1/8 như validation, accuracy train là {vn(standardized)}%; "
       f"chênh lệch với validation khi đó là {vn(standardized-100*run['baseline']['single']['val']['accuracy'])} điểm phần trăm. "
       "Đây là phép chẩn đoán riêng. Các số nghiệm thu ở bảng chính vẫn dùng đủ ảnh với trọng số theo ảnh.", "",
       "| Loài | Train đúng / tổng | Val đúng / tổng | Recall train | Recall val | Train − val (điểm %) |",
       "|---|---:|---:|---:|---:|---:|"]
    cmap=d.read_json(PACK/"pack.json")["class_map"]
    for i in sorted(range(8),key=lambda i:va["recall"][i]-tr["recall"][i]):
        lines.append(f"| {cmap[str(i)]} | {tr['correct'][i]}/{tr['images'][i]} | {va['correct'][i]}/{va['images'][i]} | "
                     f"{vn(100*tr['recall'][i])}% | {vn(100*va['recall'][i])}% | {vn(100*(tr['recall'][i]-va['recall'][i]))} |")
    lines+=["", "Trước khi thêm dữ liệu, C16 gốc phân loại đúng "
       + " và ".join(f"{int(np.sum((support_truth==k)&(support_pred==k)))}/{int(np.sum(support_truth==k))} ảnh {name}"
                     for k,name in ((0,"mang lớn"),(2,"nai")))
       + " trên các chuỗi bổ sung. Đây là phép đo tám lớp trên hai loài được lấy mẫu có chủ đích ở địa điểm train.", "",
       "## Giao thức", "",
       f"- Mô hình chính là bộ phân biệt huấn luyện trên dữ liệu cũ và mới. Bộ đối chứng dùng cùng đặc trưng DINOv2 và BioCLIP, cùng cách huấn luyện nhưng chỉ có dữ liệu cũ. "
       "Thử thêm bộ chỉ học từ chuỗi mới. Mỗi bộ có năm bộ phân loại nhị phân. Toàn bộ tham số của từng bộ phân loại, kể cả tâm đặc trưng, được học riêng bằng bốn fold địa điểm. "
       "Chọn epoch bằng cross-entropy nhị phân cân bằng hai loài trên fold còn lại, trước khi chấm validation. Chọn epoch theo tiêu chí này cho từng lần chạy.",
       "- Giữ nguyên C16 cho các crop có loài đứng đầu ngoài cặp mang lớn–nai. Với crop có một trong hai loài dẫn đầu, giữ nguyên tổng điểm của cặp; "
       "bộ phân biệt từ ảnh quyết định 65% tỉ lệ phân bổ giữa hai loài. Các điểm của sáu loài còn lại giữ nguyên. Với chế độ chuỗi, gộp thêm ảnh cùng chuỗi bằng quy tắc đã dùng cho C16.",
       f"- Tám lớp, {run['fixed_original_images']} ảnh train cũ, {run['expanded_images']} ảnh sau bổ sung, 600 ảnh validation. Các hàng đối chứng cũng được chấm trên danh sách mở rộng để so sánh. "
       "Đối chứng ảnh cũ không học từ ảnh mới. Cột tập cũ cho phép kiểm tra việc thay đổi thành phần tập train có tự làm nhỏ gap hay không.",
       "- Ngưỡng từng epoch là chênh tuyệt đối accuracy ≤ 1 điểm phần trăm, macro-F1 ≤ 1 điểm phần trăm và CE ≤ 0,10. CE tính theo crop với trọng số đều theo ảnh; accuracy và macro-F1 tính theo ảnh. "
       "Chọn cặp loài dựa trên các lỗi đã biết ở validation nên đây là kết quả phát triển. Test giữ khóa; các phép đo dùng vùng con vật có sẵn.",
       "", "![Đường học khi bổ sung ảnh mang lớn và nai](train_validation.png)","",
       "[Lịch sử đủ 40 epoch](metrics.json) · [Kiểm tra checkpoint và sai số](audit.json)","",
       "## Tái lập từ thư mục dự án", "",
       "Môi trường của C14 dùng PyTorch, timm, OpenCLIP và gói ijson ghi trong requirements của dự án. "
       "Chạy lần lượt các lệnh dưới đây. Khâu tải kiểm tra lại tệp đã có và bộ trích đặc trưng tiếp tục từ các lô đã xác minh.",
       "", "```powershell", "$py = '.\\outputs\\c14_20261122\\env\\Scripts\\python.exe'",
       "& $py -X utf8 scripts/c22_training_images.py","& $py -X utf8 scripts/c22_features.py","& $py -X utf8 scripts/c22_deer.py",
       "& $py -X utf8 scripts/report_c22.py","```"]
    chart(run["runs"]["expanded"])
    d.write_json(REPORT/"audit.json",dict(c21_changes=change,runs=summary,screen=audit))
    (REPORT/"KET_QUA.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
