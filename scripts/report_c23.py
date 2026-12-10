"""Summarize and independently audit C23 per-epoch gaps and paired predictions."""
import json
import sqlite3
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from PIL import Image

from c23_deer_group import OUT, REPORT, deer
from c18_camera import distances, passes
from report_c15 import vn


def error_gallery(metric, valid):
    kit=deer.ROOT/"outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"
    manifest={r["crop_id"]:r for r in (json.loads(line) for line in (kit/"data/val.jsonl").read_bytes().splitlines())}
    names=["Mang lớn","Thỏ vằn","Nai","Sơn dương","Cầy vòi hương","Cầy vòi mốc","Gà lôi trắng","Lợn rừng"]
    with np.load(deer.PARENT/"validation.npz") as ref, np.load(OUT/"single_validation.npz") as c23:
        np.testing.assert_array_equal(ref["image_ids"],metric.ids)
        np.testing.assert_array_equal(c23["image_ids"],metric.ids)
        active=np.bincount(metric.idx,weights=np.isin(ref["crop_scores"].argmax(1),deer.PAIR))>0
        ids=np.flatnonzero(np.isin(metric.truth,deer.PAIR)&(ref["predicted"]!=metric.truth)&~active)
        predictions=c23["predicted"]
    fig,axes=plt.subplots((len(ids)+3)//4,4,figsize=(11,2.3*((len(ids)+3)//4)))
    fig.subplots_adjust(top=.925,bottom=.015,left=.015,right=.985,wspace=.12,hspace=.25)
    fig.suptitle("20 ảnh C16 nhận sai và C22 bỏ qua",fontsize=17,fontweight="bold",y=.98)
    fig.text(.5,.945,"Nhãn SWG → dự đoán C23 khi xét từng ảnh. Hiển thị crop lớn nhất của mỗi ảnh.",
             ha="center",fontsize=10)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax,n in zip(axes.flat,ids):
        crops=[manifest[valid[i]["crop_id"]] for i in np.flatnonzero(metric.idx==n)]
        crop=max(crops,key=lambda r:np.prod(r["crop_size"]))
        path=kit/crop["path"]
        if crop["image_id"]!=metric.ids[n] or deer.d.sha(path)!=crop["sha256"]:
            raise ValueError("Error review crop binding mismatch")
        with Image.open(path) as im:
            picture=im.convert("RGB")
            picture.thumbnail((420,250),Image.Resampling.LANCZOS)
            ax.imshow(picture)
        correct=predictions[n]==metric.truth[n]
        ax.set_title(f"{names[metric.truth[n]]} → {names[predictions[n]]}",fontsize=9.5,
                     color="#08734e" if correct else "#923e2d",pad=3)
    fig.savefig(REPORT/"anh_can_xem.png",dpi=120)
    plt.close(fig)
    return {str(metric.ids[n]) for n in ids if predictions[n]!=metric.truth[n]}


def neighboring_frames(meta, remaining):
    """Inventory nearby frames for every image before considering labels or error status."""
    train=meta["train"]+meta["extra"]+deer.d.read_json(deer.DATA/"rows.json")
    groups={"train":train,"val":meta["val"]}
    used={r["image_id"] for rows in groups.values() for r in rows}
    eligible={}
    counts={}
    db_path=(deer.ROOT/"data/interim/swg.sqlite").resolve().as_uri()+"?mode=ro"
    with sqlite3.connect(db_path,uri=True) as db:
        for split,rows in groups.items():
            parents={r["image_id"]:r for r in rows}
            by_sequence={}
            selected={}
            for ident,row in sorted(parents.items()):
                key=(row["seq_id"],row["location"])
                if key not in by_sequence:
                    frames=db.execute("SELECT id,datetime,file_name FROM images WHERE seq_id=? AND location=? AND is_public=1 AND corrupt=0",key)
                    by_sequence[key]={i:(datetime.fromisoformat(t),name) for i,t,name in frames if t and name.startswith("public/")}
                event=by_sequence[key]
                if ident not in event:
                    continue
                clock=event[ident][0]
                nearest=min(((abs((t-clock).total_seconds()),i,name) for i,(t,name) in event.items() if i not in used),default=None)
                if nearest is not None and nearest[0]<=10:
                    delta,i,name=nearest
                    selected[ident]=dict(image_id=i,file_name=name,seconds=delta)
            eligible[split]=selected
            counts[split]=dict(total=len(parents),eligible=len(selected),distinct=len({r["image_id"] for r in selected.values()}))
    counts["remaining"]=dict(total=len(remaining),eligible=len(remaining & eligible["val"].keys()))
    deer.d.write_json(OUT/"nearby_frame_manifest.json",eligible)
    deer.d.write_json(REPORT/"nearby_frame_counts.json",counts)
    return counts


def plot_metric(ax, history, key, epoch):
    is_ce = key == deer.KEYS[0]
    step = .02 if is_ce else .5
    scale = 1 if is_ce else 100
    ax.axvline(epoch, color="#707880", lw=.9, ls=":", zorder=0)
    curves = []
    for split, name, color, style in (("train","Train","#18587b","-"), ("val","Validation","#ad492b","--")):
        values = np.array([row[split][key] for row in history]) * scale
        curves.append(values)
        ax.plot(np.arange(1, len(values)+1), values, color=color, ls=style, lw=1.7, label=name)
        ax.scatter(epoch, values[epoch-1], s=19, color=color, edgecolor="white", linewidth=.6, zorder=4)
    low, high = np.min(curves), np.max(curves)
    pad = max((high-low)*.055, step*.12)
    low, high = low-pad, high+pad
    ticks = np.arange(np.ceil(low/step), np.floor(high/step)+1) * step
    ax.set_yticks(ticks)
    ax.set_ylim(low, high)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: vn(x, 2 if is_ce else 1)))
    ax.set_xticks([1,10,20,31,40])
    ax.set_xlim(.4,len(history)+.6)
    ax.grid(axis="y",color="#d8dde1",lw=.6)
    ax.spines[["right","top"]].set_visible(False)


def chart(histories, epoch):
    labels = ("Cross-entropy","Accuracy (%)","Macro-F1 (%)")
    fig, axes = plt.subplots(2, 3, figsize=(11.5,5.55), sharex=True)
    fig.subplots_adjust(left=.083,right=.989,bottom=.154,top=.82,hspace=.21,wspace=.20)
    fig.text(.083,.933,"C23 · Phân loại tám loài qua 40 epoch",weight="bold",fontsize=16)
    fig.text(.083,.885,f"4.721 ảnh train và 600 ảnh validation. Vạch dọc đánh dấu epoch {epoch}, được chọn trên các địa điểm trong train.",fontsize=10)
    for i,(mode,title) in enumerate((("single","Từng ảnh"),("sequence","Có chuỗi"))):
        for j,key in enumerate(deer.KEYS):
            ax = axes[i,j]
            plot_metric(ax,histories[mode],key,epoch)
            if j == 0: ax.set_ylabel(title,weight="bold")
            if i == 0: ax.set_title(labels[j],loc="left",weight="bold",fontsize=11)
    fig.supxlabel("Epoch",y=.077,fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.savefig(REPORT/"train_validation.png",dpi=180)
    plt.close(fig)


def main():
    run=deer.d.read_json(REPORT/"metrics.json")
    prev=deer.d.read_json(deer.REPORT/"metrics.json")
    meta=deer.d.read_json(deer.PACK/"rows.json")
    valid=meta["val"]
    metric=deer.gap.ParentMetrics(valid)
    epoch=run["epoch"]
    lines=["# C23 · Kiểm tra các ảnh mà bộ phân biệt mang lớn–nai bỏ qua","",
           f"Trong {run['old_wrong_deer']} ảnh mang lớn hoặc nai mà C16 đoán sai khi xét từng ảnh, có {run['unreachable']} ảnh "
           "mà tất cả các crop đều có loài khác đứng đầu. Với các ảnh đó, C22 trả nguyên điểm C16. "
           "C23 thêm bộ phân loại nhị phân để ước lượng tổng điểm của nhóm mang lớn–nai trực tiếp từ hình ảnh. "
           "Nó kết hợp điểm nhóm với C16 theo trung bình log-odds, trọng số bằng nhau. "
           "Bộ phân biệt hai loài của C22 đã được khóa ở epoch 31, quyết định 65% cách chia điểm trong nhóm. "
           "Sáu loài khác giữ tỉ lệ điểm tương đối của C16.", "",
           "| Mô hình | Chế độ | Đúng / 600 | Accuracy val | Macro-F1 val | CE val | Gap acc / F1 / CE (train cũ) | Gap acc / F1 / CE (train mở rộng) |",
           "|---|---|---:|---:|---:|---:|---|---|"]
    gapstr=lambda r: f"{vn(r['gaps'][1])} / {vn(r['gaps'][2])} / {vn(r['gaps'][0],4)}"
    def add(name,mode,r):
        v=r["val"]
        lines.append(f"| {name} | {mode} | {v['correct']} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | "
                     f"{vn(v[deer.KEYS[0]],4)} | {gapstr(r['original'])} | {gapstr(r)} |")
    c22=prev["runs"]["expanded"]
    best22=prev["runs"]["control"]
    statistics={}
    for mode,label in (("single","Từng ảnh"),("sequence","Có chuỗi")):
        h=run["history"][mode]
        if len(h)!=deer.EPOCHS: raise ValueError("Incomplete trajectory")
        for row in h:
            for rec in (row,row["original"]):
                gaps=distances(rec["train"],rec["val"])
                np.testing.assert_allclose(rec["gaps"],gaps,atol=1e-12,rtol=0)
                if passes(gaps)!=rec["passes"]: raise ValueError("Invalid acceptance result")
        with np.load(OUT/(mode+"_validation.npz")) as f:
            np.testing.assert_array_equal(f["labels"],metric.truth)
            np.testing.assert_array_equal(f["image_ids"],metric.ids)
            measured,pred=metric.get(f["crop_scores"])
            np.testing.assert_array_equal(f["predicted"],pred)
            for k in deer.KEYS:
                np.testing.assert_allclose(measured[k],h[epoch-1]["val"][k],atol=1e-6,rtol=0)
        add("C16",label,prev["baseline"][mode])
        add("C22 · train cũ",label,best22["history"][mode][best22["epoch"]-1])
        add("C22 · train mở rộng",label,c22["history"][mode][c22["epoch"]-1])
        add("C23 · train mở rộng",label,h[epoch-1])
        statistics[mode]={}
        for cohort in ("original","expanded"):
            records=[r["original"] if cohort=="original" else r for r in h]
            arr=np.array([r["gaps"] for r in records])
            ok=arr<=np.array([.10,1.,1.])+1e-12
            statistics[mode][cohort]=dict(per_metric=ok.sum(0).tolist(),all_epochs=int(ok.all(1).sum()),
                                         last_five=int(ok[-5:].all(1).sum()))
    lines+=["","Gap là chênh lệch tuyệt đối. Accuracy và macro-F1 dùng điểm phần trăm. CE dùng đơn vị cross-entropy. "
            "Đối chiếu riêng 4.402 ảnh train ban đầu và 4.721 ảnh sau bổ sung để thấy ảnh hưởng của thành phần tập train.", "",
            "## C23 sửa được những ảnh nào?", "",
            "| So với C22 mở rộng | Sửa đúng / sai thêm trong hai loài | Sửa đúng / sai thêm ở sáu loài khác | Đúng trong 20 ảnh C22 từng bỏ qua¹ | Khoảng 95% Δ accuracy (điểm %) |",
            "|---|---:|---:|---:|---|"]
    for mode,label in (("single","Từng ảnh"),("sequence","Có chuỗi")):
        r=run["audit"][mode]["vs_c22"]
        lo,hi=np.array(r["paired_site_interval"])[:,0]*100
        lines.append(f"| {label} | {r['fixed_deer']} / {r['regressed_deer']} | {r['fixed_other']} / {r['regressed_other']} | "
                     f"{r['rescued_unreachable']}/20 | [{vn(lo)}, {vn(hi)}] |")
    lines+=["","¹ Xác định trước theo C16 chạy từng ảnh và quy tắc C22. Khi có ảnh cùng chuỗi, kết quả trên nhóm 20 ảnh có thể thay đổi do cả bước gộp chuỗi. "
            "Bootstrap ghép cặp 4.000 lần theo địa điểm.", "",
            "## Nghiệm thu theo epoch", "",
            "| Chế độ | Tập dùng để tính gap | Epoch đạt CE / acc / F1 | Đạt đồng thời cả ba | Năm epoch cuối |",
            "|---|---|---:|---:|---:|"]
    for mode,label in (("single","Từng ảnh"),("sequence","Có chuỗi")):
        for cohort,name in (("original","Train cũ"),("expanded","Train mở rộng")):
            s=statistics[mode][cohort]
            lines.append(f"| {label} | {name} | {' / '.join(map(str,s['per_metric']))} | {s['all_epochs']}/40 | {s['last_five']}/5 |")
    lines+=["","![Đường học C23](train_validation.png)","",
            "Mỗi ô hiển thị đủ 40 epoch, với trục Y tuyến tính bao quanh cả hai đường. Hai vạch chính liền nhau cách 0,02 đơn vị cross-entropy hoặc 0,5 điểm phần trăm. Mỗi ô có giới hạn riêng. Tại epoch 31, khi gộp chuỗi, khoảng cách train–validation là 0,0698 cho loss và 1,98 điểm phần trăm cho cả accuracy lẫn macro-F1.","",
            f"Bộ phân loại nhóm học 40 epoch từ đặc trưng ảnh DINOv2 và BioCLIP. Chọn epoch {epoch} theo CE ngoài fold, "
            "tính trung bình đều cho tám loài. Tất cả ảnh ở cùng địa điểm nằm trong cùng fold. Dùng cùng cách suy luận cho train và validation. "
            "Ảnh đứng riêng được xử lý bằng chính nó. Khi có chuỗi, 175/600 ảnh validation có thêm khung hình để tổng hợp. "
            "Giả thuyết mở rộng nhánh được đặt sau khi xem lỗi trên validation phát triển. Tập test vẫn đóng.", "",
            "[20 ảnh cần xem lại](anh_can_xem.png) · [Số liệu từng epoch](metrics.json) · [Đối chiếu C22](../C22/KET_QUA.md)"]
    chart(run["history"],epoch)
    remaining=error_gallery(metric,valid)
    nearby=neighboring_frames(meta,remaining)
    lines+=["","## Các khung hình có thể cung cấp thêm bằng chứng", "",
            "Khi xem các crop còn sai, có trường hợp ảnh hồng ngoại cháy sáng, ảnh tối và con vật chỉ lộ một phần thân. "
            "Đã lập danh sách khung SWG công khai ở cùng camera, cùng chuỗi và cách thời điểm ảnh gốc tối đa 10 giây, "
            "mỗi ảnh gốc chọn khung gần nhất ngoài toàn bộ danh sách ảnh đã chấm. Dùng cùng quy tắc cho toàn bộ train và validation, chỉ đọc thời gian và mã ảnh.", "",
            f"Trong train có {nearby['train']['eligible']}/{nearby['train']['total']} ảnh đủ điều kiện, "
            f"trong validation có {nearby['val']['eligible']}/{nearby['val']['total']}. Riêng nhóm 20 ảnh C22 bỏ qua, "
            f"C23 còn sai {len(remaining)} ảnh khi chấm từng ảnh; {nearby['remaining']['eligible']} ảnh trong đó có khung lân cận phù hợp. "
            "Đây là kiểm kê metadata. Điểm C23 ở trên chỉ dùng các ảnh đã có trong tập chấm. "
            "Khả năng nhìn thấy con vật trong các khung mới và tác động lên accuracy cần đo bằng suy luận thực tế."]
    deer.d.write_json(REPORT/"acceptance.json",statistics)
    (REPORT/"KET_QUA.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
