"""Check the three absolute gap limits on every update and plot the measured learning curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from c21_context_gap import DEST, EPOCHS, KEYS, LIMITS, PACK, REPORT, d, distances, gap, passes
from report_c15 import vn


def plot(history, epoch):
    epochs = np.arange(1,EPOCHS+1)
    fig, axes = plt.subplots(1,3,figsize=(12.5,4))
    fig.subplots_adjust(left=.06,right=.986,top=.75,bottom=.23,wspace=.23)
    fig.text(.06,.91,"C21 · Nhận dạng với ảnh cùng chuỗi khi có",fontsize=16,weight="bold")
    fig.text(.06,.81,"Vùng xanh là khoảng cho phép quanh train. Chấm tròn đánh dấu checkpoint chọn trên train.",fontsize=10)
    for i,(axis,key,label) in enumerate(zip(axes,KEYS,("Cross-entropy","Accuracy (%)","Macro-F1 (%)"))):
        factor = 100 if i else 1
        train = np.asarray([r["train"][key]*factor for r in history[1:]])
        val = np.asarray([r["val"][key]*factor for r in history[1:]])
        axis.fill_between(epochs,train-LIMITS[i],train+LIMITS[i],color="#227e63",alpha=.13)
        for y,name,color in ((train,"Train","#15577a"),(val,"Validation","#b84926")):
            axis.plot(epochs,y,color=color,lw=2,label=name)
            axis.scatter(epoch,y[epoch-1],s=27,color=color,zorder=3)
        axis.set_title(label,loc="left",weight="bold")
        axis.set_xticks([1,10,20,30,40])
        axis.set_xlabel("Epoch")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x,_,digits=1 if i else 2:vn(x,digits)))
        axis.grid(axis="y",alpha=.2)
        axis.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=2)
    fig.savefig(REPORT/"train_validation.png",dpi=145)
    plt.close(fig)


def main():
    ctx = d.read_json(REPORT/"result.json")
    burst = d.read_json(REPORT/"burst.json")
    if ctx["pack"]!=burst["pack"] or d.sha(PACK/"pack.json")!=ctx["pack"]:
        raise ValueError("Mismatched cohorts")
    metric = gap.ParentMetrics(d.read_json(PACK/"rows.json")["val"])
    records = {**ctx["runs"],**{"burst_"+k:v for k,v in burst["runs"].items()}}
    labels = {"C13_image":"C13 + giờ và box","C13_sequence":"C13 + giờ, box và chuỗi",
              "C16_image":"C16 + giờ và box","C16_sequence":"C16 + giờ, box và chuỗi",
              "burst_single":"C13/C16 theo độ tin cậy, từng ảnh","burst_sequence":"C13/C16 theo độ tin cậy, có chuỗi"}
    base = records["C16_image"]["history"][0]
    lines = ["# Kiểm tra khoảng cách train và validation của C21", "",
             "Cùng 4.402 ảnh train và 600 ảnh validation tại 102 địa điểm validation. Tính accuracy và macro-F1 trên ảnh. "
             "Tính CE theo crop với trọng số bằng nhau cho từng ảnh. Điều kiện tại một epoch là |accuracy train − val| ≤ 1 điểm phần trăm, "
             "|macro-F1 train − val| ≤ 1 điểm phần trăm và |CE train − val| ≤ 0,10. Kiểm tra toàn bộ 40 lần cập nhật và checkpoint được chọn. "
             "Epoch 0 là khởi tạo, được ghi riêng. Mốc chất lượng tham khảo là C16 seed 43 với 541/600 ảnh đúng và macro-F1 90,06%.", "",
             "| Cấu hình | Epoch chọn | Đúng / 600 | CE val | Acc val | F1 val | Chênh CE | Chênh acc (điểm %) | Chênh F1 (điểm %) | Đạt cả ba / 40 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def table(name,epoch,point,n):
        v = point["val"]
        g = point["gaps"]
        return (f"| {name} | {epoch} | {v['correct']} | {vn(v[KEYS[0]],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | "
                f"{vn(g[0],4)} | {vn(g[1])} | {vn(g[2])} | {n} |")
    lines.append(table("C16 gốc · từng ảnh","gốc",base,"—"))
    for source in ("C13","C16"):
        lines.append(table(source+" gốc · thêm ảnh cùng chuỗi","gốc",records[source+"_sequence"]["history"][0],"—"))
    summary = {}
    for key, r in records.items():
        history,ep = r["history"],r["epoch"]
        if len(history)!=EPOCHS+1:
            raise ValueError("Missing epoch")
        for point in history:
            delta = distances(point["train"],point["val"])
            np.testing.assert_allclose(delta,point["gaps"],atol=1e-12,rtol=0)
            assert passes(delta)==point["passes"]
        anchor,mode = key.split("_",1)
        file = DEST/anchor/(mode+"_validation.npz")
        if d.sha(file)!=r["validation"]:
            raise ValueError("Prediction digest mismatch")
        with np.load(file) as ck:
            v,pred = metric.get(ck["crop_scores"])
            np.testing.assert_array_equal(ck["image_ids"],metric.ids)
            np.testing.assert_array_equal(ck["labels"],metric.truth)
            np.testing.assert_array_equal(ck["predicted"],pred)
            for k in KEYS:
                np.testing.assert_allclose(v[k],history[ep]["val"][k],atol=1e-9,rtol=0)
        values = np.asarray([p["gaps"] for p in history[1:]])
        ok = values<=LIMITS+1e-12
        which = (np.flatnonzero(ok.all(1))+1).tolist()
        summary[key] = dict(epoch=ep, eligible_epochs=which, all_epochs=len(which)==EPOCHS,
                            within_each=ok.sum(0).tolist(), tail5=int(ok[-5:].all(1).sum()),
                            worst_gaps=values.max(0).tolist(), meets_at_checkpoint=bool(ok[ep-1].all()))
        lines.append(table(labels[key],ep,history[ep],f"{len(which)}/{EPOCHS}"))
    if not any(s["all_epochs"] for s in summary.values()):
        lines += ["", "**Chưa có cấu hình C21 đạt cả ba ngưỡng trong toàn bộ 40 epoch.**"]
    lines += ["", "| Cấu hình | Epoch đạt CE | Epoch đạt acc | Epoch đạt F1 | Đạt cả ba trong 5 epoch cuối |",
              "|---|---:|---:|---:|---:|"]
    for key,row in summary.items():
        ce,acc,f1 = row["within_each"]
        lines.append(f"| {labels[key]} | {ce}/40 | {acc}/40 | {f1}/40 | {row['tail5']}/5 |")
    sens = records["burst_sequence"]
    plot(sens["history"],sens["epoch"])
    lines += ["","![Đường học thực đo và khoảng chênh cho phép](train_validation.png)","",
              "## Cách đo và phạm vi áp dụng","",
              "- Thử nghiệm giờ và box dùng giờ chụp theo đồng hồ lưu trong SWG, tỉ lệ khung bao và diện tích tương đối. "
              "Từng biến thể dùng năm fold theo địa điểm trong train để chọn hệ số phạt và checkpoint. Các phép đo dùng box sẵn trong dữ liệu; "
              "độ chính xác toàn luồng với detector trên ảnh mới cần được đánh giá riêng.",
              f"- Có {ctx['context_images'][0]}/4.402 ảnh train và {ctx['context_images'][1]}/600 ảnh validation có ảnh khác cùng chuỗi trong tập đang chấm. "
              "Ở đối chứng, ảnh hiện tại góp một nửa và các ảnh còn lại góp một nửa. Ảnh đứng riêng dùng dự đoán của chính nó.",
              "- Sau khi quan sát đối chứng, thử học cách kết hợp C13/C16 theo chênh lệch giữa hai điểm loài cao nhất và bằng chứng từ các ảnh khác cùng chuỗi. "
              "Các crop của ảnh hiện tại đều được loại khỏi phần bằng chứng của ảnh khác. Dùng dự đoán C16 từ các chuyên gia giữ riêng địa điểm đó để huấn luyện hệ số. "
              "C13 là checkpoint kế thừa. Khi đo train và validation, cả hai tập dùng cùng toàn bộ chuyên gia.",
              "- Huấn luyện 40 lần cập nhật thực. Các nhánh C21 chọn checkpoint bên trong train. Validation đã được dùng để phát triển các đời mô hình trước và gợi ý thử nghiệm chuỗi. "
              "Tập test giữ khóa. Kết quả các cấu hình này chỉ mô tả validation phát triển.", "",
              "[Đo theo epoch của nhánh giờ và box](result.json) · [Đo theo epoch của nhánh ảnh cùng chuỗi](burst.json) · [Kiểm tra từng ngưỡng](kiem_tra.json)"]
    d.write_json(REPORT/"kiem_tra.json",summary)
    (REPORT/"KET_QUA.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
