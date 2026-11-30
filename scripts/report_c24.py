"""Independently recompute C24 validation metrics from frozen heads and stored features."""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from predict_c24 import predict_features
from c24_fusion import add_peer
from c24_kernel import OUT, REPORT, deer, cohort, read_views
from c19_balanced import SequenceGroups
from report_c15 import paired, vn


def measures(rows, p):
    """Independent confusion matrix and equal-per-image crop CE."""
    ids, ix, n = np.unique([r["image_id"] for r in rows],return_inverse=True,return_counts=True)
    y=np.asarray([r["class_id"] for r in rows])
    labels=np.empty(len(ids),dtype=int)
    labels[ix]=y
    np.testing.assert_array_equal(labels[ix],y)
    if p.shape!=(len(rows),8) or not np.isfinite(p).all() or p.min()<0:
        raise ValueError("Invalid crop scores")
    np.testing.assert_allclose(p.sum(1),1,atol=1e-7)
    scores=np.zeros((len(ids),8))
    np.add.at(scores,ix,p/n[ix,None])
    pred=scores.argmax(1)
    confusion=np.zeros((8,8),dtype=int)
    np.add.at(confusion,(labels,pred),1)
    f=2*confusion.diagonal()/(confusion.sum(0)+confusion.sum(1))
    ce=-np.log(p[np.arange(len(y)),y].clip(1e-300))/n[ix]
    return dict(correct=int(np.sum(labels==pred)),accuracy=float(np.mean(labels==pred)),macro_f1=float(f.mean()),
                image_balanced_crop_ce=float(ce.sum()/len(ids)),correct_per_class=confusion.diagonal().tolist())


def check(row, ref):
    for k in ("correct","accuracy","macro_f1","image_balanced_crop_ce"):
        np.testing.assert_allclose(row[k],ref[k],rtol=0,atol=1e-9)


def run():
    meta,support,train,_=cohort()
    val=meta["val"]
    ids=[r["crop_id"] for r in val]
    ti=[r["crop_id"] for r in train]
    seq=SequenceGroups(val)
    full=deer.d.read_json(REPORT/"fusion_full.json")
    head=deer.d.read_json(OUT/"fusion_full/head.json")
    for rec in head["sources"].values():
        assert deer.d.sha(deer.ROOT/rec["path"])==rec["sha256"]
    assert not full["test_evaluated"]
    x=deer.c16_train.load_split(deer.PACK,deer.FEATURES,val,"val")
    views=read_views(meta,support,"val",True)
    with np.load(OUT/"dinov3/val.npz") as feat:
        np.testing.assert_array_equal(feat["ids"],ids)
        views["dino3"]=feat["features"]
    focus=predict_features(x,views,"full")
    pred_path=OUT/"fusion_full/validation.npz"
    assert deer.d.sha(pred_path)==full["predictions_sha"]
    with np.load(pred_path) as r:
        np.testing.assert_array_equal(r["ids"],ids)
        np.testing.assert_array_equal(r["train_ids"],ti)
        np.testing.assert_allclose(focus,r["focal"],atol=2e-7)
        focal_train=r["train_focal"]
    baseline=deer.d.read_json(deer.ROOT/"reports/colab/C23/benchmark_verified.json")
    focal={}
    with np.load(deer.ROOT/"outputs/c23/single_validation.npz") as a:
        focal["C23"]=a["crop_scores"]
    for i,name in enumerate(("DINOv2-L/14","BioCLIP 2","SigLIP 2 B/16","DINOv2 + BioCLIP 2")):
        with np.load(deer.ROOT/f"outputs/c23/benchmark/probe_{i}.npz") as a:
            focal[name]=a["single_crop_scores"]
    from safetensors import safe_open
    with safe_open(str(deer.ROOT/"outputs/c14_20261122/bioclip2/open_clip_model.safetensors"),framework="numpy") as a:
        scale=float(np.exp(a.get_tensor("logit_scale")))
    with np.load(deer.PACK/"text.npz") as txt:
        cosine=x["visual"] @ txt["text"].T
        np.testing.assert_allclose(cosine,x["text"],atol=1e-6,rtol=0)
        focal["BioCLIP 2 zero-shot"]=softmax(scale*cosine,axis=1)
    focal["C24"]=focus
    reports = {"C23":baseline["c23"], **baseline["models"], "BioCLIP 2 zero-shot":baseline["zero_shot"]}
    for name,directory,file,key,report in (("DINOv3-S/16","dinov3","scores.npz","val_scores","dinov3"),
                                      ("BioCLIP 2.5 Huge","bioclip25","probe.npz","single_crop_scores","bioclip25")):
        reports[name]=deer.d.read_json(REPORT/(report+".json"))
        with np.load(OUT/directory/file) as a:
            focal[name]=a[key]
    nsites=len(set(r["location"] for r in val))
    draws=np.random.default_rng(43).multinomial(nsites,np.full(nsites,1/nsites),size=4000)
    same_info={}
    for mode in ("single","sequence","neighbor_sequence"):
        def transform(p):
            if mode=="neighbor_sequence":
                p=add_peer(p,ids,"val")
            return seq.pool(p) if mode!="single" else p
        proposed=transform(focus)
        candidates={k:transform(p) for k,p in focal.items()}
        if mode=="neighbor_sequence":
            for name,path in (("DINOv3-S/16 (tự đọc ảnh bên cạnh)",OUT/"dinov3/context_scores.npz"),
                              ("BioCLIP 2.5 Huge (tự đọc ảnh bên cạnh)",OUT/"bioclip25/temporal_probe.npz")):
                with np.load(path) as a:
                    np.testing.assert_array_equal(a["ids"],ids)
                    candidates[name]=a["sequence_crop_scores"]
        table={}
        for name,p in candidates.items():
            m=measures(val,p)
            if name=="C24":
                check(m,full["modes"][mode]["candidate"])
            else:
                m["paired_c24_minus_model"]=paired(proposed,val,p,draws)
                if mode in ("single","sequence"):
                    check(m,reports[name][mode])
            table[name]=m
        same_info[mode]=table
    train_group=SequenceGroups(train)
    gap={}
    for mode,train_p in (("single",focal_train),("sequence",train_group.pool(focal_train)),
                     ("neighbor_sequence",train_group.pool(add_peer(focal_train,ti,"train")))):
        tr=measures(train,train_p)
        va=same_info[mode]["C24"]
        gap[mode]=dict(train=tr, gap_pp_accuracy=100*abs(tr["accuracy"]-va["accuracy"]),
                       gap_pp_f1=100*abs(tr["macro_f1"]-va["macro_f1"]),
                       gap_ce=abs(tr["image_balanced_crop_ce"]-va["image_balanced_crop_ce"]))
    audit=deer.d.read_json(REPORT/"context_audit.json")
    if any(audit["cross_split_exact"].values()):
        raise ValueError("Check exact duplicate frames before publishing results")
    chosen=deer.d.read_json(OUT/"kernel_2026/selection.json")["chosen"]
    result=dict(benchmarks=same_info,gaps=gap,train_images=full["train_images"],val_images=full["val_images"],
                locations=nsites,classes=deer.d.read_json(deer.PACK/"pack.json")["class_map"],
                confirmed_files={p.name:deer.d.sha(p) for p in (OUT/"fusion_full/head.json",pred_path,
                REPORT/"context_audit.json",REPORT/"GIAO_THUC.md")},test_evaluated=False)
    deer.d.write_json(REPORT/"verified.json",result)
    def value(m):
        return f"{m['correct']} | {vn(100*m['accuracy'])} | {vn(100*m['macro_f1'])} | {vn(m['image_balanced_crop_ce'],4)}"
    lines=["# C24 · Nhận dạng tám loài trong ảnh bẫy camera Trường Sơn","",
           "600 ảnh validation, 680 vùng động vật và 102 địa điểm. Mỗi loài có 75 ảnh. Tất cả cấu hình có giám sát dùng cùng 4.721 ảnh train và năm nhóm camera. Các điểm đo khả năng phân loại khi biết vùng con vật. Nhóm đã dùng validation qua nhiều vòng phát triển. Tập test C24 vẫn đóng.","",
           "## Đối chứng khi gộp các ảnh cùng chuỗi","",
           "| Mô hình | Đúng / 600 | Accuracy (%) | Macro-F1 (%) | CE |","|---|---:|---:|---:|---:|"]
    for name,r in sorted(same_info["sequence"].items(),key=lambda it:-it[1]["macro_f1"]):
        lines.append(f"| {name} | {value(r)} |")
    lines+=["","## Hiệu ứng của khung hình lân cận","",
            "C24 dùng 75% điểm của crop gốc và 25% điểm DINOv2 từ crop chiếu sang khung cùng camera, cùng chuỗi, cách tối đa 10 giây. Có khung bổ sung cho 520/600 ảnh. 80 ảnh còn lại dùng điểm gốc, sau đó tất cả dùng cùng quy tắc gộp ảnh trong chuỗi. Hai dòng ghi “tự đọc ảnh bên cạnh” dùng bộ mã hóa riêng để chấm chính crop lân cận đó. Đối chứng zero-shot chỉ áp dụng cho điểm của crop gốc, kênh điểm lân cận DINOv2 đã học có giám sát.","",
            "| Mô hình | Đúng / 600 | Accuracy (%) | Macro-F1 (%) | CE |","|---|---:|---:|---:|---:|"]
    for name,r in sorted(same_info["neighbor_sequence"].items(),key=lambda it:-it[1]["macro_f1"]):
        lines.append(f"| {name} | {value(r)} |")
    lines+=["","## Tập train và phân tích sai số","",
            "| C24 | Đúng train | Đúng val | Chênh accuracy (điểm %) | Chênh macro-F1 (điểm %) | Chênh CE |",
            "|---|---:|---:|---:|---:|---:|"]
    for mode,label in (("single","Từng ảnh"),("sequence","Gộp chuỗi"),("neighbor_sequence","Gộp chuỗi và thêm ảnh lân cận")):
        r=gap[mode]
        lines.append(f"| {label} | {r['train']['correct']}/4721 | {same_info[mode]['C24']['correct']}/600 | "
                     f"{vn(r['gap_pp_accuracy'])} | {vn(r['gap_pp_f1'])} | {vn(r['gap_ce'],4)} |")
    lines+=["","Validation độc lập với train theo camera và chuỗi. Khoảng 95% dùng 4.000 mẫu bootstrap ghép cặp theo địa điểm, chưa hiệu chỉnh cho nhiều đối chứng. Hai phép so sánh với đối chứng có macro-F1 cao nhất trong mỗi chế độ cho kết quả sau.",""]
    for mode in ("sequence","neighbor_sequence"):
        others={k:v for k,v in same_info[mode].items() if k!="C24"}
        best=max(others,key=lambda k:others[k]["macro_f1"])
        v=others[best]
        delta=100*(same_info[mode]["C24"]["macro_f1"]-v["macro_f1"])
        pairs=v["paired_c24_minus_model"]
        low,high=pairs["paired_site_interval"]
        label="Gộp chuỗi" if mode=="sequence" else "Thêm khung lân cận"
        lines.append(f"- {label}. So với {best}, C24 sửa đúng {pairs['fixed']} ảnh và sai thêm {pairs['regressed']} ảnh. Macro-F1 tăng {vn(delta)} điểm phần trăm, khoảng 95% từ {vn(100*low[1])} đến {vn(100*high[1])}.")
    lines+=["","| Loài | C23 gộp chuỗi | C24 gộp chuỗi | C24 thêm khung lân cận |","|---|---:|---:|---:|"]
    for idx,label in result["classes"].items():
        i=int(idx)
        counts=[same_info[m][n]["correct_per_class"][i] for m,n in (("sequence","C23"),("sequence","C24"),("neighbor_sequence","C24"))]
        lines.append(f"| {label} | {counts[0]}/75 | {counts[1]}/75 | {counts[2]}/75 |")
    bags=deer.d.read_json(REPORT/"camera_bags.json")["modes"]["sequence"]["val"]
    core=full["modes"]["sequence"]["core"]
    proportions=", ".join(vn(v*100,1)+"%" for v in head["coefficients"])
    lines+=["","## Mô hình và cách chạy","",
           f"Nhánh kernel kết hợp hai độ tương đồng, tính từ đặc trưng DINOv2 và BioCLIP 2.5 Huge, với trọng số bằng nhau. Dự đoán ngoài fold trên train chọn hệ số chính quy {vn(chosen['penalty'])}. Phép gộp logarit các điểm của nhánh kernel, DINOv2 tuyến tính, DINOv3-S tuyến tính và BioCLIP 2.5 Huge tuyến tính học được các trọng số lần lượt là {proportions}. C24 dùng 75% điểm của tổ hợp đó và 25% điểm C23. Trong chế độ gộp chuỗi, bỏ nhánh C23 cho kết quả {core['correct']}/600, macro-F1 {vn(100*core['macro_f1'])}%. Bản thử chia nhỏ camera để hạn chế ghi nhớ đạt {bags['correct']}/600, macro-F1 {vn(100*bags['macro_f1'])}%. [Kết quả chia nhỏ theo camera](camera_bags.json) · [Đối chiếu các thành phần C24](fusion_full.json).","",
           "C24 là một tổ hợp cần nhiều bộ mã hóa. Kết quả chỉ xếp hạng các cấu hình đã chạy, trên tám loài và với vùng động vật đã biết. Điểm train được tính bằng đúng quy tắc dự đoán dùng cho validation, trên các ảnh từng dùng để học. Khoảng cách train–validation vẫn vượt mục tiêu 1 điểm phần trăm và 0,10 CE. Việc bổ sung khung lân cận tăng accuracy và macro-F1 nhưng cũng làm CE validation tăng so với chỉ gộp chuỗi.","",
           "Từ thư mục gốc dự án, thử một ảnh và box theo pixel. Kết quả là top 3 của từng box và điểm trung bình cho ảnh. Để dùng thêm khung sát thời điểm chụp, truyền đường dẫn bằng tùy chọn `--peer`. Lệnh từng ảnh dưới đây dùng các checkpoint trong workspace và GPU CUDA.","",
           "```powershell",r".\outputs\c14_20261122\env\Scripts\python.exe scripts/predict_c24.py --image data/images/swg_pilot_v2/public/lao/loc_0016/2017/10/image_01427.jpg --box 1939 1466 2488 1902","```","",
           "[Số liệu đầy đủ và khoảng theo địa điểm](verified.json) · [Giao thức](GIAO_THUC.md) · [Đối chứng BioCLIP 2.5 Huge](bioclip25.json) · [Đối chứng DINOv3-S](dinov3.json) · [Kiểm tra nguồn ảnh](context_audit.json)"]
    (REPORT/"KET_QUA.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Verified C24 focal outputs for every validation crop and recomputed all 3 evaluation modes",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        run()
