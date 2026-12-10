"""Verify matched validation predictions and publish the C23 backbone comparison."""
from safetensors import safe_open
import numpy as np
from scipy.special import softmax

from benchmark_c23_backbones import OUT, MODELS, REPORT, C23, deer, SequenceGroups, paired
from report_c15 import vn


def main():
    bench = deer.d.read_json(REPORT/"benchmark.json")
    meta = deer.d.read_json(deer.PACK/"rows.json")["val"]
    vm = deer.gap.ParentMetrics(meta)
    pack = deer.d.read_json(deer.PACK/"pack.json")
    weights = deer.ROOT/"outputs/c14_20261122/bioclip2/open_clip_model.safetensors"
    if deer.d.sha(weights) != pack["bio"]:
        raise ValueError("Wrong BioCLIP 2 checkpoint")
    with safe_open(str(weights),framework="numpy") as f:
        scale = float(np.exp(f.get_tensor("logit_scale")))
    with np.load(deer.PACK/"val.npz") as a, np.load(deer.PACK/"text.npz") as b:
        cosine = deer.c16_train.unit(a["visual"].astype(float)) @ b["text"].T
        np.testing.assert_allclose(cosine,a["text"],atol=1e-6,rtol=0)
        zero = softmax(scale*cosine,axis=1)
    ref = {}
    species_correct = {}
    for mode in ("single","sequence"):
        with np.load(C23/(mode+"_validation.npz")) as a:
            np.testing.assert_array_equal(a["image_ids"],vm.ids)
            ref[mode] = a["crop_scores"]
            if mode=="sequence":
                species_correct["C23"]=np.bincount(vm.truth[vm.truth==a["predicted"]],minlength=8).tolist()
    nsites = len({r["location"] for r in meta})
    draws = np.random.default_rng(43).multinomial(nsites,np.full(nsites,1/nsites),size=4000)
    zs = {}
    for mode,probs in (("single",zero),("sequence",SequenceGroups(meta).pool(zero))):
        scores,pred = vm.get(probs)
        if mode=="sequence":
            species_correct["BioCLIP 2 zero-shot"]=np.bincount(vm.truth[vm.truth==pred],minlength=8).tolist()
        zs[mode] = dict(**scores,c23_minus_model=paired(ref[mode],meta,probs,draws))
    bench["zero_shot"] = zs
    for idx,name in enumerate(MODELS):
        with np.load(OUT/f"probe_{idx}.npz") as a:
            np.testing.assert_array_equal(a["image_ids"],vm.ids)
            np.testing.assert_array_equal(a["labels"],vm.truth)
            for mode in ref:
                p=a[mode+"_crop_scores"]
                np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
                scores,pred=vm.get(p)
                np.testing.assert_array_equal(pred,a[mode+"_predicted"])
                if mode=="sequence":
                    species_correct[name]=np.bincount(vm.truth[vm.truth==pred],minlength=8).tolist()
                for key in scores:
                    np.testing.assert_allclose(scores[key],bench["models"][name][mode][key],atol=1e-10)
    bench["correct_by_class_sequence"]=species_correct
    bench["class_map"]=pack["class_map"]
    deer.d.write_json(REPORT/"benchmark_verified.json",bench)
    lines=["# Đối chứng các mô hình nền tảng trên tám loài SWG","",
           "Mỗi hàng dùng cùng 600 ảnh validation, 680 vùng đánh dấu và 102 địa điểm. "
           "Cả hai chế độ chấm mỗi ảnh một lần. 175 ảnh có ít nhất một ảnh khác cùng chuỗi để gộp. "
           "Cột CI biểu thị khoảng bootstrap 95% cho chênh lệch macro-F1 của C23 trừ đối chứng trong chế độ chuỗi, tính bằng điểm phần trăm.",
           "", "| Mô hình | Đúng từng ảnh | Acc % | F1 % | Đúng có chuỗi | Acc % | F1 % | CE có chuỗi | CI chênh F1 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entry in [("BioCLIP 2 zero-shot",zs),*bench["models"].items(),("C23",bench["c23"])]:
        a,b=entry["single"],entry["sequence"]
        ci=b.get("c23_minus_model",{}).get("paired_site_interval")
        interval=f"{vn(ci[0][1]*100)} đến {vn(ci[1][1]*100)}" if ci else "—"
        lines.append(f"| {name} | {a['correct']} | {vn(100*a['accuracy'])} | {vn(100*a['macro_f1'])} | {b['correct']} | "
                     f"{vn(100*b['accuracy'])} | {vn(100*b['macro_f1'])} | {vn(b['image_balanced_crop_ce'],4)} | {interval} |")
    lines+=["","## Kết quả ở hai loài trọng tâm của nhánh C23","",
            "| Mô hình có chuỗi | Mang lớn đúng / 75 | Nai đúng / 75 | Sáu loài khác đúng / 450 |",
            "|---|---:|---:|---:|"]
    for name,counts in species_correct.items():
        lines.append(f"| {name} | {counts[0]} | {counts[2]} | {sum(counts)-counts[0]-counts[2]} |")
    lines+=["","## Cách thực hiện","",
          "Ba bộ mã hóa DINOv2-L/14, BioCLIP 2 và SigLIP 2 B/16 đều đóng băng trọng số. "
          "Mỗi bộ dùng một đầu hồi quy logistic tám lớp học trên cùng 4.721 ảnh train. Đối chứng thứ tư nối đặc trưng đã chuẩn hóa của DINOv2 và BioCLIP 2 rồi học cùng loại đầu phân loại. "
          "Chọn hệ số C trong {1, 10, 100} theo macro-F1 từng ảnh trên dự đoán ngoài fold của năm nhóm camera train. Khi hòa, chọn C nhỏ hơn. Sau đó học lại trên toàn bộ train. Mỗi ảnh có tổng trọng số huấn luyện bằng một.",
          "", "BioCLIP 2 zero-shot dùng tên và từ đồng nghĩa của tám loài trong hai mẫu câu tiếng Anh đã lưu, cùng hệ số logit của checkpoint. Cấu hình này dùng 0 nhãn ảnh SWG để học đầu phân loại. "
          "Các bộ mã hóa dùng tiền xử lý theo cấu hình đã lưu. BioCLIP 2 có thêm vùng ngữ cảnh quanh box, DINOv2 kết hợp CLS và đặc trưng patch, SigLIP 2 lấy trung bình đặc trưng crop và bản lật ngang. "
          "Cùng cách tính điểm theo ảnh và quy tắc gộp chuỗi áp dụng cho mọi hàng. Kết quả phản ánh cấu hình cụ thể và tập validation đã dùng nhiều vòng phát triển.",
          "", "Khoảng 95% lấy từ 4.000 lần lấy mẫu lại 102 địa điểm, giữ cặp dự đoán trên từng ảnh. Các khoảng theo từng cặp chưa hiệu chỉnh cho nhiều phép so sánh. "
          "Điểm số thuộc bài toán phân loại khi đã có vùng chuẩn. Tập test của C23 vẫn đóng.",
          "", "## Đóng góp của nhóm","",
          "Khi chấm từng ảnh, C16 nhận sai 34 ảnh mang lớn hoặc nai. Trong 20 ảnh, mọi vùng cắt đều xếp loài khác đứng đầu, khiến C22 bỏ qua cả ảnh. "
          "Nhóm bổ sung bộ ước lượng tổng điểm của nhóm mang lớn–nai trước khi chia điểm giữa hai loài. "
          "Trên cùng 4.721 ảnh train và cùng cách gộp chuỗi, C23 sửa đúng ba ảnh thuộc cặp loài, làm sai thêm một ảnh thuộc loài khác so với C22. "
          "Mức tăng ròng hai ảnh có khoảng bootstrap 95% cho chênh accuracy từ −0,37 đến +1,23 điểm phần trăm. Đây là bằng chứng phát triển trên SWG.",
          "", "Mao và cộng sự dùng chính SWG để nghiên cứu phát hiện động vật. Số đo cho nhiệm vụ tìm và nhận diện đối tượng trong toàn ảnh có giao thức khác với phân loại trên vùng chuẩn của nhóm. [Mao và cộng sự, 2024](https://doi.org/10.3390/ani14081152)",
          "", "Việc đánh giá chuyển địa điểm và tận dụng ảnh trong một chuỗi đã có tiền lệ. Đóng góp ở đây là thiết kế nhánh sửa lỗi cho cặp loài cụ thể và định lượng cả lợi ích lẫn lỗi phát sinh ở nhóm loài khác. "
          "[Beery và cộng sự](https://arxiv.org/abs/1807.04975) · [Dussert và cộng sự](https://doi.org/10.1111/2041-210X.70260)",
          "", "Các mô hình tham chiếu và dữ liệu thực nghiệm. [DINOv2](https://arxiv.org/abs/2304.07193) · [BioCLIP 2](https://arxiv.org/abs/2505.23883) · "
          "[SigLIP 2](https://arxiv.org/abs/2502.14786) · [Số liệu và khoảng bootstrap](benchmark_verified.json) · [Kết quả các mốc C16–C23](KET_QUA.md)"]
    (REPORT/"BENCHMARK.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
