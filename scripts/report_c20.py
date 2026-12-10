"""Replay the C20 checkpoints and compare them with an equal-weight C16 seed ensemble."""
from collections import Counter
from contextlib import ExitStack

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
from threadpoolctl import threadpool_limits

from c20_visual_residual import FEATURES, KEYS, MODES, OUT, PACK, PARENT, REPORT, c16_train, d, distances, gap, passes, probe
from report_c15 import paired, vn


def ensemble(features, heads):
    return np.mean([c16_train.predict(features, head) for head in heads], axis=0)


def replay_ensemble(meta, train_metric, val_metric):
    splits = ("train", "extra", "val")
    manifest = d.read_json(PACK / "pack.json")
    with ExitStack() as stack:
        heads, members, bound = [], [], []
        for seed in (43, 44, 45):
            folder = PARENT.parent / f"C16_{seed}"
            fit = d.read_json(folder / "fit.json")
            if fit["binding"]["pack"] != manifest["parent_pack"] or any(
                d.sha(folder / k) != v for k, v in fit["files"].items()
            ):
                raise ValueError("C16 parent checkpoint mismatch")
            heads.append(stack.enter_context(np.load(folder / "head.npz")))
            with np.load(folder / "validation.npz") as original:
                np.testing.assert_array_equal(original["image_ids"], val_metric.ids)
                members.append(original["crop_scores"])
            bound.append(dict(seed=seed, head_sha256=fit["files"]["head.npz"], weight=1/3))
        predicted = {s:ensemble(c16_train.load_split(PACK, FEATURES, meta[s], s), heads) for s in splits}
    np.testing.assert_allclose(predicted["val"], np.mean(members, axis=0), atol=1e-10, rtol=0)
    train = train_metric.get(np.vstack([predicted["train"], predicted["extra"]]))[0]
    val, labels = val_metric.get(predicted["val"])
    result = dict(train=train, val=val, gaps=distances(train, val), members=bound)
    probe.atomic_npz(OUT / "ensemble_validation.npz", crop_scores=predicted["val"], labels=val_metric.truth,
                     image_ids=val_metric.ids, predicted=labels)
    return result, predicted["val"], members[0]


def plot(history, epoch):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    fig.suptitle("C20 trên từng ảnh · 90% C16 và 10% SigLIP", weight="bold")
    percentages = [100*r[s][k] for r in history for s in ("train", "val") for k in KEYS[1:]]
    for i, (axis, key, name) in enumerate(zip(axes, KEYS, ("Cross-entropy", "Accuracy (%)", "Macro-F1 (%)"))):
        for split, label, color in (("train", "Train", "#175878"), ("val", "Validation", "#bb492c")):
            values = [r[split][key] * (100 if i else 1) for r in history]
            axis.plot([r["epoch"] for r in history], values, color=color, label=label, lw=2.2)
            axis.scatter(epoch, values[epoch - 1], s=32, color=color, zorder=4)
        axis.set_title(name)
        axis.set_xlabel("Epoch của nhánh SigLIP")
        axis.set_xticks([1, 10, 20, 30, 40])
        if i:
            axis.set_ylim(min(percentages) - .15, max(percentages) + .15)
        axis.yaxis.set_major_locator(MultipleLocator(.5 if i else .025))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _, digits=1 if i else 3:vn(value, digits)))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    axes[0].legend(frameon=False)
    fig.savefig(REPORT / "train_validation.png", dpi=145)
    plt.close(fig)


def report():
    r = d.read_json(REPORT / "result.json")
    if any(d.sha(OUT / name) != digest for name, digest in r["sha256"].items()):
        raise ValueError("C20 checkpoint or evaluation file changed")
    meta = d.read_json(PACK / "rows.json")
    train_metric = gap.ParentMetrics(meta["train"] + meta["extra"])
    val_metric = gap.ParentMetrics(meta["val"])
    point, probs, ref = replay_ensemble(meta, train_metric, val_metric)
    sites = len({row["location"] for row in meta["val"]})
    draws = np.random.default_rng(43).multinomial(sites, np.full(sites, 1 / sites), size=4000)
    comparisons = {"ensemble": paired(probs, meta["val"], ref, draws)}
    epoch = r["epoch"]
    methods = {"C16 seed 43": r["baseline"], "C16 trung bình ba seed":point}
    for mode, name in zip(MODES, ("C20 từng ảnh", "C20 có chuỗi")):
        current = r["curves"][mode][epoch - 1]
        with np.load(OUT / (mode + "_validation.npz")) as ck:
            metrics, labels = val_metric.get(ck["crop_scores"])
            np.testing.assert_array_equal(labels, ck["predicted"])
            for key in KEYS:
                np.testing.assert_allclose(metrics[key], current["val"][key], atol=1e-10, rtol=0)
            comparisons[mode] = paired(ck["crop_scores"], meta["val"], ref, draws)
        for row in r["curves"][mode]:
            np.testing.assert_allclose(distances(row["train"], row["val"]), row["gaps"])
            if passes(row["gaps"]) != row["within_010"]:
                raise ValueError("Threshold evaluation mismatch")
        methods[name] = current
    d.write_json(REPORT / "ensemble.json", dict(point=point, comparisons=comparisons, pack_sha256=d.sha(PACK / "pack.json"),
                 predicted_sha256=d.sha(OUT / "ensemble_validation.npz")))
    plot(r["curves"]["single"], epoch)
    text = ["# C16 và nhánh bổ sung từ ảnh", "",
            "Đánh giá trên 4.402 ảnh train và 600 ảnh validation tại 102 địa điểm validation. "
            "Cả hai tập dùng cùng cách tính điểm. Accuracy và macro-F1 tính theo ảnh. Cross-entropy (CE) "
            "tính theo crop rồi lấy trung bình với trọng số đều cho từng ảnh.", "",
            "| Cấu hình | Đúng / 600 | CE val | Accuracy val | Macro-F1 val | Chênh CE | Chênh acc (điểm %) | Chênh F1 (điểm %) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, record in methods.items():
        v = record["val"]
        ce, acc, f1 = record["gaps"]
        text.append(f"| {name} | {v['correct']} | {vn(v[KEYS[0]],4)} | {vn(100*v['accuracy'])}% | "
                    f"{vn(100*v['macro_f1'])}% | {vn(ce,4)} | {vn(acc)} | {vn(f1)} |")
    text += ["", "## Ba cách kết hợp", "",
             f"- C16 seed 43 có hệ số {vn(100*r['parent_weights']['text'])}% cho nhánh BioCLIP so khớp ảnh với tên loài. "
             "Đây là một hệ số nội bộ của phép kết hợp. C19 từng thử trộn thêm 90% điểm ảnh–tên loài bên ngoài C16 và chỉ đúng 422/600 ảnh. [Bảng C19](../C19/DANH_DOI.md)",
             "- C16 ba seed lấy trung bình điểm từng crop từ ba checkpoint có sẵn (43, 44, 45), mỗi checkpoint góp 1/3. Đây là một lần suy luận tổ hợp.",
             "- C20 giữ nguyên 90% điểm C16 seed 43. Trên ảnh đơn, 10% còn lại do bộ phân loại học từ đặc trưng hình ảnh SigLIP cung cấp. "
             f"Khi có chuỗi, biến thể thứ hai chia đều 10% cho SigLIP và điểm C16 trung bình của các ảnh khác cùng chuỗi, cùng camera. "
             f"{r['validation_images_with_context']}/600 ảnh validation có ngữ cảnh này.", "",
             f"Nhánh SigLIP gồm năm bộ phân loại tuyến tính huấn luyện 40 epoch, mỗi bộ giữ riêng một fold địa điểm trong train. Chọn epoch {epoch} "
             "bằng CE nhỏ nhất của các dự đoán SigLIP ngoài fold. Khi chấm train và validation, dùng cùng năm bộ phân loại. "
             "Trong các vòng trước, nhóm đã sử dụng validation để chọn checkpoint C16. Các kết quả ở đây là điểm validation phát triển. Tập test vẫn khóa.", "",
             "## Thay đổi trên từng ảnh", "",
             "| So với C16 seed 43 | Sửa đúng | Sai thêm | Khoảng 95% cho thay đổi accuracy (điểm %) |",
             "|---|---:|---:|---:|"]
    for mode, name in (("ensemble", "C16 ba seed"), ("single","C20 từng ảnh"), ("sequence","C20 có chuỗi")):
        c = comparisons[mode]
        lo, hi = np.asarray(c["paired_site_interval"])[:, 0] * 100
        text.append(f"| {name} | {c['fixed']} | {c['regressed']} | [{vn(lo)}, {vn(hi)}] |")
    _, ref_labels = val_metric.get(ref)
    truth = val_metric.truth
    wrong = truth != ref_labels
    labels = d.read_json(PACK / "pack.json")["class_map"]
    locations = {r["image_id"]: r["location"] for r in meta["val"]}
    group = np.asarray([locations[image] for image in val_metric.ids])
    frequent = Counter(zip(truth[wrong].tolist(), ref_labels[wrong].tolist())).most_common(2)
    baseline = r["baseline"]
    required = int(np.ceil((baseline["train"]["accuracy"] - .01) * len(truth) - 1e-12))
    text += ["", "Khoảng 95% tính bằng bootstrap ghép cặp 4.000 lần theo địa điểm.", "",
             "## Ảnh còn nhầm của C16 seed 43", "",
             "| Loài thật | Nhận nhầm thành | Ảnh | Địa điểm |", "|---|---|---:|---:|"]
    for (actual, predicted), count in frequent:
        mask = (truth == actual) & (ref_labels == predicted)
        text.append(f"| {labels[str(actual)]} | {labels[str(predicted)]} | {count} | {len(np.unique(group[mask]))} |")
    text += ["", f"Ở mức accuracy train {vn(100*baseline['train']['accuracy'])}%, cần ít nhất {required}/{len(truth)} "
             f"ảnh validation đúng để chênh lệch ≤ 1 điểm phần trăm, tức thêm ròng {required - baseline['val']['correct']} ảnh. "
             "Macro-F1 còn phụ thuộc vào loài nào được sửa đúng. Lượt thử kế tiếp nên rà crop và nhãn ở các cặp trên "
             "trong train, ưu tiên ảnh từ địa điểm train khác nhau và giữ nguyên các tập đã chia.", "",
             "## Khoảng cách train và validation", "",
             "Ngưỡng tuyệt đối cho CE là 0,10. Accuracy và macro-F1 có cùng ngưỡng 1 điểm phần trăm. "
             f"C20 từng ảnh đạt cả ba ngưỡng ở {sum(v['within_010'] for v in r['curves']['single'])}/40 epoch, "
             f"C20 có chuỗi đạt {sum(v['within_010'] for v in r['curves']['sequence'])}/40 epoch. "
             "C16 ba seed chỉ có một điểm đánh giá tại tổ hợp checkpoint.", "",
             "![Train và validation theo epoch của nhánh SigLIP; chấm tròn là checkpoint đã chọn](train_validation.png)", "",
             "[Số đo từng epoch](result.json) · [Số đo tổ hợp C16](ensemble.json)", "",
             "Chạy lại từ thư mục dự án bằng môi trường Python đã dùng cho C16, lần lượt chạy "
             "`python scripts/c20_visual_residual.py` và `python scripts/report_c20.py`."]
    (REPORT / "KET_QUA.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(methods["C16 trung bình ba seed"], comparisons["ensemble"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        report()
