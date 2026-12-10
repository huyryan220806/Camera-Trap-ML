"""Audit validation stopping, restored metrics and the generalization gaps."""
import argparse
import json
from pathlib import Path

import numpy as np
from report_c14 import CE, KEYS, chart, gaps, read, vn
from report_c09 import parent_stats


def distances(r):
    return [abs(r["val"][CE]-r["train"][CE]), *gaps(r)]


def measure(folder):
    meta, h = read(folder/"fit.json"), read(folder/"history.json")
    if "selected_epoch" in meta:
        epoch, stop, key = meta["selected_epoch"], meta["stopped_epoch"], "epoch"
        p = next(r for r in h if r[key] == epoch)
    else:
        epoch, stop = meta["selected_step"], meta["stopped_step"]
        p = h[epoch-1]
    tail = [r for r in h if r.get("epoch",1) >= 1][-5:]
    v = p["val"]
    return dict(selected=epoch, stopped=stop, val=v, train=p["train"],
                gaps=distances(p), tail_max=np.max([distances(r) for r in tail],axis=0).tolist(),
                decline_from_peak_pp=[100*(max(r["val"][k] for r in h)-h[-1]["val"][k]) for k in KEYS],
                stop_metrics=h[-1]["val"], tail=[dict(epoch=r.get("epoch",r.get("step")),gaps=distances(r)) for r in tail],
                stop_reason=meta.get("stop_reason"), eligible=meta.get("eligible"))


def audit_run(folder, old, baseline):
    h = read(folder/"history.json")
    meta = read(folder/"fit.json")
    best_progress = float("inf")
    best_epoch = None
    peaks = [-float("inf")]*2
    streak = [0,0]
    for i,r in enumerate(h):
        epoch, val = r["epoch"],r["val"]
        if i and epoch!=h[i-1]["epoch"]+1:
            raise ValueError("Skipped training epoch")
        if val[CE] < best_progress-.0005:
            best_epoch,best_progress = epoch,val[CE]
        reason = None
        for j,k in enumerate(KEYS):
            peaks[j]=max(peaks[j],val[k])
            threshold = 1/val["images"] if j==0 else .001
            streak[j] = streak[j]+1 if peaks[j]-val[k]>=threshold-1e-12 else 0
        if epoch>=5:
            if epoch-best_epoch>=4:
                reason="validation_loss_patience"
            elif max(streak)>=2:
                reason="validation_score_decline"
        if (streak!=[r["accuracy_down"],r["f1_down"]] or r["loss_wait"]!=epoch-best_epoch
                or reason!=r["reason"] or (reason and i!=len(h)-1)):
            raise ValueError("Inconsistent stopping history")
    eligible = [r for r in h if all(r["val"][k]>=baseline["val"][k]-1e-12 for k in KEYS)]
    expected = min(eligible or h,key=lambda r:r["val"][CE])
    if expected["epoch"]!=meta["selected_epoch"] or meta["eligible"]!=bool(eligible):
        raise ValueError("Inconsistent restored epoch")
    result = measure(folder)
    metrics = read(folder/"validation.json")["metrics"]
    if any(abs(metrics[k]-expected["val"][k])>1e-7 for k in (*KEYS,CE)):
        raise ValueError("Saved predictions differ from selected epoch")
    if old:
        old_hist = {r["epoch"]:r for r in read(old/"history.json")}
        err = max(abs(r[s][k]-old_hist[r["epoch"]][s][k])
                  for r in h for s in ("train","val") for k in (*KEYS,CE))
        if err>1e-7:
            raise ValueError("Control changed the training trajectory")
        result["max_difference_from_original_trajectory"]=err
    if h[0]["epoch"]==0 and max(abs(h[0][s][k]-baseline[s][k])
                                for s in ("train","val") for k in (*KEYS,CE))>1e-7:
        raise ValueError("Initialization differs from C13")
    conditions = dict(lower_val_ce=result["val"][CE]<baseline["val"][CE]-1e-10,
                      lower_ce_gap=result["gaps"][0]<baseline["gaps"][0]-1e-10,
                      val_scores_preserved=bool(eligible),score_gaps_at_checkpoint=max(result["gaps"][1:])<=1,
                      score_gaps_in_final_five=max(result["tail_max"][1:])<=1 and len(result["tail"])==5)
    result.update(criteria=conditions,all_criteria=all(conditions.values()))
    return result


def table_line(name, m):
    v=m["val"]
    return (f"| {name} | {m['selected']} / {m['stopped']} | {vn(v[CE],4)} | {v['correct']}/600 | "
            f"{vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | {vn(m['gaps'][0],4)} | "
            f"{vn(m['gaps'][1])} / {vn(m['gaps'][2])} | {vn(m['tail_max'][1])} / {vn(m['tail_max'][2])} |")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("anchor","kit","fit","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--old",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    baseline=measure(args.anchor)
    rows=[json.loads(line) for line in (args.kit/"data/val.jsonl").read_bytes().splitlines()]
    _,was_correct,sites,_=parent_stats(read(args.anchor/"validation.json"),rows)
    results={}
    txt=["# C14 sau khi sửa early stopping","",
         "4.246 ảnh train và 600 ảnh validation. Accuracy và macro-F1 tính theo ảnh. Cross-entropy (CE) tính theo crop rồi lấy trung bình theo ảnh. Validation chính thức dùng để chọn checkpoint. Test vẫn khóa.","",
         "| Mô hình / seed | Chọn / dừng | CE val | Đúng | Acc val | Macro-F1 val | Chênh CE | Chênh acc / F1 tại checkpoint (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối (điểm %) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|",table_line("C13-ES / 43",baseline)]
    old43=args.old/"C14B_43" if args.old else None
    if old43 and old43.is_dir():
        txt.append(table_line("C14B cũ / 43",measure(old43)))
    details=[]
    for folder in sorted(args.fit.glob("C14*")):
        if not (folder/"fit.json").is_file():
            continue
        name,seed=folder.name.rsplit("_",1)
        old=args.old/f"C14B_{seed}" if name=="C14B_ValStop" and args.old else None
        m=audit_run(folder,old if old and old.is_dir() else None,baseline)
        results[folder.name]=m
        txt.append(table_line(f"{name} / {seed}",m))
        if seed!="43":
            continue
        losses,now,ordered,_=parent_stats(read(folder/"validation.json"),rows)
        if not np.array_equal(sites,ordered):
            raise ValueError("Images are not paired by site")
        m["fixed"]=int((~was_correct & now).sum())
        m["regressions"]=int((was_correct & ~now).sum())
        m["top60_share"]=float(np.sort(losses)[-60:].sum()/losses.sum())
        saved=read(folder/"validation.json")
        meta=read(folder/"fit.json")
        truth=np.array([p["true_class"] for p in saved["predictions"]])
        pred=np.array([p["predicted_class"] for p in saved["predictions"]])
        confusion=np.bincount(8*truth+pred,minlength=64).reshape(8,8)
        np.fill_diagonal(confusion,0)
        m["frequent_confusions"]=[]
        for j in np.argsort(-confusion.ravel(),kind="stable")[:3]:
            actual,guess=map(int,divmod(j,8))
            m["frequent_confusions"].append(dict(actual=meta["class_map"][str(actual)],
                                                  predicted=meta["class_map"][str(guess)],images=int(confusion[actual,guess])))
        chart(name,read(folder/"history.json"),m["selected"],args.out)
        stop=m["stop_metrics"]
        details += [f"### {name}","",
                    f"Khôi phục epoch {m['selected']}, dừng tại {m['stopped']}. Tại epoch dừng, validation có CE {vn(stop[CE],4)}, accuracy {vn(100*stop['accuracy'])}% và macro-F1 {vn(100*stop['macro_f1'])}%. So với đỉnh từng chỉ số đã quan sát, accuracy và macro-F1 ở epoch dừng thấp hơn {vn(m['decline_from_peak_pp'][0])} và {vn(m['decline_from_peak_pp'][1])} điểm phần trăm.",
                    "",f"So với C13, sửa đúng {m['fixed']} ảnh và sai thêm {m['regressions']} ảnh. 60 ảnh có CE cao nhất chiếm {vn(100*m['top60_share'],1)}% tổng loss validation. "
                    +("Checkpoint đạt toàn bộ tiêu chí đã đăng ký." if m["all_criteria"] else "Checkpoint chưa đạt toàn bộ tiêu chí đã đăng ký."),
                    "", "Các cặp loài nhầm nhiều nhất (loài thật → dự đoán): "
                    +", ".join(f"{pair['actual']} → {pair['predicted']} ({pair['images']} ảnh)" for pair in m["frequent_confusions"])+".",
                    "",f"![Loss, accuracy, macro-F1 và khoảng cách theo epoch]({name}.png)",""]
    if not results:
        raise ValueError("No completed runs")
    txt+=["","Các khoảng cách là trị tuyệt đối. Một ảnh validation tương ứng 0,167 điểm phần trăm accuracy. Hai cột cuối tách riêng checkpoint được khôi phục và toàn bộ năm epoch cuối thực sự đã chạy.",""]+details
    winners=[n for n,m in results.items() if n.endswith("_43") and m["all_criteria"]]
    txt+=["## Quyết định","",("Ứng viên vượt các ngưỡng trên validation phát triển: "+", ".join(winners)) if winners
          else "Giữ C13-ES làm mốc nhận dạng. Cả loss và hai điểm phân loại đều phải đạt tiêu chí thì mới thay mô hình.",
          "",f"Các seed dùng lại cùng 600 ảnh, thuộc {len(set(sites))} địa điểm. Kết quả phản ánh quá trình phát triển và chọn checkpoint trên validation. Khi khóa xong mô hình, tập test theo địa điểm mới cho phép đánh giá độc lập."]
    if (args.out/"gallery_train_screen.json").is_file():
        screen=read(args.out/"gallery_train_screen.json")
        prior,trial=screen["train_reference"],screen["train_held_site_gallery"]
        txt+=["","## Sàng lọc thêm trên các địa điểm train","",
              f"Thử dùng đặc trưng DINO 448 px để đối chiếu từng crop với nhiều camera khác có cùng loài. Khi giữ lại từng nhóm địa điểm trong train cho nhánh mới, C13 đúng {prior['correct']}/{prior['images']} ảnh, sau kết hợp đúng {trial['correct']}/{trial['images']}. Macro-F1 chuyển từ {vn(100*prior['macro_f1'])}% sang {vn(100*trial['macro_f1'])}%, CE từ {vn(prior[CE],4)} sang {vn(trial[CE],4)}. "
              +("Qua sàng lọc nội bộ." if screen["advance"] else "Dừng nhánh này theo quy tắc trước thử nghiệm, trước khi chấm validation chính thức."),
              "", "C13 đã từng học trên train. Phép sàng lọc chỉ cung cấp bằng chứng nội bộ về phần tín hiệu mà nhánh mới bổ sung."]
    (args.out/"KET_QUA.md").write_text("\n".join(txt)+"\n",encoding="utf8")
    (args.out/"audit.json").write_text(json.dumps(dict(baseline=baseline,runs=results,qualified_primary_runs=winners),
                                                 ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
