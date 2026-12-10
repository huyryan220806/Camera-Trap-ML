"""Compare C16+ on both the augmented train set and the unchanged C15 train cohort."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from c16_train import CE,FLOOR,StopOnValidation,d,gap,load_split,predict
from report_c15 import paired,vn,gaps
from report_c16 import breakdown,plot


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","features","fit","parent-fit","parent-report","supplement","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    parent=d.read_json(a.parent_report/"audit.json")
    previous=parent["runs"]["C16_43"]
    c15=parent["reference"]["C15_43"]["point"]
    info=d.read_json(a.supplement)
    rows=d.read_json(a.pack/"rows.json")
    val=rows["val"]
    train=rows["train"]+rows["extra"]
    reftrain=train[:-info["added"]]
    assert len({r["image_id"] for r in reftrain})==4322
    tr,extra=[load_split(a.pack,a.features,rows[s],s) for s in ("train","extra")]
    fixed={k:np.concatenate((tr[k],extra[k]))[:len(reftrain)] for k in tr}
    with np.load(a.parent_fit/"C16_43/validation.npz") as f: ref=f["crop_scores"]
    nsite=len({r["location"] for r in val})
    draws=np.random.default_rng(43).multinomial(nsite,np.full(nsite,1/nsite),size=4000)
    results={}
    text=["# C16+ · Bổ sung chuỗi train",
          "",f"Từ {info['selected_sources']} chuỗi SWG chỉ thuộc camera train, giữ {info['added']} ảnh từ {info['sites']} địa điểm. Nhãn loài lấy từ SWG ở cấp chuỗi. Mỗi ảnh có một box động vật do MegaDetector đề xuất và qua duyệt hình. Các loài được giữ gồm "
          +", ".join(f"{sp} ({n})" for sp,n in info["by_species"].items())+".",
          "", "![Train và validation từ log C16+](duong_hoc_C16plus.png)","",
          "| Lượt chạy | Chọn / dừng | CE val | Acc val | F1 val | Đúng | Chênh CE | Chênh acc / F1 | Chênh acc / F1 lớn nhất 5 epoch cuối |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def row(label,ep,p,tail):
        v=p["val"]
        g=gaps(p)
        return f"| {label} | {ep} | {vn(v[CE],4)} | {vn(100*v['accuracy'])}% | {vn(100*v['macro_f1'])}% | {v['correct']}/600 | {vn(g[0],4)} | {vn(g[1])} / {vn(g[2])} | {tail} |"
    text+=[row("C15 / 43","16 / 18",c15,"3,96 / 4,06"),
           row("C16 / 43",f"{previous['selected']} / {previous['stop']}",previous["point"]," / ".join(vn(v) for v in previous["worst"][1:]))]
    for seed in (43,44,45):
        root=a.fit/f"C16plus_{seed}"
        meta=d.read_json(root/"fit.json")
        if any(d.sha(root/k)!=v for k,v in meta["files"].items()): raise ValueError("Changed checkpoint")
        h=d.read_json(root/"history.json")
        mon=StopOnValidation(FLOOR)
        for i,r in enumerate(h):
            obs=mon.observe(i,r["val"])
            if r["epoch"]!=i or any(r[k]!=v for k,v in obs.items()) or (obs["reason"] and i!=len(h)-1): raise ValueError("Stopping trace mismatch")
        chosen=mon.selected()
        if chosen!=meta["selected_epoch"] or h[-1]["epoch"]!=meta["stopped_epoch"]: raise ValueError("Wrong checkpoint")
        p=h[chosen]; v=p["val"]
        with np.load(root/"head.npz") as ck:
            m=gap.ParentMetrics(reftrain).get(predict(fixed,ck))[0]
        with np.load(root/"validation.npz") as f:
            scores=f["crop_scores"]
            metric=gap.ParentMetrics(val)
            measures,labels=metric.get(scores)
            if (not np.array_equal(f["image_ids"],metric.ids) or not np.array_equal(labels,f["predicted"]) or
                    any(abs(measures[k]-v[k])>1e-8 for k in measures)): raise ValueError("Different validation predictions")
        tail=np.max([gaps(r) for r in h[-5:]],0)
        original_tail=np.max([gaps(r,"train_original") for r in h[-5:]],0)
        stable=len(h)>=6 and max(*tail[1:],*original_tail[1:])<=1
        full=gaps(p)
        gates=dict(ce=v[CE]<parent["reference"]["C15R_43"]["point"]["val"][CE],ce_gap=full[0]<.0905,
                   floor=all(v[k]>=FLOOR[k]-1e-12 for k in FLOOR),stable_scores=bool(stable),
                   scores=max(*full[1:],*gaps(p,"train_original")[1:])<=1)
        results[str(seed)]=dict(point=p,fixed_4322=m,fixed_gaps=gaps(dict(train=m,val=v)),gaps=full,tail=tail.tolist(),
                                selected=chosen,stop=meta["stopped_epoch"],passed=bool(all(gates.values())),gates=gates,
                                validation=breakdown(scores,val),**paired(scores,val,ref,draws))
        if seed==43:
            missed=labels!=metric.truth
            image_ce=np.bincount(metric.idx,weights=-np.log(scores[np.arange(len(val)),metric.crop_y].clip(1e-300)))/metric.n
            pair=Counter((int(a),int(b)) for a,b in zip(metric.truth[missed],labels[missed],strict=True))
            results[str(seed)]["error_analysis"]=dict(
                ce_share_wrong=float(image_ce[missed].sum()/image_ce.sum()),
                top_confusions=[dict(actual=i,predicted=j,count=n) for (i,j),n in pair.most_common(3)])
        text.append(row(f"C16+ / {seed}",f"{chosen} / {meta['stopped_epoch']}",p," / ".join(vn(v) for v in tail[1:])))
        if seed==43: plot(h,chosen,meta["stopped_epoch"],a.out/"duong_hoc_C16plus.png","C16+")
    r=results["43"]
    ci=np.asarray(r["paired_site_interval"])*[100,100,1]
    text+=["","## Train và validation tại checkpoint C16+ đã chọn","","| Tập | Ảnh | Cross-entropy | Accuracy | Macro-F1 |","|---|---:|---:|---:|---:|"]
    for label,metrics in (("Train mở rộng",r["point"]["train"]),("Train cố định của C15",r["fixed_4322"]),("Validation",r["point"]["val"])):
        text.append(f"| {label} | {metrics['images']} | {vn(metrics[CE],4)} | {vn(100*metrics['accuracy'])}% | {vn(100*metrics['macro_f1'])}% |")
    text+=["",f"Ở seed 43, C16+ sửa đúng {r['fixed']} ảnh và sai thêm {r['regressed']} ảnh so với C16. Chênh accuracy có khoảng bootstrap 95% theo địa điểm từ {vn(ci[0,0])} đến {vn(ci[1,0])} điểm %. Giữ cố định 4.322 ảnh train của C15, các khoảng cách CE, accuracy và macro-F1 của C16+ lần lượt là {vn(r['fixed_gaps'][0],4)}, {vn(r['fixed_gaps'][1])} và {vn(r['fixed_gaps'][2])} điểm % (hai chỉ số sau).",
           "", "## Ảnh sai theo loài ở seed 43","", "| Loài | C15 | C16 | C16+ |", "|---|---:|---:|---:|"]
    classes=d.read_json(a.pack/"pack.json")["class_map"]
    for i,name in classes.items():
        text.append(f"| {name} | {parent['reference']['C15_43']['val']['by_class'][i]['errors']} | {previous['validation']['by_class'][i]['errors']} | {r['validation']['by_class'][i]['errors']} |")
    err=r["error_analysis"]
    text+=["",f"Các ảnh phân loại sai đóng góp {vn(100*err['ce_share_wrong'],1)}% tổng validation loss. Ba nhầm lẫn thường gặp nhất (loài thật → loài dự đoán) là "+
           ", ".join(f"{classes[str(z['actual'])]} → {classes[str(z['predicted'])]} ({z['count']} ảnh)" for z in err["top_confusions"])+"."]
    text+=["","Đạt toàn bộ tiêu chí trên validation phát triển." if r["passed"] else "Chưa đạt toàn bộ tiêu chí để thay C13-ES trong demo.",
           "", "Cấu hình head giữ nguyên. Khi thêm ảnh, cách phân các địa điểm train vào fold có thể thay đổi. Hai thử nghiệm chấm cùng 600 ảnh validation trên box SWG đã khóa. Nhãn nguồn ở cấp chuỗi và bước duyệt box có thể còn sai. Không mở tập test."]
    (a.out/"C16_PLUS.md").write_text("\n".join(text)+"\n",encoding="utf8")
    d.write_json(a.out/"plus_audit.json",dict(runs=results,supplement=info,test_evaluated=False))


if __name__=="__main__":
    with threadpool_limits(limits=4): main()
