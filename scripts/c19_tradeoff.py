"""Measure the development-set frontier between C16 and the fixed BioCLIP text classifier."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c16_train
from c18_camera import KEYS, c11, d, distances, gap, load_split, passes, probe, sequence_weights, temperature
from c18_fusion import path_states
from report_c15 import vn

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"outputs/c16/expanded"
PARENT=ROOT/"outputs/c16/fit/C16_43"
DEST=ROOT/"outputs/c19/frontier"
REPORT=ROOT/"reports/colab/C19"
SHARES=tuple(sorted({i/10 for i in range(11)} | {.825,.85,.875,.925,.95,.975}))


def logits(parent,text,share,t):
    return np.log(((1-share)*parent+share*softmax(text/t,axis=1)).clip(1e-30))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    fit=d.read_json(PARENT/"fit.json")
    pack=d.read_json(DATA/"pack/pack.json")
    binding=d.read_json(DATA/"features/binding.json")
    if (binding["pack"]!=d.sha(DATA/"pack/pack.json") or pack["parent_pack"]!=fit["binding"]["pack"]
        or any(d.sha(DATA/"pack"/k)!=v for k,v in pack["files"].items()) or
        any(d.sha(PARENT/k)!=v for k,v in fit["files"].items())): raise ValueError("Source mismatch")
    meta=d.read_json(DATA/"pack/rows.json")
    rows=meta["train"]+meta["extra"]
    if any({r[k] for r in rows}&{r[k] for r in meta["val"]} for k in ("image_id","crop_id","seq_id","location")):
        raise ValueError("Split overlap")
    with np.load(PARENT/"head.npz") as head:
        sources={}
        for s in ("train","extra","val"):
            features=load_split(DATA/"pack",DATA/"features",meta[s],s)
            sources[s]=c16_train.predict(features,head),features["text"]
    with np.load(PARENT/"validation.npz") as saved:
        if not np.allclose(saved["crop_scores"],sources["val"][0],atol=1e-10,rtol=0): raise ValueError("Baseline predictions differ")
    tr,txt=(np.concatenate([sources["train"][i],sources["extra"][i]]) for i in (0,1))
    y=np.array([r["class_id"] for r in rows])
    w=sequence_weights(rows)
    folds,_=c11.group_folds(rows,43)
    curves={s:[] for s in SHARES}
    for k in range(5):
        i=np.flatnonzero(folds!=k); j=np.flatnonzero(folds==k)
        weights=sequence_weights([rows[n] for n in i])
        t=temperature(txt[i],y[i],weights)
        metric=gap.ParentMetrics([rows[n] for n in j])
        for share in SHARES:
            x=logits(tr[i],txt[i],share,t); dev=logits(tr[j],txt[j],share,t)
            curves[share].append([metric.get(softmax(scale*dev+bias,axis=1))[0][KEYS[0]]
                                  for _,scale,bias in path_states(x,y[i],weights)])
    epochs={s:1+int(np.argmin(np.mean(v,axis=0)[1:])) for s,v in curves.items()}
    d.write_json(DEST/"train_selection.json",dict(epochs=epochs,curves={s:np.mean(v,axis=0).tolist() for s,v in curves.items()}))
    t=temperature(txt,y,w)
    tm,vm=gap.ParentMetrics(rows),gap.ParentMetrics(meta["val"])
    val,vt=sources["val"]
    trajectories={}; summary=[]
    for share in SHARES:
        train_z=logits(tr,txt,share,t); val_z=logits(val,vt,share,t)
        dest=DEST/(f"text_{round(100*share):03d}" if (100*share).is_integer() else f"text_permille_{round(1000*share):03d}")
        dest.mkdir(exist_ok=True)
        h=[]
        for n,scale,bias in path_states(train_z,y,w):
            a=tm.get(softmax(scale*train_z+bias,axis=1))[0]
            vp=softmax(scale*val_z+bias,axis=1)
            b,pred=vm.get(vp); diff=distances(a,b)
            h.append(dict(epoch=n,train=a,val=b,gaps=diff,within_010=passes(diff)))
            if n==epochs[share]:
                probe.atomic_npz(dest/"head.npz",share=share,text_temp=t,scale=scale,bias=bias)
                probe.atomic_npz(dest/"validation.npz",crop_scores=vp,predicted=pred,labels=vm.truth,image_ids=vm.ids)
        with np.load(dest/"head.npz") as ck, np.load(dest/"validation.npz") as saved:
            for p0,raw,metric,split in ((tr,txt,tm,"train"),(val,vt,vm,"val")):
                p=softmax(float(ck["scale"])*logits(p0,raw,float(ck["share"]),float(ck["text_temp"]))+ck["bias"],axis=1)
                m,pred=metric.get(p)
                if any(abs(v-h[epochs[share]][split][k])>1e-9 for k,v in m.items()): raise ValueError("Replay mismatch")
                if split=="val" and not np.array_equal(pred,saved["predicted"]): raise ValueError("Prediction mismatch")
        trajectories[share]=h
        d.write_json(dest/"history.json",h)
        d.write_json(dest/"fit.json",dict(epoch=epochs[share],seed=43,files={k:d.sha(dest/k) for k in ("head.npz","history.json","validation.npz")},
                    c16_parent=d.sha(PARENT/"fit.json"),pack=binding["pack"],code=d.sha(__file__)))
        r=h[epochs[share]];tail=h[1:]
        summary.append(dict(share=share,epoch=epochs[share],point=r,initial=h[0]["gaps"],max_gaps=np.max([q["gaps"] for q in tail],0).tolist(),
                            passes=sum(q["within_010"] for q in tail),last_five=sum(q["within_010"] for q in tail[-5:])))
    eligible=[r for r in summary if r["passes"]==40]
    winner=max(eligible,key=lambda r:(r["point"]["val"]["macro_f1"],-r["point"]["val"][KEYS[0]])) if eligible else None
    d.write_json(REPORT/"frontier.json",dict(rows=summary,selected=winner,selection_set="development_validation"))
    with (REPORT/"frontier_epoch.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["text_share","epoch","train_ce","train_accuracy","train_macro_f1","val_ce","val_accuracy","val_macro_f1",
                         "gap_ce","gap_accuracy_pp","gap_macro_f1_pp","all_pass_ce010","checkpoint"])
        for share,h in trajectories.items():
            for r in h: writer.writerow([share,r["epoch"],*(r[s][k] for s in ("train","val") for k in KEYS),*r["gaps"],r["within_010"],r["epoch"]==epochs[share]])
    text=["# Đánh đổi giữa khoảng cách và chất lượng nhận dạng","",
          "Cùng 4.402 ảnh train và 600 ảnh validation. Mỗi tỷ trọng có checkpoint chọn bằng các fold train. Chỉ tiêu xét trên cả 40 lần cập nhật gồm chênh CE ≤ 0,10 và hai chênh lệch điểm phân loại ≤ 1 điểm phần trăm. Lưới ban đầu có 11 tỷ trọng. Sau khi 90% đạt 38/40 epoch, thử thêm sáu tỷ trọng lân cận. Tỷ trọng cuối được chọn trên validation phát triển.","",
          "| Tỷ trọng tên loài | Epoch | CE val | Accuracy val | Macro-F1 val | Chênh CE / acc / F1 tại checkpoint | Cả ba ngưỡng |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for rec in summary:
        p=rec["point"];v=p["val"];di=p["gaps"]
        text.append(f"| {vn(100*rec['share'],1)}% | {rec['epoch']} | {vn(v[KEYS[0]],4)} | {vn(v['accuracy']*100)}% | {vn(v['macro_f1']*100)}% | {vn(di[0],4)} / {vn(di[1])} / {vn(di[2])} | {rec['passes']}/40 |")
    if winner:
        if winner["point"]["val"]["macro_f1"]<.90058:
            text+=["","Phương án đạt đủ ngưỡng có macro-F1 validation thấp hơn C16 (90,06%)."]
        from report_c19 import plot
        plot({"image / 43":(trajectories[winner["share"]],winner["epoch"])},title=f"Tỷ trọng tên loài {vn(100*winner['share'],1)}% · Seed 43",filename="frontier_train_validation.png")
        worst=winner["max_gaps"]
        text+=["",f"Chênh lớn nhất trên cả 40 epoch lần lượt là {vn(worst[0],4)} CE, {vn(worst[1])} điểm accuracy và {vn(worst[2])} điểm macro-F1. Năm epoch cuối đạt {winner['last_five']}/5.","",
               "| Tập tại checkpoint | Ảnh đúng / tổng | CE | Accuracy | Macro-F1 |","|---|---:|---:|---:|---:|"]
        for key,name in (("train","Train"),("val","Validation")):
            m=winner["point"][key]
            text.append(f"| {name} | {m['correct']}/{m['images']} | {vn(m[KEYS[0]],4)} | {vn(100*m['accuracy'])}% | {vn(100*m['macro_f1'])}% |")
        text+=["","![Train, validation và ba ngưỡng](frontier_train_validation.png)"]
    else:
        near=max(summary,key=lambda r:(r["passes"],r["point"]["val"]["macro_f1"]))
        h=trajectories[near["share"]]
        miss=[str(row["epoch"]) for row in h[1:] if not row["within_010"]]
        from report_c19 import plot
        plot({"image / 43":(h,near["epoch"])},title=f"Tỷ trọng tên loài {vn(100*near['share'],1)}% · Seed 43",filename="frontier_train_validation.png")
        text+=["","Không có tỷ trọng nào đạt đồng thời ba ngưỡng tại cả 40 lần cập nhật.",
               "",f"Tỷ trọng có nhiều epoch đạt nhất là {vn(100*near['share'],1)}%, đạt {near['passes']}/40. Các epoch còn vượt ngưỡng là {', '.join(miss)}. Ở tỷ trọng này, chỉ số cao nhất của chênh CE / accuracy / macro-F1 lần lượt là {vn(near['max_gaps'][0],4)} / {vn(near['max_gaps'][1])} / {vn(near['max_gaps'][2])}. Tại checkpoint, mô hình đúng {near['point']['val']['correct']}/600 ảnh. C16 đúng 541/600. So sánh này dùng lại validation để tìm tỷ trọng.",
               "","![Cấu hình có nhiều epoch đạt nhất](frontier_train_validation.png)"]
    text+=["","[Số đo tại từng epoch](frontier_epoch.csv) · [Giao thức chọn](PROTOCOL.md)"]
    (REPORT/"DANH_DOI.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print([(r["share"],r["passes"],round(r["point"]["val"]["accuracy"],4)) for r in summary],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3): main()
