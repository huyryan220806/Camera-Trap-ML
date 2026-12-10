"""Restore the earliest C12B state within one location-cluster SE of the train OOF minimum."""
import argparse
import numpy as np
import torch
from pathlib import Path
from threadpoolctl import threadpool_limits
from c12_species import c11, d, gap, prepare, probe


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for f in ("kit","original","padded","extra","baseline","out"):
        ap.add_argument("--"+f,type=Path,required=True)
    a=ap.parse_args()
    rows,cmap,_=d.load_data(a.kit)
    paths=(a.original,a.padded,a.extra)
    contract=d.read_json(a.out/"binding.json")
    if [d.read_json(p/"binding.json") for p in paths]!=contract["features"] or d.sha(a.baseline/"head.npz")!=c11.BASE:
        raise ValueError("Inputs differ from the C12 run")
    with np.load(a.baseline/"head.npz") as base:
        head={k:base[k] for k in base.files}
    data={s:prepare(*(gap.load_cache(p,s,r) for p in paths),head) for s,r in rows.items()}
    rs=rows["train"]
    _,site=np.unique([r["location"] for r in rs],return_inverse=True)
    weights=np.array([r["sample_weight"] for r in rs])
    weights/=weights.sum()
    groups=site.max()+1
    methods=d.read_json(a.out/"comparison.json")
    for seed in c11.SEEDS:
        reference=a.out/f"C12B_{seed}"
        ref=d.read_json(reference/"history.json")
        trace=[]
        def observe(step,matrix,temp,loss):
            avg=weights@loss
            influence=np.bincount(site,weights=weights*(loss-avg))
            se=float(np.sqrt(groups/(groups-1)*(influence@influence)))
            trace.append((float(avg),se,matrix.copy(),float(temp)))
        _,history,stop=c11.fit_heads(data,rows,seed,observe)
        if (len(ref)!=len(history) or any(abs(x["head_oof_ensemble_ce"]-y["head_oof_ensemble_ce"])>1e-9
                for x,y in zip(ref,history,strict=True))):
            raise ValueError("Replayed OOF trajectory changed")
        original=stop["selected_step"]
        with np.load(reference/"head.npz") as saved:
            if not np.allclose(saved["linear"],trace[original-1][2],atol=1e-10,rtol=1e-10):
                raise ValueError("Replayed official head changed")
        best=min(range(len(trace)),key=lambda j:trace[j][0])
        cutoff=trace[best][0]+trace[best][1]
        chosen=next(i for i,t in enumerate(trace) if t[0]<=cutoff)
        loss,se,matrix,temp=trace[chosen]
        name=f"C12B_1SE_{seed}"
        folder=a.out/name
        folder.mkdir(parents=True,exist_ok=True)
        probe.atomic_npz(folder/"head.npz",**head,linear=matrix,linear_temperature=np.array(temp))
        measured={}
        with np.load(folder/"head.npz") as saved:
            for s,(x,prior,_) in data.items():
                p=c11.probabilities(x,prior,saved)
                audit=d.metrics_from_logits(torch.from_numpy(np.log(p)),rows[s],cmap)
                measured[s]=gap.ParentMetrics(rows[s]).get(p)[0]
                if any(abs(history[chosen][s][k]-v)>1e-7 for k,v in audit["metrics"].items()):
                    raise ValueError("Selected update differs from replay")
                if s=="val":
                    d.write_json(folder/"validation.json",audit)
        result=dict(metrics=measured,selected_step=chosen+1,stopped_step=len(history),original_step=original,
                    stop_reason=stop["stop_reason"],tail=c11.tail_range(history),at_selection=c11.tail_range(history[:chosen+1]),
                    min_train_oof_ce=trace[best][0],cluster_se_at_min=trace[best][1],threshold=cutoff,chosen_train_oof_ce=loss)
        d.write_json(folder/"history.json",history)
        d.write_json(folder/"fit.json",dict(method=name,seed=seed,class_map=cmap,dataset=contract["dataset"],
            files={k:d.sha(folder/k) for k in ("head.npz","history.json","validation.json")},result=result,
            original_fit=d.sha(reference/"fit.json"),selection="earliest within one location-cluster SE of minimum train OOF CE",
            source=d.sha(__file__),test_evaluated=False))
        methods[name]=result
        d.write_json(a.out/"comparison.json",methods)
        print(name,result,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        main()
