"""Evaluate eight fixed taxonomic text prototypes with train-only fusion selection."""
import argparse
from pathlib import Path

import numpy as np
import open_clip
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from c14_bio_views import NAMES, SHA, load_model
from c18_camera import CE, c11, d, distances, gap, passes, probe, sequence_weights, temperature, unit
from c18_fusion import path_states

TAXA={
    "large_antlered_muntjac":("Muntiacus vuquangensis","Cervidae"),
    "annamite_striped_rabbit":("Nesolagus timminsi","Leporidae"),
    "sambar":("Rusa unicolor","Cervidae"),
    "chinese_serow":("Capricornis milneedwardsii","Bovidae"),
    "common_palm_civet":("Paradoxurus hermaphroditus","Viverridae"),
    "masked_palm_civet":("Paguma larvata","Viverridae"),
    "silver_pheasant":("Lophura nycthemera","Phasianidae"),
    "eurasian_wild_pig":("Sus scrofa","Suidae"),
}
SHARES=(.1,.25,.4,.55,.7)


@torch.inference_mode()
def prototypes(weights,cmap):
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=load_model(weights,device)
    tokenize=open_clip.get_tokenizer("ViT-L-14")
    vectors=[]
    prompts=[]
    for i in range(8):
        name=cmap[str(i)]
        sci,family=TAXA[name]
        phrases=[sci, f"a photo of {sci}", f"a camera trap photo of {sci}"]
        for common in NAMES[name]:
            phrases.extend([f"{sci}, {common}",f"{family} {sci}, {common}",f"a camera trap photo of a {common}"])
        enc=torch.nn.functional.normalize(model.encode_text(tokenize(phrases).to(device)).float(),dim=1)
        vectors.append(torch.nn.functional.normalize(enc.mean(0),dim=0).cpu().numpy())
        prompts.append(phrases)
    return np.stack(vectors),prompts


def sources(pack,name,text):
    with np.load(pack/(name+".npz")) as f:
        p=np.log(f["prior"].clip(1e-30))
        z=unit(f["visual"].astype(float))@text.T
    return np.stack((p,z),axis=1)


def blend(z,t,share):
    return (1-share)*z[:,0]/t[0]+share*z[:,1]/t[1]


def fit_t(z,y,w):
    return np.array([temperature(z[:,i],y,w) for i in range(2)])


def predict(visual,prior,ck):
    z=np.stack((np.log(prior.clip(1e-30)),unit(visual.astype(float))@ck["text"].T),axis=1)
    return softmax(float(ck["scale"])*blend(z,ck["temps"],float(ck["share"]))+ck["bias"],axis=1)


def run(args,seed,pack,meta,rows,text):
    train=np.concatenate([sources(pack,s,text) for s in ("train","extra")])
    y=np.array([r["class_id"] for r in rows])
    folds,_=c11.group_folds(rows,seed)
    observed={s:[] for s in SHARES}
    for k in range(5):
        inside=np.flatnonzero(folds!=k); outside=np.flatnonzero(folds==k)
        rtr=[rows[j] for j in inside]; rv=[rows[j] for j in outside]
        w=sequence_weights(rtr)
        temp=fit_t(train[inside],y[inside],w)
        tm,vm=gap.ParentMetrics(rtr),gap.ParentMetrics(rv)
        for share in SHARES:
            a,b=blend(train[inside],temp,share),blend(train[outside],temp,share)
            trace=[]
            for t,scale,bias in path_states(a,y[inside],w):
                tr=tm.get(softmax(scale*a+bias,axis=1))[0]
                dev=vm.get(softmax(scale*b+bias,axis=1))[0]
                delta=distances(tr,dev)
                trace.append([float(passes(delta)),dev[CE]+1-dev["macro_f1"]])
            observed[share].append(trace)
    curves={s:np.mean(v,axis=0) for s,v in observed.items()}
    summary={s:np.mean(v[1:],axis=0) for s,v in curves.items()}
    modes={"score":min(SHARES,key=lambda s:summary[s][1]),
           "gap":min(SHARES,key=lambda s:(-summary[s][0],summary[s][1]))}
    wt=sequence_weights(rows)
    temps=fit_t(train,y,wt)
    tm=gap.ParentMetrics(rows); vm=gap.ParentMetrics(meta["val"])
    for mode,share in modes.items():
        curve=curves[share]
        epoch=min(range(1,len(curve)),key=lambda t:(-curve[t,0] if mode=="gap" else 0.,curve[t,1]))
        out=args.out/mode/f"C19_{seed}"
        out.mkdir(parents=True,exist_ok=True)
        d.write_json(out/"selection.json",dict(share=share,epoch=epoch,seed=seed,mode=mode,curves={str(s):c.tolist() for s,c in curves.items()}))
        z=blend(train,temps,share)
        steps=list(path_states(z,y,wt))
        _,scale,bias=steps[epoch]
        probe.atomic_npz(out/"head.npz",text=text,temps=temps,share=share,scale=scale,bias=bias)
        zv=blend(sources(pack,"val",text),temps,share)
        h=[]
        for t,scale,bias in steps:
            a=tm.get(softmax(scale*z+bias,axis=1))[0]
            b=vm.get(softmax(scale*zv+bias,axis=1))[0]
            delta=distances(a,b)
            h.append(dict(epoch=t,train=a,val=b,gaps=delta,within_010=passes(delta)))
        with np.load(out/"head.npz") as ck:
            for split,sources_,metric in (("train",("train","extra"),tm),("val",("val",),vm)):
                predictions=[]
                for source in sources_:
                    with np.load(pack/(source+".npz")) as f: predictions.append(predict(f["visual"],f["prior"],ck))
                p=np.concatenate(predictions); measured,labels=metric.get(p)
                if any(abs(v-h[epoch][split][k])>1e-9 for k,v in measured.items()): raise ValueError("Checkpoint mismatch")
                if split=="val": probe.atomic_npz(out/"validation.npz",crop_scores=p,image_ids=metric.ids,labels=metric.truth,predicted=labels)
        d.write_json(out/"history.json",h)
        d.write_json(out/"fit.json",dict(epoch=epoch,seed=seed,share=share,pack=d.sha(pack/"pack.json"),weights=SHA,
            code=d.sha(__file__),files={k:d.sha(out/k) for k in ("head.npz","history.json","selection.json","validation.npz")}))
        print(mode,seed,share,epoch,h[epoch]["val"],h[epoch]["gaps"],sum(r["within_010"] for r in h[1:]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,default=Path("outputs/c16/expanded/pack"))
    p.add_argument("--weights",type=Path,default=Path("outputs/c14_20261122/bioclip2"))
    p.add_argument("--out",type=Path,default=Path("outputs/c19/taxonomy"))
    p.add_argument("--seeds",type=int,nargs="+",default=[43,44,45])
    args=p.parse_args(); torch.set_num_threads(2)
    contract=d.read_json(args.pack/"pack.json")
    if any(d.sha(args.pack/k)!=v for k,v in contract["files"].items()): raise ValueError("Pack mismatch")
    meta=d.read_json(args.pack/"rows.json"); rows=meta["train"]+meta["extra"]
    if any({r[k] for r in rows}&{r[k] for r in meta["val"]} for k in ("image_id","seq_id","location","crop_id")): raise ValueError("Split overlap")
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=4):
        text,prompts=prototypes(args.weights,contract["class_map"])
        d.write_json(args.out/"prompts.json",prompts)
        for seed in args.seeds: run(args,seed,args.pack,meta,rows,text)
