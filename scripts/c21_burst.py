"""Fit confidence-weighted C13/C16 fusion using other available frames of the same burst."""
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from c21_context_gap import DEST, EPOCHS, FEATURES, KEYS, PACK, PARENT, REPORT, ROOT
from c21_context_gap import c11, c16_train, d, gap, measurement, probe, sequence_weights
from c19_balanced import SequenceGroups


def margin(p):
    top = np.sort(p, axis=-1)
    return top[..., -1] - top[..., -2]


def channels(rows, own):
    """Leave the entire focal image out of the secondary evidence, including its other crops."""
    g = SequenceGroups(rows)
    peers = []
    for scores in own:
        images = np.zeros((len(g.counts),8))
        np.add.at(images,g.idx,scores/g.counts[g.idx,None])
        reliability = .25 + margin(images)
        weighted = images*reliability[:,None]
        totals = np.zeros((len(g.n),8))
        np.add.at(totals,g.seq,weighted)
        weights = np.bincount(g.seq,weights=reliability)
        others = (totals[g.seq]-weighted)/np.maximum(weights[g.seq]-reliability,1e-12)[:,None]
        p = np.where((g.n[g.seq[g.idx]]>1)[:,None],others[g.idx],scores)
        peers.append(p)
    return np.stack([*own,*peers],axis=1)


def design(z):
    m = margin(z)
    return np.stack([np.broadcast_to([0,1,0,1],m.shape), np.broadcast_to([0,0,1,1],m.shape), m],axis=2)


def scores(z, coeff):
    weights = softmax(design(z)@coeff,axis=1)
    return np.einsum("nb,nbc->nc",weights,z)


def learn(z, rows):
    y = np.asarray([r["class_id"] for r in rows])
    truth_p = torch.from_numpy(z[np.arange(len(rows)),:,y].clip(1e-30))
    x = torch.from_numpy(design(z))
    weights = torch.from_numpy(sequence_weights(rows))
    init = torch.tensor([0.,0.,1.5],dtype=torch.float64)
    coeff = init.clone().requires_grad_()
    opt = torch.optim.Adam([coeff],lr=.045)
    for _ in range(EPOCHS):
        mix = (x@coeff).softmax(dim=1)
        loss = -(weights @ (mix*truth_p).sum(1).log())+.018*(coeff-init).square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        yield coeff.detach().numpy().copy()


def run():
    contract = d.read_json(REPORT/"result.json")
    parent_fit = d.read_json(PARENT/"fit.json")
    pack = d.read_json(PACK/"pack.json")
    if (d.sha(PACK/"pack.json")!=contract["pack"] or pack["parent_pack"]!=parent_fit["binding"]["pack"]
        or any(d.sha(PACK/k)!=v for k,v in pack["files"].items())
        or any(d.sha(PARENT/k)!=v for k,v in parent_fit["files"].items())):
        raise ValueError("C21 pack or C16 checkpoint mismatch")
    meta = d.read_json(PACK/"rows.json")
    rows, valid = meta["train"]+meta["extra"], meta["val"]
    old = ROOT/"outputs/c15/pack"
    if d.sha(old/"pack.json")!=pack["parent_pack"] or d.sha(old/"rows.json")!=d.read_json(old/"pack.json")["files"]["rows.json"]:
        raise ValueError("C16 training cohort changed")
    original = d.read_json(old/"rows.json")
    original_rows = original["train"]+original["extra"]
    if rows[:len(original_rows)] != original_rows:
        raise ValueError("Cannot reconstruct original C16 site folds")
    for k in ("location","seq_id","image_id","crop_id"):
        if {r[k] for r in rows} & {r[k] for r in valid}:
            raise ValueError("Overlapping train and validation")
    assigned,_ = c11.group_folds(original_rows,43)
    lookup = {r["location"]:int(f) for f,r in zip(assigned,original_rows)}
    site_fold = np.asarray([lookup.get(r["location"],-1) for r in rows])
    mask = np.stack([(site_fold<0) | ((site_fold-i)%5>=parent_fit["width"]) for i in range(5)])
    def branches(split, ck):
        feat = c16_train.load_split(PACK,FEATURES,meta[split],split)
        raw = c16_train.raw_scores(ck,feat,ck["names"].tolist())
        return feat["prior"],raw
    def mix(raw,ck,mask=None):
        p = c16_train.mean_branches(raw,ck["temps"],mask)
        return c16_train.mix(p,ck["weights"],ck["inv_temp"],ck["geometric"])
    with np.load(PARENT/"head.npz") as ck:
        first,second = [branches(s,ck) for s in ("train","extra")]
        prior = np.vstack((first[0],second[0]))
        raw = np.concatenate((first[1],second[1]),axis=1)
        train_z = channels(rows,(prior,mix(raw,ck)))
        held_z = channels(rows,(prior,mix(raw,ck,mask)))
    metric, val_metric = gap.ParentMetrics(rows),gap.ParentMetrics(valid)
    folds,_ = c11.group_folds(rows,43)
    oof = np.zeros((EPOCHS,len(rows),8))
    for f in np.unique(folds):
        use,held = folds!=f,folds==f
        for i,coef in enumerate(learn(held_z[use], [row for j,row in enumerate(rows) if use[j]])):
            oof[i,held] = scores(held_z[held],coef)
    path = list(learn(held_z,rows))
    audit = [measurement(metric,metric,scores(train_z,c),p) for c,p in zip(path,oof,strict=True)]
    priority = lambda i:(audit[i]["passes"], audit[i]["val"]["macro_f1"], -audit[i]["val"][KEYS[0]])
    step = max(range(EPOCHS),key=priority)
    out = DEST/"burst"
    out.mkdir(exist_ok=True)
    probe.atomic_npz(out/"head.npz",coeff=path[step],epoch=step+1)
    d.write_json(out/"train_selection.json",dict(epoch=step+1,train_fold_metrics=audit))
    with np.load(PARENT/"head.npz") as ck, np.load(PARENT/"validation.npz") as ref:
        prior,raw = branches("val",ck)
        base = mix(raw,ck)
        np.testing.assert_allclose(base,ref["crop_scores"],rtol=0,atol=1e-10)
        val_z = channels(valid,(prior,base))
    records = {}
    for name,columns in (("single",[0,1]),("sequence",[0,1,2,3])):
        # For single frames duplicate only the own expert scores to preserve the same gate definition.
        cols = columns if len(columns)==4 else columns*2
        z,v = train_z[:,cols],val_z[:,cols]
        history = [measurement(metric,val_metric,scores(z,c),scores(v,c)) for c in [np.array([0.,0.,1.5]),*path]]
        with np.load(out/"head.npz") as ck:
            pp = scores(v,ck["coeff"])
            valm,pred = val_metric.get(pp)
            record = history[step+1]
            for k in KEYS:
                np.testing.assert_allclose(valm[k],record["val"][k],rtol=0,atol=1e-12)
                np.testing.assert_allclose(metric.get(scores(z,ck["coeff"]))[0][k],record["train"][k],rtol=0,atol=1e-12)
        base_pred = val_metric.get(base)[1]
        file = out/(name+"_validation.npz")
        probe.atomic_npz(file,image_ids=val_metric.ids,labels=val_metric.truth,predicted=pred,crop_scores=pp)
        records[name] = dict(epoch=step+1, history=history, validation=d.sha(file),
            fixed=int(np.sum((pred==val_metric.truth)&(base_pred!=val_metric.truth))),
            regressed=int(np.sum((pred!=val_metric.truth)&(base_pred==val_metric.truth))))
        print(name,step+1,record,sum(r["passes"] for r in history[1:]),flush=True)
    d.write_json(REPORT/"burst.json",dict(runs=records,code=d.sha(__file__),head=d.sha(out/"head.npz"),
                 selection=d.sha(out/"train_selection.json"),pack=contract["pack"]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        run()
