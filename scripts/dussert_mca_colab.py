"""SWG adaptation of Dussert et al. (2026), doi:10.1111/2041-210X.70260.

SpeciesNet embeddings → one position-free, pre-norm Transformer block → fixed
SpeciesNet species logits for every real crop. No labels enter the forward pass.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import speciesnet_swg_colab as swg


@torch.inference_mode()
def memory_bank(net, head, indices, kit, folder, rows, batch, device, workers=2, shard_size=128):
    """Only mark complete shards as available. Verify all loaded crop IDs and embeddings."""
    folder.mkdir(parents=True, exist_ok=True)
    chunks = []
    dense = net.get_submodule("SpeciesNet/dense/MatMul")
    captured = []
    handle = dense.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    try:
        for start in range(0, len(rows), shard_size):
            subset = rows[start:start + shard_size]
            ids = np.array([r["crop_id"] for r in subset])
            path = folder / f"{start:05}.npz"
            if not path.is_file():
                features = []
                for images, _, _ in swg.loader(kit, subset, batch, workers):
                    captured.clear()
                    logits = net(images.to(device))[:, indices]
                    if len(captured) != 1:
                        raise RuntimeError("Expected one pre-classifier embedding per crop")
                    feature = captured.pop().reshape(len(images), -1)
                    torch.testing.assert_close(head(feature), logits, atol=1e-4, rtol=1e-4)
                    features.append(feature.cpu().numpy())
                tmp = path.with_suffix(".writing.npz")
                np.savez(tmp, crop_ids=ids, features=np.concatenate(features))
                os.replace(tmp, path)
                print(f"Embeddings {folder.name}: {start+len(subset)}/{len(rows)}", flush=True)
            with np.load(path, allow_pickle=False) as state:
                np.testing.assert_array_equal(state["crop_ids"], ids)
                values = state["features"]
                if values.shape != (len(ids), head.in_features) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid feature shard: {path}")
                chunks.append(values)
    finally:
        handle.remove()
    return torch.from_numpy(np.concatenate(chunks))


def fixed_head(net, indices):
    last = net.initializers
    w = last.onnx_initializer_135.detach()[:, indices].T.contiguous()
    b = last.onnx_initializer_136.detach()[indices]
    head = nn.Linear(w.shape[1], len(indices), device=w.device)
    with torch.no_grad():
        head.weight.copy_(w)
        head.bias.copy_(b)
    return head.requires_grad_(False).eval()


class MultiCropAttention(nn.Module):
    def __init__(self, head):
        super().__init__()
        # Pre-LN MHSA + residual, pre-LN 4x GELU MLP + residual, no position tokens.
        self.head = head
        self.block = nn.TransformerEncoderLayer(
            head.in_features, nhead=8, dim_feedforward=4*head.in_features,
            dropout=0., activation="gelu", batch_first=True, norm_first=True, layer_norm_eps=1e-6)
        # Start exactly at the independent classifier, while keeping both residuals learnable.
        nn.init.zeros_(self.block.self_attn.out_proj.weight)
        nn.init.zeros_(self.block.self_attn.out_proj.bias)
        nn.init.zeros_(self.block.linear2.weight)
        nn.init.zeros_(self.block.linear2.bias)

    def forward(self, features, padding):
        return self.head(self.block(features, src_key_padding_mask=padding))


class Sequences:
    def __init__(self, rows, features):
        if len(features) != len(rows): raise ValueError("Missing crop embeddings")
        self.rows, self.x = rows, features
        self.y = torch.tensor([r["class_id"] for r in rows])
        counts = Counter(r["image_id"] for r in rows)
        self.nimages = len(counts)
        self.weights = torch.tensor([1./counts[r["image_id"]] for r in rows])
        groups = defaultdict(list)
        for i,r in enumerate(rows):
            groups[r["location"], r["seq_id"]].append(i)
        self.groups = list(groups.values())

    def batch(self, group_ids, device):
        groups = [self.groups[i] for i in group_ids]
        # -1 is padding. Only real positions enter the loss, predictions and gradients.
        ix = nn.utils.rnn.pad_sequence([torch.tensor(g) for g in groups], batch_first=True, padding_value=-1)
        mask = ix < 0
        return self.x[ix.clamp_min(0)].to(device), mask.to(device), ix[~mask]


@torch.inference_mode()
def infer(mca, data, device, batch, singleton=False):
    mca.eval()
    probs = torch.empty(len(data.rows), 8)
    for start in range(0,len(data.groups),batch):
        x,pad,ids = data.batch(range(start,min(start+batch,len(data.groups))),device)
        if singleton:
            x = x[~pad].unsqueeze(1)
            pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=device)
        probs[ids] = mca(x,pad)[~pad].softmax(-1).cpu()
    return probs.numpy()


def stage(name, head, data, holdout, out, config, device, epochs):
    swg.seed(config["seed"])
    mca=MultiCropAttention(head).to(device)
    opt=torch.optim.AdamW(mca.block.parameters(),lr=config["lr"],weight_decay=.01)
    ckpt=out/(name+"_last.pt")
    history=[]
    if ckpt.exists():
        state=torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"]!=config: raise ValueError("Incompatible checkpoint; choose another RUN_ID")
        mca.block.load_state_dict(state["block"]); opt.load_state_dict(state["optimizer"])
        history=state["history"]; del state
        print(f'{name}: resumed after epoch {len(history)}',flush=True)
    batch=config["sequence_batch"]
    for epoch in range(len(history)+1,epochs+1):
        if holdout is not None and history:
            best_i=int(np.argmax([rec["holdout_macro_f1"] for rec in history]))
            if len(history)-1-best_i>=config["patience"]: break
        mca.train()
        order=np.random.default_rng(config["seed"]+epoch).permutation(len(data.groups))
        sum_ce=0.
        for start in range(0,len(order),batch):
            groups=order[start:start+batch]
            x,pad,ids=data.batch(groups,device)
            opt.zero_grad(set_to_none=True)
            logits=mca(x,pad)[~pad]
            ce=F.cross_entropy(logits,data.y[ids].to(device),reduction="none")
            total=(ce*data.weights[ids].to(device)).sum()
            loss=total/(len(groups)*data.nimages/len(data.groups))
            if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
            loss.backward(); opt.step()
            sum_ce+=total.item()
        rec=dict(epoch=epoch,training_objective=sum_ce/data.nimages)
        if holdout is not None:
            metrics,_=swg.assess(holdout.rows,infer(mca,holdout,device,batch))
            m=metrics["single"]  # MCA already used sequence context, aggregate only within the image.
            rec.update(holdout_macro_f1=m["macro_f1"],holdout_accuracy=m["accuracy"],holdout_ce=m["image_balanced_crop_ce"])
        history.append(rec)
        swg.save_pt(ckpt,dict(config=config,block=mca.block.state_dict(),optimizer=opt.state_dict(),history=history))
        print(name,rec,flush=True)
    swg.write_json(out/(name+"_history.json"),history)
    return mca,history


def score_all(mca, data, device, batch):
    with torch.inference_mode():
        independent=mca.head(data.x.to(device)).softmax(-1).cpu().numpy()
    # The fixed rule is identical to C24 and Colab session 01.
    base,p_base=swg.assess(data.rows,independent)
    mca_probs=infer(mca,data,device,batch)
    alone_probs=infer(mca,data,device,batch,singleton=True)
    ctx,p_ctx=swg.assess(data.rows,mca_probs)
    alone,p_alone=swg.assess(data.rows,alone_probs)
    result=dict(independent=base["single"],mean_sequence=base["sequence"],
                mca_sequence=ctx["single"],mca_singleton=alone["single"])
    arrays=dict(image_ids=p_base["image_ids"],labels=p_base["labels"],
                independent=p_base["single_scores"],mean_sequence=p_base["sequence_scores"],
                mca_sequence=p_ctx["single_scores"],mca_singleton=p_alone["single_scores"])
    peers=defaultdict(set)
    lookup={}
    for r in data.rows:
        key=r["location"],r["seq_id"]
        peers[key].add(r["image_id"])
        lookup[r["image_id"]]=key
    multi=np.array([len(peers[lookup[i]])>1 for i in arrays["image_ids"]])
    arrays["has_other_frame"]=multi
    for name,metrics in result.items():
        pred=arrays[name].argmax(axis=1)
        metrics["other_frame_images"]=int(multi.sum())
        metrics["other_frame_correct"]=int((pred[multi]==arrays["labels"][multi]).sum())
    return result, arrays


def run(args):
    if not torch.cuda.is_available(): raise RuntimeError("Chọn GPU trong Runtime → Change runtime type.")
    device="cuda"
    root,out=args.kit,args.out
    out.mkdir(parents=True,exist_ok=True)
    script_hash=swg.sha(Path(__file__))
    helper_hash=swg.sha(Path(swg.__file__))
    manifest_hash=swg.sha(root/"rows.json")
    # Digest also binds preprocessing and extraction code to the persistent memory bank.
    binding=hashlib.sha256((manifest_hash+swg.MODEL_SHA+helper_hash+script_hash).encode()).hexdigest()
    cache=args.cache/binding
    config=dict(seed=43,epochs=args.epochs,sequence_batch=args.batch,extract_batch=args.extract_batch,
                lr=2e-6,patience=3,fold=0,manifest=manifest_hash,model_sha256=swg.MODEL_SHA,
                binding=binding,method="SWG SpeciesNet v4.0.3a + Dussert-style MCA (1 block, 8 heads)")
    if (out/"config.json").exists() and json.loads((out/"config.json").read_bytes())!=config:
        raise ValueError("Cấu hình đã đổi. Chọn RUN_ID mới.")
    swg.write_json(out/"config.json",config)
    if (out/"metrics.json").is_file() and (out/"validation.npz").is_file() and (out/"mca_adapter.pt").is_file():
        print("Kết quả đã lưu:",out); return
    rows=json.loads((root/"rows.json").read_bytes())
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    if (len(rows),len(train),len(val),len({r["image_id"] for r in train}),len({r["image_id"] for r in val}))!=(5891,5211,680,4721,600):
        raise ValueError("Expected the locked C24 training and validation manifests")
    for key in ("location","seq_id","image_id","crop_id"):
        if {r[key] for r in train} & {r[key] for r in val}: raise ValueError(f"Split overlap in {key}")
    swg.seed(config["seed"])
    net,indices=swg.model(root,False,device)
    head=fixed_head(net,indices)
    print("Building / resuming training memory bank", flush=True)
    x=memory_bank(net,head,indices,root,cache/"train",train,args.extract_batch,device)
    all_train=Sequences(train,x)
    fit_ix=[i for i,r in enumerate(train) if r["fold"]!=0]
    hold_ix=[i for i,r in enumerate(train) if r["fold"]==0]
    fit=Sequences([train[i] for i in fit_ix],x[fit_ix])
    hold=Sequences([train[i] for i in hold_ix],x[hold_ix])
    for key in ("location","seq_id","image_id"):
        assert {r[key] for r in fit.rows}.isdisjoint(r[key] for r in hold.rows)
    selected,history=stage("select",head,fit,hold,out,config,device,args.epochs)
    del selected
    best=max(history,key=lambda r:r["holdout_macro_f1"])["epoch"]
    print(f"Selected epoch {best}; refitting to 4,721 training images", flush=True)
    mca,_=stage("refit",head,all_train,None,out,config,device,best)
    swg.save_pt(out/"mca_adapter.pt",dict(config=config,block=mca.block.state_dict(),
                                          selected_epoch=best,google_indices=indices))
    vx=memory_bank(net,head,indices,root,cache/"validation",val,args.extract_batch,device)
    del net
    result,arr=score_all(mca,Sequences(val,vx),device,args.batch)
    assert result["mca_sequence"]["images"]==600 and result["mca_sequence"]["other_frame_images"]==175
    tmp=out/"validation.tmp.npz"
    np.savez_compressed(tmp,**arr); os.replace(tmp,out/"validation.npz")
    result.update(selected_epoch=best,class_order=swg.SPECIES,test_evaluated=False,device=torch.cuda.get_device_name(0))
    swg.write_json(out/"metrics.json",result)
    print(out/"metrics.json",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("kit","out","cache"): p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--extract-batch",type=int,default=8)
    p.add_argument("--epochs",type=int,default=10)
    a=p.parse_args()
    if min(a.batch,a.extract_batch,a.epochs)<1: p.error("Batch and epoch counts must be positive")
    run(a)
