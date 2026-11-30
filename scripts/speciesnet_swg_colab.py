"""Run the Google v4.0.3a crop classifier and the regional fine-tuning benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as F
from torchvision.transforms import ColorJitter, RandomRotation

SPECIES = ["muntiacus;vuquangensis", "nesolagus;timminsi", "rusa;unicolor",
           "capricornis;milneedwardsii", "paradoxurus;hermaphroditus", "paguma;larvata",
           "lophura;nycthemera", "sus;scrofa"]
MODEL_SHA = "d099632044e92a0446869e06e5eb282e24706d5266b4acf5b42f5f23e2b50ade"
LABEL_SHA = "e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e"
SEED = 43


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def seed(n):
    random.seed(n)
    torch.manual_seed(n)
    np.random.seed(n)


class Crops(Dataset):
    def __init__(self, root, rows, augment=False):
        self.root, self.rows, self.augment = root, rows, augment
        self.jitter = ColorJitter(brightness=.2, contrast=.2, saturation=.2)
        self.rotation = RandomRotation(15)
        _, idx, counts = np.unique([r["image_id"] for r in rows], return_inverse=True, return_counts=True)
        self.weights = len(rows) / (len(counts) * counts[idx])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r["path"]) as im:
            x = F.convert_image_dtype(F.pil_to_tensor(im.convert("RGB")), torch.float32)
        # Follow Google's always_crop path from the already extracted, lossless GT crop.
        x = F.resize(x, [480, 480], antialias=False)
        x = F.convert_image_dtype(F.convert_image_dtype(x, torch.uint8), torch.float32)
        if self.augment:
            if torch.rand(()) < .5:
                x = F.hflip(x)
            x = self.jitter(self.rotation(x))
        return x.permute(1, 2, 0).contiguous(), r["class_id"], np.float32(self.weights[i])


def model(root, tune, device):
    folder = root / "google"
    info = json.loads((folder / "info.json").read_bytes())
    assert info["version"] == "4.0.3a" and info["type"] == "always_crop"
    pt, labels = folder/info["classifier"], folder/info["classifier_labels"]
    if sha(pt) != MODEL_SHA or sha(labels) != LABEL_SHA:
        raise ValueError("Google checkpoint / taxonomy SHA-256 mismatch")
    taxonomy = [line.split(";") for line in labels.read_text(encoding="utf-8").splitlines()]
    indices = []
    for taxon in SPECIES:
        matches = [i for i,r in enumerate(taxonomy) if ";".join(r[4:6]) == taxon]
        if len(matches) != 1: raise ValueError(f"Taxonomy mismatch for {taxon}: {matches}")
        indices.append(matches[0])
    # Google distributes a serialized torch.fx graph; only the exact release hash is loaded.
    net = torch.load(pt, map_location="cpu", weights_only=False).eval().requires_grad_(False)
    if tune:
        head = net.initializers
        w, b = head.onnx_initializer_135, head.onnx_initializer_136
        if w.shape != (1280, len(taxonomy)) or b.shape != (len(taxonomy),):
            raise ValueError("Unexpected Google dense layer shape")
        head.onnx_initializer_135 = torch.nn.Parameter(w[:, indices].detach().clone())
        head.onnx_initializer_136 = torch.nn.Parameter(b[indices].detach().clone())
        for group in ("top_conv", "block7"):
            selected = [p for n,p in net.named_parameters() if n.startswith("SpeciesNet/efficientnetv2-m/"+group)]
            if not selected: raise ValueError("Missing trainable group "+group)
            for p in selected: p.requires_grad_(True)
    return net.to(device), indices


def image_scores(rows, probs):
    """Crop scores → image scores, plus C24's leave-one-image-out sequence rule."""
    ids, idx, counts = np.unique([r["image_id"] for r in rows],return_inverse=True,return_counts=True)
    img = np.zeros((len(ids),probs.shape[1]), dtype=np.float64)
    np.add.at(img, idx, probs/counts[idx,None])
    lookup = {r["image_id"]:(r["location"],r["seq_id"],r["class_id"]) for r in rows}
    if any(lookup[r["image_id"]] != (r["location"],r["seq_id"],r["class_id"]) for r in rows):
        raise ValueError("Inconsistent image metadata")
    meta = [lookup[id_] for id_ in ids]
    keys = [m[:2] for m in meta]
    group_id = {key:i for i,key in enumerate(dict.fromkeys(keys))}
    groups = np.array([group_id[k] for k in keys])
    n = np.bincount(groups)[groups]
    totals = np.zeros((len(group_id),probs.shape[1]))
    np.add.at(totals,groups,img)
    others = (totals[groups]-img)/np.maximum(n-1,1)[:,None]
    seq_crop = np.where(n[idx,None]>1,.5*(probs+others[idx]),probs)
    seq_img = np.where(n[:,None]>1,.5*(img+others),img)
    truth = np.array([m[2] for m in meta])
    return ids, idx, counts, truth, ((probs,img),(seq_crop,seq_img))


def assess(rows, probs):
    ids, idx, counts, truth, modes = image_scores(rows,probs)
    result = {}
    predictions = {"image_ids": ids, "labels": truth}
    for key,(crop,img) in zip(("single","sequence"),modes):
        pred = img.argmax(1)
        ce = -np.log(np.maximum(crop[np.arange(len(crop)),truth[idx]],1e-15))
        matrix = confusion_matrix(truth,pred,labels=range(8))
        result[key] = dict(correct=int((truth==pred).sum()), images=len(ids), crops=len(rows),
                           accuracy=float((truth==pred).mean()),
                           macro_f1=float(f1_score(truth,pred,labels=range(8),average="macro",zero_division=0)),
                           image_balanced_crop_ce=float((ce/counts[idx]).sum()/len(ids)),
                           correct_per_class=matrix.diagonal().tolist(), confusion_matrix=matrix.tolist())
        predictions[key+"_scores"] = img
        predictions[key+"_predicted"] = pred
    return result, predictions


def loader(root,rows,batch,workers,train=False):
    return DataLoader(Crops(root,rows,train),batch_size=batch,shuffle=train,num_workers=workers,
                      pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def evaluate(net,root,rows,batch,workers,device,indices=None):
    net.eval()
    arrays = []
    for x,_,_ in loader(root,rows,batch,workers):
        arrays.append(net(x.to(device)).float().cpu())
    logits = torch.cat(arrays)
    if not torch.isfinite(logits).all(): raise ValueError("Non-finite evaluation logits")
    closed = logits if indices is None else logits[:,indices]
    results, pred = assess(rows, torch.softmax(closed,dim=1).numpy())
    if indices is not None:
        ids,_,_,y,modes = image_scores(rows,torch.softmax(logits,dim=1).numpy())
        target = np.asarray(indices)[y]
        for name,(_,img) in zip(("single","sequence"),modes):
            world = img.argmax(1)
            results[name]["native_taxonomy_correct"] = int((world==target).sum())
            results[name]["native_taxonomy_accuracy"] = float((world==target).mean())
            pred[name+"_native_top1_index"] = world
    return results,pred


def train_epoch(net,opt,root,rows,batch,workers,device):
    # The released inference graph has folded normalization. Keep fixed buffers in eval mode.
    net.eval()
    summed = 0.
    for x,y,w in loader(root,rows,batch,workers,train=True):
        opt.zero_grad(set_to_none=True)
        logits = net(x.to(device))
        ce = torch.nn.functional.cross_entropy(logits, y.to(device), reduction="none")
        loss = (ce*w.to(device)).mean()
        if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
        loss.backward()
        opt.step()
        summed += loss.item()*len(x)
    return summed/len(rows)


def trainable_state(net):
    return {n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad}


def restore(net,params):
    if set(params) != {n for n,p in net.named_parameters() if p.requires_grad}:
        raise ValueError("Trainable parameter names changed")
    net.load_state_dict(params,strict=False)


def save_pt(path,state):
    tmp=path.with_suffix(".pt.tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)


def run_stage(stage,root,out,rows,hold,args,device,binding,lr_plan=None):
    net,_=model(root,True,device)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",patience=3,factor=.5)
    checkpoint=out/(stage+"_last.pt")
    history, best, stale = [], -1., 0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if state["binding"]!=binding: raise ValueError("Checkpoint belongs to another configuration")
        restore(net,state["params"])
        opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        history,best,stale=state["history"],state["best"],state["stale"]
        del state
        print(stage,"resuming after epoch",len(history),flush=True)
    total = args.epochs if lr_plan is None else len(lr_plan)
    for epoch in range(len(history)+1,total+1):
        if hold and stale>=5: break
        seed(SEED+epoch)
        if lr_plan is not None:
            for group in opt.param_groups: group["lr"]=lr_plan[epoch-1]
        current_lr=opt.param_groups[0]["lr"]
        loss=train_epoch(net,opt,root,rows,args.batch,args.workers,device)
        row=dict(epoch=epoch,lr=current_lr,optimization_ce=loss)
        if hold:
            res,_=evaluate(net,root,hold,args.batch,args.workers,device)
            row["holdout"]=res["sequence"]
            score=res["sequence"]["macro_f1"]
            stale=0 if score>best else stale+1
            best=max(best,score)
            sched.step(score)
        history.append(row)
        save_pt(checkpoint,dict(binding=binding,params=trainable_state(net),optimizer=opt.state_dict(),
                                scheduler=sched.state_dict(),history=history,best=best,stale=stale))
        print(stage,epoch,"loss",round(loss,4),"holdout macro-F1",row.get("holdout",{}).get("macro_f1"),flush=True)
    write_json(out/(stage+"_history.json"),history)
    return net,history


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["base","finetune"])
    parser.add_argument("--kit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.batch<1 or args.epochs<1: parser.error("batch and epochs must be positive")
    if not torch.cuda.is_available(): raise RuntimeError("Chọn GPU trong Runtime → Change runtime type, rồi chạy lại.")
    device="cuda"
    root,out=args.kit,args.out
    out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((root/"rows.json").read_bytes())
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    for key in ("image_id","crop_id","location","seq_id"):
        if {r[key] for r in train} & {r[key] for r in val}: raise ValueError("Split overlap: "+key)
    assert (len(train),len(val),len({r["image_id"] for r in train}),len({r["image_id"] for r in val}))==(5211,680,4721,600)
    config=dict(mode=args.mode, seed=SEED, model_sha256=MODEL_SHA, manifest_sha256=sha(root/"rows.json"),
                script_sha256=sha(Path(__file__)), batch=args.batch, epochs=args.epochs, workers=args.workers,
                version="4.0.3a", selection_fold=0, test_evaluated=False)
    cfg=out/"config.json"
    if cfg.exists() and json.loads(cfg.read_bytes())!=config:
        raise ValueError("Cấu hình khác lần trước. Đặt RUN_ID mới để bắt đầu một lần chạy độc lập.")
    write_json(cfg,config)
    if (out/"metrics.json").exists() and (out/"validation.npz").exists():
        print((out/"metrics.json").read_text(encoding="utf-8")); return
    seed(SEED)
    if args.mode=="base":
        net,indices=model(root,False,device)
        results,pred=evaluate(net,root,val,args.batch,args.workers,device,indices)
    else:
        fit=[r for r in train if r["fold"]!=0]
        hold=[r for r in train if r["fold"]==0]
        assert {r["location"] for r in fit}.isdisjoint(r["location"] for r in hold)
        net,history=run_stage("select",root,out,fit,hold,args,device,config)
        del net
        best=max(history,key=lambda r:r["holdout"]["macro_f1"])["epoch"]
        lr_plan=[r["lr"] for r in history[:best]]
        print("Selected epoch",best,"→ refit on 4,721 training images",flush=True)
        net,_=run_stage("refit",root,out,train,None,args,device,config,lr_plan)
        save_pt(out/"swg8_adapter.pt",dict(binding=config,params=trainable_state(net),best_epoch=best,species=SPECIES))
        results,pred=evaluate(net,root,val,args.batch,args.workers,device)
        results["selected_epoch"]=best
    npztmp=out/"validation.tmp.npz"
    np.savez_compressed(npztmp,**pred);os.replace(npztmp,out/"validation.npz")
    results.update(mode=args.mode,taxonomy="eight SWG classes",test_evaluated=False,
                   weights_sha256=MODEL_SHA,device=torch.cuda.get_device_name(0),
                   torch_version=str(torch.__version__),class_order=SPECIES)
    write_json(out/"metrics.json",results)
    for key in ("single","sequence"):
        m=results[key]
        print(f'{key}: {m["correct"]}/{m["images"]}, acc {m["accuracy"]:.2%}, macro-F1 {m["macro_f1"]:.2%}, CE {m["image_balanced_crop_ce"]:.4f}')


if __name__=="__main__":
    main()
