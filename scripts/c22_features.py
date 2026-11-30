"""Encode the new deer crops with the same frozen image encoders and C16 checkpoint."""
from functools import partial
import os
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

import c15_features
import c16_train
from c16_views import Crops, MODEL, WEIGHT_SHA, extract
from c20_visual_residual import PACK, PARENT, ROOT
from c22_training_images import DATA, OUT, read


def cache_batch(path, binding, generate):
    receipt = path.with_suffix(".json")
    if receipt.is_file():
        old = read(receipt)
        if old["binding"]!=binding or c16_train.d.sha(path)!=old["digest"]:
            raise ValueError(f"Stale feature shard {path}")
    else:
        c16_train.probe.atomic_npz(path,**generate())
        c16_train.d.write_json(receipt,dict(binding=binding,digest=c16_train.d.sha(path)))
    with np.load(path) as f:
        return dict(f)


def run():
    rows = read(DATA/"rows.json")
    if not rows:
        raise ValueError("No usable new crops")
    model_dir = ROOT/"outputs/c14_20261122"
    args = SimpleNamespace(kit=ROOT/"outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit",
                           anchor=ROOT/"outputs/c13_es_20261122/fit/C13_ES_43", weights=model_dir/"bioclip2",
                           c05=ROOT/"outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/best_model.pt",
                           device="cuda" if torch.cuda.is_available() else "cpu")
    _,_,anchor,c13 = c15_features.inputs(args)
    pack = read(PACK/"pack.json")
    weights = ROOT/"outputs/c16/weights/model.safetensors"
    sha = c16_train.d.sha
    if (anchor["files"]["head.npz"]!=pack["anchor"] or sha(args.c05)!=pack["c05"] or sha(weights)!=WEIGHT_SHA
            or sha(PACK/"text.npz")!=pack["files"]["text.npz"]):
        raise ValueError("Visual encoder mismatch")
    source = sha(DATA/"rows.json")
    shard_dir = OUT/"features"/sha(__file__)[:12]
    shard_dir.mkdir(parents=True,exist_ok=True)
    with np.load(PACK/"text.npz") as arr:
        text = arr["text"]
    groups = [rows[i:i+96] for i in range(0,len(rows),96)]
    def binding(group):
        return dict(rows=source,ids=[r["crop_id"] for r in group],pack=sha(PACK/"pack.json"),code=sha(__file__))
    for i,group in enumerate(groups):
        cache_batch(shard_dir/f"base_{i}.npz",binding(group),partial(c15_features.encode_pixels,args,DATA,group,text,c13))
        print("C13/BioCLIP",i+1,"/",len(groups),flush=True)
    device = args.device
    net = timm.create_model(MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    net.load_state_dict(load_file(str(weights)),strict=True)
    net=net.eval().requires_grad_(False).to(device)
    if device=="cuda":
        net.half()
    heads = read(PARENT/"fit.json")
    if sha(PARENT/"head.npz")!=heads["files"]["head.npz"] or heads["binding"]["pack"]!=pack["parent_pack"]:
        raise ValueError("C16 head mismatch")
    out = []
    with np.load(PARENT/"head.npz") as ck:
        for i,group in enumerate(groups):
            dataset = DataLoader(Crops(DATA,group),batch_size=8)
            large = cache_batch(shard_dir/f"large_{i}.npz",binding(group),partial(extract,net,dataset,device))
            with np.load(shard_dir/f"base_{i}.npz") as prev:
                feat = {k:c16_train.unit(large[k].astype(float)) for k in ("cls","patch")}
                feat.update(mono=large["mono"].astype(int),prior=prev["prior"],text=prev["text"],
                            visual=c16_train.unit(prev["visual"].astype(float)))
                out.append(dict(cls=feat["cls"],patch=feat["patch"],visual=feat["visual"],base=c16_train.predict(feat,ck)))
            print("DINOv2/C16",i+1,"/",len(groups),flush=True)
    file = OUT/"support_features.npz"
    c16_train.probe.atomic_npz(file,ids=[r["crop_id"] for r in rows],**{k:np.concatenate([v[k] for v in out]) for k in out[0]})
    c16_train.d.write_json(file.with_suffix(".json"),dict(sha256=sha(file),rows=source,pack=sha(PACK/"pack.json"),
                         parent=sha(PARENT/"head.npz"),device=device))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        run()
