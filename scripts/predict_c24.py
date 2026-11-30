"""Predict eight SWG species from an image and one or more known animal boxes."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import c24_dinov3 as v3  # Loads the local timm revision needed by the S/16 encoder.
import numpy as np
from PIL import Image
from safetensors.torch import load_file
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader

import c15_features
import c16_views as v2
import c23_deer_group as c23
import c24_bioclip25 as bio25
from c12_context import view
from c24_fusion import deployment_files, fuse
from c24_kernel import OUT, deer, gram, mix, ridge_predict


def linear(features, path):
    with np.load(path) as head:
        return softmax(features @ head["coef"].T + head["intercept"], axis=1)


def predict_features(x, features, stage):
    """Apply saved heads. No training observations or labels are looked up for the query."""
    selection = "kernel_2026" if stage == "full" else "kernel"
    freeze = deer.d.read_json(OUT/("fusion_"+stage)/"head.json")
    if deployment_files(stage) != freeze["deployment_files"]:
        raise ValueError("Saved C24 head or supporting checkpoint changed")
    recipe = deer.d.read_json(OUT/selection/"selection.json")["chosen"]["features"]
    with np.load(OUT/selection/"head.npz") as h:
        kernel = mix({k:gram(features[k],h[k]) for k in recipe},recipe)
        p = softmax(ridge_predict(kernel,h["alpha"],h["bias"])/h["temperature"],axis=1)
    heads = {"kernel":p, "DINOv2":linear(features["dino2"],c23.OUT/"benchmark/probe_0.npz")}
    if stage=="full":
        heads["DINOv3"]=linear(features["dino3"],OUT/"dinov3/scores.npz")
        heads["BioCLIP2.5"]=linear(features["bio25"],OUT/"bioclip25/probe.npz")
    score = fuse(np.stack([heads[k] for k in freeze["branches"]],axis=1),np.array(freeze["coefficients"]))
    with np.load(deer.PARENT/"head.npz") as head:
        base = deer.c16_train.predict(x,head)
    embedding = deer.embedding(x)
    with np.load(c23.OUT/"head.npz") as g, np.load(deer.OUT/"expanded/head.npz") as h:
        group, pair = [deer.averaged(embedding,ck["centers"],ck["heads"][:,None,:])[:,0] for ck in (g,h)]
        anchor = c23.classify(base,group,pair,float(g["group_weight"]),float(g["species_weight"]))
    frac = freeze["c23_fraction"]
    return (1-frac)*score + frac*anchor


def project_box(box, focal_size, peer_size):
    x,y,r,b=box
    w,h=r-x,b-y
    expanded=(x-.25*w,y-.25*h,r+.25*w,b+.25*h)
    return tuple(round(np.clip(v/focal_size[i%2],0,1)*peer_size[i%2]) for i,v in enumerate(expanded))


def prepare(directory, image, boxes, peer):
    rows, peers = [], []
    for i,box in enumerate(boxes):
        row = dict(crop_id=str(i), path=f"crop{i}.png",context=f"ctx{i}.png")
        image.crop(box).save(directory/row["path"])
        view(image,box).save(directory/row["context"])
        row["sha256"] = v2.sha(directory/row["path"])
        row["context_sha256"] = v2.sha(directory/row["context"])
        rows.append(row)
        if peer is not None:
            bounds = project_box(box,image.size,peer.size)
            if bounds[0]>=bounds[2] or bounds[1]>=bounds[3]:
                raise ValueError("Projected peer crop has zero area")
            crop = peer.crop(bounds)
            crop.thumbnail((512,512),Image.Resampling.LANCZOS)
            p = dict(crop_id=str(i),path=f"peer{i}.png")
            crop.save(directory/p["path"])
            p["sha256"]=v2.sha(directory/p["path"])
            peers.append(p)
    return rows, peers


@torch.inference_mode()
def pixels(folder, rows, peers, stage):
    root = deer.ROOT
    device="cuda" if torch.cuda.is_available() else "cpu"
    if stage=="full" and device!="cuda":
        raise RuntimeError("The BioCLIP 2.5 image encoder for this checkpoint requires CUDA")
    args=SimpleNamespace(kit=v3.KIT,anchor=root/"outputs/c13_es_20261122/fit/C13_ES_43",
        weights=root/"outputs/c14_20261122/bioclip2",device=device,
        c05=root/"outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/best_model.pt")
    _,_,_,c13 = c15_features.inputs(args)
    with np.load(deer.PACK/"text.npz") as text:
        x=c15_features.encode_pixels(args,folder,rows,text["text"],c13)
    # The training pack used unit-length float32 embeddings, loaded as float64 for C16.
    unit=deer.c16_train.unit
    x["visual"]=unit(x["visual"].astype(float))
    path = root/"outputs/c16/weights/model.safetensors"
    if v2.sha(path)!=v2.WEIGHT_SHA:
        raise ValueError("Wrong DINOv2 weights")
    net=v3.timm.create_model(v2.MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    net.load_state_dict(load_file(str(path)))
    net=net.eval().requires_grad_(False).to(device)
    if device=="cuda":
        net.half()
    dino=v2.extract(net,DataLoader(v2.Crops(folder,rows),batch_size=4),device)
    x.update({k:unit(dino[k].astype(float)) for k in ("cls","patch")})
    x["mono"]=dino["mono"].astype(int)
    features={"dino2":unit(np.column_stack([unit(x[k].astype(np.float32)) for k in ("cls","patch")])),
              "bio2":unit(x["visual"].astype(np.float32))}
    peer=None
    if peers:
        near=v2.extract(net,DataLoader(v2.Crops(folder,peers),batch_size=4),device)
        z=unit(np.column_stack([unit(near[k].astype(float)) for k in ("cls","patch")]))
        peer=linear(z,c23.OUT/"benchmark/probe_0.npz")
    del net
    if stage=="full":
        torch.cuda.empty_cache()
        net=bio25.get_visual(bio25.download())
        chunks=[]
        for row in rows:
            with Image.open(folder/row["path"]) as image, Image.open(folder/row["context"]) as ctx:
                batch=torch.stack([c15_features.bio.to_input(im) for im in (image,ctx)]).to(device,torch.float16)
            emb=torch.nn.functional.normalize(net(batch).float(),dim=1).mean(0,keepdim=True)
            chunks.append(torch.nn.functional.normalize(emb,dim=1).cpu().numpy())
        features["bio25"]=np.vstack(chunks)
        del net
        torch.cuda.empty_cache()
        ck=v3.OUT/"model.safetensors"
        if v3.sha(ck)!=v3.SHA:
            raise ValueError("Wrong DINOv3 weights")
        net=v3.timm.create_model(v3.MODEL,pretrained=False,num_classes=0)
        net.load_state_dict(load_file(str(ck)))
        net=net.eval().requires_grad_(False).to(device).half()
        paths={r["crop_id"]:(folder/r["path"],r["sha256"]) for r in rows}
        features["dino3"]=np.vstack([v3.encode(net,b.to(device,torch.float16)) for b in
                                    DataLoader(v3.Crops(rows,paths),batch_size=4)])
    scores=predict_features(x,features,stage)
    return scores if peer is None else .75*scores+.25*peer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--box",type=int,nargs=4,action="append",required=True,metavar=("X1","Y1","X2","Y2"))
    parser.add_argument("--peer",type=Path,help="Optional nearest frame from the same burst within 10 seconds")
    parser.add_argument("--stage",choices=("full","local"),default="full")
    a=parser.parse_args()
    with Image.open(a.image) as im:
        image=im.convert("RGB")
    peer=None
    if a.peer:
        with Image.open(a.peer) as im:
            peer=im.convert("RGB")
    if any(not (0<=l<r<=image.width and 0<=t<b<=image.height) for l,t,r,b in a.box):
        parser.error("Every box must be inside the image in original pixel coordinates")
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        rows,peers=prepare(folder,image,a.box,peer)
        scores=pixels(folder,rows,peers,a.stage)
    cmap=deer.d.read_json(OUT/("fusion_"+a.stage)/"head.json")["class_map"]
    groups=scores.mean(0)
    def top(values):
        return [dict(species=cmap[str(i)],score=float(values[i])) for i in np.argsort(-values)[:3]]
    print(json.dumps(dict(image=str(a.image),stage=a.stage,top3=top(groups),
                          boxes=[dict(xyxy=b,top3=top(p)) for b,p in zip(a.box,scores)]),ensure_ascii=False,indent=2))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
