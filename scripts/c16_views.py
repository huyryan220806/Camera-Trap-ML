"""Extract pinned DINOv2-L/14 representations from verified single-animal crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import timm
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2


MODEL="vit_large_patch14_reg4_dinov2"
REVISION="f3c408e77602bb412aa65fb03dfa0d5f95cb3832"
WEIGHT_SHA="c893d72294d4c327e631ff92f428dbc14c4f93cb5581b6c5f9d89bb5d17def27"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,**arrays)
    tmp.replace(path)


class Crops(Dataset):
    def __init__(self,root,rows):
        self.root,self.rows=root,rows
        self.transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),
                                   v2.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        path=self.root/r["path"]
        if sha(path)!=r["sha256"]: raise ValueError("Changed crop "+r["crop_id"])
        with Image.open(path) as im: im=im.convert("RGB")
        rgb=np.asarray(im.resize((48,48),Image.Resampling.BILINEAR)).astype(np.int16)
        mono=np.mean(np.ptp(rgb,axis=2)<=6)>=.9
        # Separate animal features from padded corners when pooling patch tokens.
        full=ImageOps.pad(im,(336,336),method=Image.Resampling.BICUBIC,color=(124,116,104))
        mask=ImageOps.pad(Image.new("L",im.size,255),(336,336),color=0)
        mask=np.asarray(mask.resize((24,24),Image.Resampling.BOX),dtype=np.float32)/255
        flip=ImageOps.mirror(full.resize((224,224),Image.Resampling.BICUBIC))
        return self.transform(full),self.transform(flip),mask.flatten(),bool(mono)


@torch.inference_mode()
def extract(net,loader,device):
    cls,parts,flags=[],[],[]
    for full,flip,mask,mono in loader:
        x=net.forward_features(full.to(device,dtype=next(net.parameters()).dtype))
        f=net.forward_features(flip.to(device,dtype=next(net.parameters()).dtype))
        mask=mask.to(device)[:,:,None]
        patch=x[:,net.num_prefix_tokens:].float()
        parts.append(((patch*mask).sum(1)/mask.sum(1).clamp(min=1)).cpu().numpy())
        cls.append(((x[:,0].float()+f[:,0].float())/2).cpu().numpy())
        flags.append(mono.numpy())
    return dict(cls=np.concatenate(cls),patch=np.concatenate(parts),mono=np.concatenate(flags))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("weights","kit","extra","pack","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--split",choices=("train","extra","val","all"),default="all")
    a=p.parse_args()
    if sha(a.weights)!=WEIGHT_SHA: raise ValueError("Unexpected DINOv2 weights")
    receipt=read(a.pack/"pack.json")
    if sha(a.pack/"rows.json")!=receipt["files"]["rows.json"]: raise ValueError("Pack identity changed")
    meta=read(a.pack/"rows.json")
    net=timm.create_model(MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    net.load_state_dict(load_file(str(a.weights)),strict=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=net.eval().requires_grad_(False).to(device)
    if device=="cuda": net.half()
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    binding=dict(pack=sha(a.pack/"pack.json"),weights=WEIGHT_SHA,code=sha(__file__),device=device,
                 torch=str(torch.__version__),timm=timm.__version__,hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu")
    contract=a.out/"binding.json"
    if contract.exists() and read(contract)!=binding: raise ValueError("Use a fresh feature directory")
    contract.write_text(json.dumps(binding,indent=2),encoding="utf8")
    for split in (("train","extra","val") if a.split=="all" else (a.split,)):
        root=a.extra if split=="extra" else a.kit
        candidates=read(root/"candidates.json") if split=="extra" else lines(root/"data"/(split+".jsonl"))
        lookup={r["crop_id"]:r for r in candidates}
        rows=[lookup[r["crop_id"]] for r in meta[split]]
        chunks=[]
        for start in range(0,len(rows),256):
            subset=rows[start:start+256]
            ids=[r["crop_id"] for r in subset]
            path=a.out/"shards"/split/f"{start:06}.npz"
            log=path.with_suffix(".json")
            if log.exists():
                if read(log)!={"ids":ids,"sha256":sha(path)}: raise ValueError("Invalid shard")
            else:
                data=extract(net,DataLoader(Crops(root,subset),batch_size=12),device)
                save(path,**data)
                log.write_text(json.dumps(dict(ids=ids,sha256=sha(path))),encoding="utf8")
            chunks.append(path)
            print(split,start+len(subset),len(rows),flush=True)
        arrays=[]
        for part in chunks:
            with np.load(part) as f: arrays.append(dict(f))
        dest=a.out/(split+".npz")
        save(dest,crop_ids=np.array([r["crop_id"] for r in rows]),**{k:np.concatenate([v[k] for v in arrays]) for k in arrays[0]})
        dest.with_suffix(".sha256").write_text(sha(dest),encoding="ascii")


if __name__=="__main__":
    main()
