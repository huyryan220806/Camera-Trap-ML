"""Extract SigLIP 2 visual features from the locked C16+ crops."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from c16_views import sha, save

WEIGHTS = "13ab9d238865f89b14005c5e92a099add04cbfab331a64245acab813509cb2b0"
MODEL = "vit_base_patch16_siglip_256"


class Pixels(Dataset):
    def __init__(self, records):
        self.records=records
        self.to_tensor=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        path,digest=self.records[index]
        if sha(path)!=digest: raise ValueError("Changed crop "+str(path))
        with Image.open(path) as im:
            return self.to_tensor(im.convert("RGB").resize((256,256),Image.Resampling.BICUBIC))


@torch.inference_mode()
def extract(args):
    if sha(args.weights)!=WEIGHTS: raise ValueError("Wrong SigLIP weights")
    rows=json.loads((args.data/"pack/rows.json").read_bytes())
    known={}
    for split in ("train","val"):
        rs=[json.loads(l) for l in (args.kit/"data"/(split+".jsonl")).read_bytes().splitlines()]
        known.update({r["crop_id"]:(args.kit/r["path"],r["sha256"]) for r in rs})
    for base in (Path("outputs/c15/data"),Path("outputs/c16/extension")):
        rs=json.loads((base/"candidates.json").read_bytes())
        known.update({r["crop_id"]:(base/r["path"],r["sha256"]) for r in rs})
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=timm.create_model(MODEL,pretrained=False,num_classes=0)
    net.load_state_dict(load_file(str(args.weights)),strict=True)
    net=net.eval().requires_grad_(False).to(device)
    if device=="cuda": net.half()
    args.out.mkdir(parents=True,exist_ok=True)
    binding=dict(pack=sha(args.data/"pack/pack.json"),weights=WEIGHTS,code=sha(__file__),device=device)
    tag=args.out/"binding.json"
    if tag.exists() and json.loads(tag.read_bytes())!=binding: raise ValueError("Different feature cache")
    tag.write_text(json.dumps(binding),encoding="utf-8")
    for s in ("train","extra","val"):
        ids=[r["crop_id"] for r in rows[s]]
        parts=[]
        for start in range(0,len(ids),256):
            group=ids[start:start+256]
            path=args.out/"shards"/s/f"{start:06d}.npz"
            digest=path.with_suffix(".sha256")
            if digest.exists():
                if digest.read_text()!=sha(path): raise ValueError("Invalid shard")
            else:
                ds=Pixels([known[k] for k in group])
                chunks=[]
                for batch in DataLoader(ds,batch_size=24):
                    x=batch.to(device,dtype=next(net.parameters()).dtype)
                    features=(net(x).float()+net(x.flip((-1,))).float())*.5
                    chunks.append(torch.nn.functional.normalize(features,dim=1).cpu().numpy())
                save(path,ids=np.array(group),visual=np.concatenate(chunks))
                digest.write_text(sha(path),encoding="ascii")
            with np.load(path) as arr:
                if not np.array_equal(group,arr["ids"]): raise ValueError("Unexpected crop order")
                parts.append(arr["visual"])
            print(s,start+len(group),len(ids),flush=True)
        file=args.out/(s+".npz")
        save(file,ids=np.array(ids),visual=np.concatenate(parts))
        file.with_suffix(".sha256").write_text(sha(file),encoding="ascii")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k,v in (("weights","outputs/c18/siglip/model.safetensors"),("kit","outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"),
                ("data","outputs/c16/expanded"),("out","outputs/c18/sig_features")):
        parser.add_argument("--"+k,type=Path,default=Path(v))
    torch.set_num_threads(2)
    extract(parser.parse_args())
