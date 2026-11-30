"""Extract two frozen BioCLIP 2 views per SWG crop, with verified resumable shards."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2

from c08_views import d, SHARD
from c08_gap import probe


REPO = "imageomics/bioclip-2"
REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"
SHA = "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"
FILE = "open_clip_model.safetensors"
NAMES = {"large_antlered_muntjac": ("large-antlered muntjac", "giant muntjac"),
         "annamite_striped_rabbit": ("Annamite striped rabbit",),
         "sambar": ("sambar deer",), "chinese_serow": ("Chinese serow",),
         "common_palm_civet": ("common palm civet", "Asian palm civet"),
         "masked_palm_civet": ("masked palm civet",), "silver_pheasant": ("silver pheasant",),
         "eurasian_wild_pig": ("Eurasian wild pig", "wild boar")}


def download(dest):
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / FILE
    if not path.is_file():
        import shutil
        tmp = path.with_suffix(".download")
        with urlopen(f"https://huggingface.co/{REPO}/resolve/{REV}/{FILE}", timeout=120) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, length=4*1024*1024)
        if d.sha(tmp) != SHA:
            raise ValueError("BioCLIP 2 download checksum mismatch")
        tmp.replace(path)
    if d.sha(path) != SHA:
        raise ValueError("Unexpected BioCLIP 2 weights")
    return path


def load_model(weights, device):
    model = open_clip.create_model("ViT-L-14", pretrained=str(download(weights)), device="cpu")
    model.eval().requires_grad_(False)
    if device == "cuda":
        model.half()
    return model.to(device)


@torch.inference_mode()
def text_prototypes(model, cmap, device):
    tokenize = open_clip.get_tokenizer("ViT-L-14")
    protos = []
    for idx in range(8):
        phrases = [template.format(n) for n in NAMES[cmap[str(idx)]]
                   for template in ("a photo of a {}", "a camera trap photo of a {}")]
        v = model.encode_text(tokenize(phrases).to(device)).float()
        protos.append(torch.nn.functional.normalize(v, dim=1).mean(0))
    return torch.nn.functional.normalize(torch.stack(protos), dim=1).cpu().numpy()


def to_input(image):
    square = ImageOps.pad(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC,
                          color=(124,116,104))
    tensor = v2.functional.to_dtype(v2.functional.to_image(square), torch.float32, scale=True)
    return v2.functional.normalize(tensor, [0.48145466,0.4578275,0.40821073], [0.26862954,0.26130258,0.27577711])


class Pairs(Dataset):
    def __init__(self, kit, ctx, rows):
        self.kit, self.ctx, self.rows = kit, ctx, rows
        self.context = d.read_json(ctx/"manifest.json")["rows"]
        if [r["crop_id"] for r in rows] != [r["crop_id"] for r in self.context]:
            raise ValueError("Camera views do not have the same crop order")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        tight = self.kit/self.rows[i]["path"]
        ctx = self.ctx/self.context[i]["file"]
        if d.sha(tight)!=self.rows[i]["sha256"] or d.sha(ctx)!=self.context[i]["sha256"]:
            raise ValueError("Source crop changed")
        with Image.open(tight) as a, Image.open(ctx) as b:
            return torch.stack((to_input(a), to_input(b)))


@torch.inference_mode()
def encode(model, batch, device):
    x = batch.flatten(0,1).to(device=device, dtype=next(model.visual.parameters()).dtype)
    v = torch.nn.functional.normalize(model.encode_image(x).float(), dim=1)
    return v.reshape(len(batch),2,-1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit","context","weights","out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    rows, cmap, _ = d.load_data(args.kit)
    model = load_model(args.weights, args.device)
    bind = dict(sha256=SHA, revision=REV, source=d.sha(__file__), dataset=d.sha(args.kit/"data/dataset.json"),
                context={s:d.sha(args.context/s/"manifest.json") for s in rows}, class_map=cmap,
                torch=str(torch.__version__), open_clip=open_clip.__version__, device=args.device,
                hardware=torch.cuda.get_device_name() if args.device=="cuda" else "cpu")
    receipt = args.out/"binding.json"
    if receipt.is_file() and d.read_json(receipt)!=bind:
        raise ValueError("Runtime or inputs changed, use a new feature directory")
    d.write_json(receipt,bind)
    text = text_prototypes(model, cmap, args.device)
    probe.atomic_npz(args.out/"text.npz", text=text)
    for s, rs in rows.items():
        ds = Pairs(args.kit,args.context/s,rs)
        for start in range(0, len(rs), SHARD):
            ids = [r["crop_id"] for r in rs[start:start+SHARD]]
            path = args.out/s/f"{start:06d}.npz"
            rec = path.with_suffix(".json")
            if rec.exists():
                meta = d.read_json(rec)
                if meta["crop_ids"]!=ids or meta["sha256"]!=d.sha(path):
                    raise ValueError("Corrupt feature shard")
                continue
            batches = DataLoader(torch.utils.data.Subset(ds, range(start,start+len(ids))),batch_size=12)
            v = np.concatenate([encode(model, b, args.device) for b in batches])
            probe.atomic_npz(path,cls=v,logits=v@text.T)
            d.write_json(rec,dict(crop_ids=ids,sha256=d.sha(path)))
            print(f"{s}  {start+len(ids)}/{len(rs)}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
