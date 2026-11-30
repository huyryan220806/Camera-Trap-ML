"""Extract original and luminance-normalized tight-box views for the C14 correction."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

from c08_views import d, SHARD, BATCH
from c08_gap import probe
import c10_views as pad


def views(image, transform):
    rgb = image.convert("RGB")
    sample = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR)).astype(int)
    mono = float(np.mean(np.ptp(sample, axis=2) <= 6) >= .90)
    lum, cb, cr = rgb.convert("YCbCr").split()
    enhanced = Image.merge("YCbCr", (ImageOps.autocontrast(lum, cutoff=1), cb, cr)).convert("RGB")
    pair = (rgb, ImageOps.mirror(enhanced))
    return (*[transform(ImageOps.pad(im, (448,448), method=Image.Resampling.BILINEAR,
                                     color=(124,116,104))) for im in pair], mono)


class Detail(Dataset):
    def __init__(self, kit, rows):
        self.kit, self.rows = kit, rows
        self.transform = pad.PaddedCrops(kit, []).tensor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.kit / row["path"]
        if d.sha(path) != row["sha256"]:
            raise ValueError("Tight crop hash changed")
        with Image.open(path) as im:
            return views(im, self.transform)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("kit","c05","out"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    a=ap.parse_args()
    rows, cmap, _ = d.load_data(a.kit)
    model,rt = pad.load_backbone(a.kit,a.c05,a.device)
    bind=dict(dataset=d.sha(a.kit/"data/dataset.json"), class_map=cmap, weights=d.sha(a.c05),
              source=d.sha(__file__), runtime=rt)
    rec=a.out/"binding.json"
    if rec.exists() and d.read_json(rec)!=bind:
        raise ValueError("Use a fresh cache for changed input or runtime")
    d.write_json(rec,bind)
    for s,rs in rows.items():
        for start in range(0,len(rs),SHARD):
            chunk=rs[start:start+SHARD]
            ids=[r["crop_id"] for r in chunk]
            path=a.out/s/f"{start:06d}.npz"
            receipt=path.with_suffix(".json")
            if receipt.is_file():
                info=d.read_json(receipt)
                if info["crop_ids"]!=ids or info["sha256"]!=d.sha(path):
                    raise ValueError("Invalid detail shard")
                continue
            cls,raw,mono=[],[],[]
            for first,second,flag in DataLoader(Detail(a.kit,chunk),batch_size=BATCH):
                x,z=pad.encode(model,(first,second),a.device)
                cls.append(x); raw.append(z); mono.append(flag.numpy())
            probe.atomic_npz(path,cls=np.concatenate(cls),logits=np.concatenate(raw),mono=np.concatenate(mono))
            d.write_json(receipt,dict(crop_ids=ids,sha256=d.sha(path)))
            print(s,start+len(chunk),len(rs),flush=True)


if __name__=="__main__":
    main()
