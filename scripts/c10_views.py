"""Extract two 320 px, aspect-preserving views for C10."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from c08_gap import d, mv, probe
from c08_views import BATCH, SHARD


class PaddedCrops(Dataset):
    def __init__(self, kit, rows):
        self.kit, self.rows = kit, rows
        self.tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32,scale=True),
                                  v2.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = self.kit/r["path"]
        if d.sha(path) != r["sha256"]:
            raise ValueError(f"Crop changed: {path}")
        with Image.open(path) as im:
            square = ImageOps.pad(im.convert("RGB"), (320,320), method=Image.Resampling.BILINEAR,
                                  color=(124,116,104), centering=(.5,.5))
            return self.tensor(square)


def load_backbone(kit, checkpoint, device):
    if d.sha(checkpoint) != mv.CHECKPOINT_SHA:
        raise ValueError("C10 requires the C05A checkpoint")
    ck = torch.load(checkpoint,map_location="cpu",weights_only=True)
    runtime = d.runtime(device, ck["config"])
    actual = d.binding(kit, ck["config"])
    if any(actual[k] != ck["binding"][k] for k in ("dataset_sha256","class_map_sha256","vendor_index_sha256","init_sha256")):
        raise ValueError("C05A and kit do not match")
    model = d.load_model(kit, ck["config"], device)
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False), runtime


@torch.inference_mode()
def encode(model, batches, device):
    feats, logits = [], []
    for batch in batches:
        f = model.backbone.forward_features(batch.to(device))["x_norm_clstoken"]
        feats.append(f.cpu().numpy())
        logits.append(model.head(f).cpu().numpy())
    return np.stack(feats,axis=1), np.stack(logits,axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit","checkpoint","out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a = p.parse_args()
    model, runtime = load_backbone(a.kit,a.checkpoint,a.device)
    rows, cmap, _ = d.load_data(a.kit)
    contract = dict(dataset=d.sha(a.kit/"data/dataset.json"), model=mv.CHECKPOINT_SHA, class_map=cmap,
                    source=d.sha(__file__), runtime=runtime, views="320px_centerpad_mean_rgb_and_flip", batch=BATCH)
    receipt = a.out/"binding.json"
    if receipt.exists() and d.read_json(receipt) != contract:
        raise ValueError("Use a fresh cache for a changed extraction contract")
    d.write_json(receipt, contract)
    for split, data in rows.items():
        for start in range(0,len(data),SHARD):
            part = data[start:start+SHARD]
            ids = [r["crop_id"] for r in part]
            path = a.out/split/f"{start:06d}.npz"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                record = d.read_json(receipt)
                if record["crop_ids"] != ids or d.sha(path) != record["sha256"]:
                    raise ValueError(f"Invalid shard {path}")
                continue
            feats, logits = [], []
            for batch in DataLoader(PaddedCrops(a.kit,part),batch_size=BATCH,shuffle=False):
                f,n = encode(model,(batch,batch.flip((-1,))),a.device)
                feats.append(f)
                logits.append(n)
            probe.atomic_npz(path, cls=np.concatenate(feats),logits=np.concatenate(logits))
            d.write_json(receipt, dict(crop_ids=ids, sha256=d.sha(path)))
            print(f"{split} {start+len(part)}/{len(data)}",flush=True)


if __name__ == "__main__":
    main()
