"""Cache the two C06A views used by C11, with ordered crop receipts."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from c08_gap import d, mv, probe
from c08_views import BATCH, SHARD
from c10_views import PaddedCrops

C06_SHA = "6b7ba4d12f4374bd5ef331b2d278ba1cc71b25581a5382b1d417f5e354013dd0"


class AuxiliaryViews(Dataset):
    def __init__(self, kit, rows):
        self.kit, self.rows = kit, rows
        self.square = mv.ViewDataset(kit, rows, 384, False).tf
        self.tensor = PaddedCrops(kit, rows).tensor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.kit / row["path"]
        if d.sha(path) != row["sha256"]:
            raise ValueError(f"Crop changed: {path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            padded = ImageOps.pad(rgb, (448,448), method=Image.Resampling.BILINEAR, color=(124,116,104))
            return self.square(rgb), self.tensor(padded)


def load(kit, checkpoint, device):
    if d.sha(checkpoint) != C06_SHA:
        raise ValueError("Expected the C06A one-block checkpoint")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    runtime = d.runtime(device, ck["config"])
    contract = d.binding(kit, ck["config"])
    if any(contract[k] != ck["binding"][k] for k in ("dataset_sha256","init_sha256","vendor_index_sha256","class_map_sha256")):
        raise ValueError("Mismatched C06A kit")
    model = d.load_model(kit, ck["config"], device)
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False), runtime


@torch.inference_mode()
def encode(model, views, device):
    features, native = [], []
    for view in views:
        parts = model.backbone.forward_features(view.to(device))
        cls = parts["x_norm_clstoken"]
        patch = parts["x_norm_patchtokens"].mean(1)
        features.append(torch.cat((cls,patch),dim=1).cpu().numpy())
        native.append(model.head(cls).cpu().numpy())
    return np.stack(features,1), np.stack(native,1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("kit","checkpoint","out"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a = ap.parse_args()
    model, rt = load(a.kit,a.checkpoint,a.device)
    rows,cmap,_ = d.load_data(a.kit)
    contract = dict(model=C06_SHA,dataset=d.sha(a.kit/"data/dataset.json"),class_map=cmap,
                    views=["square384","pad448"],source=d.sha(__file__),runtime=rt,batch=BATCH)
    receipt = a.out/"binding.json"
    if receipt.exists() and d.read_json(receipt)!=contract:
        raise ValueError("Use a fresh output directory for this runtime")
    d.write_json(receipt,contract)
    for split, data in rows.items():
        for start in range(0,len(data),SHARD):
            chunk = data[start:start+SHARD]
            ids = [r["crop_id"] for r in chunk]
            path = a.out/split/f"{start:06d}.npz"
            meta = path.with_suffix(".json")
            if meta.exists():
                saved = d.read_json(meta)
                if saved["crop_ids"]!=ids or saved["sha256"]!=d.sha(path):
                    raise ValueError(f"Shard changed: {path}")
                continue
            features, logits = [], []
            for views in DataLoader(AuxiliaryViews(a.kit,chunk),batch_size=BATCH,shuffle=False):
                f,z = encode(model,views,a.device)
                features.append(f)
                logits.append(z)
            probe.atomic_npz(path,cls=np.concatenate(features),logits=np.concatenate(logits))
            d.write_json(meta,dict(crop_ids=ids,sha256=d.sha(path)))
            print(f"{split} {start+len(chunk)}/{len(data)}",flush=True)


if __name__=="__main__":
    main()
