"""Cache frozen C05A features and native logits for the four fixed C07TTA views."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training import colab_dino_multiview as mv

d = mv.d
SHARD = 256
BATCH = 16


class FourViews(Dataset):
    def __init__(self, kit, rows):
        self.kit = kit
        self.rows = rows
        self.transforms = {size: mv.ViewDataset(kit, [], size, False).tf for size in (256, 384)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.kit / row["path"]
        if d.sha(path) != row["sha256"]:
            raise ValueError(f"Crop changed: {row['crop_id']}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return tuple(self.transforms[size](flipped if flip else rgb) for size, flip in mv.VIEWS)


def extract(kit, rows, output, model, device, workers):
    output.mkdir(parents=True, exist_ok=True)
    offset = 0
    for start in range(0, len(rows), SHARD):
        path = output / f"{start:06}.npz"
        receipt = path.with_suffix(".json")
        if not receipt.exists():
            break
        record = d.read_json(receipt)
        crop_ids = [r["crop_id"] for r in rows[start:start + SHARD]]
        if record["crop_ids"] != crop_ids or record["sha256"] != d.sha(path):
            raise ValueError(f"Invalid previous shard {path}")
        offset += len(crop_ids)
    if offset == len(rows):
        return
    loader = DataLoader(FourViews(kit, rows[offset:]), batch_size=BATCH, shuffle=False,
                        num_workers=workers, **({"prefetch_factor": 1} if workers else {}))
    pending_features, pending_logits = [], []
    with torch.inference_mode():
        for views in loader:
            features, logits = [], []
            for batch in views:
                cls = model.backbone.forward_features(batch.to(device))["x_norm_clstoken"]
                logits.append(model.head(cls).cpu().numpy())
                features.append(cls.cpu().numpy())
            pending_features.append(np.stack(features, axis=1))
            pending_logits.append(np.stack(logits, axis=1))
            n = sum(len(chunk) for chunk in pending_features)
            if n < SHARD and offset + n != len(rows):
                continue
            path = output / f"{offset:06}.npz"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, cls=np.concatenate(pending_features), logits=np.concatenate(pending_logits))
            os.replace(tmp, path)
            ids = [row["crop_id"] for row in rows[offset:offset+n]]
            d.write_json(path.with_suffix(".json"), {"crop_ids": ids, "sha256": d.sha(path)})
            offset += n
            pending_features.clear()
            pending_logits.clear()
            print(f"{output.name}: {offset}/{len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if d.sha(args.checkpoint) != mv.CHECKPOINT_SHA:
        raise ValueError("Expected C05A epoch 12")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rt = d.runtime(args.device, ck["config"])
    rows, cmap, _ = d.load_data(args.kit)
    bound = d.binding(args.kit, ck["config"])
    for key in ("dataset_sha256", "class_map_sha256", "vendor_index_sha256", "init_sha256"):
        if bound[key] != ck["binding"][key]:
            raise ValueError(f"Kit binding mismatch: {key}")
    contract = dict(dataset=bound["dataset_sha256"], model=mv.CHECKPOINT_SHA, views=list(map(list,mv.VIEWS)),
                    batch=BATCH, source=d.sha(__file__), multiview=d.sha(mv.__file__), base=d.sha(d.__file__),
                    class_map=cmap, runtime=rt, test_evaluated=False)
    receipt = args.out / "binding.json"
    if receipt.exists() and d.read_json(receipt) != contract:
        raise ValueError("Use a new cache for a different contract")
    d.write_json(receipt, contract)
    model = d.load_model(args.kit, ck["config"], args.device)
    model.load_state_dict(ck["model"], strict=True)
    model.requires_grad_(False).eval()
    for split in ("train", "val"):
        extract(args.kit, rows[split], args.out/split, model, args.device, args.workers)


if __name__ == "__main__":
    main()
