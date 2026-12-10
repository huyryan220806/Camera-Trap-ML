"""Predict one parent image from its animal crop(s) with the verified C05A weights."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__ in (None, "") and Path(__file__).with_name("colab_multiview.py").is_file():
    import colab_multiview as tta
else:
    from src.training import colab_dino_multiview as tta


def predict_parent(model, crop_paths, device):
    """Apply the same four transforms, average views per crop, and average crops per image."""
    if not crop_paths:
        raise ValueError("Provide at least one animal crop from the same photo.")
    rows = [{"path": str(path.resolve()), "sha256": tta.d.sha(path)} for path in crop_paths]
    scores = []
    model.eval()
    with torch.inference_mode():
        for size, flip in tta.VIEWS:
            dataset = tta.ViewDataset(".", rows, size, flip)
            batches = []
            for images in DataLoader(dataset, batch_size=16, shuffle=False):
                logits = model(images.to(device)).float().cpu().double()
                batches.append(logits.softmax(-1))
            scores.append(torch.cat(batches))
    return torch.stack(scores).mean(0).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--crop", type=Path, required=True, nargs="+", help="Crops of the same species in one photograph")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if tta.d.sha(args.checkpoint) != tta.CHECKPOINT_SHA:
        raise ValueError("Expected the verified C05A checkpoint.")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ck["config"]
    tta.d.runtime(args.device, config)
    bound = tta.d.binding(args.kit_root, config)
    for key in ("vendor_index_sha256", "class_map_sha256", "init_sha256"):
        if bound[key] != ck["binding"][key]:
            raise ValueError(f"Incompatible kit: {key}")
    model = tta.d.load_model(args.kit_root, config, args.device)
    model.load_state_dict(ck["model"], strict=True)
    scores = predict_parent(model, args.crop, args.device)
    top = scores.argsort(descending=True)[:3].tolist()
    result = {
        "method": "C05A_four_views",
        "crops": len(args.crop),
        "top3": [{"species": ck["class_map"][str(i)], "score": float(scores[i])} for i in top],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
