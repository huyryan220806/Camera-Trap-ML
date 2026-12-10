"""Use a fitted C08 head with its matching C05A backbone, or replay validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from c08_views import FourViews, BATCH, mv

d = mv.d


def inference(model, head, loader, device):
    logits_weight = torch.from_numpy(head["theta"][:-8].reshape(384,8)).to(device)
    bias = torch.from_numpy(head["theta"][-8:]).to(device)
    mean = torch.from_numpy(head["mean"]).to(device)
    std = torch.from_numpy(head["std"]).to(device)
    temperature = float(head["temperature"])
    result, only_new = [], []
    with torch.inference_mode():
        for views in loader:
            native_scores, new_scores = [], []
            for images in views:
                cls = model.backbone.forward_features(images.to(device))["x_norm_clstoken"]
                native_scores.append(model.head(cls).double().softmax(-1))
                logits = ((cls.double() - mean) / std) @ logits_weight + bias
                new_scores.append((logits / temperature).softmax(-1))
            native = torch.stack(native_scores).mean(0)
            new = torch.stack(new_scores).mean(0)
            result.append(((native + new) / 2).cpu())
            only_new.append(new.cpu())
    return {"C08": torch.cat(result), "C08_head": torch.cat(only_new)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Folder containing head.npz and fit.json")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--method", choices=("C08","C08_head"), default="C08",
                        help="Choose the 50/50 blend or only the new head for --crop.")
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--crop", nargs="+", type=Path, help="Crop(s) of the same species in one photograph")
    choices.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    receipt = d.read_json(args.out/"fit.json")
    contract = receipt["binding"]["features"]
    if (d.sha(args.checkpoint) != contract["model"] or contract["model"] != mv.CHECKPOINT_SHA or
            d.sha(args.out/"head.npz") != receipt["head_sha256"] or contract["views"] != list(map(list,mv.VIEWS))):
        raise ValueError("Head, backbone or view mismatch")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    runtime = d.runtime(args.device, ck["config"])
    b = d.binding(args.kit, ck["config"])
    if b["dataset_sha256"] != contract["dataset"] or ck["class_map"] != contract["class_map"]:
        raise ValueError("Kit mismatch")
    model = d.load_model(args.kit, ck["config"], args.device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False)
    if args.replay:
        rows = d.load_data(args.kit)[0]["val"]
    else:
        rows = [{"path": str(p.resolve()), "sha256": d.sha(p), "crop_id":p.name} for p in args.crop]
    loader = DataLoader(FourViews(args.kit, rows), batch_size=BATCH, shuffle=False)
    with np.load(args.out/"head.npz", allow_pickle=False) as head:
        results = inference(model, head, loader, args.device)
    if args.crop:
        scores = results[args.method].mean(0)
        top = scores.argsort(descending=True)[:3].tolist()
        print(json.dumps([{"species": ck["class_map"][str(i)], "score": float(scores[i])} for i in top]))
        return
    report = {}
    for method,scores in results.items():
        reference = d.read_json(args.out/(method+"_validation.json"))
        actual = d.metrics_from_logits(scores.log(), rows, ck["class_map"])
        ref_scores = torch.tensor([r["scores"] for r in reference["predictions"]], dtype=torch.float64)
        new_scores = torch.tensor([r["scores"] for r in actual["predictions"]], dtype=torch.float64)
        delta = (ref_scores - new_scores).abs().max().item()
        if (actual["crop_ids"] != reference["crop_ids"] or delta > 1e-5 or
                not all((a["image_id"],a["predicted_class"]) == (b["image_id"],b["predicted_class"])
                        for a,b in zip(actual["predictions"], reference["predictions"], strict=True)) or
                any(abs(actual["metrics"][k]-v)>1e-6 for k,v in reference["metrics"].items())):
            raise ValueError(f"{method} replay failed; max score delta {delta}")
        report[method] = {"metrics":actual["metrics"], "max_parent_score_delta":delta}
    d.write_json(args.out/"replay.json", {"status":"PASS","methods":report,"runtime":runtime,
                 "head_sha256":receipt["head_sha256"],"test_evaluated":False})
    print(json.dumps(report))


if __name__ == "__main__":
    main()
