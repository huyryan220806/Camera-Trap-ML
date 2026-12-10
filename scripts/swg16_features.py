"""Crops and frozen features for SWG-16 (swg16_v1_1) and its open-set pool (swg16_osr_v1_1).

Phases (run in order, each resumable; research env outputs/c14_20261122/env):
  prepare     one lossless PNG per own-label box + 20 % context view (c12_context.view), rows.json
  speciesnet  Google SpeciesNet 4.0.3a: 1280-d pre-classifier embedding + FULL 2498-class logits
  dinov3      DINOv3-S/16 (C24 recipe): unit CLS ++ mean-patch, original/flip averaged, crop only
  bioclip     BioCLIP 2.5 ViT-H/14 visual (C24 recipe): crop and context views, unit mean
  verify      row counts, crop IDs, finite/unit checks, SHA-256 of every output -> features.json

Crop recipe = benchmark_test: RGB without EXIF transpose, integer box (comparison_data geometry,
min side 8), PNG. Crop ID = annotation ID. The split field is train/val/test, or 'osr' for unknowns.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/swg16_v1_1"
SETS = {"known": ("data/processed/swg16_v1_1", "data/interim/download_swg16_v1_1"),
        "osr": ("data/processed/swg16_osr_v1_1", "data/interim/download_swg16_osr_v1_1")}
SHARD = 512


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = Path(path).with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def box_xyxy(xywh, width, height, min_side=8):
    x, y, w, h = xywh
    b = [max(0, round(x)), max(0, round(y)), min(width, round(x + w)), min(height, round(y + h))]
    return b if b[2] - b[0] >= min_side and b[3] - b[1] >= min_side else None


def source_rows():
    """Manifest rows of both frozen sets, each checked against its provenance and download receipts."""
    out = []
    for name, (manifest_dir, state) in SETS.items():
        manifest = ROOT / manifest_dir / "manifest.jsonl"
        prov = json.loads((manifest.parent / "provenance.json").read_bytes())
        if sha(manifest) != prov["manifest_sha256"]:
            raise ValueError(f"Frozen manifest changed: {manifest}")
        receipts = {}
        for f in (ROOT / state / "records").glob("*.json"):
            r = json.loads(f.read_bytes())
            receipts[r["image_id"]] = r
        for line in manifest.read_bytes().splitlines():
            r = json.loads(line)
            rec = receipts.get(r["image_id"])
            if rec is None or rec["status"] != "valid" or rec["file_name"] != r["file_name"]:
                raise ValueError(f"No valid receipt for {r['image_id']}")
            r["set"], r["local_path"], r["source_sha256"] = name, rec["local_path"], rec["sha256"]
            out.append(r)
    if len({r["image_id"] for r in out}) != len(out):
        raise ValueError("Image in both sets")
    return out


def run_prepare(a):
    from PIL import Image
    from c12_context import view
    crops = OUT / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    rows, dropped = [], []
    images = source_rows()
    for n, r in enumerate(images, 1):
        src = ROOT / r["local_path"]
        if sha(src) != r["source_sha256"]:
            raise ValueError(f"Source image changed: {src}")
        own = [b for b in r["boxes"] if b["label"] == r["label"]]
        if not own:
            raise ValueError(f"No own-label box: {r['image_id']}")
        with Image.open(src) as im:
            if im.size != (r["width"], r["height"]):
                raise ValueError(f"Size differs from metadata: {src}")
            rgb = im.convert("RGB")  # dataset recipe: no EXIF transpose
            for b in own:
                xyxy = box_xyxy(b["bbox_xywh"], *rgb.size)
                if xyxy is None:
                    dropped.append({"crop_id": b["annotation_id"], "image_id": r["image_id"], "reason": "side<8"})
                    continue
                cid = b["annotation_id"]
                row = {"crop_id": cid, "image_id": r["image_id"], "set": r["set"],
                       "split": "osr" if r["set"] == "osr" else r["split"], "label": r["label"],
                       "class_id": r["class_id"], "osr_level": r.get("osr_level"), "seq_id": r["seq_id"],
                       "location": r["location"], "datetime": r["datetime"], "box": xyxy,
                       "boxes_in_image": len(own), "path": f"crops/{cid}.png", "context": f"crops/{cid}_ctx.png"}
                if not (OUT / row["path"]).is_file():
                    rgb.crop(tuple(xyxy)).save(OUT / row["path"])
                if not (OUT / row["context"]).is_file():
                    view(rgb, tuple(xyxy)).save(OUT / row["context"])
                row["sha256"], row["context_sha256"] = sha(OUT / row["path"]), sha(OUT / row["context"])
                rows.append(row)
        if n % 500 == 0:
            print(f"prepare {n}/{len(images)} images, {len(rows)} crops", flush=True)
    if len({r["crop_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated crop ID")
    order = {"train": 0, "val": 1, "test": 2, "osr": 3}
    rows.sort(key=lambda r: (order[r["split"]], r["class_id"], r["image_id"], r["crop_id"]))
    write_json(OUT / "rows.json", rows)
    google = OUT / "google"
    if not google.exists():
        google.mkdir()
        for f in (ROOT / "outputs/c25/kit/google").iterdir():
            os.link(f, google / f.name)
    counts = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    info = dict(images=len(images), crops=len(rows), dropped=dropped, crops_per_split=counts,
                rows_sha256=sha(OUT / "rows.json"),
                manifests={k: sha(ROOT / v[0] / "manifest.jsonl") for k, v in SETS.items()})
    write_json(OUT / "prepare.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "dropped"} | {"dropped": len(dropped)}, indent=1))


def load_rows():
    info = json.loads((OUT / "prepare.json").read_bytes())
    if sha(OUT / "rows.json") != info["rows_sha256"]:
        raise ValueError("rows.json changed since prepare")
    return json.loads((OUT / "rows.json").read_bytes())


def sharded(folder, rows, compute, binding):
    """Compute features shard by shard; a shard is reused only if its IDs and binding match."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = {}
    for start in range(0, len(rows), SHARD):
        group = rows[start:start + SHARD]
        ids = np.array([r["crop_id"] for r in group])
        path = folder / f"{start:06d}.npz"
        receipt = path.with_suffix(".json")
        bind = dict(binding, pixels=[[r["sha256"], r["context_sha256"]] for r in group])
        if receipt.is_file():
            old = json.loads(receipt.read_bytes())
            if old["binding"] != bind or old["sha256"] != sha(path):
                raise ValueError(f"Stale shard {path}; delete it to recompute")
        else:
            save(path, crop_ids=ids, **compute(group))
            write_json(receipt, dict(sha256=sha(path), binding=bind))
        with np.load(path, allow_pickle=False) as s:
            np.testing.assert_array_equal(s["crop_ids"], ids)
            for k in s.files:
                if k != "crop_ids":
                    parts.setdefault(k, []).append(s[k])
        print(f"{folder.name} {start + len(group)}/{len(rows)}", flush=True)
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    for k, v in arrays.items():
        if not np.isfinite(v).all():
            raise ValueError(f"Non-finite {k}")
    target = OUT / "features" / f"{folder.name}.npz"
    save(target, crop_ids=np.array([r["crop_id"] for r in rows]), **arrays)
    target.with_suffix(".sha256").write_text(sha(target), encoding="ascii")
    return arrays


def speciesnet_input(im):
    """Google always_crop path, identical to speciesnet_swg_colab.Crops without augmentation."""
    import torch
    import torchvision.transforms.functional as F
    x = F.convert_image_dtype(F.pil_to_tensor(im), torch.float32)
    x = F.resize(x, [480, 480], antialias=False)
    x = F.convert_image_dtype(F.convert_image_dtype(x, torch.uint8), torch.float32)
    return x.permute(1, 2, 0).contiguous()


def dinov3_input(im):
    from src.training.dino_probe import transform_for
    return transform_for("dinov3_vits16")(im)


def bioclip_input(im):
    from c14_bio_views import to_input
    return to_input(im)


class CheckedCrops:
    """Module-level so Windows DataLoader workers can pickle it; re-hashes every crop it reads."""
    def __init__(self, rows, transform, key="path", sha_key="sha256"):
        self.items = [(r[key], r[sha_key]) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        rel, digest = self.items[i]
        path = OUT / rel
        if sha(path) != digest:
            raise ValueError(f"Crop pixels changed: {path}")
        with Image.open(path) as im:
            return self.transform(im.convert("RGB"))


def checked_loader(rows, transform, batch, workers, key="path", sha_key="sha256"):
    import torch
    return torch.utils.data.DataLoader(CheckedCrops(rows, transform, key, sha_key), batch_size=batch,
                                       num_workers=workers, persistent_workers=False)


def run_speciesnet(a):
    sys.path.insert(0, str(ROOT / "outputs/speciesnet_colab_deps"))  # vendored onnx2torch
    import torch
    import speciesnet_swg_colab as swg
    rows = load_rows()
    net, _ = swg.model(OUT, False, "cuda")
    w = net.initializers.onnx_initializer_135.detach()
    b = net.initializers.onnx_initializer_136.detach()
    if w.shape != (1280, 2498):
        raise ValueError("Unexpected SpeciesNet head")
    dense = net.get_submodule("SpeciesNet/dense/MatMul")
    captured = []
    dense.register_forward_pre_hook(lambda m, inp: captured.append(inp[0].detach()))

    @torch.inference_mode()
    def compute(group):
        emb, logit = [], []
        for x in checked_loader(group, speciesnet_input, 8, a.workers):
            captured.clear()
            out = net(x.to("cuda")).float()
            e = captured.pop().reshape(len(x), -1).float()
            torch.testing.assert_close(e @ w.float() + b.float(), out, atol=1e-3, rtol=1e-4)
            emb.append(e.cpu().numpy())
            logit.append(out.cpu().numpy())
        return dict(embedding=np.concatenate(emb), logits=np.concatenate(logit))

    binding = dict(model="speciesnet-4.0.3a-always_crop", weights=swg.MODEL_SHA, labels=swg.LABEL_SHA,
                   preprocessing="rgb-resize480-noantialias-uint8")
    sharded(OUT / "shards/speciesnet", rows, compute, binding)
    labels = OUT / "google" / json.loads((OUT / "google/info.json").read_bytes())["classifier_labels"]
    (OUT / "features/speciesnet_labels.txt").write_bytes(labels.read_bytes())


def run_dinov3(a):
    sys.path.insert(0, str(ROOT / "outputs/c24/dinov3/packages"))
    import timm
    import torch
    from safetensors.torch import load_file
    model, digest = "vit_small_patch16_dinov3.lvd1689m", "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
    path = ROOT / "outputs/c24/dinov3/model.safetensors"
    if timm.__version__ != "1.0.26" or sha(path) != digest:
        raise ValueError("DINOv3 environment or weights differ from C24")
    net = timm.create_model(model, pretrained=False, num_classes=0)
    net.load_state_dict(load_file(str(path)), strict=True)
    net.eval().requires_grad_(False).to("cuda").half()
    rows = load_rows()

    @torch.inference_mode()
    def compute(group):
        out = []
        for x in checked_loader(group, dinov3_input, 16, a.workers):
            x = x.to("cuda", dtype=torch.float16)
            views = []
            for v in (x, x.flip((-1,))):
                t = net.forward_features(v)
                cls, patch = t[:, 0].float(), t[:, net.num_prefix_tokens:].float().mean(1)
                views.append(torch.cat((F_norm(cls), F_norm(patch)), 1))
            out.append(F_norm((views[0] + views[1]) / 2).cpu().numpy())
        return dict(features=np.concatenate(out))

    def F_norm(t):
        return torch.nn.functional.normalize(t)

    sharded(OUT / "shards/dinov3", rows, compute,
            dict(model=model, weights=digest, preprocessing="dinov3-resize256-cls+meanpatch-flip-unit"))


def run_bioclip(a):
    import torch
    from c24_bioclip25 import DIGEST, get_visual
    path = ROOT / "outputs/c24/bioclip25/weights/open_clip_model.safetensors"
    if a.check_weights and sha(path) != DIGEST:
        raise ValueError("BioCLIP weights differ")
    model = get_visual(path)
    rows = load_rows()

    @torch.inference_mode()
    def compute(group):
        out = {"crop": [], "context": [], "features": []}
        loaders = [checked_loader(group, bioclip_input, 16, a.workers),
                   checked_loader(group, bioclip_input, 16, a.workers, "context", "context_sha256")]
        for crop, ctx in zip(*loaders):
            enc = [torch.nn.functional.normalize(model(v.to("cuda", torch.float16)).float(), dim=1)
                   for v in (crop, ctx)]
            out["crop"].append(enc[0].cpu().numpy())
            out["context"].append(enc[1].cpu().numpy())
            out["features"].append(torch.nn.functional.normalize((enc[0] + enc[1]) / 2, dim=1).cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}

    binding = dict(model="bioclip-2.5-vith14", weights=DIGEST,
                   preprocessing="bioclip2-project-padding224-mean-unit-views-v1")
    sharded(OUT / "shards/bioclip", rows, compute, binding)


def run_verify(a):
    rows = load_rows()
    ids = np.array([r["crop_id"] for r in rows])
    expect = {"speciesnet": {"embedding": 1280, "logits": 2498}, "dinov3": {"features": 768},
              "bioclip": {"features": 1024, "crop": 1024, "context": 1024}}
    report = {"rows": len(rows), "rows_sha256": sha(OUT / "rows.json"), "files": {}}
    for name, keys in expect.items():
        path = OUT / "features" / f"{name}.npz"
        if sha(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError(f"Hash mismatch {path}")
        with np.load(path) as s:
            np.testing.assert_array_equal(s["crop_ids"], ids)
            for k, dim in keys.items():
                if s[k].shape != (len(rows), dim):
                    raise ValueError(f"{name}.{k} shape {s[k].shape}")
                if name != "speciesnet":
                    np.testing.assert_allclose(np.linalg.norm(s[k], axis=1), 1, atol=1e-4)
        report["files"][name] = sha(path)
    write_json(OUT / "features.json", report)
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["prepare", "speciesnet", "dinov3", "bioclip", "verify"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check-weights", action="store_true", help="re-hash the 3.9 GB BioCLIP file")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    globals()["run_" + a.phase](a)


if __name__ == "__main__":
    main()
