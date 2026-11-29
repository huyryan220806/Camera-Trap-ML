"""C25 on one image and its animal boxes: (1-w) * C24 core + w * session 03, w from the locked file.

C24 core (team heads)  : DINOv2-L/14, BioCLIP 2.5 Huge (crop + context view), DINOv3-S/16 encoders,
                         kernel + three linear heads, frozen log-pooling weights of C24.
03 (Google + team)     : Google SpeciesNet v4.0.3a encoder and its 8-class classifier slice (frozen),
                         plus the team's Multi-Crop Attention block (mca_adapter.pt).
Context in this CLI    : MCA attends over the boxes of this image; the C24 sequence rule needs other
                         images of the burst and is therefore only applied in batch evaluation
                         (scripts/c25_fusion.py). Prints top-3 per box and for the image, plus timings.

  python scripts/predict_c25.py --image <jpg> --box X1 Y1 X2 Y2 [--box ...] [--root <project>]
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def core_scores(folder, rows, timing):
    import numpy as np
    from safetensors.torch import load_file
    from PIL import Image
    import torch
    from torch.utils.data import DataLoader
    import predict_c24 as p24
    v2, v3, bio25, c15, deer = p24.v2, p24.v3, p24.bio25, p24.c15_features, p24.deer
    unit = deer.c16_train.unit
    device = "cuda"
    t = time.perf_counter()
    path = ROOT / "outputs/c16/weights/model.safetensors"
    if v2.sha(path) != v2.WEIGHT_SHA:
        raise ValueError("Wrong DINOv2 weights")
    net = v3.timm.create_model(v2.MODEL, pretrained=False, num_classes=0, dynamic_img_size=True)
    net.load_state_dict(load_file(str(path)))
    net = net.eval().requires_grad_(False).to(device).half()
    dino = v2.extract(net, DataLoader(v2.Crops(folder, rows), batch_size=4), device)
    x = {k: unit(dino[k].astype(float)) for k in ("cls", "patch")}
    features = {"dino2": unit(np.column_stack([unit(x[k].astype(np.float32)) for k in ("cls", "patch")]))}
    del net
    torch.cuda.empty_cache()
    timing["DINOv2-L/14 s"] = time.perf_counter() - t
    t = time.perf_counter()
    net = bio25.get_visual(bio25.download())
    chunks = []
    for row in rows:
        with Image.open(folder / row["path"]) as image, Image.open(folder / row["context"]) as ctx:
            batch = torch.stack([c15.bio.to_input(im) for im in (image, ctx)]).to(device, torch.float16)
        emb = torch.nn.functional.normalize(net(batch).float(), dim=1).mean(0, keepdim=True)
        chunks.append(torch.nn.functional.normalize(emb, dim=1).cpu().numpy())
    features["bio25"] = np.vstack(chunks)
    del net
    torch.cuda.empty_cache()
    timing["BioCLIP 2.5 Huge s"] = time.perf_counter() - t
    t = time.perf_counter()
    ck = v3.OUT / "model.safetensors"
    if v3.sha(ck) != v3.SHA:
        raise ValueError("Wrong DINOv3 weights")
    net = v3.timm.create_model(v3.MODEL, pretrained=False, num_classes=0)
    net.load_state_dict(load_file(str(ck)))
    net = net.eval().requires_grad_(False).to(device).half()
    paths = {r["crop_id"]: (folder / r["path"], r["sha256"]) for r in rows}
    features["dino3"] = np.vstack([v3.encode(net, b.to(device, torch.float16))
                                   for b in DataLoader(v3.Crops(rows, paths), batch_size=4)])
    del net
    torch.cuda.empty_cache()
    timing["DINOv3-S/16 s"] = time.perf_counter() - t
    # Same heads and pooling as predict_c24.predict_features, without the C23 anchor.
    freeze = deer.d.read_json(p24.OUT / "fusion_full/head.json")
    if p24.deployment_files("full") != freeze["deployment_files"]:
        raise ValueError("Saved C24 head or supporting checkpoint changed")
    recipe = deer.d.read_json(p24.OUT / "kernel_2026/selection.json")["chosen"]["features"]
    with np.load(p24.OUT / "kernel_2026/head.npz") as h:
        kernel = p24.mix({k: p24.gram(features[k], h[k]) for k in recipe}, recipe)
        kp = p24.softmax(p24.ridge_predict(kernel, h["alpha"], h["bias"]) / h["temperature"], axis=1)
    heads = {"kernel": kp, "DINOv2": p24.linear(features["dino2"], p24.c23.OUT / "benchmark/probe_0.npz"),
             "DINOv3": p24.linear(features["dino3"], p24.OUT / "dinov3/scores.npz"),
             "BioCLIP2.5": p24.linear(features["bio25"], p24.OUT / "bioclip25/probe.npz")}
    return p24.fuse(np.stack([heads[k] for k in freeze["branches"]], axis=1), np.array(freeze["coefficients"]))


def mca_scores(folder, rows, timing):
    import torch
    import dussert_mca_colab as mca
    swg = mca.swg
    t = time.perf_counter()
    kit = ROOT / "outputs/c25/kit"
    net, indices = swg.model(kit, False, "cuda")
    head = mca.fixed_head(net, indices)
    srows = [dict(r, class_id=0, image_id="query", location="query", seq_id="query") for r in rows]
    x = mca.memory_bank(net, head, indices, folder, folder / "speciesnet", srows, 8, "cuda", 0)
    del net
    state = torch.load(ROOT / "outputs/c25/model/mca_adapter.pt", map_location="cpu", weights_only=True)
    model = mca.MultiCropAttention(head).to("cuda")
    model.block.load_state_dict(state["block"])
    probs = mca.infer(model, mca.Sequences(srows, x), "cuda", 64)
    timing["SpeciesNet + MCA s"] = time.perf_counter() - t
    return probs


def main():
    global ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--box", type=int, nargs=4, action="append", required=True, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--root", type=Path, default=ROOT, help="Project root with outputs/ (default: repo root)")
    a = p.parse_args()
    ROOT = a.root.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from c25_fusion import require_runners
    require_runners(ROOT, ["scripts/predict_c24.py"] + ["scripts/dussert_mca_colab.py", "scripts/speciesnet_swg_colab.py", "outputs/speciesnet_colab_deps"] + ["outputs/c25/kit/class_map.json",
                           "outputs/c25/model/locked_config.json", "outputs/c25/model/mca_adapter.pt"])
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "outputs/speciesnet_colab_deps")]
    import numpy as np
    from PIL import Image
    import predict_c24 as p24
    lock = json.loads((ROOT / "outputs/c25/model/locked_config.json").read_bytes())
    w = lock["w"]
    with Image.open(a.image) as im:
        image = im.convert("RGB")
    if any(not (0 <= l < r <= image.width and 0 <= t < b <= image.height) for l, t, r, b in a.box):
        p.error("Every box must be inside the image in original pixel coordinates")
    timing = {}
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows, _ = p24.prepare(folder, image, a.box, None)
        core = core_scores(folder, rows, timing)
        mca = mca_scores(folder, rows, timing)
    timing["total s (incl. model loading)"] = time.perf_counter() - start
    cmap = json.loads((p24.OUT / "fusion_full/head.json").read_bytes())["class_map"]
    if cmap != json.loads((ROOT / "outputs/c25/kit/class_map.json").read_bytes()):
        raise ValueError("C24 and SpeciesNet kit class orders differ; refusing to mix their scores")
    assert core.shape == mca.shape == (len(a.box), 8)
    scores = (1 - w) * core + w * mca

    def top(v):
        return [dict(species=cmap[str(i)], score=round(float(v[i]), 4)) for i in np.argsort(-v)[:3]]
    print(json.dumps(dict(image=str(a.image), model="C25", w=w, top3=top(scores.mean(0)),
                          boxes=[dict(xyxy=b, top3=top(s), c24_core=top(c)[:1], session03=top(m)[:1])
                                 for b, s, c, m in zip(a.box, scores, core, mca)],
                          timing={k: round(v, 2) for k, v in timing.items()}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
