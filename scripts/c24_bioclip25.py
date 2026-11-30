"""BioCLIP 2.5 Huge on the fixed eight-species SWG train/validation manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/c24/bioclip25"
FILE = "open_clip_model.safetensors"
REV = "6e3d04e3d6522012c88181085c5ae666e14c45cd"
DIGEST = "ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97"
SIZE = 3944517804
URL = f"https://huggingface.co/imageomics/bioclip-2.5-vith14/resolve/{REV}/"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download():
    weights = OUT / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    path = weights / FILE
    if path.is_file():
        if sha(path) != DIGEST:
            raise ValueError("Unexpected BioCLIP weights")
        return path
    config = weights / "open_clip_config.json"
    if not config.is_file():
        with urlopen(URL + config.name, timeout=30) as response:
            config.write_bytes(response.read())
    block = 16 * 1024 * 1024
    chunks = weights / "chunks"
    chunks.mkdir(exist_ok=True)
    seed = path.with_suffix(".safetensors.part")
    def fetch(start):
        end = min(start + block, SIZE)
        part = chunks / str(start)
        if part.exists() and part.stat().st_size == end - start:
            return part
        tmp = part.with_suffix(".tmp")
        if seed.exists() and end <= seed.stat().st_size:
            with seed.open("rb") as src:
                src.seek(start)
                tmp.write_bytes(src.read(end-start))
        else:
            for trial in range(5):
                try:
                    req = Request(URL + FILE + f"?chunk={start}", headers={"Range":f"bytes={start}-{end-1}"})
                    with urlopen(req, timeout=75) as src, tmp.open("wb") as out:
                        if src.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
                            raise ValueError("Server did not return requested byte range")
                        shutil.copyfileobj(src, out, length=1024*1024)
                    if tmp.stat().st_size == end-start:
                        break
                    raise IOError("Incomplete chunk")
                except (OSError, ValueError):
                    if trial == 4:
                        raise
                    time.sleep(2 ** trial)
        tmp.replace(part)
        return part
    starts = list(range(0, SIZE, block))
    with ThreadPoolExecutor(max_workers=12) as pool:
        parts = []
        for part in pool.map(fetch, starts):
            parts.append(part)
            if len(parts) % 16 == 0 or len(parts) == len(starts):
                print("checkpoint blocks", len(parts), "/", len(starts), flush=True)
    complete = weights / (FILE + ".verified")
    with complete.open("wb") as dest:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dest, length=1024*1024)
    if sha(complete) != DIGEST:
        raise ValueError("Official BioCLIP 2.5 Huge checksum mismatch")
    complete.replace(path)
    for part in parts:
        part.unlink()
    seed.unlink(missing_ok=True)
    return path


def manifests():
    from benchmark_c23_backbones import deer
    meta = deer.d.read_json(deer.PACK / "rows.json")
    support = deer.d.read_json(deer.DATA / "rows.json")
    kit = ROOT / "outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"
    known = {}
    for split in ("train", "val"):
        context = ROOT / "outputs/c12_20261122/context" / split
        wider = {r["crop_id"]: r for r in deer.d.read_json(context/"manifest.json")["rows"]}
        for line in (kit / "data" / (split + ".jsonl")).read_bytes().splitlines():
            r = json.loads(line)
            surrounding = wider[r["crop_id"]]
            known[r["crop_id"]] = [(kit/r["path"], r["sha256"]),
                                   (context/surrounding["file"], surrounding["sha256"])]
    for folder, rows in [(ROOT/"outputs/c15/data", None), (ROOT/"outputs/c16/extension", None),
                         (deer.DATA, support)]:
        for r in rows if rows is not None else deer.d.read_json(folder/"candidates.json"):
            known[r["crop_id"]] = [(folder/r["path"], r["sha256"]), (folder/r["context"], r["context_sha256"])]
    train = meta["train"] + meta["extra"] + support
    val = meta["val"]
    for key in ("crop_id", "image_id", "seq_id", "location"):
        if {r[key] for r in train} & {r[key] for r in val}:
            raise ValueError(f"Train/validation overlap in {key}")
    if len({r["crop_id"] for r in train+val}) != len(train)+len(val):
        raise ValueError("Duplicate crop IDs")
    return {"train": train, "val": val}, known


def get_visual(path):
    import open_clip
    import torch
    from open_clip.model import _build_vision_tower
    from safetensors import safe_open
    cfg = json.loads((path.parent/"open_clip_config.json").read_bytes())["model_cfg"]
    if cfg != open_clip.get_model_config("ViT-H-14"):
        raise ValueError("Downloaded architecture differs from ViT-H/14")
    with torch.device("meta"):
        model = _build_vision_tower(cfg["embed_dim"], cfg["vision_cfg"])
    # Load only the vision branch; the closed-set probe never invokes the text tower.
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        tensors = {key.removeprefix("visual."): weights.get_tensor(key).half()
                   for key in weights.keys() if key.startswith("visual.")}
    model.load_state_dict(tensors, strict=True, assign=True)
    return model.eval().requires_grad_(False).cuda()


def extract(split, rows, known, model, batch_size):
    import numpy as np
    import torch
    from PIL import Image
    from benchmark_c23_backbones import deer
    from c14_bio_views import to_input
    from torch.utils.data import DataLoader
    ids = [r["crop_id"] for r in rows]
    class Crops:
        def __len__(self):
            return len(ids)

        def __getitem__(self, idx):
            views = []
            for path, digest in known[ids[idx]]:
                if sha(path) != digest:
                    raise ValueError("Changed crop pixels: " + str(path))
                with Image.open(path) as image:
                    views.append(to_input(image))
            return torch.stack(views)
    dataset = Crops()
    parts = []
    for start in range(0, len(rows), 128):
        chunk = ids[start:start+128]
        file = OUT/"shards"/split/f"{start:06d}.npz"
        receipt = file.with_suffix(".json")
        binding = dict(ids=chunk, weights=DIGEST, preprocessing="bioclip2-project-padding224-mean-unit-views-v1",
                       pixels=[[p[1] for p in known[ident]] for ident in chunk])
        if receipt.is_file():
            old = json.loads(receipt.read_bytes())
            if old["binding"] != binding or old["sha256"] != sha(file):
                raise ValueError("Unexpected feature shard " + str(file))
        else:
            batches = DataLoader(torch.utils.data.Subset(dataset,range(start,start+len(chunk))),
                                 batch_size=batch_size)
            visual = []
            with torch.inference_mode():
                for pixels in batches:
                    x = pixels.flatten(0,1).to(device="cuda",dtype=torch.float16)
                    encoded = torch.nn.functional.normalize(model(x).float(),dim=1)
                    averaged = encoded.reshape(len(pixels), pixels.shape[1], -1).mean(dim=1)
                    visual.append(torch.nn.functional.normalize(averaged,dim=1).cpu().numpy())
            deer.probe.atomic_npz(file, ids=chunk, visual=np.concatenate(visual))
            deer.d.write_json(receipt, dict(sha256=sha(file),binding=binding))
        with np.load(file) as data:
            np.testing.assert_array_equal(data["ids"],chunk)
            parts.append(data["visual"])
        print(split, start+len(chunk), "/", len(rows), flush=True)
    features = np.concatenate(parts)
    np.testing.assert_allclose(np.linalg.norm(features,axis=1), 1., atol=2e-6)
    target = OUT/(split+".npz")
    deer.probe.atomic_npz(target, ids=ids, visual=features)
    target.with_suffix(".sha256").write_text(sha(target), encoding="ascii")
    return features


def checked_arrays(split, rows):
    import numpy as np
    path = OUT/(split + ".npz")
    if sha(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Bad {split} feature hash")
    with np.load(path) as arr:
        np.testing.assert_array_equal(arr["ids"], [r["crop_id"] for r in rows])
        return arr["visual"].astype(np.float64)


def evaluate(data):
    import numpy as np
    from benchmark_c23_backbones import deer, GRID, fit, SequenceGroups
    tm, vm = [deer.gap.ParentMetrics(data[s]) for s in ("train", "val")]
    if len(tm.ids) != 4721 or len(vm.ids) != 600:
        raise ValueError("Wrong parent populations")
    x = checked_arrays("train", data["train"])
    xval = checked_arrays("val", data["val"])
    folds_by_site = deer.d.read_json(deer.REPORT/"metrics.json")["sites"]
    folds = np.array([folds_by_site[r["location"]] for r in data["train"]])
    weights = 1/tm.n[tm.idx]
    cv, oofs = {}, {}
    for c in GRID:
        oof = np.full((len(x), 8), np.nan)
        for fold in range(5):
            held = (folds == fold)
            clf = fit(x[~held], tm.crop_y[~held], weights[~held], c)
            oof[held] = clf.predict_proba(x[held])
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete OOF")
        cv[c] = tm.get(oof)[0]["macro_f1"]
        oofs[c] = oof
    best = max(GRID, key=cv.get)
    clf = fit(x, tm.crop_y, weights, best)
    p = clf.predict_proba(xval)
    report = dict(model="Imageomics BioCLIP 2.5 Huge ViT-H/14", release="2026-02", revision=REV,
                  sha256=DIGEST, n_train=len(tm.ids), n_val=len(vm.ids), class_map=deer.d.read_json(deer.PACK/"pack.json")["class_map"],
                  train_crops=len(x), val_crops=len(p), train_manifest_sha256=sha(deer.PACK/"rows.json"),
                  support_manifest_sha256=sha(deer.DATA/"rows.json"),
                  probe="multinomial logistic regression, C selected on single-image macro-F1 in five holdout camera folds",
                  flip=False, pooling="average unit embeddings of the same tight and expanded crop views used for BioCLIP 2",
                  C=best, cv_single_macro_f1=cv, test_evaluated=False)
    archive = dict(C=best, coef=clf.coef_, intercept=clf.intercept_, image_ids=vm.ids, labels=vm.truth,
                   ids=[r["crop_id"] for r in data["val"]],
                   oof_train_scores=oofs[best], train_scores=clf.predict_proba(x), folds=folds,
                   train_ids=[r["crop_id"] for r in data["train"]])
    for mode, probs in (("single",p),("sequence",SequenceGroups(data["val"]).pool(p))):
        metrics, pred = vm.get(probs)
        report[mode] = metrics
        report[mode]["correct_per_class"] = np.bincount(vm.truth[pred==vm.truth],minlength=8).tolist()
        archive[mode+"_crop_scores"] = probs
        archive[mode+"_predicted"] = pred
    deer.probe.atomic_npz(OUT/"probe.npz", **archive)
    report["files"] = {name: sha(OUT/name) for name in ("train.npz","val.npz","probe.npz")}
    deer.d.write_json(ROOT/"reports/colab/C24/bioclip25.json",report)
    print("BioCLIP 2.5 Huge",report["sequence"],flush=True)


def temporal_probe(rows, batch_size):
    """Score the same projected animal region used for the DINOv2 temporal probe."""
    import numpy as np
    from scipy.special import softmax
    from benchmark_c23_backbones import deer, SequenceGroups
    peer_root = OUT.parent / "context"
    peer_path = peer_root / "val_crops.json"
    neighbors = json.loads(peer_path.read_bytes())
    ids = [r["crop_id"] for r in rows]
    positions = {ident:i for i,ident in enumerate(ids)}
    indices = np.array([positions[r["crop_id"]] for r in neighbors])
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate temporal peer for focal crop")
    sources = {r["crop_id"]:[(peer_root/r["path"], r["sha256"])] for r in neighbors}
    features = extract("val_peer",neighbors,sources,get_visual(download()),batch_size)
    with np.load(OUT/"probe.npz") as model:
        np.testing.assert_array_equal(model["ids"], ids)
        anchor = model["single_crop_scores"]
        prob = softmax(features.astype(float) @ model["coef"].T + model["intercept"],axis=1)
    available = np.zeros(len(rows),dtype=bool)
    available[indices] = True
    with np.load(peer_root / "val_evidence.npz") as reference:
        np.testing.assert_array_equal(reference["ids"], ids)
        np.testing.assert_array_equal(reference["available"], available)
    peer = np.zeros_like(anchor)
    peer[indices] = prob
    blend = anchor.copy()
    blend[indices] = .75*anchor[indices] + .25*prob
    grouped = SequenceGroups(rows).pool(blend)
    scores = deer.gap.ParentMetrics(rows)
    report = dict(model="BioCLIP 2.5 Huge", protocol="0.75 focal + 0.25 own peer where present, then within-burst pool",
                  fraction=.25, peers_sha256=sha(peer_path), probe_sha256=sha(OUT/"probe.npz"),
                  available_crops=len(neighbors), available_images=len({r["image_id"] for r in neighbors}),
                  test_evaluated=False)
    for name, values in (("single",blend),("sequence",grouped)):
        np.testing.assert_allclose(values.sum(1),1.,atol=1e-8)
        metrics,pred = scores.get(values)
        report[name] = dict(**metrics,
                            correct_per_class=np.bincount(scores.truth[pred==scores.truth],minlength=8).tolist())
    path = OUT/"temporal_probe.npz"
    deer.probe.atomic_npz(path, ids=ids, available=available, peer=peer, single_crop_scores=blend,
                          sequence_crop_scores=grouped)
    report["predictions_sha256"] = sha(path)
    deer.d.write_json(ROOT/"reports/colab/C24/bioclip25_context.json",report)
    print("With own temporal evidence", report["sequence"],flush=True)


def verify(rows):
    import numpy as np
    from scipy.special import softmax
    from benchmark_c23_backbones import deer, SequenceGroups
    report_folder = ROOT / "reports/colab/C24"
    report = json.loads((report_folder/"bioclip25.json").read_bytes())
    if report["sha256"] != DIGEST or sha(OUT/"weights"/FILE) != DIGEST or report["test_evaluated"]:
        raise ValueError("Checkpoint or evaluation split changed")
    for name, expected in report["files"].items():
        if sha(OUT/name) != expected:
            raise ValueError("Saved file changed " + name)
    tm, vm = (deer.gap.ParentMetrics(rows[s]) for s in ("train", "val"))
    with np.load(OUT/"probe.npz") as model:
        np.testing.assert_array_equal(model["train_ids"], [r["crop_id"] for r in rows["train"]])
        np.testing.assert_array_equal(model["ids"], [r["crop_id"] for r in rows["val"]])
        np.testing.assert_array_equal(model["image_ids"],vm.ids)
        np.testing.assert_array_equal(model["labels"],vm.truth)
        for split, key in (("train","train_scores"),("val","single_crop_scores")):
            p = softmax(checked_arrays(split,rows[split]) @ model["coef"].T + model["intercept"],axis=1)
            np.testing.assert_allclose(p,model[key],rtol=1e-10,atol=1e-12)
        chosen = max(report["cv_single_macro_f1"],key=report["cv_single_macro_f1"].get)
        np.testing.assert_allclose(float(chosen), float(model["C"]))
        np.testing.assert_allclose(tm.get(model["oof_train_scores"])[0]["macro_f1"],
                                   report["cv_single_macro_f1"][chosen],rtol=0,atol=1e-12)
        for mode, probs in (("single",p),("sequence",SequenceGroups(rows["val"]).pool(p))):
            metrics,pred = vm.get(probs)
            np.testing.assert_array_equal(pred,model[mode+"_predicted"])
            for k in metrics:
                np.testing.assert_allclose(metrics[k],report[mode][k],rtol=1e-10,atol=1e-12)
        if (OUT/"temporal_probe.npz").exists():
            temporal = json.loads((report_folder/"bioclip25_context.json").read_bytes())
            path = OUT/"temporal_probe.npz"
            if temporal["predictions_sha256"] != sha(path) or temporal["test_evaluated"]:
                raise ValueError("Changed temporal results")
            peer_rows = json.loads((OUT.parent/"context/val_crops.json").read_bytes())
            x = checked_arrays("val_peer",peer_rows)
            peer = softmax(x@model["coef"].T + model["intercept"],axis=1)
            with np.load(path) as data:
                np.testing.assert_array_equal(data["ids"],model["ids"])
                positions = {r:i for i,r in enumerate(model["ids"])}
                idx = [positions[r["crop_id"]] for r in peer_rows]
                blended = p.copy()
                blended[idx] = .75*p[idx] + .25*peer
                np.testing.assert_allclose(data["single_crop_scores"],blended,rtol=1e-10,atol=1e-12)
                grouped = SequenceGroups(rows["val"]).pool(blended)
                np.testing.assert_allclose(data["sequence_crop_scores"],grouped,rtol=1e-10,atol=1e-12)
                for mode, values in (("single",blended),("sequence",grouped)):
                    for k, value in vm.get(values)[0].items():
                        np.testing.assert_allclose(value,temporal[mode][k],rtol=1e-10,atol=1e-12)
    print("Verified model SHA, ordered features, probe predictions, OOF score and reported metrics.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download","encode","fit","temporal","verify","all"], default="all", nargs="?")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.action == "download":
        download()
        return
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2)
    rows, known = manifests()
    if args.action == "verify":
        with threadpool_limits(limits=3):
            verify(rows)
        return
    if args.action == "temporal":
        temporal_probe(rows["val"], args.batch_size)
        return
    if args.action in ("encode","all"):
        net = get_visual(download())
        for split in ("train","val"):
            extract(split,rows[split],known,net,args.batch_size)
        del net
        torch.cuda.empty_cache()
    if args.action in ("fit","all"):
        with threadpool_limits(limits=3):
            evaluate(rows)


if __name__ == "__main__":
    main()
