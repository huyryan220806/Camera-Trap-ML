"""Frozen 2025 DINOv3-S/16 linear probe for the locked eight-species C23 comparison."""
from pathlib import Path
import json
import sys
import warnings
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/c24/dinov3"
REPORT = ROOT / "reports/colab/C24/dinov3.json"
# The older C14 environment remains usable by every other model.
sys.path.insert(0, str(OUT / "packages"))

import numpy as np
from PIL import Image
from safetensors.torch import load_file
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import timm
import torch
from torch.utils.data import DataLoader, Dataset

from benchmark_c23_backbones import GRID, SequenceGroups, deer, fit
from c16_views import save, sha
from src.training.dino_probe import transform_for

MODEL = "vit_small_patch16_dinov3.lvd1689m"
REV = "3bf4720a82ec2066db88137180ff1f83a675cef0"
SHA = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
SOURCE = f"https://huggingface.co/timm/{MODEL}/resolve/{REV}/model.safetensors"
KIT = ROOT / "outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"


class Crops(Dataset):
    def __init__(self, rows, paths):
        self.rows = rows
        self.paths = paths
        self.transform = transform_for("dinov3_vits16")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, expected = self.paths[self.rows[i]["crop_id"]]
        if sha(path) != expected:
            raise ValueError(f"Crop hash mismatch: {path}")
        with Image.open(path) as im:
            return self.transform(im.convert("RGB"))


def get_rows():
    pack = deer.d.read_json(deer.PACK / "pack.json")
    if sha(deer.PACK / "rows.json") != pack["files"]["rows.json"]:
        raise ValueError("Pack digest mismatch")
    support = deer.d.read_json(deer.OUT / "support_features.json")
    if sha(deer.DATA / "rows.json") != support["rows"]:
        raise ValueError("Support crop manifest mismatch")
    data = deer.d.read_json(deer.PACK / "rows.json")
    support_rows = deer.d.read_json(deer.DATA / "rows.json")
    train = data["train"] + data["extra"] + support_rows
    valid = data["val"]
    for key in ("crop_id", "image_id", "seq_id", "location"):
        if {r[key] for r in train} & {r[key] for r in valid}:
            raise ValueError(f"Train-validation overlap in {key}")
    paths = {}

    def include(base, source):
        for r in source:
            pair = (base / r["path"], r["sha256"])
            if r["crop_id"] in paths and paths[r["crop_id"]][1] != pair[1]:
                raise ValueError(f"Inconsistent crop bytes for {r['crop_id']}")
            paths[r["crop_id"]] = pair

    for split in ("train", "val"):
        include(KIT, [json.loads(line) for line in (KIT / "data" / (split + ".jsonl")).read_bytes().splitlines()])
    for base in (ROOT / "outputs/c15/data", ROOT / "outputs/c16/extension"):
        include(base, deer.d.read_json(base / "candidates.json"))
    include(deer.DATA, support_rows)
    return train, valid, paths


@torch.inference_mode()
def encode(net, batch):
    """Unit-normalized CLS and mean patch tokens, averaged over original/flip views."""
    views = []
    for view in (batch, batch.flip((-1,))):
        tokens = net.forward_features(view)
        cls = tokens[:, 0].float()
        patch = tokens[:, net.num_prefix_tokens:].float().mean(1)
        views.append(torch.cat((torch.nn.functional.normalize(cls), torch.nn.functional.normalize(patch)), 1))
    return torch.nn.functional.normalize((views[0] + views[1]) / 2).cpu().numpy()


def features(split, rows, paths, net, device):
    ids = np.asarray([r["crop_id"] for r in rows])
    parts = []
    for start in range(0, len(rows), 256):
        path = OUT / "shards" / split / f"{start:05}.npz"
        digest = path.with_suffix(".sha256")
        group = rows[start:start + 256]
        crop_ids = ids[start:start + len(group)]
        hashes = [paths[k][1] for k in crop_ids]
        if not digest.exists():
            batches = []
            for image in DataLoader(Crops(group, paths), batch_size=8):
                batches.append(encode(net, image.to(device, dtype=next(net.parameters()).dtype)))
            save(path, ids=crop_ids, hashes=hashes, features=np.vstack(batches))
            digest.write_text(sha(path), encoding="ascii")
        if sha(path) != digest.read_text(encoding="ascii"):
            raise ValueError(f"Shard hash mismatch: {path}")
        with np.load(path) as state:
            np.testing.assert_array_equal(state["ids"], crop_ids)
            np.testing.assert_array_equal(state["hashes"], hashes)
            parts.append(state["features"])
        print(split, start + len(group), "/", len(rows), flush=True)
    matrix = np.vstack(parts)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, rtol=1e-5)
    save(OUT / (split + ".npz"), ids=ids, features=matrix)
    return np.ascontiguousarray(matrix, dtype=np.float64)


def run():
    if timm.__version__ != "1.0.26":
        raise ValueError("Install timm==1.0.26 in outputs/c24/dinov3/packages")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "model.safetensors"
    if not path.exists():
        tmp = path.with_suffix(".downloading")
        urlretrieve(SOURCE, tmp)
        if sha(tmp) != SHA:
            raise ValueError("Incomplete DINOv3 download")
        tmp.replace(path)
    if sha(path) != SHA:
        raise ValueError("Unexpected DINOv3 weights")
    train, valid, paths = get_rows()
    tm, vm = map(deer.gap.ParentMetrics, (train, valid))
    assert len(tm.ids) == 4721 and len(vm.ids) == 600 and len(valid) == 680
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.11)
    net = timm.create_model(MODEL, pretrained=False, num_classes=0)
    net.load_state_dict(load_file(str(path)), strict=True)
    net.eval().requires_grad_(False).to(device)
    if device == "cuda":
        net.half()
    binding = dict(model=MODEL, revision=REV, weight_sha256=SHA, script_sha256=sha(__file__),
                   timm=timm.__version__, torch=str(torch.__version__), device=device,
                   train_rows=sha(deer.PACK / "rows.json"), supplement=sha(deer.DATA / "rows.json"))
    receipt = OUT / "binding.json"
    if receipt.exists() and deer.d.read_json(receipt) != binding:
        raise ValueError("Incompatible feature cache")
    deer.d.write_json(receipt, binding)
    x = features("train", train, paths, net, device)
    v = features("val", valid, paths, net, device)
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    weights = 1 / tm.n[tm.idx]
    mapping = deer.d.read_json(deer.REPORT / "metrics.json")["sites"]
    folds = np.asarray([mapping[r["location"]] for r in train])
    cv, held_scores = {}, {}
    for c in GRID:
        out = np.full((len(train), 8), np.nan)
        for f in range(5):
            held = folds == f
            model = fit(x[~held], tm.crop_y[~held], weights[~held], c)
            out[held] = model.predict_proba(x[held])
        if not np.isfinite(out).all():
            raise ValueError("Incomplete OOF predictions")
        cv[c] = tm.get(out)[0]["macro_f1"]
        held_scores[c] = out
    chosen = max(GRID, key=cv.get)
    model = fit(x, tm.crop_y, weights, chosen)
    train_scores = model.predict_proba(x)
    val_scores = model.predict_proba(v)
    seq = SequenceGroups(valid)
    pooled = seq.pool(val_scores)
    scores_path = OUT / "scores.npz"
    save(scores_path, train_oof=held_scores[chosen], train_scores=train_scores, folds=folds,
         val_scores=val_scores, sequence_crop_scores=pooled, image_ids=vm.ids, labels=vm.truth,
         train_crop_ids=[r["crop_id"] for r in train], val_crop_ids=[r["crop_id"] for r in valid],
         coef=model.coef_, intercept=model.intercept_)
    with np.load(scores_path) as state:
        np.testing.assert_allclose(softmax(v @ state["coef"].T + state["intercept"], axis=1), state["val_scores"], atol=1e-12)
        np.testing.assert_allclose(state["val_scores"].sum(1), 1, atol=1e-12)
        np.testing.assert_allclose(seq.pool(state["val_scores"]), state["sequence_crop_scores"], atol=1e-12)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    totals = {}
    for key, probs in (("single", val_scores), ("sequence", pooled)):
        metrics, pred = vm.get(probs)
        totals[key] = dict(metrics, correct_by_class=np.bincount(vm.truth[pred == vm.truth], minlength=8).tolist())
    report = dict(**binding, model_source=SOURCE, year=2025, selection="max camera-held training single-image macro-F1, ties smaller C",
                  n_train=len(tm.ids), n_val=len(vm.ids), locations=len({r["location"] for r in valid}),
                  preprocessing="Verified crop RGB, bilinear 256px square, ImageNet normalization, horizontal flip, unit-normalized CLS and mean patch tokens",
                  C=chosen, cv=cv, checkpoint=sha(scores_path), feature_sha256={s: sha(OUT / (s + ".npz")) for s in ("train", "val")},
                  test_evaluated=False, **totals)
    deer.d.write_json(REPORT, report)
    print(chosen, totals, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    warnings.simplefilter("error", ConvergenceWarning)
    with threadpool_limits(limits=2):
        run()
