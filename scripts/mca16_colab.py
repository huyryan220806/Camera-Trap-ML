"""MCA-16 on Colab: Dussert-style multi-crop attention over frozen SpeciesNet embeddings, 16 SWG taxa.

Same block and recipe as dussert_mca_colab.py (1 pre-LN Transformer block, 8 heads, no positions,
zero-initialised residual outputs so epoch 0 == the independent SpeciesNet slice, AdamW lr 2e-6,
wd 0.01, image-balanced crop CE). The 16-class head is the frozen Google dense layer sliced to the
16 target taxa. Epoch chosen by validation macro-F1 (image level); test/osr never enter selection.
Sequence = crops sharing (location, seq_id) within the scored pool (train; val; test+osr pooled).

Outputs in --out: config.json, history.json, mca16_block.pt, metrics.json (val only),
mca16_outputs.npz: crop_ids, refined / refined_single (block outputs, 1280-d) and logits16 /
logits16_single for EVERY crop (train, val, test, osr), for the open-set scoring done locally.
  python mca16_colab.py --kit /content/mca16_kit --out /content/drive/MyDrive/.../run
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS, before torch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = Path(path).with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class MCA(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.head = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(weight)
            self.head.bias.copy_(bias)
        self.head.requires_grad_(False)
        d = weight.shape[1]
        self.block = nn.TransformerEncoderLayer(d, nhead=8, dim_feedforward=4 * d, dropout=0., activation="gelu",
                                                batch_first=True, norm_first=True, layer_norm_eps=1e-6)
        for p in (self.block.self_attn.out_proj.weight, self.block.self_attn.out_proj.bias,
                  self.block.linear2.weight, self.block.linear2.bias):
            nn.init.zeros_(p)

    def forward(self, x, pad):
        h = self.block(x, src_key_padding_mask=pad)
        return self.head(h), h


class Pool:
    """Crops of one scoring pool, grouped by (location, seq_id)."""
    def __init__(self, idx, rows, x):
        self.idx = np.asarray(idx)
        self.x = x[self.idx]
        self.y = torch.tensor([rows[i]["class_id"] for i in self.idx])
        img = Counter(rows[i]["image_id"] for i in self.idx)
        self.nimages = len(img)
        self.w = torch.tensor([1. / img[rows[i]["image_id"]] for i in self.idx])
        self.image = np.array([rows[i]["image_id"] for i in self.idx])
        groups = defaultdict(list)
        for j, i in enumerate(self.idx):
            groups[rows[i]["location"], rows[i]["seq_id"]].append(j)
        self.groups = list(groups.values())

    def batch(self, gids, device):
        ix = nn.utils.rnn.pad_sequence([torch.tensor(self.groups[g]) for g in gids], batch_first=True,
                                       padding_value=-1)
        pad = ix < 0
        return self.x[ix.clamp_min(0)].to(device), pad.to(device), ix[~pad]


@torch.inference_mode()
def infer(model, pool, device, batch, single=False):
    model.eval()
    logits = torch.empty(len(pool.idx), model.head.out_features)
    refined = torch.empty(len(pool.idx), model.head.in_features)
    for s in range(0, len(pool.groups), batch):
        x, pad, ids = pool.batch(range(s, min(s + batch, len(pool.groups))), device)
        if single:
            x = x[~pad].unsqueeze(1)
            pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=device)
        z, h = model(x, pad)
        logits[ids], refined[ids] = z[~pad].float().cpu(), h[~pad].float().cpu()
    return logits.numpy(), refined.numpy()


def image_macro_f1(pool, logits):
    """Mean crop probability per image, then macro-F1 over the 16 classes."""
    p = torch.softmax(torch.from_numpy(logits), 1).numpy()
    uniq, inv = np.unique(pool.image, return_inverse=True)
    s = np.zeros((len(uniq), p.shape[1]))
    np.add.at(s, inv, p)
    y = np.zeros(len(uniq), int)
    y[inv] = pool.y.numpy()
    pred = s.argmax(1)
    f1 = [2 * ((pred == c) & (y == c)).sum() / max(1, (pred == c).sum() + (y == c).sum()) for c in range(p.shape[1])]
    return float(np.mean(f1)), float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--batch", type=int, default=64, help="sequences per step")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Chọn GPU: Runtime → Change runtime type → L4 hoặc T4.")
    kit = json.loads((a.kit / "kit.json").read_bytes())
    for name, digest in kit["files"].items():
        if name != "kit.json" and sha(a.kit / name) != digest:
            raise ValueError(f"Kit file changed: {name}")
    rows = json.loads((a.kit / "rows.json").read_bytes())
    with np.load(a.kit / "embeddings.npz") as e:
        np.testing.assert_array_equal(e["crop_ids"], [r["crop_id"] for r in rows])
        x = torch.from_numpy(e["embedding"].astype(np.float32))
    with np.load(a.kit / "head.npz") as h:
        idx = h["idx16"]
        w16, b16 = torch.from_numpy(h["weight"][idx]), torch.from_numpy(h["bias"][idx])
    split = np.array([r["split"] for r in rows])
    for k in ("location", "seq_id", "image_id"):
        tr = {r[k] for r in rows if r["split"] == "train"}
        if tr & {r[k] for r in rows if r["split"] != "train"}:
            raise ValueError(f"train overlaps other splits in {k}")
    train = Pool(np.where(split == "train")[0], rows, x)
    val = Pool(np.where(split == "val")[0], rows, x)
    test = Pool(np.where(np.isin(split, ["test", "osr"]))[0], rows, x)

    config = dict(seed=43, lr=a.lr, weight_decay=.01, epochs=a.epochs, patience=a.patience, batch=a.batch,
                  kit_sha256={k: v for k, v in kit["files"].items()}, script_sha256=sha(Path(__file__)),
                  method="SpeciesNet 4.0.3a frozen + Dussert-style MCA (1 block, 8 heads), 16 SWG taxa")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "config.json").exists() and json.loads((a.out / "config.json").read_bytes()) != config:
        raise SystemExit("Cấu hình khác lần chạy trước trong thư mục này. Đổi RUN_ID.")
    write_json(a.out / "config.json", config)
    seed_all(43)
    dev = a.device
    model = MCA(w16, b16).to(dev)
    opt = torch.optim.AdamW(model.block.parameters(), lr=a.lr, weight_decay=.01)
    ckpt, best_path = a.out / "last.pt", a.out / "best.pt"
    history = []
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.block.load_state_dict(st["block"])
        opt.load_state_dict(st["opt"])
        history = st["history"]
        print("resumed after epoch", len(history), flush=True)
    if not history:  # epoch 0 = independent SpeciesNet slice (zero-initialised residuals)
        f1, acc = image_macro_f1(val, infer(model, val, dev, a.batch)[0])
        history.append(dict(epoch=0, val_macro_f1=f1, val_acc=acc))
        torch.save(dict(block=model.block.state_dict(), epoch=0), best_path)
        print(history[-1], flush=True)
    for epoch in range(len(history), a.epochs + 1):
        best_i = int(np.argmax([h["val_macro_f1"] for h in history]))
        if len(history) - 1 - best_i >= a.patience:
            break
        model.train()
        order = np.random.default_rng(43 + epoch).permutation(len(train.groups))
        total_ce = 0.
        for s in range(0, len(order), a.batch):
            g = order[s:s + a.batch]
            xb, pad, ids = train.batch(g, dev)
            opt.zero_grad(set_to_none=True)
            z, _ = model(xb, pad)
            ce = F.cross_entropy(z[~pad], train.y[ids].to(dev), reduction="none")
            tot = (ce * train.w[ids].to(dev)).sum()
            loss = tot / (len(g) * train.nimages / len(train.groups))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            opt.step()
            total_ce += tot.item()
        f1, acc = image_macro_f1(val, infer(model, val, dev, a.batch)[0])
        history.append(dict(epoch=epoch, train_ce=total_ce / train.nimages, val_macro_f1=f1, val_acc=acc))
        if f1 > max(h["val_macro_f1"] for h in history[:-1]) + 1e-9:
            torch.save(dict(block=model.block.state_dict(), epoch=epoch), best_path)
        torch.save(dict(block=model.block.state_dict(), opt=opt.state_dict(), history=history), ckpt)
        print(history[-1], flush=True)
    write_json(a.out / "history.json", history)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.block.load_state_dict(best["block"])
    torch.save(dict(config=config, block=best["block"], selected_epoch=best["epoch"]), a.out / "mca16_block.pt")
    n = len(rows)
    out = {k: np.zeros((n, d), np.float32) for k, d in
           (("logits16", 16), ("logits16_single", 16), ("refined", x.shape[1]), ("refined_single", x.shape[1]))}
    for pool in (train, val, test):
        for single, suffix in ((False, ""), (True, "_single")):
            z, h = infer(model, pool, dev, a.batch, single)
            out["logits16" + suffix][pool.idx], out["refined" + suffix][pool.idx] = z, h
    tmp = a.out / "mca16_outputs.writing.npz"
    np.savez(tmp, crop_ids=np.array([r["crop_id"] for r in rows]), **out)
    os.replace(tmp, a.out / "mca16_outputs.npz")
    f1, acc = image_macro_f1(val, out["logits16"][val.idx])
    f1s, accs = image_macro_f1(val, out["logits16_single"][val.idx])
    metrics = dict(selected_epoch=best["epoch"], val_mca_sequence=dict(macro_f1=f1, acc=acc),
                   val_mca_singleton=dict(macro_f1=f1s, acc=accs), val_epoch0=history[0],
                   device=torch.cuda.get_device_name(0) if dev == "cuda" else dev, test_evaluated=False,
                   outputs_sha256=sha(a.out / "mca16_outputs.npz"))
    write_json(a.out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    main()
