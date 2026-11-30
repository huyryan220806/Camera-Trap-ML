"""C26 · session 03 (SpeciesNet + Multi-Crop Attention) that also attends to nearby-frame crops.

For every focal crop, C24 prepared one crop of the nearest frame of the same camera and sequence
(<= 10 s, box re-projected from the focal frame, expanded 25 %, no neighbour labels or boxes;
outputs/c24/context). C26 appends those crops as extra *context tokens* to the attention group
(location, seq_id). Only focal crops are predicted and enter the loss; neighbour tokens are keys and
values only. Without neighbour tokens the model is exactly session 03's architecture and init
(zero-initialised residual branches -> starts at the Google classifier).

Phases (resumable, every stage keeps ``*_last.pt``):
  oof     nested camera folds as in C25: epoch on inner holdout (k+1)%5, refit on folds != k,
          score fold k. Train only.
  lock    compares C26 with the C25 camera-held 03 scores on train; writes locked_config.json.
  deploy  03 protocol on train only: epoch on fold 0 (fit folds 1-4), refit on all 4,721 images.
  evaluate  refuses without the lock; scores the 600 validation images once, gap, bootstrap.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROWS_SHA = "27f26baf1e3f517e4ae6108e6114cbd06f1155d038afb371e2dfc30a2d5cf7bc"
TARGET_F1, TARGET_CE = 0.9699662996756747, 0.1466346167


def sha(path):
    with open(path, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def env(root):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from c25_fusion import require_runners
    require_runners(root, ["scripts/dussert_mca_colab.py", "scripts/speciesnet_swg_colab.py", "outputs/speciesnet_colab_deps"] + ["outputs/c24/context", "outputs/c25/kit/rows.json"])
    sys.path[:0] = [str(root / "scripts"), str(root / "outputs/speciesnet_colab_deps"),
                    str(Path(__file__).resolve().parent)]
    import torch
    import dussert_mca_colab as mca
    return torch, mca


class Groups:
    """Focal crops 0..n-1 plus neighbour tokens n..n+m-1, grouped by (location, seq_id)."""

    def __init__(self, rows, x, peer_x, has_peer, use_peers=True, seq=True):
        import torch
        n = len(rows)
        self.rows, self.n = rows, n
        self.y = torch.tensor([r["class_id"] for r in rows])
        counts = Counter(r["image_id"] for r in rows)
        self.nimages = len(counts)
        self.weights = torch.tensor([1. / counts[r["image_id"]] for r in rows])
        peer_index = np.full(n, -1)
        if use_peers:
            peer_index[has_peer] = n + np.arange(has_peer.sum())
            self.x = torch.cat([x, peer_x[has_peer]])
        else:
            self.x = x
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            key = (r["location"], r["seq_id"]) if seq else i
            groups[key].append(i)
            if peer_index[i] >= 0:
                groups[key].append(int(peer_index[i]))
        self.groups = list(groups.values())
        self.focal_groups = np.array([sum(t < n for t in g) for g in self.groups])

    def batch(self, group_ids, device):
        import torch
        from torch import nn
        ix = nn.utils.rnn.pad_sequence([torch.tensor(self.groups[i]) for i in group_ids], batch_first=True, padding_value=-1)
        pad = ix < 0
        focal = (ix >= 0) & (ix < self.n)
        return self.x[ix.clamp_min(0)].to(device), pad.to(device), focal.to(device), ix[focal]


def infer(model, data, device, batch):
    import torch
    model.eval()
    probs = torch.empty(data.n, 8)
    with torch.inference_mode():
        for s in range(0, len(data.groups), batch):
            x, pad, focal, ids = data.batch(range(s, min(s + batch, len(data.groups))), device)
            probs[ids] = model(x, pad)[focal].softmax(-1).cpu()
    return probs.numpy()


def stage(torch, mca, name, head, data, holdout, out, config, device, epochs):
    from torch.nn import functional as F
    mca.swg.seed(config["seed"])
    model = mca.MultiCropAttention(head).to(device)
    opt = torch.optim.AdamW(model.block.parameters(), lr=config["lr"], weight_decay=.01)
    ckpt = out / (name + "_last.pt")
    history = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"{ckpt} belongs to another configuration")
        model.block.load_state_dict(state["block"]); opt.load_state_dict(state["optimizer"])
        history = state["history"]
        print(f"{name}: resumed after epoch {len(history)}", flush=True)
    b = config["sequence_batch"]
    for epoch in range(len(history) + 1, epochs + 1):
        if holdout is not None and history:
            best = int(np.argmax([r["holdout_macro_f1"] for r in history]))
            if len(history) - 1 - best >= config["patience"]:
                break
        model.train()
        order = np.random.default_rng(config["seed"] + epoch).permutation(len(data.groups))
        total_ce = 0.
        for s in range(0, len(order), b):
            g = order[s:s + b]
            x, pad, focal, ids = data.batch(g, device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, pad)[focal]
            ce = F.cross_entropy(logits, data.y[ids].to(device), reduction="none")
            tot = (ce * data.weights[ids].to(device)).sum()
            loss = tot / (len(g) * data.nimages / len(data.groups))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward(); opt.step()
            total_ce += tot.item()
        rec = dict(epoch=epoch, training_objective=total_ce / data.nimages)
        if holdout is not None:
            m = mca.swg.assess(holdout.rows, infer(model, holdout, device, b))[0]["single"]
            rec.update(holdout_macro_f1=m["macro_f1"], holdout_accuracy=m["accuracy"], holdout_ce=m["image_balanced_crop_ce"])
        history.append(rec)
        mca.swg.save_pt(ckpt, dict(config=config, block=model.block.state_dict(), optimizer=opt.state_dict(), history=history))
        print(name, rec, flush=True)
    mca.swg.write_json(out / (name + "_history.json"), history)
    return model, history


def load(args):
    torch, mca = env(args.root)
    root = args.root
    kit = root / "outputs/c25/kit"
    rows = json.loads((kit / "rows.json").read_bytes())
    assert sha(kit / "rows.json") == ROWS_SHA
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    ctx = root / "outputs/c24/context"
    audit = json.loads((root / "reports/colab/C24/context_audit.json").read_bytes())
    peers = {}
    for split, focal in (("train", train), ("val", val)):
        path = ctx / f"{split}_crops.json"
        if sha(path) != audit["source_files"][split]:
            raise ValueError(f"Neighbour crop manifest changed: {path}")
        recs = {r["crop_id"]: r for r in json.loads(path.read_bytes())}
        ids = {r["crop_id"] for r in focal}
        assert set(recs) <= ids
        assert {r["image_id"] for r in focal}.isdisjoint(r["peer"] for r in recs.values())
        order = [recs[r["crop_id"]] for r in focal if r["crop_id"] in recs]
        peers[split] = (np.array([r["crop_id"] in recs for r in focal]),
                        [dict(crop_id=r["crop_id"], image_id=r["crop_id"], path=r["path"], sha256=r["sha256"], class_id=0) for r in order])
    expected = (audit["counts"]["train"]["available_crops"], audit["counts"]["val"]["available_crops"])
    assert (peers["train"][0].sum(), peers["val"][0].sum()) == expected
    return torch, mca, kit, ctx, train, val, peers


def features(args, torch, mca, kit, ctx, train, val, peers, device):
    swg = mca.swg
    out = args.root / "outputs/c26/features"
    marker = out / "verified.json"
    if not marker.is_file():
        bad = [p["crop_id"] for s in peers.values() for p in s[1] if sha(ctx / p["path"]) != p["sha256"]]
        if bad:
            raise ValueError(f"{len(bad)} neighbour crops changed")
        out.mkdir(parents=True, exist_ok=True)
        swg.write_json(marker, dict(peer_crops=sum(len(s[1]) for s in peers.values()), sha256_checked=True))
    swg.seed(43)
    net, indices = swg.model(kit, False, device)
    head = mca.fixed_head(net, indices)
    c25 = args.root / "outputs/c25/mca_oof/features"
    x = mca.memory_bank(net, head, indices, kit, c25 / "train", train, 8, device, args.workers)
    vx = mca.memory_bank(net, head, indices, kit, c25 / "validation", val, 8, device, args.workers)
    px = mca.memory_bank(net, head, indices, ctx, out / "peer_train", peers["train"][1], 8, device, args.workers)
    pvx = mca.memory_bank(net, head, indices, ctx, out / "peer_validation", peers["val"][1], 8, device, args.workers)
    del net
    torch.cuda.empty_cache()
    full = lambda n, has, p: torch.zeros(n, p.shape[1]).index_copy_(0, torch.from_numpy(np.flatnonzero(has)), p)
    return head, x, vx, full(len(train), peers["train"][0], px), full(len(val), peers["val"][0], pvx)


def base_config(args):
    return dict(seed=43, epochs=10, sequence_batch=64, lr=2e-6, patience=3, manifest=ROWS_SHA,
                method="03 MCA + nearby-frame context tokens (C26)")


def run_oof(args):
    torch, mca, kit, ctx, train, val, peers = load(args)
    device = "cuda"
    head, x, _, px, _ = features(args, torch, mca, kit, ctx, train, val, peers, device)
    out = args.root / "outputs/c26/oof"
    out.mkdir(parents=True, exist_ok=True)
    folds = np.array([r["fold"] for r in train])
    has = peers["train"][0]
    variants = {"full": dict(use_peers=True, seq=True), "peer_only": dict(use_peers=True, seq=False),
                "no_context": dict(use_peers=False, seq=False), "sequence_only": dict(use_peers=False, seq=True)}
    scores = {k: np.full((len(train), 8), np.nan) for k in variants}
    record = []
    for k in range(5):
        h = (k + 1) % 5
        cfg = dict(base_config(args), outer_fold=k, inner_holdout=h)
        pick = lambda ix, **kw: Groups([train[i] for i in ix], x[ix], px[ix], has[ix], **kw)
        fit_ix, hold_ix = np.flatnonzero((folds != k) & (folds != h)), np.flatnonzero(folds == h)
        refit_ix, test_ix = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        _, hist = stage(torch, mca, f"fold{k}_select", head, pick(fit_ix), pick(hold_ix), out, cfg, device, 10)
        best = max(hist, key=lambda r: r["holdout_macro_f1"])["epoch"]
        model, refit_hist = stage(torch, mca, f"fold{k}_refit", head, pick(refit_ix), None, out, cfg, device, best)
        for name, kw in variants.items():
            scores[name][test_ix] = infer(model, pick(test_ix, **kw), device, 64)
        record.append(dict(outer_fold=k, inner_holdout=h, selected_epoch=best, select_history=hist, refit_history=refit_hist))
        print(f"fold {k}: epoch {best}", flush=True)
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez_compressed(out / "scores.npz", crop_ids=[r["crop_id"] for r in train], folds=folds, has_peer=has, **scores)
    mca.swg.write_json(out / "oof.json", dict(folds=record, scores_sha256=sha(out / "scores.npz"),
                                              code_sha256=sha(Path(__file__)), test_evaluated=False))
    print("saved", out / "scores.npz", flush=True)


def run_lock(args):
    import c25_fusion as f
    torch, mca, kit, ctx, train, val, peers = load(args)
    tm = f.Images(train)
    with np.load(args.root / "outputs/c26/oof/scores.npz") as s, np.load(args.root / "outputs/c25/mca_oof/mca_scores.npz") as c25:
        np.testing.assert_array_equal(s["crop_ids"], c25["train_crop_ids"])
        res = {"03 (C25 nested run)": tm.get(c25["oof_sequence"])[0]}
        res.update({f"C26 {k}": tm.get(s[k])[0] for k in ("full", "peer_only", "sequence_only", "no_context")})
    # The sequence_only / no_context variants use a model trained with neighbour tokens; listed for reference only.
    table = {k: {m: v[m] for m in ("correct", "accuracy", "macro_f1", "image_balanced_crop_ce")} for k, v in res.items()}
    adopt = res["C26 full"]["macro_f1"] > res["03 (C25 nested run)"]["macro_f1"]
    lock = dict(model="C26", rule="adopt C26 full only if camera-held train macro-F1 > nested 03 (pre-registered)",
                adopted=adopt, train_camera_held=table, deploy_rule="03 protocol: epoch on train fold 0 (fit folds 1-4), refit on 4,721",
                oof_scores_sha256=sha(args.root / "outputs/c26/oof/scores.npz"), validation_opened=False, test_evaluated=False,
                code_sha256=sha(Path(__file__)))
    out = args.root / "outputs/c26/model"
    out.mkdir(parents=True, exist_ok=True)
    mca.swg.write_json(out / "locked_config.json", lock)
    print(json.dumps(lock, indent=1))


def require_adopted(root):
    """Deploy and evaluate only a C26 that the pre-registered train-only rule accepted."""
    path = Path(root) / "outputs/c26/model/locked_config.json"
    if not path.is_file():
        raise SystemExit("Run the lock phase first.")
    lock = json.loads(path.read_bytes())
    if lock.get("adopted") is not True:
        raise SystemExit("The lock rejected C26 on camera-held train scores (adopted is not true); "
                         "session 03 stays the model. Not deploying or evaluating C26.")
    return lock


def run_deploy(args):
    require_adopted(args.root)
    torch, mca, kit, ctx, train, val, peers = load(args)
    device = "cuda"
    head, x, vx, px, pvx = features(args, torch, mca, kit, ctx, train, val, peers, device)
    out = args.root / "outputs/c26/model"
    folds = np.array([r["fold"] for r in train])
    has = peers["train"][0]
    cfg = dict(base_config(args), outer_fold=None, inner_holdout=0)
    pick = lambda ix, **kw: Groups([train[i] for i in ix], x[ix], px[ix], has[ix], **kw)
    _, hist = stage(torch, mca, "deploy_select", head, pick(np.flatnonzero(folds != 0)), pick(np.flatnonzero(folds == 0)), out, cfg, device, 10)
    best = max(hist, key=lambda r: r["holdout_macro_f1"])["epoch"]
    model, refit_hist = stage(torch, mca, "deploy_refit", head, pick(np.arange(len(train))), None, out, cfg, device, best)
    mca.swg.save_pt(out / "c26_adapter.pt", dict(config=cfg, block=model.block.state_dict(), selected_epoch=best))
    vhas = peers["val"][0]
    scores = {}
    for name, kw in {"full": dict(use_peers=True, seq=True), "peer_only": dict(use_peers=True, seq=False),
                     "no_context": dict(use_peers=False, seq=False), "sequence_only": dict(use_peers=False, seq=True)}.items():
        scores["train_" + name] = infer(model, Groups(train, x, px, has, **kw), device, 64)
        scores["val_" + name] = infer(model, Groups(val, vx, pvx, vhas, **kw), device, 64)
    np.savez_compressed(out / "scores.npz", train_crop_ids=[r["crop_id"] for r in train], val_crop_ids=[r["crop_id"] for r in val],
                        train_has_peer=has, val_has_peer=vhas, **scores)
    mca.swg.write_json(out / "deploy.json", dict(selected_epoch=best, select_history=hist, refit_history=refit_hist,
                                                 adapter_sha256=sha(out / "c26_adapter.pt"), scores_sha256=sha(out / "scores.npz")))
    print("deployed epoch", best, flush=True)


def run_evaluate(args):
    lock = require_adopted(args.root)
    import c25_fusion as f
    torch, mca, kit, ctx, train, val, peers = load(args)
    out = args.root / "outputs/c26/model"
    if sha(args.root / "outputs/c26/oof/scores.npz") != lock["oof_scores_sha256"]:
        raise ValueError("OOF scores changed after locking")
    tm, vm = f.Images(train), f.Images(val)
    s = np.load(out / "scores.npz")
    c25 = np.load(args.root / "outputs/c25/mca_oof/mca_scores.npz")
    colab = np.load(args.root / "reports/colab/SpeciesNet/dussert_mca/run01/validation.npz")
    multi = colab["has_other_frame"].astype(bool)
    vhas = peers["val"][0]
    img_has = np.zeros(len(vm.ids), bool)
    img_has[vm.idx[vhas]] = True
    val_sets = {"03": c25["val_sequence"], "C26": s["val_full"], "C26 peer_only (no sequence)": s["val_peer_only"],
                "C26 sequence_only (no neighbour)": s["val_sequence_only"], "C26 no_context": s["val_no_context"]}
    n_sites = len(vm.sites)
    draws = np.random.default_rng(43).multinomial(n_sites, np.full(n_sites, 1 / n_sites), size=4000)
    results, preds = {}, {}
    for k, p in val_sets.items():
        r, preds[k] = vm.get(p)
        r["multi_frame_175"] = vm.get(p, multi)[0]
        r["with_neighbour_images"] = vm.get(p, img_has)[0]
        results[k] = r
    comps = {f"{a} vs 03": vm.paired(val_sets[a], val_sets["03"], draws) for a in val_sets if a != "03"}
    comps["C26 vs C26 no_context"] = vm.paired(val_sets["C26"], val_sets["C26 no_context"], draws)
    gap = {}
    for k, tr, va in (("C26", s["train_full"], s["val_full"]), ("03", c25["train_sequence"], c25["val_sequence"])):
        a, b = tm.get(tr)[0], vm.get(va)[0]
        gap[k] = dict(train=dict(correct=a["correct"], accuracy=a["accuracy"], macro_f1=a["macro_f1"], ce=a["image_balanced_crop_ce"]),
                      gap_accuracy_points=100 * (a["accuracy"] - b["accuracy"]), gap_macro_f1_points=100 * (a["macro_f1"] - b["macro_f1"]),
                      gap_ce=b["image_balanced_crop_ce"] - a["image_balanced_crop_ce"])
    c26 = results["C26"]
    decision = dict(beats_03_macro_f1=c26["macro_f1"] > TARGET_F1, beats_03_accuracy=c26["correct"] >= 583,
                    delta_ce_vs_03=c26["image_balanced_crop_ce"] - results["03"]["image_balanced_crop_ce"],
                    ci_contains_zero=bool(comps["C26 vs 03"]["delta_macro_f1_ci95"][0] <= 0 <= comps["C26 vs 03"]["delta_macro_f1_ci95"][1]))
    report = dict(model="C26", lock=lock, lock_sha256=sha(out / "locked_config.json"), validation=results, comparisons=comps,
                  train_validation_gap=gap, decision=decision, val_images_with_neighbour=int(img_has.sum()),
                  bootstrap=dict(unit="location", sites=n_sites, draws=4000, seed=43), test_evaluated=False,
                  code_sha256=sha(Path(__file__)))
    mca.swg.write_json(out / "metrics.json", report)
    with open(out / "validation_predictions.csv", "w", encoding="utf-8") as fh:
        fh.write("image_id,label,has_neighbour,has_other_frame,03,C26\n")
        for i, iid in enumerate(vm.ids):
            fh.write(f"{iid},{f.SPECIES[vm.truth[i]]},{int(img_has[i])},{int(multi[i])},{f.SPECIES[preds['03'][i]]},{f.SPECIES[preds['C26'][i]]}\n")
    for k, r in results.items():
        print(f"{k:35s} {r['correct']}/600 F1 {r['macro_f1']:.6f} CE {r['image_balanced_crop_ce']:.5f} | 175: {r['multi_frame_175']['correct']} | neigh {r['with_neighbour_images']['correct']}/{r['with_neighbour_images']['images']}")
    print(json.dumps(dict(decision=decision, vs03=comps["C26 vs 03"], gap=gap), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("oof", "lock", "deploy", "evaluate"))
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    a.root = a.root.resolve()
    {"oof": run_oof, "lock": run_lock, "deploy": run_deploy, "evaluate": run_evaluate}[a.phase](a)


if __name__ == "__main__":
    main()
