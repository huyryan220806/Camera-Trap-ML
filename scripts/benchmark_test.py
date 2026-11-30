"""Score every benchmark model (01, 02, 03, C24, C25, C26) once on the closed 8-class SWG test split.

Test = data/processed/comparison_v1 test: 600 images, 680 ground-truth crops, 98 locations, 75 images
per species; opened once before (week 4, B2 ResNet18), never used by the C-series or sessions 01-03.

Phases, in order (each refuses to run out of order):
  prepare  --split val|test   lossless GT crops + C24 context views from the original images;
                              for test also the nearby frames (same rule as C23/C24) and their crops.
                              No model runs; labels are only copied into the manifest.
  features --split val|test   frozen checkpoints only: C24 (full and core), SpeciesNet embeddings,
                              02 fine-tuned network, neighbour-crop embeddings. Test needs the lock.
  check                       validation replay must reproduce the saved validation scores.
  lock                        writes the pre-registered protocol with every checkpoint SHA-256.
  score                       test metrics, paired site bootstrap, per-image predictions. Runs once.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from datetime import datetime

import numpy as np

SPLIT_FILES = {"val": "data/processed/comparison_v1/b2/val.jsonl", "test": "data/processed/comparison_v1/b2/test.jsonl"}
LILA = "https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/"
MODELS = ["01", "02", "03", "C24", "C25", "C26"]
CONTRASTS = [("C26", "03"), ("C24", "03"), ("C25", "03"), ("03", "02"), ("02", "01"), ("C26", "C24"), ("C24", "01")]


def sha(path):
    with open(path, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def setup(root):
    # Working-copy runners first: tracked helpers (e.g. download_subset) define ROOT from their own location.
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [str(root / "scripts"), str(root / "outputs/speciesnet_colab_deps")] + [p for p in sys.path if p != here] + [here]
    from c25_fusion import require_runners
    require_runners(root, ["scripts/predict_c24.py", "scripts/dussert_mca_colab.py", "scripts/speciesnet_swg_colab.py",
                           "scripts/c19_balanced.py", "outputs/speciesnet_colab_deps", "data/interim/swg.sqlite",
                           SPLIT_FILES["test"], "outputs/c25/kit/google"])


def out_dir(root, split):
    return root / "outputs/benchmark_test" / split


def manifest(root, split):
    rows = []
    for line in open(root / SPLIT_FILES[split], encoding="utf-8"):
        r = json.loads(line)
        q = r["quality"] if isinstance(r["quality"], dict) else __import__("ast").literal_eval(r["quality"])
        rows.append(dict(image_id=r["image_id"], crop_id=r["crop_id"], location=r["location"], seq_id=r["seq_id"],
                         class_id=int(r["class_id"]), split=split, box=[int(v) for v in r["bbox_xyxy"]],
                         source=q["local_path"], source_sha256=q["sha256"], file_name=r["file_name"]))
    return rows


# ---------------------------------------------------------------- prepare
def run_prepare(a):
    from PIL import Image
    from c12_context import view
    out = out_dir(a.root, a.split)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rows = manifest(a.root, a.split)
    assert len(rows) == 680 and len({r["image_id"] for r in rows}) == 600
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    for image_id, group in by_image.items():
        src = a.root / group[0]["source"]
        if sha(src) != group[0]["source_sha256"]:
            raise ValueError(f"Source image changed: {src}")
        with Image.open(src) as im:
            rgb = im.convert("RGB")  # dataset recipe: no EXIF transpose, integer box, lossless PNG
            for r in group:
                r["path"], r["context"] = f"crops/{r['crop_id']}.png", f"crops/{r['crop_id']}_ctx.png"
                if not (out / r["path"]).is_file():
                    rgb.crop(tuple(r["box"])).save(out / r["path"])
                if not (out / r["context"]).is_file():
                    view(rgb, tuple(r["box"])).save(out / r["context"])
                r["sha256"], r["context_sha256"] = sha(out / r["path"]), sha(out / r["context"])
    if a.split == "val":  # the recipe must reproduce the crops every validation score was computed on
        kit = a.root / "outputs/c25/kit"
        kit_rows = {r["crop_id"]: r for r in json.loads((kit / "rows.json").read_bytes()) if r["split"] == "val"}
        same = 0
        for r in rows:
            with Image.open(out / r["path"]) as x, Image.open(kit / kit_rows[r["crop_id"]]["path"]) as y:
                same += np.array_equal(np.asarray(x.convert("RGB")), np.asarray(y.convert("RGB")))
        if same != len(rows):
            raise ValueError(f"Validation crop recipe mismatch: {same}/{len(rows)} identical")
        print("validation crops pixel-identical to the SpeciesNet kit:", same, flush=True)
    google = out / "google"
    if not google.exists():
        google.mkdir()
        for f in (a.root / "outputs/c25/kit/google").iterdir():
            os.link(f, google / f.name)
    if a.split == "test":
        rows_peers = neighbours(a.root, out, rows)
    else:
        rows_peers = None
    write_json(out / "rows.json", rows)
    info = dict(split=a.split, crops=len(rows), images=600, locations=len({r["location"] for r in rows}),
                rows_sha256=sha(out / "rows.json"), source=SPLIT_FILES[a.split], source_sha256=sha(a.root / SPLIT_FILES[a.split]))
    if rows_peers is not None:
        info["neighbours"] = rows_peers
    write_json(out / "prepare.json", info)
    print(json.dumps(info, indent=1), flush=True)


def neighbours(root, out, rows):
    """Nearest public frame of the same (seq, location) within 10 s that is not a scored image (C23 rule),
    box re-projected from the focal frame and expanded 25 % on every side (C24 rule). No labels used."""
    import requests
    from PIL import Image
    import c24_kernel
    meta, _, train, _ = c24_kernel.cohort()
    used = {r["image_id"] for r in train + meta["val"] + rows}
    db = sqlite3.connect((root / "data/interim/swg.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    frames, selected = {}, {}
    for image_id in sorted({r["image_id"] for r in rows}):
        r = next(x for x in rows if x["image_id"] == image_id)
        key = (r["seq_id"], r["location"])
        if key not in frames:
            frames[key] = {i: (datetime.fromisoformat(t), n) for i, t, n in db.execute(
                "SELECT id,datetime,file_name FROM images WHERE seq_id=? AND location=? AND is_public=1 AND corrupt=0", key)
                if t and n.startswith("public/")}
        event = frames[key]
        if image_id not in event:
            continue
        clock = event[image_id][0]
        near = min(((abs((t - clock).total_seconds()), i, n) for i, (t, n) in event.items() if i not in used), default=None)
        if near is not None and near[0] <= 10:
            selected[image_id] = dict(peer=near[1], file_name=near[2], seconds=near[0])
    peers_c24 = {p["peer"] for s in ("train", "val") for p in json.loads((root / f"outputs/c24/context/{s}_crops.json").read_bytes())}
    assert not peers_c24 & {v["peer"] for v in selected.values()}
    (out / "frames").mkdir(exist_ok=True)
    (out / "peer_crops").mkdir(exist_ok=True)
    session = requests.Session()
    peer_rows = []
    for image_id, n in selected.items():
        frame = out / "frames" / (n["peer"] + ".jpg")
        if not frame.is_file():
            for attempt in range(3):
                try:
                    resp = session.get(LILA + n["file_name"], timeout=(12, 60))
                    resp.raise_for_status()
                    md5 = [x.strip()[4:] for x in resp.headers.get("x-goog-hash", "").split(",") if x.strip().startswith("md5=")]
                    if md5 and base64.b64encode(hashlib.md5(resp.content).digest()).decode() != md5[0]:
                        raise ValueError("MD5 mismatch")
                    tmp = frame.with_suffix(".part")
                    tmp.write_bytes(resp.content)
                    with Image.open(tmp) as im:
                        im.verify()
                    tmp.replace(frame)
                    break
                except (OSError, requests.RequestException, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
        src_w, src_h = db.execute("SELECT width,height FROM images WHERE id=?", (image_id,)).fetchone()
        with Image.open(frame) as im:
            rgb = im.convert("RGB")
            for r in (x for x in rows if x["image_id"] == image_id):
                bx = db.execute("SELECT bbox FROM boxes WHERE id=? AND image_id=? AND status='valid'",
                                (r["crop_id"].split("_", 1)[1], image_id)).fetchone()
                x, y, w, h = json.loads(bx[0])
                coords = [(x - .25 * w) / src_w, (y - .25 * h) / src_h, (x + 1.25 * w) / src_w, (y + 1.25 * h) / src_h]
                bounds = tuple(round(min(1, max(0, v)) * im.size[j % 2]) for j, v in enumerate(coords))
                crop = rgb.crop(bounds)
                crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
                path = f"peer_crops/{r['crop_id']}.png"
                crop.save(out / path, compress_level=1)
                peer_rows.append(dict(crop_id=r["crop_id"], image_id=r["crop_id"], peer=n["peer"], seconds=n["seconds"],
                                      path=path, sha256=sha(out / path), bounds=list(bounds), frame_sha256=sha(frame), class_id=0))
    write_json(out / "peer_crops.json", peer_rows)
    return dict(images_with_neighbour=len(selected), distinct_frames=len({v["peer"] for v in selected.values()}),
                crops_with_neighbour=len(peer_rows), peer_crops_sha256=sha(out / "peer_crops.json"))


# ---------------------------------------------------------------- features
def core_from_features(features):
    """C24 core: the heads and log pooling of predict_c24.predict_features without the 25 % C23 anchor."""
    import predict_c24 as p24
    freeze = p24.deer.d.read_json(p24.OUT / "fusion_full/head.json")
    if p24.deployment_files("full") != freeze["deployment_files"]:
        raise ValueError("Saved C24 head or supporting checkpoint changed")
    recipe = p24.deer.d.read_json(p24.OUT / "kernel_2026/selection.json")["chosen"]["features"]
    with np.load(p24.OUT / "kernel_2026/head.npz") as h:
        kernel = p24.mix({k: p24.gram(features[k], h[k]) for k in recipe}, recipe)
        kp = p24.softmax(p24.ridge_predict(kernel, h["alpha"], h["bias"]) / h["temperature"], axis=1)
    heads = {"kernel": kp, "DINOv2": p24.linear(features["dino2"], p24.c23.OUT / "benchmark/probe_0.npz"),
             "DINOv3": p24.linear(features["dino3"], p24.OUT / "dinov3/scores.npz"),
             "BioCLIP2.5": p24.linear(features["bio25"], p24.OUT / "bioclip25/probe.npz")}
    return p24.fuse(np.stack([heads[k] for k in freeze["branches"]], axis=1), np.array(freeze["coefficients"]))


def run_features(a):
    import torch
    out = out_dir(a.root, a.split)
    if a.split == "test" and not (a.root / "reports/benchmark_test/PROTOCOL.json").is_file():
        raise SystemExit("Lock the protocol (lock phase, committed) before any model sees the test images.")
    rows = json.loads((out / "rows.json").read_bytes())
    feats = out / "features"
    feats.mkdir(exist_ok=True)
    # C24 full and core, from pixels, through the C24 inference code.
    if not (feats / "c24.npz").is_file():
        import predict_c24 as p24
        captured = {}
        original = p24.predict_features

        def capture(x, features, stage):
            captured["core"] = core_from_features(features)
            return original(x, features, stage)
        p24.predict_features = capture
        t = time.perf_counter()
        full = p24.pixels(out, rows, [], "full")
        np.savez_compressed(feats / "c24.npz", crop_ids=[r["crop_id"] for r in rows], full=full, core=captured["core"],
                            seconds=time.perf_counter() - t)
        torch.cuda.empty_cache()
        print("C24 done", flush=True)
    import dussert_mca_colab as mca
    swg = mca.swg
    swg.seed(43)
    net, indices = swg.model(out, False, "cuda")
    head = mca.fixed_head(net, indices)
    x = mca.memory_bank(net, head, indices, out, feats / "speciesnet", rows, 8, "cuda", a.workers)
    arrays = dict(crop_ids=[r["crop_id"] for r in rows], speciesnet=x.numpy())
    if a.split == "test":
        peer_rows = json.loads((out / "peer_crops.json").read_bytes())
        px = mca.memory_bank(net, head, indices, out, feats / "peer", peer_rows, 8, "cuda", a.workers)
        arrays.update(peer_crop_ids=[p["crop_id"] for p in peer_rows], peer=px.numpy())
    del net
    torch.cuda.empty_cache()
    # Session 02: Google network with block7 / top_conv / 8-class head fine-tuned on SWG train.
    state = torch.load(a.root / "outputs/speciesnet_colab_check/finetune_run01/swg8_adapter.pt", map_location="cpu", weights_only=True)
    tuned, _ = swg.model(out, True, "cuda")
    swg.restore(tuned, state["params"])
    tuned.eval()
    probs = []
    with torch.inference_mode():
        for images, _, _ in swg.loader(out, rows, 8, a.workers):
            probs.append(torch.softmax(tuned(images.to("cuda")).float(), 1).cpu().numpy())
    arrays["s02"] = np.concatenate(probs)
    np.savez_compressed(feats / "speciesnet.npz", **arrays)
    print("SpeciesNet / 02 done", flush=True)


# ---------------------------------------------------------------- crop scores of every model
def model_scores(a, split):
    import torch
    import dussert_mca_colab as mca
    from c19_balanced import SequenceGroups
    import c26_peer_mca as c26
    out = out_dir(a.root, split)
    rows = json.loads((out / "rows.json").read_bytes())
    c24 = np.load(out / "features/c24.npz")
    sn = np.load(out / "features/speciesnet.npz")
    for arr in (c24, sn):
        np.testing.assert_array_equal(arr["crop_ids"], [r["crop_id"] for r in rows])
    pool = SequenceGroups(rows)
    x = torch.from_numpy(sn["speciesnet"])
    swg = mca.swg
    net, indices = swg.model(out, False, "cpu")  # SHA-checked Google release
    head = mca.fixed_head(net, indices).to("cuda")
    del net
    with torch.inference_mode():
        s01 = head(x.to("cuda")).softmax(-1).cpu().numpy()
    if split == "test":
        has = np.zeros(len(rows), bool)
        px = torch.zeros_like(x)
        pos = {c: i for i, c in enumerate(sn["peer_crop_ids"])}
        for i, r in enumerate(rows):
            if r["crop_id"] in pos:
                has[i] = True
                px[i] = torch.from_numpy(sn["peer"][pos[r["crop_id"]]])
    else:
        ctx = a.root / "outputs/c24/context"
        recs = {p["crop_id"] for p in json.loads((ctx / "val_crops.json").read_bytes())}
        has = np.array([r["crop_id"] in recs for r in rows])
        pv = np.concatenate([np.load(f)["features"] for f in sorted((a.root / "outputs/c26/features/peer_validation").glob("[0-9]*.npz"))])
        px = torch.zeros_like(x)
        px[torch.from_numpy(np.flatnonzero(has))] = torch.from_numpy(pv)
    adapters = {}
    for name, path in (("03", "outputs/c25/model/mca_adapter.pt"), ("C26", "outputs/c26/model/c26_adapter.pt")):
        model = mca.MultiCropAttention(head).to("cuda")
        model.block.load_state_dict(torch.load(a.root / path, map_location="cpu", weights_only=True)["block"])
        adapters[name] = model
    s03 = c26.infer(adapters["03"], c26.Groups(rows, x, px, has, use_peers=False, seq=True), "cuda", 64)
    sc26 = c26.infer(adapters["C26"], c26.Groups(rows, x, px, has, use_peers=True, seq=True), "cuda", 64)
    w25 = json.loads((a.root / "outputs/c25/model/locked_config.json").read_bytes())["w"]
    core = pool.pool(c24["core"])
    return rows, has, {"01": pool.pool(s01), "02": pool.pool(sn["s02"]), "03": s03, "C24": pool.pool(c24["full"]),
                       "C25": (1 - w25) * core + w25 * s03, "C26": sc26, "C24 core": core}


def run_check(a):
    import c25_fusion as f
    rows, has, scores = model_scores(a, "val")
    vm = f.Images(rows)
    ref = {}
    with np.load(a.root / "outputs/c24/fusion_full/validation.npz") as z:
        ref["C24"] = z["sequence_crop_scores"]
    ref["03"] = np.load(a.root / "outputs/c25/mca_oof/mca_scores.npz")["val_sequence"]
    ref["C26"] = np.load(a.root / "outputs/c26/model/scores.npz")["val_full"]
    ref["C25"] = np.load(a.root / "outputs/c25/model/validation_scores.npz")["crop_C25"]
    expected = {"01": 562, "02": 576, "03": 582, "C24": 560, "C25": 582, "C26": 583}
    report = {}
    for name, p in scores.items():
        m = vm.get(p)[0]
        rec = dict(correct=m["correct"], macro_f1=m["macro_f1"], ce=m["image_balanced_crop_ce"], expected=expected.get(name))
        if name in ref:
            now, saved = vm.image_scores(p).argmax(1), vm.image_scores(ref[name]).argmax(1)
            changed = now != saved
            rec["same_top1_as_saved"] = int((~changed).sum())
            rec["changed_images"] = [dict(image_id=str(vm.ids[i]), truth=int(vm.truth[i]), saved=int(saved[i]), replay=int(now[i]))
                                     for i in np.flatnonzero(changed)]
            # Re-running encoders from pixels (fp16) may flip a near-tie, but only between two wrong labels.
            rec["changes_only_between_wrong_labels"] = bool(all(c["saved"] != c["truth"] and c["replay"] != c["truth"]
                                                               for c in rec["changed_images"]))
            rec["max_abs_crop_diff"] = float(np.abs(p - ref[name]).max())
        report[name] = rec
        print(name, rec, flush=True)
    ok = all(report[k]["correct"] == v for k, v in expected.items()) and all(
        report[k]["changes_only_between_wrong_labels"] and report[k]["max_abs_crop_diff"] < .01 for k in ref)
    report["passed"] = bool(ok)
    write_json(a.root / "reports/benchmark_test/validation_replay.json", report)
    if not ok:
        raise SystemExit("Validation replay does not reproduce the saved benchmark; do not open test.")


def run_lock(a):
    replay = json.loads((a.root / "reports/benchmark_test/validation_replay.json").read_bytes())
    if not replay.get("passed"):
        raise SystemExit("Validation replay has not passed.")
    prep = json.loads((out_dir(a.root, "test") / "prepare.json").read_bytes())
    files = ["outputs/c25/kit/google/always_crop_99710272_22x8_v12_epoch_00148.pt",
             "outputs/speciesnet_colab_check/finetune_run01/swg8_adapter.pt", "outputs/c25/model/mca_adapter.pt",
             "outputs/c26/model/c26_adapter.pt", "outputs/c25/model/locked_config.json", "outputs/c26/model/locked_config.json",
             "outputs/c24/fusion_full/head.json", "outputs/c24/kernel_2026/head.npz", "outputs/c23/head.npz",
             "outputs/c23/benchmark/probe_0.npz", "outputs/c24/dinov3/scores.npz", "outputs/c24/bioclip25/probe.npz",
             "outputs/c16/fit/C16_43/head.npz", "outputs/c22/expanded/head.npz"]
    protocol = dict(
        split="comparison_v1 test (data/processed/comparison_v1/b2/test.jsonl)", prepare=prep,
        exposure="Opened once before (week 4) for B2 ResNet18; not used to build or select any model scored here.",
        models={"01": "Google SpeciesNet v4.0.3a, 8-class slice, C24 sequence rule",
                "02": "swg8_adapter.pt (block7, top_conv, 8-class head fine-tuned on SWG train), C24 sequence rule",
                "03": "SpeciesNet + MCA adapter, attention over the (location, seq_id) group",
                "C24": "C24 full (75 % core + 25 % C23), C24 sequence rule, no nearby frame",
                "C25": "0.25 * C24 core (sequence rule) + 0.75 * 03, w locked on train",
                "C26": "SpeciesNet + C26 MCA adapter with nearby-frame tokens; images without a frame use the sequence only"},
        metrics="image-level accuracy and macro-F1 (mean crop probabilities per image); CE per crop averaged per image",
        bootstrap=dict(unit="test location", draws=4000, seed=43), contrasts=[f"{c} vs {r}" for c, r in CONTRASTS],
        primary="C26 vs 03 (best validation model vs strongest baseline); C24 vs 03 for the team's own design",
        rule="Every model and contrast is reported; no model, threshold or weight is changed after test scoring.",
        checkpoints={f: sha(a.root / f) for f in files}, code_sha256=sha(Path(__file__)),
        validation_replay=replay, created=datetime.now().astimezone().isoformat(timespec="seconds"))
    write_json(a.root / "reports/benchmark_test/PROTOCOL.json", protocol)
    print("locked; commit reports/benchmark_test/PROTOCOL.json before running features --split test", flush=True)


def run_score(a):
    import c25_fusion as f
    protocol = json.loads((a.root / "reports/benchmark_test/PROTOCOL.json").read_bytes())
    for path, digest in protocol["checkpoints"].items():
        if sha(a.root / path) != digest:
            raise ValueError(f"Checkpoint changed after lock: {path}")
    target = a.root / "reports/benchmark_test/test_metrics.json"
    if target.is_file():
        raise SystemExit("Test was already scored; results are final.")
    rows, has, scores = model_scores(a, "test")
    tm = f.Images(rows)
    seq_members = {}
    for r in rows:
        seq_members.setdefault((r["location"], r["seq_id"]), set()).add(r["image_id"])
    info = {r["image_id"]: (r["location"], r["seq_id"]) for r in rows}
    multi = np.array([len(seq_members[info[i]]) > 1 for i in tm.ids])
    img_has = np.zeros(len(tm.ids), bool)
    img_has[tm.idx[has]] = True
    draws = np.random.default_rng(43).multinomial(len(tm.sites), np.full(len(tm.sites), 1 / len(tm.sites)), size=4000)
    results, preds = {}, {}
    for name, p in scores.items():
        m, preds[name] = tm.get(p)
        m["multi_frame"] = tm.get(p, multi)[0]
        m["with_neighbour"] = tm.get(p, img_has)[0]
        results[name] = m
    comps = {f"{c} vs {r}": tm.paired(scores[c], scores[r], draws) for c, r in CONTRASTS}
    write_json(target, dict(protocol_sha256=sha(a.root / "reports/benchmark_test/PROTOCOL.json"), test=results,
                            comparisons=comps, sites=len(tm.sites), multi_frame_images=int(multi.sum()),
                            images_with_neighbour=int(img_has.sum()), code_sha256=sha(Path(__file__))))
    np.savez_compressed(a.root / "reports/benchmark_test/test_scores.npz", crop_ids=[r["crop_id"] for r in rows],
                        image_ids=tm.ids, labels=tm.truth, **{"crop_" + k.replace(" ", "_"): v for k, v in scores.items()})
    with open(a.root / "reports/benchmark_test/test_predictions.csv", "w", encoding="utf-8") as fh:
        fh.write("image_id,location,label," + ",".join(MODELS) + "\n")
        loc = {r["image_id"]: r["location"] for r in rows}
        for i, iid in enumerate(tm.ids):
            fh.write(f"{iid},{loc[iid]},{f.SPECIES[tm.truth[i]]}," + ",".join(f.SPECIES[preds[m][i]] for m in MODELS) + "\n")
    for name in scores:
        m = results[name]
        print(f"{name:9s} {m['correct']}/600 acc {m['accuracy']:.4f} F1 {m['macro_f1']:.6f} CE {m['image_balanced_crop_ce']:.5f}", flush=True)
    for k, v in comps.items():
        print(k, v["fixed"], v["regressed"], [round(100 * x, 2) for x in v["delta_macro_f1_ci95"]], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("prepare", "features", "check", "lock", "score"))
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    a.root = a.root.resolve()
    setup(a.root)
    {"prepare": run_prepare, "features": run_features, "check": run_check, "lock": run_lock, "score": run_score}[a.phase](a)


if __name__ == "__main__":
    main()
