"""Matched frozen-backbone benchmarks on the locked SWG development split."""
import warnings

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

import c22_deer as deer
import c18_siglip_views as sig
from c19_balanced import SequenceGroups
from c23_deer_group import OUT as C23, REPORT
from report_c15 import paired

OUT = C23 / "benchmark"
GRID = (1., 10., 100.)
MODELS = ("DINOv2-L/14", "BioCLIP 2", "SigLIP 2 B/16", "DINOv2 + BioCLIP 2")


@torch.inference_mode()
def siglip_support(rows):
    source = deer.ROOT / "outputs/c18/siglip/model.safetensors"
    if deer.d.sha(source) != sig.WEIGHTS:
        raise ValueError("Wrong SigLIP 2 weights")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = sig.timm.create_model(sig.MODEL, pretrained=False, num_classes=0)
    model.load_state_dict(load_file(str(source)))
    model.eval().to(device)
    if device == "cuda":
        model.half()
    folder = deer.DATA
    pixels = sig.Pixels([(folder/r["path"], r["sha256"]) for r in rows])
    values = []
    for images in DataLoader(pixels, batch_size=16):
        images = images.to(device, dtype=next(model.parameters()).dtype)
        both = (model(images).float() + model(images.flip((-1,))).float()) / 2
        values.append(torch.nn.functional.normalize(both, dim=1).cpu().numpy())
    return np.vstack(values)


def features(meta, extra):
    pack = deer.d.read_json(deer.PACK / "pack.json")
    support = deer.d.read_json(deer.OUT / "support_features.json")
    pack_sha = deer.d.sha(deer.PACK / "pack.json")
    sg = deer.ROOT / "outputs/c18/sig_features"
    sig_binding = deer.d.read_json(sg/"binding.json")
    if (support["rows"] != deer.d.sha(deer.DATA/"rows.json") or support["pack"] != pack_sha
            or support["sha256"] != deer.d.sha(deer.OUT/"support_features.npz")
            or any(deer.d.sha(deer.PACK/k) != v for k,v in pack["files"].items())
            or sig_binding["pack"] != pack_sha or sig_binding["weights"] != sig.WEIGHTS
            or deer.d.read_json(deer.FEATURES/"binding.json")["pack"] != pack_sha):
        raise ValueError("Feature provenance mismatch")
    by_split = {}
    unit = deer.c16_train.unit
    for split in ("train", "extra", "val", "supplement"):
        if split == "supplement":
            with np.load(deer.OUT/"support_features.npz") as a:
                np.testing.assert_array_equal(a["ids"], [r["crop_id"] for r in extra])
                x = {k:a[k] for k in ("cls","patch","visual")}
            visual = siglip_support(extra)
        else:
            x = deer.c16_train.load_split(deer.PACK, deer.FEATURES, meta[split], split)
            file = sg/(split+".npz")
            if deer.d.sha(file) != file.with_suffix(".sha256").read_text().strip():
                raise ValueError("SigLIP feature hash mismatch")
            with np.load(file) as a:
                np.testing.assert_array_equal(a["ids"], [r["crop_id"] for r in meta[split]])
                visual = a["visual"]
        dino = unit(np.column_stack([unit(x[k]) for k in ("cls", "patch")]))
        bio = unit(x["visual"])
        by_split[split] = [np.asarray(v, dtype=np.float64, order="C") for v in
                           (dino, bio, unit(visual), unit(np.column_stack((dino,bio))))]
    return by_split


def fit(x, target, weights, c):
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=700, tol=1e-5)
    model.fit(x, target, sample_weight=weights)
    np.testing.assert_array_equal(model.classes_, np.arange(8))
    return model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = deer.d.read_json(deer.PACK/"rows.json")
    extra = deer.d.read_json(deer.DATA/"rows.json")
    train = meta["train"] + meta["extra"] + extra
    val = meta["val"]
    for k in ("image_id","crop_id","seq_id","location"):
        if {r[k] for r in train} & {r[k] for r in val}:
            raise ValueError(f"Overlapping {k}")
    tm, vm = map(deer.gap.ParentMetrics, (train,val))
    assert len(tm.ids)==4721 and len(vm.ids)==600
    weights = 1/tm.n[tm.idx]
    fold_map = deer.d.read_json(deer.REPORT/"metrics.json")["sites"]
    folds = np.array([fold_map[r["location"]] for r in train])
    blocks = features(meta,extra)
    seq = SequenceGroups(val)
    sites = len({r["location"] for r in val})
    draws = np.random.default_rng(43).multinomial(sites, np.full(sites,1/sites), size=4000)
    ref = {}
    report = dict(n_train=len(tm.ids), n_val=len(vm.ids), locations=sites, grid=list(GRID),
                  selection="pooled single-image macro-F1 over five training camera folds; smaller C wins ties",
                  models={}, c23={}, test_evaluated=False)
    checkpoint = deer.d.read_json(REPORT/"metrics.json")
    for mode in ("single","sequence"):
        with np.load(C23/(mode+"_validation.npz")) as a:
            np.testing.assert_array_equal(a["image_ids"], vm.ids)
            np.testing.assert_array_equal(a["labels"], vm.truth)
            ref[mode] = a["crop_scores"]
            scores,pred = vm.get(ref[mode])
            np.testing.assert_array_equal(pred,a["predicted"])
            assert scores["correct"]==checkpoint["history"][mode][checkpoint["epoch"]-1]["val"]["correct"]
            report["c23"][mode]=scores
    for idx, name in enumerate(MODELS):
        x = np.vstack([blocks[s][idx] for s in ("train","extra","supplement")])
        cv = {}
        for c in GRID:
            oof = np.full((len(train),8),np.nan)
            for fold in range(5):
                held = folds==fold
                model = fit(x[~held], tm.crop_y[~held], weights[~held], c)
                oof[held] = model.predict_proba(x[held])
            if not np.isfinite(oof).all(): raise ValueError("Incomplete cross-validation")
            cv[c] = tm.get(oof)[0]["macro_f1"]
        best = max(GRID,key=cv.get)
        model = fit(x,tm.crop_y,weights,best)
        p = model.predict_proba(blocks["val"][idx])
        row = dict(C=best, cv=cv)
        save = dict(image_ids=vm.ids, labels=vm.truth, coef=model.coef_, intercept=model.intercept_)
        for mode,probs in (("single",p),("sequence",seq.pool(p))):
            scores,pred = vm.get(probs)
            row[mode] = dict(**scores, c23_minus_model=paired(ref[mode],val,probs,draws))
            save[mode+"_predicted"] = pred
            save[mode+"_crop_scores"] = probs
        deer.probe.atomic_npz(OUT/f"probe_{idx}.npz", **save)
        print(name, best, row["single"]["correct"], row["sequence"]["correct"],flush=True)
        report["models"][name] = row
    deer.d.write_json(REPORT/"benchmark.json",report)


if __name__=="__main__":
    torch.set_num_threads(2)
    warnings.simplefilter("error", ConvergenceWarning)
    with threadpool_limits(limits=3):
        main()
