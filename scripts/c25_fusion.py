"""C25 · late fusion of the C24 core (team) with session 03 (SpeciesNet + MCA adapter).

Two phases, run in order:

  select    reads only the 4,721 training images: camera-held scores of both branches, checks the
            w=0 / w=1 endpoints, picks one shared weight w on a fixed grid and writes the locked
            configuration. Validation arrays are not opened.
  evaluate  refuses to run without the locked file, then scores the 600 validation images once,
            plus the train-validation gap of the deployed checkpoints, bootstrap intervals, figures.

Per crop:  p = (1 - w) * C24core_sequence + w * MCA_sequence
Each branch has already used sequence context exactly once: C24 core through the fixed C24 rule
(50 % own crop, 50 % mean of the other images of the (location, seq_id) group), 03 through attention
over the crops of the group. Image score = mean over its crops. CE = crop CE averaged per image.

Why the C24 *core*: C24 = 75 % core + 25 % C23. The C23 branch rests on the C16 head whose epoch was
picked with the validation monitor, so no clean camera-held C23 score exists for train images. The
core (kernel DINOv2+BioCLIP 2.5, linear DINOv2, linear DINOv3-S, linear BioCLIP 2.5) has camera-held
scores for every branch; its pooling weights are re-learned here inside each outer fold.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

GRID = [round(0.05 * i, 2) for i in range(21)]
TARGET = dict(correct=582, macro_f1=0.9699662996756747, ce=0.1466346167)
SPECIES = ["large_antlered_muntjac", "annamite_striped_rabbit", "sambar", "chinese_serow",
           "common_palm_civet", "masked_palm_civet", "silver_pheasant", "eurasian_wild_pig"]


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class Images:
    """Image-level metrics of crop scores. Same definitions as C24 / sessions 01-03."""

    def __init__(self, rows):
        self.ids, self.idx = np.unique([r["image_id"] for r in rows], return_inverse=True)
        self.crop_y = np.array([r["class_id"] for r in rows])
        self.n = np.bincount(self.idx)
        self.truth = np.zeros(len(self.ids), dtype=int)
        self.truth[self.idx] = self.crop_y
        assert (self.truth[self.idx] == self.crop_y).all()
        site = {r["image_id"]: r["location"] for r in rows}
        self.sites, self.site = np.unique([site[i] for i in self.ids], return_inverse=True)

    def image_scores(self, p):
        out = np.zeros((len(self.ids), p.shape[1]))
        np.add.at(out, self.idx, p / self.n[self.idx, None])
        return out

    def image_ce(self, p):
        ce = -np.log(np.maximum(p[np.arange(len(p)), self.crop_y], 1e-15))
        return np.bincount(self.idx, weights=ce) / self.n

    def get(self, p, mask=None):
        pred = self.image_scores(p).argmax(1)
        ce = self.image_ce(p)
        keep = np.ones(len(self.ids), bool) if mask is None else mask
        t, q = self.truth[keep], pred[keep]
        cm = np.bincount(8 * t + q, minlength=64).reshape(8, 8)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(8), where=denom > 0)
        return dict(correct=int(cm.trace()), images=int(keep.sum()), accuracy=float(cm.trace() / keep.sum()),
                    macro_f1=float(f1.mean()), image_balanced_crop_ce=float(ce[keep].mean()),
                    correct_per_class=cm.diagonal().tolist(), f1_per_class=f1.tolist(),
                    confusion_matrix=cm.tolist()), pred

    def paired(self, cand, ref, draws):
        """Paired site bootstrap of candidate minus reference (accuracy, macro-F1, CE)."""
        def per_draw(p):
            pred = self.image_scores(p).argmax(1)
            cm = np.bincount(self.site * 64 + 8 * self.truth + pred, minlength=64 * len(self.sites)).reshape(-1, 64)
            m = (draws @ cm).reshape(-1, 8, 8)
            diag = np.diagonal(m, axis1=1, axis2=2)
            denom = m.sum(1) + m.sum(2)
            n = m.sum((1, 2))
            f1 = np.divide(2 * diag, denom, out=np.zeros_like(diag, dtype=float), where=denom != 0).mean(1)
            ce = draws @ np.bincount(self.site, weights=self.image_ce(p)) / n
            return np.column_stack((diag.sum(1) / n, f1, ce)), pred
        b, pc = per_draw(cand)
        r, pr = per_draw(ref)
        d = b - r
        ok_c, ok_r = pc == self.truth, pr == self.truth
        point = np.array([[ok_c.mean() - ok_r.mean()]])
        return dict(fixed=int((ok_c & ~ok_r).sum()), regressed=int((~ok_c & ok_r).sum()),
                    delta_accuracy_ci95=np.quantile(d[:, 0], [.025, .975]).tolist(),
                    delta_macro_f1_ci95=np.quantile(d[:, 1], [.025, .975]).tolist(),
                    delta_ce_ci95=np.quantile(d[:, 2], [.025, .975]).tolist(),
                    p_delta_macro_f1_le_0=float((d[:, 1] <= 0).mean()), delta_accuracy=float(point[0, 0]))


def require_runners(root, names):
    """These experiments import team runners that live in the CameraTrapML working copy, not in git."""
    missing = [n for n in names if not (root / n).exists()]
    if missing:
        raise SystemExit("Missing team runners/inputs under --root " + str(root) + ": " + ", ".join(missing)
                         + ". Run from (or pass --root to) the CameraTrapML working copy, e.g. --root D:/VLU/261/ML/CameraTrapML.")


def mix(a, b, w):
    return (1 - w) * a + w * b


def load_c24(root):
    """C24 core branches: camera-held (oof), deployed in-sample (train) and validation scores."""
    require_runners(root, ["scripts/c24_fusion.py", "scripts/c24_kernel.py", "scripts/c19_balanced.py",
                           "scripts/c22_deer.py", "outputs/c24/fusion_full/head.json"])
    sys.path.insert(0, str(root / "scripts"))
    import c24_fusion as c24
    from c24_kernel import OUT, cohort
    from c19_balanced import SequenceGroups
    meta, _, rows, folds = cohort()
    head = json.loads((OUT / "fusion_full/head.json").read_bytes())
    specs = {
        "kernel": (OUT / "kernel_2026/predictions.npz", ("ids", "val_ids", "oof", "train", "val")),
        "DINOv2": (OUT / "kernel/linear.npz", ("ids", "val_ids", "oof", "train", "val")),
        "DINOv3": (OUT / "dinov3/scores.npz", ("train_crop_ids", "val_crop_ids", "train_oof", "train_scores", "val_scores")),
        "BioCLIP2.5": (OUT / "bioclip25/probe.npz", ("train_ids", "ids", "oof_train_scores", "train_scores", "single_crop_scores"))}
    assert list(specs) == head["branches"]
    for name, (path, _) in specs.items():
        if sha(path) != head["sources"][name]["sha256"]:
            raise ValueError(f"C24 branch file changed: {path}")
    tr_ids, va_ids = [r["crop_id"] for r in rows], [r["crop_id"] for r in meta["val"]]
    branches = [c24.load_branch(p, k, tr_ids, va_ids, folds) for p, k in specs.values()]
    oof, train, val = [np.stack(a, axis=1) for a in zip(*branches)]
    return dict(c24=c24, SequenceGroups=SequenceGroups, rows=rows, val_rows=meta["val"], folds=folds,
                oof=oof, train=train, val=val, coef=np.array(head["coefficients"]), specs=specs, OUT=OUT)


def nested_core(c24, rows, folds, oof):
    """Re-learn the C24 log-pooling weights inside every outer fold, from the other folds only."""
    y = np.array([r["class_id"] for r in rows])
    out, coefs = np.full((len(rows), 8), np.nan), []
    for k in range(5):
        use = folds != k
        sub = Images([r for r, u in zip(rows, use) if u])
        weight = 1 / sub.n[sub.idx] / len(sub.ids)
        coef = c24.learn(oof[use], y[use], weight)
        out[~use] = c24.fuse(oof[~use], coef)
        coefs.append(coef.tolist())
    assert np.isfinite(out).all()
    return out, coefs


def select(args):
    root, out = args.root, args.out
    c = load_c24(root)
    rows, folds = c["rows"], c["folds"]
    tm = Images(rows)
    tg = c["SequenceGroups"](rows)
    # Sequences never cross camera folds, so pooling camera-held scores stays camera-held.
    seq_fold = {}
    for r, f in zip(rows, folds):
        assert seq_fold.setdefault((r["location"], r["seq_id"]), f) == f
    core_oof, coefs = nested_core(c["c24"], rows, folds, c["oof"])
    c24_seq = tg.pool(core_oof)
    mca_file = root / "outputs/c25/mca_oof/mca_scores.npz"
    with np.load(mca_file) as m:  # only train arrays are read in this phase
        np.testing.assert_array_equal(m["train_crop_ids"], [r["crop_id"] for r in rows])
        np.testing.assert_array_equal(m["folds"], folds)
        mca_seq = m["oof_sequence"]
    curve = []
    for w in GRID:
        s, _ = tm.get(mix(c24_seq, mca_seq, w))
        curve.append(dict(w=w, correct=s["correct"], accuracy=s["accuracy"], macro_f1=s["macro_f1"],
                          ce=s["image_balanced_crop_ce"]))
    # Endpoint identities: w=0 is exactly the C24 core branch, w=1 exactly the 03 branch.
    for w, ref in ((0., c24_seq), (1., mca_seq)):
        np.testing.assert_array_equal(mix(c24_seq, mca_seq, w), ref)
        assert curve[GRID.index(w)]["macro_f1"] == tm.get(ref)[0]["macro_f1"]
    best = max(curve, key=lambda r: (r["macro_f1"], -r["ce"]))
    per_fold = []
    for k in range(5):
        mask = np.zeros(len(tm.ids), bool)
        mask[np.unique(tm.idx[folds == k])] = True
        per_fold.append({str(w): tm.get(mix(c24_seq, mca_seq, w), mask)[0]["macro_f1"] for w in GRID})
    locked = dict(
        model="C25", w=best["w"], rule="argmax pooled camera-held train macro-F1, ties -> lower CE",
        grid=GRID, formula="p_crop = (1-w) * C24core_sequence + w * MCA03_sequence; image = mean of crops",
        seed=43, folds="frozen C22/C24 five camera groups (rows.json 'fold')",
        mca_oof=dict(file=str(mca_file.relative_to(root)), sha256=sha(mca_file)),
        c24_core=dict(branches=list(c["specs"]), sources={k: sha(p) for k, (p, _) in c["specs"].items()},
                      deployed_coefficients=c["coef"].tolist(), nested_fold_coefficients=coefs),
        train_oof_curve=curve, train_oof_per_fold_macro_f1=per_fold,
        endpoints_verified=True, validation_opened=False, test_evaluated=False,
        code_sha256=sha(Path(__file__)))
    write_json(out / "locked_config.json", locked)
    print(json.dumps({k: locked[k] for k in ("w", "rule")}), flush=True)
    for r in curve:
        print(r, flush=True)


def evaluate(args):
    root, out = args.root, args.out
    lock_file = out / "locked_config.json"
    if not lock_file.is_file():
        raise SystemExit("Run the select phase first.")
    lock = json.loads(lock_file.read_bytes())
    if sha(root / lock["mca_oof"]["file"]) != lock["mca_oof"]["sha256"]:
        raise ValueError("MCA scores changed after locking")
    w = lock["w"]
    c = load_c24(root)
    c24, rows, vrows, folds = c["c24"], c["rows"], c["val_rows"], c["folds"]
    tm, vm = Images(rows), Images(vrows)
    tg, vg = c["SequenceGroups"](rows), c["SequenceGroups"](vrows)
    coef = c["coef"]
    core_val, core_train = c24.fuse(c["val"], coef), c24.fuse(c["train"], coef)
    with np.load(c["OUT"] / "fusion_full/validation.npz") as f:
        np.testing.assert_allclose(f["core_focal"], core_val, atol=1e-12)
        full_seq = f["sequence_crop_scores"]
        full_train_seq = tg.pool(f["train_focal"])
    with np.load(root / lock["mca_oof"]["file"]) as m:
        np.testing.assert_array_equal(m["val_crop_ids"], [r["crop_id"] for r in vrows])
        mca = {k: m[k] for k in m.files if k not in ("train_crop_ids", "val_crop_ids", "folds")}
    core_oof, _ = nested_core(c24, rows, folds, c["oof"])
    colab = np.load(root / "reports/colab/SpeciesNet/dussert_mca/run01/validation.npz")
    np.testing.assert_array_equal(colab["image_ids"], vm.ids)
    np.testing.assert_array_equal(colab["labels"], vm.truth)
    multi = colab["has_other_frame"].astype(bool)
    assert multi.sum() == 175
    s02 = np.load(root / "reports/colab/SpeciesNet/finetune/run01/validation.npz")
    np.testing.assert_array_equal(s02["image_ids"], vm.ids)

    val = {
        "C24": full_seq,
        "C24 core": vg.pool(core_val),
        "03": mca["val_sequence"],
        "C25": mix(vg.pool(core_val), mca["val_sequence"], w),
        "C24 core (independent crops)": core_val,
        "03 (independent crops)": mca["val_singleton"],
        "C25 (independent crops)": mix(core_val, mca["val_singleton"], w),
        "C24 + 03 (sensitivity, C23 has no camera-held score)": mix(full_seq, mca["val_sequence"], w)}
    train = {
        "C24 core": tg.pool(core_train), "03": mca["train_sequence"],
        "C25": mix(tg.pool(core_train), mca["train_sequence"], w), "C24": full_train_seq}
    oof = {"C24 core": tg.pool(core_oof), "03": mca["oof_sequence"],
           "C25": mix(tg.pool(core_oof), mca["oof_sequence"], w)}
    # Endpoint identities on validation.
    np.testing.assert_array_equal(mix(val["C24 core"], val["03"], 0.), val["C24 core"])
    np.testing.assert_array_equal(mix(val["C24 core"], val["03"], 1.), val["03"])
    v03, _ = vm.get(val["03"])
    endpoint = dict(colab_03_macro_f1=TARGET["macro_f1"], replay_03_macro_f1=v03["macro_f1"],
                    replay_03_correct=v03["correct"], replay_03_ce=v03["image_balanced_crop_ce"],
                    same_top1_as_colab=int((vm.image_scores(val["03"]).argmax(1) == colab["mca_sequence"].argmax(1)).sum()))
    assert endpoint["same_top1_as_colab"] == 600

    n_sites = len(vm.sites)
    assert n_sites == 102
    draws = np.random.default_rng(43).multinomial(n_sites, np.full(n_sites, 1 / n_sites), size=4000)
    results, preds = {}, {}
    for name, p in val.items():
        s, pred = vm.get(p)
        s["multi_frame_175"] = vm.get(p, multi)[0]
        results[name] = s
        preds[name] = pred
    comparisons = {}
    for cand, ref in (("C25", "03"), ("C25", "C24"), ("C25", "C24 core"), ("03", "C24"),
                      ("C25 (independent crops)", "03 (independent crops)"), ("C25", "C25 (independent crops)")):
        comparisons[f"{cand} vs {ref}"] = vm.paired(val[cand], val[ref], draws)
    # Session 02 is image-level only: accuracy / macro-F1 comparison, no CE.
    p02 = s02["sequence_scores"].argmax(1)
    ok02, ok25 = p02 == vm.truth, preds["C25"] == vm.truth
    comparisons["C25 vs 02 (image labels only)"] = dict(fixed=int((ok25 & ~ok02).sum()), regressed=int((~ok25 & ok02).sum()))
    wrong03 = preds["03"] != vm.truth
    errors_03 = dict(errors=int(wrong03.sum()), fixed_by_C25=int((wrong03 & ok25).sum()),
                     right_by_C24core=int((wrong03 & (preds["C24 core"] == vm.truth)).sum()),
                     right_by_C24=int((wrong03 & (preds["C24"] == vm.truth)).sum()),
                     right_by_02=int((wrong03 & ok02).sum()),
                     new_errors_of_C25=int((~wrong03 & ~ok25).sum()))
    gap = {}
    for name in train:
        a = tm.get(train[name])[0]
        b = results[name]
        gap[name] = dict(train=dict(correct=a["correct"], accuracy=a["accuracy"], macro_f1=a["macro_f1"],
                                    ce=a["image_balanced_crop_ce"]),
                         validation=dict(correct=b["correct"], accuracy=b["accuracy"], macro_f1=b["macro_f1"],
                                         ce=b["image_balanced_crop_ce"]),
                         gap_accuracy_points=100 * (a["accuracy"] - b["accuracy"]),
                         gap_macro_f1_points=100 * (a["macro_f1"] - b["macro_f1"]),
                         gap_ce=b["image_balanced_crop_ce"] - a["image_balanced_crop_ce"])
        g = gap[name]
        g["meets_target"] = bool(abs(g["gap_accuracy_points"]) <= 1 and abs(g["gap_macro_f1_points"]) <= 1 and abs(g["gap_ce"]) <= .10)
    oof_scores = {k: {kk: vv for kk, vv in tm.get(p)[0].items() if kk != "confusion_matrix"} for k, p in oof.items()}
    curve_val = []
    for x in GRID:
        s, _ = vm.get(mix(val["C24 core"], val["03"], x))
        curve_val.append(dict(w=x, correct=s["correct"], macro_f1=s["macro_f1"], ce=s["image_balanced_crop_ce"]))
    c25 = results["C25"]
    decision = dict(beats_03_macro_f1=c25["macro_f1"] > TARGET["macro_f1"],
                    ties_03_macro_f1=c25["macro_f1"] == TARGET["macro_f1"],
                    beats_03_accuracy=c25["correct"] >= 583,
                    ce_vs_03=c25["image_balanced_crop_ce"] - v03["image_balanced_crop_ce"],
                    ci_contains_zero=bool(comparisons["C25 vs 03"]["delta_macro_f1_ci95"][0] <= 0 <= comparisons["C25 vs 03"]["delta_macro_f1_ci95"][1]))
    report = dict(model="C25", locked_w=w, lock_sha256=sha(lock_file), species=SPECIES, validation=results,
                  comparisons=comparisons, errors_of_03=errors_03, train_validation_gap=gap,
                  train_camera_held=oof_scores, validation_w_curve_after_lock=curve_val, endpoint_check=endpoint,
                  decision=decision, bootstrap=dict(unit="location", sites=n_sites, draws=4000, seed=43),
                  test_evaluated=False, code_sha256=sha(Path(__file__)))
    write_json(out / "metrics.json", report)
    keep = {k.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("+", "plus"): v
            for k, v in val.items()}
    np.savez_compressed(out / "validation_scores.npz", crop_ids=[r["crop_id"] for r in vrows],
                        image_ids=vm.ids, labels=vm.truth, has_other_frame=multi,
                        **{"crop_" + k: v for k, v in keep.items()},
                        **{"image_" + k: vm.image_scores(v) for k, v in keep.items()})
    np.savez_compressed(out / "train_scores.npz", crop_ids=[r["crop_id"] for r in rows], image_ids=tm.ids,
                        labels=tm.truth, folds=folds, oof_C24_core=oof["C24 core"], oof_03=oof["03"],
                        oof_C25=oof["C25"], deployed_C24_core=train["C24 core"], deployed_03=train["03"],
                        deployed_C25=train["C25"])
    with open(out / "validation_predictions.csv", "w", encoding="utf-8") as f:
        f.write("image_id,location,label,has_other_frame,C24,C24_core,03,C25,C25_p_top1\n")
        loc = {r["image_id"]: r["location"] for r in vrows}
        img = vm.image_scores(val["C25"])
        for i, iid in enumerate(vm.ids):
            f.write(f"{iid},{loc[iid]},{SPECIES[vm.truth[i]]},{int(multi[i])},{SPECIES[preds['C24'][i]]},"
                    f"{SPECIES[preds['C24 core'][i]]},{SPECIES[preds['03'][i]]},{SPECIES[preds['C25'][i]]},{img[i].max():.6f}\n")
    for name in val:
        s = results[name]
        print(f"{name:55s} {s['correct']}/600 F1 {s['macro_f1']:.6f} CE {s['image_balanced_crop_ce']:.5f}"
              f" | 175: {s['multi_frame_175']['correct']}", flush=True)
    print(json.dumps(dict(decision=decision, vs03=comparisons["C25 vs 03"], errors_of_03=errors_03), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("select", "evaluate"))
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, default=None, help="Default: <root>/outputs/c25/model")
    a = p.parse_args()
    a.root = a.root.resolve()
    a.out = (a.out or a.root / "outputs/c25/model").resolve()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=3):
        (select if a.phase == "select" else evaluate)(a)


if __name__ == "__main__":
    main()
