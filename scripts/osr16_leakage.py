"""Vocabulary-leakage-controlled open-set evaluation of SWG-16 (own-taxon removal, OTR).

SpeciesNet's 2,498-way head already names most "unknown" animals, so any score that reads the
global vocabulary (gres and every "+gres" combination) is optimistic. OTR controls for this:

  for each unknown label L: R(L) = SpeciesNet rows in L's genus / group (osr16_analysis.accept_sets,
  second set), minus the 16 known rows. Every vocabulary-dependent score is recomputed for ALL images
  with R(L) dropped from the softmax denominator; the images of L are scored against all known test
  images with that score.

The OTR AUROC of a level is the mean over all (known, unknown) pairs of that level, each pair scored
under its unknown's removal = the unknown-count-weighted mean of per-label AUROCs. For a score that
does not read the vocabulary it equals the ordinary AUROC, so both kinds are directly comparable.
Bootstrap: the same 4,000 location draws as the test CIs; per draw, per-label AUROCs are combined
with the draw's weight on that label's unknown images, which reproduces the pooled weighted AUROC.

Post-hoc analysis of the once-scored test (nothing is chosen on test; combo z-scores use val known
crops, as in osr16_eval.build). Holm within each family of paired comparisons.

  python scripts/osr16_leakage.py
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osr16_analysis as A  # noqa: E402
import osr16_eval as E  # noqa: E402

OUT = E.REPORT / "leakage"
HEADS = A.HEADS
BASES = A.BASES
LEVELS = A.LEVELS
FREE = ("msp", "maxlogit", "energy", "negent", "maha++", "knn", "nnguide", "vim")


def removal(tax, idx16):
    """unknown label -> sorted SpeciesNet rows removed under OTR (never a known row)."""
    acc = A.accept_sets(tax)
    known = set(int(i) for i in idx16)
    return {lab: sorted(near - known) for lab, (_, near) in acc.items()}


def combine(aucs, weights):
    """Per-draw unknown-weighted mean of per-label AUROCs; aucs/weights: (labels, draws)."""
    a = np.asarray(aucs, float)
    w = np.where(np.isnan(a), 0.0, np.asarray(weights, float))
    tot = w.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (np.nan_to_num(a) * w).sum(0) / tot, np.nan)


def mca_full_logits(n_rows_ids):
    with np.load(E.MCA / "mca16_outputs.npz") as o, np.load(E.KIT / "head.npz") as h:
        np.testing.assert_array_equal(o["crop_ids"], n_rows_ids)
        return o["refined"].astype(np.float64) @ h["weight"].T.astype(np.float64) + h["bias"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    proto = json.loads((E.REPORT / "PROTOCOL.json").read_bytes())
    test = json.loads((E.REPORT / "osr16_test.json").read_bytes())
    rows, arr = E.load()
    ev, cs, _, info = A.crop_level(rows, arr)
    if info != proto["val_choices"]:
        raise SystemExit("val choices differ from the locked protocol")
    split_of = np.array([r["split"] for r in rows])
    va = split_of == "val"
    fr = A.Frame(rows, ev)
    k, u = ~fr.unknown, fr.unknown
    draws, loc_inv = A.draws_like_eval(fr, test["boot"])
    lk = loc_inv[k]
    tax = A.taxonomy()
    idx16 = E.sn_indices()
    rem = removal(tax, idx16)
    labels = sorted(set(fr.label[u]))
    lab_level = {lab: str(fr.level[fr.label == lab][0]) for lab in labels}

    logits = {"sn": arr["speciesnet"]["logits"].astype(np.float64),
              "mca": mca_full_logits(np.array([r["crop_id"] for r in rows]))}
    num = {key: logsumexp(z[:, idx16], 1) for key, z in logits.items()}

    def agg(v, how):
        s = fr.image(v[ev])
        return s if how == "image" else fr.sequence(s)

    def zs(v):
        return (v - v[va].mean()) / v[va].std()

    def otr_vectors(drop):
        """All vocabulary-dependent crop scores under one removal set."""
        keep = np.setdiff1d(np.arange(logits["sn"].shape[1]), drop)
        g = {key: num[key] - logsumexp(z[:, keep], 1) for key, z in logits.items()}
        out = {}
        for head in HEADS:
            gh = g["mca"] if head == "sn_mca" else g["sn"]
            out[(head, "gres")] = gh
            for b in BASES:
                out[(head, f"{b}+gres")] = zs(cs[head][b]) + zs(gh)
        return out

    dep_keys = [(h, "gres") for h in HEADS] + [(h, f"{b}+gres") for h in HEADS for b in BASES]
    # per label, per score, per aggregation: point AUROC, n, bootstrap AUROCs, bootstrap unknown weights
    per = {how: {key: {} for key in dep_keys} for how in ("image", "sequence")}
    full_check = {how: {} for how in ("image", "sequence")}
    for lab in labels:
        m = fr.label == lab
        wl = draws[:, loc_inv[m]].sum(1).astype(float)
        vecs = otr_vectors(np.array(rem[lab], dtype=np.int64))
        for how in ("image", "sequence"):
            for key in dep_keys:
                s = agg(vecs[key], how)
                per[how][key][lab] = (E.auroc(s[k], s[m]), int(m.sum()),
                                      A.boot_auroc(s[k], s[m], lk, loc_inv[m], draws), wl)
            s = agg(cs["sn_zs"]["gres"], how)  # empty removal through the same path, for the check below
            full_check[how][lab] = (E.auroc(s[k], s[m]), int(m.sum()),
                                    A.boot_auroc(s[k], s[m], lk, loc_inv[m], draws), wl)
        print(f"  {lab:26s} removed {len(rem[lab]):4d} rows")

    def level_labels(lv):
        return [lab for lab in labels if lv == "all" or lab_level[lab] == lv]

    def otr(table, lv):
        labs = level_labels(lv)
        pt = sum(table[lab][0] * table[lab][1] for lab in labs) / sum(table[lab][1] for lab in labs)
        bt = combine([table[lab][2] for lab in labs], [table[lab][3] for lab in labs])
        return pt, bt

    masks = {lv: (u if lv == "all" else fr.level == lv) for lv in LEVELS}
    pooled_cache = {}

    def pooled(head, score, how, lv):
        key = (head, score, how, lv)
        if key not in pooled_cache:
            s = agg(cs[head][score], how)
            pooled_cache[key] = (E.auroc(s[k], s[masks[lv]]),
                                 A.boot_auroc(s[k], s[masks[lv]], lk, loc_inv[masks[lv]], draws))
        return pooled_cache[key]

    # the per-label path with no removal reproduces the pooled test AUROC and its bootstrap
    for how in ("image", "sequence"):
        for lv in LEVELS:
            pt, bt = otr(full_check[how], lv)
            ppt, pbt = pooled("sn_zs", "gres", how, lv)
            if abs(pt - ppt) > 1e-9 or not np.allclose(bt, pbt, atol=1e-9, equal_nan=True):
                raise SystemExit(f"per-label combination does not reproduce the pooled AUROC ({how} {lv})")

    def pack(pt, bt):
        return {"auroc": float(pt), "ci": A.ci(bt)}

    def diff(pa, ba, pb, bb):
        d = ba - bb
        return {"delta": float(pa - pb), "ci": A.ci(d), "p": A.boot_p(d)}

    res = {"image": {}, "sequence": {}}
    fams = {"leakage_gap": [], "gres_vs_energy": [], "combo_vs_base": []}
    for how in ("image", "sequence"):
        table = {}
        for head in HEADS:
            for sc in FREE:
                table[f"{head}|{sc}"] = {lv: pack(*pooled(head, sc, how, lv)) | {"vocab": False} for lv in LEVELS}
            for key in [kk for kk in dep_keys if kk[0] == head]:
                rec = {}
                for lv in LEVELS:
                    pt, bt = otr(per[how][key], lv)
                    fpt, fbt = pooled(head, key[1], how, lv)
                    rec[lv] = pack(pt, bt) | {"vocab": True, "full_vocab_auroc": float(fpt)}
                    if head in ("sn_zs", "sn_mca") or key[1] != "gres":
                        fams["leakage_gap"].append({"agg": how, "head": head, "score": key[1], "level": lv,
                                                    **diff(pt, bt, fpt, fbt)})
                    if key[1] == "gres" and head in ("sn_zs", "sn_mca"):
                        ept, ebt = pooled("sn_zs", "energy", how, lv)
                        fams["gres_vs_energy"].append({"agg": how, "head": head, "level": lv,
                                                       "comparison": f"{head} gres (OTR) - sn_zs energy",
                                                       **diff(pt, bt, ept, ebt)})
                    if key[1] != "gres":
                        base = key[1].removesuffix("+gres")
                        bpt, bbt = pooled(head, base, how, lv)
                        fams["combo_vs_base"].append({"agg": how, "head": head, "level": lv,
                                                      "comparison": f"{base}+gres (OTR) - {base}",
                                                      **diff(pt, bt, bpt, bbt)})
                table[f"{head}|{key[1]}"] = rec
        res[how] = table
    for fam in fams.values():
        for r, a in zip(fam, A.holm([r["p"] for r in fam])):
            r["p_holm"] = float(a)

    per_label = []
    for lab in labels:
        rec = {"label": lab, "level": lab_level[lab], "n_images": per["image"][("sn_zs", "gres")][lab][1],
               "removed_rows": len(rem[lab])}
        m = fr.label == lab
        for head, sc in (("sn_zs", "energy"), ("sn_zs", "msp")):
            s = agg(cs[head][sc], "image")
            rec[f"{head}_{sc}"] = E.auroc(s[k], s[m])
        s = agg(cs["sn_zs"]["gres"], "image")
        rec["sn_zs_gres_full"] = E.auroc(s[k], s[m])
        rec["sn_zs_gres_otr"] = per["image"][("sn_zs", "gres")][lab][0]
        rec["sn_mca_gres_otr"] = per["image"][("sn_mca", "gres")][lab][0]
        rec["sn_zs_energy+gres_otr"] = per["image"][("sn_zs", "energy+gres")][lab][0]
        per_label.append(rec)

    OUT.mkdir(parents=True, exist_ok=True)
    out = {"purpose": "vocabulary-leakage-controlled (own-taxon removal) evaluation; post-hoc on the once-scored test",
           "binding": E.binding(), "script_sha256": E.sha(Path(__file__)), "boot": test["boot"], "seed": E.SEED,
           "removal_rows": {lab: len(rem[lab]) for lab in labels}, "label_level": lab_level,
           "results": res, "paired": fams, "per_label": per_label}
    path = OUT / "osr16_leakage.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
