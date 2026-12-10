"""Post-hoc analyses of the once-scored SWG-16 open-set test (reports/osr16/osr16_test.json).

Nothing here changes a test number: the scores are rebuilt by osr16_eval.build() with the locked
val choices (checked against PROTOCOL.json) and the point AUROCs are checked against osr16_test.json.

  A. Per unknown species: does SpeciesNet's own 2498-way head already name the unknown animal
     (top-1 at image level), which known class absorbs it, and how well each score separates it.
     Unknown images are also split by "named / not named" to see whether gres only works on animals
     SpeciesNet already knows.
  B. Paired location bootstrap of AUROC differences (same 4000 draws, seed 43, as the CIs):
     H1 score+gres - score, gres - energy+gres; H2 sequence - image; MCA gres - zero-shot gres.
     Two-sided bootstrap p, Holm-adjusted within each family.

  python scripts/osr16_analysis.py            (uses the score cache after the first run)
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osr16_eval as E  # noqa: E402

REPORT = E.REPORT
CACHE = E.ROOT / "outputs/osr16_analysis/scores_test.npz"
LEVELS = ("all", "near", "mid", "far")
HEADS = ("sn_zs", "sn_mca", "sn_lin", "dino_lin", "bio_lin")
BASES = ("msp", "energy", "knn", "maha++", "vim")

# What counts as SpeciesNet "naming" each unknown label: (rank, value) over the label file columns
# class;order;family;genus;species. ("species", "genus species"), ("genus" | "family" | "class", name), or
# ("genus_only" | "family_only", name): the row for that taxon itself, as for a label at that rank.
NAMED = {
    "blue_whistling_thrush": [("species", "myophonus caeruleus")],
    "orange_headed_thrush": [("species", "geokichla citrina")],
    "scaly_thrush": [("species", "zoothera dauma")],
    "siberian_thrush": [("species", "geokichla sibirica")],
    "unidentified_bird": [("class", "aves")],
    "asiatic_black_bear": [("species", "ursus thibetanus")],
    "bamboo_rat": [("genus", "rhizomys")],
    "chevrotain": [("family", "tragulidae")],  # label is family-level
    "leopard_cat": [("species", "prionailurus bengalensis")],
    "northern_treeshrew": [("species", "tupaia belangeri")],
    "pangolin": [("genus", "manis")],
    "spotted_linsang": [("species", "prionodon pardicolor")],
    "sun_bear": [("species", "helarctos malayanus")],
    "unidentified_murid": [("family", "muridae")],
    "assam_or_rhesus_macaque": [("species", "macaca assamensis"), ("species", "macaca mulatta"),
                                ("genus_only", "macaca")],  # the label itself is ambiguous
    "black_giant_squirrel": [("species", "ratufa bicolor")],
    "grey_peacock_pheasant": [("species", "polyplectron bicalcaratum")],
    "hog_badger": [("species", "arctonyx collaris")],
    "large_indian_civet": [("species", "viverra zibetha")],
    "malayan_porcupine": [("species", "hystrix brachyura")],
    "pallass_squirrel": [("species", "callosciurus erythraeus")],
    "red_junglefowl": [("species", "gallus gallus")],
    "red_muntjac": [("species", "muntiacus muntjak"), ("species", "muntiacus vaginalis")],
    "red_shanked_douc": [("species", "pygathrix nemaeus")],
    "unidentified_partridge": [("genus", "arborophila"), ("family_only", "phasianidae")],
}


def taxonomy():
    lines = (E.FEAT / "features/speciesnet_labels.txt").read_text(encoding="utf-8").splitlines()
    return [ln.split(";") for ln in lines]


def accept_sets(tax):
    """label -> (indices named, indices in the same genus/family/class as the named taxa)."""
    col = {"class": 1, "family": 3, "genus": 4}
    out = {}
    for label, rules in NAMED.items():
        named, near = set(), set()
        for rank, value in rules:
            if rank == "species":
                g, s = value.split(" ", 1)
                hit = {i for i, t in enumerate(tax) if t[4] == g and t[5] == s}
                if len(hit) != 1:
                    raise ValueError(f"{label}: {value} -> {hit}")
                named |= hit
                near |= {i for i, t in enumerate(tax) if t[4] == g}
            elif rank.endswith("_only"):
                c = col[rank[:-5]]
                hit = {i for i, t in enumerate(tax) if t[c] == value and all(x == "" for x in t[c + 1:6])}
                if len(hit) != 1:
                    raise ValueError(f"{label}: {rank} {value} -> {hit}")
                named |= hit
                near |= {i for i, t in enumerate(tax) if t[c] == value}
            else:
                hit = {i for i, t in enumerate(tax) if t[col[rank]] == value}
                if not hit:
                    raise ValueError(f"{label}: {rank} {value} not in the label file")
                named |= hit
                near |= hit
        out[label] = (named, near)
    return out


# ------------------------------------------------------------------ scores, image/sequence level
def crop_level(rows, arr):
    """Rebuild crop scores exactly as the test run did; cached so the analysis can be re-run."""
    if CACHE.is_file():
        with np.load(CACHE, allow_pickle=False) as c:
            meta = json.loads(str(c["meta"]))
            if meta["binding"] == E.binding():
                cs = {}
                for k in c.files:
                    if "|" in k:
                        h, s = k.split("|", 1)
                        cs.setdefault(h, {})[s] = c[k]
                return np.asarray(c["ev"]), cs, {"sn_zs": c["p16_sn_zs"]}, meta["info"]
    ev, cs, cp, info = E.build(rows, arr, "test")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{h}|{s}": v for h, d in cs.items() for s, v in d.items()}
    np.savez(CACHE, ev=ev, p16_sn_zs=cp["sn_zs"], meta=json.dumps({"binding": E.binding(), "info": info}), **flat)
    return ev, cs, {"sn_zs": cp["sn_zs"]}, info


class Frame:
    """The evaluated images in osr16_eval.evaluate() order, with image and sequence aggregation."""
    def __init__(self, rows, ev):
        self.rows_e = [r for r, m in zip(rows, ev) if m]
        self.img = np.array([r["image_id"] for r in self.rows_e])
        first = {}
        for i, r in enumerate(self.rows_e):
            first.setdefault(r["image_id"], i)
        self.img_rows = [self.rows_e[i] for i in sorted(first.values())]
        self.order_img = np.array([r["image_id"] for r in self.img_rows])
        self.y = np.array([r["class_id"] for r in self.img_rows])
        self.unknown = self.y < 0
        self.level = np.array([r["osr_level"] or "known" for r in self.img_rows])
        self.label = np.array([r["label"] for r in self.img_rows])
        self.seq = np.array([r["seq_id"] for r in self.img_rows])
        self.loc = np.array([r["location"] for r in self.img_rows])

    def image(self, v_ev):
        s, uq, _ = E.group_mean(v_ev, self.img)
        pos = {u: i for i, u in enumerate(uq)}
        return s[np.array([pos[i] for i in self.order_img])]

    def sequence(self, s_img):
        s, _, inv = E.group_mean(s_img, self.seq)
        return s[inv]


# ------------------------------------------------------------------ bootstrap
def draws_like_eval(fr, n):
    """The exact draws osr16_eval.bootstrap() used (fresh rng, seed 43, first use)."""
    rng = np.random.default_rng(E.SEED)
    locs, loc_inv = np.unique(fr.loc, return_inverse=True)
    d = np.stack([np.bincount(rng.integers(0, len(locs), len(locs)), minlength=len(locs)) for _ in range(n)])
    return d, loc_inv


def boot_auroc(known, unknown, lk, lu, draws, chunk=500):
    """AUROC under every location draw at once (weighted Mann-Whitney, ties half): shape (n_draws,).
    NaN where the draw holds no known or no unknown image. Same value as osr16_eval.auroc_w per draw."""
    s = np.r_[known, unknown]
    pos = np.r_[np.ones(len(known), bool), np.zeros(len(unknown), bool)]
    li = np.r_[lk, lu]
    order = np.argsort(s, kind="mergesort")
    s, pos, li = s[order], pos[order], li[order]
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    gid = np.repeat(np.arange(len(start)), counts)
    out = []
    for a in range(0, len(draws), chunk):
        w = draws[a:a + chunk][:, li].astype(np.float64)
        negw = np.where(pos, 0.0, w)
        posw = np.where(pos, w, 0.0)
        cum = np.cumsum(negw, 1)
        gneg = np.add.reduceat(negw, start, axis=1)
        below = (cum[:, start + counts - 1] - gneg)[:, gid]
        num = (posw * (below + 0.5 * gneg[:, gid])).sum(1)
        den = posw.sum(1) * negw.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(den > 0, num / den, np.nan))
    return np.concatenate(out)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def boot_p(d):
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


# ------------------------------------------------------------------ main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    proto = json.loads((REPORT / "PROTOCOL.json").read_bytes())
    test = json.loads((REPORT / "osr16_test.json").read_bytes())
    rows, arr = E.load()
    ev, cs, cp, info = crop_level(rows, arr)
    if info != proto["val_choices"]:
        raise SystemExit(f"val choices differ from the locked ones: {info}")
    fr = Frame(rows, ev)
    k, u = ~fr.unknown, fr.unknown
    vec = {}

    def get(head, score, agg):
        key = (head, score, agg)
        if key not in vec:
            s = fr.image(cs[head][score][ev])
            vec[key] = s if agg == "image" else fr.sequence(s)
        return vec[key]

    # every point AUROC must equal the once-scored test file
    for r in test["results"]:
        s = get(r["head"], r["score"], r["agg"])
        for lv in LEVELS:
            m = u if lv == "all" else fr.level == lv
            if abs(E.auroc(s[k], s[m]) - r[f"auroc_{lv}"]) > 1e-12:
                raise SystemExit(f"point AUROC differs from osr16_test.json: {r['head']} {r['score']} {lv}")
    n_boot = test["boot"]
    draws, loc_inv = draws_like_eval(fr, n_boot)
    lk = loc_inv[k]
    cache = {}

    def boot(head, score, agg, mask):
        key = (head, score, agg, mask.tobytes())
        if key not in cache:
            s = get(head, score, agg)
            cache[key] = boot_auroc(s[k], s[mask], lk, loc_inv[mask], draws)
        return cache[key]

    # the vectorized bootstrap reproduces the stored CIs
    for r in test["results"][:6]:
        b = boot(r["head"], r["score"], r["agg"], u)
        lo, hi = np.percentile(b[~np.isnan(b)], [2.5, 97.5])
        if not np.allclose([lo, hi], r["auroc_all_ci"], atol=1e-12):
            raise SystemExit(f"bootstrap CI differs: {r['head']} {r['score']} {[lo, hi]} vs {r['auroc_all_ci']}")

    out = {"source": "reports/osr16/osr16_test.json (scored once); this file is post-hoc",
           "binding": E.binding(), "boot": n_boot, "seed": E.SEED}
    out["species"] = species_analysis(rows, arr, ev, cs, cp, fr, get, boot)
    out["paired"] = paired_analysis(fr, get, boot)
    path = REPORT / "osr16_analysis.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}")


def ci(b):
    b = b[~np.isnan(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def species_analysis(rows, arr, ev, cs, cp, fr, get, boot):
    tax = taxonomy()
    idx16 = E.sn_indices()
    acc = accept_sets(tax)
    # SpeciesNet 2498-way softmax, averaged over each image's crops, top-1
    p_all = fr.image(softmax(arr["speciesnet"]["logits"][ev].astype(np.float64), 1))
    top = p_all.argmax(1)
    p16 = fr.image(cp["sn_zs"][ev])
    absorb = p16.argmax(1)
    names16 = {}
    for r in rows:
        if r["class_id"] >= 0:
            names16[r["class_id"]] = r["label"]
    k, u = ~fr.unknown, fr.unknown
    in16 = np.isin(top, idx16)
    named = np.array([bool(fr.unknown[i]) and top[i] in acc[fr.label[i]][0] and not in16[i]
                      for i in range(len(top))])
    near = np.array([bool(fr.unknown[i]) and top[i] in acc[fr.label[i]][1] for i in range(len(top))])
    gres = get("sn_zs", "gres", "image")
    thr = np.quantile(gres[k], 0.05)  # the FPR95 operating point of gres
    energy = get("sn_zs", "energy", "image")
    thr_e = np.quantile(energy[k], 0.05)
    per = []
    for label in sorted(set(fr.label[u])):
        m = fr.label == label
        tops = Counter(tax[t][6] for t in top[m]).most_common(3)
        absb = Counter(names16[a] for a in absorb[m]).most_common(2)
        rec = {"label": label, "level": str(fr.level[m][0]), "n_images": int(m.sum()),
               "speciesnet_named": float(named[m].mean()), "speciesnet_same_genus": float(near[m].mean()),
               "speciesnet_top1_known16": float(in16[m].mean()),
               "speciesnet_top1": [[t, c] for t, c in tops],
               "absorbed_by_16": [[a, c] for a, c in absb],
               "median_mass16": float(np.median(np.exp(gres[m]))),
               "accepted_at_gres_fpr95": float((gres[m] >= thr).mean()),
               "accepted_at_energy_fpr95": float((energy[m] >= thr_e).mean())}
        for head, score in (("sn_zs", "msp"), ("sn_zs", "energy"), ("sn_zs", "gres"), ("sn_mca", "gres"),
                            ("dino_lin", "knn"), ("bio_lin", "maha++")):
            s = get(head, score, "image")
            rec[f"auroc_{head}_{score}"] = E.auroc(s[k], s[m])
        per.append(rec)
    groups = {"named": u & named, "not_named": u & ~named,
              "named_species_level": u & named & ~np.isin(fr.label, ["unidentified_bird", "unidentified_murid",
                                                                     "unidentified_partridge", "bamboo_rat",
                                                                     "chevrotain", "pangolin"]),
              "top1_is_known16": u & in16,
              "identified_species": u & ~np.char.startswith(fr.label.astype(str), "unidentified_"),
              "unidentified_groups": u & np.char.startswith(fr.label.astype(str), "unidentified_")}
    split = {}
    for g, m in groups.items():
        split[g] = {"n_images": int(m.sum()),
                    "by_level": {lv: int((m & (fr.level == lv)).sum()) for lv in ("near", "mid", "far")}}
        for head, score in (("sn_zs", "energy"), ("sn_zs", "msp"), ("sn_zs", "gres"), ("sn_mca", "gres"),
                            ("sn_lin", "vim"), ("dino_lin", "knn"), ("bio_lin", "maha++")):
            s = get(head, score, "image")
            split[g][f"{head}_{score}"] = {"auroc": E.auroc(s[k], s[m]), "ci": ci(boot(head, score, "image", m))}
        for head in ("sn_zs", "sn_mca"):
            d = boot(head, "gres", "image", m) - boot("sn_zs", "energy", "image", m)
            split[g][f"paired_{head}_gres_minus_sn_zs_energy"] = {
                "delta": split[g][f"{head}_gres"]["auroc"] - split[g]["sn_zs_energy"]["auroc"],
                "ci": ci(d), "p": boot_p(d)}
    overall = {"unknown_images": int(u.sum()), "named": float(named[u].mean()),
               "same_genus": float(near[u].mean()), "top1_known16": float(in16[u].mean()),
               "known_test_top1_correct": float((top[k] == idx16[fr.y[k]]).mean())}
    return {"overall": overall, "per_species": per, "split": split,
            "note": "image level; SpeciesNet top-1 over its own 2498 classes, softmax averaged over crops"}


def paired_analysis(fr, get, boot):
    u = fr.unknown
    masks = {lv: (u if lv == "all" else fr.level == lv) for lv in LEVELS}
    fams = {"H1_combo_vs_base": [], "H1_gres_vs_combo": [], "H2_sequence_vs_image": [], "MCA_gres": []}

    def diff(fam, a, b, lv, label):
        d = boot(*a, masks[lv]) - boot(*b, masks[lv])
        sa, sb = get(*a), get(*b)
        k, m = ~u, masks[lv]
        point = E.auroc(sa[k], sa[m]) - E.auroc(sb[k], sb[m])
        fams[fam].append({"comparison": label, "level": lv, "a": list(a), "b": list(b),
                          "delta": float(point), "ci": ci(d), "p": boot_p(d)})

    for head in HEADS:
        for base in BASES:
            for lv in LEVELS:
                diff("H1_combo_vs_base", (head, f"{base}+gres", "image"), (head, base, "image"), lv,
                     f"{head}: {base}+gres - {base}")
        for lv in LEVELS:
            diff("H1_gres_vs_combo", (head, "gres", "image"), (head, "energy+gres", "image"), lv,
                 f"{head}: gres - energy+gres")
        scores = ("msp", "energy", "energy+gres") + (("gres",) if head in ("sn_zs", "sn_mca") else ())
        for sc in scores:
            for lv in LEVELS:
                diff("H2_sequence_vs_image", (head, sc, "sequence"), (head, sc, "image"), lv,
                     f"{head}: {sc} sequence - image")
    for lv in LEVELS:
        diff("H1_gres_vs_combo", ("sn_zs", "gres", "image"), ("sn_zs", "energy", "image"), lv,
             "sn_zs: gres - energy (best base)")
        for agg in ("image", "sequence"):
            diff("MCA_gres", ("sn_mca", "gres", agg), ("sn_zs", "gres", agg), lv, f"gres: MCA - zero-shot ({agg})")
    for fam in fams.values():
        adj = holm([r["p"] for r in fam])
        for r, a in zip(fam, adj):
            r["p_holm"] = float(a)
    return {"families": fams,
            "note": "delta = difference of the point AUROCs; CI = paired bootstrap percentiles; two-sided bootstrap p (resolution 1/boot), Holm within family"}


if __name__ == "__main__":
    main()
