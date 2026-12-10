"""SWG-16 open-set evaluation on frozen features (outputs/swg16_v1_1/features).

Heads   sn_zs   SpeciesNet global head, sliced to the 16 target taxa (no training)
        sn_lin / dino_lin / bio_lin   multinomial logistic regression on crop features
Scores  (higher = more "known") msp, maxlogit, energy, negent, maha++ (l2 + shared cov),
        knn (cosine, k-th NN), vim, nnguide, and the SpeciesNet global-residual gate
        gres = log(mass of the 2498-way softmax on the 16 target taxa); "+gres" combos sum
        z-scores standardized on val known crops.
Levels  crop -> image (mean over own-label crops) -> sequence (mean over images sharing seq_id in
        the pooled test+osr evaluation set; no labels used).

Nothing is chosen with unknown images: C and temperature on val (closed set), k=10 and the
ViM dimension fixed in advance, combo weights = 1 after z-scoring on val known crops.
  python scripts/osr16_eval.py --split val            closed-set + val known statistics only
  python scripts/osr16_eval.py --split test --boot 4000
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "outputs/swg16_v1_1"
REPORT = ROOT / "reports/osr16"
SEED = 43
K_NN = 10
C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
MCA = ROOT / "outputs/mca16_local/MCA16_lr2e-6_seed43"  # mca16_colab.py, epoch chosen on val
KIT = ROOT / "outputs/mca16_kit"
# SpeciesNet taxonomy (genus, species) of the 16 classes, in class_id order. ferret_badger is genus-level.
SN_TAXA = [("muntiacus", "vuquangensis"), ("nesolagus", "timminsi"), ("rusa", "unicolor"),
           ("capricornis", "sumatraensis"), ("paradoxurus", "hermaphroditus"), ("paguma", "larvata"),
           ("lophura", "nycthemera"), ("sus", "scrofa"), ("macaca", "arctoides"), ("melogale", ""),
           ("dremomys", "rufigenis"), ("macaca", "nemestrina"), ("martes", "flavigula"), ("herpestes", "urva"),
           ("muntiacus", "rooseveltorum"), ("atherurus", "macrourus")]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ------------------------------------------------------------------ data
def load():
    rows = json.loads((FEAT / "rows.json").read_bytes())
    ver = json.loads((FEAT / "features.json").read_bytes())
    if sha(FEAT / "rows.json") != ver["rows_sha256"]:
        raise ValueError("rows.json changed")
    ids = np.array([r["crop_id"] for r in rows])
    arr = {}
    for name in ("speciesnet", "dinov3", "bioclip"):
        path = FEAT / "features" / f"{name}.npz"
        if sha(path) != ver["files"][name]:
            raise ValueError(f"{name}.npz changed")
        with np.load(path) as s:
            np.testing.assert_array_equal(s["crop_ids"], ids)
            arr[name] = {k: s[k] for k in s.files if k != "crop_ids"}
    return rows, arr


def load_mca(ids):
    """MCA-16 logits / refined embeddings, plus the exact Google 2498-way head for its global residual."""
    metrics = json.loads((MCA / "metrics.json").read_bytes())
    if sha(MCA / "mca16_outputs.npz") != metrics["outputs_sha256"]:
        raise ValueError("MCA outputs changed")
    kit = json.loads((KIT / "kit.json").read_bytes())
    if sha(KIT / "head.npz") != kit["files"]["head.npz"]:
        raise ValueError("head.npz changed")
    with np.load(MCA / "mca16_outputs.npz") as o, np.load(KIT / "head.npz") as h:
        np.testing.assert_array_equal(o["crop_ids"], ids)
        refined = o["refined"].astype(np.float64)
        logits16 = o["logits16"].astype(np.float64)
        full = refined @ h["weight"].T.astype(np.float64) + h["bias"]
        idx = h["idx16"]
    np.testing.assert_allclose(full[:, idx], logits16, atol=1e-3)
    return logits16, refined, logsumexp(full[:, idx], 1) - logsumexp(full, 1), metrics["selected_epoch"]


def sn_indices():
    tax = [line.split(";") for line in (FEAT / "features/speciesnet_labels.txt").read_text(encoding="utf-8").splitlines()]
    out = []
    for genus, species in SN_TAXA:
        hit = [i for i, t in enumerate(tax) if t[4] == genus and t[5] == species]
        if len(hit) != 1:
            raise ValueError(f"Taxon {genus} {species}: {hit}")
        out.append(hit[0])
    return np.array(out)


# ------------------------------------------------------------------ heads
def fit_lr(xtr, ytr, xva, yva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(xtr)
    a, b = scaler.transform(xtr), scaler.transform(xva)
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=3000, random_state=SEED).fit(a, ytr)
        f1 = f1_score(yva, m.predict(b), average="macro")
        if best is None or f1 > best[0] + 1e-9:
            best = (f1, c, m)
    _, c, m = best
    return (lambda x: m.decision_function(scaler.transform(x))), c


def temperature(logits, y):
    nll = lambda t: -log_softmax(logits / t, 1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


# ------------------------------------------------------------------ scores (higher = known)
def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def output_scores(z):
    p = softmax(z, 1)
    return {"msp": p.max(1), "maxlogit": z.max(1), "energy": logsumexp(z, 1),
            "negent": (p * np.log(np.clip(p, 1e-12, None))).sum(1)}


class FeatureScores:
    """Feature-space scores fitted on train crops. vim_head = (W, b): the head as a map of the raw feature."""
    def __init__(self, xtr, ytr, ncls, vim_head, train_energy):
        f = l2n(xtr)
        self.means = np.stack([f[ytr == c].mean(0) for c in range(ncls)])
        cent = f - self.means[ytr]
        cov = cent.T @ cent / len(f)
        self.prec = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
        self.mpm = np.einsum("cd,de,ce->c", self.means, self.prec, self.means)
        self.bank = f.astype(np.float32)
        # NNGuide (Park 2023): bank features scaled by their own confidence (energy)
        self.guide = (f * train_energy[:, None]).astype(np.float32)
        w, b = vim_head
        self.w, self.b = w, b
        self.u = -np.linalg.pinv(w) @ b
        dim = xtr.shape[1] // 3  # fixed rule: principal subspace = feature dim / 3
        xc = xtr - self.u
        _, vecs = np.linalg.eigh(np.cov(xc, rowvar=False))
        self.ns = vecs[:, : xtr.shape[1] - dim]  # residual space = smallest eigen-directions
        vl = np.linalg.norm(xc @ self.ns, axis=1)
        self.alpha = (xtr @ w.T + b).max(1).mean() / vl.mean()

    def __call__(self, x, energy):
        f = l2n(x)
        fp = f @ self.prec
        maha = (fp * f).sum(1)[:, None] - 2 * fp @ self.means.T + self.mpm[None]
        out = {"maha++": -maha.min(1)}
        f32 = f.astype(np.float32)
        sim = f32 @ self.bank.T
        out["knn"] = -np.partition(-sim, K_NN - 1, axis=1)[:, K_NN - 1].astype(np.float64)
        g = f32 @ self.guide.T
        out["nnguide"] = energy * (-np.partition(-g, K_NN - 1, axis=1)[:, :K_NN]).mean(1).astype(np.float64)
        z = x @ self.w.T + self.b
        vl = self.alpha * np.linalg.norm((x - self.u) @ self.ns, axis=1)
        out["vim"] = logsumexp(z, 1) - vl  # ViM known-ness: energy minus scaled residual norm
        return out


# ------------------------------------------------------------------ metrics
def auroc(known, unknown, wk=None, wu=None):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(known)), np.zeros(len(unknown))]
    w = None if wk is None else np.r_[wk, wu]
    return float(roc_auc_score(y, np.r_[known, unknown], sample_weight=w))


def fpr95(known, unknown):
    t = np.quantile(known, 0.05)
    return float((unknown >= t).mean())


def oscr(known, correct, unknown):
    s = np.r_[known, unknown]
    order = np.argsort(-s, kind="stable")
    is_k = np.r_[np.ones(len(known)), np.zeros(len(unknown))][order]
    corr = np.r_[correct, np.zeros(len(unknown))][order]
    ccr = np.r_[0, np.cumsum(corr)] / len(known)
    fpr = np.r_[0, np.cumsum(1 - is_k)] / len(unknown)
    return float(np.trapezoid(ccr, fpr))


def aurc(conf, correct):
    order = np.argsort(-conf, kind="stable")
    err = 1 - correct[order]
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


# ------------------------------------------------------------------ aggregation
def group_mean(values, keys):
    """values: (n,) or (n, c); returns per-row mean over rows sharing the key, plus unique keys."""
    uniq, inv = np.unique(keys, return_inverse=True)
    v = values if values.ndim == 2 else values[:, None]
    s = np.zeros((len(uniq), v.shape[1]))
    np.add.at(s, inv, v)
    s /= np.bincount(inv)[:, None]
    return (s if values.ndim == 2 else s[:, 0]), uniq, inv


# ------------------------------------------------------------------ main
def build(rows, arr, split):
    split_of = np.array([r["split"] for r in rows])
    y = np.array([r["class_id"] for r in rows])
    tr, va = split_of == "train", split_of == "val"
    ev = (split_of == "val") if split == "val" else np.isin(split_of, ["test", "osr"])
    idx16 = sn_indices()
    sn_logits = arr["speciesnet"]["logits"].astype(np.float64)
    gres = logsumexp(sn_logits[:, idx16], 1) - logsumexp(sn_logits, 1)  # log mass on the 16 taxa
    heads, info = {}, {}
    heads["sn_zs"] = (sn_logits[:, idx16], arr["speciesnet"]["embedding"], None, gres)
    z_mca, x_mca, gres_mca, epoch = load_mca(np.array([r["crop_id"] for r in rows]))
    heads["sn_mca"] = (z_mca, x_mca, f"epoch {epoch}", gres_mca)  # residual on the MCA-refined embedding
    feats = {"sn_lin": arr["speciesnet"]["embedding"], "dino_lin": arr["dinov3"]["features"],
             "bio_lin": arr["bioclip"]["features"]}
    for name, x in feats.items():
        x = x.astype(np.float64)
        f, c = fit_lr(x[tr], y[tr], x[va], y[va])
        heads[name] = (f(x), x, c, gres)
    crop_scores, crop_probs = {}, {}
    need = ~tr  # scores are only ever read on val (z-scoring) and on the evaluated rows
    for name, (z, x, c, g_head) in heads.items():
        x = np.asarray(x, dtype=np.float64)
        t = temperature(z[va], y[va])
        zt = z / t
        sc = output_scores(zt)
        # the head as an affine map of the raw feature (exact for both the sliced and the LR heads)
        coef = np.linalg.lstsq(np.c_[x[tr], np.ones(tr.sum())], z[tr], rcond=None)[0]
        fs = FeatureScores(x[tr], y[tr], 16, (coef[:-1].T, coef[-1]), sc["energy"][tr])
        for k, v in fs(x[need], sc["energy"][need]).items():
            full = np.full(len(x), np.nan)
            full[need] = v
            sc[k] = full
        sc["gres"] = g_head
        for k in ("energy", "msp", "knn", "maha++", "vim"):
            a, g = sc[k], g_head
            sc[f"{k}+gres"] = (a - a[va].mean()) / a[va].std() + (g - g[va].mean()) / g[va].std()
        crop_scores[name] = sc
        crop_probs[name] = softmax(zt, 1)
        info[name] = {"C": c, "T": t}
    return ev, crop_scores, crop_probs, info


def evaluate(rows, ev, crop_scores, crop_probs, boot, rng):
    from sklearn.metrics import f1_score
    rows_e = [r for r, m in zip(rows, ev) if m]
    img = np.array([r["image_id"] for r in rows_e])
    first = {}
    for i, r in enumerate(rows_e):
        first.setdefault(r["image_id"], i)
    img_rows = [rows_e[i] for i in sorted(first.values())]
    order_img = np.array([r["image_id"] for r in img_rows])
    y = np.array([r["class_id"] for r in img_rows])
    unknown = y < 0
    level = np.array([r["osr_level"] or "known" for r in img_rows])
    seq = np.array([r["seq_id"] for r in img_rows])
    loc = np.array([r["location"] for r in img_rows])
    results = []
    for head in crop_scores:
        p_img, uniq, _ = group_mean(crop_probs[head][ev], img)
        pos = {u: i for i, u in enumerate(uniq)}
        sel = np.array([pos[i] for i in order_img])
        for agg in ("image", "sequence"):
            p = p_img[sel]
            if agg == "sequence":
                p, _, inv = group_mean(p, seq)
                p = p[inv]
            pred = p.argmax(1)
            correct = (pred == y)[~unknown].astype(float)
            closed = {"acc": float(correct.mean()),
                      "macro_f1": float(f1_score(y[~unknown], pred[~unknown], average="macro"))}
            for score, v in crop_scores[head].items():
                s_img, uq, _ = group_mean(v[ev], img)
                s = s_img[np.array([{u: i for i, u in enumerate(uq)}[i] for i in order_img])]
                if agg == "sequence":
                    s, _, inv = group_mean(s, seq)
                    s = s[inv]
                rec = {"head": head, "agg": agg, "score": score, **closed,
                       "aurc": aurc(s[~unknown], correct)}
                if unknown.any():
                    for lv in ("all", "near", "mid", "far"):
                        u = unknown if lv == "all" else (level == lv)
                        rec[f"auroc_{lv}"] = auroc(s[~unknown], s[u])
                        rec[f"fpr95_{lv}"] = fpr95(s[~unknown], s[u])
                        rec[f"oscr_{lv}"] = oscr(s[~unknown], correct, s[u])
                results.append(rec)
    if boot and unknown.any():
        bootstrap(results, crop_scores, crop_probs, ev, rows_e, img, order_img, y, unknown, level, seq, loc,
                  boot, rng)
    return results


def bootstrap(results, crop_scores, crop_probs, ev, rows_e, img, order_img, y, unknown, level, seq, loc, n, rng):
    """Paired location bootstrap of AUROC: resample test locations, weight images by multiplicity."""
    locs, loc_inv = np.unique(loc, return_inverse=True)
    draws = np.stack([np.bincount(rng.integers(0, len(locs), len(locs)), minlength=len(locs)) for _ in range(n)])
    for rec in results:
        v = crop_scores[rec["head"]][rec["score"]][ev]
        s_img, uq, _ = group_mean(v, img)
        s = s_img[np.array([{u: i for i, u in enumerate(uq)}[i] for i in order_img])]
        if rec["agg"] == "sequence":
            s, _, inv = group_mean(s, seq)
            s = s[inv]
        for lv in ("all", "near", "mid", "far"):
            u = unknown if lv == "all" else (level == lv)
            k = ~unknown
            vals = []
            for d in draws:
                w = d[loc_inv]
                if w[u].sum() == 0 or w[k].sum() == 0:
                    continue
                vals.append(auroc_w(s[k], s[u], w[k], w[u]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rec[f"auroc_{lv}_ci"] = [float(lo), float(hi)]


def auroc_w(a, b, wa, wb):
    """Weighted Mann-Whitney AUROC (ties count half)."""
    s = np.r_[a, b]
    w = np.r_[wa, wb].astype(float)
    pos = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    order = np.argsort(s, kind="mergesort")
    s, w, pos = s[order], w[order], pos[order]
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    neg_w = np.where(~pos, w, 0)
    pos_w = np.where(pos, w, 0)
    cum_neg = np.cumsum(neg_w)
    gid = np.repeat(np.arange(len(start)), counts)
    g_neg = np.add.reduceat(neg_w, start)
    below = (cum_neg[start + counts - 1] - g_neg)[gid]
    num = (pos_w * (below + 0.5 * g_neg[gid])).sum()
    return num / (pos_w.sum() * neg_w.sum())


def binding():
    """Everything the test numbers depend on, by SHA-256."""
    ver = json.loads((FEAT / "features.json").read_bytes())
    return {"script": sha(Path(__file__)), "rows": ver["rows_sha256"], "features": ver["files"],
            "mca_outputs": sha(MCA / "mca16_outputs.npz"), "mca_head": sha(KIT / "head.npz"),
            "osr_manifest": sha(ROOT / "data/processed/swg16_osr_v1_1/manifest.jsonl"),
            "known_manifest": sha(ROOT / "data/processed/swg16_v1_1/manifest.jsonl")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--boot", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows, arr = load()
    lock = REPORT / "PROTOCOL.json"
    if a.split == "test":
        if not lock.is_file():
            raise SystemExit("Lock the protocol (reports/osr16/PROTOCOL.json) before scoring test.")
        proto = json.loads(lock.read_bytes())
        now = binding()
        if proto["binding"] != now or proto["boot"] != a.boot:
            raise SystemExit(f"Protocol binding differs from the locked one: {proto['binding']} vs {now}")
    ev, cs, cp, info = build(rows, arr, a.split)
    if a.split == "test" and proto["val_choices"] != info:
        raise SystemExit(f"Val-chosen C/T differ from the locked ones: {info}")
    res = evaluate(rows, ev, cs, cp, a.boot, np.random.default_rng(SEED))
    REPORT.mkdir(parents=True, exist_ok=True)
    out = {"split": a.split, "boot": a.boot, "seed": SEED, "k_nn": K_NN, "heads": info,
           "script_sha256": sha(Path(__file__)), "features": json.loads((FEAT / "features.json").read_bytes()),
           "results": res}
    path = REPORT / f"osr16_{a.split}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    for r in res:
        if r["score"] in ("msp", "energy", "knn", "gres", "energy+gres", "knn+gres") or a.split == "val":
            extra = "" if "auroc_all" not in r else (
                f" AUROC all {r['auroc_all']:.3f} near {r['auroc_near']:.3f} mid {r['auroc_mid']:.3f} "
                f"far {r['auroc_far']:.3f} FPR95 {r['fpr95_all']:.3f} OSCR {r['oscr_all']:.3f}")
            if a.split == "val" and r["score"] != "msp":
                continue
            print(f"{r['head']:8s} {r['agg']:8s} {r['score']:12s} acc {r['acc']:.3f} F1 {r['macro_f1']:.3f}"
                  f" AURC {r['aurc']:.4f}{extra}")


if __name__ == "__main__":
    main()
