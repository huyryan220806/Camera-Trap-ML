"""Paper figures for the vocabulary-leakage analysis (post-hoc on the once-scored SWG-16 open-set test).

  Fig. 1  AUROC under the standard evaluation vs own-taxon removal (OTR), by unknown level (SpeciesNet
          zero-shot) and for every head (all levels).
  Fig. 2  Per unknown label: gres AUROC with the full vocabulary vs under OTR, and gres (OTR) vs energy,
          coloured by how close the label is to a known class in the SpeciesNet taxonomy.
  Fig. 3  Unknown crops that OTR hands to a known class: SpeciesNet top-1 with the full vocabulary,
          top-1 after removal, and the softmax mass on the 16 known rows before and after.

Numbers come from reports/osr16/leakage/osr16_leakage.json (Fig. 1, 2) and from the bound SpeciesNet
logits (Fig. 3). Nothing is chosen on test: Fig. 1 uses fixed scores (energy, gres, energy+gres) for every
head, and Fig. 3 shows, per label, the crops SpeciesNet names correctly (top-1 in the label's own taxon) that
have the highest known-class mass after removal, one per sequence.

  python scripts/osr16_figures.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osr16_eval as E  # noqa: E402
import osr16_analysis as A  # noqa: E402
from osr16_leakage import removal  # noqa: E402

LEAK = E.REPORT / "leakage/osr16_leakage.json"
OUT = E.ROOT / "figures/osr16"

# Validated categorical slots 1-3 (all-pairs CVD dE >= 12.6, light surface); legends + marker shapes
# carry identity as well, because slots 2-3 sit below 3:1 contrast on white.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

HEAD_NAME = {"sn_zs": "SpeciesNet\nzero-shot", "sn_mca": "SpeciesNet\n+ MCA", "sn_lin": "SpeciesNet\n+ linear",
             "dino_lin": "DINOv3\n+ linear", "bio_lin": "BioCLIP 2.5\n+ linear"}
LEVEL_NAME = {"all": "All", "near": "Near", "mid": "Mid", "far": "Far"}
PRETTY = {"assam_or_rhesus_macaque": "Assam/rhesus macaque", "unidentified_partridge": "partridge (unid.)",
          "unidentified_bird": "bird (unid.)", "unidentified_murid": "murid (unid.)",
          "pallass_squirrel": "Pallas's squirrel"}


def pretty(lab):
    return PRETTY.get(lab, lab.replace("_", " ").capitalize())


def style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def errbar(ax, x, y, ci, color, marker, filled=True, size=5):
    ax.plot([ci[0], ci[1]], [y, y], color=color, lw=1.0, solid_capstyle="round", zorder=2)
    ax.plot([x], [y], marker=marker, ms=size, color=color, mfc=color if filled else "white",
            mec=color, mew=1.2, ls="none", zorder=3)


def move(ax, a, b, y, color, marker):
    """Hollow full-vocabulary point -> filled OTR point."""
    ax.annotate("", xy=(b, y), xytext=(a, y), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                shrinkA=3.2, shrinkB=3.2))
    ax.plot([a], [y], marker=marker, ms=5, mfc="white", mec=color, mew=1.2, ls="none", zorder=3)


# ------------------------------------------------------------------ Fig. 1
def fig1(d):
    img = d["results"]["image"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1, 1.15]})

    levels = ["all", "near", "mid", "far"]
    for i, lv in enumerate(levels):
        y = len(levels) - 1 - i
        en = img["sn_zs|energy"][lv]
        g = img["sn_zs|gres"][lv]
        eg = img["sn_zs|energy+gres"][lv]
        errbar(a1, en["auroc"], y + 0.24, en["ci"], BLUE, "D", size=4.5)
        move(a1, g["full_vocab_auroc"], g["auroc"], y, ORANGE, "o")
        errbar(a1, g["auroc"], y, g["ci"], ORANGE, "o")
        move(a1, eg["full_vocab_auroc"], eg["auroc"], y - 0.24, AQUA, "s")
        errbar(a1, eg["auroc"], y - 0.24, eg["ci"], AQUA, "s", size=4.5)
    a1.set_yticks(range(len(levels)), [LEVEL_NAME[lv] for lv in reversed(levels)])
    a1.set_ylim(-0.6, len(levels) - 0.4)
    a1.set_xlim(0.80, 1.0)
    a1.set_xlabel("AUROC (image level)")
    a1.set_title("(a) SpeciesNet zero-shot, by unknown level", loc="left")

    heads = ["sn_zs", "sn_mca", "sn_lin", "dino_lin", "bio_lin"]
    for i, h in enumerate(heads):
        y = len(heads) - 1 - i
        en = img[f"{h}|energy"]["all"]
        eg = img[f"{h}|energy+gres"]["all"]
        errbar(a2, en["auroc"], y + 0.17, en["ci"], BLUE, "D", size=4.5)
        move(a2, eg["full_vocab_auroc"], eg["auroc"], y - 0.17, AQUA, "s")
        errbar(a2, eg["auroc"], y - 0.17, eg["ci"], AQUA, "s", size=4.5)
    a2.set_yticks(range(len(heads)), [HEAD_NAME[h] for h in reversed(heads)])
    a2.set_ylim(-0.6, len(heads) - 0.4)
    a2.set_xlim(0.5, 1.0)
    a2.set_xlabel("AUROC (image level, all unknowns)")
    a2.set_title("(b) Every head: energy vs energy+gres", loc="left")

    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    handles = [
        plt.Line2D([], [], color=BLUE, marker="D", ms=4.5, ls="-", lw=1.0, label="energy (no vocabulary)"),
        plt.Line2D([], [], color=ORANGE, marker="o", ms=5, mfc="white", mew=1.2, ls="none",
                   label="gres, full vocabulary"),
        plt.Line2D([], [], color=ORANGE, marker="o", ms=5, ls="-", lw=1.0, label="gres, OTR (95% CI)"),
        plt.Line2D([], [], color=AQUA, marker="s", ms=4.5, mfc="white", mew=1.2, ls="none",
                   label="energy+gres, full vocabulary"),
        plt.Line2D([], [], color=AQUA, marker="s", ms=4.5, ls="-", lw=1.0, label="energy+gres, OTR (95% CI)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
    save(fig, "fig1_standard_vs_otr")


# ------------------------------------------------------------------ Fig. 2
def relation(tax, idx16, label):
    """Closest rank the label's own taxa share with a known class: 'genus', 'family' or 'farther'.
    Read from the rows that name the label (NAMED), so a family- or class-level label is not credited
    with the genera inside it; the class-level bird label excludes Galliformes by construction."""
    rules = A.NAMED[label]
    if any(rank == "class" for rank, _ in rules):
        return "farther"
    kg = {tax[i][4] for i in idx16}
    kf = {tax[i][3] for i in idx16}
    genera, families = set(), set()
    for rank, value in rules:
        if rank == "species":
            g = value.split(" ", 1)[0]
            genera.add(g)
            families |= {t[3] for t in tax if t[4] == g}
        elif rank == "genus":
            genera.add(value)
            families |= {t[3] for t in tax if t[4] == value}
        elif rank in ("family", "family_only"):
            families.add(value)
        elif rank == "genus_only":
            genera.add(value)
            families |= {t[3] for t in tax if t[4] == value}
    if genera & kg:
        return "genus"
    if families & kf:
        return "family"
    return "farther"


def msize(n):
    """Marker diameter (points) for a label with n unknown images; area grows with n."""
    return (10 + 1.4 * n ** 0.85) ** 0.5


def fig2(d, rel):
    pl = d["per_label"]
    colors = {"genus": ORANGE, "family": BLUE, "farther": AQUA}
    markers = {"genus": "o", "family": "D", "farther": "s"}
    names = {"genus": "shares a genus with a known class", "family": "shares a family",
             "farther": "no shared genus or family"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    annotate = {"red_muntjac", "hog_badger", "assam_or_rhesus_macaque", "malayan_porcupine"}
    for ax, xkey, xlab in ((a1, "sn_zs_gres_full", "gres AUROC, full vocabulary"),
                           (a2, "sn_zs_energy", "energy AUROC (no vocabulary)")):
        ax.plot([0.4, 1.0], [0.4, 1.0], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for r in sorted(pl, key=lambda r: -r["n_images"]):
            k = rel[r["label"]]
            s = msize(r["n_images"]) ** 2
            ax.scatter(r[xkey], r["sn_zs_gres_otr"], s=s, color=colors[k], marker=markers[k],
                       edgecolor="white", linewidth=0.8, alpha=0.95, zorder=3)
            if r["label"] in annotate:
                off, ha = ((-6, -7), "right") if r["label"] == "malayan_porcupine" else ((6, 0), "left")
                ax.annotate(f"{pretty(r['label'])} ({r['n_images']})", (r[xkey], r["sn_zs_gres_otr"]),
                            xytext=off, textcoords="offset points", fontsize=6.3, color=INK,
                            ha=ha, va="center", zorder=4)
        ax.set_xlim(0.84, 1.004) if ax is a1 else ax.set_xlim(0.6, 1.006)
        ax.set_ylim(0.42, 1.01)
        ax.set_xlabel(xlab)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    a1.set_ylabel("gres AUROC under OTR")
    a1.set_title("(a) gres: full vocabulary vs OTR", loc="left")
    a2.set_title("(b) gres (OTR) vs energy", loc="left")
    a1.text(0.846, 0.80, "below the diagonal:\nAUROC lost to OTR", fontsize=6.3, color=INK2,
            ha="left", va="top")
    a2.text(0.995, 0.80, "below the diagonal:\ngres (OTR) worse than energy", fontsize=6.3, color=INK2,
            ha="right", va="top")
    handles = [plt.Line2D([], [], color=colors[k], marker=markers[k], ms=5.5, ls="none", label=names[k])
               for k in ("genus", "family", "farther")]
    handles += [plt.Line2D([], [], color=INK2, marker="o", ms=m, mfc="none", ls="none", label=lab)
                for m, lab in ((msize(6), "6 images"), (msize(50), "50"), (msize(300), "300"))]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06),
               handletextpad=0.3, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
    save(fig, "fig2_per_label")


# ------------------------------------------------------------------ Fig. 3
def fig3(rows, arr, ev, tax, idx16, rem, labels, per_label=2):
    z = arr["speciesnet"]["logits"].astype(np.float64)
    known = set(int(i) for i in idx16)
    ok = np.array([r["set"] == "osr" for r in rows]) & ev
    picks = []
    for lab in labels:
        drop = np.array(rem[lab], dtype=np.int64)
        keep = np.setdiff1d(np.arange(z.shape[1]), drop)
        idx = np.where(ok & np.array([r["label"] == lab for r in rows]))[0]
        num = logsumexp(z[idx][:, idx16], 1)
        full = np.exp(num - logsumexp(z[idx], 1))
        otr = np.exp(num - logsumexp(z[idx][:, keep], 1))
        # crops SpeciesNet names correctly (top-1 in the label's own taxon), most known-like after removal
        dropset = set(int(i) for i in drop)
        named = np.array([int(np.argmax(z[i])) in dropset for i in idx])
        seen = set()
        for j in np.argsort(-otr, kind="stable"):
            r = rows[idx[j]]
            if not named[j] or r["seq_id"] in seen:
                continue
            seen.add(r["seq_id"])
            zi = z[idx[j]]
            t_full = int(np.argmax(zi))
            t_otr = int(keep[np.argmax(zi[keep])])
            picks.append((lab, r, full[j], otr[j], t_full, t_otr, t_otr in known))
            if len(seen) == per_label:
                break
    cols = list(dict.fromkeys(p[0] for p in picks))
    fig, axes = plt.subplots(per_label, len(cols), figsize=(7.0, 4.3), squeeze=False)
    for (lab, r, pf, po, tf, to, isk), slot in zip(picks, range(len(picks))):
        ax = axes[slot % per_label][cols.index(lab)]
        im = Image.open(E.FEAT / r["path"]).convert("RGB")
        side = max(im.size)
        canvas = Image.new("RGB", (side, side), "white")  # letterbox to a square tile, no cropping
        canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
        ax.imshow(canvas)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if slot % per_label == 0:
            ax.set_title(f"{pretty(lab)} (near unknown)", fontsize=7.5, loc="left")
        name_f = tax[tf][6] or tax[tf][4] or tax[tf][3]
        name_o = tax[to][6] or tax[to][4] or tax[to][3]
        ax.set_xlabel(f"full vocabulary: {name_f}\nunder OTR: {name_o}{'' if isk else ' (not known)'}\n"
                      f"mass on known rows: {pf:.2f} → {po:.2f}", fontsize=6.4, loc="left",
                      color=INK, labelpad=2)
    fig.tight_layout(w_pad=1.0, h_pad=0.6)
    save(fig, "fig3_absorbed_examples")
    return picks


def otr_top1(rows, arr, ev, tax, idx16, rem):
    """Per unknown label, crop level: where SpeciesNet's top-1 goes once the label's own taxon is removed."""
    z = arr["speciesnet"]["logits"].astype(np.float64)
    out = {}
    for lab in sorted(rem):
        idx = np.array([i for i, r in enumerate(rows) if ev[i] and r["set"] == "osr" and r["label"] == lab])
        keep = np.setdiff1d(np.arange(z.shape[1]), np.array(rem[lab], dtype=np.int64))
        top = keep[np.argmax(z[idx][:, keep], 1)]
        names, counts = np.unique([tax[t][6] or tax[t][4] or tax[t][3] for t in top], return_counts=True)
        order = np.argsort(-counts, kind="stable")[:5]
        out[lab] = {"crops": int(len(idx)), "known_share": round(float(np.isin(top, idx16).mean()), 4),
                    "top": [[str(names[i]), int(counts[i])] for i in order]}
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    style()
    d = json.loads(LEAK.read_bytes())
    tax = A.taxonomy()
    idx16 = E.sn_indices()
    rel = {lab: relation(tax, idx16, lab) for lab in A.NAMED}
    fig1(d)
    fig2(d, rel)
    rows, arr = E.load()
    ev, _, _, _ = A.crop_level(rows, arr)
    rem = removal(tax, idx16)
    picks = fig3(rows, arr, ev, tax, idx16, rem, ["red_muntjac", "assam_or_rhesus_macaque", "hog_badger"])
    meta = {"relation": rel,
            "fig3": [{"label": p[0], "crop_id": p[1]["crop_id"], "location": p[1]["location"],
                      "known_mass_full": round(float(p[2]), 4), "known_mass_otr": round(float(p[3]), 4),
                      "top1_full": tax[p[4]][6], "top1_otr": tax[p[5]][6], "otr_top1_is_known": p[6]}
                     for p in picks]}
    meta["otr_top1"] = otr_top1(rows, arr, ev, tax, idx16, rem)
    (OUT / "figures.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
