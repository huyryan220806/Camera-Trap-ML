"""reports/osr16/leakage/osr16_leakage.json -> reports/osr16/leakage/LEAKAGE.md"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "reports/osr16/leakage/osr16_leakage.json").read_bytes())
HEAD = {"sn_zs": "SpeciesNet zero-shot", "sn_mca": "SpeciesNet + MCA", "sn_lin": "SpeciesNet + linear",
        "dino_lin": "DINOv3 + linear", "bio_lin": "BioCLIP 2.5 + linear"}
FREE = ("msp", "maxlogit", "energy", "negent", "maha++", "knn", "nnguide", "vim")
LEVELS = ("all", "near", "mid", "far")


def cell(r):
    return f"{r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def p(x, n):
    return f"<{1 / n:.0e}" if x == 0 else (f"{x:.3f}" if x >= 0.001 else f"{x:.1e}")


def main():
    n = D["boot"]
    L = ["# SWG-16 open-set under vocabulary-leakage control (own-taxon removal, OTR)", "",
         "Post-hoc on the once-scored test (reports/osr16/osr16_test.json). For every unknown label, the "
         "SpeciesNet rows of its genus / group are removed from the vocabulary (never a known row) and every "
         "vocabulary-dependent score (gres and +gres) is recomputed; scores that do not read the vocabulary are "
         "unchanged. AUROC = mean over (known, unknown) pairs, each scored under its unknown's removal. "
         f"95% CI: {n} paired location draws (seed {D['seed']}).", "",
         "Rows removed per label: " + ", ".join(f"{k} {v}" for k, v in D["removal_rows"].items()) + ".", ""]
    for how in ("image", "sequence"):
        res = D["results"][how]
        L += [f"## Main table ({how} level)", "",
              "Best vocabulary-free score per head (chosen by the all-level AUROC on this table, for display only), "
              "then the vocabulary-dependent scores before (full vocabulary) and after OTR.", "",
              "| Model | Score | Vocab | All | Near | Mid | Far |", "|---|---|---|---|---|---|---|"]
        for head in HEAD:
            best = max(FREE, key=lambda s: res[f"{head}|{s}"]["all"]["auroc"])
            r = res[f"{head}|{best}"]
            L.append(f"| {HEAD[head]} | {best} (best free) | no | " + " | ".join(cell(r[lv]) for lv in LEVELS) + " |")
            for sc in ("gres", "energy+gres", f"{best}+gres" if best in ("msp", "knn", "maha++", "vim") else None):
                if sc is None or f"{head}|{sc}" not in res or (sc == "gres" and head not in ("sn_zs", "sn_mca")):
                    continue
                r = res[f"{head}|{sc}"]
                L.append(f"| {HEAD[head]} | {sc}, full vocab | yes | "
                         + " | ".join(f"{r[lv]['full_vocab_auroc']:.3f}" for lv in LEVELS) + " |")
                L.append(f"| {HEAD[head]} | **{sc}, OTR** | yes | " + " | ".join(cell(r[lv]) for lv in LEVELS) + " |")
        L.append("")
    names = {"leakage_gap": "OTR - full vocabulary (the leakage gap)",
             "gres_vs_energy": "gres under OTR - SpeciesNet zero-shot energy",
             "combo_vs_base": "score+gres under OTR - score alone"}
    for fam, rows in D["paired"].items():
        L += [f"## {names[fam]} ({len(rows)} tests, Holm within family)", "",
              "| Agg | Head | Comparison | Level | Delta | 95% CI | p Holm |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            comp = r.get("comparison", r.get("score"))
            L.append(f"| {r['agg']} | {r['head']} | {comp} | {r['level']} | {r['delta']:+.4f} | "
                     f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {p(r['p_holm'], n)} |")
        L.append("")
    L += ["## Per unknown label (image level)", "",
          "| Level | Label | n | Rows removed | MSP | Energy | gres full | gres OTR | MCA gres OTR | energy+gres OTR |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"near": 0, "mid": 1, "far": 2}
    for r in sorted(D["per_label"], key=lambda r: (order[r["level"]], -r["n_images"])):
        L.append(f"| {r['level']} | {r['label']} | {r['n_images']} | {r['removed_rows']} | {r['sn_zs_msp']:.3f} | "
                 f"{r['sn_zs_energy']:.3f} | {r['sn_zs_gres_full']:.3f} | {r['sn_zs_gres_otr']:.3f} | "
                 f"{r['sn_mca_gres_otr']:.3f} | {r['sn_zs_energy+gres_otr']:.3f} |")
    out = ROOT / "reports/osr16/leakage/LEAKAGE.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
